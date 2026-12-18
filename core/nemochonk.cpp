// NemoChonk engine. See nemochonk.h for the architecture; the graph pieces are
// named after their llama.cpp counterparts in src/models/nemochonk.cpp.

#include "nemochonk.h"
#include "model.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>

namespace questwend {

namespace {

constexpr int GRAPH_NODES = 32768;
constexpr int UBATCH      = 512;   // prefill chunk
constexpr int KV_PAD      = 256;   // attention reads the cache in multiples of this

int pad_to(int n, int m) { return (n + m - 1) / m * m; }

} // namespace

struct NemoEngine::Impl {
    Model &            model;
    RuntimeConfig      cfg;
    const HParams &    hp;
    const NemoParams & np;

    ggml_backend_t gpu = nullptr;   // null: CPU only
    ggml_backend_t cpu = nullptr;
    ggml_threadpool_t cpu_tp = nullptr;
    ggml_backend_sched_t sched = nullptr;
    std::vector<ggml_backend_buffer_t> wbufs_gpu, wbufs_cpu;
    bool offload = false;

    // ---- state: per attention layer K / V / indexer keys, per GDP layer conv / ssm ----
    ggml_context *        st_ctx = nullptr;
    ggml_backend_buffer_t st_buf = nullptr;
    std::vector<ggml_tensor *> k_l, v_l, ik_l, conv_l, ssm_l;
    int n_ctx = 0;

    int n_past = 0;
    std::vector<int32_t> kv_toks;
    std::vector<float>   logits;
    std::function<void(int, int)> progress_cb;
    std::vector<uint8_t> meta_buf;   // graph metadata, reused (see forward)
    std::vector<Runtime::EmbdOverride> ovr;   // image embeddings for the next decode / prefill

    // shapes
    int n_embd = 0, n_stream = 0, n_head = 0, n_hd = 0;
    int gdp_h = 0, gdp_d = 0, gdp_v = 0, gdp_r = 0, gdp_ch = 0;

    Impl(Model & m, const RuntimeConfig & c) : model(m), cfg(c), hp(m.hparams()), np(m.hparams().nemo) {}
    ~Impl();
    void init();

    ggml_backend_t main_backend() const { return gpu ? gpu : cpu; }
    bool is_attn(int il) const { return hp.head_count_kv((uint32_t) il) > 0; }

    ggml_tensor * W(const char * fmt, int il = -1) const {
        char nm[160]; snprintf(nm, sizeof(nm), fmt, il);
        ggml_tensor * t = model.tensor(nm);
        if (!t) throw std::runtime_error(std::string("nemochonk: missing tensor ") + nm);
        return t;
    }

    // ---- graph ----
    struct Gr {
        ggml_context * ctx = nullptr;
        ggml_cgraph *  gf  = nullptr;
        int T = 0, n_kv = 0;
        ggml_tensor * mask = nullptr;    // [n_kv, T] f16 causal
        ggml_tensor * kv_idx = nullptr;  // [T] i64: the cache rows this batch writes
        ggml_tensor * streams = nullptr; // [n_stream, n_embd * T]
    };
    ggml_tensor * hc_read(Gr & g, ggml_tensor * w, ggml_tensor * norm);
    void          hc_write(Gr & g, ggml_tensor * mix, ggml_tensor * w, ggml_tensor * update);
    ggml_tensor * relu2(Gr & g, ggml_tensor * x);
    ggml_tensor * mqa(Gr & g, int il, ggml_tensor * x);
    ggml_tensor * indexer_mask(Gr & g, int il, ggml_tensor * x);
    ggml_tensor * gdp(Gr & g, int il, ggml_tensor * x);
    ggml_tensor * moe(Gr & g, int il, ggml_tensor * x, ggml_tensor * routed);
    ggml_tensor * dense(Gr & g, int il, ggml_tensor * x);

    void forward(const int32_t * toks, int T, bool want_logits, int base = 0);
};

NemoEngine::Impl::~Impl() {
    if (sched) ggml_backend_sched_free(sched);
    if (st_buf) ggml_backend_buffer_free(st_buf);
    if (st_ctx) ggml_free(st_ctx);
    for (auto b : wbufs_gpu) ggml_backend_buffer_free(b);
    for (auto b : wbufs_cpu) ggml_backend_buffer_free(b);
    if (gpu) ggml_backend_free(gpu);
    if (cpu) ggml_backend_free(cpu);
    if (cpu_tp) ggml_threadpool_free(cpu_tp);
}

void NemoEngine::Impl::init() {
    n_embd   = (int) hp.n_embd;
    n_stream = (int) np.n_stream;
    n_head   = (int) hp.n_head;
    n_hd     = (int) hp.n_embd_head;
    gdp_h    = (int) hp.ssm_n_group;
    gdp_d    = (int) hp.ssm_d_state;
    gdp_v    = (int) (hp.ssm_d_inner / hp.ssm_n_group);
    gdp_r    = (int) np.n_householder;
    gdp_ch   = gdp_h * (gdp_d + gdp_r * (gdp_d + gdp_v));

    // ---- backends ----
    std::vector<ggml_backend_dev_t> devs = cfg.use_cuda ? gpu_devices() : std::vector<ggml_backend_dev_t>{};
    size_t budget = 0;
    if (!devs.empty()) {
        const int di = cfg.gpus.empty() ? 0 : cfg.gpus[0].device;
        if (di < 0 || (size_t) di >= devs.size()) throw std::runtime_error("--gpus: no such device");
        gpu = ggml_backend_dev_init(devs[(size_t) di], nullptr);
        size_t fr = 0, tot = 0;
        ggml_backend_dev_memory(devs[(size_t) di], &fr, &tot);
        size_t mb = cfg.vram_budget_mb;
        if (!cfg.gpus.empty() && cfg.gpus[0].budget_mb != VRAM_BUDGET_AUTO) mb = cfg.gpus[0].budget_mb;
        budget = mb > 0 ? mb * 1024ull * 1024ull : fr;
        fprintf(stderr, "nemochonk: GPU %s (%zu MB free, budget %zu MB)\n",
                ggml_backend_dev_description(devs[(size_t) di]), fr >> 20, budget >> 20);
    }
    cpu = ggml_backend_cpu_init();
    int nth = cfg.n_threads > 0 ? cfg.n_threads : (int) std::thread::hardware_concurrency() / 2;
    if (nth <= 0) nth = 4;
    ggml_backend_cpu_set_n_threads(cpu, nth);
    {
        ggml_threadpool_params tpp = ggml_threadpool_params_default(nth);
        cpu_tp = ggml_threadpool_new(&tpp);
        if (cpu_tp) ggml_backend_cpu_set_threadpool(cpu, cpu_tp);
    }
    if (!gpu) fprintf(stderr, "nemochonk: CPU only (%d threads)\n", nth);

    // ---- state sizes ----
    n_ctx = pad_to(cfg.n_ctx > 0 ? cfg.n_ctx : 4096, KV_PAD);
    const int n_main = (int) hp.n_main();
    size_t st_bytes = 0;
    int n_attn = 0;
    for (int il = 0; il < n_main; ++il) {
        if (is_attn(il)) {
            ++n_attn;
            st_bytes += (size_t) n_ctx * (2 * n_hd + np.idx_head_dim) * 2;
        } else {
            st_bytes += (size_t) (hp.ssm_d_conv - 1) * gdp_ch * 4 + (size_t) gdp_d * gdp_d * gdp_h * 4;
        }
    }

    model.set_embd_q8(cfg.embd_q8);
    ggml_backend_t mb = main_backend();
    const size_t wbytes  = model.weight_bytes(mb);
    const size_t reserve = 1024ull << 20;   // compute buffers
    offload = gpu && wbytes + st_bytes + reserve > budget;
    fprintf(stderr, "nemochonk: weights %zu MB, state %zu MB (%d attention layers x %d tokens)%s\n",
            wbytes >> 20, st_bytes >> 20, n_attn, n_ctx,
            offload ? " -> routed experts stay in RAM (run on the CPU)" : "");
    if (offload && wbytes - model.offloaded_expert_bytes() + st_bytes + reserve > budget)
        throw std::runtime_error("nemochonk: even without the experts the weights and state need "
                                 + std::to_string((wbytes - model.offloaded_expert_bytes() + st_bytes + reserve) >> 20)
                                 + " MB of VRAM; lower --n-ctx or run with --cpu");

    if (offload) {
        ggml_backend_dev_t gdev = ggml_backend_get_device(gpu);
        ggml_backend_buffer_type_t host_bt = ggml_backend_dev_host_buffer_type(gdev);
        if (!host_bt) host_bt = ggml_backend_cpu_buffer_type();
        model.load_weights_split(gpu, host_bt, wbufs_gpu, wbufs_cpu);
    } else {
        model.load_weights(mb);   // Model owns the buffer
    }

    // ---- state buffers ----
    ggml_init_params p{};
    p.mem_size = ggml_tensor_overhead() * (size_t) (hp.n_layer * 5 + 4);
    p.no_alloc = true;
    st_ctx = ggml_init(p);
    k_l.assign(hp.n_layer, nullptr); v_l = k_l; ik_l = k_l; conv_l = k_l; ssm_l = k_l;
    for (int il = 0; il < n_main; ++il) {
        if (is_attn(il)) {
            k_l[il]  = ggml_new_tensor_2d(st_ctx, GGML_TYPE_F16, n_hd, n_ctx);
            v_l[il]  = ggml_new_tensor_2d(st_ctx, GGML_TYPE_F16, n_hd, n_ctx);
            ik_l[il] = ggml_new_tensor_2d(st_ctx, GGML_TYPE_F16, np.idx_head_dim, n_ctx);
        } else {
            conv_l[il] = ggml_new_tensor_2d(st_ctx, GGML_TYPE_F32, hp.ssm_d_conv - 1, gdp_ch);
            ssm_l[il]  = ggml_new_tensor_4d(st_ctx, GGML_TYPE_F32, gdp_d, gdp_d, gdp_h, 1);
        }
    }
    st_buf = ggml_backend_alloc_ctx_tensors(st_ctx, mb);
    if (!st_buf) throw std::runtime_error("nemochonk: cannot allocate the KV / recurrent state");
    ggml_backend_buffer_clear(st_buf, 0);

    // ---- scheduler: experts in host memory run on the CPU backend ----
    std::vector<ggml_backend_t> bes;
    if (gpu) bes.push_back(gpu);
    bes.push_back(cpu);
    sched = ggml_backend_sched_new(bes.data(), nullptr, (int) bes.size(), GRAPH_NODES, false, true);

    if (cfg.use_mtp) fprintf(stderr, "nemochonk: --mtp is not implemented yet, decoding without it\n");
}

// ---------------------------------------------------------------------------
// graph pieces
// ---------------------------------------------------------------------------

// sum_s w[s] * stream[s], then RMSNorm with the block's norm weight
ggml_tensor * NemoEngine::Impl::hc_read(Gr & g, ggml_tensor * w, ggml_tensor * norm) {
    ggml_tensor * sum = ggml_mul_mat(g.ctx, w, g.streams);   // [1, n_embd * T]
    sum = ggml_reshape_2d(g.ctx, sum, n_embd, g.T);
    return ggml_mul(g.ctx, ggml_rms_norm(g.ctx, sum, hp.rms_eps), norm);
}

// streams = mix . streams + w (x) update   (mix is the diagonal retention)
void NemoEngine::Impl::hc_write(Gr & g, ggml_tensor * mix, ggml_tensor * w, ggml_tensor * update) {
    ggml_context * ctx = g.ctx;
    ggml_tensor * w2 = ggml_reshape_2d(ctx, w, 1, n_stream);
    ggml_tensor * u  = ggml_reshape_2d(ctx, ggml_cont(ctx, update), 1, (int64_t) n_embd * g.T);
    g.streams = ggml_add(ctx, ggml_mul_mat(ctx, mix, g.streams), ggml_mul_mat(ctx, w2, u));
}

// relu(c * tanh(x / c))^2
ggml_tensor * NemoEngine::Impl::relu2(Gr & g, ggml_tensor * x) {
    const float c = np.relu_clamp;
    if (c > 0) x = ggml_scale(g.ctx, ggml_tanh(g.ctx, ggml_scale(g.ctx, x, 1.0f / c)), c);
    return ggml_sqr(g.ctx, ggml_relu(g.ctx, x));
}

ggml_tensor * NemoEngine::Impl::dense(Gr & g, int il, ggml_tensor * x) {
    ggml_tensor * h = relu2(g, ggml_mul_mat(g.ctx, W("blk.%d.ffn_up.weight", il), x));
    return ggml_mul_mat(g.ctx, W("blk.%d.ffn_down.weight", il), h);
}

// Lightning indexer: write this batch's indexer keys, and once more tokens are
// cached than the top-k keeps, turn the causal mask into "the top-k cells only".
ggml_tensor * NemoEngine::Impl::indexer_mask(Gr & g, int il, ggml_tensor * x) {
    ggml_context * ctx = g.ctx;
    const int dim = (int) np.idx_head_dim, heads = (int) np.idx_n_head, T = g.T;

    ggml_tensor * k = ggml_mul_mat(ctx, W("blk.%d.indexer.attn_k.weight", il), x);   // [dim, T]
    k = ggml_norm(ctx, k, np.norm_eps);
    k = ggml_add(ctx, ggml_mul(ctx, k, W("blk.%d.indexer.k_norm.weight", il)), W("blk.%d.indexer.k_norm.bias", il));
    ggml_build_forward_expand(g.gf, ggml_set_rows(ctx, ik_l[il], k, g.kv_idx));

    if (n_past + T <= (int) np.idx_top_k) return g.mask;

    ggml_tensor * keys = ggml_view_4d(ctx, ik_l[il], dim, 1, g.n_kv, 1,
            ik_l[il]->nb[1], ik_l[il]->nb[1], ik_l[il]->nb[1] * (size_t) g.n_kv, 0);
    ggml_tensor * q = ggml_norm(ctx, x, np.norm_eps);
    q = ggml_add(ctx, ggml_mul(ctx, q, W("blk.%d.indexer.q_norm.weight", il)), W("blk.%d.indexer.q_norm.bias", il));
    q = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, W("blk.%d.indexer.attn_q_b.weight", il), q), dim, heads, T, 1);
    ggml_tensor * w = ggml_scale(ctx, ggml_mul_mat(ctx, W("blk.%d.indexer.proj.weight", il), x),
                                 1.0f / sqrtf((float) (dim * heads)));
    w = ggml_reshape_4d(ctx, w, heads, T, 1, 1);

    ggml_tensor * scores = ggml_lightning_indexer(ctx, q, keys, w, g.mask);   // [n_kv, T]
    ggml_tensor * top = ggml_top_k(ctx, scores, (int) np.idx_top_k);         // [top_k, T]
    top = ggml_reshape_4d(ctx, top, top->ne[0], T, 1, 1);
    return ggml_top_k_mask(ctx, g.mask, top, nullptr, nullptr, nullptr);
}

// multi-query attention, no RoPE, no QK norm
ggml_tensor * NemoEngine::Impl::mqa(Gr & g, int il, ggml_tensor * x) {
    ggml_context * ctx = g.ctx;
    const int T = g.T;
    ggml_tensor * q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, W("blk.%d.attn_q.weight", il), x), n_hd, n_head, T);
    ggml_tensor * k = ggml_mul_mat(ctx, W("blk.%d.attn_k.weight", il), x);   // [n_hd, T]
    ggml_tensor * v = ggml_mul_mat(ctx, W("blk.%d.attn_v.weight", il), x);

    // through an index tensor, not a view at n_past: the graph stays the same
    // from token to token, so the CUDA backend can replay it
    ggml_build_forward_expand(g.gf, ggml_set_rows(ctx, k_l[il], k, g.kv_idx));
    ggml_build_forward_expand(g.gf, ggml_set_rows(ctx, v_l[il], v, g.kv_idx));

    ggml_tensor * mask = indexer_mask(g, il, x);

    ggml_tensor * Kc = ggml_view_3d(ctx, k_l[il], n_hd, g.n_kv, 1, k_l[il]->nb[1], k_l[il]->nb[1] * (size_t) g.n_kv, 0);
    ggml_tensor * Vc = ggml_view_3d(ctx, v_l[il], n_hd, g.n_kv, 1, v_l[il]->nb[1], v_l[il]->nb[1] * (size_t) g.n_kv, 0);
    ggml_tensor * Qf = ggml_permute(ctx, q, 0, 2, 1, 3);                   // [n_hd, T, n_head]
    ggml_tensor * r  = ggml_flash_attn_ext(ctx, Qf, Kc, Vc, mask, 1.0f / sqrtf((float) n_hd), 0.0f, 0.0f);
    r = ggml_reshape_2d(ctx, r, n_hd * n_head, T);                          // r: [n_hd, n_head, T]
    return ggml_mul_mat(ctx, W("blk.%d.attn_output.weight", il), r);
}

// Gated DeltaProduct: r Householder updates per token, run as r steps of the
// gated delta net. q is read on the last step only and the decay applies on
// the first; v (64 wide) is zero-padded to the kernel's square 128 state.
ggml_tensor * NemoEngine::Impl::gdp(Gr & g, int il, ggml_tensor * x) {
    ggml_context * ctx = g.ctx;
    const int h = gdp_h, d = gdp_d, v = gdp_v, r = gdp_r, T = g.T, ch = gdp_ch;
    const int kc = (int) hp.ssm_d_conv;

    ggml_tensor * qkv = ggml_concat(ctx, ggml_mul_mat(ctx, W("blk.%d.attn_q.weight", il), x),
                                         ggml_mul_mat(ctx, W("blk.%d.attn_k.weight", il), x), 0);
    qkv = ggml_concat(ctx, qkv, ggml_mul_mat(ctx, W("blk.%d.attn_v.weight", il), x), 0);   // [ch, T]

    // causal conv over the last kc-1 inputs kept in the state
    ggml_tensor * conv_in = ggml_concat(ctx, conv_l[il], ggml_transpose(ctx, qkv), 0);     // [kc-1+T, ch]
    ggml_build_forward_expand(g.gf, ggml_cpy(ctx,
            ggml_view_2d(ctx, conv_in, kc - 1, ch, conv_in->nb[1], (size_t) T * ggml_element_size(conv_in)),
            conv_l[il]));
    ggml_tensor * mixed = ggml_silu(ctx, ggml_ssm_conv(ctx, ggml_reshape_3d(ctx, conv_in, kc - 1 + T, ch, 1),
                                                       W("blk.%d.ssm_conv1d.weight", il)));   // [ch, T, 1]
    const size_t es = ggml_element_size(mixed);
    auto part = [&](int64_t off, int64_t width, int64_t steps) {
        return ggml_view_4d(ctx, mixed, width, h, steps, T,
                            width * es, width * h * es, mixed->nb[1], (size_t) off * es);
    };
    auto l2 = [&](ggml_tensor * t) {
        const float n = (float) t->ne[0];
        return ggml_scale(ctx, ggml_rms_norm(ctx, t, 1e-6f / n), 1.0f / sqrtf(n));
    };
    ggml_tensor * q     = l2(part(0, d, 1));                     // [d, h, 1, T]
    ggml_tensor * k     = l2(part((int64_t) h * d, d, r));       // [d, h, r, T]
    ggml_tensor * value = part((int64_t) h * d * (1 + r), v, r); // [v, h, r, T]

    ggml_tensor * beta = ggml_sigmoid(ctx, ggml_mul_mat(ctx, W("blk.%d.ssm_beta.weight", il), x));   // [h*r, T]
    ggml_tensor * gate = ggml_softplus(ctx, ggml_add(ctx, ggml_mul_mat(ctx, W("blk.%d.ssm_alpha.weight", il), x),
                                                     W("blk.%d.ssm_dt.bias", il)));
    gate = ggml_mul(ctx, gate, W("blk.%d.ssm_a.weight", il));                                          // [h, T]
    if (np.decay_min < 0.0f) gate = ggml_clamp(ctx, gate, np.decay_min, 0.0f);

    q     = ggml_pad_ext(ctx, q, 0, 0, 0, 0, r - 1, 0, 0, 0);                    // read on the last update
    gate  = ggml_pad(ctx, ggml_reshape_3d(ctx, gate, h, 1, T), 0, r - 1, 0, 0);  // decay on the first
    value = ggml_pad(ctx, value, d - v, 0, 0, 0);                                // square state

    ggml_tensor * s_in = ggml_reshape_4d(ctx, ssm_l[il], d, d, h, 1);
    ggml_tensor * res = ggml_gated_delta_net(ctx,
            ggml_reshape_4d(ctx, ggml_cont(ctx, q), d, h, (int64_t) T * r, 1),
            ggml_reshape_4d(ctx, ggml_cont(ctx, k), d, h, (int64_t) T * r, 1),
            ggml_reshape_4d(ctx, ggml_cont(ctx, value), d, h, (int64_t) T * r, 1),
            ggml_reshape_4d(ctx, ggml_cont(ctx, gate), 1, h, (int64_t) T * r, 1),
            ggml_reshape_4d(ctx, beta, 1, h, (int64_t) T * r, 1), s_in, /*K=*/1);
    const size_t fs = ggml_element_size(res);
    ggml_tensor * new_state = ggml_view_4d(ctx, res, d, d, h, 1, d * fs, (size_t) d * d * fs, (size_t) d * d * h * fs,
                                           (size_t) d * h * T * r * fs);
    ggml_build_forward_expand(g.gf, ggml_cpy(ctx, new_state, ssm_l[il]));

    // the last update's output, first v of its d channels
    ggml_tensor * out = ggml_view_3d(ctx, res, v, h, T, d * fs, (size_t) r * d * h * fs, (size_t) (r - 1) * d * h * fs);
    out = ggml_cont_2d(ctx, out, (int64_t) v * h, T);
    out = ggml_mul(ctx, out, ggml_silu(ctx, ggml_mul_mat(ctx, W("blk.%d.attn_gate.weight", il), x)));
    out = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, out, v, h, T), hp.rms_eps);
    out = ggml_mul(ctx, ggml_reshape_2d(ctx, out, (int64_t) v * h, T), W("blk.%d.ssm_norm.weight", il));
    return ggml_mul_mat(ctx, W("blk.%d.attn_output.weight", il), out);
}

// Latent MoE. The router and the latent projection read `routed` (the residual
// before the mixer); the shared expert reads `x` (after it).
ggml_tensor * NemoEngine::Impl::moe(Gr & g, int il, ggml_tensor * x, ggml_tensor * routed) {
    ggml_context * ctx = g.ctx;
    const int T = g.T, n_exp = (int) hp.n_expert, n_used = (int) hp.n_expert_used;
    const int L = (int) np.moe_latent;

    ggml_tensor * logits = ggml_mul_mat(ctx, W("blk.%d.ffn_gate_inp.weight", il), routed);   // [n_exp, T]
    ggml_tensor * latent = ggml_mul_mat(ctx, W("blk.%d.ffn_latent_down.weight", il), routed); // [L, T]

    ggml_tensor * probs = ggml_sigmoid(ctx, logits);
    ggml_tensor * sel_p = ggml_add(ctx, np.bias_on_logits ? logits : probs, W("blk.%d.exp_probs_b.bias", il));
    ggml_tensor * sel   = ggml_argsort_top_k(ctx, sel_p, n_used);                                // [n_used, T]
    ggml_tensor * wts   = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, n_exp, T), sel);     // [1, n_used, T]
    if (hp.expert_weights_norm) {
        ggml_tensor * w2  = ggml_reshape_2d(ctx, wts, n_used, T);
        ggml_tensor * sum = ggml_clamp(ctx, ggml_sum_rows(ctx, w2), 6.103515625e-5f, INFINITY);
        wts = ggml_reshape_3d(ctx, ggml_div(ctx, w2, sum), 1, n_used, T);
    }
    if (hp.expert_weights_scale != 0.0f && hp.expert_weights_scale != 1.0f)
        wts = ggml_scale(ctx, wts, hp.expert_weights_scale);

    ggml_tensor * up = ggml_mul_mat_id(ctx, W("blk.%d.ffn_up_exps.weight", il),
                                       ggml_reshape_3d(ctx, latent, L, 1, T), sel);             // [F, n_used, T]
    ggml_tensor * dn = ggml_mul_mat_id(ctx, W("blk.%d.ffn_down_exps.weight", il), relu2(g, up), sel);   // [L, n_used, T]
    dn = ggml_mul(ctx, dn, wts);
    ggml_tensor * sum = ggml_view_2d(ctx, dn, L, T, dn->nb[2], 0);
    for (int i = 1; i < n_used; ++i)
        sum = ggml_add(ctx, sum, ggml_view_2d(ctx, dn, L, T, dn->nb[2], (size_t) i * dn->nb[1]));
    sum = ggml_mul(ctx, ggml_rms_norm(ctx, sum, hp.rms_eps), W("blk.%d.ffn_routed_norm.weight", il));

    ggml_tensor * shared = ggml_mul_mat(ctx, W("blk.%d.ffn_down_shexp.weight", il),
                                        relu2(g, ggml_mul_mat(ctx, W("blk.%d.ffn_up_shexp.weight", il), x)));
    return ggml_add(ctx, shared, ggml_mul_mat(ctx, W("blk.%d.ffn_latent_up.weight", il), sum));
}

// One forward over T tokens at n_past. Logits of the last token when asked.
// `base`: index of toks[0] in the decode() call, which the overrides count from.
void NemoEngine::Impl::forward(const int32_t * toks, int T, bool want_logits, int base) {
    if (n_past + T > n_ctx) throw std::runtime_error("nemochonk: context overflow");
    using clk = std::chrono::steady_clock;
    static const bool prof = getenv("NEMO_PROF") != nullptr;
    const auto t0 = clk::now();
    Gr g;
    g.T    = T;
    g.n_kv = std::min(pad_to(n_past + T, KV_PAD), n_ctx);

    ggml_init_params p{};
    // One buffer for every graph's metadata: a rebuilt graph then has its
    // tensors at the same addresses, which is what CUDA graph reuse compares.
    p.mem_size = ggml_tensor_overhead() * GRAPH_NODES + ggml_graph_overhead_custom(GRAPH_NODES, false);
    if (meta_buf.size() < p.mem_size) meta_buf.resize(p.mem_size);
    p.mem_buffer = meta_buf.data();
    p.no_alloc = true;
    g.ctx = ggml_init(p);
    g.gf  = ggml_new_graph_custom(g.ctx, GRAPH_NODES, false);
    ggml_context * ctx = g.ctx;

    ggml_tensor * inp_tok = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    ggml_set_input(inp_tok); ggml_set_name(inp_tok, "inp_tokens");
    g.mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, g.n_kv, T);
    ggml_set_input(g.mask); ggml_set_name(g.mask, "inp_mask");
    g.kv_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, T);
    ggml_set_input(g.kv_idx); ggml_set_name(g.kv_idx, "inp_kv_idx");

    ggml_tensor * x = ggml_get_rows(ctx, model.tok_embd_rows(), inp_tok);   // [n_embd, T]
    // image embeddings: x * keep + img, both host-filled (keep 0 where an image is)
    std::vector<float> img_host, keep_host;
    ggml_tensor * inp_img = nullptr, * inp_keep = nullptr;
    for (const auto & o : ovr) {
        const int a = std::max(o.first, base), b = std::min(o.first + o.count, base + T);
        if (a >= b) continue;
        if (img_host.empty()) { img_host.assign((size_t) n_embd * T, 0.0f); keep_host.assign((size_t) T, 1.0f); }
        for (int i = a; i < b; ++i) {
            std::copy_n(o.data + (size_t) (i - o.first) * n_embd, n_embd, &img_host[(size_t) (i - base) * n_embd]);
            keep_host[(size_t) (i - base)] = 0.0f;
        }
    }
    if (!img_host.empty()) {
        inp_img  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, T);
        inp_keep = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, T);
        ggml_set_input(inp_img); ggml_set_input(inp_keep);
        x = ggml_add(ctx, ggml_mul(ctx, x, inp_keep), inp_img);
    }
    g.streams = ggml_repeat_4d(ctx, ggml_reshape_2d(ctx, x, 1, (int64_t) n_embd * T),
                               n_stream, (int64_t) n_embd * T, 1, 1);

    for (int il = 0; il < (int) hp.n_main(); ++il) {
        const bool has_moe = np.n_ff_exp[(size_t) il] > 0;
        const bool has_ffn = has_moe || np.n_ff[(size_t) il] > 0;
        ggml_tensor * cur = hc_read(g, W("blk.%d.hc_attn_read.weight", il), W("blk.%d.attn_norm.weight", il));
        ggml_tensor * routed = has_moe ? hc_read(g, W("blk.%d.hc_moe_read.weight", il),
                                                 W("blk.%d.ffn_pre_exp_norm.weight", il)) : nullptr;
        cur = is_attn(il) ? mqa(g, il, cur) : gdp(g, il, cur);
        hc_write(g, W("blk.%d.hc_attn_mix.weight", il), W("blk.%d.hc_attn_write.weight", il), cur);
        if (has_ffn) {
            cur = hc_read(g, W("blk.%d.hc_ffn_read.weight", il), W("blk.%d.ffn_norm.weight", il));
            cur = has_moe ? moe(g, il, cur, routed) : dense(g, il, cur);
            hc_write(g, W("blk.%d.hc_ffn_mix.weight", il), W("blk.%d.hc_ffn_write.weight", il), cur);
        }
    }

    ggml_tensor * out = nullptr;
    if (want_logits) {
        // the last token's columns of the streams only
        Gr last = g;
        last.T = 1;
        last.streams = ggml_cont(ctx, ggml_view_2d(ctx, g.streams, n_stream, n_embd, g.streams->nb[1],
                                                   (size_t) n_embd * (T - 1) * g.streams->nb[1]));
        ggml_tensor * h = hc_read(last, W("hc_head_read.weight"), W("output_norm.weight"));
        out = ggml_mul_mat(ctx, W("output.weight"), h);
        ggml_set_name(out, "logits");
        ggml_set_output(out);
        ggml_build_forward_expand(g.gf, out);
    } else {
        // keep the last layer's writes in the graph
        ggml_build_forward_expand(g.gf, g.streams);
    }

    const auto t1 = clk::now();
    ggml_backend_sched_reset(sched);
    if (!ggml_backend_sched_alloc_graph(sched, g.gf)) {
        ggml_free(ctx);
        throw std::runtime_error("nemochonk: cannot allocate the compute graph");
    }

    ggml_backend_tensor_set(inp_tok, toks, 0, (size_t) T * sizeof(int32_t));
    if (inp_img) {
        ggml_backend_tensor_set(inp_img, img_host.data(), 0, img_host.size() * sizeof(float));
        ggml_backend_tensor_set(inp_keep, keep_host.data(), 0, keep_host.size() * sizeof(float));
    }
    {
        std::vector<int64_t> rows((size_t) T);
        for (int t = 0; t < T; ++t) rows[(size_t) t] = n_past + t;
        ggml_backend_tensor_set(g.kv_idx, rows.data(), 0, rows.size() * sizeof(int64_t));
    }
    {
        std::vector<ggml_fp16_t> m((size_t) g.n_kv * T);
        const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < g.n_kv; ++j)
                m[(size_t) t * g.n_kv + j] = j <= n_past + t ? zero : ninf;
        ggml_backend_tensor_set(g.mask, m.data(), 0, m.size() * sizeof(ggml_fp16_t));
    }

    // NEMO_PROF=3: time per backend, synchronizing at every split boundary
    struct SplitProf {
        ggml_backend_sched_t sched; ggml_backend_t cpu;
        std::unordered_set<const ggml_tensor *> ends;
        clk::time_point last; double ms_cpu = 0, ms_gpu = 0;
    } sp{ sched, cpu, {}, {}, 0, 0 };
    const bool split_prof = prof && getenv("NEMO_PROF")[0] == '3' && T == 1;
    if (split_prof) {
        const int nn = ggml_graph_n_nodes(g.gf);
        for (int i = 0; i + 1 < nn; ++i)
            if (ggml_backend_sched_get_tensor_backend(sched, ggml_graph_node(g.gf, i)) !=
                ggml_backend_sched_get_tensor_backend(sched, ggml_graph_node(g.gf, i + 1)))
                sp.ends.insert(ggml_graph_node(g.gf, i));
        sp.ends.insert(ggml_graph_node(g.gf, nn - 1));
        ggml_backend_sched_set_eval_callback(sched, [](ggml_tensor * t, bool ask, void * ud) -> bool {
            auto & s = *(SplitProf *) ud;
            if (ask) return s.ends.count(t) > 0;
            const auto now = clk::now();
            const double d = std::chrono::duration<double, std::milli>(now - s.last).count();
            (ggml_backend_sched_get_tensor_backend(s.sched, t) == s.cpu ? s.ms_cpu : s.ms_gpu) += d;
            s.last = now;
            return true;
        }, &sp);
    }
    const auto t2 = clk::now();
    sp.last = t2;
    if (ggml_backend_sched_graph_compute(sched, g.gf) != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        throw std::runtime_error("nemochonk: graph compute failed");
    }
    if (prof && getenv("NEMO_PROF")[0] == '2' && T == 1) {
        // which ops the scheduler put on the CPU, for one MoE layer's worth
        int shown = 0;
        for (int i = 0; i < ggml_graph_n_nodes(g.gf) && shown < 40; ++i) {
            ggml_tensor * nd = ggml_graph_node(g.gf, i);
            if (ggml_backend_sched_get_tensor_backend(sched, nd) != cpu) continue;
            if (nd->op == GGML_OP_VIEW || nd->op == GGML_OP_RESHAPE || nd->op == GGML_OP_PERMUTE || nd->op == GGML_OP_TRANSPOSE) continue;
            fprintf(stderr, "  cpu #%d %s [%lld,%lld,%lld] src0=%s\n", i, ggml_op_desc(nd),
                    (long long) nd->ne[0], (long long) nd->ne[1], (long long) nd->ne[2],
                    nd->src[0] ? nd->src[0]->name : "-");
            ++shown;
        }
    }
    if (split_prof) {
        ggml_backend_sched_set_eval_callback(sched, nullptr, nullptr);
        fprintf(stderr, "[nemo split time: gpu %.2f ms (incl. copies) cpu %.2f ms]\n", sp.ms_gpu, sp.ms_cpu);
    }
    if (prof) {
        ggml_backend_sched_synchronize(sched);
        const auto t3 = clk::now();
        auto ms = [](clk::duration d) { return std::chrono::duration<double, std::milli>(d).count(); };
        fprintf(stderr, "[nemo T=%d nodes=%d splits=%d copies=%d | build %.2f alloc+inputs %.2f compute %.2f ms]\n",
                T, ggml_graph_n_nodes(g.gf), ggml_backend_sched_get_n_splits(sched), ggml_backend_sched_get_n_copies(sched),
                ms(t1 - t0), ms(t2 - t1), ms(t3 - t2));
    }
    if (out) {
        logits.resize((size_t) hp.n_vocab);
        ggml_backend_tensor_get(out, logits.data(), 0, logits.size() * sizeof(float));
    }
    n_past += T;
    kv_toks.insert(kv_toks.end(), toks, toks + T);
    ggml_free(ctx);
}

// ---------------------------------------------------------------------------
// public
// ---------------------------------------------------------------------------

NemoEngine::NemoEngine(Model & model, const RuntimeConfig & cfg) : impl_(std::make_unique<Impl>(model, cfg)) {
    impl_->init();
}
NemoEngine::~NemoEngine() = default;

const std::vector<float> & NemoEngine::decode(const std::vector<int32_t> & tokens) {
    if (tokens.empty()) throw std::runtime_error("decode: empty tokens");
    const int n = (int) tokens.size();
    for (int i = 0; i < n; i += UBATCH) {
        const int t = std::min(UBATCH, n - i);
        impl_->forward(tokens.data() + i, t, i + t >= n, i);
        if (impl_->progress_cb && n > 1) impl_->progress_cb(i + t, n);
    }
    impl_->ovr.clear();
    return impl_->logits;
}

void NemoEngine::prefill(const std::vector<int32_t> & tokens) {
    const int n = (int) tokens.size();
    for (int i = 0; i < n; i += UBATCH) {
        const int t = std::min(UBATCH, n - i);
        impl_->forward(tokens.data() + i, t, false, i);
        if (impl_->progress_cb) impl_->progress_cb(i + t, n);
    }
    impl_->ovr.clear();
}

void NemoEngine::reset() {
    impl_->n_past = 0;
    impl_->kv_toks.clear();
    ggml_backend_buffer_clear(impl_->st_buf, 0);   // the recurrent state must start at zero
}

void NemoEngine::set_embd_overrides(std::vector<Runtime::EmbdOverride> ovr) {
    impl_->ovr = std::move(ovr);   // the data must stay valid until the next decode / prefill returns
}

// No prompt checkpoints yet: the recurrent state cannot be truncated, so a
// rewind is only possible to where it already is.
void NemoEngine::snapshot_ckpt() {}
int  NemoEngine::best_ckpt(int n) const { return n == impl_->n_past ? n : -1; }
int  NemoEngine::rewind_to(int n) { return n == impl_->n_past ? n : -1; }
int  NemoEngine::n_past() const { return impl_->n_past; }
const std::vector<int32_t> & NemoEngine::kv_tokens() const { return impl_->kv_toks; }
void NemoEngine::set_progress_cb(std::function<void(int, int)> cb) { impl_->progress_cb = std::move(cb); }

void NemoEngine::generate_spec(const std::vector<int32_t> &, int, int, const std::function<bool(int32_t)> &,
                               int32_t *, bool) {
    throw std::runtime_error("nemochonk: MTP is not implemented yet");
}

} // namespace questwend
