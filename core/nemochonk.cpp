// NemoChonk engine. See nemochonk.h for the architecture; the graph pieces are
// named after their llama.cpp counterparts in src/models/nemochonk.cpp.

#include "nemochonk.h"
#include "expert_cache.h"
#include "hybrid_experts.h"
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
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace questwend {

namespace {

constexpr int GRAPH_NODES = 32768;
constexpr int UBATCH      = 512;   // prefill chunk
constexpr int KV_PAD      = 256;   // attention reads the cache in multiples of this
constexpr int MAX_DRAFT   = 3;     // MTP drafts per verify step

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
    // The last small graph (a decode, an MTP verify), kept allocated: the next
    // forward with the same shape only sets its inputs and computes it again
    // (as llama.cpp's graph reuse). Any other graph resets the scheduler and
    // bumps sched_epoch. A graph's shape: T, the cache length it attends, the
    // indexer on or off, the attention mode and which outputs it makes.
    struct Kept {
        ggml_context * ctx = nullptr;
        ggml_cgraph * gf = nullptr;
        ggml_tensor * inp_tok = nullptr, * inp_h = nullptr, * mask = nullptr, * kv_idx = nullptr;
        ggml_tensor * out = nullptr, * h_out = nullptr;
        int T = 0, n_kv = 0, attn_mode = -1;
        unsigned outs = 0;
        bool idx_on = false, ok = false;
        uint64_t epoch = 0;
        bool same(int T_, int n_kv_, bool idx_on_, int attn_mode_, unsigned outs_, uint64_t epoch_) const {
            return ok && T == T_ && n_kv == n_kv_ && idx_on == idx_on_ && attn_mode == attn_mode_ &&
                   outs == outs_ && epoch == epoch_;
        }
    } kept;
    uint64_t sched_epoch = 0;
    // MTP graphs and rollback copies run on schedulers of their own, so that a
    // speculative step leaves the trunk's verify graph allocated. One per
    // entry count T (1..MAX_DRAFT+1, each keeping its last graph), [0] for
    // longer prompt chunks; rb for rollback.
    struct Slot {
        ggml_backend_sched_t sched = nullptr;
        std::vector<uint8_t> meta;
        Kept kept;
    };
    std::vector<Slot> mtp_slots;
    ggml_backend_sched_t sched_rb = nullptr;
    ggml_backend_sched_t new_sched();
    std::vector<Runtime::EmbdOverride> ovr;   // image embeddings for the next decode / prefill

    // ---- offload: the routed experts stay in RAM; a VRAM cache holds the
    // ones in use and the CPU computes the rest (HybridExperts). The forward
    // then runs layer by layer: a segment up to the router, the experts, and
    // the routed sum's tail at the head of the next segment (the sum is
    // normalised, so the CPU's share has to be in it first).
    std::unique_ptr<ExpertCache>   ecache;
    std::unique_ptr<HybridExperts> hx;
    ggml_context *        hy_ctx = nullptr;
    ggml_backend_buffer_t hy_buf = nullptr;
    ggml_tensor * h_streams = nullptr;   // [n_stream, n_embd * UBATCH] the residual streams between segments
    ggml_tensor * c_lat  = nullptr;      // [L, UBATCH] the experts' input (latent)
    ggml_tensor * c_part = nullptr;      // [L, UBATCH] the GPU's share of the routed sum
    ggml_tensor * c_corr = nullptr;      // [L, UBATCH] the CPU's share
    ggml_tensor * c_sh   = nullptr;      // [n_embd, UBATCH] the shared expert's output
    ggml_context * hv_ctx = nullptr;     // per-T views of c_lat / c_part (HybridExperts keys its graphs on them)
    std::map<int, std::pair<ggml_tensor *, ggml_tensor *>> hv;
    std::vector<uint8_t> seg_meta;
    // a decode token's layer graphs, kept: built and allocated once (on the
    // GPU directly), recomputed with new inputs (attention: per KV_PAD bucket)
    struct SegKeep {
        std::vector<uint8_t> meta;
        ggml_context * ctx = nullptr;
        ggml_cgraph *  gf  = nullptr;
        ggml_gallocr_t ga  = nullptr;
        ggml_tensor * mask = nullptr, * kv_idx = nullptr, * sel = nullptr, * wts = nullptr;
        int n_kv = 0, attn_mode = -1;
        bool idx_on = false, snap = false;
    };
    std::vector<SegKeep> seg_keep;   // [(T - 1) * n_main + il], T <= MAX_DRAFT + 1
    void free_seg(SegKeep & k) {
        if (k.ga)  ggml_gallocr_free(k.ga);
        if (k.ctx) ggml_free(k.ctx);
        k.ga = nullptr; k.ctx = nullptr; k.gf = nullptr;
    }
    // pinned host copies of what crosses per layer: queued copies, one wait
    ggml_backend_buffer_t hpin_buf = nullptr;
    int32_t * h_sel = nullptr;     // [n_used, pf_chunk]
    float *   h_w = nullptr;       // [n_used, pf_chunk]
    float *   h_lat = nullptr;     // [L, pf_chunk]
    float *   h_corr = nullptr;    // [L, pf_chunk]
    // tokens per forward in a prompt: with the experts offloaded, a layer's
    // experts cross PCIe once per forward, so it is long (layer-major, the
    // segments in UBATCH sub-chunks); UBATCH without offload
    int pf_chunk = UBATCH;
    void init_offload(size_t avail);
    void forward_hybrid(const int32_t * toks, int T, bool want_logits, int base);

    // ---- forward outputs beyond the last token's logits ----
    bool fw_all_logits = false;   // logits of every token: logits = [n_vocab, T]
    bool fw_hidden     = false;   // trunk output of every token into hid = [n_embd, T]
    bool fw_snap       = false;   // keep per-token recurrent states for rollback()
    std::vector<float> hid;

    // ---- MTP: the nextn block blk.<n_main> drafts the token after next ----
    // Its entry i pairs the trunk output h_i with the embedding of token i+1
    // and predicts token i+2; entry i sits in its own KV cache at row i.
    bool mtp = false;
    int  mtp_il = 0;
    std::vector<ggml_tensor *> conv_hist, ssm_hist;   // per GDP layer, written by fw_snap forwards
    int  snap_T = 0;                                  // T of the forward they hold
    std::vector<float>   mh;          // h at position mh_pos, for the next entry
    int                  mh_pos = -1;
    std::vector<int32_t> mq_tok;      // entries not yet written: rows mq_start.. of the MTP cache
    std::vector<float>   mq_h;
    int                  mq_start = 0;
    std::vector<float>   mtp_logits, mtp_out;   // the last entry's logits and output (chained drafts)
    std::function<int32_t(const std::vector<float> &)> spec_pick;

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
        int T = 0, n_kv = 0, pos0 = 0;   // pos0: cache row of the first token
        ggml_tensor * mask = nullptr;    // [n_kv, T] f16 causal
        ggml_tensor * kv_idx = nullptr;  // [T] i64: the cache rows this batch writes
        ggml_tensor * streams = nullptr; // [n_stream, n_embd * T]
    };
    ggml_tensor * hc_read(Gr & g, ggml_tensor * w, ggml_tensor * norm);
    void          hc_write(Gr & g, ggml_tensor * mix, ggml_tensor * w, ggml_tensor * update);
    ggml_tensor * relu2(Gr & g, ggml_tensor * x) { return relu2(g.ctx, x); }
    ggml_tensor * relu2(ggml_context * ctx, ggml_tensor * x);
    // the router: the experts picked per token, their weights, and the experts' latent input
    struct Route { ggml_tensor * sel, * wts, * latent; };
    Route route(Gr & g, int il, ggml_tensor * routed);
    ggml_tensor * moe_tail(Gr & g, int il, ggml_tensor * sum, ggml_tensor * shared);
    ggml_tensor * shared_expert(Gr & g, int il, ggml_tensor * x);
    // token embeddings into streams; image rows from ovr ([base, base+T) of the decode call)
    struct Embd { ggml_tensor * tok = nullptr, * img = nullptr, * keep = nullptr;
                  std::vector<float> img_host, keep_host; };
    ggml_tensor * embed(Gr & g, int base, Embd & e);
    void set_embd_inputs(const int32_t * toks, int T, Embd & e);
    // the outputs a forward makes (see fw_*), from the final streams
    void head(Gr & g, bool want_logits, ggml_tensor *& out, ggml_tensor *& h_out);
    ggml_tensor * mqa(Gr & g, int il, ggml_tensor * x);
    ggml_tensor * indexer_mask(Gr & g, int il, ggml_tensor * x);
    // once the indexer narrows attention to its top-k cells (NEMO_ATTN_MODE):
    // 0 the whole cache under a mask (as llama.cpp's NemoChonk graph does),
    // 1 the same flash attention told the mask keeps at most k cells per row,
    //   so the kernel compacts it and visits those only
    int attn_mode = 1;
    ggml_tensor * gdp(Gr & g, int il, ggml_tensor * x);
    ggml_tensor * moe(Gr & g, int il, ggml_tensor * x, ggml_tensor * routed);
    ggml_tensor * dense(Gr & g, int il, ggml_tensor * x);

    void forward(const int32_t * toks, int T, bool want_logits, int base = 0);
    void set_graph_inputs(Gr & g);
    void compute(Gr & g);
    void mtp_forward(const int32_t * toks, const float * h, int T, int pos0, bool want_logits);
    void mtp_push(int pos, int32_t tok, const float * h_prev);
    void mtp_flush(bool want_logits);
    void rollback(int keep);
    void ctx_bench(const char * spec);
    void generate_spec(const std::vector<int32_t> & prompt, int max_new, int n_draft,
                       const std::function<bool(int32_t)> & on_token, int32_t * out_pending,
                       bool ckpt_after_prefill);
};

NemoEngine::Impl::~Impl() {
    hx.reset();       // its graphs and the cache's pools live on the backends freed below
    for (auto & k : seg_keep) free_seg(k);
    ecache.reset();
    if (hv_ctx) ggml_free(hv_ctx);
    if (hpin_buf) ggml_backend_buffer_free(hpin_buf);
    if (hy_buf) ggml_backend_buffer_free(hy_buf);
    if (hy_ctx) ggml_free(hy_ctx);
    if (kept.ctx) ggml_free(kept.ctx);
    for (auto & sl : mtp_slots) {
        if (sl.kept.ctx) ggml_free(sl.kept.ctx);
        if (sl.sched) ggml_backend_sched_free(sl.sched);
    }
    if (sched_rb) ggml_backend_sched_free(sched_rb);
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
    mtp_il = n_main;
    if (cfg.use_mtp) {
        char nm[64]; snprintf(nm, sizeof(nm), "blk.%d.nextn.eh_proj.weight", mtp_il);
        mtp = hp.has_mtp() && model.tensor(nm) != nullptr;
        if (!mtp) fprintf(stderr, "nemochonk: --mtp: this model has no MTP block, decoding without it\n");
    }
    const size_t attn_bytes = (size_t) n_ctx * (2 * n_hd + np.idx_head_dim) * 2;
    const size_t hist_bytes = (size_t) (hp.ssm_d_conv - 1 + MAX_DRAFT + 1) * gdp_ch * 4
                            + (size_t) MAX_DRAFT * gdp_d * gdp_d * gdp_h * 4;
    size_t st_bytes = 0;
    int n_attn = 0;
    for (int il = 0; il < n_main; ++il) {
        if (is_attn(il)) {
            ++n_attn;
            st_bytes += attn_bytes;
        } else {
            st_bytes += (size_t) (hp.ssm_d_conv - 1) * gdp_ch * 4 + (size_t) gdp_d * gdp_d * gdp_h * 4;
            if (mtp) st_bytes += hist_bytes;
        }
    }
    if (mtp) st_bytes += attn_bytes;

    model.set_embd_q8(cfg.embd_q8);
    ggml_backend_t mb = main_backend();
    const size_t wbytes  = model.weight_bytes(mb);
    const size_t reserve = 1024ull << 20;   // compute buffers
    offload = gpu && wbytes + st_bytes + reserve > budget;
    fprintf(stderr, "nemochonk: weights %zu MB, state %zu MB (%d attention layers x %d tokens)%s\n",
            wbytes >> 20, st_bytes >> 20, n_attn, n_ctx,
            offload ? " -> routed experts in RAM, the ones in use cached in VRAM" : "");
    const size_t base = wbytes - model.offloaded_expert_bytes() + st_bytes + reserve;
    if (offload && base > budget)
        throw std::runtime_error("nemochonk: even without the experts the weights and state need "
                                 + std::to_string(base >> 20) + " MB of VRAM; lower --n-ctx or run with --cpu");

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
    p.mem_size = ggml_tensor_overhead() * (size_t) (hp.n_layer * 7 + 4);
    p.no_alloc = true;
    st_ctx = ggml_init(p);
    k_l.assign(hp.n_layer, nullptr); v_l = k_l; ik_l = k_l; conv_l = k_l; ssm_l = k_l;
    conv_hist = k_l; ssm_hist = k_l;
    for (int il = 0; il < n_main + (mtp ? 1 : 0); ++il) {
        if (il == mtp_il || is_attn(il)) {
            k_l[il]  = ggml_new_tensor_2d(st_ctx, GGML_TYPE_F16, n_hd, n_ctx);
            v_l[il]  = ggml_new_tensor_2d(st_ctx, GGML_TYPE_F16, n_hd, n_ctx);
            ik_l[il] = ggml_new_tensor_2d(st_ctx, GGML_TYPE_F16, np.idx_head_dim, n_ctx);
        } else {
            conv_l[il] = ggml_new_tensor_2d(st_ctx, GGML_TYPE_F32, hp.ssm_d_conv - 1, gdp_ch);
            ssm_l[il]  = ggml_new_tensor_4d(st_ctx, GGML_TYPE_F32, gdp_d, gdp_d, gdp_h, 1);
            if (mtp) {
                conv_hist[il] = ggml_new_tensor_1d(st_ctx, GGML_TYPE_F32, (int64_t) (hp.ssm_d_conv - 1 + MAX_DRAFT + 1) * gdp_ch);
                ssm_hist[il]  = ggml_new_tensor_2d(st_ctx, GGML_TYPE_F32, (int64_t) gdp_d * gdp_d * gdp_h, MAX_DRAFT);
            }
        }
    }
    st_buf = ggml_backend_alloc_ctx_tensors(st_ctx, mb);
    if (!st_buf) throw std::runtime_error("nemochonk: cannot allocate the KV / recurrent state");
    ggml_backend_buffer_clear(st_buf, 0);

    // ---- scheduler: experts in host memory run on the CPU backend ----
    sched = new_sched();
    if (offload) init_offload(budget - base);

    if (mtp) fprintf(stderr, "nemochonk: MTP draft block %d (up to %d drafts per step)\n", mtp_il, MAX_DRAFT);
    if (const char * e = getenv("NEMO_ATTN_MODE")) attn_mode = atoi(e);
    if (const char * b = getenv("NEMO_CTX_BENCH")) ctx_bench(b);
}

// NEMO_CTX_BENCH=1024,8192,...: time a one-token decode and a 512-token
// prefill chunk with the caches that deep. The cost of attention and the
// indexer depends on the depth only, so the cache rows are left as they are.
void NemoEngine::Impl::ctx_bench(const char * spec) {
    using clk = std::chrono::steady_clock;
    auto ms_since = [](clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); };
    std::vector<int32_t> toks(UBATCH, 1000);
    {
        // random cache rows, so the indexer picks scattered cells as on real text
        uint32_t seed = 12345;
        for (int il = 0; il < (int) hp.n_layer; ++il) {
            for (ggml_tensor * t : { k_l[il], v_l[il], ik_l[il] }) {
                if (!t) continue;
                std::vector<ggml_fp16_t> v((size_t) ggml_nelements(t));
                for (auto & e : v) { seed = seed * 1664525u + 1013904223u; e = ggml_fp32_to_fp16(((seed >> 9) / 8388608.0f - 0.5f) * 2.0f); }
                ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
            }
        }
    }
    for (const char * c = spec; *c; ) {
        const int depth = atoi(c);
        while (*c && *c != ',') ++c;
        if (*c == ',') ++c;
        if (depth < 0 || depth + UBATCH > n_ctx) { fprintf(stderr, "[ctx bench] %d: beyond --n-ctx\n", depth); continue; }
        // the recurrent state, so both modes start a forward from the same one
        std::vector<std::vector<uint8_t>> rs;
        auto save = [&] {
            rs.clear();
            for (int il = 0; il < (int) hp.n_main(); ++il)
                for (ggml_tensor * t : { conv_l[il], ssm_l[il] })
                    if (t) { rs.emplace_back(ggml_nbytes(t)); ggml_backend_tensor_get(t, rs.back().data(), 0, ggml_nbytes(t)); }
        };
        auto load = [&] {
            size_t i = 0;
            for (int il = 0; il < (int) hp.n_main(); ++il)
                for (ggml_tensor * t : { conv_l[il], ssm_l[il] })
                    if (t) ggml_backend_tensor_set(t, rs[i++].data(), 0, ggml_nbytes(t));
        };
        save();
        std::vector<float> ref;
        static const char * names[] = { "mask", "nkvmax" };
        for (int mode = 0; mode < 2; ++mode) {
            attn_mode = mode;
            load();
            n_past = depth;
            forward(toks.data(), 1, true);   // logits from the same state in both modes
            if (mode == 0) ref = logits;
            double diff = 0;
            if (mode > 0) for (size_t i = 0; i < ref.size(); ++i) diff = std::max(diff, (double) fabsf(ref[i] - logits[i]));
            const int am = (int) (std::max_element(logits.begin(), logits.end()) - logits.begin());
            double best = 1e30;
            for (int rep = 0; rep < 5; ++rep) {
                n_past = depth;
                const auto t0 = clk::now();
                forward(toks.data(), 1, true);
                best = std::min(best, ms_since(t0));
            }
            n_past = depth;
            auto t0 = clk::now();
            forward(toks.data(), UBATCH, false);
            const double pf = ms_since(t0);
            fprintf(stderr, "[ctx bench] %-6s depth %6d: decode %7.1f ms (%5.2f tok/s) | prefill %d tok %8.1f ms (%6.1f tok/s) | argmax %d",
                    names[mode], depth, best, 1000.0 / best, UBATCH, pf, UBATCH * 1000.0 / pf, am);
            if (mode > 0) fprintf(stderr, " max|dlogit| %.4f", diff);
            fprintf(stderr, "\n");
        }
        attn_mode = 1;
        if (const char * e = getenv("NEMO_ATTN_MODE")) attn_mode = atoi(e);
    }
    n_past = 0;
    kv_toks.clear();
    ggml_backend_buffer_clear(st_buf, 0);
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
    ggml_tensor * u  = ggml_reshape_2d(ctx, ggml_is_contiguous(update) ? update : ggml_cont(ctx, update), 1, (int64_t) n_embd * g.T);
    g.streams = ggml_add(ctx, ggml_mul_mat(ctx, mix, g.streams), ggml_mul_mat(ctx, w2, u));
}

// relu(c * tanh(x / c))^2
ggml_tensor * NemoEngine::Impl::relu2(ggml_context * ctx, ggml_tensor * x) {
    const float c = np.relu_clamp;
    if (c > 0) x = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, x, 1.0f / c)), c);
    return ggml_sqr(ctx, ggml_relu(ctx, x));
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

    if (g.pos0 + T <= (int) np.idx_top_k) return g.mask;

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
    ggml_prec_set_acc(r, GGML_PREC_F32);   // as llama.cpp's build_attn_mha
    if (attn_mode == 1 && mask != g.mask)   // a top-k mask: let the kernel compute its live cells only
        ggml_flash_attn_ext_set_n_kv_max(r, (int32_t) np.idx_top_k);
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
    const bool snap = fw_snap && T > 1;
    if (snap)   // every input window, for rollback()
        ggml_build_forward_expand(g.gf, ggml_cpy(ctx, conv_in,
                ggml_view_2d(ctx, conv_hist[il], kc - 1 + T, ch, (size_t) (kc - 1 + T) * 4, 0)));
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
            // (all contiguous already: pad and norm results)
            ggml_reshape_4d(ctx, q, d, h, (int64_t) T * r, 1),
            ggml_reshape_4d(ctx, k, d, h, (int64_t) T * r, 1),
            ggml_reshape_4d(ctx, value, d, h, (int64_t) T * r, 1),
            ggml_reshape_4d(ctx, gate, 1, h, (int64_t) T * r, 1),
            ggml_reshape_4d(ctx, beta, 1, h, (int64_t) T * r, 1), s_in, /*K=*/snap ? (int64_t) T * r : 1);
    const size_t fs = ggml_element_size(res);
    const size_t scores = (size_t) d * h * T * r * fs, slot = (size_t) d * d * h * fs;
    // flat views on both sides: the shape Metal's GATED_DELTA_NET + CPY fusion
    // matches, which then writes the state straight into the cache
    const int64_t D = (int64_t) d * d * h;
    ggml_build_forward_expand(g.gf, ggml_cpy(ctx, ggml_view_1d(ctx, res, D, scores), ggml_view_1d(ctx, ssm_l[il], D, 0)));
    if (snap) {
        // slot s is the state s kernel steps back, so the state after token j is
        // slot (T-1-j)*r; ssm_hist row k holds the one after token T-2-k
        ggml_tensor * prev = ggml_view_2d(ctx, res, (int64_t) d * d * h, T - 1, (size_t) r * slot, scores + (size_t) r * slot);
        ggml_build_forward_expand(g.gf, ggml_cpy(ctx, prev,
                ggml_view_2d(ctx, ssm_hist[il], (int64_t) d * d * h, T - 1, ssm_hist[il]->nb[1], 0)));
    }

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
NemoEngine::Impl::Route NemoEngine::Impl::route(Gr & g, int il, ggml_tensor * routed) {
    ggml_context * ctx = g.ctx;
    const int T = g.T, n_exp = (int) hp.n_expert, n_used = (int) hp.n_expert_used;

    ggml_tensor * logits = ggml_mul_mat(ctx, W("blk.%d.ffn_gate_inp.weight", il), routed);   // [n_exp, T]
    ggml_tensor * latent = ggml_mul_mat(ctx, W("blk.%d.ffn_latent_down.weight", il), routed); // [L, T]

    ggml_tensor * probs  = ggml_sigmoid(ctx, logits);
    ggml_tensor * probs3 = ggml_reshape_3d(ctx, probs, 1, n_exp, T);   // before the add: the order the backends' fused router matches
    ggml_tensor * sel_p  = ggml_add(ctx, np.bias_on_logits ? logits : probs, W("blk.%d.exp_probs_b.bias", il));
    ggml_tensor * sel    = ggml_argsort_top_k(ctx, sel_p, n_used);                                // [n_used, T]
    ggml_tensor * wts    = ggml_get_rows(ctx, probs3, sel);                                       // [1, n_used, T]
    if (hp.expert_weights_norm) {
        ggml_tensor * w2  = ggml_reshape_2d(ctx, wts, n_used, T);
        ggml_tensor * sum = ggml_clamp(ctx, ggml_sum_rows(ctx, w2), 6.103515625e-5f, INFINITY);
        wts = ggml_reshape_3d(ctx, ggml_div(ctx, w2, sum), 1, n_used, T);
    }
    if (hp.expert_weights_scale != 0.0f && hp.expert_weights_scale != 1.0f)
        wts = ggml_scale(ctx, wts, hp.expert_weights_scale);
    // the router's nodes back to back in the graph, so Metal / CUDA fuse them into one kernel
    ggml_build_forward_expand(g.gf, wts);
    return { sel, wts, latent };
}

ggml_tensor * NemoEngine::Impl::shared_expert(Gr & g, int il, ggml_tensor * x) {
    return ggml_mul_mat(g.ctx, W("blk.%d.ffn_down_shexp.weight", il),
                        relu2(g, ggml_mul_mat(g.ctx, W("blk.%d.ffn_up_shexp.weight", il), x)));
}

// the routed sum [L, T] (normalised here) back to n_embd, plus the shared expert
ggml_tensor * NemoEngine::Impl::moe_tail(Gr & g, int il, ggml_tensor * sum, ggml_tensor * shared) {
    sum = ggml_mul(g.ctx, ggml_rms_norm(g.ctx, sum, hp.rms_eps), W("blk.%d.ffn_routed_norm.weight", il));
    return ggml_add(g.ctx, shared, ggml_mul_mat(g.ctx, W("blk.%d.ffn_latent_up.weight", il), sum));
}

ggml_tensor * NemoEngine::Impl::moe(Gr & g, int il, ggml_tensor * x, ggml_tensor * routed) {
    ggml_context * ctx = g.ctx;
    const int T = g.T, n_used = (int) hp.n_expert_used;
    const int L = (int) np.moe_latent;
    const Route r = route(g, il, routed);

    ggml_tensor * up = ggml_mul_mat_id(ctx, W("blk.%d.ffn_up_exps.weight", il),
                                       ggml_reshape_3d(ctx, r.latent, L, 1, T), r.sel);          // [F, n_used, T]
    ggml_tensor * dn = ggml_mul_mat_id(ctx, W("blk.%d.ffn_down_exps.weight", il), relu2(g, up), r.sel);   // [L, n_used, T]
    dn = ggml_mul(ctx, dn, r.wts);
    ggml_tensor * sum = ggml_view_2d(ctx, dn, L, T, dn->nb[2], 0);
    for (int i = 1; i < n_used; ++i)
        sum = ggml_add(ctx, sum, ggml_view_2d(ctx, dn, L, T, dn->nb[2], (size_t) i * dn->nb[1]));
    return moe_tail(g, il, sum, shared_expert(g, il, x));
}

ggml_backend_sched_t NemoEngine::Impl::new_sched() {
    std::vector<ggml_backend_t> bes;
    if (gpu) bes.push_back(gpu);
    bes.push_back(cpu);
    return ggml_backend_sched_new(bes.data(), nullptr, (int) bes.size(), GRAPH_NODES, false, true);
}

// token embeddings, repeated into every stream; image rows replace theirs
ggml_tensor * NemoEngine::Impl::embed(Gr & g, int base, Embd & e) {
    ggml_context * ctx = g.ctx;
    const int T = g.T;
    e.tok = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    ggml_set_input(e.tok); ggml_set_name(e.tok, "inp_tokens");
    ggml_tensor * x = ggml_get_rows(ctx, model.tok_embd_rows(), e.tok);   // [n_embd, T]
    // image embeddings: x * keep + img, both host-filled (keep 0 where an image is)
    for (const auto & o : ovr) {
        const int a = std::max(o.first, base), b = std::min(o.first + o.count, base + T);
        if (a >= b) continue;
        if (e.img_host.empty()) { e.img_host.assign((size_t) n_embd * T, 0.0f); e.keep_host.assign((size_t) T, 1.0f); }
        for (int i = a; i < b; ++i) {
            std::copy_n(o.data + (size_t) (i - o.first) * n_embd, n_embd, &e.img_host[(size_t) (i - base) * n_embd]);
            e.keep_host[(size_t) (i - base)] = 0.0f;
        }
    }
    if (!e.img_host.empty()) {
        e.img  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, T);
        e.keep = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, T);
        ggml_set_input(e.img); ggml_set_input(e.keep);
        x = ggml_add(ctx, ggml_mul(ctx, x, e.keep), e.img);
    }
    return ggml_repeat_4d(ctx, ggml_reshape_2d(ctx, x, 1, (int64_t) n_embd * T),
                          n_stream, (int64_t) n_embd * T, 1, 1);
}

void NemoEngine::Impl::set_embd_inputs(const int32_t * toks, int T, Embd & e) {
    ggml_backend_tensor_set(e.tok, toks, 0, (size_t) T * sizeof(int32_t));
    if (e.img) {
        ggml_backend_tensor_set(e.img,  e.img_host.data(),  0, e.img_host.size() * sizeof(float));
        ggml_backend_tensor_set(e.keep, e.keep_host.data(), 0, e.keep_host.size() * sizeof(float));
    }
}

// the forward's outputs from the final streams: every token's trunk output
// and logits (MTP, verify), or the last token's logits
void NemoEngine::Impl::head(Gr & g, bool want_logits, ggml_tensor *& out, ggml_tensor *& h_out) {
    const int T = g.T;
    out = h_out = nullptr;
    if (fw_hidden || fw_all_logits) {
        // every token's trunk output (MTP reads them; a verify needs every logit)
        h_out = hc_read(g, W("hc_head_read.weight"), W("output_norm.weight"));   // [n_embd, T]
        ggml_set_output(h_out);
        ggml_build_forward_expand(g.gf, h_out);
        if (fw_all_logits || want_logits) {
            ggml_tensor * hl = fw_all_logits ? h_out : ggml_view_2d(g.ctx, h_out, n_embd, 1, h_out->nb[1], h_out->nb[1] * (size_t) (T - 1));
            out = ggml_mul_mat(g.ctx, W("output.weight"), hl);
            ggml_set_output(out);
            ggml_build_forward_expand(g.gf, out);
        }
    } else if (want_logits) {
        // the last token's columns of the streams only
        Gr last = g;
        last.T = 1;
        last.streams = ggml_cont(g.ctx, ggml_view_2d(g.ctx, g.streams, n_stream, n_embd, g.streams->nb[1],
                                                   (size_t) n_embd * (T - 1) * g.streams->nb[1]));
        ggml_tensor * h = hc_read(last, W("hc_head_read.weight"), W("output_norm.weight"));
        out = ggml_mul_mat(g.ctx, W("output.weight"), h);
        ggml_set_name(out, "logits");
        ggml_set_output(out);
        ggml_build_forward_expand(g.gf, out);
    } else {
        // keep the last layer's writes in the graph
        ggml_build_forward_expand(g.gf, g.streams);
    }
}

// One forward over T tokens at n_past. Logits of the last token when asked.
// `base`: index of toks[0] in the decode() call, which the overrides count from.
void NemoEngine::Impl::forward(const int32_t * toks, int T, bool want_logits, int base) {
    if (n_past + T > n_ctx) throw std::runtime_error("nemochonk: context overflow");
    if (hx) { forward_hybrid(toks, T, want_logits, base); return; }
    using clk = std::chrono::steady_clock;
    static const bool prof = getenv("NEMO_PROF") != nullptr;
    static const bool no_reuse = getenv("NEMO_NO_REUSE") != nullptr;
    const auto t0 = clk::now();

    bool has_ovr = false;
    for (const auto & o : ovr) has_ovr |= o.first < base + T && o.first + o.count > base;
    const int  n_kv_now = std::min(pad_to(n_past + T, KV_PAD), n_ctx);
    const bool idx_on   = n_past + T > (int) np.idx_top_k;
    const unsigned outs = (want_logits ? 1u : 0u) | (fw_hidden ? 2u : 0u) | (fw_all_logits ? 4u : 0u) | (fw_snap ? 8u : 0u);
    // decodes and MTP verifies: small graphs built over and over at one shape
    const bool reusable = T <= MAX_DRAFT + 1 && !has_ovr && !prof && !no_reuse;
    // what a forward hands back, whether its graph was built or kept
    auto finish = [&](ggml_tensor * out, ggml_tensor * h_out) {
        if (out) {
            logits.resize((size_t) hp.n_vocab * (fw_all_logits ? T : 1));
            ggml_backend_tensor_get(out, logits.data(), 0, logits.size() * sizeof(float));
        }
        if (h_out) {
            hid.resize((size_t) n_embd * T);
            ggml_backend_tensor_get(h_out, hid.data(), 0, hid.size() * sizeof(float));
        }
        if (fw_snap && T > 1) snap_T = T;
        n_past += T;
        kv_toks.insert(kv_toks.end(), toks, toks + T);
    };
    if (reusable && kept.same(T, n_kv_now, idx_on, attn_mode, outs, sched_epoch)) {
        Gr g;
        g.T = T; g.n_kv = n_kv_now; g.pos0 = n_past; g.mask = kept.mask; g.kv_idx = kept.kv_idx;
        static const bool rt = getenv("NEMO_REUSE_TIME") != nullptr;
        const auto r0 = clk::now();
        ggml_backend_tensor_set(kept.inp_tok, toks, 0, (size_t) T * sizeof(int32_t));
        set_graph_inputs(g);
        const auto r1 = clk::now();
        if (ggml_backend_sched_graph_compute(sched, kept.gf) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("nemochonk: graph compute failed");
        if (rt) ggml_backend_sched_synchronize(sched);
        const auto r2 = clk::now();
        finish(kept.out, kept.h_out);
        if (rt) {
            auto ms = [](clk::duration d) { return std::chrono::duration<double, std::milli>(d).count(); };
            fprintf(stderr, "[nemo reuse T=%d] inputs %.3f compute %.3f outputs %.3f ms\n", T, ms(r1 - r0), ms(r2 - r1), ms(clk::now() - r2));
        }
        return;
    }
    if (kept.ctx) { ggml_free(kept.ctx); kept.ctx = nullptr; }   // its metadata lives in meta_buf
    kept.ok = false;

    Gr g;
    g.T    = T;
    g.n_kv = std::min(pad_to(n_past + T, KV_PAD), n_ctx);
    g.pos0 = n_past;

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

    g.mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, g.n_kv, T);
    ggml_set_input(g.mask); ggml_set_name(g.mask, "inp_mask");
    g.kv_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, T);
    ggml_set_input(g.kv_idx); ggml_set_name(g.kv_idx, "inp_kv_idx");

    Embd emb;
    g.streams = embed(g, base, emb);
    ggml_tensor * inp_tok = emb.tok;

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

    ggml_tensor * out = nullptr, * h_out = nullptr;
    head(g, want_logits, out, h_out);

    if (prof && getenv("NEMO_PROF")[0] == '5' && T == 1) {
        // NEMO_PROF=5: how many nodes of each op a one-token graph has
        std::map<std::string, int> hist;
        for (int i = 0; i < ggml_graph_n_nodes(g.gf); ++i) {
            ggml_tensor * nd = ggml_graph_node(g.gf, i);
            if (nd->op == GGML_OP_VIEW || nd->op == GGML_OP_RESHAPE || nd->op == GGML_OP_PERMUTE || nd->op == GGML_OP_TRANSPOSE) continue;
            ++hist[ggml_op_desc(nd)];
        }
        for (auto & e : hist) fprintf(stderr, "[nemo ops] %-20s %d\n", e.first.c_str(), e.second);
    }
    const auto t1 = clk::now();
    ggml_backend_sched_reset(sched);
    ++sched_epoch;
    if (!ggml_backend_sched_alloc_graph(sched, g.gf)) {
        ggml_free(ctx);
        throw std::runtime_error("nemochonk: cannot allocate the compute graph");
    }

    set_embd_inputs(toks, T, emb);
    set_graph_inputs(g);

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
    // NEMO_PROF=4: time every node (synchronizing after each), summed by op and weight
    struct OpProf {
        clk::time_point last;
        std::vector<std::pair<std::string, double>> acc;
        std::unordered_map<std::string, size_t> at;
    } op{};
    static int op_prof_left[2] = { 1, 1 };   // first decode and first prefill only
    const bool op_prof = prof && getenv("NEMO_PROF")[0] == '4' && op_prof_left[T > 1 ? 1 : 0]-- > 0;
    if (op_prof) {
        ggml_backend_sched_set_eval_callback(sched, [](ggml_tensor * t, bool ask, void * ud) -> bool {
            auto & s = *(OpProf *) ud;
            if (ask) return !(t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE ||
                              t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_NONE);
            const auto now = clk::now();
            std::string key = ggml_op_desc(t);
            if ((t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID || t->op == GGML_OP_GET_ROWS) && t->src[0]) {
                std::string w = t->src[0]->name;
                if (w.rfind("blk.", 0) == 0) { const size_t d = w.find('.', 4); if (d != std::string::npos) w = w.substr(d + 1); }
                key += " " + (w.empty() ? std::string("(act)") : w) + " " + ggml_type_name(t->src[0]->type);
            }
            auto it = s.at.find(key);
            if (it == s.at.end()) { s.at[key] = s.acc.size(); s.acc.push_back({ key, 0.0 }); it = s.at.find(key); }
            s.acc[it->second].second += std::chrono::duration<double, std::milli>(now - s.last).count();
            s.last = now;
            return true;
        }, &op);
    }
    const auto t2 = clk::now();
    sp.last = t2;
    op.last = t2;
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
    if (op_prof) {
        ggml_backend_sched_set_eval_callback(sched, nullptr, nullptr);
        std::sort(op.acc.begin(), op.acc.end(), [](const auto & a, const auto & b) { return a.second > b.second; });
        double tot = 0;
        for (auto & e : op.acc) tot += e.second;
        fprintf(stderr, "[nemo op profile T=%d: %.1f ms synchronized]\n", T, tot);
        for (size_t i = 0; i < op.acc.size() && i < 24; ++i)
            fprintf(stderr, "  %8.2f ms %5.1f%%  %s\n", op.acc[i].second, 100.0 * op.acc[i].second / tot, op.acc[i].first.c_str());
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
    finish(out, h_out);
    if (reusable) {
        kept.ctx = ctx; kept.gf = g.gf;
        kept.inp_tok = inp_tok; kept.mask = g.mask; kept.kv_idx = g.kv_idx; kept.out = out; kept.h_out = h_out;
        kept.T = T; kept.n_kv = g.n_kv; kept.idx_on = idx_on; kept.attn_mode = attn_mode; kept.outs = outs;
        kept.epoch = sched_epoch; kept.ok = true;
    } else {
        ggml_free(ctx);
    }
}

// ---------------------------------------------------------------------------
// offload: routed experts in RAM, cached in VRAM, misses on the CPU
// ---------------------------------------------------------------------------

void NemoEngine::Impl::init_offload(size_t avail) {
    const int L = (int) np.moe_latent, n_main = (int) hp.n_main();
    ggml_init_params p{};
    p.mem_size = ggml_tensor_overhead() * 8;
    p.no_alloc = true;
    hy_ctx = ggml_init(p);
    pf_chunk = 4096;
    if (const char * e = getenv("NEMO_PF_CHUNK")) pf_chunk = std::max(UBATCH, atoi(e));
    const int PF = pf_chunk;
    h_streams = ggml_new_tensor_2d(hy_ctx, GGML_TYPE_F32, n_stream, (int64_t) n_embd * PF);
    c_lat  = ggml_new_tensor_2d(hy_ctx, GGML_TYPE_F32, L, PF);
    c_part = ggml_new_tensor_2d(hy_ctx, GGML_TYPE_F32, L, PF);
    c_corr = ggml_new_tensor_2d(hy_ctx, GGML_TYPE_F32, L, PF);
    c_sh   = ggml_new_tensor_2d(hy_ctx, GGML_TYPE_F32, n_embd, PF);
    hy_buf = ggml_backend_alloc_ctx_tensors(hy_ctx, gpu);
    if (!hy_buf) throw std::runtime_error("nemochonk: cannot allocate the offload carries");
    ggml_backend_buffer_clear(hy_buf, 0);
    const size_t hy_bytes = ggml_backend_buffer_get_size(hy_buf);
    avail = avail > hy_bytes ? avail - hy_bytes : 0;

    std::vector<bool> mask((size_t) hp.n_layer, false);
    for (int il = 0; il < n_main; ++il) mask[(size_t) il] = np.n_ff_exp[(size_t) il] > 0;
    ecache = std::make_unique<ExpertCache>(gpu, model, (int) hp.n_layer, (int) hp.n_expert,
                                           (int) hp.n_expert_used, avail, false, &mask);
    HybridExperts::Config hc;
    hc.n_layer = (int) hp.n_layer;  hc.n_expert = (int) hp.n_expert;  hc.n_used = (int) hp.n_expert_used;
    hc.n_in = L;  hc.n_out = L;
    hx = std::make_unique<HybridExperts>(model, *ecache, gpu, cpu, hc,
        [this](ggml_context * ctx, int, ggml_tensor * x, const HybridExperts::Ids & ids, const HybridExperts::Weights & w) {
            ggml_tensor * up = ggml_mul_mat_id(ctx, w.up, x, ids.up);       // [F, 1, P]
            return ggml_mul_mat_id(ctx, w.down, relu2(ctx, up), ids.down);  // [L, 1, P]
        });
    p.mem_size = ggml_tensor_overhead() * 2 * (UBATCH + 1);
    hv_ctx = ggml_init(p);

    const size_t nu = hp.n_expert_used;
    ggml_backend_buffer_type_t hb = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(gpu));
    if (!hb) hb = ggml_backend_cpu_buffer_type();
    hpin_buf = ggml_backend_buft_alloc_buffer(hb, (nu * 2 + (size_t) L * 2) * PF * 4 + 64);
    if (!hpin_buf) throw std::runtime_error("nemochonk: cannot allocate host staging");
    char * hp0 = (char *) ggml_backend_buffer_get_base(hpin_buf);
    h_sel  = (int32_t *) hp0;           hp0 += nu * PF * 4;
    h_w    = (float *) hp0;             hp0 += nu * PF * 4;
    h_lat  = (float *) hp0;             hp0 += (size_t) L * PF * 4;
    h_corr = (float *) hp0;
}

// One forward, layer by layer (see hx). Same results and outputs as forward().
void NemoEngine::Impl::forward_hybrid(const int32_t * toks, int T, bool want_logits, int base) {
    using clk = std::chrono::steady_clock;
    static const bool prof = getenv("NEMO_PROF") != nullptr;
    const auto t0 = clk::now();
    const int L = (int) np.moe_latent, nu = (int) hp.n_expert_used, n_main = (int) hp.n_main();
    const int n_kv_now = std::min(pad_to(n_past + T, KV_PAD), n_ctx);
    kept.ok = false;   // the scheduler is reset below

    // per-T views HybridExperts reads and writes (it keys its graphs on them;
    // a decode or verify step only, so few)
    static const bool pf_split = getenv("NEMO_PF_SPLIT") != nullptr;   // the GPU/CPU split for prompts too (comparison)
    static std::pair<ggml_tensor *, ggml_tensor *> no_views;
    auto & views = T <= 8 || pf_split ? hv[T] : no_views;
    if (&views != &no_views && !views.first) {
        views.first  = ggml_view_2d(hv_ctx, c_lat,  L, T, c_lat->nb[1],  0);
        views.second = ggml_view_2d(hv_ctx, c_part, L, T, c_part->nb[1], 0);
        ggml_backend_view_init(views.first);
        ggml_backend_view_init(views.second);
    }

    // A prompt (T > 8) runs layer-major: each layer's segment graphs over
    // UBATCH sub-chunks [off, off + S), then its experts once over all T, on
    // the GPU. A decode or verify step is one sub-chunk (off 0, S = T).
    const bool big = T > 8 && !pf_split;
    int off = 0, S = T;
    if (big && (fw_snap || fw_all_logits)) throw std::runtime_error("nemochonk: a snapshot/verify forward is not a prompt");
    const size_t meta = ggml_tensor_overhead() * GRAPH_NODES + ggml_graph_overhead_custom(GRAPH_NODES, false);
    if (seg_meta.size() < meta) seg_meta.resize(meta);
    auto new_gr = [&](bool attn) {
        Gr g;
        g.T = S; g.pos0 = n_past + off; g.n_kv = std::min(pad_to(g.pos0 + S, KV_PAD), n_ctx);
        ggml_init_params ip{};
        ip.mem_size = meta; ip.mem_buffer = seg_meta.data(); ip.no_alloc = true;
        g.ctx = ggml_init(ip);
        g.gf  = ggml_new_graph_custom(g.ctx, GRAPH_NODES, false);
        if (attn) {
            g.mask = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F16, g.n_kv, S);
            ggml_set_input(g.mask);
            g.kv_idx = ggml_new_tensor_1d(g.ctx, GGML_TYPE_I64, S);
            ggml_set_input(g.kv_idx);
        }
        g.streams = ggml_view_2d(g.ctx, h_streams, n_stream, (int64_t) n_embd * S, h_streams->nb[1],
                                 (size_t) n_embd * off * h_streams->nb[1]);
        return g;
    };
    // the carries' columns of the current sub-chunk
    auto cols = [&](Gr & g, ggml_tensor * t) {
        return ggml_view_2d(g.ctx, t, t->ne[0], g.T, t->nb[1], (size_t) off * t->nb[1]);
    };
    auto save_streams = [&](Gr & g) {
        ggml_build_forward_expand(g.gf, ggml_cpy(g.ctx, g.streams,
                ggml_view_2d(g.ctx, h_streams, n_stream, (int64_t) n_embd * g.T, h_streams->nb[1],
                             (size_t) n_embd * off * h_streams->nb[1])));
    };
    auto alloc = [&](Gr & g) {
        ggml_backend_sched_reset(sched);
        ++sched_epoch;
        if (!ggml_backend_sched_alloc_graph(sched, g.gf))
            throw std::runtime_error("nemochonk: cannot allocate a layer graph");
        if (g.mask) set_graph_inputs(g);
    };
    auto run = [&](Gr & g) {
        if (ggml_backend_sched_graph_compute(sched, g.gf) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("nemochonk: layer graph compute failed");
    };
    // layer il's routed sum: the GPU's share plus the CPU's, then the tail
    auto finish_moe = [&](Gr & g, int il) {
        // (a prompt has no CPU share)
        ggml_tensor * sum = big ? cols(g, c_part) : ggml_add(g.ctx, cols(g, c_part), cols(g, c_corr));
        ggml_tensor * y = moe_tail(g, il, sum, cols(g, c_sh));
        hc_write(g, W("blk.%d.hc_ffn_mix.weight", il), W("blk.%d.hc_ffn_write.weight", il), y);
    };

    double t_seg = 0, t_exp = 0, t_wait = 0;
    // ---- token embeddings ----
    for (off = 0; off < T; off += S) {
        S = big ? std::min(UBATCH, T - off) : T;
        Gr g = new_gr(false);
        Embd emb;
        g.streams = embed(g, base + off, emb);
        save_streams(g);
        alloc(g);
        set_embd_inputs(toks + off, S, emb);
        run(g);
        ggml_free(g.ctx);
    }
    off = 0; S = T;

    // ---- the layers ----
    const int fetch = T > 8 ? (1 << 30) : 0;   // a prompt chunk (NEMO_PF_SPLIT): bring its experts in; a decode: refill after
    // layer il's graph, up to its router (the previous layer's routed tail first)
    auto build_layer = [&](Gr & g, int il) -> Route {
        const bool has_moe = np.n_ff_exp[(size_t) il] > 0;
        const bool has_ffn = has_moe || np.n_ff[(size_t) il] > 0;
        if (il > 0 && np.n_ff_exp[(size_t) il - 1] > 0) finish_moe(g, il - 1);
        ggml_tensor * cur = hc_read(g, W("blk.%d.hc_attn_read.weight", il), W("blk.%d.attn_norm.weight", il));
        ggml_tensor * routed = has_moe ? hc_read(g, W("blk.%d.hc_moe_read.weight", il),
                                                 W("blk.%d.ffn_pre_exp_norm.weight", il)) : nullptr;
        cur = is_attn(il) ? mqa(g, il, cur) : gdp(g, il, cur);
        hc_write(g, W("blk.%d.hc_attn_mix.weight", il), W("blk.%d.hc_attn_write.weight", il), cur);
        Route r{};
        if (has_ffn) {
            cur = hc_read(g, W("blk.%d.hc_ffn_read.weight", il), W("blk.%d.ffn_norm.weight", il));
            if (has_moe) {
                r = route(g, il, routed);
                r.sel = ggml_cont(g.ctx, r.sel);   // top-k is a view into the full argsort: rows n_exp apart
                ggml_set_output(r.sel);
                ggml_set_output(r.wts);
                ggml_build_forward_expand(g.gf, r.sel);
                ggml_build_forward_expand(g.gf, ggml_cpy(g.ctx, r.latent, cols(g, c_lat)));
                ggml_build_forward_expand(g.gf, ggml_cpy(g.ctx, shared_expert(g, il, cur), cols(g, c_sh)));
            } else {
                hc_write(g, W("blk.%d.hc_ffn_mix.weight", il), W("blk.%d.hc_ffn_write.weight", il), dense(g, il, cur));
            }
        }
        save_streams(g);
        return r;
    };
    if (big) {
        for (int il = 0; il < n_main; ++il) {
            const auto ts = clk::now();
            const bool has_moe = np.n_ff_exp[(size_t) il] > 0;
            for (off = 0; off < T; off += S) {
                S = std::min(UBATCH, T - off);
                Gr g = new_gr(is_attn(il));
                const Route r = build_layer(g, il);
                alloc(g);
                run(g);
                if (has_moe) {
                    ggml_backend_tensor_get(r.sel, h_sel + (size_t) off * nu, 0, (size_t) nu * S * sizeof(int32_t));
                    ggml_backend_tensor_get(r.wts, h_w   + (size_t) off * nu, 0, (size_t) nu * S * sizeof(float));
                }
                ggml_free(g.ctx);
            }
            off = 0; S = T;
            const auto te = clk::now();
            t_seg += std::chrono::duration<double, std::milli>(te - ts).count();
            if (!has_moe) continue;
            hx->run_gpu(il, T, h_sel, h_w, c_lat, c_part, UBATCH);   // (columns 0..T of the carries)
            t_exp += std::chrono::duration<double, std::milli>(clk::now() - te).count();
        }
        // the last layer's tail and the outputs, per sub-chunk
        if (fw_hidden) hid.resize((size_t) n_embd * T);
        for (off = 0; off < T; off += S) {
            S = std::min(UBATCH, T - off);
            const bool last = off + S >= T;
            if (!fw_hidden && !last) continue;
            Gr g = new_gr(false);
            if (np.n_ff_exp[(size_t) n_main - 1] > 0) finish_moe(g, n_main - 1);
            ggml_tensor * out = nullptr, * h_out = nullptr;
            head(g, want_logits && last, out, h_out);
            alloc(g);
            run(g);
            if (out) {
                logits.resize((size_t) hp.n_vocab);
                ggml_backend_tensor_get(out, logits.data(), 0, logits.size() * sizeof(float));
            }
            if (h_out) ggml_backend_tensor_get(h_out, hid.data() + (size_t) off * n_embd, 0, (size_t) n_embd * S * sizeof(float));
            ggml_free(g.ctx);
        }
        n_past += T;
        kv_toks.insert(kv_toks.end(), toks, toks + T);
        if (prof) {
            const auto & st = hx->stats();
            fprintf(stderr, "[nemo prompt T=%d %.1f ms: segments %.1f experts %.1f | pairs %llu, expert fetches %llu]\n",
                    T, std::chrono::duration<double, std::milli>(clk::now() - t0).count(), t_seg, t_exp,
                    (unsigned long long) st.gpu_pairs, (unsigned long long) st.fetched);
            hx->reset_stats();
        }
        return;
    }

    // the first step after a prompt: give every layer back its share of the cache
    static const bool no_rewarm = getenv("NEMO_NO_REWARM") != nullptr;
    if (hx->rewarm_pending() && !no_rewarm) {
        const auto tr = clk::now();
        const int n = hx->rewarm();
        if (prof) fprintf(stderr, "[nemo rewarm: %d expert fetches, %.1f ms]\n", n,
                          std::chrono::duration<double, std::milli>(clk::now() - tr).count());
    }

    const bool idx_on = n_past + T > (int) np.idx_top_k;
    const bool keep = T <= MAX_DRAFT + 1 && getenv("NEMO_NO_REUSE") == nullptr;
    const bool snap = fw_snap && T > 1;
    if (seg_keep.size() != (size_t) n_main * (MAX_DRAFT + 1)) seg_keep.resize((size_t) n_main * (MAX_DRAFT + 1));
    for (int il = 0; il < n_main; ++il) {
        const auto ts = clk::now();
        const bool has_moe = np.n_ff_exp[(size_t) il] > 0;
        ggml_tensor * sel_t = nullptr, * wts_t = nullptr;
        Gr g;
        if (keep) {
            SegKeep & k = seg_keep[(size_t) (T - 1) * n_main + il];
            if (k.gf && (is_attn(il) ? k.n_kv != n_kv_now || k.idx_on != idx_on || k.attn_mode != attn_mode
                                     : k.snap != snap))
                free_seg(k);
            if (!k.gf) {
                if (k.meta.size() < meta) k.meta.resize(meta);
                g.T = T; g.n_kv = n_kv_now; g.pos0 = n_past;
                ggml_init_params ip{};
                ip.mem_size = meta; ip.mem_buffer = k.meta.data(); ip.no_alloc = true;
                g.ctx = ggml_init(ip);
                g.gf  = ggml_new_graph_custom(g.ctx, GRAPH_NODES, false);
                if (is_attn(il)) {
                    g.mask = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F16, g.n_kv, T);
                    ggml_set_input(g.mask);
                    g.kv_idx = ggml_new_tensor_1d(g.ctx, GGML_TYPE_I64, T);
                    ggml_set_input(g.kv_idx);
                }
                g.streams = ggml_view_2d(g.ctx, h_streams, n_stream, (int64_t) n_embd * T, h_streams->nb[1], 0);
                const Route r = build_layer(g, il);
                k.ctx = g.ctx; k.gf = g.gf; k.mask = g.mask; k.kv_idx = g.kv_idx; k.sel = r.sel; k.wts = r.wts;
                k.n_kv = n_kv_now; k.idx_on = idx_on; k.attn_mode = attn_mode; k.snap = snap;
                k.ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
                if (!ggml_gallocr_alloc_graph(k.ga, k.gf))
                    throw std::runtime_error("nemochonk: cannot allocate a kept layer graph");
            }
            g.T = T; g.n_kv = k.n_kv; g.pos0 = n_past; g.mask = k.mask; g.kv_idx = k.kv_idx;
            if (g.mask) set_graph_inputs(g);
            if (ggml_backend_graph_compute_async(gpu, k.gf) != GGML_STATUS_SUCCESS)
                throw std::runtime_error("nemochonk: layer graph compute failed");
            sel_t = k.sel; wts_t = k.wts;
            g.ctx = nullptr;
        } else {
            g = new_gr(is_attn(il));
            const Route r = build_layer(g, il);
            alloc(g);
            run(g);
            sel_t = r.sel; wts_t = r.wts;
        }
        if (has_moe) {
            // queued behind the graph (a kept one runs on the GPU stream directly)
            ggml_backend_t rb = keep ? gpu : ggml_backend_sched_get_tensor_backend(sched, sel_t);
            ggml_backend_tensor_get_async(rb, sel_t, h_sel, 0, (size_t) nu * T * sizeof(int32_t));
            ggml_backend_tensor_get_async(rb, wts_t, h_w,   0, (size_t) nu * T * sizeof(float));
            ggml_backend_tensor_get_async(gpu, c_lat, h_lat, 0, (size_t) L * T * sizeof(float));
        }
        ggml_backend_synchronize(gpu);
        if (g.ctx) ggml_free(g.ctx);
        const auto te = clk::now();
        t_seg += std::chrono::duration<double, std::milli>(te - ts).count();
        if (!has_moe) continue;
        const bool cpu_any = hx->run(il, T, h_sel, h_w, views.first, h_lat, views.second, h_corr, fetch);
        if (!cpu_any) std::fill(h_corr, h_corr + (size_t) L * T, 0.0f);
        const auto tw = clk::now();
        ggml_backend_synchronize(gpu);
        t_wait += std::chrono::duration<double, std::milli>(clk::now() - tw).count();
        // queued ahead of the next layer's graph; h_corr is not written again before that one's wait
        ggml_backend_tensor_set_async(gpu, c_corr, h_corr, 0, (size_t) L * T * sizeof(float));
        t_exp += std::chrono::duration<double, std::milli>(clk::now() - te).count();
    }

    // ---- the last tail and the outputs ----
    Gr g = new_gr(false);
    if (np.n_ff_exp[(size_t) n_main - 1] > 0) finish_moe(g, n_main - 1);
    ggml_tensor * out = nullptr, * h_out = nullptr;
    head(g, want_logits, out, h_out);
    alloc(g);
    run(g);
    if (out) {
        logits.resize((size_t) hp.n_vocab * (fw_all_logits ? T : 1));
        ggml_backend_tensor_get(out, logits.data(), 0, logits.size() * sizeof(float));
    }
    if (h_out) {
        hid.resize((size_t) n_embd * T);
        ggml_backend_tensor_get(h_out, hid.data(), 0, hid.size() * sizeof(float));
    }
    ggml_free(g.ctx);
    if (fw_snap && T > 1) snap_T = T;
    n_past += T;
    kv_toks.insert(kv_toks.end(), toks, toks + T);
    if (T <= 8) hx->refill();
    if (prof) {
        const auto & st = hx->stats();
        fprintf(stderr, "[nemo hybrid T=%d %.1f ms: segments %.1f experts %.1f (cpu %.1f, gpu wait %.1f) | pairs gpu %llu cpu %llu fetched %llu]\n",
                T, std::chrono::duration<double, std::milli>(clk::now() - t0).count(), t_seg, t_exp, st.cpu_ms, t_wait,
                (unsigned long long) st.gpu_pairs, (unsigned long long) st.cpu_pairs, (unsigned long long) st.fetched);
        hx->reset_stats();
    }
}

// the cache rows a graph writes and its causal mask
void NemoEngine::Impl::set_graph_inputs(Gr & g) {
    const int T = g.T;
    std::vector<int64_t> rows((size_t) T);
    for (int t = 0; t < T; ++t) rows[(size_t) t] = g.pos0 + t;
    ggml_backend_tensor_set(g.kv_idx, rows.data(), 0, rows.size() * sizeof(int64_t));
    std::vector<ggml_fp16_t> m((size_t) g.n_kv * T);
    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < g.n_kv; ++j)
            m[(size_t) t * g.n_kv + j] = j <= g.pos0 + t ? zero : ninf;
    ggml_backend_tensor_set(g.mask, m.data(), 0, m.size() * sizeof(ggml_fp16_t));
}

// ---------------------------------------------------------------------------
// MTP
// ---------------------------------------------------------------------------

// The nextn block over T entries at cache rows pos0..: entry t pairs h[t] (a
// trunk output, or the block's own output when drafts chain) with toks[t].
// With want_logits, the last entry's logits and output go to mtp_logits / mtp_out.
// Follows llama.cpp's build_mtp.
void NemoEngine::Impl::mtp_forward(const int32_t * toks, const float * h, int T, int pos0, bool want_logits) {
    if (pos0 + T > n_ctx) throw std::runtime_error("nemochonk: context overflow (MTP)");
    const int il = mtp_il;
    static const bool no_reuse = getenv("NEMO_NO_REUSE") != nullptr;
    if (mtp_slots.empty()) mtp_slots.resize((size_t) MAX_DRAFT + 2);
    Slot & sl = mtp_slots[(size_t) (T <= MAX_DRAFT + 1 ? T : 0)];
    if (!sl.sched) sl.sched = new_sched();
    const bool reusable = T <= MAX_DRAFT + 1 && !no_reuse;
    Gr g;
    g.T = T;
    g.pos0 = pos0;
    g.n_kv = std::min(pad_to(pos0 + T, KV_PAD), n_ctx);
    const bool idx_on = pos0 + T > (int) np.idx_top_k;
    // the block's outputs: copied out with logits; without, its cache writes
    // must land before another scheduler's graph runs
    auto finish = [&](ggml_tensor * out, ggml_tensor * lg) {
        if (want_logits) {
            mtp_logits.resize((size_t) hp.n_vocab);
            ggml_backend_tensor_get(lg, mtp_logits.data(), 0, mtp_logits.size() * sizeof(float));
            mtp_out.resize((size_t) n_embd);
            ggml_backend_tensor_get(out, mtp_out.data(), 0, mtp_out.size() * sizeof(float));
        } else {
            ggml_backend_sched_synchronize(sl.sched);
        }
    };
    if (reusable && sl.kept.same(T, g.n_kv, idx_on, attn_mode, want_logits ? 1u : 0u, 0)) {
        g.mask = sl.kept.mask; g.kv_idx = sl.kept.kv_idx;
        ggml_backend_tensor_set(sl.kept.inp_tok, toks, 0, (size_t) T * sizeof(int32_t));
        ggml_backend_tensor_set(sl.kept.inp_h, h, 0, (size_t) T * n_embd * sizeof(float));
        set_graph_inputs(g);
        if (ggml_backend_sched_graph_compute(sl.sched, sl.kept.gf) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("nemochonk: MTP graph compute failed");
        finish(sl.kept.h_out, sl.kept.out);
        return;
    }
    if (sl.kept.ctx) { ggml_free(sl.kept.ctx); sl.kept.ctx = nullptr; }   // its metadata lives in sl.meta
    sl.kept.ok = false;
    ggml_init_params p{};
    p.mem_size = ggml_tensor_overhead() * GRAPH_NODES + ggml_graph_overhead_custom(GRAPH_NODES, false);
    if (sl.meta.size() < p.mem_size) sl.meta.resize(p.mem_size);
    p.mem_buffer = sl.meta.data();
    p.no_alloc = true;
    g.ctx = ggml_init(p);
    g.gf  = ggml_new_graph_custom(g.ctx, GRAPH_NODES, false);
    ggml_context * ctx = g.ctx;

    ggml_tensor * inp_tok = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    ggml_set_input(inp_tok);
    ggml_tensor * inp_h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, T);
    ggml_set_input(inp_h);
    g.mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, g.n_kv, T);
    ggml_set_input(g.mask);
    g.kv_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, T);
    ggml_set_input(g.kv_idx);

    auto rms = [&](ggml_tensor * t, ggml_tensor * w) { return ggml_mul(ctx, ggml_rms_norm(ctx, t, hp.rms_eps), w); };
    ggml_tensor * e  = rms(ggml_get_rows(ctx, model.tok_embd_rows(), inp_tok), W("blk.%d.nextn.enorm.weight", il));
    ggml_tensor * hh = rms(inp_h, W("blk.%d.nextn.hnorm.weight", il));
    ggml_tensor * x  = ggml_mul_mat(ctx, W("blk.%d.nextn.eh_proj.weight", il), ggml_concat(ctx, e, hh, 0));
    ggml_tensor * cur = rms(x, W("blk.%d.attn_norm.weight", il));
    ggml_tensor * residual = ggml_add(ctx, x, mqa(g, il, cur));
    cur = rms(residual, W("blk.%d.ffn_norm.weight", il));
    ggml_tensor * routed = rms(x, W("blk.%d.ffn_pre_exp_norm.weight", il));
    cur = ggml_add(ctx, residual, moe(g, il, cur, routed));
    ggml_tensor * out = nullptr, * lg = nullptr;
    if (want_logits) {
        cur = ggml_view_2d(ctx, cur, n_embd, 1, cur->nb[1], cur->nb[1] * (size_t) (T - 1));
        out = rms(cur, W("blk.%d.nextn.shared_head_norm.weight", il));
        lg  = ggml_mul_mat(ctx, W("output.weight"), out);
        ggml_set_output(out);
        ggml_set_output(lg);
        ggml_build_forward_expand(g.gf, out);
        ggml_build_forward_expand(g.gf, lg);
    } else {
        ggml_build_forward_expand(g.gf, cur);   // the cache writes are what counts
    }

    ggml_backend_sched_reset(sl.sched);
    if (!ggml_backend_sched_alloc_graph(sl.sched, g.gf)) {
        ggml_free(ctx);
        throw std::runtime_error("nemochonk: cannot allocate the MTP graph");
    }
    ggml_backend_tensor_set(inp_tok, toks, 0, (size_t) T * sizeof(int32_t));
    ggml_backend_tensor_set(inp_h, h, 0, (size_t) T * n_embd * sizeof(float));
    set_graph_inputs(g);
    if (ggml_backend_sched_graph_compute(sl.sched, g.gf) != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        throw std::runtime_error("nemochonk: MTP graph compute failed");
    }
    finish(out, lg);
    if (reusable) {
        sl.kept.ctx = ctx; sl.kept.gf = g.gf;
        sl.kept.inp_tok = inp_tok; sl.kept.inp_h = inp_h; sl.kept.mask = g.mask; sl.kept.kv_idx = g.kv_idx;
        sl.kept.out = lg; sl.kept.h_out = out;
        sl.kept.T = T; sl.kept.n_kv = g.n_kv; sl.kept.idx_on = idx_on; sl.kept.attn_mode = attn_mode;
        sl.kept.outs = want_logits ? 1u : 0u; sl.kept.epoch = 0; sl.kept.ok = true;
    } else {
        ggml_free(ctx);
    }
}

// Token `tok` landed at position pos with h_prev the trunk output at pos-1:
// queue entry pos-1. A gap (h_prev of some other position) drops the queue.
void NemoEngine::Impl::mtp_push(int pos, int32_t tok, const float * h_prev) {
    if (!h_prev) { mq_tok.clear(); mq_h.clear(); return; }
    if (mq_tok.empty()) mq_start = pos - 1;
    if (mq_start + (int) mq_tok.size() != pos - 1) { mq_tok.clear(); mq_h.clear(); mq_start = pos - 1; }
    mq_tok.push_back(tok);
    mq_h.insert(mq_h.end(), h_prev, h_prev + n_embd);
}

void NemoEngine::Impl::mtp_flush(bool want_logits) {
    const int n = (int) mq_tok.size();
    for (int i = 0; i < n; i += UBATCH) {
        const int t = std::min(UBATCH, n - i);
        mtp_forward(mq_tok.data() + i, mq_h.data() + (size_t) i * n_embd, t, mq_start + i, want_logits && i + t >= n);
    }
    mq_start += n;
    mq_tok.clear();
    mq_h.clear();
}

// After a snapshotting forward of snap_T tokens, keep its first `keep`: the
// recurrent state goes back to the one after token keep-1. Attention caches
// need nothing (rows past n_past are masked and rewritten).
void NemoEngine::Impl::rollback(int keep) {
    const int T = snap_T;
    if (keep >= T) return;
    if (keep < 1 || T < 2) throw std::runtime_error("nemochonk: bad rollback");
    const int kc = (int) hp.ssm_d_conv;
    ggml_init_params p{};
    p.mem_size = ggml_tensor_overhead() * 512 + ggml_graph_overhead_custom(512, false);
    p.no_alloc = true;
    ggml_context * ctx = ggml_init(p);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 512, false);
    const size_t slot = ssm_hist.empty() ? 0 : (size_t) gdp_d * gdp_d * gdp_h * 4;
    for (int il = 0; il < (int) hp.n_main(); ++il) {
        if (!conv_hist[il]) continue;
        ggml_tensor * cw = ggml_view_2d(ctx, conv_hist[il], kc - 1, gdp_ch, (size_t) (kc - 1 + T) * 4, (size_t) keep * 4);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, cw, conv_l[il]));
        ggml_tensor * st = ggml_view_1d(ctx, ssm_hist[il], (int64_t) gdp_d * gdp_d * gdp_h, (size_t) (T - 1 - keep) * slot);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, st, ggml_reshape_1d(ctx, ssm_l[il], (int64_t) gdp_d * gdp_d * gdp_h)));
    }
    // its own scheduler: the trunk's kept verify graph stays allocated; the
    // copies land before the next trunk forward reads the states
    if (!sched_rb) sched_rb = new_sched();
    ggml_backend_sched_reset(sched_rb);
    const bool ok = ggml_backend_sched_alloc_graph(sched_rb, gf) && ggml_backend_sched_graph_compute(sched_rb, gf) == GGML_STATUS_SUCCESS;
    if (ok) ggml_backend_sched_synchronize(sched_rb);
    ggml_free(ctx);
    if (!ok) throw std::runtime_error("nemochonk: rollback failed");
    snap_T = 0;
}

void NemoEngine::Impl::generate_spec(const std::vector<int32_t> & prompt, int max_new, int n_draft,
                                     const std::function<bool(int32_t)> & on_token, int32_t * out_pending,
                                     bool /*ckpt_after_prefill: no checkpoints yet*/) {
    if (out_pending) *out_pending = -1;
    const int D = std::max(1, std::min(n_draft, MAX_DRAFT));
    const int P = (int) prompt.size();
    if (P == 0) throw std::runtime_error("nemochonk: speculative decode needs at least one new token");
    static const bool stats = getenv("NEMO_SPEC_STATS") != nullptr;
    // NEMO_MTP_NOACCEPT=1: reject every draft (each step rolls back to its first token)
    static const bool no_accept = getenv("NEMO_MTP_NOACCEPT") != nullptr;
    using clk = std::chrono::steady_clock;
    auto ms_since = [](clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); };
    double ms_draft = 0, ms_verify = 0, ms_fix = 0;

    // prompt: trunk forwards that keep every hidden, each chunk's MTP entries after it
    fw_hidden = true;
    for (int i = 0; i < P; i += UBATCH) {
        const int t = std::min(UBATCH, P - i);
        const int pos = n_past;
        forward(prompt.data() + i, t, i + t >= P, i);
        if (progress_cb && P > 1) progress_cb(i + t, P);
        for (int j = 0; j < t; ++j) {
            const float * hp_ = j > 0 ? hid.data() + (size_t) (j - 1) * n_embd
                              : mh_pos == pos - 1 ? mh.data() : nullptr;
            mtp_push(pos + j, prompt[(size_t) (i + j)], hp_);
        }
        mh.assign(hid.end() - n_embd, hid.end());
        mh_pos = n_past - 1;
        if (i + t < P) mtp_flush(false);
    }
    fw_hidden = false;
    ovr.clear();

    auto argmax = [](const float * l, size_t n) { return (int32_t) (std::max_element(l, l + n) - l); };
    const size_t V = (size_t) hp.n_vocab;
    auto pick = [&](const float * l) -> int32_t {
        if (spec_pick) return spec_pick(std::vector<float>(l, l + V));
        return argmax(l, V);
    };
    int32_t x = pick(logits.data());
    uint64_t steps = 0, drafted = 0, accepted = 0;
    int produced = 0;
    std::vector<int32_t> toks((size_t) D + 1), drafts((size_t) D);
    std::vector<float> vh;
    while (produced < max_new) {
        if (!on_token(x)) { if (out_pending) *out_pending = x; break; }
        if (++produced >= max_new) break;
        const int p = n_past;
        if (p + D + 1 > n_ctx) break;

        // ---- draft: entry p-1 = (h_{p-1}, x), then chain on the block's output ----
        auto t0 = clk::now();
        mtp_push(p, x, mh_pos == p - 1 ? mh.data() : nullptr);
        mtp_flush(true);
        drafts[0] = argmax(mtp_logits.data(), V);
        for (int j = 1; j < D; ++j) {
            const std::vector<float> hc = mtp_out;
            mtp_forward(&drafts[(size_t) j - 1], hc.data(), 1, p + j - 1, true);
            drafts[(size_t) j] = argmax(mtp_logits.data(), V);
        }
        ms_draft += ms_since(t0);

        // ---- verify [x, drafts] in one trunk forward ----
        t0 = clk::now();
        toks[0] = x;
        std::copy(drafts.begin(), drafts.end(), toks.begin() + 1);
        fw_all_logits = fw_hidden = fw_snap = true;
        forward(toks.data(), D + 1, true);
        fw_all_logits = fw_hidden = fw_snap = false;
        ms_verify += ms_since(t0);
        int a = 0;
        int32_t bonus = -1;
        for (int i = 0; i <= D; ++i) {
            const int32_t t = pick(logits.data() + (size_t) i * V);
            if (i < D && t == drafts[(size_t) i] && !no_accept) { ++a; continue; }
            bonus = t;
            break;
        }
        ++steps; drafted += (uint64_t) D; accepted += (uint64_t) a;

        // ---- keep [x, drafts 0..a-1] ----
        t0 = clk::now();
        const int keep = a + 1;
        if (keep < D + 1) {
            rollback(keep);
            n_past = p + keep;
            kv_toks.resize((size_t) n_past);
        }
        snap_T = 0;
        // MTP entries p.. were drafted on chained outputs: queue them again on the trunk's
        vh = hid;
        mq_tok.clear(); mq_h.clear();
        mq_start = p;
        for (int j = 0; j < a; ++j) {
            mq_tok.push_back(drafts[(size_t) j]);
            mq_h.insert(mq_h.end(), vh.begin() + (size_t) j * n_embd, vh.begin() + (size_t) (j + 1) * n_embd);
        }
        mh.assign(vh.begin() + (size_t) a * n_embd, vh.begin() + (size_t) (a + 1) * n_embd);
        mh_pos = p + a;
        ms_fix += ms_since(t0);

        bool stop = false;
        for (int i = 0; i < a; ++i) {
            // accepted drafts are in kv_tokens(); the bonus is the next undecoded one
            if (!on_token(drafts[(size_t) i])) { if (out_pending) *out_pending = bonus; stop = true; break; }
            if (++produced >= max_new) { stop = true; break; }
        }
        if (stop) break;
        x = bonus;
    }
    if (stats && steps)
        fprintf(stderr, "[nemo mtp] %llu steps, draft %d: accepted %llu of %llu (%.0f%%), %.2f tokens per step"
                        " | per step: draft %.1f verify %.1f rollback %.1f ms\n",
                (unsigned long long) steps, D, (unsigned long long) accepted, (unsigned long long) drafted,
                100.0 * accepted / drafted, 1.0 + (double) accepted / steps,
                ms_draft / steps, ms_verify / steps, ms_fix / steps);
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
    Impl & m = *impl_;
    // NEMO_ATTN_CHECK=1: once the indexer is on, decode every token in both
    // attention modes from the same state and print how far the logits differ
    static const bool check = getenv("NEMO_ATTN_CHECK") != nullptr;
    if (check && n == 1 && m.n_past + 1 > (int) m.np.idx_top_k) {
        std::vector<std::vector<uint8_t>> rs;
        for (int il = 0; il < (int) m.hp.n_main(); ++il)
            for (ggml_tensor * t : { m.conv_l[il], m.ssm_l[il] })
                if (t) { rs.emplace_back(ggml_nbytes(t)); ggml_backend_tensor_get(t, rs.back().data(), 0, ggml_nbytes(t)); }
        const int mode = m.attn_mode;
        m.attn_mode = 0;
        m.forward(tokens.data(), 1, true);
        const std::vector<float> ref = m.logits;
        auto restore = [&] {
            size_t j = 0;
            for (int il = 0; il < (int) m.hp.n_main(); ++il)
                for (ggml_tensor * t : { m.conv_l[il], m.ssm_l[il] })
                    if (t) ggml_backend_tensor_set(t, rs[j++].data(), 0, ggml_nbytes(t));
            m.n_past -= 1;
            m.kv_toks.pop_back();
        };
        restore();
        m.attn_mode = 1;
        m.forward(tokens.data(), 1, true);
        m.attn_mode = mode;
        double diff = 0, scale = 0;
        for (size_t k = 0; k < ref.size(); ++k) {
            diff = std::max(diff, (double) fabsf(ref[k] - m.logits[k]));
            scale = std::max(scale, (double) fabsf(ref[k]));
        }
        auto top2 = [](const std::vector<float> & l) {
            int a = 0, b = 1;
            if (l[1] > l[0]) std::swap(a, b);
            for (int k = 2; k < (int) l.size(); ++k) {
                if (l[k] > l[a]) { b = a; a = k; } else if (l[k] > l[b]) b = k;
            }
            return std::make_pair(a, l[a] - l[b]);
        };
        const auto r0 = top2(ref), r1 = top2(m.logits);
        fprintf(stderr, "[attn check] pos %d: max|dlogit| %.4f (max|logit| %.1f) argmax %d/%d margin %.3f/%.3f%s\n",
                m.n_past - 1, diff, scale, r0.first, r1.first, r0.second, r1.second, r0.first != r1.first ? "  <-- differs" : "");
        if (m.attn_mode == 0) { m.logits = ref; }   // (the state is mode 1's either way)
        return m.logits;
    }
    for (int i = 0; i < n; i += m.pf_chunk) {
        const int t = std::min(m.pf_chunk, n - i);
        m.forward(tokens.data() + i, t, i + t >= n, i);
        if (m.progress_cb && n > 1) m.progress_cb(i + t, n);
    }
    m.ovr.clear();
    return m.logits;
}

void NemoEngine::prefill(const std::vector<int32_t> & tokens) {
    const int n = (int) tokens.size();
    for (int i = 0; i < n; i += impl_->pf_chunk) {
        const int t = std::min(impl_->pf_chunk, n - i);
        impl_->forward(tokens.data() + i, t, false, i);
        if (impl_->progress_cb) impl_->progress_cb(i + t, n);
    }
    impl_->ovr.clear();
}

void NemoEngine::reset() {
    impl_->n_past = 0;
    impl_->kv_toks.clear();
    impl_->mh_pos = -1;
    impl_->mq_tok.clear(); impl_->mq_h.clear();
    impl_->snap_T = 0;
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

bool NemoEngine::has_draft() const { return impl_->mtp; }
void NemoEngine::set_sampler(std::function<int32_t(const std::vector<float> &)> fn) { impl_->spec_pick = std::move(fn); }
void NemoEngine::generate_spec(const std::vector<int32_t> & prompt, int max_new, int n_draft,
                               const std::function<bool(int32_t)> & on_token, int32_t * out_pending,
                               bool ckpt_after_prefill) {
    impl_->generate_spec(prompt, max_new, n_draft, on_token, out_pending, ckpt_after_prefill);
}

} // namespace questwend
