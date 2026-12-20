#include "hybrid_experts.h"
#include "model.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace questwend {

namespace {
// Graphs over at most this many tokens are kept (decode, MTP verify); longer
// ones (prefill chunks) have too many pair counts to keep one per shape.
constexpr int KEEP_T = 8;
// GPU pair counts of multi-token graphs are padded to a multiple of this, so
// a verify step meets the same few shapes again.
constexpr int PAD_P = 4;
}

HybridExperts::HybridExperts(Model & model, ExpertCache & cache, ggml_backend_t gpu, ggml_backend_t cpu,
                             const Config & cfg, Ffn ffn)
    : model_(model), cache_(cache), gpu_(gpu), cpu_(cpu), cfg_(cfg), ffn_(std::move(ffn)) {
    if (const char * r = getenv("QWEN_CPU_MISS_REFILL")) refill_ = std::max(0, atoi(r));
}

HybridExperts::~HybridExperts() {
    for (auto & kv : graphs_) free_graph(kv.second);
    if (big_ga_) ggml_gallocr_free(big_ga_);
    if (pin_buf_) ggml_backend_buffer_free(pin_buf_);
}

void HybridExperts::free_graph(G & g) {
    if (g.ga)  ggml_gallocr_free(g.ga);
    if (g.ctx) ggml_free(g.ctx);
    g = G{};
}

char * HybridExperts::pinned(size_t bytes) {
    if (bytes <= pin_cap_) return pin_;
    if (pin_buf_) ggml_backend_buffer_free(pin_buf_);
    pin_buf_ = nullptr;
    ggml_backend_dev_t dev = ggml_backend_get_device(gpu_);
    ggml_backend_buffer_type_t hb = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
    if (!hb) hb = ggml_backend_get_default_buffer_type(cpu_);
    const size_t cap = std::max(bytes, pin_cap_ * 2);
    pin_buf_ = ggml_backend_buft_alloc_buffer(hb, cap);
    if (!pin_buf_) throw std::runtime_error("hybrid experts: cannot allocate host staging");
    pin_ = (char *) ggml_backend_buffer_get_base(pin_buf_);
    pin_cap_ = cap;
    return pin_;
}

HybridExperts::G & HybridExperts::graph(bool gpu, int il, int T, int P, ggml_tensor * x_dev, ggml_tensor * out_dev,
                                        const Tail * tail) {
    auto key = std::make_tuple(gpu ? 1 : 0, il, T, P, gpu ? x_dev : nullptr, gpu ? out_dev : nullptr);
    G & g = graphs_[key];
    if (g.gf) return g;

    const int NODES = 256;
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * NODES + ggml_graph_overhead_custom(NODES, false);
    ip.no_alloc = true;
    g.ctx = ggml_init(ip);
    g.gf  = ggml_new_graph_custom(g.ctx, NODES, false);
    ggml_context * ctx = g.ctx;

    if (gpu) {
        g.x = x_dev;
    } else {
        g.x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg_.n_in, T);
        ggml_set_input(g.x);
    }
    ggml_tensor * sum = nullptr;
    if (P > 0) {
        // one token: P experts of it; more: P (token, expert) pairs, the
        // token's column gathered per pair
        const bool one = T == 1;
        auto new_ids = [&]() {
            ggml_tensor * t = one ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, P, 1)
                                  : ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, P);
            ggml_set_input(t);
            return t;
        };
        if (!one) {
            g.tok = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, P);
            ggml_set_input(g.tok);
        }
        g.wm = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, P, T);
        ggml_set_input(g.wm);

        Weights w;
        Ids ids;
        if (gpu) {
            // the roles' pools assign slots independently: one id row per role
            for (int r = 0; r < 3; ++r) {
                if (r == ExpertCache::GATE && !cache_.has_gate()) continue;
                g.ids[r] = new_ids();
            }
            if (cache_.has_gate()) w.gate = cache_.gate(il);
            w.up   = cache_.up(il);
            w.down = cache_.down(il);
            ids = { g.ids[0], g.ids[1], g.ids[2] };
        } else {
            // the model's tensors, indexed by the expert ids themselves
            g.ids[0] = new_ids();
            char nm[128];
            snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_exps.weight", il); w.gate = cache_.has_gate() ? model_.tensor(nm) : nullptr;
            snprintf(nm, sizeof(nm), "blk.%d.ffn_up_exps.weight",   il); w.up   = model_.tensor(nm);
            snprintf(nm, sizeof(nm), "blk.%d.ffn_down_exps.weight", il); w.down = model_.tensor(nm);
            ids = { w.gate ? g.ids[0] : nullptr, g.ids[0], g.ids[0] };
        }
        ggml_tensor * x3 = one ? ggml_reshape_3d(ctx, g.x, cfg_.n_in, 1, 1)
                               : ggml_reshape_3d(ctx, ggml_get_rows(ctx, g.x, g.tok), cfg_.n_in, 1, P);
        ggml_tensor * y  = ffn_(ctx, il, x3, ids, w);                                    // [n_out, P|1, 1|P]
        ggml_tensor * yt = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, y, cfg_.n_out, P)));  // [P, n_out]
        sum = ggml_mul_mat(ctx, yt, g.wm);                                               // [n_out, T]
    }
    if (!gpu) {
        g.out = sum;
        ggml_set_output(sum);
        ggml_build_forward_expand(g.gf, sum);
    } else if (tail) {
        (*tail)(ctx, g.gf, il, sum);
    } else {
        ggml_build_forward_expand(g.gf, ggml_cpy(ctx, sum, out_dev));
    }
    g.ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu ? gpu_ : cpu_));
    if (!ggml_gallocr_alloc_graph(g.ga, g.gf))
        throw std::runtime_error("hybrid experts: graph allocation failed");
    return g;
}

void HybridExperts::cpu_part(int il, int T, const float * x_host, float * out_host, bool keep) {
    using clk = std::chrono::steady_clock;
    const int pc = (int) c_ids.size();
    const auto t0 = clk::now();
    G & g = graph(false, il, T, pc, nullptr, nullptr, nullptr);
    std::vector<float> & wm = c_wm;
    wm.assign((size_t) pc * T, 0.0f);
    for (int i = 0; i < pc; ++i) wm[(size_t) (T == 1 ? 0 : c_tok[i]) * pc + i] = cw_[i];
    ggml_backend_tensor_set(g.x, x_host, 0, (size_t) cfg_.n_in * T * sizeof(float));
    if (g.tok) ggml_backend_tensor_set(g.tok, c_tok.data(), 0, pc * sizeof(int32_t));
    ggml_backend_tensor_set(g.ids[0], c_ids.data(), 0, pc * sizeof(int32_t));
    ggml_backend_tensor_set(g.wm,     wm.data(),    0, wm.size() * sizeof(float));
    if (ggml_backend_graph_compute(cpu_, g.gf) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("hybrid experts: CPU compute failed");
    ggml_backend_tensor_get(g.out, out_host, 0, (size_t) cfg_.n_out * T * sizeof(float));
    if (!keep) {
        free_graph(g);
        graphs_.erase(std::make_tuple(0, il, T, pc, (ggml_tensor *) nullptr, (ggml_tensor *) nullptr));
    }
    st_.cpu_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

void HybridExperts::cpu_only(int il, const float * x, const int32_t * ids, const float * w, int n, float * out) {
    c_tok.assign((size_t) n, 0);
    c_ids.assign(ids, ids + n);
    cw_.assign(w, w + n);
    cpu_part(il, 1, x, out, true);
}

bool HybridExperts::run(int il, int T, const int32_t * sel, const float * w,
                        ggml_tensor * x_dev, const float * x_host,
                        ggml_tensor * out_dev, float * out_host, int fetch, const Tail * tail) {
    using clk = std::chrono::steady_clock;
    const int nu = cfg_.n_used, ne = cfg_.n_expert;
    const bool keep = T <= KEEP_T;

    auto resident = [&](int e) {
        return cache_.resident(ExpertCache::UP, il, e) && cache_.resident(ExpertCache::DOWN, il, e) &&
               cache_.resident(ExpertCache::GATE, il, e);   // GATE answers for UP without a gate
    };

    // ---- bring the most used absent experts in first (prefill chunks) ----
    if (fetch > 0) {
        std::unordered_map<int, int> cnt;
        for (int i = 0; i < nu * T; ++i) if (!resident(sel[i])) cnt[sel[i]]++;
        std::vector<std::pair<int, int>> v(cnt.begin(), cnt.end());
        std::sort(v.begin(), v.end(), [](auto & a, auto & b) { return a.second > b.second; });
        // stay under what the layer can hold, or the fetches evict each other
        int room = std::min(fetch, cache_.capacity(il) - nu);
        for (size_t i = 0; i < v.size() && (int) i < room; ++i) {
            cache_.ensure_resident(il, v[i].first);
            st_.fetched++;
        }
    }

    // ---- split the pairs by residency ----
    const int32_t * sg = cache_.has_gate() ? cache_.slot_of_row(ExpertCache::GATE, il) : nullptr;
    const int32_t * su = cache_.slot_of_row(ExpertCache::UP,   il);
    const int32_t * sd = cache_.slot_of_row(ExpertCache::DOWN, il);
    g_tok.clear(); for (auto & v : g_ids) v.clear();
    c_tok.clear(); c_ids.clear();
    std::vector<float> & gw = g_wm;
    gw.clear(); cw_.clear();
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < nu; ++k) {
            const int e = sel[t * nu + k];
            if (e < 0 || e >= ne) throw std::runtime_error("hybrid experts: expert id out of range");
            if (resident(e)) {
                g_tok.push_back(t);
                g_ids[0].push_back(sg ? sg[e] : 0);
                g_ids[1].push_back(su[e]);
                g_ids[2].push_back(sd[e]);
                gw.push_back(w[t * nu + k]);
                cache_.touch(ExpertCache::GATE, il, e);
                cache_.touch(ExpertCache::UP,   il, e);
                cache_.touch(ExpertCache::DOWN, il, e);
            } else {
                c_tok.push_back(t);
                c_ids.push_back(e);
                cw_.push_back(w[t * nu + k]);
                if (keep) refill_cand_.push_back(il * ne + e);   // a prompt chunk fetched its own
            }
        }
    }
    const int pg_real = (int) g_tok.size();
    int pg = pg_real;
    if (pg > 0 && T > 1) {
        // pad with zero-weight copies of the first pair (a resident expert,
        // so real numbers: an unwritten slot could hold NaNs, and 0 * NaN is NaN)
        pg = (pg + PAD_P - 1) / PAD_P * PAD_P;
        while ((int) g_tok.size() < pg) {
            g_tok.push_back(g_tok[0]);
            for (auto & v : g_ids) v.push_back(v[0]);
            gw.push_back(0.0f);
        }
    }
    st_.gpu_pairs += pg_real;
    st_.cpu_pairs += c_tok.size();

    // ---- the GPU's share, queued ----
    const size_t out_bytes = (size_t) cfg_.n_out * T * sizeof(float);
    if (pg == 0 && !tail) {
        char * p = pinned(out_bytes);
        memset(p, 0, out_bytes);
        ggml_backend_tensor_set_async(gpu_, out_dev, p, 0, out_bytes);
    } else {
        G & g = graph(true, il, T, pg, x_dev, out_dev, tail);
        if (pg > 0) {
            const size_t n_wm = (size_t) pg * T;
            char * p = pinned(sizeof(int32_t) * pg * 4 + n_wm * sizeof(float));
            int32_t * ptok = (int32_t *) p;
            int32_t * pids = ptok + pg;
            float *   pwm  = (float *) (pids + 3 * pg);
            std::copy(g_tok.begin(), g_tok.end(), ptok);
            for (int r = 0; r < 3; ++r) std::copy(g_ids[r].begin(), g_ids[r].end(), pids + r * pg);
            std::fill(pwm, pwm + n_wm, 0.0f);
            for (int i = 0; i < pg; ++i) pwm[(size_t) g_tok[i] * pg + i] = gw[i];
            if (g.tok) ggml_backend_tensor_set_async(gpu_, g.tok, ptok, 0, pg * sizeof(int32_t));
            for (int r = 0; r < 3; ++r)
                if (g.ids[r]) ggml_backend_tensor_set_async(gpu_, g.ids[r], pids + r * pg, 0, pg * sizeof(int32_t));
            ggml_backend_tensor_set_async(gpu_, g.wm, pwm, 0, n_wm * sizeof(float));
        }
        if (ggml_graph_n_nodes(g.gf) > 0 && ggml_backend_graph_compute_async(gpu_, g.gf) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("hybrid experts: GPU compute failed");
        if (!keep) {   // its inputs are queued; the graph itself can go once the GPU is done
            ggml_backend_synchronize(gpu_);
            free_graph(g);
            graphs_.erase(std::make_tuple(1, il, T, pg, x_dev, out_dev));
        }
    }

    // ---- the CPU's share, meanwhile ----
    if (c_ids.empty()) return false;
    cpu_part(il, T, x_host, out_host, keep);
    return true;
}

void HybridExperts::run_gpu(int il, int T, const int32_t * sel, const float * w,
                            ggml_tensor * x_dev, ggml_tensor * out_dev, int slice) {
    using clk = std::chrono::steady_clock;
    const int nu = cfg_.n_used, ne = cfg_.n_expert;
    if (slice <= 0) slice = T;
    const uint64_t miss0 = cache_.stats().misses;
    if (pf_count_.empty()) pf_count_.assign((size_t) cfg_.n_layer * ne, 0);
    for (int i = 0; i < nu * T; ++i)
        if (sel[i] >= 0 && sel[i] < ne) pf_count_[(size_t) il * ne + sel[i]]++;

    // the distinct experts of a token range
    auto distinct = [&](int t0, int t1, std::vector<int32_t> & out) {
        in_union_.assign((size_t) ne, 0);
        out.clear();
        for (int i = t0 * nu; i < t1 * nu; ++i) {
            const int e = sel[i];
            if (e < 0 || e >= ne) throw std::runtime_error("hybrid experts: expert id out of range");
            if (!in_union_[(size_t) e]) { in_union_[(size_t) e] = 1; out.push_back(e); }
        }
    };
    std::vector<int32_t> uni, sg, su, sd;
    auto make_resident = [&](const std::vector<int32_t> & u) {
        sg.resize(u.size()); su.resize(u.size()); sd.resize(u.size());
        cache_.ensure(il, u.data(), (int) u.size(), sg.data(), su.data(), sd.data());
    };
    // stay under what the layer can hold, or the fetches evict each other
    const int room = cache_.capacity(il) - nu;
    distinct(0, T, uni);
    const bool whole = (int) uni.size() <= room;
    if (whole) make_resident(uni);

    const size_t meta = ggml_tensor_overhead() * 64 + ggml_graph_overhead_custom(64, false);
    if (big_meta_.size() < meta) big_meta_.resize(meta);
    if (!big_ga_) big_ga_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu_));
    const auto t0 = clk::now();
    for (int s0 = 0; s0 < T; s0 += slice) {
        const int ts = std::min(slice, T - s0);
        if (!whole) {
            distinct(s0, s0 + ts, uni);
            if ((int) uni.size() > room) throw std::runtime_error("hybrid experts: a slice needs more experts than the cache holds");
            make_resident(uni);
        }
        // expert -> slot per role, read after the fetches
        const int32_t * ru = cache_.slot_of_row(ExpertCache::UP,   il);
        const int32_t * rd = cache_.slot_of_row(ExpertCache::DOWN, il);
        const int32_t * rg = cache_.has_gate() ? cache_.slot_of_row(ExpertCache::GATE, il) : nullptr;
        const int n = nu * ts;
        big_ids_[0].resize((size_t) n); big_ids_[1].resize((size_t) n);
        std::vector<int32_t> gids(rg ? (size_t) n : 0);
        for (int i = 0; i < n; ++i) {
            const int e = sel[s0 * nu + i];
            big_ids_[0][(size_t) i] = ru[e];
            big_ids_[1][(size_t) i] = rd[e];
            if (rg) gids[(size_t) i] = rg[e];
            cache_.touch(ExpertCache::GATE, il, e);
            cache_.touch(ExpertCache::UP,   il, e);
            cache_.touch(ExpertCache::DOWN, il, e);
        }

        ggml_init_params ip{};
        ip.mem_size = big_meta_.size(); ip.mem_buffer = big_meta_.data(); ip.no_alloc = true;
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 64, false);
        ggml_tensor * x = ggml_view_2d(ctx, x_dev, cfg_.n_in, ts, x_dev->nb[1], (size_t) s0 * x_dev->nb[1]);
        auto new_ids = [&]() {
            ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, nu, ts);
            ggml_set_input(t);
            return t;
        };
        Ids ids;
        Weights wt;
        ids.up = new_ids(); ids.down = new_ids();
        if (rg) { ids.gate = new_ids(); wt.gate = cache_.gate(il); }
        wt.up = cache_.up(il); wt.down = cache_.down(il);
        ggml_tensor * wv = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, nu, ts);
        ggml_set_input(wv);
        ggml_tensor * y = ffn_(ctx, il, ggml_reshape_3d(ctx, x, cfg_.n_in, 1, ts), ids, wt);   // [n_out, nu, ts]
        y = ggml_mul(ctx, y, wv);
        ggml_tensor * sum = ggml_view_2d(ctx, y, cfg_.n_out, ts, y->nb[2], 0);
        for (int k = 1; k < nu; ++k)
            sum = ggml_add(ctx, sum, ggml_view_2d(ctx, y, cfg_.n_out, ts, y->nb[2], (size_t) k * y->nb[1]));
        ggml_build_forward_expand(gf, ggml_cpy(ctx, sum,
                ggml_view_2d(ctx, out_dev, cfg_.n_out, ts, out_dev->nb[1], (size_t) s0 * out_dev->nb[1])));
        if (!ggml_gallocr_alloc_graph(big_ga_, gf))
            throw std::runtime_error("hybrid experts: prompt graph allocation failed");
        ggml_backend_tensor_set(ids.up,   big_ids_[0].data(), 0, (size_t) n * sizeof(int32_t));
        ggml_backend_tensor_set(ids.down, big_ids_[1].data(), 0, (size_t) n * sizeof(int32_t));
        if (ids.gate) ggml_backend_tensor_set(ids.gate, gids.data(), 0, (size_t) n * sizeof(int32_t));
        ggml_backend_tensor_set(wv, w + (size_t) s0 * nu, 0, (size_t) n * sizeof(float));
        if (ggml_backend_graph_compute(gpu_, gf) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("hybrid experts: GPU compute failed");
        ggml_free(ctx);
    }
    st_.wait_ms += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    st_.gpu_pairs += (uint64_t) nu * T;
    st_.fetched   += cache_.stats().misses - miss0;
}

int HybridExperts::rewarm() {
    if (pf_count_.empty()) return 0;
    const int ne = cfg_.n_expert;
    const uint64_t miss0 = cache_.stats().misses;
    // an even share of the cache per layer, a little under so the shares
    // cannot evict each other
    const int share = std::max(cfg_.n_used, (int) (cache_.resident_fraction() * ne * 0.95));
    std::vector<std::vector<int32_t>> pick((size_t) cfg_.n_layer);
    std::vector<int32_t> order((size_t) ne);
    for (int il = 0; il < cfg_.n_layer; ++il) {
        if (!cache_.serves(il)) continue;
        const uint32_t * c = &pf_count_[(size_t) il * ne];
        int used = 0;
        for (int e = 0; e < ne; ++e) used += c[e] > 0;
        if (used == 0) continue;
        for (int e = 0; e < ne; ++e) order[(size_t) e] = e;
        const int n = std::min(share, used);
        std::partial_sort(order.begin(), order.begin() + n, order.end(),
                          [&](int32_t a, int32_t b) { return c[a] > c[b]; });
        pick[(size_t) il].assign(order.begin(), order.begin() + n);
    }
    // the picks already resident first, so the fetches below evict others
    for (int il = 0; il < cfg_.n_layer; ++il)
        for (int e : pick[(size_t) il]) {
            cache_.touch(ExpertCache::GATE, il, e);
            cache_.touch(ExpertCache::UP,   il, e);
            cache_.touch(ExpertCache::DOWN, il, e);
        }
    std::vector<int32_t> sg, su, sd;
    for (int il = 0; il < cfg_.n_layer; ++il) {
        const auto & p = pick[(size_t) il];
        if (p.empty()) continue;
        sg.resize(p.size()); su.resize(p.size()); sd.resize(p.size());
        cache_.ensure(il, p.data(), (int) p.size(), sg.data(), su.data(), sd.data());
    }
    pf_count_.clear();
    const int fetched = (int) (cache_.stats().misses - miss0);
    st_.fetched += (uint64_t) fetched;
    return fetched;
}

void HybridExperts::refill(int budget) {
    if (budget < 0) budget = refill_;
    if (budget <= 0 || refill_cand_.empty()) { refill_cand_.clear(); return; }
    for (int key : refill_cand_) missed_[key]++;
    std::sort(refill_cand_.begin(), refill_cand_.end(), [&](int a, int b) { return missed_[a] > missed_[b]; });
    for (size_t i = 0; i < refill_cand_.size() && budget > 0; ++i) {
        const int key = refill_cand_[i];
        if (i > 0 && key == refill_cand_[i - 1]) continue;
        cache_.ensure_resident(key / cfg_.n_expert, key % cfg_.n_expert);
        st_.fetched++;
        --budget;
    }
    refill_cand_.clear();
}

} // namespace questwend
