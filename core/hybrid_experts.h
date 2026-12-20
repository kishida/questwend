#pragma once
// Routed experts the way qwencpp runs them, whatever the model: the experts
// stay in RAM, a VRAM slot cache (ExpertCache) holds the ones in use, and each
// layer's selection is split in two -- the (token, expert) pairs whose expert
// is resident run on the GPU, the rest on the CPU from the RAM copy, at the
// same time. The CPU's share is handed back to the caller, which adds it
// where the model needs it (for most models the residual; for a model that
// normalises the routed sum, before that norm).
//
// The model supplies its expert FFN (SwiGLU over gate/up/down, relu^2 over
// up/down, ...) as a function over a list of pairs, built once per graph
// shape and run on both sides: on the GPU against the cache's slot pools, on
// the CPU against the model's own expert tensors.

#include "expert_cache.h"

#include <cstdint>
#include <functional>
#include <map>
#include <tuple>
#include <unordered_map>
#include <vector>

struct ggml_tensor;
struct ggml_context;
struct ggml_cgraph;
typedef struct ggml_backend *        ggml_backend_t;
typedef struct ggml_gallocr *        ggml_gallocr_t;
typedef struct ggml_backend_buffer * ggml_backend_buffer_t;

namespace questwend {

class Model;

class HybridExperts {
public:
    // one tensor per role: the slot pools on the GPU, the model's tensors on
    // the CPU. gate is null for up/down experts.
    struct Weights { ggml_tensor * gate = nullptr, * up = nullptr, * down = nullptr; };
    // expert ids per role (slot ids on the GPU; the roles' pools assign slots
    // independently), each [1, P]
    struct Ids { ggml_tensor * gate = nullptr, * up = nullptr, * down = nullptr; };
    // The expert FFN over P pairs, for ggml_mul_mat_id: either one token and
    // P experts (T == 1: x [n_in, 1, 1], ids [P, 1] -> [n_out, P, 1]) or P
    // tokens of one expert each (x [n_in, 1, P], ids [1, P] -> [n_out, 1, P]).
    using Ffn = std::function<ggml_tensor *(ggml_context *, int il, ggml_tensor * x,
                                            const Ids & ids, const Weights & w)>;
    // What the GPU graph does with its weighted sum (sum [n_out, T], null when
    // the GPU has no pairs), in place of writing it to out_dev: a model can
    // fold its residual or shared expert into the same graph. It is built
    // once per (layer, T, pair count) and kept.
    using Tail = std::function<void(ggml_context *, ggml_cgraph *, int il, ggml_tensor * sum)>;
    struct Config {
        int n_layer = 0, n_expert = 0, n_used = 0;
        int n_in = 0, n_out = 0;   // the FFN's input / output widths
    };

    HybridExperts(Model & model, ExpertCache & cache, ggml_backend_t gpu, ggml_backend_t cpu,
                  const Config & cfg, Ffn ffn);
    ~HybridExperts();

    // Layer `il`'s routed experts for T tokens.
    //  sel, w   [n_used, T] on the host: the router's picks and their weights
    //  x_dev    [n_in, T] (contiguous) on the GPU: the FFN input
    //  x_host   the same, on the host (the CPU's input)
    //  out_dev  [n_out, T] on the GPU: receives the GPU pairs' weighted sum,
    //           queued on the GPU's stream (zeros when it has none)
    //  out_host [n_out, T]: receives the CPU pairs' weighted sum
    //  fetch    absent experts to bring into VRAM before the split, the most
    //           used first (0 for a decode token: refill() does it after)
    // Returns whether the CPU had any pairs (out_host is left as is if not).
    // The GPU work is still running on return: synchronize before reading
    // out_dev or reusing x_dev.
    bool run(int il, int T, const int32_t * sel, const float * w,
             ggml_tensor * x_dev, const float * x_host,
             ggml_tensor * out_dev, float * out_host, int fetch, const Tail * tail = nullptr);

    // A prompt chunk, all on the GPU: the experts its T tokens pick are made
    // resident (all of them at once when they fit the layer's slots, else
    // slice by slice) and the FFN runs over slices of at most `slice` tokens
    // in the usual mul_mat_id layout (x [n_in, 1, t], ids [n_used, t]).
    // Writes the weighted sum to out_dev [n_out, T]; returns when it is done.
    // The experts cross PCIe once per chunk instead of the CPU computing the
    // misses, which is what makes a long chunk worth it.
    void run_gpu(int il, int T, const int32_t * sel, const float * w,
                 ggml_tensor * x_dev, ggml_tensor * out_dev, int slice);

    // After a prompt: run_gpu leaves the cache holding the last layers'
    // experts only (each layer evicts the one before), so a decode would send
    // the early layers to the CPU. This refills every layer with its experts
    // the prompt used most, an even share of the cache each, and forgets the
    // counts. Returns the experts fetched; a no-op without a prompt since.
    int rewarm();
    bool rewarm_pending() const { return !pf_count_.empty(); }

    // The CPU's side alone, one token: experts ids[0..n) weighted by w, on x.
    void cpu_only(int il, const float * x, const int32_t * ids, const float * w, int n, float * out);

    // After a token: pull the experts the CPU was handed most often into
    // VRAM, `budget` of them (refill_per_token() by default).
    void refill(int budget = -1);
    int  refill_per_token() const { return refill_; }

    struct Stats { uint64_t gpu_pairs = 0, cpu_pairs = 0, fetched = 0;
                   double cpu_ms = 0, wait_ms = 0; };
    const Stats & stats() const { return st_; }
    void reset_stats() { st_ = Stats{}; }

private:
    struct G {
        ggml_context * ctx = nullptr;
        ggml_cgraph *  gf  = nullptr;
        ggml_gallocr_t ga  = nullptr;
        ggml_tensor * x = nullptr, * tok = nullptr, * wm = nullptr, * out = nullptr;
        ggml_tensor * ids[3] = { nullptr, nullptr, nullptr };
    };
    // a graph over P pairs of T tokens; gpu: on the slot pools, reading
    // x_dev, writing out_dev; cpu: on the model's tensors, own input/output
    G & graph(bool gpu, int il, int T, int P, ggml_tensor * x_dev, ggml_tensor * out_dev, const Tail * tail);
    void cpu_part(int il, int T, const float * x_host, float * out_host, bool keep);
    void free_graph(G & g);

    // run_gpu's graphs: built per slice in reused metadata, one allocator
    std::vector<char> big_meta_;
    ggml_gallocr_t    big_ga_ = nullptr;
    std::vector<int32_t> big_ids_[2];
    std::vector<uint8_t> in_union_;
    std::vector<uint32_t> pf_count_;   // [n_layer * n_expert] prompt picks since the last rewarm

    Model &        model_;
    ExpertCache &  cache_;
    ggml_backend_t gpu_, cpu_;
    Config         cfg_;
    Ffn            ffn_;
    int            refill_ = 4;
    std::map<std::tuple<int, int, int, int, ggml_tensor *, ggml_tensor *>, G> graphs_;   // (gpu, il, T, P, x, out)

    // host scratch, pinned where the GPU backend offers it
    ggml_backend_buffer_t pin_buf_ = nullptr;
    char *  pin_ = nullptr;
    size_t  pin_cap_ = 0;
    char *  pinned(size_t bytes);
    std::vector<int32_t> g_tok, g_ids[3], c_tok, c_ids;
    std::vector<float>   g_wm, c_wm, cw_;
    std::unordered_map<int, uint32_t> missed_;   // layer*n_expert+e -> CPU computations
    std::vector<int>     refill_cand_;
    Stats st_;
};

} // namespace questwend
