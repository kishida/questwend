#pragma once

// Inkling 2 (arch "inkling2", incl. the looped Inkling-2-Mini) on its own
// engine. The architecture shares almost nothing with the Qwen-shaped graph in
// runtime.cpp -- attention residuals over depth, relative-position bias with
// per-query sinks, short convolutions on K / V / both block outputs, SiTU
// experts with per-expert scales, and a core of layers that runs several
// times -- so it gets its own graph builder instead of a branch at every step
// of the existing ones. Runtime forwards to it when the model is inkling2.

#include "engine.h"

#include <memory>
#include <vector>

namespace questwend {

class Model;

class InklingEngine : public Engine {
public:
    const char * name() const override { return "inkling2"; }
    InklingEngine(Model & model, const RuntimeConfig & cfg);
    ~InklingEngine();

    // Forward `tokens` at the current position; logits (n_vocab) of the last one.
    const std::vector<float> & decode(const std::vector<int32_t> & tokens);
    void prefill(const std::vector<int32_t> & tokens);
    void reset();
    // Image spans of the next decode / prefill / generate_spec, indices relative
    // to its tokens. The embeddings go in as they are, without the token norm.
    void set_embd_overrides(std::vector<Runtime::EmbdOverride> ovr);
    // prompt checkpoints: copy the state that cannot be truncated (conv states,
    // SWA rings) at the current position; rewind to the newest one at or before n
    void snapshot_ckpt();
    int  best_ckpt(int n) const;
    int  rewind_to(int n);
    int  n_past() const;
    const std::vector<int32_t> & kv_tokens() const;

    bool has_expert_cache() const;

    // Passes over the looped core: the current count, the most there is state
    // for, and the switch between requests. A switch resets the engine: every
    // layer after the core sees another input. False = out of range.
    int  loops() const;
    int  max_loops() const;
    bool set_loops(int n);
    // Switch mid-sequence and keep the KV. The tokens after it lack the KV of
    // the passes they skip; a later switch back reads those slots as they are.
    bool set_loops_keep(int n);

    // DSpark speculative greedy decode (--mtp with a dspark-*.gguf draft)
    bool has_draft() const;
    // sampler for generate_spec (null = greedy); it sees each emitted token's logits once
    void set_sampler(std::function<int32_t(const std::vector<float> &)> fn);
    void generate_spec(const std::vector<int32_t> & prompt, int max_new, int n_draft,
                       const std::function<bool(int32_t)> & on_token, int32_t * out_pending = nullptr,
                       bool ckpt_after_prefill = false);
    Runtime::CacheStats cache_stats() const;
    void set_progress_cb(std::function<void(int, int)> cb);

    struct Impl;
private:
    std::unique_ptr<Impl> impl_;
};

} // namespace questwend
