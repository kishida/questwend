#pragma once

// An architecture that runs on a graph builder of its own instead of the
// Qwen-shaped one in runtime.cpp (Inkling 2, NemoChonk). Runtime forwards its
// public calls here when the model is one of them; what an engine does not
// support it reports as such (has_draft() false, rewind_to() -1, ...).

#include "runtime.h"

#include <functional>
#include <vector>

namespace questwend {

class Engine {
public:
    virtual ~Engine() = default;

    virtual const char * name() const = 0;   // for "<name>: X is not supported"

    // Forward `tokens` at the current position; logits (n_vocab) of the last one.
    virtual const std::vector<float> & decode(const std::vector<int32_t> & tokens) = 0;
    virtual void prefill(const std::vector<int32_t> & tokens) = 0;
    virtual void reset() = 0;
    virtual void set_embd_overrides(std::vector<Runtime::EmbdOverride> ovr) = 0;

    virtual void snapshot_ckpt() = 0;
    virtual int  best_ckpt(int n) const = 0;
    virtual int  rewind_to(int n) = 0;
    virtual int  n_past() const = 0;
    virtual const std::vector<int32_t> & kv_tokens() const = 0;

    virtual bool has_expert_cache() const = 0;
    virtual Runtime::CacheStats cache_stats() const = 0;
    virtual void set_progress_cb(std::function<void(int, int)> cb) = 0;

    // looped core (inkling2); 0 / 0 / false elsewhere
    virtual int  loops() const { return 0; }
    virtual int  max_loops() const { return 0; }
    virtual bool set_loops(int) { return false; }
    virtual bool set_loops_keep(int) { return false; }

    // speculative decode with a draft the engine owns
    virtual bool has_draft() const { return false; }
    virtual void set_sampler(std::function<int32_t(const std::vector<float> &)>) {}
    virtual void generate_spec(const std::vector<int32_t> & prompt, int max_new, int n_draft,
                               const std::function<bool(int32_t)> & on_token, int32_t * out_pending,
                               bool ckpt_after_prefill) = 0;
};

} // namespace questwend
