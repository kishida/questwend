#pragma once

// Mistral NemoChonk (arch "nemochonk", "Mistral 5") on its own engine. Its
// graph follows llama.cpp's src/models/nemochonk.cpp (ggml-org/llama.cpp#35028
// and #35052) op for op, so the two can be diffed tensor by tensor:
//
//   residual   three static hyper-connection streams: every block reads a
//              weighted sum of them through an RMSNorm and writes its output
//              back with per-stream weights (the retention matrix is diagonal)
//   mixer      Gated DeltaProduct -- a gated delta net with three Householder
//              updates per token, run as three steps of the ordinary kernel --
//              or multi-query attention without RoPE whose mask a lightning
//              indexer narrows to the top 2048 cached tokens
//   FFN        latent MoE (the router and the experts read the residual from
//              BEFORE the mixer; the experts work in a 768-wide latent space),
//              a dense relu^2 FFN, or none
//
// Weights that do not fit the GPU leave their routed experts in host memory,
// where the backend scheduler runs them on the CPU.

#include "engine.h"

#include <memory>

namespace questwend {

class Model;

class NemoEngine : public Engine {
public:
    NemoEngine(Model & model, const RuntimeConfig & cfg);
    ~NemoEngine() override;

    const char * name() const override { return "nemochonk"; }

    const std::vector<float> & decode(const std::vector<int32_t> & tokens) override;
    void prefill(const std::vector<int32_t> & tokens) override;
    void reset() override;
    void set_embd_overrides(std::vector<Runtime::EmbdOverride> ovr) override;

    void snapshot_ckpt() override;
    int  best_ckpt(int n) const override;
    int  rewind_to(int n) override;
    int  n_past() const override;
    const std::vector<int32_t> & kv_tokens() const override;

    bool has_expert_cache() const override { return false; }
    Runtime::CacheStats cache_stats() const override { return {}; }
    void set_progress_cb(std::function<void(int, int)> cb) override;

    bool has_draft() const override;
    void set_sampler(std::function<int32_t(const std::vector<float> &)> fn) override;
    void generate_spec(const std::vector<int32_t> & prompt, int max_new, int n_draft,
                       const std::function<bool(int32_t)> & on_token, int32_t * out_pending,
                       bool ckpt_after_prefill) override;

    struct Impl;
private:
    std::unique_ptr<Impl> impl_;
};

} // namespace questwend
