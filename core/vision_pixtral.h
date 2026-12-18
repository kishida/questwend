#pragma once

// Pixtral vision tower (mmproj projector_type "pixtral"), the one NemoChonk
// (Mistral 5) ships. The image keeps its aspect ratio: its long edge is brought
// to at most 1540 px and both sides to 28 px cells, so the token count varies
// per image. ViT with RMSNorm, axis-split 2D RoPE and a SwiGLU FFN; then
// Mistral Small 3.1's 2x2 patch merger and a GELU projector. An [IMG_BREAK]
// embedding closes every row but the last; the caller appends [IMG_END].
//
// Graph and preprocessing follow llama.cpp's tools/mtmd (pixtral.cpp and the
// OpenCV-style bicubic resize). Like InklingVision, the weights stay in RAM
// and are on the GPU only while an image is being encoded.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

typedef struct ggml_backend * ggml_backend_t;

namespace questwend {

class PixtralVision {
public:
    static constexpr const char * PROJECTOR = "pixtral";

    PixtralVision(const std::string & mmproj_path, ggml_backend_t backend);
    ~PixtralVision();

    int    n_embd() const;
    // [n_tokens * n_embd] floats, [IMG_BREAK]s included.
    std::vector<float> encode_rgb(const uint8_t * rgb, int w, int h);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace questwend
