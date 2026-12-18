// Pixtral vision tower. Graph and preprocessing follow llama.cpp's tools/mtmd
// (models/pixtral.cpp, mtmd_graph::build_vit / build_rope_2d, the longest-edge
// preprocessor with its OpenCV bicubic resize; MIT), so the embeddings can be
// compared with it directly.

#include "vision_pixtral.h"
#include "gguf_util.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <thread>

namespace questwend {

namespace {

constexpr int GRAPH_NODES = 8192;

// OpenCV's INTER_CUBIC (a = -0.75, edge-clamped, no antialiasing) to floats in
// [0, 1], as mtmd_image_f32::resize_bicubic_opencv.
std::vector<float> resize_bicubic_opencv(const uint8_t * rgb, int w, int h, int tw, int th) {
    struct Filter { int idx[4]; float wt[4]; };
    auto filters = [](int in, int out) {
        std::vector<Filter> r((size_t) out);
        const double scale = (double) in / out;
        constexpr float a = -0.75f;
        for (int i = 0; i < out; ++i) {
            const float pos = (float) ((i + 0.5) * scale - 0.5);
            const int base = (int) std::floor(pos);
            const float x = pos - base, y = 1.0f - x;
            Filter & f = r[(size_t) i];
            for (int j = 0; j < 4; ++j) f.idx[j] = std::max(0, std::min(base + j - 1, in - 1));
            f.wt[0] = a * x * y * y;
            f.wt[1] = ((a + 2) * x - (a + 3)) * x * x + 1;
            f.wt[2] = ((a + 2) * y - (a + 3)) * y * y + 1;
            f.wt[3] = 1 - f.wt[0] - f.wt[1] - f.wt[2];
        }
        return r;
    };
    std::vector<float> out((size_t) tw * th * 3);
    if (tw == w && th == h) {
        for (size_t i = 0; i < out.size(); ++i) out[i] = rgb[i] / 255.0f;
        return out;
    }
    const auto cols = filters(w, tw), rows = filters(h, th);
    size_t o = 0;
    for (const auto & row : rows)
        for (const auto & col : cols) {
            float acc[3] = {};
            for (int j = 0; j < 4; ++j)
                for (int i = 0; i < 4; ++i) {
                    const uint8_t * p = rgb + ((size_t) row.idx[j] * w + col.idx[i]) * 3;
                    const float wt = col.wt[i] * row.wt[j];
                    for (int c = 0; c < 3; ++c) acc[c] += p[c] * wt;
                }
            for (float v : acc) out[o++] = v / 255.0f;
        }
    return out;
}

} // namespace

struct PixtralVision::Impl {
    int   n_layer = 0, dim = 0, n_head = 0, d_head = 0, proj_dim = 0;
    int   patch = 0, merge = 1, longest_edge = 0;
    float eps = 1e-5f, rope_base = 10000.0f;
    float mean[3] = { 0.5f, 0.5f, 0.5f }, sd[3] = { 0.5f, 0.5f, 0.5f };
    ggml_backend_t gpu  = nullptr;   // the caller's; may itself be the CPU
    ggml_backend_t cpu  = nullptr;
    ggml_context * host = nullptr;   // every weight, in RAM
    using Weights = std::map<std::string, ggml_tensor *>;
    Weights host_w;

    ~Impl() {
        if (cpu)  ggml_backend_free(cpu);
        if (host) ggml_free(host);
    }

    struct Graph {
        ggml_backend_t        backend = nullptr;
        ggml_context *        wctx = nullptr;
        ggml_backend_buffer_t wbuf = nullptr;
        Weights               w;
        ggml_context * ctx   = nullptr;
        ggml_cgraph *  gf    = nullptr;
        ggml_gallocr_t alloc = nullptr;
        ggml_tensor * pixels = nullptr, * pos_w = nullptr, * pos_h = nullptr, * out = nullptr;
        Graph() = default;
        Graph(const Graph &) = delete;
        Graph & operator=(const Graph &) = delete;
        ~Graph() {
            if (alloc) ggml_gallocr_free(alloc);
            if (ctx)   ggml_free(ctx);
            if (wbuf)  ggml_backend_buffer_free(wbuf);
            if (wctx)  ggml_free(wctx);
        }
    };

    void load(const std::string & path);
    bool prepare(Graph & g, ggml_backend_t be, int width, int height) const;
    bool build(Graph & g, int width, int height) const;
};

void PixtralVision::Impl::load(const std::string & path) {
    gguf_init_params ip{};
    ip.no_alloc = false;
    ip.ctx      = &host;
    gguf_context * gg = gguf_init_from_file(path.c_str(), ip);
    if (!gg) throw std::runtime_error("failed to open mmproj: " + path);
    struct Free { gguf_context * g; ~Free() { gguf_free(g); } } guard{ gg };

    n_layer      = (int) gguf_u32(gg, "clip.vision.block_count");
    dim          = (int) gguf_u32(gg, "clip.vision.embedding_length");
    n_head       = (int) gguf_u32(gg, "clip.vision.attention.head_count");
    proj_dim     = (int) gguf_u32(gg, "clip.vision.projection_dim");
    patch        = (int) gguf_u32(gg, "clip.vision.patch_size");
    merge        = (int) gguf_u32(gg, "clip.vision.spatial_merge_size", 1);
    longest_edge = (int) gguf_u32(gg, "clip.vision.preproc_image_size", 0);
    eps          = gguf_f32(gg, "clip.vision.attention.layer_norm_epsilon", 1e-5f);
    rope_base    = gguf_f32(gg, "clip.rope.freq_base", 10000.0f);
    if (!n_layer || !dim || !n_head || !proj_dim || !patch || !merge || !longest_edge)
        throw std::runtime_error("mmproj: missing clip.vision.* metadata");
    if (!gguf_bool(gg, "clip.use_silu", false))
        throw std::runtime_error("mmproj: pixtral without a SiLU FFN is not supported");
    d_head = dim / n_head;
    auto triple = [&](const char * key, float * v) {
        const int64_t k = gguf_find_key(gg, key);
        if (k < 0 || gguf_get_arr_type(gg, k) != GGUF_TYPE_FLOAT32 || gguf_get_arr_n(gg, k) != 3) return;
        std::copy_n((const float *) gguf_get_arr_data(gg, k), 3, v);
    };
    triple("clip.vision.image_mean", mean);
    triple("clip.vision.image_std", sd);

    size_t bytes = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(gg); ++i) {
        const char * name = gguf_get_tensor_name(gg, i);
        ggml_tensor * t = ggml_get_tensor(host, name);
        host_w[name] = t;
        bytes += ggml_nbytes(t);
    }
    for (const char * need : { "mm.patch_merger.weight", "mm.input_norm.weight", "v.token_embd.img_break" })
        if (!host_w.count(need)) throw std::runtime_error(std::string("mmproj: missing tensor ") + need);

    cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, std::max(4, (int) std::thread::hardware_concurrency() / 2));
    fprintf(stderr, "mmproj: %s | ViT %d layers dim=%d heads=%d, %dpx cells, long edge <= %d px, x %d"
                    " | %zu MB, in VRAM only while encoding\n",
            PixtralVision::PROJECTOR, n_layer, dim, n_head, patch * merge, longest_edge, proj_dim, bytes >> 20);
}

bool PixtralVision::Impl::prepare(Graph & g, ggml_backend_t be, int width, int height) const {
    g.backend = be;
    if (ggml_backend_is_cpu(be)) {
        g.w = host_w;
    } else {
        ggml_init_params wp{};
        wp.mem_size = ggml_tensor_overhead() * (host_w.size() + 1);
        wp.no_alloc = true;
        g.wctx = ggml_init(wp);
        for (const auto & kv : host_w) {
            ggml_tensor * t = ggml_dup_tensor(g.wctx, kv.second);
            ggml_set_name(t, kv.first.c_str());
            g.w[kv.first] = t;
        }
        g.wbuf = ggml_backend_alloc_ctx_tensors(g.wctx, be);
        if (!g.wbuf) return false;
        for (const auto & kv : host_w)
            ggml_backend_tensor_set(g.w[kv.first], kv.second->data, 0, ggml_nbytes(kv.second));
    }
    return build(g, width, height);
}

bool PixtralVision::Impl::build(Graph & g, int width, int height) const {
    const Weights & w = g.w;
    auto W = [&w](const std::string & name) -> ggml_tensor * {
        const auto it = w.find(name);
        if (it == w.end()) throw std::runtime_error("mmproj: missing tensor " + name);
        return it->second;
    };
    ggml_init_params p{};
    p.mem_size = ggml_tensor_overhead() * GRAPH_NODES + ggml_graph_overhead_custom(GRAPH_NODES, false);
    p.no_alloc = true;
    g.ctx = ggml_init(p);
    g.gf  = ggml_new_graph_custom(g.ctx, GRAPH_NODES, false);
    ggml_context * c = g.ctx;

    const int pw = width / patch, ph = height / patch, np = pw * ph;
    g.pixels = ggml_new_tensor_4d(c, GGML_TYPE_F32, width, height, 3, 1);
    g.pos_w  = ggml_new_tensor_1d(c, GGML_TYPE_I32, np);
    g.pos_h  = ggml_new_tensor_1d(c, GGML_TYPE_I32, np);
    for (ggml_tensor * t : { g.pixels, g.pos_w, g.pos_h }) ggml_set_input(t);

    auto rms = [&](ggml_tensor * x, const std::string & name) {
        return ggml_mul(c, ggml_rms_norm(c, x, eps), W(name));
    };
    auto mm = [&](const std::string & name, ggml_tensor * x) { return ggml_mul_mat(c, W(name), x); };

    ggml_tensor * cur = ggml_conv_2d(c, W("v.patch_embd.weight"), g.pixels, patch, patch, 0, 0, 1, 1);
    cur = ggml_cont(c, ggml_transpose(c, ggml_reshape_2d(c, cur, np, dim)));   // [dim, np]
    cur = rms(cur, "v.pre_ln.weight");

    // first half of each head rotates by the row, the second by the column;
    // the second half's frequencies are the odd ones (freq_scale shifts them)
    const float odd = std::pow(rope_base, -2.0f / (float) d_head);
    auto rope = [&](ggml_tensor * x) {
        x = ggml_rope_ext(c, x, g.pos_h, nullptr, d_head / 2, 0, 0, rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        x = ggml_rope_ext(c, x, g.pos_w, nullptr, d_head / 2, 0, 0, rope_base, odd, 0.0f, 1.0f, 0.0f, 0.0f);
        return ggml_rope_set_offset(x, d_head / 2);
    };
    const float kq_scale = 1.0f / std::sqrt((float) d_head);
    for (int il = 0; il < n_layer; ++il) {
        const std::string b = "v.blk." + std::to_string(il) + ".";
        ggml_tensor * x = rms(cur, b + "ln1.weight");
        auto heads = [&](const char * name) {
            return ggml_reshape_3d(c, mm(b + name, x), d_head, n_head, np);
        };
        ggml_tensor * q = ggml_permute(c, rope(heads("attn_q.weight")), 0, 2, 1, 3);
        ggml_tensor * k = ggml_permute(c, rope(heads("attn_k.weight")), 0, 2, 1, 3);
        ggml_tensor * v = ggml_permute(c, heads("attn_v.weight"), 0, 2, 1, 3);
        ggml_tensor * att = ggml_flash_attn_ext(c, q, ggml_cast(c, k, GGML_TYPE_F16), ggml_cast(c, v, GGML_TYPE_F16),
                                                nullptr, kq_scale, 0.0f, 0.0f);
        cur = ggml_add(c, mm(b + "attn_out.weight", ggml_reshape_2d(c, att, dim, np)), cur);

        x = rms(cur, b + "ln2.weight");
        x = ggml_mul(c, ggml_silu(c, mm(b + "ffn_gate.weight", x)), mm(b + "ffn_up.weight", x));
        cur = ggml_add(c, mm(b + "ffn_down.weight", x), cur);
    }

    // patch merger: unfold 2x2 cells (an im2col with a dummy kernel), project
    cur = rms(cur, "mm.input_norm.weight");
    cur = ggml_reshape_3d(c, cur, dim, pw, ph);
    cur = ggml_cont(c, ggml_permute(c, cur, 2, 0, 1, 3));   // [pw, ph, dim]
    ggml_tensor * kernel = ggml_view_3d(c, cur, merge, merge, cur->ne[2], 0, 0, 0);
    cur = ggml_im2col(c, kernel, cur, merge, merge, 0, 0, 1, 1, true, GGML_TYPE_F32);
    cur = ggml_reshape_2d(c, cur, cur->ne[0], cur->ne[1] * cur->ne[2]);
    cur = mm("mm.patch_merger.weight", cur);

    cur = mm("mm.2.weight", ggml_gelu(c, mm("mm.1.weight", cur)));

    // [IMG_BREAK] after every row but the last
    const int px = pw / merge, py = ph / merge;
    ggml_tensor * rows = ggml_reshape_3d(c, cur, proj_dim, px, py);
    ggml_tensor * brk  = ggml_repeat_4d(c, W("v.token_embd.img_break"), proj_dim, 1, py, 1);
    rows = ggml_concat(c, rows, brk, 1);
    cur = ggml_view_2d(c, rows, proj_dim, (int64_t) px * py + py - 1, ggml_row_size(rows->type, proj_dim), 0);
    cur = ggml_cont(c, cur);
    ggml_set_output(cur);
    g.out = cur;
    ggml_build_forward_expand(g.gf, cur);

    g.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(g.backend));
    return ggml_gallocr_alloc_graph(g.alloc, g.gf);
}

PixtralVision::PixtralVision(const std::string & path, ggml_backend_t backend) : impl_(new Impl()) {
    impl_->gpu = backend;
    impl_->load(path);
}
PixtralVision::~PixtralVision() = default;
int PixtralVision::n_embd() const { return impl_->proj_dim; }

std::vector<float> PixtralVision::encode_rgb(const uint8_t * rgb, int w, int h) {
    const Impl & im = *impl_;
    if (w <= 0 || h <= 0) throw std::runtime_error("vision: empty image");
    const int cell = im.patch * im.merge;

    // long edge down to longest_edge (rounding half to even), then each side
    // up to whole cells: the image is stretched to fit, not padded
    int tw = w, th = h;
    const double ratio = (double) std::max(w, h) / im.longest_edge;
    if (ratio > 1.0) {
        tw = std::max(1, (int) std::nearbyint(w / ratio));
        th = std::max(1, (int) std::nearbyint(h / ratio));
    }
    auto ceil_cell = [cell](int v) { return std::max(cell, (v + cell - 1) / cell * cell); };
    tw = ceil_cell(tw);
    th = ceil_cell(th);
    const std::vector<float> rs = resize_bicubic_opencv(rgb, w, h, tw, th);

    std::vector<float> px((size_t) tw * th * 3);   // planar, normalised
    for (int ch = 0; ch < 3; ++ch)
        for (size_t i = 0; i < (size_t) tw * th; ++i)
            px[(size_t) ch * tw * th + i] = (rs[i * 3 + ch] - im.mean[ch]) / im.sd[ch];
    const int pw = tw / im.patch, ph = th / im.patch;
    std::vector<int32_t> pos_w((size_t) pw * ph), pos_h((size_t) pw * ph);
    for (int i = 0; i < pw * ph; ++i) { pos_h[(size_t) i] = i / pw; pos_w[(size_t) i] = i % pw; }

    auto gp = std::make_unique<Impl::Graph>();
    if (!im.prepare(*gp, im.gpu, tw, th)) {
        gp.reset();
        gp = std::make_unique<Impl::Graph>();
        fprintf(stderr, "vision: no VRAM for a %dx%d image, encoding it on the CPU\n", tw, th);
        if (!im.prepare(*gp, im.cpu, tw, th))
            throw std::runtime_error("vision: not enough memory to encode the image");
    }
    Impl::Graph & g = *gp;
    ggml_backend_tensor_set(g.pixels, px.data(), 0, px.size() * sizeof(float));
    ggml_backend_tensor_set(g.pos_w, pos_w.data(), 0, pos_w.size() * sizeof(int32_t));
    ggml_backend_tensor_set(g.pos_h, pos_h.data(), 0, pos_h.size() * sizeof(int32_t));
    if (ggml_backend_graph_compute(g.backend, g.gf) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("mmproj: compute failed");
    std::vector<float> out((size_t) ggml_nelements(g.out));
    ggml_backend_tensor_get(g.out, out.data(), 0, out.size() * sizeof(float));
    fprintf(stderr, "vision: %dx%d -> %dx%d px, %d x %d cells, %zu tokens\n", w, h, tw, th,
            pw / im.merge, ph / im.merge, out.size() / (size_t) im.proj_dim);
    return out;
}

} // namespace questwend
