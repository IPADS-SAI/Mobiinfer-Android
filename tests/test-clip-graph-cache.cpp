#include "clip.h"
#include "clip-impl.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        ++g_fail; \
    } else { \
        ++g_pass; \
    } \
} while (0)

#define CHECKF(cond, fmt, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, __VA_ARGS__); \
        ++g_fail; \
    } else { \
        ++g_pass; \
    } \
} while (0)

static float det_val(uint32_t seed, size_t idx, float scale) {
    uint32_t x = seed * 2654435761u ^ static_cast<uint32_t>(idx * 2246822519u + 0x9e3779b9u);
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    const float u = static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f; // [-1, 1)
    return u * scale;
}

static bool write_synthetic_qwen3vl_mmproj(const std::string & path) {
    constexpr int n_embd    = 32;
    constexpr int n_head    = 2;
    constexpr int n_ff      = 64;
    constexpr int n_layer   = 1;
    constexpr int proj_dim  = 16;
    constexpr int patch_sz  = 4;
    constexpr int n_merge   = 2;
    constexpr int n_side    = 4; // 4x4 native patches => 16x16 native image
    constexpr int img_size  = n_side * patch_sz;

    gguf_context * gctx = gguf_init_empty();
    if (!gctx) {
        return false;
    }

    gguf_set_val_str (gctx, "general.architecture",                 "clip");
    gguf_set_val_str (gctx, "general.name",                         "synthetic-qwen3vl-test");
    gguf_set_val_bool(gctx, "clip.has_vision_encoder",              true);
    gguf_set_val_str (gctx, "clip.projector_type",                  "qwen3vl_merger");
    gguf_set_val_bool(gctx, "clip.use_gelu",                        true);
    gguf_set_val_u32 (gctx, "clip.vision.embedding_length",         n_embd);
    gguf_set_val_u32 (gctx, "clip.vision.attention.head_count",     n_head);
    gguf_set_val_u32 (gctx, "clip.vision.feed_forward_length",      n_ff);
    gguf_set_val_u32 (gctx, "clip.vision.block_count",              n_layer);
    gguf_set_val_u32 (gctx, "clip.vision.projection_dim",           proj_dim);
    gguf_set_val_f32 (gctx, "clip.vision.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_u32 (gctx, "clip.vision.image_size",               img_size);
    gguf_set_val_u32 (gctx, "clip.vision.patch_size",               patch_sz);
    gguf_set_val_u32 (gctx, "clip.vision.spatial_merge_size",       n_merge);

    const float mean[3] = { 0.5f, 0.5f, 0.5f };
    const float stdv[3] = { 0.5f, 0.5f, 0.5f };
    gguf_set_arr_data(gctx, "clip.vision.image_mean", GGUF_TYPE_FLOAT32, mean, 3);
    gguf_set_arr_data(gctx, "clip.vision.image_std",  GGUF_TYPE_FLOAT32, stdv, 3);

    const size_t mem_size = 4u * 1024u * 1024u;
    struct ggml_init_params params = {
        /*.mem_size   =*/ mem_size,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        gguf_free(gctx);
        return false;
    }

    uint32_t seed = 1;
    auto add_f32 = [&](const char * name, int64_t ne0, int64_t ne1 = 1, float scale = 0.08f, float bias_val = 0.0f) {
        ggml_tensor * t = (ne1 == 1)
            ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0)
            : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name);
        float * data = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) {
            data[i] = bias_val + det_val(seed, static_cast<size_t>(i), scale);
        }
        ++seed;
        gguf_add_tensor(gctx, t);
    };

    auto add_conv_f16 = [&](const char * name) {
        ggml_tensor * t = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, patch_sz, patch_sz, 3, n_embd);
        ggml_set_name(t, name);
        ggml_fp16_t * data = static_cast<ggml_fp16_t *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) {
            data[i] = ggml_fp32_to_fp16(det_val(seed, static_cast<size_t>(i), 0.1f));
        }
        ++seed;
        gguf_add_tensor(gctx, t);
    };

    add_conv_f16("v.patch_embd.weight");
    add_conv_f16("v.patch_embd.weight.1");
    add_f32("v.patch_embd.bias",        n_embd);
    add_f32("v.position_embd.weight",   n_embd, n_side * n_side, 0.15f);

    add_f32("v.blk.0.ln1.weight",       n_embd, 1, 0.05f, 1.0f);
    add_f32("v.blk.0.ln1.bias",         n_embd);
    add_f32("v.blk.0.attn_qkv.weight",  n_embd, 3 * n_embd);
    add_f32("v.blk.0.attn_qkv.bias",    3 * n_embd);
    add_f32("v.blk.0.attn_out.weight",  n_embd, n_embd);
    add_f32("v.blk.0.attn_out.bias",    n_embd);
    add_f32("v.blk.0.ln2.weight",       n_embd, 1, 0.05f, 1.0f);
    add_f32("v.blk.0.ln2.bias",         n_embd);
    add_f32("v.blk.0.ffn_up.weight",    n_embd, n_ff);
    add_f32("v.blk.0.ffn_up.bias",      n_ff);
    add_f32("v.blk.0.ffn_down.weight",  n_ff, n_embd);
    add_f32("v.blk.0.ffn_down.bias",    n_embd);

    add_f32("v.post_ln.weight",         n_embd, 1, 0.05f, 1.0f);
    add_f32("v.post_ln.bias",           n_embd);

    const int merged_embd = n_embd * n_merge * n_merge;
    add_f32("mm.0.weight",              merged_embd, merged_embd);
    add_f32("mm.0.bias",                merged_embd);
    add_f32("mm.2.weight",              merged_embd, proj_dim);
    add_f32("mm.2.bias",                proj_dim);

    const bool ok = gguf_write_to_file(gctx, path.c_str(), false);
    ggml_free(ctx);
    gguf_free(gctx);
    return ok;
}

static clip_image_f32 * make_synthetic_image(int nx, int ny, uint32_t seed) {
    clip_image_f32 * img = clip_image_f32_init();
    img->nx = nx;
    img->ny = ny;
    img->buf.resize(static_cast<size_t>(nx) * static_cast<size_t>(ny) * 3u);
    for (size_t i = 0; i < img->buf.size(); ++i) {
        img->buf[i] = det_val(seed, i, 1.0f);
    }
    return img;
}

struct EvalStats {
    int upscale_ops      = 0;
    int cached_pos_nodes = 0;
    int total_ops        = 0;
    const ggml_tensor * last_node_ptr = nullptr;
    std::vector<float>  cached_pos_snapshot;
    std::vector<float>  inp_raw_snapshot;
};

static bool eval_stats_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = static_cast<EvalStats *>(user_data);
    if (ask) {
        st->total_ops++;
        st->last_node_ptr = t;
        if (t->op == GGML_OP_UPSCALE) {
            st->upscale_ops++;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s] != nullptr) {
                if (std::strcmp(t->src[s]->name, "cached_learned_pos_embd") == 0) {
                    st->cached_pos_nodes++;
                    if (st->cached_pos_snapshot.empty() && t->src[s]->data != nullptr) {
                        st->cached_pos_snapshot.resize(ggml_nelements(t->src[s]));
                        ggml_backend_tensor_get(t->src[s], st->cached_pos_snapshot.data(), 0, ggml_nbytes(t->src[s]));
                    }
                } else if (std::strcmp(t->src[s]->name, "inp_raw") == 0 && t->src[s]->data != nullptr) {
                    st->inp_raw_snapshot.resize(ggml_nelements(t->src[s]));
                    ggml_backend_tensor_get(t->src[s], st->inp_raw_snapshot.data(), 0, ggml_nbytes(t->src[s]));
                }
            }
        }
    }
    return true;
}

static std::vector<float> compute_reference_resized_pos_embd(
        const std::string & model_path, int n_embd, int n_side, int out_w, int out_h) {
    struct ggml_context * meta = nullptr;
    struct gguf_init_params gparams = { /*.no_alloc=*/ false, /*.ctx=*/ &meta };
    gguf_context * gctx = gguf_init_from_file(model_path.c_str(), gparams);
    CHECK(gctx != nullptr && meta != nullptr, "loaded synthetic GGUF for reference pos_embd");
    ggml_tensor * pos_src = ggml_get_tensor(meta, "v.position_embd.weight");
    CHECK(pos_src != nullptr, "found v.position_embd.weight");

    const size_t work_size = 4u * 1024u * 1024u;
    struct ggml_init_params wparams = { work_size, nullptr, false };
    ggml_context * wctx = ggml_init(wparams);
    ggml_tensor * src = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, pos_src->ne[0], pos_src->ne[1]);
    std::memcpy(src->data, pos_src->data, ggml_nbytes(pos_src));
    ggml_tensor * t = ggml_reshape_3d(wctx, src, n_embd, n_side, n_side);
    t = ggml_permute(wctx, t, 2, 0, 1, 3);
    t = ggml_cont(wctx, t);
    t = ggml_interpolate(wctx, t, out_w, out_h, n_embd, 1,
                         GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ANTIALIAS);
    t = ggml_permute(wctx, t, 1, 2, 0, 3);
    ggml_tensor * out = ggml_cont_2d(wctx, t, n_embd, (int64_t) out_w * out_h);

    ggml_cgraph * gf = ggml_new_graph(wctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_graph_compute(cpu, gf);
    std::vector<float> res(ggml_nelements(out));
    std::memcpy(res.data(), out->data, ggml_nbytes(out));

    ggml_backend_free(cpu);
    ggml_free(wctx);
    ggml_free(meta);
    gguf_free(gctx);
    return res;
}

static std::vector<float> encode_once(clip_ctx * ctx, int nx, int ny, uint32_t seed) {
    clip_image_f32 * img = make_synthetic_image(nx, ny, seed);
    const int n_tokens = clip_n_output_tokens(ctx, img);
    const int n_embd   = clip_n_mmproj_embd(ctx);
    std::vector<float> out(static_cast<size_t>(n_tokens) * static_cast<size_t>(n_embd), 0.0f);
    const bool ok = clip_image_encode(ctx, 2, img, out.data());
    clip_image_f32_free(img);
    CHECK(ok, "clip_image_encode succeeded");
    return out;
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) {
        return 1e9f;
    }
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return 1e9f;
        }
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

static std::vector<float> encode_with_fresh_ctx(const std::string & model_path, int nx, int ny, uint32_t seed) {
    clip_context_params cparams = {};
    cparams.use_gpu          = false;
    cparams.flash_attn_type  = CLIP_FLASH_ATTN_TYPE_DISABLED;
    cparams.image_max_tokens = 64;
    clip_init_result res = clip_init(model_path.c_str(), cparams);
    CHECK(res.ctx_v != nullptr, "fresh clip_init succeeded");
    std::vector<float> out;
    if (res.ctx_v) {
        out = encode_once(res.ctx_v, nx, ny, seed);
        clip_free(res.ctx_v);
    }
    return out;
}

int main() {
    std::string tmp_path = "/tmp/test-clip-graph-cache-";
#if defined(__unix__) || defined(__APPLE__)
    tmp_path += std::to_string(static_cast<long>(getpid()));
#else
    tmp_path += "win";
#endif
    tmp_path += ".gguf";

    CHECK(write_synthetic_qwen3vl_mmproj(tmp_path), "wrote synthetic qwen3vl mmproj GGUF");

    EvalStats stats;
    clip_context_params cparams = {};
    cparams.use_gpu          = false;
    cparams.flash_attn_type  = CLIP_FLASH_ATTN_TYPE_DISABLED;
    cparams.image_max_tokens = 64;
    cparams.cb_eval          = eval_stats_cb;
    cparams.cb_eval_user_data = &stats;

    clip_init_result res = clip_init(tmp_path.c_str(), cparams);
    CHECK(res.ctx_v != nullptr, "clip_init succeeded on synthetic mmproj");
    if (!res.ctx_v) {
        std::remove(tmp_path.c_str());
        return 1;
    }

    // 1. Native resolution (16x16): repeated same-shape encodes hit graph_cache
    //    and must match fresh cold encodes bit-for-bit, while producing distinct
    //    outputs for distinct input images.
    stats.inp_raw_snapshot.clear();
    const auto native_a = encode_once(res.ctx_v, 16, 16, 101);
    const ggml_tensor * native_a_out = stats.last_node_ptr;

    // Verify HWC->CHW transpose matches scalar reference bit-for-bit.
    {
        clip_image_f32 * ref_img = make_synthetic_image(16, 16, 101);
        const size_t n_pix = 16u * 16u;
        std::vector<float> expected_chw(3u * n_pix);
        for (size_t p = 0; p < n_pix; ++p) {
            expected_chw[p]             = ref_img->buf[3u * p + 0u];
            expected_chw[n_pix + p]     = ref_img->buf[3u * p + 1u];
            expected_chw[2u * n_pix + p] = ref_img->buf[3u * p + 2u];
        }
        clip_image_f32_free(ref_img);
        CHECKF(max_abs_diff(stats.inp_raw_snapshot, expected_chw) == 0.0f,
               "HWC->CHW inp_raw mismatch: max_abs=%g",
               max_abs_diff(stats.inp_raw_snapshot, expected_chw));
    }

    const auto native_b = encode_once(res.ctx_v, 16, 16, 202);
    const ggml_tensor * native_b_out = stats.last_node_ptr;
    CHECK(native_a_out != nullptr && native_a_out == native_b_out,
          "same-shape repeat reused identical graph output tensor pointer");

    const auto native_c = encode_once(res.ctx_v, 16, 16, 101);
    const auto fresh_native_b = encode_with_fresh_ctx(tmp_path, 16, 16, 202);

    CHECKF(max_abs_diff(native_a, native_c) == 0.0f,
           "cached repeat encode mismatch: max_abs=%g", max_abs_diff(native_a, native_c));
    CHECKF(max_abs_diff(native_b, fresh_native_b) == 0.0f,
           "cached same-shape distinct image mismatch vs fresh ctx: max_abs=%g",
           max_abs_diff(native_b, fresh_native_b));
    CHECK(max_abs_diff(native_a, native_b) > 1e-4f,
          "distinct images produced distinct embeddings (inp_raw refilled on cache hit)");

    // 2. Non-native resolution (24x16): exercises resize_position_embeddings() cache.
    //    Verify 0 in-graph GGML_OP_UPSCALE ops, bit-exact match vs standalone
    //    ggml_interpolate reference, and bit-exact parity across repeats.
    stats.upscale_ops      = 0;
    stats.cached_pos_nodes = 0;
    stats.total_ops        = 0;
    stats.cached_pos_snapshot.clear();
    const auto resized_a = encode_once(res.ctx_v, 24, 16, 303);
    const auto resized_b = encode_once(res.ctx_v, 24, 16, 404);
    CHECKF(stats.upscale_ops == 0,
           "expected 0 in-graph UPSCALE ops with cached learned_pos_embd, got %d",
           stats.upscale_ops);
    CHECK(stats.cached_pos_nodes > 0, "graph consumed cached_learned_pos_embd tensor");
    CHECK(stats.total_ops > 0, "eval callback observed ViT graph ops");

    const auto ref_pos_24x16 = compute_reference_resized_pos_embd(tmp_path, 32, 4, 6, 4);
    CHECKF(max_abs_diff(stats.cached_pos_snapshot, ref_pos_24x16) == 0.0f,
           "cached_learned_pos_embd differs from in-graph ggml_interpolate: max_abs=%g",
           max_abs_diff(stats.cached_pos_snapshot, ref_pos_24x16));

    const auto fresh_resized_a = encode_with_fresh_ctx(tmp_path, 24, 16, 303);
    const auto fresh_resized_b = encode_with_fresh_ctx(tmp_path, 24, 16, 404);
    CHECKF(max_abs_diff(resized_a, fresh_resized_a) == 0.0f,
           "resized pos_embd cold miss mismatch: max_abs=%g",
           max_abs_diff(resized_a, fresh_resized_a));
    CHECKF(max_abs_diff(resized_b, fresh_resized_b) == 0.0f,
           "resized pos_embd graph+pos cache hit mismatch: max_abs=%g",
           max_abs_diff(resized_b, fresh_resized_b));

    // 3. Shape switching + pos_embd_cache LRU eviction (>4 distinct non-native shapes).
    const int shapes[][2] = {
        { 16, 24 },
        { 24, 24 },
        { 32, 16 },
        { 16, 32 },
        { 32, 24 },
        { 24, 16 }, // re-enters after LRU eviction
    };
    uint32_t s = 500;
    for (const auto & sh : shapes) {
        stats.upscale_ops = 0;
        const auto got1  = encode_once(res.ctx_v, sh[0], sh[1], s);
        const auto got2  = encode_once(res.ctx_v, sh[0], sh[1], s + 1);
        const auto ref1  = encode_with_fresh_ctx(tmp_path, sh[0], sh[1], s);
        const auto ref2  = encode_with_fresh_ctx(tmp_path, sh[0], sh[1], s + 1);
        CHECKF(stats.upscale_ops == 0,
               "shape %dx%d should not run in-graph UPSCALE (got %d)",
               sh[0], sh[1], stats.upscale_ops);
        CHECKF(max_abs_diff(got1, ref1) == 0.0f,
               "shape %dx%d first encode mismatch: max_abs=%g",
               sh[0], sh[1], max_abs_diff(got1, ref1));
        CHECKF(max_abs_diff(got2, ref2) == 0.0f,
               "shape %dx%d cached repeat mismatch: max_abs=%g",
               sh[0], sh[1], max_abs_diff(got2, ref2));
        s += 10;
    }

    // 4. Token limit update (triggers warmup_image_size upsize + graph_cache invalidation).
    clip_set_image_token_limits(res.ctx_v, 4, 128);
    const auto post_resize = encode_once(res.ctx_v, 24, 16, 404);
    CHECKF(max_abs_diff(post_resize, fresh_resized_b) == 0.0f,
           "post-token-limit-update encode mismatch: max_abs=%g",
           max_abs_diff(post_resize, fresh_resized_b));

    clip_free(res.ctx_v);
    std::remove(tmp_path.c_str());

    std::printf("test-clip-graph-cache: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
