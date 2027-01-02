#pragma once
// Small CPU Qwen3-VL projector, loaded so the dense session takes its mtmd text path.
static float mmproj_value(uint32_t seed, size_t idx, float scale) {
    uint32_t x = seed * 2654435761u ^ static_cast<uint32_t>(idx * 2246822519u + 0x9e3779b9u);
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    return (static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f) * scale;
}

// Tiny qwen3vl_merger projector (the portable default dense model is Qwen3-VL).
static void write_mmproj(const std::string & path) {
    constexpr int n_embd = 32, n_ff = 64, proj_dim = 64, patch = 4, merge = 2, side = 4;
    gguf_context_ptr gctx(gguf_init_empty());
    gguf_set_val_str (gctx.get(), "general.architecture", "clip");
    gguf_set_val_bool(gctx.get(), "clip.has_vision_encoder", true);
    gguf_set_val_str (gctx.get(), "clip.projector_type", "qwen3vl_merger");
    gguf_set_val_bool(gctx.get(), "clip.use_gelu", true);
    gguf_set_val_u32 (gctx.get(), "clip.vision.embedding_length", n_embd);
    gguf_set_val_u32 (gctx.get(), "clip.vision.attention.head_count", 2);
    gguf_set_val_u32 (gctx.get(), "clip.vision.feed_forward_length", n_ff);
    gguf_set_val_u32 (gctx.get(), "clip.vision.block_count", 1);
    gguf_set_val_u32 (gctx.get(), "clip.vision.projection_dim", proj_dim);
    gguf_set_val_f32 (gctx.get(), "clip.vision.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_u32 (gctx.get(), "clip.vision.image_size", side * patch);
    gguf_set_val_u32 (gctx.get(), "clip.vision.patch_size", patch);
    gguf_set_val_u32 (gctx.get(), "clip.vision.spatial_merge_size", merge);
    const float mean[3] = { 0.5f, 0.5f, 0.5f };
    gguf_set_arr_data(gctx.get(), "clip.vision.image_mean", GGUF_TYPE_FLOAT32, mean, 3);
    gguf_set_arr_data(gctx.get(), "clip.vision.image_std", GGUF_TYPE_FLOAT32, mean, 3);

    ggml_init_params params = { 4u * 1024u * 1024u, nullptr, false };
    ggml_context_ptr ctx(ggml_init(params));
    uint32_t seed = 17;
    auto add_f32 = [&](const char * name, int64_t ne0, int64_t ne1 = 1, float scale = 0.08f, float bias = 0.0f) {
        ggml_tensor * t = ne1 == 1 ? ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, ne0)
                                   : ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name);
        auto * data = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) data[i] = bias + mmproj_value(seed, i, scale);
        ++seed;
        gguf_add_tensor(gctx.get(), t);
    };
    auto add_conv = [&](const char * name) {
        ggml_tensor * t = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, patch, patch, 3, n_embd);
        ggml_set_name(t, name);
        auto * data = static_cast<ggml_fp16_t *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) data[i] = ggml_fp32_to_fp16(mmproj_value(seed, i, 0.1f));
        ++seed;
        gguf_add_tensor(gctx.get(), t);
    };
    add_conv("v.patch_embd.weight");
    add_conv("v.patch_embd.weight.1");
    add_f32("v.patch_embd.bias", n_embd);
    add_f32("v.position_embd.weight", n_embd, side * side, 0.15f);
    add_f32("v.blk.0.ln1.weight", n_embd, 1, 0.05f, 1.0f);
    add_f32("v.blk.0.ln1.bias", n_embd);
    add_f32("v.blk.0.attn_qkv.weight", n_embd, 3 * n_embd);
    add_f32("v.blk.0.attn_qkv.bias", 3 * n_embd);
    add_f32("v.blk.0.attn_out.weight", n_embd, n_embd);
    add_f32("v.blk.0.attn_out.bias", n_embd);
    add_f32("v.blk.0.ln2.weight", n_embd, 1, 0.05f, 1.0f);
    add_f32("v.blk.0.ln2.bias", n_embd);
    add_f32("v.blk.0.ffn_up.weight", n_embd, n_ff);
    add_f32("v.blk.0.ffn_up.bias", n_ff);
    add_f32("v.blk.0.ffn_down.weight", n_ff, n_embd);
    add_f32("v.blk.0.ffn_down.bias", n_embd);
    add_f32("v.post_ln.weight", n_embd, 1, 0.05f, 1.0f);
    add_f32("v.post_ln.bias", n_embd);
    add_f32("mm.0.weight", n_embd * merge * merge, n_embd * merge * merge);
    add_f32("mm.0.bias", n_embd * merge * merge);
    add_f32("mm.2.weight", n_embd * merge * merge, proj_dim);
    add_f32("mm.2.bias", proj_dim);
    REQUIRE(gguf_write_to_file(gctx.get(), path.c_str(), false), "cannot write mmproj");
}
