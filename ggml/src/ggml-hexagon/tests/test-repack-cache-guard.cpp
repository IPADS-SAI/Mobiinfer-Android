// Host-only unit test for htp-repack.h cache_* guard (Task 2: prevent 8x/16x/32x RS/KV bloat).
// Verifies that htp_is_tiled_weight_tensor() rejects all KV/recurrent/indexer/PLE cache_* tensors
// while preserving tiling eligibility for real static model weights.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>

#include "ggml.h"
#include "htp-repack.h"

extern "C" {
void ggml_critical_section_start(void) {}
void ggml_critical_section_end(void) {}
void ggml_backend_tensor_memset(struct ggml_tensor *, uint8_t, size_t, size_t) {}
void ggml_backend_tensor_set(struct ggml_tensor *, const void *, size_t, size_t) {}
}

static int g_pass = 0;
static int g_fail = 0;

static void check(bool cond, const char * msg) {
    if (cond) {
        g_pass++;
    } else {
        g_fail++;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

// Mirrors ggml_backend_hexagon_buffer_type_get_alloc_size() in ggml-hexagon.cpp:1668-1676
static size_t sim_htp_alloc_size(const struct ggml_tensor * t) {
    if (t->op == GGML_OP_NONE && htp_is_tiled_weight_tensor(t)) {
        const int64_t ne0 = (t->ne[0] + 31) & ~int64_t(31);
        const int64_t ne1 = (t->ne[1] + 31) & ~int64_t(31);
        const int64_t ne2 = t->ne[2];
        const int64_t ne3 = t->ne[3];
        const size_t tiled_size = htp_tiled_row_size(t->type, ne0) * (size_t) ne1 * (size_t) ne2 * (size_t) ne3;
        return std::max(tiled_size, ggml_nbytes(t));
    }
    return ggml_nbytes(t);
}

int main() {
    ggml_init_params params { 16 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) {
        std::fprintf(stderr, "FATAL: ggml_init failed\n");
        return 1;
    }

    // 1. Null safety
    check(!htp_is_tiled_weight_tensor(nullptr), "nullptr rejected safely");

    // 2. Recurrent-state tensors (MiniCPM-V-4.7 / Qwen3.5 / Qwen4 GDN):
    //    Before the cache_* guard, ne[1] == 2 was rounded up to 32 -> 16x bloat (F16) / 8x bloat (F32).
    {
        ggml_tensor * s_f32 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 524288, 2);
        ggml_format_name(s_f32, "cache_s_l0");
        check(!htp_is_tiled_weight_tensor(s_f32), "cache_s_l0 (F32, [524288, 2]) is NOT tiled weight");
        check(sim_htp_alloc_size(s_f32) == ggml_nbytes(s_f32), "cache_s_l0 alloc_size has 0 bloat (exact 4 MiB, not 32 MiB)");

        ggml_tensor * s_snap_f16 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 524288, 2);
        ggml_format_name(s_snap_f16, "cache_s_snap_l0");
        check(!htp_is_tiled_weight_tensor(s_snap_f16), "cache_s_snap_l0 (F16, [524288, 2]) is NOT tiled weight");
        check(sim_htp_alloc_size(s_snap_f16) == ggml_nbytes(s_snap_f16),
              "cache_s_snap_l0 alloc_size has 0 bloat (exact 2 MiB, not 32 MiB / 16x)");

        ggml_tensor * r_f32 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 6144, 2);
        ggml_format_name(r_f32, "cache_r_l3");
        check(!htp_is_tiled_weight_tensor(r_f32), "cache_r_l3 (F32, [6144, 2]) is NOT tiled weight");
        check(sim_htp_alloc_size(r_f32) == ggml_nbytes(r_f32), "cache_r_l3 alloc_size has 0 bloat");

        ggml_tensor * r_f16 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 6144, 2);
        ggml_format_name(r_f16, "cache_r_l4");
        check(!htp_is_tiled_weight_tensor(r_f16), "cache_r_l4 (F16, [6144, 2]) is NOT tiled weight");
        check(sim_htp_alloc_size(r_f16) == ggml_nbytes(r_f16), "cache_r_l4 alloc_size has 0 bloat (not 16x)");

        ggml_tensor * ple_r = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 4096, 2);
        ggml_format_name(ple_r, "cache_ple_r_l5");
        check(!htp_is_tiled_weight_tensor(ple_r), "cache_ple_r_l5 (F16, [4096, 2]) is NOT tiled weight");
        check(sim_htp_alloc_size(ple_r) == ggml_nbytes(ple_r), "cache_ple_r_l5 alloc_size has 0 bloat");
    }

    // 3. KV cache & indexer cache tensors across float and quantized types
    {
        const ggml_type kv_types[] = { GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 };
        const char * kv_names[]    = { "cache_k_l0", "cache_v_l0", "cache_idx_k_l7", "cache_idx_v_l7" };
        const int64_t kv_lens[]    = { 1, 2, 17, 256 };
        for (ggml_type tp : kv_types) {
            for (const char * nm : kv_names) {
                for (int64_t len : kv_lens) {
                    ggml_tensor * t = ggml_new_tensor_3d(ctx, tp, 512, len, 1);
                    ggml_set_name(t, nm);
                    check(!htp_is_tiled_weight_tensor(t), "KV/idx cache tensor is NOT tiled weight");
                    check(sim_htp_alloc_size(t) == ggml_nbytes(t), "KV/idx cache alloc_size has 0 bloat");
                }
            }
        }
    }

    // 4. Real model weight tensors remain fully tileable
    {
        const ggml_type w_types[] = {
            GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K,
            GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32
        };
        for (ggml_type tp : w_types) {
            ggml_tensor * w = ggml_new_tensor_2d(ctx, tp, 2048, 2048);
            ggml_set_name(w, "blk.0.attn_q.weight");
            check(htp_is_tiled_weight_tensor(w), "blk.0.attn_q.weight remains tileable");
        }

        ggml_tensor * moe_w = ggml_new_tensor_3d(ctx, GGML_TYPE_Q2_K, 2048, 768, 128);
        ggml_set_name(moe_w, "blk.5.ffn_gate_exps.weight");
        check(htp_is_tiled_weight_tensor(moe_w), "MoE 3D expert weight remains tileable");

        ggml_tensor * non_prefix = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 2048, 512);
        ggml_set_name(non_prefix, "blk.0.attn_cache_proj.weight");
        check(htp_is_tiled_weight_tensor(non_prefix), "weight containing 'cache_' not as prefix remains tileable");

        // Short-string boundary cases around the 6-byte "cache_" prefix
        ggml_tensor * empty_name = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 256, 1);
        ggml_set_name(empty_name, "");
        check(htp_is_tiled_weight_tensor(empty_name), "empty name quantized tensor remains tileable");

        ggml_tensor * short_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 256, 1);
        ggml_set_name(short_cache, "cache");
        check(htp_is_tiled_weight_tensor(short_cache), "5-char 'cache' (no underscore) remains tileable");

        ggml_tensor * exact_prefix_1 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 256, 1);
        ggml_set_name(exact_prefix_1, "cache_");
        check(!htp_is_tiled_weight_tensor(exact_prefix_1), "exact 'cache_' prefix with ne[1]==1 rejected");
        check(sim_htp_alloc_size(exact_prefix_1) == ggml_nbytes(exact_prefix_1),
              "exact 'cache_' prefix with ne[1]==1 has 0 bloat (not 32x)");

        ggml_tensor * exact_prefix_f16 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 256, 1);
        ggml_set_name(exact_prefix_f16, "cache_");
        check(!htp_is_tiled_weight_tensor(exact_prefix_f16), "exact 'cache_' prefix F16 ne[1]==1 rejected");

        ggml_tensor * norm_1d = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2048);
        ggml_set_name(norm_1d, "blk.0.attn_norm.weight");
        check(!htp_is_tiled_weight_tensor(norm_1d), "1D F32 norm weight remains non-tiled");

        ggml_tensor * base_w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 2048, 64);
        ggml_set_name(base_w, "blk.0.attn_v.weight");
        ggml_tensor * view_w = ggml_view_2d(ctx, base_w, 2048, 32, base_w->nb[1], 0);
        ggml_set_name(view_w, "blk.0.attn_v.view");
        check(!htp_is_tiled_weight_tensor(view_w), "view tensor remains non-tiled");
    }

    ggml_free(ctx);

    std::printf("test-repack-cache-guard: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
