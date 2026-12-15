// Host-only contract & 0-ULP numerical parity test for Wave-3 WT-6 DFlash2 optimizations:
//   Part 1: Row 1..n_draft LM-head/TOP_K slice + post-GET_ROWS positive f_logit_scale
//   Part 2: Fused DFlash2 dynamic grouped causal 1D conv (HTP_FUSE_DFLASH2_CONV, bit 1<<30)
//
// Compiles and links directly against the real htp-fusion.cpp, htp-kparams.cpp,
// htp-opnode.cpp, ggml.c, and ggml-quants.c with a minimal mock ggml_hexagon_session.
// No Hexagon SDK, DSP, or device is touched.
// Run via: ggml/src/ggml-hexagon/tests/run-dflash2-opt-test.sh

#include "ggml.h"
#include "ggml-impl.h"
#include "htp-common.h"
#include "htp-fusion.h"
#include "htp-kparams.h"
#include "htp/binary-ops.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Minimal global options + session stubs required by htp-fusion / htp-kparams
// ---------------------------------------------------------------------------
int    opt_arch                       = 81;
size_t opt_ndev                       = 1;
size_t opt_nhvx                       = 8;
int    opt_nhmx                       = 1;
size_t opt_vmem                       = 0;
int    opt_etm                        = 0;
int    opt_verbose                    = 0;
int    opt_profile                    = 0;
bool   opt_hostbuf                    = false;
bool   opt_dma64                      = false;
int    opt_power_mode                 = 0;
size_t opt_mbuf_dyn                   = 0;
size_t opt_mbuf_static                = 0;
size_t opt_mbuf_total                 = 0;
int    opt_mm_select                  = 3;
bool   opt_moe_hmx_pipeline           = false;
bool   opt_moe_hmx_serial             = false;
int    opt_mm_moe_hvx_first_max_nrows = 0;
int    opt_mm_dense_hvx_max_rows      = -1;
int    opt_fa_select                  = 0;
int    opt_fa_split                   = 0;
int    opt_li_select                  = 0;
int    opt_gdn_select                 = 0;
int    opt_ar_select                  = 0;
int    opt_ar_scatter                 = 0;
int    opt_opbatch                    = 1024;
int    opt_opqueue                    = 16;
int    opt_optrace                    = 0;
int    opt_oppoll                     = 0;
uint64_t opt_opfusion                   = 1;
int    opt_rt_repack                  = 0;
int    opt_fuse_wnorm                 = 1;

struct ggml_hexagon_session {
    const char * name       = "HTP0-mock";
    size_t       vtcm_size  = 8u * 1024u * 1024u;
    uint32_t     n_hvx      = 8;
    uint32_t     n_hmx      = 1;
    uint32_t     mdev_count = 1;
    uint32_t     caps       = 0xffffffffu;
};

const char * htp_session_name(const ggml_hexagon_session * s) { return s->name; }
size_t       htp_session_vtcm_size(const ggml_hexagon_session * s) { return s->vtcm_size; }
uint32_t     htp_session_n_hvx(const ggml_hexagon_session * s) { return s->n_hvx; }
uint32_t     htp_session_n_hmx(const ggml_hexagon_session * s) { return s->n_hmx; }
uint32_t     htp_session_mdev_count(const ggml_hexagon_session * s) { return s->mdev_count; }
bool         htp_session_has_capability(const ggml_hexagon_session * s, uint32_t cap) { return (s->caps & cap) != 0; }
bool         htp_session_tensor_is_extended(const ggml_hexagon_session *, const ggml_tensor *) { return false; }

bool ggml_hexagon_tensor_extra_is_owned(const ggml_tensor *) { return false; }
bool ggml_hexagon_tensor_is_pending_compact(const ggml_tensor *) { return false; }
void ggml_hexagon_tensor_mark_pending_compact(ggml_tensor *) {}
void ggml_hexagon_tensor_forget_pending_compact(ggml_tensor *) {}
bool ggml_hexagon_slab_meta_get(const ggml_tensor *, struct ggml_hexagon_slab_meta *) { return false; }
bool ggml_hexagon_slab_nx_fuse_enabled() { return true; }
void ggml_hexagon_slab_note_nx_fusion(bool) {}

extern "C" {
void ggml_critical_section_start(void) {}
void ggml_critical_section_end(void) {}
bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t) { return false; }
enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t) { return GGML_BACKEND_BUFFER_USAGE_ANY; }
const char * ggml_backend_buffer_name(ggml_backend_buffer_t) { return "mock"; }
void ggml_backend_tensor_memset(ggml_tensor * t, uint8_t value, size_t offset, size_t size) {
    std::memset((uint8_t *) t->data + offset, value, size);
}
void ggml_backend_tensor_set(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    std::memcpy((uint8_t *) t->data + offset, data, size);
}
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
static int g_failures = 0;

static void check(bool cond, const char * msg) {
    if (!cond) {
        std::printf("FAIL: %s\n", msg);
        ++g_failures;
    } else {
        std::printf("ok    %s\n", msg);
    }
}

static uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

static float deterministic_val(uint64_t seed) {
    uint64_t x = seed * 6364136223846793005ull + 1442695040888963407ull;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    const int32_t s = (int32_t) (x & 0xFFFFu) - 32768;
    return (float) s * (1.0f / 16384.0f);
}

struct mock_arena {
    std::vector<uint8_t> buf;
    size_t off = 0;
    ggml_backend_buffer_t dummy_buf = reinterpret_cast<ggml_backend_buffer_t>(static_cast<uintptr_t>(0x1000));

    explicit mock_arena(size_t sz) : buf(sz, 0) {}

    void * alloc(size_t n) {
        off = (off + 255u) & ~255u;
        if (off + n > buf.size()) {
            std::fprintf(stderr, "mock_arena OOM\n");
            std::abort();
        }
        void * p = buf.data() + off;
        off += n;
        return p;
    }

    void assign(ggml_tensor * t) {
        if (!t || t->data) return;
        if (t->view_src) {
            assign(t->view_src);
            t->data   = (uint8_t *) t->view_src->data + t->view_offs;
            t->buffer = t->view_src->buffer;
        } else {
            t->data   = alloc(ggml_nbytes(t));
            t->buffer = dummy_buf;
        }
    }
};

// Mirrors src/models/dflash.cpp::build_dflash2_conv()
static ggml_tensor * build_dflash2_conv_graph(
        ggml_context * ctx,
        ggml_cgraph * gf,
        ggml_tensor * hidden,
        ggml_tensor * dynamic,
        ggml_tensor * base,
        int64_t n_blocks,
        int64_t kernel_size,
        int64_t group_size,
        int side) {
    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    const int64_t n_groups    = hidden_size / group_size;
    const int64_t block_size  = n_tokens / n_blocks;

    // Emit hidden and dynamic (e.g., side-0 conv_proj MUL_MAT) before tap 0 so tap ops stay contiguous
    if (gf) {
        ggml_build_forward_expand(gf, hidden);
        ggml_build_forward_expand(gf, dynamic);
    }

    ggml_tensor * blocks = ggml_reshape_3d(ctx, hidden, hidden_size, block_size, n_blocks);
    ggml_tensor * coeffs = ggml_reshape_4d(ctx, dynamic, n_groups, kernel_size, 2, n_tokens);

    ggml_tensor * result = nullptr;
    for (int64_t tap = 0; tap < kernel_size; ++tap) {
        ggml_tensor * values = blocks;
        if (tap > 0) {
            ggml_tensor * zeros = ggml_fill(ctx,
                    ggml_new_tensor_3d(ctx, hidden->type, hidden_size, std::min(tap, block_size), n_blocks), 0.0f);
            if (tap < block_size) {
                ggml_tensor * previous = ggml_view_3d(ctx, blocks, hidden_size, block_size - tap, n_blocks,
                        blocks->nb[1], blocks->nb[2], 0);
                values = ggml_concat(ctx, zeros, previous, 1);
            } else {
                values = zeros;
            }
        }
        ggml_tensor * values_3d = ggml_reshape_3d(ctx, values, group_size, n_groups, n_tokens);

        ggml_tensor * base_tap = ggml_reshape_3d(ctx,
                ggml_view_1d(ctx, base, hidden_size, side * base->nb[2] + tap * base->nb[1]),
                group_size, n_groups, 1);

        ggml_tensor * coeff_tap = ggml_reshape_3d(ctx,
                ggml_cont(ctx, ggml_view_2d(ctx, coeffs, n_groups, n_tokens,
                        coeffs->nb[3], side * coeffs->nb[2] + tap * coeffs->nb[1])),
                1, n_groups, n_tokens);

        ggml_tensor * term = ggml_add(ctx,
                ggml_mul(ctx, values_3d, base_tap),
                ggml_mul(ctx, values_3d, coeff_tap));
        result = result ? ggml_add(ctx, result, term) : term;
    }
    return ggml_reshape_2d(ctx, result, hidden_size, n_tokens);
}

// Mirrors ggml_hexagon_session::enqueue_op() + op_batch::try_fuse() + try_fuse_dflash2_conv()
static std::vector<htp_opnode> run_fusion_pipeline(
        const ggml_hexagon_session * sess,
        ggml_cgraph * gf,
        mock_arena & arena,
        uint32_t forced_flag_on_idx = 0xffffffffu,
        uint32_t forced_flag_val    = 0u) {
    for (int i = 0; i < gf->n_leafs; ++i) arena.assign(gf->leafs[i]);
    for (int i = 0; i < gf->n_nodes; ++i) arena.assign(gf->nodes[i]);

    htp_fusion_tag_graph(gf);

    std::vector<htp_opnode> batch;
    std::vector<uint32_t>   flags;

    auto try_window_fuse = [&]() {
        if (batch.size() < 7) return;
        const unsigned int start = batch.size() > 16u ? (unsigned int) (batch.size() - 16u) : 0u;
        unsigned int sub_n = (unsigned int) batch.size() - start;
        if (htp_fusion_try_fuse_dflash2_conv(sess, &batch[start], sub_n, &flags[start])) {
            batch.resize(start + sub_n);
            flags.resize(start + sub_n);
        }
    };

    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_tensor * n = gf->nodes[i];
        if (ggml_op_is_empty(n->op)) continue;
        const htp_op_code opcode = htp_op_remap(n);
        if (opcode == HTP_OP_INVALID) {
            std::fprintf(stderr, "unsupported op %s\n", ggml_op_desc(n));
            std::abort();
        }
        htp_opnode op(opcode, n);
        if (!htp_kparams_solve(sess, op)) {
            std::fprintf(stderr, "kparams solve failed for %s\n", ggml_op_desc(n));
            std::abort();
        }
        if (opt_opfusion && !batch.empty() && htp_fusion_try_fuse(sess, batch.back(), op)) {
            if (batch.back().opcode == HTP_OP_ADD) {
                try_window_fuse();
            }
            continue;
        }
        const uint32_t fl = (batch.size() == forced_flag_on_idx) ? forced_flag_val : 0u;
        batch.push_back(std::move(op));
        flags.push_back(fl);
        if (opt_opfusion && batch.back().opcode == HTP_OP_ADD) {
            try_window_fuse();
        }
    }
    return batch;
}

// Reference simulation of the exact HVX kernel op_binary_dflash2_conv()
// (exact IEEE-754 F32 mul/add rounding order matching binary-ops.c)
static void ref_op_binary_dflash2_conv(
        float * dst,
        const float * hidden,
        const float * base_side,
        const uint8_t * dyn_side_bytes,
        size_t dyn_tok_stride,
        uint32_t H,
        uint32_t group_size,
        uint32_t n_groups,
        uint32_t K,
        uint32_t block_size,
        uint32_t n_blocks) {
    for (uint32_t b = 0; b < n_blocks; ++b) {
        for (uint32_t p = 0; p < block_size; ++p) {
            const uint32_t tok = b * block_size + p;
            const float * x0   = hidden + (size_t) tok * H;
            const float * dyn0 = (const float *) (dyn_side_bytes + (size_t) tok * dyn_tok_stride);
            float * out        = dst + (size_t) tok * H;
            const uint32_t active_taps = std::min<uint32_t>(p + 1u, K);

            for (uint32_t c = 0; c < H; ++c) {
                const uint32_t g = c / group_size;
                float acc = (x0[c] * base_side[c]) + (x0[c] * dyn0[g]);
                for (uint32_t tap = 1u; tap < active_taps; ++tap) {
                    const float * xt   = hidden + (size_t) (tok - tap) * H;
                    const float * bt   = base_side + (size_t) tap * H;
                    const float * dynt = dyn0 + (size_t) tap * n_groups;
                    const float term   = (xt[c] * bt[c]) + (xt[c] * dynt[g]);
                    acc = acc + term;
                }
                out[c] = acc;
            }
        }
    }
}

// Reference unfused evaluation of build_dflash2_conv() (exact graph semantics)
static void ref_unfused_dflash2_conv(
        float * dst,
        const float * hidden,
        const float * base_full,
        const float * dynamic_full,
        uint32_t H,
        uint32_t group_size,
        uint32_t n_groups,
        uint32_t K,
        uint32_t block_size,
        uint32_t n_blocks,
        uint32_t side) {
    const uint32_t T = block_size * n_blocks;
    std::vector<float> acc(H * T, 0.0f);
    for (uint32_t tap = 0; tap < K; ++tap) {
        const float * base_tap = base_full + ((size_t) side * K + tap) * H;
        for (uint32_t b = 0; b < n_blocks; ++b) {
            for (uint32_t p = 0; p < block_size; ++p) {
                const uint32_t tok = b * block_size + p;
                const float * coeff_tok = dynamic_full + ((size_t) tok * 2u + side) * K * n_groups + (size_t) tap * n_groups;
                for (uint32_t g = 0; g < n_groups; ++g) {
                    const float cval = coeff_tok[g];
                    for (uint32_t j = 0; j < group_size; ++j) {
                        const uint32_t c = g * group_size + j;
                        const float x = (p >= tap) ? hidden[(size_t) (tok - tap) * H + c] : 0.0f;
                        const float term = (x * base_tap[c]) + (x * cval);
                        const size_t idx = (size_t) tok * H + c;
                        acc[idx] = (tap == 0) ? term : (acc[idx] + term);
                    }
                }
            }
        }
    }
    std::memcpy(dst, acc.data(), acc.size() * sizeof(float));
}

// ---------------------------------------------------------------------------
// Part 1: Host simulation & 0-ULP parity of DFlash2 Row 1..n_draft slice +
//         post-GET_ROWS positive f_logit_scale
// ---------------------------------------------------------------------------
struct selector_case {
    int64_t n_embd;
    int64_t n_vocab;
    int64_t n_shortlist; // 0 => full vocab
    int64_t top_k;
    int64_t rank;
    int64_t dflash_block_size;
    int64_t tokens_per_block;
    int64_t n_blocks;
    int64_t n_outputs;
    float   f_logit_scale;
    float   f_softcap;
};

static std::vector<float> run_dflash2_selector_sim(
        const selector_case & cfg,
        const std::vector<float> & h_in,         // [n_embd, n_tokens]
        const std::vector<float> & w_out,        // [n_embd, n_out_vocab]
        const std::vector<float> & w_sel_hidden, // [n_embd, rank]
        const std::vector<float> & w_sel_prev,   // [rank, n_vocab]
        const std::vector<float> & w_sel_next,   // [rank, n_vocab]
        const std::vector<int32_t> & shortlist,  // [n_shortlist]
        const std::vector<int32_t> & tokens,     // [n_tokens]
        bool optimized) {
    const int64_t n_tokens    = cfg.tokens_per_block * cfg.n_blocks;
    const int64_t block_size  = std::min<int64_t>(cfg.tokens_per_block, cfg.dflash_block_size);
    const int64_t n_out_vocab = cfg.n_shortlist > 0 ? cfg.n_shortlist : cfg.n_vocab;

    const bool slice_rows = optimized && cfg.n_outputs == 0 && block_size > 1;
    const bool defer_scale = optimized && cfg.n_outputs == 0 &&
                             std::isfinite(cfg.f_logit_scale) && cfg.f_logit_scale > 0.0f &&
                             cfg.f_softcap == 0.0f;

    const int64_t pos_offset    = slice_rows ? 1 : 0;
    const int64_t sel_per_block = slice_rows ? (block_size - 1) : cfg.tokens_per_block;
    const int64_t n_sel_tokens  = sel_per_block * cfg.n_blocks;

    // 1. Slice hidden [n_embd, n_sel_tokens]
    std::vector<float> head_inp((size_t) (cfg.n_embd * n_sel_tokens));
    for (int64_t b = 0; b < cfg.n_blocks; ++b) {
        for (int64_t sp = 0; sp < sel_per_block; ++sp) {
            const int64_t src_tok = b * cfg.tokens_per_block + (sp + pos_offset);
            const int64_t dst_tok = b * sel_per_block + sp;
            std::memcpy(&head_inp[(size_t) dst_tok * cfg.n_embd],
                        &h_in[(size_t) src_tok * cfg.n_embd],
                        (size_t) cfg.n_embd * sizeof(float));
        }
    }

    // 2. LM head MUL_MAT: [n_out_vocab, n_sel_tokens]
    std::vector<float> logits((size_t) (n_out_vocab * n_sel_tokens), 0.0f);
    for (int64_t t = 0; t < n_sel_tokens; ++t) {
        for (int64_t v = 0; v < n_out_vocab; ++v) {
            float sum = 0.0f;
            for (int64_t e = 0; e < cfg.n_embd; ++e) {
                sum += w_out[(size_t) v * cfg.n_embd + e] * head_inp[(size_t) t * cfg.n_embd + e];
            }
            if (!defer_scale && cfg.f_logit_scale != 0.0f) {
                sum = sum * cfg.f_logit_scale;
            }
            if (cfg.f_softcap > 0.0f) {
                sum = std::tanh(sum * (1.0f / cfg.f_softcap)) * cfg.f_softcap;
            }
            logits[(size_t) t * n_out_vocab + v] = sum;
        }
    }

    // 3. TOP_K + GET_ROWS (unary) + gate
    std::vector<int32_t> local_cand((size_t) (cfg.top_k * n_sel_tokens));
    std::vector<float>   unary((size_t) (cfg.top_k * n_sel_tokens));
    for (int64_t t = 0; t < n_sel_tokens; ++t) {
        const float * row = &logits[(size_t) t * n_out_vocab];
        std::vector<int32_t> idx((size_t) n_out_vocab);
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) {
            return row[a] > row[b];
        });
        for (int64_t k = 0; k < cfg.top_k; ++k) {
            const int32_t cid = idx[(size_t) k];
            local_cand[(size_t) t * cfg.top_k + k] = cid;
            float u = row[cid];
            if (defer_scale) {
                u = u * cfg.f_logit_scale;
            }
            unary[(size_t) t * cfg.top_k + k] = u;
        }
    }

    std::vector<int32_t> candidates = local_cand;
    if (cfg.n_shortlist > 0) {
        for (size_t i = 0; i < candidates.size(); ++i) {
            candidates[i] = shortlist[(size_t) local_cand[i]];
        }
    }

    std::vector<float> gate((size_t) (cfg.rank * n_sel_tokens), 0.0f);
    for (int64_t t = 0; t < n_sel_tokens; ++t) {
        for (int64_t r = 0; r < cfg.rank; ++r) {
            float sum = 0.0f;
            for (int64_t e = 0; e < cfg.n_embd; ++e) {
                sum += w_sel_hidden[(size_t) r * cfg.n_embd + e] * head_inp[(size_t) t * cfg.n_embd + e];
            }
            gate[(size_t) t * cfg.rank + r] = sum;
        }
    }

    // 4. Pack lattice [n_embd, block_size, n_blocks] (pos 0 = zeros)
    std::vector<float> packed((size_t) (cfg.n_embd * block_size * cfg.n_blocks), 0.0f);
    auto score_pos = [&](int64_t b, int64_t pos, const int32_t * pred_ids, int64_t n_pred) {
        const int64_t sp = pos - pos_offset;
        const int64_t st = b * sel_per_block + sp;
        const int32_t * cands = &candidates[(size_t) st * cfg.top_k];
        const float   * un    = &unary[(size_t) st * cfg.top_k];
        const float   * gt    = &gate[(size_t) st * cfg.rank];
        float * out_row       = &packed[(size_t) (b * block_size + pos) * cfg.n_embd];

        for (int64_t k = 0; k < cfg.top_k; ++k) {
            out_row[k] = (float) cands[k];
        }
        for (int64_t pi = 0; pi < cfg.top_k; ++pi) {
            const int32_t pid = pred_ids[n_pred == 1 ? 0 : pi];
            for (int64_t ci = 0; ci < cfg.top_k; ++ci) {
                const int32_t cid = cands[ci];
                float dot = 0.0f;
                for (int64_t r = 0; r < cfg.rank; ++r) {
                    const float cond = w_sel_prev[(size_t) pid * cfg.rank + r] * gt[r];
                    dot += w_sel_next[(size_t) cid * cfg.rank + r] * cond;
                }
                out_row[cfg.top_k + pi * cfg.top_k + ci] = dot + un[ci];
            }
        }
    };

    for (int64_t b = 0; b < cfg.n_blocks; ++b) {
        if (block_size > 1) {
            const int32_t anchor = tokens[(size_t) (b * cfg.tokens_per_block)];
            score_pos(b, 1, &anchor, 1);
        }
        for (int64_t pos = 2; pos < block_size; ++pos) {
            const int64_t prev_st = b * sel_per_block + (pos - 1 - pos_offset);
            score_pos(b, pos, &candidates[(size_t) prev_st * cfg.top_k], cfg.top_k);
        }
    }

    (void) n_tokens;
    return packed;
}

static void test_part1_selector_parity() {
    std::printf("\n=== Part 1: DFlash2 Row 1..n_draft Slice + Deferred f_logit_scale ===\n");
    const std::vector<selector_case> cases = {
        // {n_embd, n_vocab, n_sl, top_k, rank, dflash_blk, tok_per_blk, n_blk, n_out, scale, softcap}
        { 64, 128,  0, 4, 8, 8, 2, 1, 0, 0.25f, 0.0f },  // n_draft=1, pos scale
        { 64, 128,  0, 4, 8, 8, 4, 1, 0, 0.50f, 0.0f },  // n_draft=3, pos scale
        { 64, 128,  0, 4, 8, 8, 6, 1, 0, 1.00f, 0.0f },  // n_draft=5, unit scale
        { 64, 128,  0, 4, 8, 8, 7, 1, 0, 2.25f, 0.0f },  // n_draft=6 (Qwen4 target), pos scale
        { 64, 128,  0, 4, 8, 8, 8, 1, 0, 0.75f, 0.0f },  // n_draft=7, pos scale
        { 64, 128,  0, 4, 8, 8, 7, 2, 0, 0.35f, 0.0f },  // multi-block (n_blocks=2)
        { 64, 128,  0, 4, 8, 8, 5, 3, 0, 0.60f, 0.0f },  // multi-block (n_blocks=3)
        { 64, 128,  0, 4, 8, 6, 8, 1, 0, 0.50f, 0.0f },  // tokens_per_block > dflash_block_size
        { 64, 128,  0, 4, 8, 6, 8, 2, 0, 0.50f, 0.0f },  // multi-block + truncated block
        { 64, 128, 48, 4, 8, 8, 7, 1, 0, 0.40f, 0.0f },  // shortlist draft head
        { 64, 128,  0, 4, 8, 8, 7, 1, 0, 0.00f, 0.0f },  // no logit_scale
        { 64, 128,  0, 4, 8, 8, 7, 1, 0,-0.50f, 0.0f },  // negative logit_scale (NOT deferred, still sliced)
        { 64, 128,  0, 4, 8, 8, 7, 1, 0, 0.50f, 30.0f},  // softcapping > 0 (NOT deferred, still sliced)
        { 64, 128,  0, 4, 8, 8, 7, 1, 7, 0.50f, 0.0f },  // n_outputs > 0 (unsliced fallback)
        { 64, 128,  0, 4, 8, 8, 1, 1, 0, 0.50f, 0.0f },  // block_size == 1 (unsliced fallback)
    };

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const auto & cfg = cases[ci];
        const int64_t n_tokens    = cfg.tokens_per_block * cfg.n_blocks;
        const int64_t n_out_vocab = cfg.n_shortlist > 0 ? cfg.n_shortlist : cfg.n_vocab;

        std::vector<float> h_in((size_t) (cfg.n_embd * n_tokens));
        std::vector<float> w_out((size_t) (cfg.n_embd * n_out_vocab));
        std::vector<float> w_hid((size_t) (cfg.n_embd * cfg.rank));
        std::vector<float> w_prev((size_t) (cfg.rank * cfg.n_vocab));
        std::vector<float> w_next((size_t) (cfg.rank * cfg.n_vocab));
        std::vector<int32_t> shortlist((size_t) cfg.n_shortlist);
        std::vector<int32_t> tokens((size_t) n_tokens);

        for (size_t i = 0; i < h_in.size(); ++i)   h_in[i]   = deterministic_val(1000 * ci + i + 1);
        for (size_t i = 0; i < w_out.size(); ++i)  w_out[i]  = deterministic_val(2000 * ci + i + 7);
        for (size_t i = 0; i < w_hid.size(); ++i)  w_hid[i]  = deterministic_val(3000 * ci + i + 13);
        for (size_t i = 0; i < w_prev.size(); ++i) w_prev[i] = deterministic_val(4000 * ci + i + 19);
        for (size_t i = 0; i < w_next.size(); ++i) w_next[i] = deterministic_val(5000 * ci + i + 23);
        for (size_t i = 0; i < shortlist.size(); ++i) shortlist[i] = (int32_t) ((i * 2 + 3) % cfg.n_vocab);
        for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = (int32_t) ((i * 17 + 5 + ci) % cfg.n_vocab);

        const auto ref = run_dflash2_selector_sim(cfg, h_in, w_out, w_hid, w_prev, w_next, shortlist, tokens, false);
        const auto opt = run_dflash2_selector_sim(cfg, h_in, w_out, w_hid, w_prev, w_next, shortlist, tokens, true);

        bool exact = (ref.size() == opt.size());
        for (size_t i = 0; exact && i < ref.size(); ++i) {
            if (f32_bits(ref[i]) != f32_bits(opt[i])) {
                exact = false;
            }
        }
        char msg[192];
        std::snprintf(msg, sizeof(msg),
                "selector case %zu (tpb=%lld blk=%lld nblk=%lld sl=%lld nout=%lld scale=%.2f cap=%.1f) 0-ULP bit-exact",
                ci, (long long) cfg.tokens_per_block, (long long) cfg.dflash_block_size,
                (long long) cfg.n_blocks, (long long) cfg.n_shortlist, (long long) cfg.n_outputs,
                (double) cfg.f_logit_scale, (double) cfg.f_softcap);
        check(exact, msg);
    }
}

// ---------------------------------------------------------------------------
// Part 2: DFlash2 Dynamic-Conv Fusion contract & 0-ULP numerical parity
// ---------------------------------------------------------------------------
static void test_part2_conv_fusion() {
    std::printf("\n=== Part 2: DFlash2 Dynamic-Conv Fusion (HTP_FUSE_DFLASH2_CONV) ===\n");

    struct conv_case {
        int64_t H;
        int64_t group_size;
        int64_t K;
        int64_t block_size;
        int64_t n_blocks;
        int     side;
        uint64_t opfusion_mask;
        bool    append_residual_add;
    };

    const std::vector<conv_case> cases = {
        { 256, 64, 2, 7, 1, 0, 1,                                       false }, // K=2, BINARY_NX ON (10 -> 1)
        { 256, 64, 2, 7, 1, 1, 1,                                       true  }, // K=2, side=1 + residual ADD (11 -> 1)
        { 256, 64, 2, 7, 1, 0, HTP_FUSE_DFLASH2_CONV,                   false }, // K=2, BINARY_NX OFF (11 -> 1)
        { 256, 64, 2, 2, 1, 1, 1,                                       true  }, // T==K==2 (n_draft=1) + residual ADD (guard fuse_binary_nx!)
        { 256, 64, 3, 7, 1, 0, 1,                                       false }, // K=3 incremental (16 -> 1)
        { 256, 64, 4, 7, 1, 1, 1,                                       false }, // K=4 incremental (22 -> 1)
        { 256, 64, 5, 7, 1, 0, 1,                                       false }, // K=5 incremental (28 -> 1)
        { 256, 64, 6, 8, 1, 1, 1,                                       false }, // K=6 incremental (34 -> 1)
        { 256, 64, 7, 9, 1, 0, 1,                                       false }, // K=7 incremental (40 -> 1)
        { 256, 64, 8, 9, 1, 1, 1,                                       false }, // K=8 incremental (max kernel, 46 -> 1)
        { 256, 64, 3, 7, 1, 1, HTP_FUSE_DFLASH2_CONV,                   false }, // K=3, BINARY_NX OFF (18 -> 1)
        { 256, 64, 2, 5, 2, 0, 1,                                       false }, // multi-block n_blocks=2
        { 256, 16, 2, 7, 1, 0, 1,                                       false }, // group_size=16 (HVX g16 fast path)
        { 256, 16, 2, 6, 1, 1, 1,                                       true  }, // group_size=16, side=1 + residual ADD (11 -> 1)
        { 256,  8, 3, 6, 2, 1, 1,                                       false }, // unaligned group_size=8, K=3, n_blocks=2
        { 256,  4, 2, 6, 1, 0, 1,                                       false }, // group_size=4 (tail HVX_UVector guard pad)
        { 512,  2, 2, 6, 1, 1, 1,                                       true  }, // group_size=2, dyn_floats=512 (max L1 stage + guard pad)
        { 256, 32, 2, 7, 1, 0, 1,                                       false }, // group_size=32
    };

    ggml_hexagon_session sess;

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const auto & c = cases[ci];
        const int64_t n_groups = c.H / c.group_size;
        const int64_t T        = c.block_size * c.n_blocks;

        ggml_init_params ip = { 8u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph  * gf  = ggml_new_graph_custom(ctx, 256, false);

        ggml_tensor * hidden  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.H, T);
        ggml_tensor * dynamic = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * c.K * n_groups, T);
        ggml_tensor * base    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.H, c.K, 2);
        ggml_tensor * out     = build_dflash2_conv_graph(ctx, gf, hidden, dynamic, base,
                                                         c.n_blocks, c.K, c.group_size, c.side);
        ggml_tensor * res_in  = nullptr;
        if (c.append_residual_add) {
            res_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.H, T);
            out = ggml_add(ctx, out, res_in);
        }
        ggml_build_forward_expand(gf, out);

        mock_arena arena(16u * 1024u * 1024u);
        opt_opfusion = c.opfusion_mask;
        auto ops = run_fusion_pipeline(&sess, gf, arena);

        const size_t expected_ops      = 1u;
        const int32_t expected_variant = c.append_residual_add ? HTP_BINARY_VARIANT_DFLASH2_CONV_ADD
                                                               : HTP_BINARY_VARIANT_DFLASH2_CONV;
        const char * expected_name     = c.append_residual_add ? "DFLASH2_CONV+ADD" : "DFLASH2_CONV";
        const size_t expected_inputs   = c.append_residual_add ? 4u : 3u;
        bool match_ok = (ops.size() == expected_ops) &&
                        (ops[0].opcode == HTP_OP_ADD) &&
                        (ops[0].params[15] == expected_variant) &&
                        (ops[0].params[0] == (int32_t) c.group_size) &&
                        (ops[0].params[1] == (int32_t) n_groups) &&
                        (ops[0].params[2] == (int32_t) c.K) &&
                        (ops[0].params[3] == (int32_t) c.block_size) &&
                        (ops[0].params[4] == (int32_t) c.n_blocks) &&
                        (ops[0].name() == expected_name) &&
                        (ops[0].inputs.size() == expected_inputs) &&
                        (ops[0].outputs.size() == 1);

        // Populate input tensors and verify 0-ULP numerical parity using the EXACT
        // fused op descriptor pointers/strides!
        float * h_ptr = (float *) hidden->data;
        float * d_ptr = (float *) dynamic->data;
        float * b_ptr = (float *) base->data;
        float * r_ptr = res_in ? (float *) res_in->data : nullptr;
        for (int64_t i = 0; i < c.H * T; ++i)             h_ptr[i] = deterministic_val(10000 * ci + i + 3);
        for (int64_t i = 0; i < 2 * c.K * n_groups * T; ++i) d_ptr[i] = deterministic_val(20000 * ci + i + 11);
        for (int64_t i = 0; i < c.H * c.K * 2; ++i)       b_ptr[i] = deterministic_val(30000 * ci + i + 17);
        if (r_ptr) {
            for (int64_t i = 0; i < c.H * T; ++i)         r_ptr[i] = deterministic_val(40000 * ci + i + 23);
        }

        std::vector<float> y_unfused((size_t) (c.H * T), 0.0f);
        std::vector<float> y_fused  ((size_t) (c.H * T), 0.0f);
        ref_unfused_dflash2_conv(y_unfused.data(), h_ptr, b_ptr, d_ptr,
                                 (uint32_t) c.H, (uint32_t) c.group_size, (uint32_t) n_groups,
                                 (uint32_t) c.K, (uint32_t) c.block_size, (uint32_t) c.n_blocks,
                                 (uint32_t) c.side);
        if (r_ptr) {
            for (int64_t i = 0; i < c.H * T; ++i) {
                y_unfused[(size_t) i] = y_unfused[(size_t) i] + r_ptr[i];
            }
        }

        if (match_ok) {
            const ggml_tensor * f_hidden = ops[0].inputs[0];
            const ggml_tensor * f_base   = ops[0].inputs[1];
            const ggml_tensor * f_dyn    = ops[0].inputs[2];
            ref_op_binary_dflash2_conv(y_fused.data(),
                                       (const float *) f_hidden->data,
                                       (const float *) f_base->data,
                                       (const uint8_t *) f_dyn->data,
                                       f_dyn->nb[2],
                                       (uint32_t) f_hidden->ne[0],
                                       (uint32_t) ops[0].params[0],
                                       (uint32_t) ops[0].params[1],
                                       (uint32_t) ops[0].params[2],
                                       (uint32_t) ops[0].params[3],
                                       (uint32_t) ops[0].params[4]);
            if (c.append_residual_add) {
                const float * f_res = (const float *) ops[0].inputs[3]->data;
                for (int64_t i = 0; i < c.H * T; ++i) {
                    y_fused[(size_t) i] = y_fused[(size_t) i] + f_res[i];
                }
            }
        }

        bool num_ok = match_ok;
        for (size_t i = 0; num_ok && i < y_unfused.size(); ++i) {
            // Exact FP32 value match (0-ULP; allow +0.0f == -0.0f for p < tap zeros)
            if (y_unfused[i] != y_fused[i]) {
                num_ok = false;
            }
            if (y_unfused[i] != 0.0f && f32_bits(y_unfused[i]) != f32_bits(y_fused[i])) {
                num_ok = false;
            }
        }

        char msg[220];
        std::snprintf(msg, sizeof(msg),
                "conv case %zu (H=%lld gsz=%lld K=%lld blk=%lld nblk=%lld side=%d mask=0x%llx res=%d): ops=%zu->%zu 0-ULP",
                ci, (long long) c.H, (long long) c.group_size, (long long) c.K,
                (long long) c.block_size, (long long) c.n_blocks, c.side,
                (unsigned long long) c.opfusion_mask, (int) c.append_residual_add,
                (size_t) (c.opfusion_mask == 1 ? (4 + 6 * (c.K - 1)) : (4 + 7 * (c.K - 1))),
                ops.size());
        check(match_ok && num_ok, msg);

        ggml_free(ctx);
    }

    // --- Negative / safety contract tests ---
    auto run_neg = [&](const char * label,
                       uint64_t mask,
                       uint32_t mdev_cnt,
                       size_t vtcm,
                       bool tag_q4_nf,
                       uint32_t flag_idx,
                       bool extra_use_on_concat,
                       int64_t H = 256,
                       int64_t blk = 7) {
        ggml_init_params ip = { 8u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph  * gf  = ggml_new_graph_custom(ctx, 256, false);

        const int64_t gsz = 64, K = 2, nblk = 1;
        const int64_t G = H / gsz, T = blk * nblk;
        ggml_tensor * hidden  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T);
        ggml_tensor * dynamic = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * K * G, T);
        ggml_tensor * base    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, K, 2);
        ggml_tensor * out     = build_dflash2_conv_graph(ctx, gf, hidden, dynamic, base, nblk, K, gsz, 0);
        ggml_build_forward_expand(gf, out);

        if (tag_q4_nf) {
            for (int i = 0; i < gf->n_nodes; ++i) {
                std::string nm = std::string(gf->nodes[i]->name) + "/q4_nf";
                ggml_set_name(gf->nodes[i], nm.c_str());
            }
        }
        if (extra_use_on_concat) {
            for (int i = 0; i < gf->n_nodes; ++i) {
                if (gf->nodes[i]->op == GGML_OP_CONCAT) {
                    ggml_set_output(gf->nodes[i]);
                }
            }
        }

        ggml_hexagon_session s = sess;
        s.mdev_count = mdev_cnt;
        s.vtcm_size  = vtcm;

        mock_arena arena(32u * 1024u * 1024u);
        opt_opfusion = mask;
        auto ops = run_fusion_pipeline(&s, gf, arena, flag_idx, flag_idx != 0xffffffffu ? (uint32_t) HTP_OPFLAGS_Q4_DSP_BOUNDARY : 0u);

        bool no_fused = true;
        for (const auto & op : ops) {
            if (op.opcode == HTP_OP_ADD && op.params[15] == HTP_BINARY_VARIANT_DFLASH2_CONV) {
                no_fused = false;
            }
        }
        check(no_fused, label);
        ggml_free(ctx);
    };

    run_neg("neg: HTP_FUSE_DFLASH2_CONV flag off (mask=HTP_FUSE_BINARY_NX)",
            HTP_FUSE_BINARY_NX, 1, 8u * 1024u * 1024u, false, 0xffffffffu, false);
    run_neg("neg: /q4_nf bisection tag prevents fusion",
            1, 1, 8u * 1024u * 1024u, true, 0xffffffffu, false);
    run_neg("neg: non-zero op_flags (DSP boundary probe) prevents fusion",
            1, 1, 8u * 1024u * 1024u, false, 5u, false);
    run_neg("neg: mdev_count > 1 prevents fusion",
            1, 2, 8u * 1024u * 1024u, false, 0xffffffffu, false);
    {
        struct htp_dflash2_conv_vtcm_layout L;
        htp_dflash2_conv_vtcm_layout_build(&L, 2048u, 32u, 2u, 128u);
        run_neg("neg: VTCM too small for fused layout prevents fusion",
                1, 1, L.total_bytes - 256u, false, 0xffffffffu, false, 2048, 128);
    }
    run_neg("neg: intermediate CONCAT marked OUTPUT prevents fusion",
            1, 1, 8u * 1024u * 1024u, false, 0xffffffffu, true);

    // --- Blocker #1 regression test: side == 0 & side == 1 with preceding MUL_MAT in one graph ---
    {
        ggml_init_params ip = { 16u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph  * gf  = ggml_new_graph_custom(ctx, 256, false);

        const int64_t H = 256, gsz = 32, K = 2, blk = 7, nblk = 1;
        const int64_t G = H / gsz, T = blk * nblk;
        ggml_tensor * inp     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T);
        ggml_tensor * w_proj  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, 2 * K * G);
        ggml_tensor * w_body  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, H, H);
        ggml_hexagon_tensor_set_flags(w_proj, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
        ggml_hexagon_tensor_set_flags(w_body, HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED);
        ggml_tensor * base    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, K, 2);

        // Mirrors src/models/dflash.cpp:967-999:
        //   attn_dynamic = MUL_MAT(conv_proj, noise_norm)
        //   conv_in      = build_dflash2_conv(..., side=0)
        //   body_out     = MUL_MAT(body, conv_in)
        //   conv_out     = build_dflash2_conv(..., side=1)
        //   ffn_inp      = ADD(conv_out, inp)
        ggml_tensor * dyn      = ggml_mul_mat(ctx, w_proj, inp);
        ggml_tensor * conv_in  = build_dflash2_conv_graph(ctx, gf, inp, dyn, base, nblk, K, gsz, 0);
        ggml_tensor * body_out = ggml_mul_mat(ctx, w_body, conv_in);
        ggml_tensor * conv_out = build_dflash2_conv_graph(ctx, gf, body_out, dyn, base, nblk, K, gsz, 1);
        ggml_tensor * ffn_inp  = ggml_add(ctx, conv_out, inp);
        ggml_build_forward_expand(gf, ffn_inp);

        mock_arena arena(32u * 1024u * 1024u);
        opt_opfusion = 1;
        auto ops = run_fusion_pipeline(&sess, gf, arena);

        // Expect exactly 4 ops: [MUL_MAT(proj), DFLASH2_CONV(side0), MUL_MAT(body), DFLASH2_CONV+ADD(side1+res)]
        const bool both_sides_fused =
            ops.size() == 4u &&
            ops[0].opcode == HTP_OP_MUL_MAT &&
            ops[1].opcode == HTP_OP_ADD && ops[1].params[15] == HTP_BINARY_VARIANT_DFLASH2_CONV &&
            ops[2].opcode == HTP_OP_MUL_MAT &&
            ops[3].opcode == HTP_OP_ADD && ops[3].params[15] == HTP_BINARY_VARIANT_DFLASH2_CONV_ADD &&
            ops[3].inputs.size() == 4u;
        check(both_sides_fused,
              "side=0 (after conv_proj MUL_MAT) + body MUL_MAT + side=1 + residual ADD fuse 23->4 ops");
        ggml_free(ctx);
    }

    // --- DFLASH2_CONV+ADD negative guard tests (OUTPUT or multi-use conv_out reshape must NOT fuse ADD) ---
    {
        ggml_init_params ip = { 8u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph  * gf  = ggml_new_graph_custom(ctx, 256, false);

        const int64_t H = 256, gsz = 16, K = 2, blk = 6, nblk = 1;
        const int64_t G = H / gsz, T = blk * nblk;
        ggml_tensor * hidden  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T);
        ggml_tensor * dynamic = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * K * G, T);
        ggml_tensor * base    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, K, 2);
        ggml_tensor * res_in  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T);
        ggml_tensor * conv_out = build_dflash2_conv_graph(ctx, gf, hidden, dynamic, base, nblk, K, gsz, 1);
        ggml_set_output(conv_out);
        ggml_tensor * out = ggml_add(ctx, conv_out, res_in);
        ggml_build_forward_expand(gf, out);

        mock_arena arena(16u * 1024u * 1024u);
        opt_opfusion = 1;
        auto ops = run_fusion_pipeline(&sess, gf, arena);
        check(ops.size() == 2u &&
              ops[0].params[15] == HTP_BINARY_VARIANT_DFLASH2_CONV &&
              ops[1].params[15] == HTP_BINARY_VARIANT_NONE,
              "neg: conv_out reshape marked OUTPUT prevents DFLASH2_CONV+ADD fusion");
        ggml_free(ctx);
    }
    {
        ggml_init_params ip = { 8u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph  * gf  = ggml_new_graph_custom(ctx, 256, false);

        const int64_t H = 256, gsz = 16, K = 2, blk = 6, nblk = 1;
        const int64_t G = H / gsz, T = blk * nblk;
        ggml_tensor * hidden  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T);
        ggml_tensor * dynamic = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * K * G, T);
        ggml_tensor * base    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, K, 2);
        ggml_tensor * res_in  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T);
        ggml_tensor * conv_out = build_dflash2_conv_graph(ctx, gf, hidden, dynamic, base, nblk, K, gsz, 1);
        ggml_tensor * out0 = ggml_add(ctx, conv_out, res_in);
        ggml_tensor * out1 = ggml_add(ctx, conv_out, out0);
        ggml_build_forward_expand(gf, out1);

        mock_arena arena(16u * 1024u * 1024u);
        opt_opfusion = 1;
        auto ops = run_fusion_pipeline(&sess, gf, arena);
        check(ops.size() >= 2u &&
              ops[0].params[15] == HTP_BINARY_VARIANT_DFLASH2_CONV,
              "neg: multi-use conv_out reshape prevents DFLASH2_CONV+ADD fusion");
        ggml_free(ctx);
    }

    // --- Blocker #3 regression tests: dim-0 CONCAT & non-MUL reshape consumers NOT tagged ---
    {
        ggml_init_params ip = { 8u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph  * gf  = ggml_new_graph_custom(ctx, 64, false);

        ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 4, 1);
        ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 4, 1);
        ggml_tensor * c_dim0 = ggml_concat(ctx, a, b, 0); // dim 0 (NOT dim 1!)
        ggml_tensor * r_dim0 = ggml_reshape_3d(ctx, c_dim0, 32, 4, 4);
        ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 32, 4, 1);
        ggml_tensor * m0 = ggml_mul(ctx, r_dim0, w);
        ggml_tensor * m1 = ggml_mul(ctx, r_dim0, w);
        ggml_tensor * out = ggml_add(ctx, m0, m1);
        ggml_build_forward_expand(gf, out);

        htp_fusion_tag_graph(gf);
        check(!ggml_hexagon_tensor_is_fuseable(c_dim0),
              "tag_graph: dim-0 CONCAT followed by 2-use RESHAPE is NOT tagged HTP_TENSOR_FUSEABLE");
        ggml_free(ctx);
    }
    {
        ggml_init_params ip = { 8u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph  * gf  = ggml_new_graph_custom(ctx, 64, false);

        ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 1, 1);
        ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 3, 1);
        ggml_tensor * c_dim1 = ggml_concat(ctx, a, b, 1); // dim 1, but consumed by MUL + ADD (not 2x MUL)
        ggml_tensor * r_dim1 = ggml_reshape_3d(ctx, c_dim1, 32, 4, 4);
        ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 32, 4, 1);
        ggml_tensor * m0 = ggml_mul(ctx, r_dim1, w);
        ggml_tensor * a1 = ggml_add(ctx, r_dim1, w);
        ggml_tensor * out = ggml_add(ctx, m0, a1);
        ggml_build_forward_expand(gf, out);

        htp_fusion_tag_graph(gf);
        check(!ggml_hexagon_tensor_is_fuseable(c_dim1),
              "tag_graph: dim-1 CONCAT with RESHAPE consumed by MUL+ADD (not 2x MUL) is NOT tagged");
        ggml_free(ctx);
    }

    opt_opfusion = 1;
}

int main() {
    test_part1_selector_parity();
    test_part2_conv_fusion();

    if (g_failures > 0) {
        std::printf("\nFAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("\nALL CHECKS PASSED (0 failures)\n");
    return 0;
}
