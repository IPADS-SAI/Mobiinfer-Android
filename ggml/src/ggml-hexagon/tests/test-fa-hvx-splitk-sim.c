// Multi-arch Hexagon simulator parity, DMA bandwidth amplification, short-context
// zero-regression gate, QSA_STATS, and edge-case test for generalized KV-group / Split-K
// HVX FlashAttention (DION-23).

#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

uint32_t g_sim_dma_cap = 256u;
uint64_t g_sim_q_lo = 0, g_sim_q_hi = 0;
uint64_t g_sim_k_lo = 0, g_sim_k_hi = 0;
uint64_t g_sim_v_lo = 0, g_sim_v_hi = 0;
uint64_t g_sim_m_lo = 0, g_sim_m_hi = 0;

uint64_t g_sim_total_bytes = 0;
uint64_t g_sim_q_bytes = 0;
uint64_t g_sim_k_bytes = 0;
uint64_t g_sim_v_bytes = 0;
uint64_t g_sim_m_bytes = 0;
uint32_t g_sim_wq_calls = 0;

#include "sim-stubs.h"
#include "flash-attn-ops.c"

static int g_failures = 0;
#define CHECK(cond, fmt, ...) \
    do { \
        if (!(cond)) { \
            printf("FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            g_failures++; \
        } \
    } while (0)

void work_queue_run(work_queue_t q, work_queue_func_t fn, void * data, unsigned int n_workers) {
    (void) q;
    g_sim_wq_calls++;
    static dma_queue th_dma[8];
    static struct htp_thread_trace th_tr[8];
    for (unsigned int i = 0; i < n_workers; ++i) {
        memset(&th_dma[i], 0, sizeof(th_dma[i]));
        htp_thread_t th = { &th_dma[i], &th_tr[i] };
        fn(&th, n_workers, i, data);
    }
}
void hmx_queue_push(hmx_queue_t q, hmx_queue_desc_t d) { (void)q; (void)d; }
void hmx_queue_pop(hmx_queue_t q) { (void)q; }

static uint32_t g_rng = 0x2468ACE1u;
static float rng_f32(float lo, float hi) {
    uint32_t x = g_rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    g_rng = x;
    return lo + (hi - lo) * ((float)(x & 0xFFFFu) / 65536.0f);
}

#define MAX_M   4u
#define MAX_NH  32u
#define MAX_KVH 8u
#define MAX_D   256u
#define MAX_S   1024u
#define MAX_MASK_S 9216u

static uint8_t * g_ddr_spad;
static float   * g_q_f32;
static __fp16  * g_q_f16;
static __fp16  * g_k_f16;
static __fp16  * g_v_f16;
static uint8_t * g_k_q8;
static uint8_t * g_v_q8;
static __fp16  * g_mask_f16;
static float   * g_sinks_f32;
static float   * g_dst_f32;
static __fp16  * g_dst_f16;
static float   * g_stats_f32;

static inline uint16_t f32_to_f16_bits(float v) {
    union { __fp16 h; uint16_t u; } x = { .h = (__fp16) v };
    return x.u;
}
static inline float f16_bits_to_f32(uint16_t u) {
    union { __fp16 h; uint16_t u; } x = { .u = u };
    return (float) x.h;
}

static float get_k_val(size_t row, uint32_t d, uint32_t D, bool is_q8) {
    if (!is_q8) {
        return (float) g_k_f16[row * D + d];
    }
    const size_t row_blks = D / 32u;
    const block_q8_0 * blk = ((const block_q8_0 *) g_k_q8) + row * row_blks + (d / 32u);
    return f16_bits_to_f32(blk->d) * (float) blk->qs[d & 31u];
}

static float get_v_val(size_t row, uint32_t d, uint32_t D, bool is_q8) {
    if (!is_q8) {
        return (float) g_v_f16[row * D + d];
    }
    const size_t row_blks = D / 32u;
    const block_q8_0 * blk = ((const block_q8_0 *) g_v_q8) + row * row_blks + (d / 32u);
    return f16_bits_to_f32(blk->d) * (float) blk->qs[d & 31u];
}

// Single-token decode from the non-paged F16 cache. S is the live length on
// entry, before padding the view passed to the kernel.
enum { MASK_CAUSAL_INTERLEAVED = 4, MASK_COLLISION_INITIAL, MASK_COLLISION_PIPELINED };

static void run_parity_case(
        uint8_t * vtcm_base, size_t vtcm_budget, uint32_t n_hvx,
        const char * label, uint32_t nh, uint32_t nkv, uint32_t DK, uint32_t DV,
        uint32_t S, uint32_t M, bool is_q8, bool q_f16, bool dst_f16,
        int mask_mode, // 0=none, 1=causal, 2=sparse(2 active blocks), 3=all-masked
        float max_bias, float softcap, bool use_sinks, bool emit_stats,
        bool expect_amp_1x, uint32_t expect_max_wq_calls) {
    const bool interleaved = mask_mode == MASK_CAUSAL_INTERLEAVED;
    const uint32_t live = S;
    if (interleaved) {
        if (!live || live > MAX_S || M != 1 || is_q8) {
            CHECK(false, "%s: invalid F16 decode shape", label);
            return;
        }
        S = (live + 255u) / 256u * 256u;
    }
    if (S > MAX_MASK_S || M > MAX_M || nh > MAX_NH || !nkv || DK > MAX_D || DV > MAX_D ||
        (size_t) nkv * S * MAX(DK, DV) > (size_t) MAX_KVH * MAX_S * MAX_D) {
        CHECK(false, "%s: too large for FA test buffers", label);
        return;
    }
    const uint32_t G = nh / nkv;
    for (size_t i = 0; i < (size_t) M * nh * DK; ++i) {
        float v = rng_f32(-0.6f, 0.6f);
        g_q_f32[i] = v;
        g_q_f16[i] = (__fp16) v;
    }
    if (!is_q8) {
        for (size_t i = 0; i < (size_t) nkv * S * DK; ++i) g_k_f16[i] = (__fp16) rng_f32(-0.6f, 0.6f);
        for (size_t i = 0; i < (size_t) nkv * S * DV; ++i) g_v_f16[i] = (__fp16) rng_f32(-0.6f, 0.6f);
    } else {
        block_q8_0 * kb = (block_q8_0 *) g_k_q8;
        block_q8_0 * vb = (block_q8_0 *) g_v_q8;
        for (size_t b = 0; b < (size_t) nkv * S * (DK / 32u); ++b) {
            kb[b].d = f32_to_f16_bits(rng_f32(0.005f, 0.02f));
            for (int j = 0; j < 32; ++j) kb[b].qs[j] = (int8_t)((int) rng_f32(-30.0f, 30.0f));
        }
        for (size_t b = 0; b < (size_t) nkv * S * (DV / 32u); ++b) {
            vb[b].d = f32_to_f16_bits(rng_f32(0.005f, 0.02f));
            for (int j = 0; j < 32; ++j) vb[b].qs[j] = (int8_t)((int) rng_f32(-30.0f, 30.0f));
        }
    }
    if (interleaved) {
        // Make a dropped last token or even one unmasked padding row visible.
        for (uint32_t i = (live - 1u) * nkv; i < S * nkv; ++i) {
            for (uint32_t d = 0; d < DK; ++d) g_k_f16[(size_t) i * DK + d] = 0;
            for (uint32_t d = 0; d < DV; ++d) g_v_f16[(size_t) i * DV + d] = i < live * nkv ? 8 : -8;
        }
    }
    if (mask_mode == MASK_COLLISION_INITIAL || mask_mode == MASK_COLLISION_PIPELINED) {
        // All valid logits are zero. The focus key is the only nonzero V.
        memset(g_k_f16, 0, (size_t) nkv * S * DK * sizeof(*g_k_f16));
        memset(g_v_f16, 0, (size_t) nkv * S * DV * sizeof(*g_v_f16));
        g_v_f16[(mask_mode == MASK_COLLISION_PIPELINED ? 64u : 0u) * DV] = (__fp16) 1.0f;
    }
    const union { uint16_t u; __fp16 h; } ninf = { .u = 0xfc00u };
    if (mask_mode != 0) {
        for (uint32_t r = 0; r < M; ++r) {
            for (uint32_t c = 0; c < S; ++c) {
                if (mask_mode == 1 || interleaved) {
                    const uint32_t valid = (live > (M - 1u - r)) ? (live - (M - 1u - r)) : 0u;
                    if (c < valid) {
                        g_mask_f16[(size_t) r * S + c] = (max_bias > 0.0f)
                            ? (__fp16) (-0.01f * (float)(valid - 1u - c))
                            : (__fp16) 0.0f;
                    } else {
                        g_mask_f16[(size_t) r * S + c] = ninf.h;
                    }
                } else if (mask_mode == MASK_COLLISION_INITIAL || mask_mode == MASK_COLLISION_PIPELINED) {
                    const bool active = mask_mode == MASK_COLLISION_INITIAL
                        ? (c == 0u || (c >= 8192u && c % 64u == 1u))
                        : (c == 0u || c == 64u || (c >= 8256u && c % 64u == 1u));
                    g_mask_f16[(size_t) r * S + c] = active ? (__fp16) 0.0f : ninf.h;
                } else if (mask_mode == 2) {
                    bool act = ((c >= 64u && c < 128u) || (c + 64u >= S));
                    g_mask_f16[(size_t) r * S + c] = act ? (__fp16) 0.0f : ninf.h;
                } else {
                    g_mask_f16[(size_t) r * S + c] = ninf.h;
                }
            }
        }
    }
    if (use_sinks) {
        for (uint32_t h = 0; h < nh; ++h) {
            g_sinks_f32[h] = (h & 1u) ? 2.5f : -1.5f;
        }
    }

    struct htp_fa_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.kernel_type = HTP_FA_KERNEL_HVX;
    kp.flags       = emit_stats ? HTP_FA_FLAG_QSA_STATS : 0u;
    kp.Br          = 1;
    kp.Bc          = 64;
    kp.n_kv_blocks = (uint16_t) ((S + 63u) / 64u);
    kp.G           = (uint16_t) G;
    kp.n_hvx       = (uint8_t) n_hvx;
    float scale    = 1.0f / sqrtf((float) DK);
    kp.scale       = (softcap != 0.0f) ? (scale / softcap) : scale;
    kp.max_bias    = max_bias;
    kp.logit_softcap = softcap;
    kp.n_head_log2 = 1u << (uint32_t) floorf(log2f((float) nh));
    kp.m0          = powf(2.0f, -max_bias / (float) kp.n_head_log2);
    kp.m1          = powf(2.0f, -(max_bias * 0.5f) / (float) kp.n_head_log2);
    kp.u.hvx.size_q_row_padded = (uint32_t) hex_round_up(DK * (q_f16 ? 2u : 4u), 128);
    kp.u.hvx.size_k_row_padded = (uint32_t) hex_round_up(DK * 2u, 128);
    kp.u.hvx.size_v_row_padded = (uint32_t) hex_round_up(DV * 2u, 128);
    kp.u.hvx.src0_div21        = init_fastdiv_values(nh * M);
    kp.u.hvx.src0_div1         = init_fastdiv_values(M);
    kp.broadcast_rk2           = init_fastdiv_values(G);
    kp.broadcast_rk3           = init_fastdiv_values(1);
    kp.broadcast_rv2           = init_fastdiv_values(G);
    kp.broadcast_rv3           = init_fastdiv_values(1);
    kp.src3_div2               = init_fastdiv_values(1);
    kp.src3_div3               = init_fastdiv_values(1);

    struct htp_tensor tq, tk, tv, tm, ts, td, td_stats;
    memset(&tq, 0, sizeof(tq)); memset(&tk, 0, sizeof(tk)); memset(&tv, 0, sizeof(tv));
    memset(&tm, 0, sizeof(tm)); memset(&ts, 0, sizeof(ts)); memset(&td, 0, sizeof(td));
    memset(&td_stats, 0, sizeof(td_stats));

    const size_t qe = q_f16 ? sizeof(__fp16) : sizeof(float);
    tq.type = q_f16 ? HTP_TYPE_F16 : HTP_TYPE_F32;
    tq.ne[0] = DK; tq.ne[1] = M; tq.ne[2] = nh; tq.ne[3] = 1;
    tq.nb[0] = qe; tq.nb[1] = DK * qe; tq.nb[2] = M * tq.nb[1]; tq.nb[3] = nh * tq.nb[2];
    tq.data  = (dma_addr_t)(uintptr_t)(q_f16 ? (void *) g_q_f16 : (void *) g_q_f32);

    const size_t k_rb = is_q8 ? ((DK / 32u) * sizeof(block_q8_0)) : (DK * sizeof(__fp16));
    const size_t v_rb = is_q8 ? ((DV / 32u) * sizeof(block_q8_0)) : (DV * sizeof(__fp16));
    tk.type = is_q8 ? HTP_TYPE_Q8_0 : HTP_TYPE_F16;
    tk.ne[0] = DK; tk.ne[1] = S; tk.ne[2] = nkv; tk.ne[3] = 1;
    tk.nb[0] = is_q8 ? sizeof(block_q8_0) : sizeof(__fp16);
    tk.nb[1] = interleaved ? nkv * k_rb : k_rb;
    tk.nb[2] = interleaved ? k_rb : S * k_rb;
    tk.nb[3] = nkv * S * k_rb;
    tk.data  = (dma_addr_t)(uintptr_t)(is_q8 ? (void *) g_k_q8 : (void *) g_k_f16);

    tv.type = tk.type;
    tv.ne[0] = DV; tv.ne[1] = S; tv.ne[2] = nkv; tv.ne[3] = 1;
    tv.nb[0] = tk.nb[0];
    tv.nb[1] = interleaved ? nkv * v_rb : v_rb;
    tv.nb[2] = interleaved ? v_rb : S * v_rb;
    tv.nb[3] = nkv * S * v_rb;
    tv.data  = (dma_addr_t)(uintptr_t)(is_q8 ? (void *) g_v_q8 : (void *) g_v_f16);

    tm.type = HTP_TYPE_F16;
    tm.ne[0] = S; tm.ne[1] = M; tm.ne[2] = 1; tm.ne[3] = 1;
    tm.nb[0] = 2; tm.nb[1] = S * 2; tm.nb[2] = M * tm.nb[1]; tm.nb[3] = tm.nb[2];
    tm.data  = (dma_addr_t)(uintptr_t) g_mask_f16;

    ts.type = HTP_TYPE_F32;
    ts.ne[0] = nh; ts.ne[1] = 1; ts.ne[2] = 1; ts.ne[3] = 1;
    ts.nb[0] = 4; ts.nb[1] = nh * 4; ts.nb[2] = ts.nb[1]; ts.nb[3] = ts.nb[1];
    ts.size = nh * 4;
    ts.data = (dma_addr_t)(uintptr_t) g_sinks_f32;

    const size_t de = dst_f16 ? sizeof(__fp16) : sizeof(float);
    td.type = dst_f16 ? HTP_TYPE_F16 : HTP_TYPE_F32;
    td.ne[0] = DV; td.ne[1] = nh; td.ne[2] = M; td.ne[3] = 1;
    td.nb[0] = de; td.nb[1] = DV * de; td.nb[2] = nh * td.nb[1]; td.nb[3] = M * td.nb[2];
    td.data  = (dma_addr_t)(uintptr_t)(dst_f16 ? (void *) g_dst_f16 : (void *) g_dst_f32);
    memset(dst_f16 ? (void *) g_dst_f16 : (void *) g_dst_f32, 0x55, (size_t) M * nh * DV * de);

    td_stats.type = HTP_TYPE_F32;
    td_stats.ne[0] = 2u * nh; td_stats.ne[1] = M; td_stats.ne[2] = 1; td_stats.ne[3] = 1;
    td_stats.nb[0] = 4; td_stats.nb[1] = 2u * nh * 4; td_stats.nb[2] = M * td_stats.nb[1]; td_stats.nb[3] = td_stats.nb[2];
    td_stats.data  = (dma_addr_t)(uintptr_t) g_stats_f32;
    memset(g_stats_f32, 0x55, (size_t) M * 2u * nh * sizeof(float));

    g_sim_q_lo = tq.data; g_sim_q_hi = tq.data + tq.nb[3];
    g_sim_k_lo = tk.data; g_sim_k_hi = tk.data + tk.nb[3];
    g_sim_v_lo = tv.data; g_sim_v_hi = tv.data + tv.nb[3];
    g_sim_m_lo = tm.data; g_sim_m_hi = tm.data + tm.nb[3];
    g_sim_total_bytes = g_sim_k_bytes = g_sim_v_bytes = g_sim_q_bytes = g_sim_m_bytes = 0;
    g_sim_wq_calls = 0;

    static dma_queue dq0;
    memset(&dq0, 0, sizeof(dq0));
    struct htp_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.vtcm_base = vtcm_base; ctx.vtcm_size = vtcm_budget;
    ctx.n_hvx = n_hvx; ctx.n_hvx_div = init_fastdiv_values(n_hvx);
    ctx.ddr_spad_base = g_ddr_spad; ctx.ddr_spad_size = HTP_DDR_SPAD_SIZE;
    ctx.dma[0] = &dq0;

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx = &ctx; octx.n_hvx = n_hvx; octx.n_hvx_div = ctx.n_hvx_div;
    octx.src[0] = &tq; octx.src[1] = &tk; octx.src[2] = &tv;
    octx.src[3] = (mask_mode != 0) ? &tm : NULL;
    octx.src[4] = use_sinks ? &ts : NULL;
    octx.dst = &td;
#ifdef HTP_OPS_CONTEXT_HAS_DSTS
    octx.dsts[0] = &td;
    octx.dsts[1] = emit_stats ? &td_stats : NULL;
#endif
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    int st = op_flash_attn_ext(&octx);
    CHECK(st == HTP_STATUS_OK, "%s: op_flash_attn_ext returned %d", label, st);
    if (st != HTP_STATUS_OK) return;

    float max_err = 0.0f;
    float max_abs = 0.0f;
    float max_stat_err = 0.0f;
    static float scores[MAX_MASK_S];
    static float acc[MAX_D];
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t h = 0; h < nh; ++h) {
            const uint32_t kvh   = h / G;
            const uint32_t h_rel = h - kvh * G;
            if (!interleaved && !emit_stats && h_rel != 0u && h_rel != G / 2u && h_rel != G - 1u) {
                for (uint32_t d = 0; d < DV; ++d) {
                    float got = dst_f16
                        ? (float) g_dst_f16[((size_t) m * nh + h) * DV + d]
                        : g_dst_f32[((size_t) m * nh + h) * DV + d];
                    CHECK(!isnan(got) && !isinf(got), "%s: NaN/Inf at m=%u h=%u d=%u", label, (unsigned)m, (unsigned)h, (unsigned)d);
                }
                continue;
            }
            const float slope = (max_bias > 0.0f) ? alibi_slope(h, kp.n_head_log2, kp.m0, kp.m1) : 1.0f;
            float mx = -1e30f;
            bool any_valid = false;
            for (uint32_t s = 0; s < S; ++s) {
                float mv = 0.0f;
                if (mask_mode != 0) {
                    __fp16 mh = g_mask_f16[(size_t) m * S + s];
                    uint16_t mb; memcpy(&mb, &mh, 2);
                    if (mb == 0xFC00u) {
                        scores[s] = -1e30f;
                        continue;
                    }
                    mv = (float) mh * slope;
                }
                const size_t row = interleaved ? (size_t) s * nkv + kvh : (size_t) kvh * S + s;
                float dot = 0.0f;
                for (uint32_t d = 0; d < DK; ++d) {
                    float qv = (float) g_q_f16[((size_t) h * M + m) * DK + d];
                    dot += qv * get_k_val(row, d, DK, is_q8);
                }
                float sc = dot * kp.scale;
                if (softcap != 0.0f) sc = tanhf(sc) * softcap;
                sc += mv;
                scores[s] = sc;
                if (sc > mx) mx = sc;
                any_valid = true;
            }
            float sum = 0.0f;
            for (uint32_t d = 0; d < DV; ++d) acc[d] = 0.0f;
            if (any_valid) {
                for (uint32_t s = 0; s < S; ++s) {
                    if (scores[s] <= -1e20f) continue;
                    const size_t row = interleaved ? (size_t) s * nkv + kvh : (size_t) kvh * S + s;
                    float w = expf(scores[s] - mx);
                    sum += w;
                    for (uint32_t d = 0; d < DV; ++d) {
                        acc[d] += w * get_v_val(row, d, DV, is_q8);
                    }
                }
            }
            if (emit_stats && use_sinks) {
                float sk = g_sinks_f32[h];
                float w_kv = 1.0e-6f;
                if (any_valid && sum > 0.0f) {
                    if (sk > mx) {
                        float sm = sum * expf(mx - sk);
                        w_kv = sm / (sm + 1.0f);
                    } else {
                        w_kv = sum / (sum + expf(sk - mx));
                    }
                }
                if (w_kv < 1.0e-6f) w_kv = 1.0e-6f;
                if (w_kv > 1.0f - 1.0e-6f) w_kv = 1.0f - 1.0e-6f;
                float p_sink_ref   = 1.0f - w_kv;
                float tanh_lse_ref = tanhf(0.1f * (sk + logf(w_kv / p_sink_ref)));
                float p_sink_got   = g_stats_f32[(size_t) m * 2u * nh + h];
                float tanh_lse_got = g_stats_f32[(size_t) m * 2u * nh + nh + h];
                float e0 = fabsf(p_sink_got - p_sink_ref);
                float e1 = fabsf(tanh_lse_got - tanh_lse_ref);
                if (e0 > max_stat_err) max_stat_err = e0;
                if (e1 > max_stat_err) max_stat_err = e1;
            }
            if (use_sinks) {
                float sk = g_sinks_f32[h];
                if (!any_valid) {
                    sum = 1.0f;
                } else if (sk > mx) {
                    float sc_s = expf(mx - sk);
                    for (uint32_t d = 0; d < DV; ++d) acc[d] *= sc_s;
                    sum = sum * sc_s + 1.0f;
                } else {
                    sum += expf(sk - mx);
                }
            }
            const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            for (uint32_t d = 0; d < DV; ++d) {
                float got = dst_f16
                    ? (float) g_dst_f16[((size_t) m * nh + h) * DV + d]
                    : g_dst_f32[((size_t) m * nh + h) * DV + d];
                CHECK(!isnan(got) && !isinf(got), "%s: NaN/Inf at m=%u h=%u d=%u", label, (unsigned)m, (unsigned)h, (unsigned)d);
                float ref = acc[d] * inv;
                float err = fabsf(got - ref);
                if (err > max_err) max_err = err;
                if (fabsf(got) > max_abs) max_abs = fabsf(got);
            }
        }
    }

    const uint64_t uniq_kv = (uint64_t) nkv * S * (k_rb + v_rb);
    const uint64_t act_kv  = g_sim_k_bytes + g_sim_v_bytes;
    const double amp       = uniq_kv ? ((double) act_kv / (double) uniq_kv) : 0.0;
    const float tol        = dst_f16 ? 5e-3f : 2.5e-3f;
    CHECK(max_err <= tol, "%s: max_err=%.4e > %.4e", label, max_err, tol);
    if (emit_stats) {
        CHECK(max_stat_err <= 2e-3f, "%s: QSA_STATS max_stat_err=%.4e > 2e-3", label, max_stat_err);
    }
    if (mask_mode != 3) {
        CHECK(max_abs > 1e-4f, "%s: suspicious near-zero output max_abs=%.4e", label, max_abs);
    }
    if (expect_amp_1x) {
        CHECK(amp <= 1.001, "%s: expected amp<=1.00x, got %.2fx", label, amp);
    }
    if (expect_max_wq_calls > 0u) {
        CHECK(g_sim_wq_calls <= expect_max_wq_calls, "%s: expected wq_calls<=%u, got %u",
              label, (unsigned) expect_max_wq_calls, (unsigned) g_sim_wq_calls);
    }
    printf("  %-28s | %2u/%u D=%3u/%3u S=%4u M=%u | amp=%4.2fx wq=%u | maxAbs=%.3f maxErr=%.2e : %s\n",
           label, (unsigned)nh, (unsigned)nkv, (unsigned)DK, (unsigned)DV, (unsigned)S, (unsigned)M,
           amp, (unsigned)g_sim_wq_calls, max_abs, max_err, (max_err <= tol) ? "OK" : "FAIL");
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const uint32_t n_hvx = (__HVX_ARCH__ >= 81) ? 8u : ((__HVX_ARCH__ >= 79) ? 6u : 4u);
    const uint64_t vtcm_pa = ((uint64_t) __rdcfg(__vtcm_base)) << 16;
    const uint32_t vtcm_va = (uint32_t) vtcm_pa;
    add_translation_extended(1, (void *)(uintptr_t) vtcm_va, vtcm_pa, PAGE_4M, 7, 6, 0, 0, 3);
    uint8_t * const vtcm_base = (uint8_t *)(uintptr_t) vtcm_va;
    const size_t vtcm_budget = 4u << 20;

    g_ddr_spad  = (uint8_t *) memalign(128, HTP_DDR_SPAD_SIZE);
    g_q_f32     = (float *)   memalign(128, hex_round_up((size_t) MAX_M * MAX_NH * MAX_D * 4, 128));
    g_q_f16     = (__fp16 *)  memalign(128, hex_round_up((size_t) MAX_M * MAX_NH * MAX_D * 2, 128));
    g_k_f16     = (__fp16 *)  memalign(128, hex_round_up((size_t) MAX_KVH * MAX_S * MAX_D * 2, 128));
    g_v_f16     = (__fp16 *)  memalign(128, hex_round_up((size_t) MAX_KVH * MAX_S * MAX_D * 2, 128));
    g_k_q8      = (uint8_t *) memalign(128, hex_round_up((size_t) MAX_KVH * MAX_S * (MAX_D/32u) * sizeof(block_q8_0), 128));
    g_v_q8      = (uint8_t *) memalign(128, hex_round_up((size_t) MAX_KVH * MAX_S * (MAX_D/32u) * sizeof(block_q8_0), 128));
    g_mask_f16  = (__fp16 *)  memalign(128, hex_round_up((size_t) MAX_M * MAX_MASK_S * 2, 128));
    g_sinks_f32 = (float *)   memalign(128, hex_round_up((size_t) MAX_NH * 4, 128));
    g_dst_f32   = (float *)   memalign(128, hex_round_up((size_t) MAX_M * MAX_NH * MAX_D * 4, 128));
    g_dst_f16   = (__fp16 *)  memalign(128, hex_round_up((size_t) MAX_M * MAX_NH * MAX_D * 2, 128));
    g_stats_f32 = (float *)   memalign(128, hex_round_up((size_t) MAX_M * 2u * MAX_NH * 4, 128));

    printf("=== Split-K HVX FA Parity & Edge-Case Suite (arch=v%d, n_hvx=%u) ===\n", __HVX_ARCH__, n_hvx);

    // Short-context zero-regression gate (S <= 128 => n_act <= 2 => M=1 stays single-pass wq=1)
    run_parity_case(vtcm_base, vtcm_budget, n_hvx, "32/4 D128 F16 S=64 M=1",     32, 4, 128, 128,  64, 1, false, false, false, 1, 0.0f,  0.0f, false, false, false, 1);
    run_parity_case(vtcm_base, vtcm_budget, n_hvx, "32/4 D128 F16 S=128 M=1",    32, 4, 128, 128, 128, 1, false, false, false, 1, 0.0f,  0.0f, false, false, false, 1);
    run_parity_case(vtcm_base, vtcm_budget, n_hvx, "16/2 D128 F16 S=128 M=1",    16, 2, 128, 128, 128, 1, false, false, false, 1, 0.0f,  0.0f, false, false, false, 1);

    // M * G > 8 forces the row path. All queries use block 0 with different masks.
    const uint32_t saved_rng = g_rng;
    run_parity_case(vtcm_base, vtcm_budget, n_hvx, "mask same slot new row",    8, 2, 64, 64, 4, 4, false, false, false, 1, 0.0f, 0.0f, false, false, false, 1);
    g_rng = saved_rng;

    // Core GQA shapes: Split-K eliminates 2x-4x KV bandwidth amplification (amp == 1.00x)
    // Note: nkv=2 uses S=512 (W=16 >= 2*n_hvx on all arches v73/v75/v79/v81); nkv=4 uses S=256 (W=16).
    run_parity_case(vtcm_base, vtcm_budget, n_hvx, "32/4 D128 F16 S=256 M=1",    32, 4, 128, 128, 256, 1, false, false, false, 1, 0.0f,  0.0f, false, false, true,  2);
    run_parity_case(vtcm_base, vtcm_budget, n_hvx, "32/4 D128 Q8  S=256 M=1",    32, 4, 128, 128, 256, 1, true,  false, false, 1, 0.0f,  0.0f, false, false, true,  2);
    run_parity_case(vtcm_base, vtcm_budget, n_hvx, "16/2 D128 F16 S=512 M=1",    16, 2, 128, 128, 512, 1, false, false, false, 1, 0.0f,  0.0f, false, false, true,  2);
    run_parity_case(vtcm_base, vtcm_budget, n_hvx, "16/2 D256 Q8  S=512 M=1",    16, 2, 256, 256, 512, 1, true,  false, false, 1, 0.0f,  0.0f, false, false, true,  2);
    run_parity_case(vtcm_base, vtcm_budget, n_hvx, "28/4 D128 F16 S=257 M=1",    28, 4, 128, 128, 257, 1, false, false, false, 1, 0.0f,  0.0f, false, false, true,  2);
    run_parity_case(vtcm_base, vtcm_budget, n_hvx, "12/2 D128 F16 S=512 M=1",    12, 2, 128, 128, 512, 1, false, false, false, 1, 0.0f,  0.0f, false, false, true,  2);
    run_parity_case(vtcm_base, vtcm_budget, n_hvx, "14/2 D64  F16 S=512 M=1",    14, 2,  64,  64, 512, 1, false, false, false, 1, 0.0f,  0.0f, false, false, true,  2);
    run_parity_case(vtcm_base, vtcm_budget, n_hvx, "32/8 D128 F16 S=256 M=1",    32, 8, 128, 128, 256, 1, false, false, false, 1, 0.0f,  0.0f, false, false, true,  2);

    // Narrow-batch M in [2..4] KV-reuse + Split-K + all-masked partial slice (S=66, M=4)
    run_parity_case(vtcm_base, vtcm_budget, n_hvx, "16/8 D128 F16 S=66  M=4",    16, 8, 128, 128,  66, 4, false, false, false, 1, 0.0f,  0.0f, false, false, true,  2);
    run_parity_case(vtcm_base, vtcm_budget, n_hvx, "16/8 D128 F16 S=256 M=2",    16, 8, 128, 128, 256, 2, false, false, false, 1, 0.0f,  0.0f, false, false, true,  2);
    run_parity_case(vtcm_base, vtcm_budget, n_hvx, "16/8 D128 Q8  S=256 M=4",    16, 8, 128, 128, 256, 4, true,  false, false, 1, 0.0f,  0.0f, false, false, true,  2);
    run_parity_case(vtcm_base, vtcm_budget, n_hvx, "32/8 D128 F16 S=256 M=2",    32, 8, 128, 128, 256, 2, false, false, false, 1, 0.0f,  0.0f, false, false, true,  2);
    run_parity_case(vtcm_base, vtcm_budget, n_hvx, "16/4 D128 F16 S=66  M=2",    16, 4, 128, 128,  66, 2, false, false, false, 1, 0.0f,  0.0f, false, false, true,  2);
    run_parity_case(vtcm_base, vtcm_budget, n_hvx, "16/4 D128 F16 S=256 M=2",    16, 4, 128, 128, 256, 2, false, false, false, 1, 0.0f,  0.0f, false, false, true,  2);

    // Edge cases: G>8 subgrouping, nomask, F16 Q/dst, odd DV=72, ALiBi, softcap, sinks+QSA_STATS, sparse, all-masked
    run_parity_case(vtcm_base, vtcm_budget, n_hvx, "24/2 G12  F16 S=256 M=1",    24, 2, 128, 128, 256, 1, false, false, false, 1, 0.0f,  0.0f, false, false, false, 2);
    run_parity_case(vtcm_base, vtcm_budget, n_hvx, "16/2 nomask   S=512 M=1",    16, 2, 128, 128, 512, 1, false, true,  true,  0, 0.0f,  0.0f, false, false, true,  2);
    run_parity_case(vtcm_base, vtcm_budget, n_hvx, "16/2 oddDV=72 S=512 M=1",    16, 2,  96,  72, 512, 1, false, false, false, 1, 0.0f,  0.0f, false, false, true,  2);
    run_parity_case(vtcm_base, vtcm_budget, n_hvx, "16/2 ALiBi    S=512 M=1",    16, 2, 128, 128, 512, 1, false, false, false, 1, 8.0f,  0.0f, false, false, true,  2);
    run_parity_case(vtcm_base, vtcm_budget, n_hvx, "16/2 softcap  S=512 M=1",    16, 2, 128, 128, 512, 1, false, false, false, 1, 0.0f, 30.0f, false, false, true,  2);
    run_parity_case(vtcm_base, vtcm_budget, n_hvx, "16/2 sinks+qsa S=512 M=1",   16, 2, 128, 128, 512, 1, false, false, false, 1, 0.0f,  0.0f, true,  true,  true,  2);
    run_parity_case(vtcm_base, vtcm_budget, n_hvx, "32/4 sparse   S=512 M=1",    32, 4, 128, 128, 512, 1, false, false, false, 2, 0.0f,  0.0f, false, false, false, 1);
    run_parity_case(vtcm_base, vtcm_budget, n_hvx, "16/2 allmask  S=512 M=1",    16, 2, 128, 128, 512, 1, false, false, false, 3, 0.0f,  0.0f, true,  true,  false, 1);

    // MiniCPM5 (32/2) and Qwen3-VL 4B (32/8). Check all query heads
    // when the padded view grows with only one extra live token.
    const struct { uint32_t nkv, live; } decode_cases[] = {
        { 2, 255 }, { 2, 256 }, { 2, 257 }, { 2, 300 },
        { 8, 511 }, { 8, 512 }, { 8, 513 },
    };
    for (size_t i = 0; i < sizeof(decode_cases) / sizeof(decode_cases[0]); ++i) {
        char label[64];
        snprintf(label, sizeof(label), "interleaved 32/%u live=%u", decode_cases[i].nkv, decode_cases[i].live);
        run_parity_case(vtcm_base, vtcm_budget, n_hvx, label, 32, decode_cases[i].nkv, 128, 128,
                        decode_cases[i].live, 1, false, false, false, MASK_CAUSAL_INTERLEAVED,
                        0.0f, 0.0f, false, false, false, 0);
    }

    // Consecutive active blocks with equal physical indices modulo 128.
    // Correct output at d=0 is 1/2, 1/3, 1/16 and 1/17 respectively.
    run_parity_case(vtcm_base, vtcm_budget, n_hvx, "mask collision initial",  4, 1, 64, 64, 8256, 1, false, false, false, MASK_COLLISION_INITIAL, 0, 0, false, false, false, 1);
    run_parity_case(vtcm_base, vtcm_budget, n_hvx, "mask collision piped",    4, 1, 64, 64, 8320, 1, false, false, false, MASK_COLLISION_PIPELINED, 0, 0, false, false, false, 1);
    run_parity_case(vtcm_base, vtcm_budget, n_hvx, "mask collision split-k",  4, 1, 64, 64, 9152, 1, false, false, false, MASK_COLLISION_INITIAL, 0, 0, false, false, false, 2);

    // 17 active blocks give worker 0 at least three steps on every arch.
    // The third prefetch can otherwise overwrite step 1 while processing step 0.
    run_parity_case(vtcm_base, vtcm_budget, n_hvx, "mask split-k piped",      2, 1, 64, 64, 9216, 1, false, false, false, MASK_COLLISION_PIPELINED, 0, 0, false, false, false, 2);

    if (g_failures == 0) {
        printf("\ntest-fa-hvx-splitk-sim (v%d): ALL PASS!\n", __HVX_ARCH__);
        return 0;
    }
    printf("\ntest-fa-hvx-splitk-sim (v%d): FAIL (%d failures)\n", __HVX_ARCH__, g_failures);
    return 1;
}
