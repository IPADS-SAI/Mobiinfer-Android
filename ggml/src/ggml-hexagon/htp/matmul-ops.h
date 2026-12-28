#ifndef HTP_MATMUL_OPS_H
#define HTP_MATMUL_OPS_H

#include <stdint.h>
#include <stddef.h>
#include "htp-ops.h"
#include "htp-tensor.h"
#include "hex-fastdiv.h"
#include "hex-common.h"
#include "htp-vtcm.h"

#ifdef __cplusplus
extern "C" {
#endif

// --- HMX Tile Constraints ---
#define HTP_MM_HMX_TILE_N_COLS 32
#define HTP_MM_HMX_TILE_N_ROWS 32
#define HTP_MM_HMX_TILE_SIZE   (32 * 32 * sizeof(__fp16)) // 2048 bytes
#define HTP_MM_HMX_TILE_N_ELMS 1024
#define HTP_MM_HMX_MIN_NROWS   4
#define HTP_MM_HMX_ROUTED_MAX_K (INT32_MAX / HTP_MM_HMX_TILE_SIZE)

// MoE（MUL_MAT_ID）的保守 HVX-first 上界（token 数）。它只在会话的 HVX context 少于
// HTP_MOE_HVX_WINDOW_NHVX_PLATEAU 时作为回退；>= 该门槛的会话使用
// HTP_MOE_HVX_WINDOW_PLATEAU=32（见 htp-common.h 的 htp_moe_hvx_first_window）。
//
// 为什么和 dense matmul 的 HTP_MM_HMX_MIN_NROWS 分开：HMX 的 M tile 是硬性 32 行
// （HTP_MM_HMX_TILE_N_ROWS），而 `hmx_mm_op_matmul_id()` 对**每个专家**做
// `m_padded = align_up(该专家的行数, 32)`。MoE decode 里每个专家平均只分到
// **1.6 行**（实测：n=5 时每层 24.7 个不同专家、5 个 token），padding 到 32
// 就是 20 倍放大。HVX 按 K 维切线程、按行处理，没有这个浪费。
//
// 12 来自 #27 在 6 HVX context 上的测量（test-backend-ops perf，q3_K / n_mats=88 /
// n_used=8 / m=512 / k=2048，`exps/hmx-threshold-20261106/`）：
//   n<=4  : HMX 未准入（沿用 dense 的 HTP_MM_HMX_MIN_NROWS = 4），HVX 108~193 us
//   n=5   : HMX 1022 us vs HVX 263 us  → HMX 慢 3.9 倍
//   n=12  : HMX 2086 us vs HVX 476 us  → HMX 慢 4.4 倍
// 但 n>=13 并非「HVX 装不下」：同二进制 A/B（nubia v79, 6 HVX）实测 n=18 -76.1%、
// n=32 -67.4%、n=64 不变。真正装不下的是非广播 `down` @ n=64（tiled activation
// ≈9.4 MiB > 8 MB），由 solver 判 UNSUPPORTED 后回退 HMX。因此 6+ HVX context 的
// 会话把窗口放宽到 32；12 只保留给 context 更少的会话。
#define HTP_MM_MOE_HMX_MIN_NROWS 12

#define HTP_MM_WEIGHT_TILE_K_Q2_0             64
#define HTP_MM_WEIGHT_TILE_SIZE_Q2_0          HTP_TENSOR_TILE_SIZE_Q2_0
#define HTP_MM_WEIGHT_ALIGNED_TILE_SIZE_Q2_0  640
#define HTP_MM_WEIGHT_TILE_K_IQ2_NL           64
#define HTP_MM_WEIGHT_TILE_SIZE_IQ2_NL        HTP_TENSOR_TILE_SIZE_IQ2_NL
#define HTP_MM_WEIGHT_ALIGNED_TILE_SIZE_IQ2_NL 640
#define HTP_MM_WEIGHT_TILE_K_IQ3_NL               64
#define HTP_MM_WEIGHT_TILE_SIZE_IQ3_NL            HTP_TENSOR_TILE_SIZE_IQ3_NL
#define HTP_MM_WEIGHT_ALIGNED_TILE_SIZE_IQ3_NL    896
#define HTP_MM_WEIGHT_TILE_K_IQ2_NL_G16           64
#define HTP_MM_WEIGHT_TILE_SIZE_IQ2_NL_G16        HTP_TENSOR_TILE_SIZE_IQ2_NL_G16
#define HTP_MM_WEIGHT_ALIGNED_TILE_SIZE_IQ2_NL_G16 640
#define HTP_MM_WEIGHT_TILE_K_IQ3_NL_G16           64
#define HTP_MM_WEIGHT_TILE_SIZE_IQ3_NL_G16        HTP_TENSOR_TILE_SIZE_IQ3_NL_G16
#define HTP_MM_WEIGHT_ALIGNED_TILE_SIZE_IQ3_NL_G16 896
#define HTP_MM_WEIGHT_TILE_K_IQ5_NL_G16           64
#define HTP_MM_WEIGHT_TILE_SIZE_IQ5_NL_G16        HTP_TENSOR_TILE_SIZE_IQ5_NL_G16
#define HTP_MM_WEIGHT_ALIGNED_TILE_SIZE_IQ5_NL_G16 1408

// --- Activation Tiled Block Sizes (including padding) ---
#define HTP_MM_ACT_BLOCK_K               128
#define HTP_MM_ACT_TILE_SIZE_Q8_0        1152
#define HTP_MM_ACT_TILE_SIZE_Q8_1        1280
#define HTP_MM_ACT_SB256_SIZE_Q8_1_S16   384
#define HTP_MM_ACT_B128_SIZE_Q8_COMPACT  256
#define HTP_MM_ACT_TILE_SIZE_F16         2048

// Compact scalar-broadcast Q8_1_S16 activation super-block (256 k-elements = 8 x 32-k tiles = 384 B).
// Used by Q2_K HVX kernels (vrmpy(Vub, Rb) + vdmpy(Vh, Rh)), cutting K=2048 activations from 80 KiB
// to 3 KiB/row so 7 speculative decode rows (21 KiB) stay 100% resident in the 32 KiB L1D cache.
// Half 0 writes q[0..127], sums[0..3], d_f32 + zero pad[92]; half 1 writes q[128..255], sums[4..7]
// (disjoint byte ranges for lock-free block-parallel quantization).
struct htp_q8_1_s16_sb256 {
    int8_t  q[256];    // [0..255]   8 x 32 contiguous int8 quants (both 128B halves HVX-aligned)
    int32_t sums[8];   // [256..287] 8 packed (sum_hi16 << 16 | (sum_lo16 & 0xFFFF)) half-sums
    float   d_f32;     // [288..291] exact float value of the FP16 super-block scale d_a
    uint8_t pad[92];   // [292..383] zero-padded to 384 B (3 x 128B HVX vectors)
};

// Compact scalar-broadcast Q8_0/Q8_1 activation block (128 k-elements = 4 x 32-k blocks = 256 B).
// Used by Q3_K, Q4_0, IQ4_NL, Q4_1/Q4_K, Q5_K, Q6_K, Q8_0, and IQ3_XXS HVX kernels with vrmpy(Vub, Rb), replacing 4608-5120 B
// replicated HVX vector blocks with 256 B (192 B active = 3 x 64B cache lines per 128-k block).
// Cuts K=2048 activations from 72-80 KiB/row to 4 KiB/row (3 KiB active/row; 6 spec-verify rows
// touch 18 KiB <= 32 KiB L1D) and eliminates 32-40 HVX activation vmem loads per 32-k tile.
// Each 128-k block is 256B-aligned and self-contained for lock-free block-parallel quantization.
struct htp_q8_compact_b128 {
    int8_t   q[128];       // [0..127]   4 x 32 contiguous int8 quants (128B HVX-aligned)
    uint32_t ds_f16[4];    // [128..143] 4 x packed ((s_f16 << 16) | d_f16) raw fp16 (exact v_act[8], v_act[9])
    int32_t  sum_lo16[4];  // [144..159] 4 x int32 sum of k[0..15]  (for Q6_K: -32 * sum_lo16)
    int32_t  sum_hi16[4];  // [160..175] 4 x int32 sum of k[16..31] (for Q6_K: -32 * sum_hi16)
    int32_t  sum_x8[4];    // [176..191] 4 x int32 (8 * (sum_lo16 + sum_hi16)) (for Q4_0: -8 * sum_q)
    uint8_t  pad[64];      // [192..255] zero-padded to 256 B (2 x 128B HVX vectors)
};

#define HTP_MM_MAX_PREFETCH 32

// --- Solver Cost Model Penalty Weights (HMX-specific) ---
#define HTP_MM_HMX_COST_W_DEQUANT 3 // cost penalty for quantized weight loading/dequantization
#define HTP_MM_HMX_COST_A_CONVERT 2 // cost penalty for activation loading/conversion

// --- DMA Activation Transfer Configuration ---
#define HTP_MM_DMA_ACT_ROWS_PER_STEP 2
#define HTP_MM_DMA_ACT_MULTIPLIER    (2 * HTP_MM_DMA_ACT_ROWS_PER_STEP)

// Opt-in variants selected through op_params[15] (ggml zeroes unused op_params for MUL_MAT / MUL_MAT_ID).
#define HTP_MM_VARIANT_NONE             0
#define HTP_MM_VARIANT_SWIGLU_MMID      1 // MUL_MAT_ID*: src0=down_exps, src1=gate, src2=ids, src3=up -> dst=down_exps @ swiglu(gate, up)
#define HTP_MM_VARIANT_SWIGLU_MM        2 // MUL_MAT:     src0=down_w, src1=gate, src2=up -> dst=down_w @ swiglu(gate, up)
#define HTP_MM_VARIANT_SIGMOID          3 // MUL_MAT:     src0=w, src1=act -> dst=sigmoid(w @ act)
#define HTP_MM_VARIANT_NX_SWIGLU        4  // gate_w, up_w, act[, ids] -> swiglu(gate, up)[, A8 scratch]
#define HTP_MM_VARIANT_FFN_SWIGLU       5 // MUL_MAT_NX:  src0=gate_w, src1=up_w, src2=down_w, src3=act -> dst=down_w @ swiglu(gate_w@act, up_w@act)
#define HTP_MM_VARIANT_FFN_SWIGLU_SGATE 6 // MUL_MAT_NX:  src0..3 + src4=gate_inp_w -> dst0=ffn, dst1=sigmoid(gate_inp_w@act)
#define HTP_MM_VARIANT_SLAB_NX_COLOCATED 7 // MUL_MAT_ID_SLAB_NX (K=2..8): src0=w0_a, src1=act, src2=ids, src3..3+K-2=peers_a; op_params[4..4+K-1]=int32 byte offset w_b[c]-w_a[c] within shared chunk buffer
#define HTP_MM_VARIANT_SWIGLU_MMID_COLOCATED 8 // MUL_MAT_ID_SLAB_N (K=8): src0=w0, src1=gate, src2=ids, src3..9=w1..w7; op_params[4..5]=int64 byte offset (up-gate) within shared buffer (same shape/type/strides); op_params[6]=DSP-local VTCM-pin flag for up
#define HTP_MM_VARIANT_GELU             9 // MUL_MAT / MUL_MAT_ADD (HMX 2D): dst = gelu(w @ act [+ bias])

static inline void htp_mm_pack_i64_params(int32_t params[HTP_OP_MAX_PARAMS], uint32_t base_idx, int64_t val) {
    const uint64_t u = (uint64_t) val;
    params[base_idx + 0u] = (int32_t) (uint32_t) (u & 0xffffffffULL);
    params[base_idx + 1u] = (int32_t) (uint32_t) (u >> 32);
}

static inline int64_t htp_mm_unpack_i64_params(const int32_t params[HTP_OP_MAX_PARAMS], uint32_t base_idx) {
    const uint64_t lo = (uint64_t) (uint32_t) params[base_idx + 0u];
    const uint64_t hi = (uint64_t) (uint32_t) params[base_idx + 1u];
    return (int64_t) (lo | (hi << 32));
}

// Compute colocated 32-bit DSP VA `base + delta` with strict overflow/underflow/32-bit-VA bounds.
static inline bool htp_mm_apply_va32_delta(uint64_t base, int64_t delta, uint64_t * out_va) {
    if (base == 0u || (base >> 32) != 0u || !out_va) {
        return false;
    }
    uint64_t res = 0u;
    if (delta >= 0) {
        const uint64_t u = (uint64_t) delta;
        if (u > (uint64_t) UINT32_MAX - base) {
            return false;
        }
        res = base + u;
    } else {
        const uint64_t mag = (uint64_t) (-(delta + 1)) + 1u;
        if (base <= mag) {
            return false;
        }
        res = base - mag;
    }
    if (res == 0u || (res >> 32) != 0u) {
        return false;
    }
    *out_va = res;
    return true;
}

enum htp_mm_kernel_type {
    HTP_MM_KERNEL_UNSUPPORTED = 0,

    // HMX paths
    HTP_MM_KERNEL_HMX_2D,
    HTP_MM_KERNEL_HMX_BATCHED,
    HTP_MM_KERNEL_HMX_2D_HC_PRE,

    // HVX floating-point paths
    HTP_MM_KERNEL_HVX_F16_F16_VTCM,
    HTP_MM_KERNEL_HVX_F32_F32_VTCM,
    HTP_MM_KERNEL_HVX_BF16_F32_VTCM,

    // HVX quantized paths
    HTP_MM_KERNEL_HVX_QUANT_ROW,      // standard row-wise parallel quantization
    HTP_MM_KERNEL_HVX_QUANT_BLOCK,    // parallel block-wise quantization
    HTP_MM_KERNEL_HVX_2D_HC_PRE,      // fused HVX tiled MUL_MAT(hc_up) + DSV4_HC_PRE (M <= 4)
};

// Op-specific struct for precomputed matmul params
struct htp_mm_kernel_params {
    uint8_t  kernel_type;        // enum htp_mm_kernel_type
    uint8_t  pipeline;           // 1 = pipelined execution, 0 = standard
    uint8_t  moe_hmx_serial;     // 1 = opt-in legacy serial HMX skeleton for compact Q3_K routed matmul
    uint8_t  n_hmx;              // 1 = use HMX, 0 = use HVX

    uint8_t  n_hvx;              // Number of threads to spawn
    uint8_t  n_act_hvx;          // Number of threads for activation preparation
    uint8_t  n_prefetch;         // Prefetch lookahead buffers/rows in VTCM
    uint8_t  n_weights;          // Number of weights for fused NX

    int32_t  m_chunk;            // Row chunk size (M chunk)
    int32_t  n_chunk;            // Col chunk size (N chunk)
    int32_t  tile_size;          // Weight tile size
    int32_t  aligned_tile_size;  // Aligned weight tile size (padded to 128)
    int32_t  act_row_size;       // Row size for activation scratchpad
    int32_t  vtcm_size;          // Total required scratchpad size in VTCM
    int32_t  vtcm_bias_size;     // bias scratchpad size in VTCM (fused only)

    // Precomputed division values
    struct fastdiv_values div_ne12_ne1;
    struct fastdiv_values div_ne1;
    struct fastdiv_values div_r2;
    struct fastdiv_values div_r3;
    struct fastdiv_values div_ne12;
    struct fastdiv_values div_n_act_hvx;
    struct fastdiv_values div_ne00_padded;

    // Indirect slab/chunk addressing params (slab_n_slots == 0 for normal MUL_MAT_ID).
    uint32_t slab_n_slots;
    uint32_t slab_n_local0;    // weight 0 (src[0]) logical slot count; CHUNKS: HTP_CHUNK_ROUTES_FLAG_*
    uint32_t slab_n_local0_1;  // SLAB_NX local count; SLAB_N inactive-group mask
    uint32_t slab_n_weights;   // SLAB_N: merged weight count (N<=8)
    uint8_t  disable_vec_dot_32x4; // 1 = disable 4-row HVX tiled dot (GGML_HEXAGON_4ROW=0 or GGML_HEXAGON_Q2K_4ROW=0)
    uint8_t  w8a8_group_tiles; // 0 disables INT HMX. Each tile spans 32 K.
    uint8_t  w8a8_fwht;
    uint8_t  moe_f16_down; // 1 allows a private FP16 edge into a weighted sum
    // Fused FFN_SWIGLU(_SGATE) down-projection parameters (zero wire-ABI impact; fits <=128B blob).
    int32_t  down_n_chunk;
    int32_t  down_tile_size;
    int32_t  down_aligned_tile_size;
};

HTP_OPBUF_STATIC_ASSERT(offsetof(struct htp_mm_kernel_params, w8a8_group_tiles) == 109, "INT HMX wire offset changed");
HTP_OPBUF_STATIC_ASSERT(offsetof(struct htp_mm_kernel_params, w8a8_fwht) == 110, "FWHT wire offset changed");
HTP_OPBUF_STATIC_ASSERT(offsetof(struct htp_mm_kernel_params, moe_f16_down) == 111, "Private F16 offset changed");

// Flags carried in htp_mm_kernel_params::slab_n_local0 for HTP_OP_MUL_MAT_ID_CHUNKS(_NX).
// Zero wire-ABI impact (slab_n_local0 was previously 0 for CHUNKS ops).
#define HTP_CHUNK_ROUTES_FLAG_WIDE (1u << 0) // allow M > 8 (wide prefill) and bank->ne[2] < slab_n_slots

#if defined(__cplusplus)
static_assert(sizeof(struct htp_mm_kernel_params) <= 128, "htp_matmul_kernel_params is too large for kernel_params blob");
#else
_Static_assert(sizeof(struct htp_mm_kernel_params) <= 128, "htp_matmul_kernel_params is too large for kernel_params blob");
#endif

struct mmid_row_mapping {
    uint32_t i1;
    uint32_t i2;
};

// Search for optimal (mc, nc) chunk sizes within VTCM budget.
static inline int htp_mm_hmx_compute_chunks(size_t   vtcm_total,
                              size_t   overhead,
                              size_t   per_n_cost,
                              size_t   per_m_cost,
                              size_t   per_mn_cost,
                              size_t   m,
                              size_t   n,
                              size_t   m_block_cost,
                              size_t   n_block_cost,
                              size_t * m_chunk_out,
                              size_t * n_chunk_out,
                              size_t * total_out) {
    if (m == 0 || n == 0) return -1;
    if (vtcm_total <= overhead) return -1;
    if (per_n_cost == 0 || per_m_cost == 0 || per_mn_cost == 0) return -1;

    const size_t usable = vtcm_total - overhead;

    size_t best_cost = SIZE_MAX;
    size_t best_tail_waste = SIZE_MAX;
    size_t best_mn   = 0;
    size_t best_m = 0, best_n = 0;

    const size_t max_nc_budget = (usable / per_n_cost);
    const size_t n_max = hex_align_down(hex_smin((size_t)n, max_nc_budget), HTP_MM_HMX_TILE_N_COLS);
    for (size_t nc = n_max; nc >= HTP_MM_HMX_TILE_N_COLS; nc -= HTP_MM_HMX_TILE_N_COLS) {
        size_t n_fixed = 0, ncmn = 0, mc_denom = 0;
        if (hex_mul_overflow(nc, per_n_cost, &n_fixed)) continue;
        if (n_fixed >= usable) goto next_nc;

        if (hex_mul_overflow(nc, per_mn_cost, &ncmn)) goto next_nc;
        if (hex_add_overflow(per_m_cost, ncmn, &mc_denom) || mc_denom == 0) goto next_nc;

        {
            size_t remain = usable - n_fixed;
            size_t mc = remain / mc_denom;
            mc = hex_align_down(mc, HTP_MM_HMX_TILE_N_ROWS);
            mc = hex_smin(mc, m);

            if (mc == 0) {
                goto next_nc;
            }

            size_t mblocks = ((size_t) m + mc - 1) / mc;
            size_t nblocks = ((size_t) n + nc - 1) / nc;
            size_t cost    = mblocks * m_block_cost + nblocks * n_block_cost;
            size_t rem     = n % nc;
            size_t tail_waste = (rem == 0) ? 0 : (nc - rem);
            size_t mn      = mc * nc;
            if (cost < best_cost ||
                (cost == best_cost && tail_waste < best_tail_waste) ||
                (cost == best_cost && tail_waste == best_tail_waste && mn > best_mn)) {
                best_cost       = cost;
                best_tail_waste = tail_waste;
                best_mn         = mn;
                best_m          = mc;
                best_n          = nc;
            }
        }

next_nc:
        if (nc == HTP_MM_HMX_TILE_N_COLS) break;  // avoid size_t underflow
    }

    if (best_m == 0 || best_n == 0) return -1;

    // Compute exact total (with overflow checks)
    size_t t0 = 0, t1 = 0, t2 = 0, mn = 0, total = 0;
    if (hex_mul_overflow(best_n, per_n_cost, &t0)) return -1;
    if (hex_mul_overflow(best_m, per_m_cost, &t1)) return -1;
    if (hex_mul_overflow(best_m, best_n, &mn))     return -1;
    if (hex_mul_overflow(mn, per_mn_cost, &t2))    return -1;
    if (hex_add_overflow(t0, t1, &total))          return -1;
    if (hex_add_overflow(total, t2, &total))       return -1;
    if (hex_add_overflow(total, overhead, &total)) return -1;

    *m_chunk_out = best_m;
    *n_chunk_out = best_n;
    *total_out   = total;
    return 0;
}

// Both the host solver and DSP preflight use this allowlist. All supported
// layouts provide one complete 64-K pair of tiles per deep HMX load.
static inline bool htp_mm_supports_int_hmx(int type, int64_t k, int64_t n) {
    if (k < 64 || k > 8192 || k % 64 || n < 64 || n % 64) {
        return false;
    }
    switch (type) {
        case HTP_TYPE_Q4_0:
        case HTP_TYPE_Q8_0:
        case HTP_TYPE_IQ4_NL:
        case HTP_TYPE_IQ2_NL_G16:
        case HTP_TYPE_IQ3_NL_G16:
        case HTP_TYPE_IQ5_NL_G16:
            return true;
        default:
            return false;
    }
}

// Routed SwiGLU consumes two complete output tiles per column and
// requires one K group. Keep shorter prefill on the separate GLU path.
static inline bool htp_mm_w8_expert_swiglu(int     type,
                                           int64_t k,
                                           int64_t n,
                                           int64_t tokens,
                                           int64_t routes,
                                           int     group_tiles) {
    return (type == HTP_TYPE_IQ2_NL_G16 || type == HTP_TYPE_IQ3_NL_G16) && k == 2048 && n == 512 && tokens >= 2048 &&
           tokens <= 4096 && routes == 8 && (group_tiles == 64 || group_tiles == 128);
}

// weight types whose tiles carry a per-block offset (x = d * q + m): the activations need block sums (q8_1)
// (Q2_K: per-16 k sums, q8_1_s16)
static inline bool htp_mm_weight_has_offset(int weight_type) {
    return weight_type == HTP_TYPE_Q4_1 || weight_type == HTP_TYPE_Q4_K ||
           weight_type == HTP_TYPE_Q5_1 || weight_type == HTP_TYPE_Q5_K ||
           weight_type == HTP_TYPE_Q2_K || weight_type == HTP_TYPE_Q2_0;
}

// --- Activation/Row Size Helpers ---
static inline size_t htp_mm_q8_0_tiled_row_size(uint32_t ne) {
    const uint32_t ne_padded = hex_round_up(ne, HTP_MM_ACT_BLOCK_K);
    const uint32_t nb_32 = ne_padded / 32;
    return nb_32 * HTP_MM_ACT_TILE_SIZE_Q8_0;
}

static inline size_t htp_mm_q8_1_tiled_row_size(uint32_t ne) {
    const uint32_t ne_padded = hex_round_up(ne, HTP_MM_ACT_BLOCK_K);
    const uint32_t nb_32 = ne_padded / 32;
    return nb_32 * HTP_MM_ACT_TILE_SIZE_Q8_1;
}

// weight types that consume L1D-cached compact struct htp_q8_compact_b128 via scalar-broadcast vrmpy(Vub, Rb)
static inline bool htp_mm_weight_uses_compact_q8(int weight_type) {
    return weight_type == HTP_TYPE_Q3_K || weight_type == HTP_TYPE_Q4_0 ||
           weight_type == HTP_TYPE_IQ2_NL || weight_type == HTP_TYPE_IQ3_NL ||
           weight_type == HTP_TYPE_IQ2_NL_G16 || weight_type == HTP_TYPE_IQ3_NL_G16 ||
           weight_type == HTP_TYPE_IQ5_NL_G16 ||
           weight_type == HTP_TYPE_IQ4_NL ||
           weight_type == HTP_TYPE_Q4_1 || weight_type == HTP_TYPE_Q4_K ||
           weight_type == HTP_TYPE_Q5_0 || weight_type == HTP_TYPE_Q5_1 ||
           weight_type == HTP_TYPE_Q5_K || weight_type == HTP_TYPE_Q6_K ||
           weight_type == HTP_TYPE_Q8_0 || weight_type == HTP_TYPE_IQ3_XXS;
}

static inline size_t htp_mm_q8_1_s16_compact_row_size(uint32_t ne) {
    const uint32_t ne_padded = hex_round_up(ne, 256u);
    return (size_t) (ne_padded / 256u) * HTP_MM_ACT_SB256_SIZE_Q8_1_S16;
}

static inline size_t htp_mm_q8_compact_b128_row_size(uint32_t ne) {
    const uint32_t ne_padded = hex_round_up(ne, HTP_MM_ACT_BLOCK_K);
    return (size_t) (ne_padded / HTP_MM_ACT_BLOCK_K) * HTP_MM_ACT_B128_SIZE_Q8_COMPACT;
}

static inline size_t htp_mm_f16_tiled_row_size(uint32_t ne) {
    const uint32_t ne_padded = hex_round_up(ne, HTP_MM_ACT_BLOCK_K);
    const uint32_t nb_32 = ne_padded / 32;
    return nb_32 * HTP_MM_ACT_TILE_SIZE_F16;
}

static inline size_t htp_mm_tiled_act_row_size(int weight_type, uint32_t ne) {
    if (weight_type == HTP_TYPE_F16) {
        return htp_mm_f16_tiled_row_size(ne);
    }
    if (weight_type == HTP_TYPE_Q2_K) {
        return htp_mm_q8_1_s16_compact_row_size(ne);
    }
    if (htp_mm_weight_uses_compact_q8(weight_type)) {
        return htp_mm_q8_compact_b128_row_size(ne);
    }
    return htp_mm_weight_has_offset(weight_type) ? htp_mm_q8_1_tiled_row_size(ne) : htp_mm_q8_0_tiled_row_size(ne);
}

static inline size_t htp_mm_act_raw_row_size(uint32_t ne) {
    return hex_round_up(ne, HTP_MM_ACT_BLOCK_K) * sizeof(float);
}

// VTCM staging bytes required in Group C (overlapping Group B weight buffers)
// for fused SWIGLU + MUL_MAT_ID on the HVX path.
// - Row-parallel (act_nrows >= n_hvx): each active HVX thread double-buffers
//   (or single-buffers when it handles only 1 row) a (gate, up) row pair via its own DMA queue.
// - Block-parallel (act_nrows < n_hvx): stages all act_nrows of both gate and up so
//   SwiGLU finishes across full 256-elem super-blocks (Q2_K) before block-parallel quant.
static inline size_t htp_mm_hvx_swiglu_stage_bytes(uint32_t ne10, uint32_t act_nrows, uint32_t n_hvx) {
    if (act_nrows == 0 || n_hvx == 0) {
        return 0;
    }
    const size_t raw_row_size = htp_mm_act_raw_row_size(ne10);
    if (act_nrows < n_hvx) {
        return hex_round_up((size_t) act_nrows * 2u * raw_row_size, 128);
    }
    const uint32_t n_quant_tasks = act_nrows < n_hvx ? act_nrows : n_hvx;
    const uint32_t nrows_per_hvx = (act_nrows + n_quant_tasks - 1u) / n_quant_tasks;
    const uint32_t slots_per_hvx = (nrows_per_hvx >= 2u) ? 2u : 1u;
    return hex_round_up((size_t) n_quant_tasks * slots_per_hvx * 2u * raw_row_size, 128);
}

static inline size_t htp_mm_round_up(size_t n, size_t m) {
    return ((n + m - 1) / m) * m;
}

static inline bool htp_mm_hmx_pipeline(uint32_t m) {
    return m > 32;
}

static inline void htp_mm_hmx_get_2d_chunk_costs(
    int wtype, uint32_t k, bool pipeline, uint32_t aligned_tile_size,
    size_t * size_per_n_out, size_t * size_per_m_out, size_t * size_per_mn_out
) {
    const bool is_quant = (wtype != HTP_TYPE_F16 && wtype != HTP_TYPE_F32 && wtype != HTP_TYPE_BF16);
    const size_t row_stride = htp_tensor_get_row_size(wtype, k);
    const size_t vec_dot_size = k * sizeof(uint16_t);
    const uint32_t n_weight_tiles = k / htp_tensor_get_tile_k(wtype);
    const size_t qweight_row_stride = is_quant ? (size_t)(n_weight_tiles * aligned_tile_size) / 32 : 0;

    *size_per_n_out = (pipeline ? 2 : 1) * (is_quant ? qweight_row_stride : row_stride) +
                      (pipeline ? 2 * vec_dot_size : vec_dot_size);
    *size_per_m_out = vec_dot_size;
    *size_per_mn_out = (pipeline ? 2 : 1) * sizeof(uint16_t);
}

static inline void htp_mm_hmx_get_batched_chunk_costs(
    uint32_t k, uint32_t group_size,
    size_t * size_per_n_out, size_t * size_per_m_out, size_t * size_per_mn_out
) {
    const size_t vec_dot_size = k * sizeof(uint16_t);
    *size_per_n_out = 3 * vec_dot_size;
    *size_per_m_out = group_size * vec_dot_size;
    *size_per_mn_out = sizeof(uint16_t);
}

static inline size_t htp_mm_hmx_get_2d_overhead(bool pipeline, bool is_matmul_id) {
    size_t num_regions = pipeline ? 7 : (is_matmul_id ? 4 : 5);
    return num_regions * HTP_MM_HMX_TILE_SIZE + 256;
}

static inline size_t htp_mm_hmx_get_batched_overhead(void) {
    return 5 * HTP_MM_HMX_TILE_SIZE + 256;
}

struct htp_mm_hmx_vtcm_layout {
    // Byte offsets from vtcm_base for each region
    size_t off_weight[2];     // [1] is only used when pipelined
    size_t off_act;
    size_t off_act_f32;       // fp32 activation conversion scratch
    size_t off_dst[2];        // [1] is only used when pipelined
    size_t off_scratch[2];    // dequantization scratch pads
    size_t off_scales;        // HMX scales (256 bytes)
    size_t off_bias;          // bias in VTCM

    // Cached sizes of regions for HMX kernel use
    size_t weight_area_bytes;
    size_t act_area_bytes;
    size_t act_f32_bytes;
    size_t output_area_bytes;
    size_t scratch_bytes[2];
    size_t act_head_stride;
    size_t bias_bytes;

    size_t total_bytes;
};

struct htp_mm_hvx_vtcm_layout {
    // Byte offsets from vtcm_base for each region
    size_t off_act;           // vtcm_act (activation)
    size_t off_src0;          // vtcm_src0 (weight/Wk)
    size_t off_bias;          // vtcm_bias (bias / fused add only)
    size_t off_dst;           // vtcm_dst (output scratch)
    size_t off_act_raw;       // vtcm_act_raw (raw activation DMA staging)

    // Cached sizes
    size_t src0_bytes;
    size_t act_bytes;
    size_t bias_bytes;
    size_t dst_bytes;
    size_t act_raw_bytes;

    size_t total_bytes;
};

static inline void htp_mm_hmx_vtcm_layout_build(
    struct htp_mm_hmx_vtcm_layout * L,
    int kernel_type,
    int wtype,
    uint32_t k,
    size_t mc,
    size_t nc,
    uint32_t group_size,
    bool pipeline,
    uint32_t act_hvx,
    uint32_t aligned_tile_size,
    size_t bias_size
) {
    size_t off = 0;

    if (kernel_type == HTP_MM_KERNEL_HMX_BATCHED) {
        const size_t vec_dot_size     = k * sizeof(uint16_t);
        const size_t act_head_stride   = mc * k;
        const size_t weight_area_size  = hex_align_up(nc * vec_dot_size, HTP_MM_HMX_TILE_SIZE);
        const size_t activation_area_size = hex_align_up(group_size * act_head_stride * sizeof(uint16_t), HTP_MM_HMX_TILE_SIZE);
        const size_t output_area_size  = hex_align_up(group_size * mc * nc * sizeof(uint16_t), HTP_MM_HMX_TILE_SIZE);
        const size_t scratch_area_size = hex_align_up(nc * vec_dot_size, HTP_MM_HMX_TILE_SIZE);
        const size_t min_f32_size = hex_align_up(act_hvx * HTP_MM_DMA_ACT_MULTIPLIER * k * sizeof(float), 128);

        // Group A: Permanent activation tiles and scales
        size_t off_group_a = 0;
        VTCM_LAYOUT_ALLOC(off_group_a, off_act, activation_area_size);
        VTCM_LAYOUT_ALLOC(off_group_a, off_scales, HTP_MM_HMX_TILE_SIZE); // Padded to 2K for alignment and future persistent data
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_a, off_bias, hex_align_up(bias_size, HTP_MM_HMX_TILE_SIZE), bias_size > 0);

        // Group B: Compute-only buffers (starts at off_group_a)
        size_t off_group_b = off_group_a;
        VTCM_LAYOUT_ALLOC(off_group_b, off_weight[0], weight_area_size);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_weight[1], weight_area_size, false);
        VTCM_LAYOUT_ALLOC(off_group_b, off_dst[0], output_area_size);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_dst[1], output_area_size, false);
        VTCM_LAYOUT_ALLOC(off_group_b, off_scratch[0], scratch_area_size);
        VTCM_LAYOUT_ALLOC(off_group_b, off_scratch[1], scratch_area_size);

        const size_t group_b_size = off_group_b - off_group_a;

        // Group C: Activation prep temporary buffer (overlaps Group B, starting at off_group_a)
        const size_t max_f32_size = act_hvx * 64 * k * sizeof(float);
        const size_t act_f32_size = hex_align_up(hex_smin(max_f32_size, hex_smax(min_f32_size, group_b_size)), 128);
        size_t off_group_c = off_group_a;
        VTCM_LAYOUT_ALLOC(off_group_c, off_act_f32, act_f32_size);

        const size_t group_c_size = off_group_c - off_group_a;

        L->weight_area_bytes = weight_area_size;
        L->act_area_bytes    = activation_area_size;
        L->act_f32_bytes     = act_f32_size;
        L->output_area_bytes = output_area_size;
        L->scratch_bytes[0]  = scratch_area_size;
        L->scratch_bytes[1]  = scratch_area_size;
        L->act_head_stride   = act_head_stride;
        L->bias_bytes        = bias_size;

        off = off_group_a + hex_smax(group_b_size, group_c_size);
    } else {
        // HTP_MM_KERNEL_HMX_2D
        const bool is_quant = (wtype != HTP_TYPE_F16 && wtype != HTP_TYPE_F32 && wtype != HTP_TYPE_BF16);
        const size_t row_stride = htp_tensor_get_row_size(wtype, k);
        const size_t vec_dot_size = k * sizeof(uint16_t);
        const uint32_t n_weight_tiles = k / htp_tensor_get_tile_k(wtype);

        const size_t min_f32_size = hex_align_up(act_hvx * HTP_MM_DMA_ACT_MULTIPLIER * k * sizeof(float), 128);
        const size_t weight_area_size = is_quant
            ? hex_align_up((nc / 32) * n_weight_tiles * aligned_tile_size, HTP_MM_HMX_TILE_SIZE)
            : hex_align_up(nc * row_stride, HTP_MM_HMX_TILE_SIZE);
        const size_t act_area_size    = hex_align_up(mc * vec_dot_size, HTP_MM_HMX_TILE_SIZE);
        const size_t output_area_size = hex_align_up(mc * nc * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);

        const size_t scratch0_size = hex_align_up(nc * vec_dot_size, HTP_MM_HMX_TILE_SIZE);
        const size_t scratch1_size = pipeline ? scratch0_size : 0;

        // Group A:  Scales and activation tiles (must not overlap with Group B or C)
        size_t off_group_a = 0;
        VTCM_LAYOUT_ALLOC(off_group_a, off_scales, HTP_MM_HMX_TILE_SIZE); // Padded to 2K for alignment and future persistent data
        VTCM_LAYOUT_ALLOC(off_group_a, off_act, act_area_size);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_a, off_bias, hex_align_up(bias_size, HTP_MM_HMX_TILE_SIZE), bias_size > 0);

        // Group B: Compute-only buffers (starts at off_group_a)
        size_t off_group_b = off_group_a;
        VTCM_LAYOUT_ALLOC(off_group_b, off_weight[0], weight_area_size);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_weight[1], weight_area_size, pipeline);
        VTCM_LAYOUT_ALLOC(off_group_b, off_dst[0], output_area_size);
        VTCM_LAYOUT_ALLOC(off_group_b, off_scratch[0], scratch0_size);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_scratch[1], scratch0_size, pipeline);
        VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_dst[1], output_area_size, pipeline);

        const size_t group_b_size = off_group_b - off_group_a;

        // Group C: Activation prep temporary buffer (overlaps Group B, starting at off_group_a)
        const size_t max_f32_size = act_hvx * 64 * k * sizeof(float);
        const size_t act_f32_size = hex_align_up(hex_smin(max_f32_size, hex_smax(min_f32_size, group_b_size)), 128);
        size_t off_group_c = off_group_a;
        VTCM_LAYOUT_ALLOC(off_group_c, off_act_f32, act_f32_size);

        const size_t group_c_size = off_group_c - off_group_a;

        L->weight_area_bytes = weight_area_size;
        L->act_area_bytes    = act_area_size;
        L->act_f32_bytes     = act_f32_size;
        L->output_area_bytes = output_area_size;
        L->scratch_bytes[0]  = scratch0_size;
        L->scratch_bytes[1]  = scratch1_size;
        L->act_head_stride   = 0;
        L->bias_bytes        = bias_size;

        off = off_group_a + hex_smax(group_b_size, group_c_size);
    }

    L->total_bytes = off;
}

static inline void htp_mm_hvx_vtcm_layout_build(
    struct htp_mm_hvx_vtcm_layout * L,
    int kernel_type,
    int wtype,
    uint32_t ne10,       // k
    uint32_t act_nrows,  // m_total
    uint32_t n_hvx,
    size_t dst_row_size,
    size_t src0_row_size,
    size_t act_row_size,
    size_t bias_row_size,
    uint32_t n_prefetch,
    bool is_matmul_id,
    bool is_fused_nx
) {
    (void)act_row_size;
    size_t src0_sz    = 0;
    size_t act_sz     = 0;
    size_t bias_sz    = bias_row_size > 0 ? htp_mm_round_up(bias_row_size, 128) : 0;
    size_t dst_sz     = 0;
    size_t act_raw_sz = 0;

    if (is_fused_nx) {
        uint32_t aligned_tile_size = htp_tensor_get_tile_padded_size(wtype);
        uint32_t n_k_tiles = (ne10 + htp_tensor_get_tile_k(wtype) - 1) / htp_tensor_get_tile_k(wtype);
        uint32_t tile_row_size = n_k_tiles * aligned_tile_size;
        size_t weight_sz_per_hvx = hex_round_up(n_prefetch * tile_row_size, 128);

        size_t tiled_act_row_size = htp_mm_tiled_act_row_size(wtype, ne10);
        size_t q_act_sz = hex_round_up(tiled_act_row_size * act_nrows, 128);
        size_t raw_row_size = htp_mm_act_raw_row_size(ne10);

        src0_sz    = weight_sz_per_hvx * n_hvx; // shared single-weight prefetch buffer
        act_sz     = q_act_sz;                         // quantized activation buffer
        bias_sz    = 0;
        dst_sz     = 0;
        act_raw_sz = hex_round_up(raw_row_size * act_nrows, 128);
    } else if (is_matmul_id) {
        const size_t act_row_size_tiled = htp_mm_tiled_act_row_size(wtype, ne10);
        const uint32_t aligned_tile_size = htp_tensor_get_tile_padded_size(wtype);
        const uint32_t n_k_tiles         = (ne10 + htp_tensor_get_tile_k(wtype) - 1) / htp_tensor_get_tile_k(wtype);
        const uint32_t tile_row_size     = n_k_tiles * aligned_tile_size;
        size_t src0_sz_per_hvx           = htp_mm_round_up(n_prefetch * tile_row_size, 256);

        act_sz = htp_mm_round_up(act_row_size_tiled * act_nrows, 256);

        size_t raw_row_size = htp_mm_act_raw_row_size(ne10);

        src0_sz    = src0_sz_per_hvx * n_hvx;
        dst_sz     = 0;
        bias_sz    = 0;
        act_raw_sz = hex_round_up(raw_row_size * act_nrows, 128);
    } else {
        const size_t src0_row_size_padded = htp_mm_round_up(src0_row_size, 128);
        const size_t dst_nrows = (act_nrows > 1) ? 0 : 1;

        switch (kernel_type) {
            case HTP_MM_KERNEL_HVX_F16_F16_VTCM: {
                size_t f16_act_row_size = htp_mm_round_up(ne10 * 2, 128);
                act_sz     = htp_mm_round_up(f16_act_row_size * act_nrows, 256);
                src0_sz    = htp_mm_round_up(n_prefetch * src0_row_size_padded, 256) * n_hvx;
                dst_sz     = dst_nrows > 0 ? htp_mm_round_up(dst_row_size, 128) * n_hvx : 0;
                act_raw_sz = hex_round_up(hex_round_up(ne10 * sizeof(float), 128) * act_nrows, 128);
                break;
            }
            case HTP_MM_KERNEL_HVX_F32_F32_VTCM:
            case HTP_MM_KERNEL_HVX_BF16_F32_VTCM: {
                size_t f32_act_row_size = htp_mm_round_up(ne10 * 4, 128);
                act_sz     = htp_mm_round_up(f32_act_row_size * act_nrows, 256);
                src0_sz    = htp_mm_round_up(n_prefetch * src0_row_size_padded, 256) * n_hvx;
                dst_sz     = dst_nrows > 0 ? htp_mm_round_up(dst_row_size, 128) * n_hvx : 0;
                act_raw_sz = 0;
                break;
            }
            case HTP_MM_KERNEL_HVX_QUANT_BLOCK:
            case HTP_MM_KERNEL_HVX_QUANT_ROW: {
                size_t q_act_row_size = htp_mm_tiled_act_row_size(wtype, ne10);
                uint32_t aligned_tile_size = htp_tensor_get_tile_padded_size(wtype);
                uint32_t n_weight_tiles = (ne10 + htp_tensor_get_tile_k(wtype) - 1) / htp_tensor_get_tile_k(wtype);
                uint32_t tile_row_size = n_weight_tiles * aligned_tile_size;
                size_t tiled_vtcm_size = htp_mm_round_up(n_prefetch * tile_row_size, 256);

                src0_sz = tiled_vtcm_size * n_hvx;
                act_sz  = htp_mm_round_up(q_act_row_size * act_nrows, 256);

                size_t dst_slice_per_hvx = (dst_nrows > 0 && act_nrows == 1) ? htp_mm_round_up((dst_row_size + n_hvx - 1) / n_hvx, 128) : 0;
                dst_sz = dst_slice_per_hvx * n_hvx;
                size_t raw_row_size = htp_mm_act_raw_row_size(ne10);
                act_raw_sz = hex_round_up(raw_row_size * act_nrows, 128);
                break;
            }
            default:
                break;
        }
    }

    // Group A: Persistent buffers across chunk compute
    size_t off_group_a = 0;
    VTCM_LAYOUT_ALLOC(off_group_a, off_act, act_sz);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_a, off_bias, bias_sz, bias_sz > 0);

    // Group B: Compute-only buffers (starts at off_group_a)
    size_t off_group_b = off_group_a;
    VTCM_LAYOUT_ALLOC(off_group_b, off_src0, src0_sz);
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_b, off_dst, dst_sz, dst_sz > 0);
    const size_t group_b_size = off_group_b - off_group_a;

    // Group C: Raw activation staging buffer (overlaps Group B, starts at off_group_a)
    size_t off_group_c = off_group_a;
    VTCM_LAYOUT_ALLOC_OPTIONAL(off_group_c, off_act_raw, act_raw_sz, act_raw_sz > 0);
    const size_t group_c_size = off_group_c - off_group_a;

    L->src0_bytes    = src0_sz;
    L->act_bytes     = act_sz;
    L->bias_bytes    = bias_sz;
    L->dst_bytes     = dst_sz;
    L->act_raw_bytes = act_raw_sz;
    L->total_bytes   = off_group_a + hex_smax(group_b_size, group_c_size);
}

static inline bool htp_mm_hvx_solve_vtcm_params(
    int kernel_type,
    int wtype,
    uint32_t ne10,
    uint32_t act_nrows,
    uint32_t n_hvx,
    size_t dst_row_size,
    size_t src0_row_size,
    size_t act_row_size,
    size_t bias_row_size,
    uint32_t n_prefetch,
    size_t vtcm_budget,
    struct htp_mm_hvx_vtcm_layout * L_out,
    uint32_t * m_chunk_out
) {
    struct htp_mm_hvx_vtcm_layout L;
    htp_mm_hvx_vtcm_layout_build(
        &L, kernel_type, wtype, ne10, act_nrows, n_hvx,
        dst_row_size, src0_row_size, act_row_size, bias_row_size, n_prefetch, false, false
    );

    if (L.total_bytes <= vtcm_budget) {
        *L_out = L;
        *m_chunk_out = act_nrows;
        return true;
    }

    const size_t fixed_bytes = L.src0_bytes + L.bias_bytes + L.dst_bytes;
    if (vtcm_budget <= fixed_bytes) {
        return false;
    }

    const size_t avail_act = vtcm_budget - fixed_bytes;
    size_t row_size = 0;
    if (kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW || kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK) {
        row_size = htp_mm_tiled_act_row_size(wtype, ne10);
    } else if (kernel_type == HTP_MM_KERNEL_HVX_F16_F16_VTCM) {
        row_size = hex_round_up(ne10 * 2, 128);
    } else {
        row_size = hex_round_up(ne10 * 4, 128);
    }
    if (row_size == 0) {
        return false;
    }

    size_t eff_row_size = row_size;
    if (kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW || kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK) {
        eff_row_size += htp_mm_act_raw_row_size(ne10);
    }

    uint32_t m_chunk = (uint32_t) (avail_act / eff_row_size);
    if (m_chunk > 1) {
        m_chunk &= ~1U;
    }
    if (m_chunk > act_nrows) {
        m_chunk = act_nrows;
    }
    if (m_chunk < 1) {
        return false;
    }

    htp_mm_hvx_vtcm_layout_build(
        &L, kernel_type, wtype, ne10, m_chunk, n_hvx,
        dst_row_size, src0_row_size, act_row_size, bias_row_size, n_prefetch, false, false
    );

    while (m_chunk > 2 && L.total_bytes > vtcm_budget) {
        m_chunk -= 2;
        htp_mm_hvx_vtcm_layout_build(
            &L, kernel_type, wtype, ne10, m_chunk, n_hvx,
            dst_row_size, src0_row_size, act_row_size, bias_row_size, n_prefetch, false, false
        );
    }

    if (L.total_bytes <= vtcm_budget) {
        *L_out = L;
        *m_chunk_out = m_chunk;
        return true;
    }

    return false;
}

static inline size_t htp_mm_hmx_get_2d_vtcm_size(
    int wtype, uint32_t k, size_t mc, size_t nc, bool pipeline, uint32_t act_hvx, uint32_t aligned_tile_size, size_t bias_size
) {
    struct htp_mm_hmx_vtcm_layout L;
    htp_mm_hmx_vtcm_layout_build(&L, HTP_MM_KERNEL_HMX_2D, wtype, k, mc, nc, 1, pipeline, act_hvx, aligned_tile_size, bias_size);
    return L.total_bytes;
}

static inline size_t htp_mm_hmx_get_batched_vtcm_size(
    int wtype, uint32_t k, size_t mc, size_t nc, uint32_t group_size, bool pipeline, uint32_t act_hvx, size_t bias_size) {
    (void)pipeline;
    struct htp_mm_hmx_vtcm_layout L;
    htp_mm_hmx_vtcm_layout_build(&L, HTP_MM_KERNEL_HMX_BATCHED, wtype, k, mc, nc, group_size, false, act_hvx, 0, bias_size);
    return L.total_bytes;
}

static inline bool htp_mm_hmx_solve_batched_params(
    int wtype,
    uint32_t k,
    uint32_t ne01_padded,
    uint32_t ne11,
    uint32_t group_size,
    int n_hvx,
    bool pipeline,
    size_t bias_size,
    size_t vtcm_budget,
    size_t * m_chunk_out,
    size_t * n_chunk_out,
    int * act_hvx_out,
    size_t * vtcm_size_out
) {
    size_t best_mblocks = SIZE_MAX;
    int best_act_hvx = 0;
    size_t best_m_chunk = 0;
    size_t best_n_chunk = 0;
    size_t best_vtcm_size = 0;

    int act_hvx = n_hvx;
    while (act_hvx >= 1) {
        size_t group_overhead = htp_mm_hmx_get_batched_overhead() + (bias_size > 0 ? hex_align_up(bias_size, HTP_MM_HMX_TILE_SIZE) : 0);
        size_t group_size_per_n, group_size_per_m, group_size_per_mn;
        htp_mm_hmx_get_batched_chunk_costs(k, group_size, &group_size_per_n, &group_size_per_m, &group_size_per_mn);

        size_t m_chunk_candidate = 0;
        size_t n_chunk_candidate = 0;
        size_t vtcm_size_candidate = 0;

        if (htp_mm_hmx_compute_chunks(vtcm_budget, group_overhead, group_size_per_n, group_size_per_m, group_size_per_mn, hex_align_up(ne11, 32), ne01_padded,
                               (size_t) ne01_padded * HTP_MM_HMX_COST_W_DEQUANT, (size_t) ne11 * HTP_MM_HMX_COST_A_CONVERT,
                                &m_chunk_candidate, &n_chunk_candidate, &vtcm_size_candidate) == 0) {
            size_t exact_size = htp_mm_hmx_get_batched_vtcm_size(wtype, k, m_chunk_candidate, n_chunk_candidate, group_size, pipeline, act_hvx, bias_size);
            if (exact_size <= vtcm_budget) {
                size_t mblocks = ((size_t) ne11 + m_chunk_candidate - 1) / m_chunk_candidate;
                if (mblocks < best_mblocks || (mblocks == best_mblocks && act_hvx > best_act_hvx)) {
                    best_mblocks = mblocks;
                    best_act_hvx = act_hvx;
                    best_m_chunk = m_chunk_candidate;
                    best_n_chunk = n_chunk_candidate;
                    best_vtcm_size = exact_size;
                }
            }
        }
        if (act_hvx == 1) {
            act_hvx = 0;
        } else {
            act_hvx /= 2;
        }
    }

    if (best_act_hvx > 0) {
        *m_chunk_out = best_m_chunk;
        *n_chunk_out = best_n_chunk;
        *vtcm_size_out = best_vtcm_size;
        *act_hvx_out = best_act_hvx;
        return true;
    }
    return false;
}

static inline bool htp_mm_hmx_solve_2d_params(
    int wtype,
    uint32_t k,
    uint32_t m_id_rows,
    uint32_t ne01_padded,
    uint32_t ne11_padded,
    uint32_t m_for_cost,
    int n_hvx,
    bool pipeline,
    bool is_matmul_id,
    uint32_t aligned_tile_size,
    size_t bias_size,
    size_t vtcm_budget,
    size_t * m_chunk_out,
    size_t * n_chunk_out,
    int * act_hvx_out,
    size_t * vtcm_size_out
) {
    size_t best_mblocks = SIZE_MAX;
    int best_act_hvx = 0;
    size_t best_m_chunk = 0;
    size_t best_n_chunk = 0;
    size_t best_vtcm_size = 0;

    const int m_for_chunks = is_matmul_id ? hex_align_up(m_id_rows, 32) : ne11_padded;

    int act_hvx = n_hvx;
    while (act_hvx >= 1) {
        size_t simple_2d_overhead = htp_mm_hmx_get_2d_overhead(pipeline, is_matmul_id) + (bias_size > 0 ? hex_align_up(bias_size, HTP_MM_HMX_TILE_SIZE) : 0);
        size_t simple_2d_size_per_n, simple_2d_size_per_m, simple_2d_size_per_mn;
        htp_mm_hmx_get_2d_chunk_costs(wtype, k, pipeline, aligned_tile_size, &simple_2d_size_per_n, &simple_2d_size_per_m, &simple_2d_size_per_mn);

        size_t m_chunk_candidate = 0;
        size_t n_chunk_candidate = 0;
        size_t vtcm_size_candidate = 0;

        if (htp_mm_hmx_compute_chunks(vtcm_budget, simple_2d_overhead, simple_2d_size_per_n, simple_2d_size_per_m, simple_2d_size_per_mn, m_for_chunks, ne01_padded,
                               (size_t) ne01_padded * HTP_MM_HMX_COST_W_DEQUANT, (size_t) m_for_cost * HTP_MM_HMX_COST_A_CONVERT,
                               &m_chunk_candidate, &n_chunk_candidate, &vtcm_size_candidate) == 0) {
            size_t exact_size = htp_mm_hmx_get_2d_vtcm_size(wtype, k, m_chunk_candidate, n_chunk_candidate, pipeline, is_matmul_id ? 0 : act_hvx, aligned_tile_size, bias_size);
            if (exact_size <= vtcm_budget) {
                size_t mblocks = ((size_t) m_for_cost + m_chunk_candidate - 1) / m_chunk_candidate;
                if (mblocks < best_mblocks || (mblocks == best_mblocks && act_hvx > best_act_hvx)) {
                    best_mblocks = mblocks;
                    best_act_hvx = act_hvx;
                    best_m_chunk = m_chunk_candidate;
                    best_n_chunk = n_chunk_candidate;
                    best_vtcm_size = exact_size;
                }
            }
        }
        if (act_hvx == 1) {
            act_hvx = 0;
        } else {
            act_hvx /= 2;
        }
    }

    if (best_act_hvx > 0) {
        *m_chunk_out = best_m_chunk;
        *n_chunk_out = best_n_chunk;
        *vtcm_size_out = best_vtcm_size;
        *act_hvx_out = best_act_hvx;
        return true;
    }
    return false;
}

// Shared VTCM layout for fused HMX Shared Expert / Dense FFN:
//   HTP_MM_VARIANT_FFN_SWIGLU       : down_w @ swiglu(gate_w @ cur, up_w @ cur)
//   HTP_MM_VARIANT_FFN_SWIGLU_SGATE : same + shared_gate = sigmoid(gate_inp_w @ cur)
// Single m_chunk pass (M <= 32): Phase 1 (gate+up) and Phase 2 (down) share [off_work .. total_bytes).
struct htp_mm_hmx_ffn_vtcm_layout {
    size_t off_scales;
    size_t off_act_down;
    size_t off_sgate_w;
    size_t off_sgate_act;
    size_t off_work;
    size_t sgate_w_bytes;
    size_t sgate_act_bytes;
    size_t act_down_bytes;
    struct htp_mm_hmx_vtcm_layout L_up;
    struct htp_mm_hmx_vtcm_layout L_dn;
    size_t total_bytes;
};

static inline void htp_mm_hmx_ffn_vtcm_layout_build(
        struct htp_mm_hmx_ffn_vtcm_layout * F,
        int wtype_up, uint32_t k_up, uint32_t n_ff, uint32_t n_chunk_up,
        bool pipeline_up, uint32_t act_hvx_up, uint32_t aligned_tile_size_up,
        int wtype_dn, uint32_t n_chunk_dn, bool pipeline_dn, uint32_t aligned_tile_size_dn,
        uint32_t m_rows, bool has_sgate) {
    memset(F, 0, sizeof(*F));
    const size_t m_chunk = HTP_MM_HMX_TILE_N_ROWS;
    size_t off = 0;

    F->off_scales = off;
    off += HTP_MM_HMX_TILE_SIZE; // 2 KiB

    F->act_down_bytes = hex_align_up(m_chunk * (size_t) n_ff * sizeof(uint16_t), 128);
    F->off_act_down   = off;
    off += F->act_down_bytes;

    if (has_sgate) {
        F->sgate_w_bytes   = hex_align_up((size_t) k_up * sizeof(float), 128);
        F->off_sgate_w     = off;
        off += F->sgate_w_bytes;

        F->sgate_act_bytes = hex_align_up((size_t) m_rows * (size_t) k_up * sizeof(float), 128);
        F->off_sgate_act   = off;
        off += F->sgate_act_bytes;
    }

    F->off_work = hex_align_up(off, HTP_MM_HMX_TILE_SIZE);

    htp_mm_hmx_vtcm_layout_build(&F->L_up, HTP_MM_KERNEL_HMX_2D, wtype_up, k_up, m_chunk, n_chunk_up,
                                 1, pipeline_up, act_hvx_up, aligned_tile_size_up, 0);
    htp_mm_hmx_vtcm_layout_build(&F->L_dn, HTP_MM_KERNEL_HMX_2D, wtype_dn, n_ff, m_chunk, n_chunk_dn,
                                 1, pipeline_dn, 0, aligned_tile_size_dn, 0);

    const size_t work_bytes = (F->L_up.total_bytes > F->L_dn.total_bytes) ? F->L_up.total_bytes : F->L_dn.total_bytes;
    F->total_bytes = F->off_work + work_bytes;
}

// Single-pass VTCM layout for fused HMX MUL_MAT(hc_up: [256, 8192]) + DSV4_HC_PRE (M <= 32).
// Double-buffers FP16 dequantized weights per chunk (chunk_cols in {2048, 1024}) so peak VTCM
// drops from ~5.5 MiB to 2.0-3.6 MiB (fits 4 MiB v73/v75/v79 VTCM across M=1..32).
// act_f32 (<= 32 KiB) and dst (<= 256 KiB) safely alias weights[0] (>= 512 KiB) in disjoint phases.
struct htp_mm_hc_pre_hmx_sp_layout {
    size_t off_scales;
    size_t off_weights;       // 2 * chunk_cols * 256 * sizeof(fp16)
    size_t off_act_f16;       // 32 * 256 * sizeof(fp16) = 16 KiB
    size_t off_out;           // 32 * 8192 * sizeof(fp16) = 512 KiB
    size_t off_raw[2];        // 2 * (chunk_cols/32) * n_weight_tiles * aligned_tile_size
    size_t off_hc_x;          // m * 4 * 2048 * sizeof(float)
    size_t chunk_w_elms;      // chunk_cols * 256
    size_t raw_buf_bytes;
    size_t hc_x_bytes;
    size_t total_bytes;
};

static inline void htp_mm_hc_pre_hmx_sp_layout_build(
        struct htp_mm_hc_pre_hmx_sp_layout * L,
        uint32_t m,
        uint32_t chunk_cols,
        uint32_t n_weight_tiles,
        uint32_t aligned_tile_size) {
    memset(L, 0, sizeof(*L));
    const size_t chunk_w_elms  = (size_t) chunk_cols * 256u;
    const size_t weights_bytes = 2u * chunk_w_elms * sizeof(uint16_t);
    const size_t act_f16_bytes = hex_round_up((size_t) HTP_MM_HMX_TILE_N_ROWS * 256u * sizeof(uint16_t), 128);
    const size_t out_bytes     = hex_round_up((size_t) HTP_MM_HMX_TILE_N_ROWS * 8192u * sizeof(uint16_t), 128);
    const size_t chunk_height  = (size_t) (chunk_cols / 32u) * (size_t) n_weight_tiles;
    const size_t raw_buf_bytes = hex_round_up(chunk_height * (size_t) aligned_tile_size, 128);
    const size_t hc_x_bytes    = hex_round_up((size_t) m * 4u * 2048u * sizeof(float), 128);

    size_t off = 0;
    L->off_scales  = off; off += hex_round_up(HTP_MM_HMX_TILE_SIZE, HTP_MM_HMX_TILE_SIZE);
    L->off_weights = off; off += hex_round_up(weights_bytes, HTP_MM_HMX_TILE_SIZE);
    L->off_act_f16 = off; off += hex_round_up(act_f16_bytes, HTP_MM_HMX_TILE_SIZE);
    L->off_out     = off; off += hex_round_up(out_bytes, HTP_MM_HMX_TILE_SIZE);
    L->off_raw[0]  = off; off += raw_buf_bytes;
    L->off_raw[1]  = off; off += raw_buf_bytes;
    L->off_hc_x    = off; off += hc_x_bytes;

    L->chunk_w_elms  = chunk_w_elms;
    L->raw_buf_bytes = raw_buf_bytes;
    L->hc_x_bytes    = hc_x_bytes;
    L->total_bytes   = off;
}

// VTCM layout for fused HVX MUL_MAT(hc_up: [256, 8192]) + DSV4_HC_PRE (M = 1..4).
struct htp_mm_hc_pre_hvx_layout {
    size_t off_act;           // quantized act [256, M]
    size_t off_src0;          // per-HVX weight tile ring (n_prefetch * tile_row_size)
    size_t off_hc_x;          // per-HVX double-buffered 4-stream hc_x block (2 * 4 * M * 128B)
    size_t off_dst;           // per-HVX double-buffered dst block (2 * M * 128B)
    size_t off_act_raw;       // raw F32 act staging (overlaps Group B)
    size_t src0_per_hvx;
    size_t hc_x_slot_bytes;
    size_t dst_slot_bytes;
    size_t total_bytes;
};

static inline void htp_mm_hc_pre_hvx_layout_build(
        struct htp_mm_hc_pre_hvx_layout * L,
        int wtype,
        uint32_t m,
        uint32_t n_hvx,
        uint32_t n_prefetch) {
    memset(L, 0, sizeof(*L));
    const size_t   q_act_row         = htp_mm_tiled_act_row_size(wtype, 256u);
    const size_t   act_bytes         = htp_mm_round_up(q_act_row * (size_t) m, 256u);
    const uint32_t aligned_tile_size = htp_tensor_get_tile_padded_size(wtype);
    const uint32_t tile_k            = htp_tensor_get_tile_k(wtype);
    const uint32_t n_weight_tiles    = (256u + tile_k - 1u) / tile_k;
    const size_t   tile_row_size     = (size_t) n_weight_tiles * (size_t) aligned_tile_size;
    const size_t   src0_per_hvx      = htp_mm_round_up((size_t) n_prefetch * tile_row_size, 256u);
    const size_t   src0_bytes        = src0_per_hvx * (size_t) n_hvx;
    const size_t   hc_x_slot_bytes   = hex_round_up((size_t) m * 4u * 128u, 128u);
    const size_t   hc_x_bytes        = 2u * hc_x_slot_bytes * (size_t) n_hvx;
    const size_t   dst_slot_bytes    = hex_round_up((size_t) m * 128u, 128u);
    const size_t   dst_bytes         = 2u * dst_slot_bytes * (size_t) n_hvx;
    const size_t   act_raw_bytes     = hex_round_up(htp_mm_act_raw_row_size(256u) * (size_t) m, 128u);

    size_t off_a = 0;
    L->off_act = off_a; off_a += act_bytes;

    size_t off_b = off_a;
    L->off_src0 = off_b; off_b += src0_bytes;
    L->off_hc_x = off_b; off_b += hc_x_bytes;
    L->off_dst  = off_b; off_b += dst_bytes;
    const size_t group_b = off_b - off_a;

    size_t off_c = off_a;
    L->off_act_raw = off_c; off_c += act_raw_bytes;
    const size_t group_c = off_c - off_a;

    L->src0_per_hvx    = src0_per_hvx;
    L->hc_x_slot_bytes = hc_x_slot_bytes;
    L->dst_slot_bytes  = dst_slot_bytes;
    L->total_bytes     = off_a + hex_smax(group_b, group_c);
}

#ifdef __cplusplus
}
#endif

#endif // HTP_MATMUL_OPS_H
