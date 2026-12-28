"""
Fused CUDA C++ (NVRTC via CuPy) GPU Kernels for Zero-Inference-Tax PTQ Calibration:
  1. quantize_blocks_weighted_cuda : Fused 3-seed + 3-iter Lloyd-Max + UE5M3/FP16 scale search
  2. gptq_quantize_batch_cuda      : Fused per-block weighted Lloyd-Max + 3-scale inner GPTQ loop
  3. exact_cd_polish_cuda          : Fused multi-sweep Exact Full-Hessian Discrete CD (Phase 1 + Phase 2)

Zero external nvcc dependency (compiled via CuPy NVRTC and cached automatically on disk).
Executes on PyTorch's current CUDA stream and falls back cleanly if unavailable.
"""
from __future__ import annotations

import os

try:
    import torch
except ImportError:  # pragma: no cover - CPU-only environments without PyTorch
    torch = None  # type: ignore[assignment]

_no_grad = torch.no_grad() if torch is not None else (lambda fn: fn)


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required to run CUDA PTQ kernels")

_CUPY_AVAILABLE = False
_cp = None
try:
    import cupy as _cp  # type: ignore
    _CUPY_AVAILABLE = True
except Exception:
    _CUPY_AVAILABLE = False

_KERNEL_CACHE = {}

_COMMON_DEVICE_HDR = r"""
#include <cuda_fp16.h>

__device__ __forceinline__ int fp32_to_ue5m3_dev(float d) {
    if (!(d > 0.0f)) return 0;
    __half hh = __float2half_rn(d);
    unsigned short h = __half_as_ushort(hh);
    if (d >= 61440.0f || h >= 0x7B80) return 0xF7;
    int q = ((int)h + 0x3F + (((int)h >> 7) & 1)) >> 7;
    if (q < 0) q = 0;
    if (q > 0xF7) q = 0xF7;
    return q;
}

template <int K>
__device__ __forceinline__ int bucketize_dev(float v, const float* __restrict__ mids) {
    int idx = 0;
    #pragma unroll
    for (int i = 0; i < K - 1; ++i) {
        idx += (v >= mids[i]) ? 1 : 0;
    }
    return idx;
}

template <int G, int K, int UE5M3>
__device__ __forceinline__ void quantize_block_core(
    const float xv[G],
    const float wv[G],
    const float* __restrict__ lv,
    const float* __restrict__ mids,
    const float* __restrict__ ue5m3_lut,
    float rms_div,
    float rms_div_080,
    float max_abs_lv,
    int& out_q_raw,
    float& out_d,
    unsigned char out_idx[G],
    float out_val[G]
) {
    float amax = 0.0f;
    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < G; ++i) {
        float ax = fabsf(xv[i]);
        if (ax > amax) amax = ax;
        sum_sq += xv[i] * xv[i];
    }
    float rms = sqrtf(sum_sq / (float)G + 1e-30f);

    float seeds[3];
    seeds[0] = rms / rms_div;
    seeds[1] = rms / rms_div_080;
    seeds[2] = amax / max_abs_lv;

    float best_d_seed = 0.0f;
    float best_err_seed = 3.402823466e+38f;
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        float sd = seeds[s];
        float inv_s = (sd > 1e-15f) ? (1.0f / fmaxf(sd, 1e-15f)) : 1.0f;
        float num = 0.0f;
        float den = 0.0f;
        unsigned char tmp_idx[G];
        #pragma unroll
        for (int i = 0; i < G; ++i) {
            int ii = bucketize_dev<K>(xv[i] * inv_s, mids);
            tmp_idx[i] = (unsigned char)ii;
            float c = lv[ii];
            num += (wv[i] * xv[i]) * c;
            den += (wv[i] * c) * c;
        }
        float ds = (den > 1e-15f) ? fmaxf(num / fmaxf(den, 1e-15f), 0.0f) : 0.0f;
        float err = 0.0f;
        #pragma unroll
        for (int i = 0; i < G; ++i) {
            float diff = xv[i] - ds * lv[tmp_idx[i]];
            err += wv[i] * (diff * diff);
        }
        if (s == 0 || err < best_err_seed) {
            best_err_seed = err;
            best_d_seed = ds;
        }
    }

    float d = best_d_seed;
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        float inv_d = (d > 1e-15f) ? (1.0f / fmaxf(d, 1e-15f)) : 0.0f;
        float num = 0.0f;
        float den = 0.0f;
        #pragma unroll
        for (int i = 0; i < G; ++i) {
            int ii = bucketize_dev<K>(xv[i] * inv_d, mids);
            float c = lv[ii];
            num += (wv[i] * xv[i]) * c;
            den += (wv[i] * c) * c;
        }
        float d_new = (den > 1e-15f) ? fmaxf(num / fmaxf(den, 1e-15f), 0.0f) : 0.0f;
        if (d > 1e-15f) d = d_new;
    }

    bool zero_mask = (amax <= 1e-15f);

    if (UE5M3) {
        int q_center = fp32_to_ue5m3_dev(d);
        int q_cands[6];
        q_cands[0] = 0;
        #pragma unroll
        for (int c = 0; c < 5; ++c) {
            int qc = q_center + (c - 2);
            if (qc < 1) qc = 1;
            if (qc > 0xF7) qc = 0xF7;
            q_cands[c + 1] = qc;
        }

        float best_err = 3.402823466e+38f;
        int best_q = 0;
        #pragma unroll
        for (int c = 0; c < 6; ++c) {
            int qc = q_cands[c];
            float dc = ue5m3_lut[qc];
            float inv_c = (dc > 0.0f) ? (1.0f / fmaxf(dc, 1e-30f)) : 0.0f;
            float err = 0.0f;
            #pragma unroll
            for (int i = 0; i < G; ++i) {
                float qv = 0.0f;
                if (qc != 0) {
                    int ii = bucketize_dev<K>(xv[i] * inv_c, mids);
                    qv = dc * lv[ii];
                }
                float diff = xv[i] - qv;
                err += wv[i] * (diff * diff);
            }
            if (c == 0 || err < best_err) {
                best_err = err;
                best_q = qc;
            }
        }
        if (zero_mask) best_q = 0;
        float best_d = ue5m3_lut[best_q];
        float inv_best = (best_d > 0.0f) ? (1.0f / fmaxf(best_d, 1e-30f)) : 0.0f;
        out_q_raw = best_q;
        out_d = best_d;
        #pragma unroll
        for (int i = 0; i < G; ++i) {
            if (best_q == 0) {
                out_idx[i] = 0;
                out_val[i] = 0.0f;
            } else {
                int ii = bucketize_dev<K>(xv[i] * inv_best, mids);
                out_idx[i] = (unsigned char)ii;
                out_val[i] = best_d * lv[ii];
            }
        }
    } else {
        const float mults[3] = {0.97f, 1.0f, 1.03f};
        float best_err = 3.402823466e+38f;
        unsigned short best_h = 0;
        float best_d = 0.0f;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            float dm = d * mults[c];
            if (dm < 0.0f) dm = 0.0f;
            if (dm > 65504.0f) dm = 65504.0f;
            __half hh = __float2half_rn(dm);
            float dc = __half2float(hh);
            float inv_c = (dc > 0.0f) ? (1.0f / fmaxf(dc, 1e-30f)) : 0.0f;
            float err = 0.0f;
            #pragma unroll
            for (int i = 0; i < G; ++i) {
                float qv = 0.0f;
                if (dc != 0.0f) {
                    int ii = bucketize_dev<K>(xv[i] * inv_c, mids);
                    qv = dc * lv[ii];
                }
                float diff = xv[i] - qv;
                err = fmaf(wv[i], diff * diff, err);
            }
            if (c == 0 || err < best_err) {
                best_err = err;
                best_h = __half_as_ushort(hh);
                best_d = dc;
            }
        }
        if (zero_mask) {
            best_h = 0;
            best_d = 0.0f;
        }
        float inv_best = (best_d > 0.0f) ? (1.0f / fmaxf(best_d, 1e-30f)) : 0.0f;
        out_q_raw = (int)best_h;
        out_d = best_d;
        #pragma unroll
        for (int i = 0; i < G; ++i) {
            if (zero_mask || best_d == 0.0f) {
                out_idx[i] = 0;
                out_val[i] = 0.0f;
            } else {
                int ii = bucketize_dev<K>(xv[i] * inv_best, mids);
                out_idx[i] = (unsigned char)ii;
                out_val[i] = best_d * lv[ii];
            }
        }
    }
}
"""


def _build_quantize_blocks_src(G: int, K: int, UE5M3: int) -> str:
    q_type = "unsigned char" if UE5M3 else "unsigned short"
    return (
        _COMMON_DEVICE_HDR
        + f"""
extern "C" __global__ void quantize_blocks_weighted_k(
    const float* __restrict__ x,
    const float* __restrict__ qw,
    const float* __restrict__ lv,
    const float* __restrict__ mids,
    const float* __restrict__ ue5m3_lut,
    {q_type}* __restrict__ best_q,
    float* __restrict__ best_d,
    unsigned char* __restrict__ best_idx,
    float* __restrict__ best_val,
    int B,
    int N_out,
    int nb,
    int qw_per_row,
    float rms_div,
    float rms_div_080,
    float max_abs_lv
) {{
    __shared__ float s_lv[{K}];
    __shared__ float s_mids[{K - 1}];
    __shared__ float s_lut[248];
    int tid = threadIdx.x;
    if (tid < {K}) s_lv[tid] = lv[tid];
    if (tid < {K - 1}) s_mids[tid] = mids[tid];
    if (tid < 248) s_lut[tid] = ue5m3_lut[tid];
    __syncthreads();

    long long total = (long long)B * N_out * nb;
    long long idx_blk = (long long)blockIdx.x * blockDim.x + tid;
    if (idx_blk >= total) return;

    long long x_off = idx_blk * {G};
    long long qw_off;
    if (qw_per_row) {{
        qw_off = x_off;
    }} else {{
        int b_i = (int)(idx_blk % nb);
        int b = (int)(idx_blk / ((long long)N_out * nb));
        qw_off = ((long long)b * nb + b_i) * {G};
    }}

    float xv[{G}];
    float wv[{G}];
    #pragma unroll
    for (int i = 0; i < {G}; ++i) {{
        xv[i] = x[x_off + i];
        wv[i] = qw[qw_off + i];
    }}

    int q_raw;
    float d_out;
    unsigned char idx_out[{G}];
    float val_out[{G}];
    quantize_block_core<{G}, {K}, {UE5M3}>(
        xv, wv, s_lv, s_mids, s_lut, rms_div, rms_div_080, max_abs_lv,
        q_raw, d_out, idx_out, val_out
    );

    best_q[idx_blk] = ({q_type})q_raw;
    best_d[idx_blk] = d_out;
    #pragma unroll
    for (int i = 0; i < {G}; ++i) {{
        best_idx[x_off + i] = idx_out[i];
        best_val[x_off + i] = val_out[i];
    }}
}}
"""
    )


def _build_gptq_block_src(G: int, K: int, UE5M3: int) -> str:
    q_type = "unsigned char" if UE5M3 else "unsigned short"
    return (
        _COMMON_DEVICE_HDR
        + f"""
extern "C" __global__ void gptq_block_quantize_k(
    const float* __restrict__ W,
    const float* __restrict__ U,
    const float* __restrict__ lv,
    const float* __restrict__ mids,
    const float* __restrict__ ue5m3_lut,
    {q_type}* __restrict__ d_all,
    unsigned char* __restrict__ idx_all,
    float* __restrict__ Q_all,
    float* __restrict__ E_best,
    int B,
    int N_out,
    int N_in,
    int nb,
    int b_idx,
    float rms_div,
    float rms_div_080,
    float max_abs_lv
) {{
    __shared__ float s_lv[{K}];
    __shared__ float s_mids[{K - 1}];
    __shared__ float s_lut[248];
    __shared__ float s_Ubb[{G}][{G}];
    __shared__ float s_inv_ud[{G}];
    __shared__ float s_qw[{G}];

    int tid = threadIdx.x;
    int b = blockIdx.y;
    int r = blockIdx.x * blockDim.x + tid;
    int j0 = b_idx * {G};

    if (tid < {K}) s_lv[tid] = lv[tid];
    if (tid < {K - 1}) s_mids[tid] = mids[tid];
    if (tid < 248) s_lut[tid] = ue5m3_lut[tid];

    const float* U_b = U + (long long)b * N_in * N_in;
    for (int p = tid; p < {G * G}; p += blockDim.x) {{
        int row = p / {G};
        int col = p % {G};
        s_Ubb[row][col] = U_b[(long long)(j0 + row) * N_in + (j0 + col)];
    }}
    __syncthreads();

    if (tid < {G}) {{
        float ud = s_Ubb[tid][tid];
        if (ud < 1e-12f) ud = 1e-12f;
        float inv_ud = 1.0f / ud;
        s_inv_ud[tid] = inv_ud;
        s_qw[tid] = inv_ud * inv_ud;
    }}
    __syncthreads();

    if (r >= N_out) return;

    const float* W_row = W + ((long long)b * N_out + r) * N_in + j0;
    float w_orig[{G}];
    float qw_v[{G}];
    #pragma unroll
    for (int i = 0; i < {G}; ++i) {{
        w_orig[i] = W_row[i];
        qw_v[i] = s_qw[i];
    }}

    int d_raw0;
    float d_f320;
    unsigned char dummy_idx[{G}];
    float dummy_val[{G}];
    quantize_block_core<{G}, {K}, {UE5M3}>(
        w_orig, qw_v, s_lv, s_mids, s_lut, rms_div, rms_div_080, max_abs_lv,
        d_raw0, d_f320, dummy_idx, dummy_val
    );

    int cand_raw[3];
    float cand_d[3];
    if ({UE5M3}) {{
        int qc = d_raw0;
        int cm1 = (qc > 0) ? ((qc - 1 < 1) ? 1 : ((qc - 1 > 0xF7) ? 0xF7 : qc - 1)) : 0;
        int cp1 = (qc > 0) ? ((qc + 1 < 1) ? 1 : ((qc + 1 > 0xF7) ? 0xF7 : qc + 1)) : 0;
        cand_raw[0] = cm1; cand_d[0] = s_lut[cm1];
        cand_raw[1] = qc;  cand_d[1] = s_lut[qc];
        cand_raw[2] = cp1; cand_d[2] = s_lut[cp1];
    }} else {{
        const float mults[3] = {{0.96f, 1.0f, 1.04f}};
        #pragma unroll
        for (int c = 0; c < 3; ++c) {{
            float dm = d_f320 * mults[c];
            if (dm < 0.0f) dm = 0.0f;
            if (dm > 65504.0f) dm = 65504.0f;
            __half hh = __float2half_rn(dm);
            cand_raw[c] = (int)__half_as_ushort(hh);
            cand_d[c] = __half2float(hh);
        }}
    }}

    float best_loss = 3.402823466e+38f;
    int best_raw = 0;
    float e_best[{G}];
    float q_best[{G}];
    unsigned char i_best[{G}];

    #pragma unroll
    for (int c = 0; c < 3; ++c) {{
        float dc = cand_d[c];
        bool zero_d = (dc == 0.0f);
        float inv_d = zero_d ? 0.0f : (1.0f / fmaxf(dc, 1e-30f));

        float w_tmp[{G}];
        #pragma unroll
        for (int i = 0; i < {G}; ++i) w_tmp[i] = w_orig[i];

        float e_tmp[{G}];
        float q_tmp[{G}];
        unsigned char i_tmp[{G}];
        float loss = 0.0f;

        #pragma unroll
        for (int k = 0; k < {G}; ++k) {{
            float wk = w_tmp[k];
            int ik = zero_d ? 0 : bucketize_dev<{K}>(wk * inv_d, s_mids);
            float qk = zero_d ? 0.0f : (dc * s_lv[ik]);
            float err_k = (wk - qk) * s_inv_ud[k];
            loss += err_k * err_k;
            e_tmp[k] = err_k;
            q_tmp[k] = qk;
            i_tmp[k] = (unsigned char)ik;
            #pragma unroll
            for (int m = k + 1; m < {G}; ++m) {{
                w_tmp[m] = w_tmp[m] - err_k * s_Ubb[k][m];
            }}
        }}

        if (c == 0 || loss < best_loss) {{
            best_loss = loss;
            best_raw = cand_raw[c];
            #pragma unroll
            for (int i = 0; i < {G}; ++i) {{
                e_best[i] = e_tmp[i];
                q_best[i] = q_tmp[i];
                i_best[i] = i_tmp[i];
            }}
        }}
    }}

    long long br = (long long)b * N_out + r;
    d_all[br * nb + b_idx] = ({q_type})best_raw;
    unsigned char* idx_dst = idx_all + (br * nb + b_idx) * {G};
    float* Q_dst = Q_all + br * N_in + j0;
    float* E_dst = E_best + br * {G};
    #pragma unroll
    for (int i = 0; i < {G}; ++i) {{
        idx_dst[i] = i_best[i];
        Q_dst[i] = q_best[i];
        E_dst[i] = e_best[i];
    }}
}}
"""
    )


def _build_exact_cd_src(N_IN: int, K: int, R: int, THREADS: int) -> str:
    """
    Register-resident multi-row fused Exact-CD kernel (Phase 1 + Phase 2 across multiple sweeps):
      - Keeps G[b, r0..r0+R-1, :] permanently in hardware registers (0B local memory spills).
      - Phase 1: warp-parallel across all R rows using exact quadratic argmin + __ballot_sync sparsity.
      - Phase 2: 16-lane half-warp butterfly reduction per row (no register array blowup) + bitmask sparsity.
    """
    NB = N_IN // 16
    VEC4_PER_T = (N_IN // 4) // THREADS  # 1 or 2
    assert THREADS % 32 == 0 and N_IN == THREADS * 4 * VEC4_PER_T and N_IN % 16 == 0 and R <= 32

    if VEC4_PER_T == 1:
        g_decl = f"float4 g_reg[{R}];"
        g_load = f"""
        #pragma unroll
        for (int r = 0; r < {R}; ++r)
            g_reg[r] = (r < r_cnt) ? ((const float4*)(G_b + (long long)(r0 + r) * {N_IN}))[tid] : make_float4(0,0,0,0);
        """
        owner_expr = "int owner = j >> 2; int lane = j & 3;"
        gj_store = f"""
            if (tid == owner) {{
                #pragma unroll
                for (int r = 0; r < {R}; ++r) {{
                    if (r < r_cnt)
                        s_Gj[r] = (lane == 0) ? g_reg[r].x : (lane == 1) ? g_reg[r].y : (lane == 2) ? g_reg[r].z : g_reg[r].w;
                }}
            }}
        """
        p1_update = f"""
            float4 h4 = ((const float4*)(H_b + (long long)j * {N_IN}))[tid];
            #pragma unroll
            for (int r = 0; r < {R}; ++r) {{
                if (nz_m & (1u << r)) {{
                    float dr = s_delta[r];
                    g_reg[r].x = fmaf(dr, h4.x, g_reg[r].x);
                    g_reg[r].y = fmaf(dr, h4.y, g_reg[r].y);
                    g_reg[r].z = fmaf(dr, h4.z, g_reg[r].z);
                    g_reg[r].w = fmaf(dr, h4.w, g_reg[r].w);
                }}
            }}
        """
        p2_dump = f"""
            int t_base = b_i * 4;
            if (tid >= t_base && tid < t_base + 4) {{
                int sub = (tid - t_base) * 4;
                #pragma unroll
                for (int r = 0; r < {R}; ++r) {{
                    if (r < r_cnt) {{
                        s_Gb[r][sub + 0] = g_reg[r].x;
                        s_Gb[r][sub + 1] = g_reg[r].y;
                        s_Gb[r][sub + 2] = g_reg[r].z;
                        s_Gb[r][sub + 3] = g_reg[r].w;
                    }}
                }}
            }}
        """
        p2_update = f"""
            for (int m = 0; m < 16; ++m) {{
                float4 h4 = ((const float4*)(H_b + (long long)(j0 + m) * {N_IN}))[tid];
                #pragma unroll
                for (int r = 0; r < {R}; ++r) {{
                    if (nz_mask & (1u << r)) {{
                        float dq = s_dQb[r][m];
                        g_reg[r].x = fmaf(dq, h4.x, g_reg[r].x);
                        g_reg[r].y = fmaf(dq, h4.y, g_reg[r].y);
                        g_reg[r].z = fmaf(dq, h4.z, g_reg[r].z);
                        g_reg[r].w = fmaf(dq, h4.w, g_reg[r].w);
                    }}
                }}
            }}
        """
    else:
        g_decl = f"float4 g_reg0[{R}]; float4 g_reg1[{R}];"
        g_load = f"""
        #pragma unroll
        for (int r = 0; r < {R}; ++r) {{
            if (r < r_cnt) {{
                const float4* gr = (const float4*)(G_b + (long long)(r0 + r) * {N_IN});
                g_reg0[r] = gr[tid];
                g_reg1[r] = gr[tid + {THREADS}];
            }} else {{
                g_reg0[r] = make_float4(0,0,0,0);
                g_reg1[r] = make_float4(0,0,0,0);
            }}
        }}
        """
        owner_expr = f"int v4 = j >> 2; int hi = (v4 >= {THREADS}); int owner = hi ? (v4 - {THREADS}) : v4; int lane = j & 3;"
        gj_store = f"""
            if (tid == owner) {{
                #pragma unroll
                for (int r = 0; r < {R}; ++r) {{
                    if (r < r_cnt) {{
                        float4 gv = hi ? g_reg1[r] : g_reg0[r];
                        s_Gj[r] = (lane == 0) ? gv.x : (lane == 1) ? gv.y : (lane == 2) ? gv.z : gv.w;
                    }}
                }}
            }}
        """
        p1_update = f"""
            const float4* hr = (const float4*)(H_b + (long long)j * {N_IN});
            float4 h4_0 = hr[tid];
            float4 h4_1 = hr[tid + {THREADS}];
            #pragma unroll
            for (int r = 0; r < {R}; ++r) {{
                if (nz_m & (1u << r)) {{
                    float dr = s_delta[r];
                    g_reg0[r].x = fmaf(dr, h4_0.x, g_reg0[r].x);
                    g_reg0[r].y = fmaf(dr, h4_0.y, g_reg0[r].y);
                    g_reg0[r].z = fmaf(dr, h4_0.z, g_reg0[r].z);
                    g_reg0[r].w = fmaf(dr, h4_0.w, g_reg0[r].w);
                    g_reg1[r].x = fmaf(dr, h4_1.x, g_reg1[r].x);
                    g_reg1[r].y = fmaf(dr, h4_1.y, g_reg1[r].y);
                    g_reg1[r].z = fmaf(dr, h4_1.z, g_reg1[r].z);
                    g_reg1[r].w = fmaf(dr, h4_1.w, g_reg1[r].w);
                }}
            }}
        """
        p2_dump = f"""
            int t_base = b_i * 4;
            int hi_b = (t_base >= {THREADS});
            int tb_local = hi_b ? (t_base - {THREADS}) : t_base;
            if (tid >= tb_local && tid < tb_local + 4) {{
                int sub = (tid - tb_local) * 4;
                #pragma unroll
                for (int r = 0; r < {R}; ++r) {{
                    if (r < r_cnt) {{
                        float4 gv = hi_b ? g_reg1[r] : g_reg0[r];
                        s_Gb[r][sub + 0] = gv.x;
                        s_Gb[r][sub + 1] = gv.y;
                        s_Gb[r][sub + 2] = gv.z;
                        s_Gb[r][sub + 3] = gv.w;
                    }}
                }}
            }}
        """
        p2_update = f"""
            for (int m = 0; m < 16; ++m) {{
                const float4* hr = (const float4*)(H_b + (long long)(j0 + m) * {N_IN});
                float4 h4_0 = hr[tid];
                float4 h4_1 = hr[tid + {THREADS}];
                #pragma unroll
                for (int r = 0; r < {R}; ++r) {{
                    if (nz_mask & (1u << r)) {{
                        float dq = s_dQb[r][m];
                        g_reg0[r].x = fmaf(dq, h4_0.x, g_reg0[r].x);
                        g_reg0[r].y = fmaf(dq, h4_0.y, g_reg0[r].y);
                        g_reg0[r].z = fmaf(dq, h4_0.z, g_reg0[r].z);
                        g_reg0[r].w = fmaf(dq, h4_0.w, g_reg0[r].w);
                        g_reg1[r].x = fmaf(dq, h4_1.x, g_reg1[r].x);
                        g_reg1[r].y = fmaf(dq, h4_1.y, g_reg1[r].y);
                        g_reg1[r].z = fmaf(dq, h4_1.z, g_reg1[r].z);
                        g_reg1[r].w = fmaf(dq, h4_1.w, g_reg1[r].w);
                    }}
                }}
            }}
        """

    return f"""
extern "C" __global__ __launch_bounds__({THREADS}, 1)
void exact_cd_sweeps_k(
    float* __restrict__ Q,
    const float* __restrict__ G_in,
    const float* __restrict__ H_reg,
    unsigned char* __restrict__ d_u8,
    unsigned char* __restrict__ idx,
    const float* __restrict__ lv,
    const float* __restrict__ ue5m3_lut,
    int B,
    int N_out,
    int sw_start,
    int sw_end
) {{
    __shared__ float s_lut[248];
    __shared__ float s_lv[{K}];
    __shared__ float s_Gj[{R}];
    __shared__ float s_delta[{R}];
    __shared__ unsigned int s_nz_mask;

    __shared__ float s_Qblk[{R}][17];
    __shared__ unsigned char s_idxblk[{R}][16];
    __shared__ unsigned char s_du8[{R}];
    __shared__ float s_df32[{R}];
    __shared__ float s_Hdiag[16];

    __shared__ float s_Gb[{R}][17];
    __shared__ float s_Hbb[16][17];
    __shared__ float s_dQb[{R}][17];
    __shared__ float s_cb[{R}][17];

    int tid = threadIdx.x;
    int b = blockIdx.y;
    int r0 = blockIdx.x * {R};
    int r_cnt = N_out - r0;
    if (r_cnt > {R}) r_cnt = {R};
    if (r_cnt <= 0) return;

    for (int i = tid; i < 248; i += {THREADS}) s_lut[i] = ue5m3_lut[i];
    if (tid < {K}) s_lv[tid] = lv[tid];

    const float* H_b = H_reg + (long long)b * {N_IN} * {N_IN};
    float* Q_b = Q + (long long)b * N_out * {N_IN};
    const float* G_b = G_in + (long long)b * N_out * {N_IN};
    unsigned char* d_b = d_u8 + (long long)b * N_out * {NB};
    unsigned char* idx_b = idx + (long long)b * N_out * {N_IN};

    {g_decl}
    {g_load}
    __syncthreads();

    for (int sw = sw_start; sw < sw_end; ++sw) {{
        // ============================================================
        // Phase 1: Exact column-wise codebook CD sweep (fwd / bwd)
        // ============================================================
        bool fwd = ((sw & 1) == 0);
        for (int bi_step = 0; bi_step < {NB}; ++bi_step) {{
            int b_i = fwd ? bi_step : ({NB} - 1 - bi_step);
            int j0 = b_i * 16;

            if (tid < r_cnt) {{
                unsigned char du = d_b[(long long)(r0 + tid) * {NB} + b_i];
                s_du8[tid] = du;
                s_df32[tid] = s_lut[du];
            }}
            if (tid < 16) {{
                int jj = j0 + tid;
                s_Hdiag[tid] = H_b[(long long)jj * {N_IN} + jj];
            }}
            for (int p = tid; p < r_cnt * 16; p += {THREADS}) {{
                int rr = p >> 4;
                int kk = p & 15;
                s_Qblk[rr][kk] = Q_b[(long long)(r0 + rr) * {N_IN} + j0 + kk];
                s_idxblk[rr][kk] = idx_b[(long long)(r0 + rr) * {N_IN} + j0 + kk];
            }}
            __syncthreads();

            for (int k_step = 0; k_step < 16; ++k_step) {{
                int k_i = fwd ? k_step : (15 - k_step);
                int j = j0 + k_i;
                {owner_expr}
                {gj_store}
                __syncthreads();

                if (tid < 32) {{
                    float delta = 0.0f;
                    if (tid < r_cnt) {{
                        unsigned char du = s_du8[tid];
                        float q_old = s_Qblk[tid][k_i];
                        if (du != 0) {{
                            float g_j = s_Gj[tid];
                            float h_jj = s_Hdiag[k_i];
                            float d_col = s_df32[tid];
                            float best_loss = 3.402823466e+38f;
                            int best_k = 0;
                            float best_q = 0.0f;
                            #pragma unroll
                            for (int k = 0; k < {K}; ++k) {{
                                float qc = d_col * s_lv[k];
                                float dq = qc - q_old;
                                float dl = fmaf(dq, g_j, 0.5f * (dq * dq) * h_jj);
                                if (k == 0 || dl < best_loss) {{
                                    best_loss = dl;
                                    best_k = k;
                                    best_q = qc;
                                }}
                            }}
                            delta = best_q - q_old;
                            if (delta != 0.0f) {{
                                s_Qblk[tid][k_i] = best_q;
                                s_idxblk[tid][k_i] = (unsigned char)best_k;
                            }}
                        }} else if (q_old != 0.0f) {{
                            s_Qblk[tid][k_i] = 0.0f;
                            s_idxblk[tid][k_i] = 0;
                            delta = -q_old;
                        }}
                        s_delta[tid] = delta;
                    }}
                    unsigned int m = __ballot_sync(0xFFFFFFFFu, delta != 0.0f);
                    if (tid == 0) s_nz_mask = m;
                }}
                __syncthreads();

                unsigned int nz_m = s_nz_mask;
                if (nz_m != 0u) {{
                    {p1_update}
                }}
            }}

            for (int p = tid; p < r_cnt * 16; p += {THREADS}) {{
                int rr = p >> 4;
                int kk = p & 15;
                Q_b[(long long)(r0 + rr) * {N_IN} + j0 + kk] = s_Qblk[rr][kk];
                idx_b[(long long)(r0 + rr) * {N_IN} + j0 + kk] = s_idxblk[rr][kk];
            }}
            __syncthreads();
        }}

        // ============================================================
        // Phase 2: Exact 16-col block discrete UE5M3 scale CD sweep
        // ============================================================
        for (int b_i = 0; b_i < {NB}; ++b_i) {{
            int j0 = b_i * 16;
            for (int p = tid; p < 256; p += {THREADS}) {{
                int n = p >> 4;
                int m = p & 15;
                s_Hbb[n][m] = H_b[(long long)(j0 + n) * {N_IN} + (j0 + m)];
            }}
            if (tid < r_cnt) {{
                unsigned char du = d_b[(long long)(r0 + tid) * {NB} + b_i];
                s_du8[tid] = du;
                s_df32[tid] = s_lut[du];
            }}
            for (int p = tid; p < r_cnt * 16; p += {THREADS}) {{
                int rr = p >> 4;
                int kk = p & 15;
                unsigned char ii = idx_b[(long long)(r0 + rr) * {N_IN} + j0 + kk];
                s_cb[rr][kk] = s_lv[ii];
            }}
            {p2_dump}
            if (tid == 0) s_nz_mask = 0u;
            __syncthreads();

            for (int p = tid; p < r_cnt * 16; p += {THREADS}) {{
                int r = p >> 4;
                int m = p & 15;
                unsigned char qc_u8 = s_du8[r];
                if (qc_u8 != 0) {{
                    float cm = s_cb[r][m];
                    float lin_p = s_Gb[r][m] * cm;
                    float ch = 0.0f;
                    for (int n = 0; n < 16; ++n) {{
                        ch = fmaf(s_cb[r][n], s_Hbb[n][m], ch);
                    }}
                    float quad_p = ch * cm;
                    unsigned int half_mask = ((tid & 31) < 16) ? 0x0000FFFFu : 0xFFFF0000u;
                    #pragma unroll
                    for (int off = 8; off >= 1; off >>= 1) {{
                        lin_p += __shfl_xor_sync(half_mask, lin_p, off, 16);
                        quad_p += __shfl_xor_sync(half_mask, quad_p, off, 16);
                    }}
                    float d_old = s_df32[r];
                    int qc = (int)qc_u8;
                    float best_loss = 3.402823466e+38f;
                    int best_u8 = qc;
                    float best_d = d_old;
                    for (int c = 0; c < 5; ++c) {{
                        int cand = qc + (c - 2);
                        if (cand < 1) cand = 1;
                        if (cand > 0xF7) cand = 0xF7;
                        float dc = s_lut[cand];
                        float dd = dc - d_old;
                        float dl = fmaf(dd, lin_p, 0.5f * (dd * dd) * quad_p);
                        if (c == 0 || dl < best_loss) {{
                            best_loss = dl;
                            best_u8 = cand;
                            best_d = dc;
                        }}
                    }}
                    float dd_win = best_d - d_old;
                    if (dd_win != 0.0f) {{
                        float dq = dd_win * cm;
                        s_dQb[r][m] = dq;
                        Q_b[(long long)(r0 + r) * {N_IN} + j0 + m] += dq;
                        if (m == 0) {{
                            d_b[(long long)(r0 + r) * {NB} + b_i] = (unsigned char)best_u8;
                            atomicOr(&s_nz_mask, (1u << r));
                        }}
                    }}
                }}
            }}
            __syncthreads();

            unsigned int nz_mask = s_nz_mask;
            if (nz_mask != 0u) {{
                {p2_update}
            }}
            __syncthreads();
        }}
    }}
}}
"""


def is_fused_cuda_available() -> bool:
    return (
        torch is not None
        and _CUPY_AVAILABLE
        and torch.cuda.is_available()
        and os.environ.get("PTQ_DISABLE_FUSED_CUDA", "0") != "1"
    )


def _get_kernel(key, src_fn, fn_name, options=()):
    kern = _KERNEL_CACHE.get(key)
    if kern is None:
        src = src_fn()
        kern = _cp.RawKernel(src, fn_name, options=options)
        _KERNEL_CACHE[key] = kern
    return kern


@_no_grad
def quantize_blocks_weighted_cuda(
    x: torch.Tensor,
    qw: torch.Tensor,
    g: int,
    lv: torch.Tensor,
    mids: torch.Tensor,
    ue5m3_lut: torch.Tensor,
    rms_div: float,
    max_abs_lv: float,
    ue5m3: bool,
):
    """Fused CUDA drop-in replacement for quantize_blocks_weighted."""
    _require_torch()
    dev = x.device
    orig_shape = x.shape  # [..., nb, g]
    assert orig_shape[-1] == g
    nb = orig_shape[-2]
    K = int(lv.numel())

    if (
        x.ndim == 4
        and qw.ndim == 4
        and qw.shape[0] == x.shape[0]
        and qw.shape[1] == 1
        and x.shape[1] > 1
        and qw.shape[2] == nb
        and qw.shape[3] == g
    ):
        B, N_out = x.shape[0], x.shape[1]
        qw_per_row = 0
        qw_c = qw.squeeze(1).contiguous()
    else:
        B = 1
        N_out = int(x.numel() // (nb * g))
        qw_per_row = 1
        qw_c = qw.expand_as(x).contiguous()

    x_c = x.contiguous()
    M = B * N_out * nb
    q_dtype = torch.uint8 if ue5m3 else torch.float16
    best_q = torch.empty(orig_shape[:-1], dtype=q_dtype, device=dev)
    best_d = torch.empty(orig_shape[:-1], dtype=torch.float32, device=dev)
    best_idx = torch.empty(orig_shape, dtype=torch.uint8, device=dev)
    best_val = torch.empty(orig_shape, dtype=torch.float32, device=dev)

    key = ("qbw", g, K, int(ue5m3))
    kern = _get_kernel(
        key,
        lambda: _build_quantize_blocks_src(g, K, int(ue5m3)),
        "quantize_blocks_weighted_k",
        options=("--fmad=false",),
    )

    threads = 256
    blocks = (M + threads - 1) // threads
    stream = torch.cuda.current_stream(dev).cuda_stream
    with _cp.cuda.Device(dev.index):
        with _cp.cuda.ExternalStream(stream):
            kern(
                (blocks,),
                (threads,),
                (
                    x_c.data_ptr(),
                    qw_c.data_ptr(),
                    lv.contiguous().data_ptr(),
                    mids.contiguous().data_ptr(),
                    ue5m3_lut.contiguous().data_ptr(),
                    best_q.data_ptr(),
                    best_d.data_ptr(),
                    best_idx.data_ptr(),
                    best_val.data_ptr(),
                    int(B),
                    int(N_out),
                    int(nb),
                    int(qw_per_row),
                    _cp.float32(rms_div),
                    _cp.float32(rms_div * 0.80),
                    _cp.float32(max_abs_lv),
                ),
            )
    return best_q, best_d, best_idx, best_val


@_no_grad
def gptq_quantize_batch_cuda(
    W_in: torch.Tensor,
    U: torch.Tensor,
    g: int,
    lv: torch.Tensor,
    mids: torch.Tensor,
    ue5m3_lut: torch.Tensor,
    rms_div: float,
    max_abs_lv: float,
    ue5m3: bool,
):
    """Fused CUDA drop-in replacement for gptq_quantize_batch."""
    _require_torch()
    dev = W_in.device
    B, N_out, N_in = W_in.shape
    nb = N_in // g
    K = int(lv.numel())

    W = W_in.clone().contiguous()
    U_c = U.contiguous()
    lv_c = lv.contiguous()
    mids_c = mids.contiguous()
    lut_c = ue5m3_lut.contiguous()

    d_dtype = torch.uint8 if ue5m3 else torch.float16
    d_all = torch.empty((B, N_out, nb), dtype=d_dtype, device=dev)
    idx_all = torch.empty((B, N_out, nb, g), dtype=torch.uint8, device=dev)
    Q_all = torch.empty((B, N_out, N_in), dtype=torch.float32, device=dev)
    E_best = torch.empty((B, N_out, g), dtype=torch.float32, device=dev)

    key = ("gptq_blk", g, K, int(ue5m3))
    kern = _get_kernel(
        key,
        lambda: _build_gptq_block_src(g, K, int(ue5m3)),
        "gptq_block_quantize_k",
        options=("--fmad=false",),
    )

    threads = 256
    grid = ((N_out + threads - 1) // threads, B)
    stream = torch.cuda.current_stream(dev).cuda_stream

    with _cp.cuda.Device(dev.index):
        with _cp.cuda.ExternalStream(stream):
            for b_idx in range(nb):
                j0 = b_idx * g
                j1 = j0 + g
                kern(
                    grid,
                    (threads,),
                    (
                        W.data_ptr(),
                        U_c.data_ptr(),
                        lv_c.data_ptr(),
                        mids_c.data_ptr(),
                        lut_c.data_ptr(),
                        d_all.data_ptr(),
                        idx_all.data_ptr(),
                        Q_all.data_ptr(),
                        E_best.data_ptr(),
                        int(B),
                        int(N_out),
                        int(N_in),
                        int(nb),
                        int(b_idx),
                        _cp.float32(rms_div),
                        _cp.float32(rms_div * 0.80),
                        _cp.float32(max_abs_lv),
                    ),
                )
                if j1 < N_in:
                    W[:, :, j1:].baddbmm_(E_best, U_c[:, j0:j1, j1:], alpha=-1.0)

    return d_all, idx_all, Q_all


@_no_grad
def exact_cd_polish_cuda(
    W: torch.Tensor,
    H_reg: torch.Tensor,
    d_init_u8: torch.Tensor,
    idx_init_u8: torch.Tensor,
    lv: torch.Tensor,
    ue5m3_lut: torch.Tensor,
    n_sweeps: int = 5,
    rows_per_block: int | None = None,
):
    """Fused multi-sweep CUDA Exact Full-Hessian Discrete Coordinate Descent (g=16, UE5M3)."""
    _require_torch()
    dev = W.device
    B, N_out, N_in = W.shape
    g = 16
    assert N_in % 16 == 0 and N_in <= 4096 and N_in >= 128
    nb = N_in // g
    K = int(lv.numel())

    d_u8 = d_init_u8.clone().contiguous()
    idx = idx_init_u8.clone().contiguous()
    lv_c = lv.contiguous()
    lut_c = ue5m3_lut.contiguous()
    H_c = H_reg.contiguous()

    zero_blk = (d_u8 == 0)
    d_f32 = lut_c[d_u8.to(torch.int32)]
    Q = (d_f32.unsqueeze(-1) * lv_c[idx.to(torch.int64)]).reshape(B, N_out, N_in)
    Q = torch.where(
        zero_blk.unsqueeze(-1).expand(B, N_out, nb, g).reshape(B, N_out, N_in),
        torch.zeros_like(Q),
        Q,
    ).contiguous()

    if n_sweeps <= 0:
        return d_u8, idx, Q

    # Empirically tuned on A100-SXM4-80GB (0B local memory spills):
    #   N_in=2048 -> TH=256 (2x float4/thread), R=24 (246 regs, 0B lmem)
    #   N_in=512  -> TH=128 (1x float4/thread), R=16 (156 regs, 0B lmem)
    if N_in >= 2048 and N_in % 8 == 0:
        threads = N_in // 8
        R = 24 if rows_per_block is None else rows_per_block
    else:
        threads = N_in // 4
        R = 16 if rows_per_block is None else rows_per_block
    if threads % 32 != 0:
        raise ValueError(
            f"exact_cd_polish_cuda requires threads ({threads}) to be a multiple of 32 "
            f"(N_in={N_in}; need N_in % 256 == 0 when N_in >= 2048, else N_in % 128 == 0)"
        )

    key = ("exact_cd_v3", N_in, K, R, threads)
    kern = _get_kernel(key, lambda: _build_exact_cd_src(N_in, K, R, threads), "exact_cd_sweeps_k")

    grid = ((N_out + R - 1) // R, B)
    stream = torch.cuda.current_stream(dev).cuda_stream

    def _run_range(sw_s: int, sw_e: int, G_t: torch.Tensor):
        G_c = G_t.contiguous()
        with _cp.cuda.Device(dev.index):
            with _cp.cuda.ExternalStream(stream):
                kern(
                    grid,
                    (threads,),
                    (
                        Q.data_ptr(),
                        G_c.data_ptr(),
                        H_c.data_ptr(),
                        d_u8.data_ptr(),
                        idx.data_ptr(),
                        lv_c.data_ptr(),
                        lut_c.data_ptr(),
                        int(B),
                        int(N_out),
                        int(sw_s),
                        int(sw_e),
                    ),
                )

    G = torch.bmm(Q - W, H_c)
    if n_sweeps >= 2:
        # Sweeps 0 .. n_sweeps - 2, then exact cuBLAS G refresh matching `if sw == n_sweeps - 2:`
        _run_range(0, n_sweeps - 1, G)
        G = torch.bmm(Q - W, H_c)
        _run_range(n_sweeps - 1, n_sweeps, G)
    else:
        _run_range(0, n_sweeps, G)

    return d_u8, idx, Q
