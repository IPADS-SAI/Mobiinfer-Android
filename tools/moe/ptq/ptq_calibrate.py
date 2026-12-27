#!/usr/bin/env python3
"""
High-Order Zero-Inference-Tax PTQ Calibration Engine for MoE Routed Experts.

Supports Hexagon NPU-native nonlinear formats:
  - iq3_nl_g16 (g=16, UE5M3,  7 bytes/block = 3.50 bpw, GGML_TYPE_IQ3_NL_G16=46)
  - iq2_nl     (g=32, FP16,  10 bytes/block = 2.50 bpw, GGML_TYPE_IQ2_NL=43)
  - iq2_nl_g16 (g=16, UE5M3,  5 bytes/block = 2.50 bpw, GGML_TYPE_IQ2_NL_G16=45)

Calibration methods:
  - rtn_hdiag : Diagonal-Hessian weighted Lloyd-Max (baseline)
  - awq       : SwiGLU-AWQ exact algebraic absorption (W_up' = S^-1 W_up, W_down' = W_down S)
                + weighted Lloyd-Max
  - gptq      : Full-Hessian GPU-GPTQ with 3-scale exact conditional-MSE polish
  - awq_gptq  : SwiGLU-AWQ + Full-Hessian GPU-GPTQ (transforms H_down' = S^-1 H_down S^-1)

Patches only the routed expert tensors (blk.*.ffn_(gate|up|down)_exps.weight)
into a copy of the base quantized GGUF while leaving all dense/attention/SSM/norm
tensors untouched.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - CPU-only environments without PyTorch
    torch = None  # type: ignore[assignment]

_no_grad = torch.no_grad() if torch is not None else (lambda fn: fn)


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch (with CUDA) is required to run ptq_calibrate.py")

if __package__:
    from .fused_ptq_kernels import (
        gptq_quantize_batch_cuda,
        is_fused_cuda_available,
        quantize_blocks_weighted_cuda,
    )
    from .gguf_io import parse_gguf
    from .nl_packers import (
        KVALUES_IQ2NL,
        KVALUES_IQ3NL,
        KVALUES_IQ4NL,
        KVALUES_IQ5NL,
        pack_iq4_nl_torch,
        pack_iq5_nl_g16_torch,
        UE5M3_LUT_NP,
        fp32_to_ue5m3_torch,
        pack_iq2_nl,
        pack_iq2_nl_g16,
        pack_iq2_nl_g16_torch,
        pack_iq2_nl_torch,
        pack_iq3_nl_g16,
        pack_iq3_nl_g16_torch,
    )
else:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from fused_ptq_kernels import (  # type: ignore[no-redef]
        gptq_quantize_batch_cuda,
        is_fused_cuda_available,
        quantize_blocks_weighted_cuda,
    )
    from gguf_io import parse_gguf  # type: ignore[no-redef]
    from nl_packers import (  # type: ignore[no-redef]
        KVALUES_IQ2NL,
        KVALUES_IQ3NL,
        KVALUES_IQ4NL,
        KVALUES_IQ5NL,
        pack_iq4_nl_torch,
        pack_iq5_nl_g16_torch,
        UE5M3_LUT_NP,
        fp32_to_ue5m3_torch,
        pack_iq2_nl,
        pack_iq2_nl_g16,
        pack_iq2_nl_g16_torch,
        pack_iq2_nl_torch,
        pack_iq3_nl_g16,
        pack_iq3_nl_g16_torch,
    )

FMT_SPECS = {
    "iq4_nl": dict(
        ggml_type=20, g=32, kvalues=KVALUES_IQ4NL, max_abs_lv=127.0,
        rms_div=50.0, ue5m3=False, pack_torch_fn=pack_iq4_nl_torch, block_bytes=18,
    ),
    "iq5_nl_g16": dict(
        ggml_type=47, g=16, kvalues=KVALUES_IQ5NL, max_abs_lv=127.0,
        rms_div=38.905, ue5m3=True, pack_torch_fn=pack_iq5_nl_g16_torch, block_bytes=11,
    ),
    "iq3_nl_g16": dict(
        ggml_type=46,
        g=16,
        kvalues=KVALUES_IQ3NL,
        max_abs_lv=107.0,
        rms_div=49.7,
        ue5m3=True,
        pack_fn=pack_iq3_nl_g16,
        pack_torch_fn=pack_iq3_nl_g16_torch,
        block_bytes=7,
    ),
    "iq2_nl": dict(
        ggml_type=43,
        g=32,
        kvalues=KVALUES_IQ2NL,
        max_abs_lv=99.0,
        rms_div=61.7,
        ue5m3=False,
        pack_fn=pack_iq2_nl,
        pack_torch_fn=pack_iq2_nl_torch,
        block_bytes=10,
    ),
    "iq2_nl_g16": dict(
        ggml_type=45,
        g=16,
        kvalues=KVALUES_IQ2NL,
        max_abs_lv=99.0,
        rms_div=61.7,
        ue5m3=True,
        pack_fn=pack_iq2_nl_g16,
        pack_torch_fn=pack_iq2_nl_g16_torch,
        block_bytes=5,
    ),
}


def bucketize_nl(x_scaled: torch.Tensor, mids: torch.Tensor) -> torch.Tensor:
    """Fast vectorized nearest-level bucketize returning int64 indices in 0..len(mids)."""
    return (x_scaled.unsqueeze(-1) >= mids).sum(dim=-1)


@_no_grad
def quantize_blocks_weighted(
    x: torch.Tensor,
    qw: torch.Tensor,
    fmt: str,
    lv: torch.Tensor,
    mids: torch.Tensor,
    ue5m3_lut: torch.Tensor,
):
    """
    Vectorized weighted Lloyd-Max block quantizer matching ggml-quants.c + exact scale refinement.
    x:  [..., nb, g] float32
    qw: [..., nb, g] float32 (broadcastable to x)
    """
    spec = FMT_SPECS[fmt]
    g = spec["g"]
    rms_div = spec["rms_div"]
    max_abs_lv = spec["max_abs_lv"]

    if x.is_cuda and is_fused_cuda_available():
        return quantize_blocks_weighted_cuda(
            x, qw, g, lv, mids, ue5m3_lut, rms_div, max_abs_lv, spec["ue5m3"]
        )

    amax = x.abs().amax(dim=-1)                        # [..., nb]
    rms = torch.sqrt((x * x).mean(dim=-1) + 1e-30)     # [..., nb]
    seeds = torch.stack([
        rms / rms_div,
        rms / (rms_div * 0.80),
        amax / max_abs_lv,
    ], dim=0)                                          # [3, ..., nb]

    inv_s = torch.where(seeds > 1e-15, 1.0 / seeds.clamp(min=1e-15), torch.ones_like(seeds))
    x_e = x.unsqueeze(0)
    qw_e = qw.unsqueeze(0)
    idx_s = bucketize_nl(x_e * inv_s.unsqueeze(-1), mids)
    c_s = lv[idx_s]
    num = (qw_e * x_e * c_s).sum(dim=-1)
    den = (qw_e * c_s * c_s).sum(dim=-1)
    d_s = torch.where(den > 1e-15, num / den.clamp(min=1e-15), torch.zeros_like(num)).clamp(min=0.0)
    err_s = (qw_e * (x_e - d_s.unsqueeze(-1) * c_s).pow(2)).sum(dim=-1)
    best_seed = err_s.argmin(dim=0, keepdim=True)
    d = torch.gather(d_s, 0, best_seed).squeeze(0)

    for _ in range(3):
        inv_d = torch.where(d > 1e-15, 1.0 / d.clamp(min=1e-15), torch.zeros_like(d))
        idx = bucketize_nl(x * inv_d.unsqueeze(-1), mids)
        c = lv[idx]
        num = (qw * x * c).sum(dim=-1)
        den = (qw * c * c).sum(dim=-1)
        d_new = torch.where(den > 1e-15, num / den.clamp(min=1e-15), torch.zeros_like(num)).clamp(min=0.0)
        d = torch.where(d > 1e-15, d_new, d)

    zero_mask = amax <= 1e-15

    if spec["ue5m3"]:
        q_center = fp32_to_ue5m3_torch(d).to(torch.int32)
        offsets = torch.tensor([-2, -1, 0, 1, 2], dtype=torch.int32, device=x.device)
        q_cands = (q_center.unsqueeze(0) + offsets.view(5, *([1] * q_center.ndim))).clamp(1, 0xF7)
        q_cands = torch.cat([torch.zeros_like(q_center).unsqueeze(0), q_cands], dim=0)
        d_cands = ue5m3_lut[q_cands]
        inv_c = torch.where(d_cands > 0.0, 1.0 / d_cands.clamp(min=1e-30), torch.zeros_like(d_cands))
        idx_c = bucketize_nl(x.unsqueeze(0) * inv_c.unsqueeze(-1), mids)
        q_val_c = d_cands.unsqueeze(-1) * lv[idx_c]
        q_val_c = torch.where(q_cands.unsqueeze(-1) == 0, torch.zeros_like(q_val_c), q_val_c)
        err_c = (qw.unsqueeze(0) * (x.unsqueeze(0) - q_val_c).pow(2)).sum(dim=-1)
        best_k = err_c.argmin(dim=0, keepdim=True)
        best_q = torch.gather(q_cands, 0, best_k).squeeze(0).to(torch.uint8)
        best_q = torch.where(zero_mask, torch.zeros_like(best_q), best_q)
        best_d = ue5m3_lut[best_q.to(torch.int32)]
        best_idx = torch.gather(idx_c, 0, best_k.unsqueeze(-1).expand(*best_k.shape, g)).squeeze(0).to(torch.uint8)
        best_idx = torch.where(best_q.unsqueeze(-1) == 0, torch.zeros_like(best_idx), best_idx)
        best_val = best_d.unsqueeze(-1) * lv[best_idx.to(torch.int64)]
        best_val = torch.where(best_q.unsqueeze(-1) == 0, torch.zeros_like(best_val), best_val)
        return best_q, best_d, best_idx, best_val
    else:
        mults = torch.tensor([0.97, 1.0, 1.03], dtype=torch.float32, device=x.device).view(3, *([1] * d.ndim))
        d_cands_f16 = (d.unsqueeze(0) * mults).clamp(min=0.0, max=65504.0).to(torch.float16)
        d_cands = d_cands_f16.float()
        inv_c = torch.where(d_cands > 0.0, 1.0 / d_cands.clamp(min=1e-30), torch.zeros_like(d_cands))
        idx_c = bucketize_nl(x.unsqueeze(0) * inv_c.unsqueeze(-1), mids)
        q_val_c = d_cands.unsqueeze(-1) * lv[idx_c]
        q_val_c = torch.where(d_cands.unsqueeze(-1) == 0.0, torch.zeros_like(q_val_c), q_val_c)
        err_c = (qw.unsqueeze(0) * (x.unsqueeze(0) - q_val_c).pow(2)).sum(dim=-1)
        best_k = err_c.argmin(dim=0, keepdim=True)
        best_d_f16 = torch.gather(d_cands_f16, 0, best_k).squeeze(0)
        best_d_f16 = torch.where(zero_mask, torch.zeros_like(best_d_f16), best_d_f16)
        best_d = best_d_f16.float()
        best_idx = torch.gather(idx_c, 0, best_k.unsqueeze(-1).expand(*best_k.shape, g)).squeeze(0).to(torch.uint8)
        best_idx = torch.where(zero_mask.unsqueeze(-1), torch.zeros_like(best_idx), best_idx)
        best_val = best_d.unsqueeze(-1) * lv[best_idx.to(torch.int64)]
        best_val = torch.where(zero_mask.unsqueeze(-1), torch.zeros_like(best_val), best_val)
        return best_d_f16, best_d, best_idx, best_val


@_no_grad
def compute_cholesky_U(H: torch.Tensor, damp: float) -> torch.Tensor:
    """
    Compute upper-triangular GPTQ Cholesky inverse factor U where H_reg^-1 = U^T U.
    H: [B, N, N] float32 symmetric PSD.
    """
    B, N, _ = H.shape
    eye = torch.eye(N, device=H.device, dtype=torch.float32).unsqueeze(0)
    diag_mean = torch.diagonal(H, dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1)
    zero_H = diag_mean <= 1e-12
    diag_mean = torch.where(zero_H, torch.ones_like(diag_mean), diag_mean)
    H_work = torch.where(zero_H, eye.expand(B, -1, -1), H)

    for mult in (1.0, 2.0, 5.0, 10.0, 50.0, 200.0):
        lam = (damp * mult) * diag_mean
        H_reg = 0.5 * (H_work + H_work.transpose(-1, -2)) + lam * eye
        L, info = torch.linalg.cholesky_ex(H_reg)
        if (info == 0).all():
            Hinv = torch.cholesky_inverse(L)
            Hinv = 0.5 * (Hinv + Hinv.transpose(-1, -2))
            U, info2 = torch.linalg.cholesky_ex(Hinv, upper=True)
            if (info2 == 0).all():
                return U
    diag = torch.diagonal(H_work, dim1=-2, dim2=-1).clamp(min=1e-6)
    return torch.diag_embed(1.0 / torch.sqrt(diag))


@_no_grad
def gptq_quantize_batch(
    W_in: torch.Tensor,
    U: torch.Tensor,
    fmt: str,
    lv: torch.Tensor,
    mids: torch.Tensor,
    ue5m3_lut: torch.Tensor,
):
    """
    Batched Full-Hessian GPU-GPTQ for Non-Linear Codebooks with exact 3-candidate discrete scale polish.
    W_in: [B, N_out, N_in] float32
    U:    [B, N_in, N_in]  float32 upper-triangular factor (U^T U = H^-1)
    """
    spec = FMT_SPECS[fmt]
    g = spec["g"]
    B, N_out, N_in = W_in.shape
    nb = N_in // g

    if W_in.is_cuda and is_fused_cuda_available():
        return gptq_quantize_batch_cuda(
            W_in, U, g, lv, mids, ue5m3_lut, spec["rms_div"], spec["max_abs_lv"], spec["ue5m3"]
        )

    W = W_in.clone()

    d_dtype = torch.uint8 if spec["ue5m3"] else torch.float16
    d_all = torch.empty((B, N_out, nb), dtype=d_dtype, device=W.device)
    idx_all = torch.empty((B, N_out, nb, g), dtype=torch.uint8, device=W.device)
    Q_all = torch.empty_like(W)

    for b_idx in range(nb):
        j0 = b_idx * g
        j1 = j0 + g
        W_b = W[:, :, j0:j1]
        U_bb = U[:, j0:j1, j0:j1]
        u_diag = torch.diagonal(U_bb, dim1=-2, dim2=-1).clamp(min=1e-12)
        inv_u_diag = 1.0 / u_diag
        qw_b = (inv_u_diag * inv_u_diag).unsqueeze(1)

        d_raw0, d_f320, _, _ = quantize_blocks_weighted(
            W_b.unsqueeze(2), qw_b.unsqueeze(2), fmt, lv, mids, ue5m3_lut
        )
        d_raw0 = d_raw0.squeeze(2)
        d_f320 = d_f320.squeeze(2)

        if spec["ue5m3"]:
            qc = d_raw0.to(torch.int32)
            c_m1 = torch.where(qc > 0, (qc - 1).clamp(1, 0xF7), torch.zeros_like(qc))
            c_0 = qc
            c_p1 = torch.where(qc > 0, (qc + 1).clamp(1, 0xF7), torch.zeros_like(qc))
            d_raw_c = torch.stack([c_m1, c_0, c_p1], dim=0).to(torch.uint8)
            d_f32_c = ue5m3_lut[d_raw_c.to(torch.int32)]
        else:
            mults = torch.tensor([0.96, 1.0, 1.04], dtype=torch.float32, device=W.device).view(3, 1, 1)
            d_raw_c = (d_f320.unsqueeze(0) * mults).clamp(min=0.0, max=65504.0).to(torch.float16)
            d_f32_c = d_raw_c.float()

        inv_d_c = torch.where(d_f32_c > 0.0, 1.0 / d_f32_c.clamp(min=1e-30), torch.zeros_like(d_f32_c))
        zero_d_c = d_f32_c == 0.0

        W_tmp = W_b.unsqueeze(0).expand(3, -1, -1, -1).clone()
        E_tmp = torch.empty_like(W_tmp)
        Q_tmp = torch.empty_like(W_tmp)
        idx_tmp = torch.empty((3, B, N_out, g), dtype=torch.uint8, device=W.device)

        for k in range(g):
            w_k = W_tmp[..., k]
            idx_k = bucketize_nl(w_k * inv_d_c, mids)
            idx_k = torch.where(zero_d_c, torch.zeros_like(idx_k), idx_k)
            q_k = torch.where(zero_d_c, torch.zeros_like(w_k), d_f32_c * lv[idx_k])
            err_k = (w_k - q_k) * inv_u_diag[:, k].view(1, B, 1)
            E_tmp[..., k] = err_k
            Q_tmp[..., k] = q_k
            idx_tmp[..., k] = idx_k.to(torch.uint8)
            if k + 1 < g:
                u_row = U_bb[:, k, k + 1 :].view(1, B, 1, g - 1 - k)
                W_tmp[..., k + 1 :] = W_tmp[..., k + 1 :] - err_k.unsqueeze(-1) * u_row

        loss_c = (E_tmp * E_tmp).sum(dim=-1)
        best_c = loss_c.argmin(dim=0, keepdim=True)

        d_best = torch.gather(d_raw_c, 0, best_c).squeeze(0)
        idx_g = best_c.unsqueeze(-1).expand(1, B, N_out, g)
        E_best = torch.gather(E_tmp, 0, idx_g).squeeze(0)
        Q_best = torch.gather(Q_tmp, 0, idx_g).squeeze(0)
        I_best = torch.gather(idx_tmp, 0, idx_g).squeeze(0)

        d_all[:, :, b_idx] = d_best
        idx_all[:, :, b_idx, :] = I_best
        Q_all[:, :, j0:j1] = Q_best

        if j1 < N_in:
            W[:, :, j1:] = W[:, :, j1:] - torch.bmm(E_best, U[:, j0:j1, j1:])

    return d_all, idx_all, Q_all


@_no_grad
def search_swiglu_awq_scales(
    W_up: torch.Tensor,
    W_down: torch.Tensor,
    H_in: torch.Tensor,
    H_down: torch.Tensor,
    n_tok: torch.Tensor,
    fmt: str,
    lv: torch.Tensor,
    mids: torch.Tensor,
    ue5m3_lut: torch.Tensor,
):
    """
    Find optimal per-expert SwiGLU-AWQ positive scale s [B, 512] minimizing exact combined
    full-Hessian output error of (W_up' = S^-1 W_up, W_down' = W_down S).
    """
    B = W_down.shape[0]
    g = FMT_SPECS[fmt]["g"]
    dev = W_down.device

    h_down_diag = torch.diagonal(H_down, dim1=-2, dim2=-1).clamp(min=1e-12)
    a_rms = torch.sqrt(h_down_diag)
    w_rms = torch.sqrt((W_down * W_down).mean(dim=1) + 1e-12)

    w_down_col_sq = (W_down * W_down).sum(dim=1)
    WH_up = torch.bmm(W_up, H_in)
    u_var = (WH_up * W_up).sum(dim=-1).clamp(min=1e-8)
    gamma = w_down_col_sq * h_down_diag / u_var

    eye512 = torch.eye(512, device=dev, dtype=torch.float32).unsqueeze(0)
    hd_scale = h_down_diag.mean(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-12)
    L_down, info = torch.linalg.cholesky_ex(
        0.5 * (H_down + H_down.transpose(-1, -2)) + 1e-4 * hd_scale * eye512
    )
    if (info != 0).any():
        L_down, _ = torch.linalg.cholesky_ex(
            0.5 * (H_down + H_down.transpose(-1, -2)) + 1e-2 * hd_scale * eye512
        )

    h_in_diag = torch.diagonal(H_in, dim1=-2, dim2=-1).clamp(min=1e-12)
    qw_up = h_in_diag.view(B, 1, 2048 // g, g)

    grid = [
        (0.0, 0.0),
        (0.20, 0.0), (0.35, 0.0), (0.50, 0.0), (0.65, 0.0), (0.80, 0.0), (1.00, 0.0),
        (0.35, 0.25), (0.50, 0.25), (0.65, 0.25), (0.80, 0.25),
        (0.50, 0.50), (0.75, 0.50), (1.00, 0.50),
    ]

    # Fast 2-stage exact search:
    # Stage 1: evaluate exact full-Hessian W_down loss over all 14 grid points
    # Stage 2: evaluate exact W_up loss on s=1 + top-3 W_down candidates per expert
    s_grid = []
    down_losses = []
    for alpha, beta in grid:
        if alpha == 0.0 and beta == 0.0:
            s = torch.ones((B, 512), device=dev, dtype=torch.float32)
        else:
            log_s = alpha * torch.log(a_rms) - beta * torch.log(w_rms)
            log_s = log_s - log_s.mean(dim=-1, keepdim=True)
            s = torch.exp(log_s).clamp(0.125, 8.0)
        s_grid.append(s)

        Wd_scaled = W_down * s.unsqueeze(1)
        qw_d = (h_down_diag / (s * s)).view(B, 1, 512 // g, g)
        _, _, _, Qd_scaled = quantize_blocks_weighted(
            Wd_scaled.view(B, 2048, 512 // g, g), qw_d, fmt, lv, mids, ue5m3_lut
        )
        Delta_d = Qd_scaled.view(B, 2048, 512) / s.unsqueeze(1) - W_down
        loss_down = torch.bmm(Delta_d, L_down).pow(2).sum(dim=(1, 2))
        down_losses.append(loss_down)

    s_stack = torch.stack(s_grid, dim=0)           # [G, B, 512]
    dl_stack = torch.stack(down_losses, dim=0)     # [G, B]
    top3_idx = torch.topk(dl_stack, k=3, dim=0, largest=False).indices  # [3, B]
    zero_idx = torch.zeros((1, B), dtype=torch.int64, device=dev)
    cand_idx = torch.cat([zero_idx, top3_idx], dim=0)                   # [4, B]

    best_loss = torch.full((B,), float("inf"), device=dev, dtype=torch.float32)
    best_s = torch.ones((B, 512), device=dev, dtype=torch.float32)
    b_arange = torch.arange(B, device=dev)

    for ci in range(4):
        idx_b = cand_idx[ci]
        s = s_stack[idx_b, b_arange]               # [B, 512]
        loss_down = dl_stack[idx_b, b_arange]      # [B]

        Wu_scaled = W_up / s.unsqueeze(-1)
        _, _, _, Qu_scaled = quantize_blocks_weighted(
            Wu_scaled.view(B, 512, 2048 // g, g), qw_up, fmt, lv, mids, ue5m3_lut
        )
        Delta_u = Qu_scaled.view(B, 512, 2048) * s.unsqueeze(-1) - W_up
        up_ch_err = (torch.bmm(Delta_u, H_in) * Delta_u).sum(dim=-1).clamp(min=0.0)
        loss_up = (gamma * up_ch_err).sum(dim=-1)

        total_loss = loss_down + loss_up
        improve = total_loss < best_loss
        best_loss = torch.where(improve, total_loss, best_loss)
        best_s = torch.where(improve.unsqueeze(-1), s, best_s)

    cold = (n_tok < 32).unsqueeze(-1)
    best_s = torch.where(cold, torch.ones_like(best_s), best_s)
    return best_s


@_no_grad
def compute_full_hessian_mse_tensor(Q: torch.Tensor, W: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    D = Q - W
    return (torch.bmm(D, H) * D).sum()


@_no_grad
def compute_full_hessian_mse(Q: torch.Tensor, W: torch.Tensor, H: torch.Tensor) -> float:
    return float(compute_full_hessian_mse_tensor(Q, W, H).item())


def process_layer_subset(args_tuple):
    (
        layers, gpu_id, fmt, method, f16_gguf, hess_dir, out_tmp_dir,
        damp, tau_in, batch_exp, f16_offsets, int_group, int_fwht
    ) = args_tuple
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    dev = torch.device("cuda:0")
    spec = FMT_SPECS[fmt]
    g = spec["g"]
    lv = torch.tensor(spec["kvalues"], dtype=torch.float32, device=dev)
    mids = 0.5 * (lv[:-1] + lv[1:])
    ue5m3_lut = torch.tensor(UE5M3_LUT_NP, dtype=torch.float32, device=dev)

    n_tok_all = np.fromfile(os.path.join(hess_dir, "n_tok.i64"), dtype=np.int64).reshape(40, 256)

    stats = []
    f_f16 = open(f16_gguf, "rb")

    def read_f16_tensor(name, shape):
        off = f16_offsets[name]
        f_f16.seek(off)
        return np.fromfile(f_f16, dtype=np.float16, count=int(np.prod(shape))).reshape(shape)

    pack_torch_fn = spec["pack_torch_fn"]
    eye512 = torch.eye(512, device=dev, dtype=torch.float32)

    for L in layers:
        t_l0 = time.time()
        X_np = np.fromfile(os.path.join(hess_dir, f"X_L{L:02d}.fp16"), dtype=np.float16).reshape(-1, 2048)
        ids_np = np.fromfile(os.path.join(hess_dir, f"ids_L{L:02d}.i16"), dtype=np.int16).reshape(-1, 8)
        T = X_np.shape[0]
        X_gpu = torch.from_numpy(X_np).to(dev)
        ids_gpu = torch.from_numpy(ids_np).to(dev)

        H_layer = torch.zeros((2048, 2048), dtype=torch.float32, device=dev)
        cs = 32768
        for s0 in range(0, T, cs):
            xc = X_gpu[s0 : s0 + cs].float()
            H_layer.addmm_(xc.T, xc)
        H_layer /= float(T)

        H_down_np = np.fromfile(
            os.path.join(hess_dir, f"H_down_L{L:02d}.f32"), dtype=np.float32
        ).reshape(256, 512, 512)
        nt_L = n_tok_all[L]

        W_gate_np = read_f16_tensor(f"blk.{L}.ffn_gate_exps.weight", (256, 512, 2048))
        W_up_np   = read_f16_tensor(f"blk.{L}.ffn_up_exps.weight",   (256, 512, 2048))
        W_down_np = read_f16_tensor(f"blk.{L}.ffn_down_exps.weight", (256, 2048, 512))

        nb_in = 2048 // g
        nb_ff = 512 // g
        out_gate = np.empty((256, 512, nb_in, spec["block_bytes"]), dtype=np.uint8)
        out_up   = np.empty((256, 512, nb_in, spec["block_bytes"]), dtype=np.uint8)
        out_down = np.empty((256, 2048, nb_ff, spec["block_bytes"]), dtype=np.uint8)

        mse_gate_t = torch.zeros((), dtype=torch.float64, device=dev)
        mse_up_t   = torch.zeros((), dtype=torch.float64, device=dev)
        mse_down_t = torch.zeros((), dtype=torch.float64, device=dev)
        s_max_t    = torch.ones((), dtype=torch.float32, device=dev)

        flat_ids = ids_gpu.reshape(-1).to(torch.int64)
        tok_pos = torch.arange(T, device=dev, dtype=torch.int64).unsqueeze(1).expand(T, 8).reshape(-1)
        order = torch.argsort(flat_ids)
        sorted_ids = flat_ids[order]
        sorted_tok = tok_pos[order]
        counts = torch.bincount(sorted_ids, minlength=256)
        offsets_e = torch.zeros(257, dtype=torch.int64, device=dev)
        offsets_e[1:] = torch.cumsum(counts, dim=0)
        offsets_cpu = offsets_e.cpu().tolist()

        for e0 in range(0, 256, batch_exp):
            e1 = min(256, e0 + batch_exp)
            B = e1 - e0

            H_in_b = torch.empty((B, 2048, 2048), dtype=torch.float32, device=dev)
            for bi, e in enumerate(range(e0, e1)):
                p0, p1 = offsets_cpu[e], offsets_cpu[e + 1]
                ne = p1 - p0
                if ne > 0:
                    xe = X_gpu[sorted_tok[p0:p1]].float()
                    he = (xe.T @ xe) / float(ne)
                    we = float(ne) / (float(ne) + tau_in)
                    H_in_b[bi] = we * he + (1.0 - we) * H_layer
                else:
                    H_in_b[bi].copy_(H_layer)

            H_down_b = torch.from_numpy(H_down_np[e0:e1]).to(dev)
            nt_b = torch.from_numpy(nt_L[e0:e1]).to(dev)
            nt_f = nt_b.to(torch.float32)
            pos_m = nt_b > 0
            H_down_b = H_down_b / nt_f.clamp(min=1.0).view(B, 1, 1)
            off_s = (nt_f / 512.0).clamp(max=1.0).view(B, 1, 1)
            diag_hd = torch.diag_embed(torch.diagonal(H_down_b, dim1=-2, dim2=-1))
            H_down_b = off_s * H_down_b + (1.0 - off_s) * diag_hd
            H_down_b = torch.where(pos_m.view(B, 1, 1), H_down_b, eye512.unsqueeze(0))

            Wg = torch.from_numpy(W_gate_np[e0:e1]).to(dev, dtype=torch.float32)
            Wu = torch.from_numpy(W_up_np[e0:e1]).to(dev, dtype=torch.float32)
            Wd = torch.from_numpy(W_down_np[e0:e1]).to(dev, dtype=torch.float32)

            if method in ("awq", "awq_gptq"):
                s_awq = search_swiglu_awq_scales(Wu, Wd, H_in_b, H_down_b, nt_b, fmt, lv, mids, ue5m3_lut)
                s_max_t = torch.maximum(s_max_t, s_awq.max())
                Wu_eff = Wu / s_awq.unsqueeze(-1)
                Wd_eff = Wd * s_awq.unsqueeze(1)
                inv_s = 1.0 / s_awq
                H_down_eff = H_down_b * (inv_s.unsqueeze(-1) * inv_s.unsqueeze(-2))
            else:
                s_awq = None
                Wu_eff = Wu
                Wd_eff = Wd
                H_down_eff = H_down_b

            if method in ("rtn_hdiag", "awq"):
                qw_in = torch.diagonal(H_in_b, dim1=-2, dim2=-1).clamp(min=1e-12).view(B, 1, nb_in, g)
                dg, _, ig, Qg = quantize_blocks_weighted(Wg.view(B, 512, nb_in, g), qw_in, fmt, lv, mids, ue5m3_lut)
                du, _, iu, Qu_eff = quantize_blocks_weighted(Wu_eff.view(B, 512, nb_in, g), qw_in, fmt, lv, mids, ue5m3_lut)
                qw_dn = torch.diagonal(H_down_eff, dim1=-2, dim2=-1).clamp(min=1e-12).view(B, 1, nb_ff, g)
                dd, _, idn, Qd_eff = quantize_blocks_weighted(Wd_eff.view(B, 2048, nb_ff, g), qw_dn, fmt, lv, mids, ue5m3_lut)
                Qg = Qg.view(B, 512, 2048)
                Qu_eff = Qu_eff.view(B, 512, 2048)
                Qd_eff = Qd_eff.view(B, 2048, 512)
            elif method in ("gptq", "awq_gptq"):
                U_in = compute_cholesky_U(H_in_b, damp=damp)
                W_gu = torch.cat([Wg, Wu_eff], dim=1)
                d_gu, i_gu, Q_gu = gptq_quantize_batch(W_gu, U_in, fmt, lv, mids, ue5m3_lut)
                dg, du = d_gu[:, :512], d_gu[:, 512:]
                ig, iu = i_gu[:, :512], i_gu[:, 512:]
                Qg, Qu_eff = Q_gu[:, :512], Q_gu[:, 512:]

                U_dn = compute_cholesky_U(H_down_eff, damp=damp)
                dd, idn, Qd_eff = gptq_quantize_batch(Wd_eff, U_dn, fmt, lv, mids, ue5m3_lut)
            else:
                raise ValueError(f"Unknown method {method}")

            if int_group:
                if __package__:
                    from .int_hmx import refine
                else:
                    from int_hmx import refine

                # Replay up to 128 routed activations per expert. Derive the down
                # input in the same AWQ coordinate system as Wd_eff.
                for bi, e in enumerate(range(e0, e1)):
                    p0, p1 = offsets_cpu[e], offsets_cpu[e + 1]
                    if p0 == p1:
                        continue
                    xe = X_gpu[sorted_tok[p0:min(p1, p0 + 128)]].float()
                    hidden = torch.nn.functional.silu(xe @ Wg[bi].T) * (xe @ Wu_eff[bi].T)
                    for samples, w, scales, ids, decoded in (
                        (xe, Wg, dg, ig, Qg),
                        (xe, Wu_eff, du, iu, Qu_eff),
                        (hidden, Wd_eff, dd, idn, Qd_eff),
                    ):
                        scales[bi], ids[bi], decoded[bi] = refine(
                            samples, w[bi], scales[bi], ids[bi], lv, ue5m3_lut, int_group, int_fwht
                        )

            mse_gate_t += compute_full_hessian_mse_tensor(Qg, Wg, H_in_b)
            if s_awq is not None:
                Qu_orig = Qu_eff * s_awq.unsqueeze(-1)
                Qd_orig = Qd_eff / s_awq.unsqueeze(1)
            else:
                Qu_orig = Qu_eff
                Qd_orig = Qd_eff
            mse_up_t   += compute_full_hessian_mse_tensor(Qu_orig, Wu, H_in_b)
            mse_down_t += compute_full_hessian_mse_tensor(Qd_orig, Wd, H_down_b)

            out_gate[e0:e1] = pack_torch_fn(dg, ig).cpu().numpy()
            out_up[e0:e1]   = pack_torch_fn(du, iu).cpu().numpy()
            out_down[e0:e1] = pack_torch_fn(dd, idn).cpu().numpy()

        mse_gate_sum = float(mse_gate_t.item())
        mse_up_sum   = float(mse_up_t.item())
        mse_down_sum = float(mse_down_t.item())
        s_max_layer  = float(s_max_t.item())

        out_gate.tofile(os.path.join(out_tmp_dir, f"L{L:02d}_gate.bin"))
        out_up.tofile(os.path.join(out_tmp_dir, f"L{L:02d}_up.bin"))
        out_down.tofile(os.path.join(out_tmp_dir, f"L{L:02d}_down.bin"))

        dt = time.time() - t_l0
        st = dict(
            layer=L,
            mse_gate=mse_gate_sum,
            mse_up=mse_up_sum,
            mse_down=mse_down_sum,
            s_max=s_max_layer,
            sec=round(dt, 2),
        )
        stats.append(st)
        print(
            f"[GPU{gpu_id}] L{L:02d} ({method}/{fmt}) | "
            f"gate_mse={mse_gate_sum:.2f} up_mse={mse_up_sum:.2f} down_mse={mse_down_sum:.2f} "
            f"s_max={s_max_layer:.2f} | {dt:.1f}s",
            flush=True,
        )

        del X_gpu, ids_gpu, H_layer
        torch.cuda.empty_cache()

    f_f16.close()
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(
        description="SwiGLU-AWQ + MoE-Regularized GPU-GPTQ calibration for Hexagon NPU nonlinear MoE experts."
    )
    ap.add_argument("--fmt", required=True, choices=list(FMT_SPECS.keys()))
    ap.add_argument("--method", required=True, choices=["rtn_hdiag", "awq", "gptq", "awq_gptq"])
    ap.add_argument("--base-gguf", required=True, help="Quantized base GGUF whose routed experts match --fmt")
    ap.add_argument("--f16-gguf", required=True, help="Original unquantized F16 GGUF")
    ap.add_argument("--hess-dir", required=True, help="Output directory produced by hessian_dump")
    ap.add_argument("--out-gguf", required=True, help="Destination calibrated GGUF path")
    ap.add_argument("--gpus", default="0", help="Comma-separated GPU IDs (1 or 2 GPUs, e.g. '0' or '0,1')")
    ap.add_argument("--damp", type=float, default=0.25, help="Hessian Tikhonov damping factor (default: 0.25)")
    ap.add_argument("--tau-in", type=float, default=4096.0, help="Shrinkage pseudo-count toward layer Hessian")
    ap.add_argument("--batch-exp", type=int, default=32, help="Experts processed per GPU batch")
    ap.add_argument("--int-hmx", type=int, choices=[256, 512, 1024, 2048],
                    help="Refine HQ scales with simulated W8A8 at this K group size")
    ap.add_argument("--int-hmx-fwht", action="store_true", help="Simulate signed FWHT-32")
    args = ap.parse_args()
    if args.int_hmx_fwht and not args.int_hmx:
        ap.error("--int-hmx-fwht requires --int-hmx")
    if args.int_hmx and args.fmt == "iq2_nl":
        ap.error("--int-hmx requires HQ2, HQ3, HQ4 or HQ5")
    _require_torch()

    t_all = time.time()
    gpus = [int(x) for x in args.gpus.split(",")]
    if not (1 <= len(gpus) <= 2):
        raise ValueError(f"Expected 1 or 2 GPU IDs in --gpus (got {gpus})")

    _, f16_ts = parse_gguf(args.f16_gguf)
    _, base_ts = parse_gguf(args.base_gguf)

    spec = FMT_SPECS[args.fmt]
    expected_bytes = (256 * 512 * 2048 // spec["g"]) * spec["block_bytes"]
    expected_f16_bytes = 256 * 512 * 2048 * 2
    expected_dims = {
        "gate": (2048, 512, 256),
        "up": (2048, 512, 256),
        "down": (512, 2048, 256),
    }
    f16_offsets = {}
    for L in range(40):
        for kind in ("gate", "up", "down"):
            tname = f"blk.{L}.ffn_{kind}_exps.weight"
            if tname not in f16_ts:
                raise KeyError(f"Missing expected F16 routed expert tensor {tname} in {args.f16_gguf}")
            ti_f16 = f16_ts[tname]
            if ti_f16.ggml_type != 1:
                raise ValueError(
                    f"F16 GGUF tensor {tname} has ggml_type={ti_f16.ggml_type}, expected 1 (F16)"
                )
            if ti_f16.dims != expected_dims[kind]:
                raise ValueError(
                    f"F16 GGUF tensor {tname} dims {ti_f16.dims} != expected {expected_dims[kind]}"
                )
            if ti_f16.n_bytes() != expected_f16_bytes:
                raise ValueError(
                    f"F16 GGUF tensor {tname} byte size {ti_f16.n_bytes()} != expected {expected_f16_bytes}"
                )
            f16_offsets[tname] = ti_f16.abs_offset

            if tname not in base_ts:
                raise KeyError(f"Missing expected routed expert tensor {tname} in {args.base_gguf}")
            ti = base_ts[tname]
            if ti.ggml_type != spec["ggml_type"]:
                raise ValueError(
                    f"Base GGUF tensor {tname} has ggml_type={ti.ggml_type}, "
                    f"expected {spec['ggml_type']} for --fmt {args.fmt}"
                )
            if ti.dims != expected_dims[kind]:
                raise ValueError(
                    f"Base GGUF tensor {tname} dims {ti.dims} != expected {expected_dims[kind]}"
                )
            if ti.n_bytes() != expected_bytes:
                raise ValueError(
                    f"Base GGUF tensor {tname} byte size {ti.n_bytes()} != expected {expected_bytes}"
                )

    tmp_dir = args.out_gguf + ".layers_tmp"
    os.makedirs(tmp_dir, exist_ok=True)

    layer_splits = [list(range(i, 40, len(gpus))) for i in range(len(gpus))]
    jobs = [
        (
            layer_splits[i], gpus[i], args.fmt, args.method, args.f16_gguf, args.hess_dir, tmp_dir,
            args.damp, args.tau_in, args.batch_exp, f16_offsets, args.int_hmx, args.int_hmx_fwht
        )
        for i in range(len(gpus))
    ]

    all_stats = []
    if len(gpus) == 1:
        all_stats = process_layer_subset(jobs[0])
    else:
        with ProcessPoolExecutor(max_workers=len(gpus)) as ex:
            for res in ex.map(process_layer_subset, jobs):
                all_stats.extend(res)
    all_stats.sort(key=lambda x: x["layer"])

    print(f"[PATCH] Copying base GGUF -> {args.out_gguf} ...", flush=True)
    t_cp = time.time()
    shutil.copyfile(args.base_gguf, args.out_gguf)
    print(f"[PATCH] Copy done in {time.time() - t_cp:.1f}s. Patching 120 expert tensors...", flush=True)

    with open(args.out_gguf, "r+b") as f_out:
        for L in range(40):
            for kind, fname in [
                ("gate", f"L{L:02d}_gate.bin"),
                ("up", f"L{L:02d}_up.bin"),
                ("down", f"L{L:02d}_down.bin"),
            ]:
                tname = f"blk.{L}.ffn_{kind}_exps.weight"
                ti = base_ts[tname]
                with open(os.path.join(tmp_dir, fname), "rb") as f_bin:
                    data = f_bin.read()
                if len(data) != expected_bytes:
                    raise ValueError(f"Size mismatch {len(data)} != {expected_bytes} for {tname}")
                f_out.seek(ti.abs_offset)
                f_out.write(data)
    shutil.rmtree(tmp_dir)

    tot_g = sum(s["mse_gate"] for s in all_stats)
    tot_u = sum(s["mse_up"] for s in all_stats)
    tot_d = sum(s["mse_down"] for s in all_stats)
    summary = dict(
        fmt=args.fmt,
        method=args.method,
        int_hmx=args.int_hmx,
        int_hmx_fwht=args.int_hmx_fwht,
        damp=args.damp,
        tau_in=args.tau_in,
        out_gguf=args.out_gguf,
        elapsed_s=round(time.time() - t_all, 1),
        total_mse_gate=round(tot_g, 2),
        total_mse_up=round(tot_u, 2),
        total_mse_down=round(tot_d, 2),
        layers=all_stats,
    )
    meta_path = args.out_gguf + ".ptq_stats.json"
    with open(meta_path, "w", encoding="utf-8") as fm:
        json.dump(summary, fm, indent=2)
    print(
        f"[COMPLETE] {args.out_gguf} in {summary['elapsed_s']}s | "
        f"MSE gate={tot_g:.2f} up={tot_u:.2f} down={tot_d:.2f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
