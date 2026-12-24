#!/usr/bin/env python3
"""
High-Order Zero-Inference-Tax PTQ Pipeline (Exact-CD):
  SwiGLU-AWQ -> MoE-Regularized GPU-GPTQ -> Exact Full-Hessian Discrete Coordinate Descent (Exact-CD)
for Hexagon NPU UE5M3 Non-Linear Formats: IQ2_NL_G16 (2.500 bpw) & IQ3_NL_G16 (3.500 bpw).

Exact-CD alternates exact 1D discrete codebook argmin over all columns j=0..N_in-1
and exact 16-col block discrete UE5M3 scale argmin over {q-2, q-1, q, q+1, q+2},
maintaining the exact full-Hessian gradient G = (Q - W) @ H_reg incrementally.
Guaranteed monotonic descent on Tr((Q - W) H_reg (Q - W)^T) with zero inference tax.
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
        raise RuntimeError("PyTorch (with CUDA) is required to run cd_polish_calibrate.py")

if __package__:
    from .fused_ptq_kernels import exact_cd_polish_cuda, is_fused_cuda_available
    from .gguf_io import parse_gguf
    from .nl_packers import UE5M3_LUT_NP
    from .ptq_calibrate import (
        FMT_SPECS,
        compute_cholesky_U,
        compute_full_hessian_mse,
        compute_full_hessian_mse_tensor,
        gptq_quantize_batch,
        search_swiglu_awq_scales,
    )
else:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from fused_ptq_kernels import exact_cd_polish_cuda, is_fused_cuda_available  # type: ignore[no-redef]
    from gguf_io import parse_gguf  # type: ignore[no-redef]
    from nl_packers import UE5M3_LUT_NP  # type: ignore[no-redef]
    from ptq_calibrate import (  # type: ignore[no-redef]
        FMT_SPECS,
        compute_cholesky_U,
        compute_full_hessian_mse,
        compute_full_hessian_mse_tensor,
        gptq_quantize_batch,
        search_swiglu_awq_scales,
    )


@_no_grad
def exact_cd_polish_batch(
    W: torch.Tensor,
    H_reg: torch.Tensor,
    d_init_u8: torch.Tensor,
    idx_init_u8: torch.Tensor,
    fmt: str,
    lv: torch.Tensor,
    ue5m3_lut: torch.Tensor,
    n_sweeps: int = 5,
):
    """
    Exact Full-Hessian Cyclic Coordinate Descent on discrete codebook indices + discrete UE5M3 scales.
    W:           [B, N_out, N_in] float32
    H_reg:       [B, N_in, N_in]  float32
    d_init_u8:   [B, N_out, nb] uint8
    idx_init_u8: [B, N_out, nb, g] uint8
    """
    spec = FMT_SPECS[fmt]
    g = spec["g"]
    K = len(lv)
    B, N_out, N_in = W.shape
    nb = N_in // g
    dev = W.device

    if (
        W.is_cuda
        and is_fused_cuda_available()
        and spec["ue5m3"]
        and g == 16
        and 128 <= N_in <= 4096
        and ((N_in % 256 == 0) if N_in >= 2048 else (N_in % 128 == 0))
    ):
        return exact_cd_polish_cuda(
            W, H_reg, d_init_u8, idx_init_u8, lv, ue5m3_lut, n_sweeps=n_sweeps
        )

    d_u8 = d_init_u8.clone()
    idx = idx_init_u8.clone()
    zero_blk = d_u8 == 0
    d_f32 = ue5m3_lut[d_u8.to(torch.int32)]
    Q = (d_f32.unsqueeze(-1) * lv[idx.to(torch.int64)]).reshape(B, N_out, N_in)
    Q = torch.where(
        zero_blk.unsqueeze(-1).expand(B, N_out, nb, g).reshape(B, N_out, N_in),
        torch.zeros_like(Q),
        Q,
    )

    if n_sweeps <= 0:
        return d_u8, idx, Q

    G = torch.bmm(Q - W, H_reg)                              # [B, N_out, N_in]
    H_diag = torch.diagonal(H_reg, dim1=-2, dim2=-1)         # [B, N_in]
    lv_b = lv.view(1, 1, K)
    offsets_5 = torch.tensor([-2, -1, 0, 1, 2], dtype=torch.int32, device=dev).view(1, 1, 5)

    for sw in range(n_sweeps):
        # 1) Exact column-wise codebook CD sweep (alternating forward/backward order, zero GPU->CPU sync)
        col_order = range(N_in) if (sw % 2 == 0) else range(N_in - 1, -1, -1)
        for j in col_order:
            b_i = j // g
            k_i = j % g
            q_old = Q[:, :, j]
            d_col = d_f32[:, :, b_i]
            q_cands = d_col.unsqueeze(-1) * lv_b
            dq = q_cands - q_old.unsqueeze(-1)
            dloss = dq * G[:, :, j].unsqueeze(-1) + 0.5 * (dq * dq) * H_diag[:, j].view(B, 1, 1)
            best_k = dloss.argmin(dim=-1)
            zb = zero_blk[:, :, b_i]
            best_k = torch.where(zb, torch.zeros_like(best_k), best_k)
            q_new = torch.where(zb, torch.zeros_like(q_old), d_col * lv[best_k])
            delta = q_new - q_old
            Q[:, :, j] = q_new
            idx[:, :, b_i, k_i] = best_k.to(torch.uint8)
            G.addcmul_(delta.unsqueeze(-1), H_reg[:, j : j + 1, :])

        # 2) Exact 16-col block discrete UE5M3 scale CD sweep over {q-2, q-1, q, q+1, q+2} (zero sync)
        for b_i in range(nb):
            j0 = b_i * g
            j1 = j0 + g
            qc = d_u8[:, :, b_i].to(torch.int32)
            cands = (qc.unsqueeze(-1) + offsets_5).clamp(1, 0xF7)
            cands = torch.where(zero_blk[:, :, b_i].unsqueeze(-1), torch.zeros_like(cands), cands).to(torch.uint8)
            d_cands = ue5m3_lut[cands.to(torch.int32)]
            c_b = lv[idx[:, :, b_i, :].to(torch.int64)]
            H_bb = H_reg[:, j0:j1, j0:j1]
            cH = torch.bmm(c_b, H_bb)
            quad = (cH * c_b).sum(dim=-1)
            lin = (G[:, :, j0:j1] * c_b).sum(dim=-1)
            dd = d_cands - d_f32[:, :, b_i].unsqueeze(-1)
            dloss = dd * lin.unsqueeze(-1) + 0.5 * (dd * dd) * quad.unsqueeze(-1)
            best_c = dloss.argmin(dim=-1)
            d_new_u8 = torch.gather(cands, -1, best_c.unsqueeze(-1)).squeeze(-1)
            d_new_f32 = ue5m3_lut[d_new_u8.to(torch.int32)]
            dd_win = d_new_f32 - d_f32[:, :, b_i]
            dQ_b = dd_win.unsqueeze(-1) * c_b
            Q[:, :, j0:j1] += dQ_b
            d_u8[:, :, b_i] = d_new_u8
            d_f32[:, :, b_i] = d_new_f32
            G.add_(torch.bmm(dQ_b, H_reg[:, j0:j1, :]))

        # Periodically recompute exact G to eliminate any FP32 incremental drift
        if sw == n_sweeps - 2:
            G = torch.bmm(Q - W, H_reg)

    return d_u8, idx, Q


def process_layer_subset_cd(args_tuple):
    (
        layers, gpu_id, fmt, f16_gguf, hess_dir, out_tmp_dir,
        damp, damp_down, tau_in, batch_exp, n_sweeps, f16_offsets
    ) = args_tuple
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    dev = torch.device("cuda:0")
    spec = FMT_SPECS[fmt]
    g = spec["g"]
    lv = torch.tensor(spec["kvalues"], dtype=torch.float32, device=dev)
    mids = 0.5 * (lv[:-1] + lv[1:])
    ue5m3_lut = torch.tensor(UE5M3_LUT_NP, dtype=torch.float32, device=dev)

    n_tok_all = np.fromfile(os.path.join(hess_dir, "n_tok.i64"), dtype=np.int64).reshape(40, 256)
    f_f16 = open(f16_gguf, "rb")

    def read_f16_tensor(name, shape):
        f_f16.seek(f16_offsets[name])
        return np.fromfile(f_f16, dtype=np.float16, count=int(np.prod(shape))).reshape(shape)

    pack_torch_fn = spec["pack_torch_fn"]
    stats = []
    eye2048 = torch.eye(2048, device=dev, dtype=torch.float32).unsqueeze(0)
    eye512 = torch.eye(512, device=dev, dtype=torch.float32).unsqueeze(0)

    for L in layers:
        t0 = time.time()
        X_np = np.fromfile(os.path.join(hess_dir, f"X_L{L:02d}.fp16"), dtype=np.float16).reshape(-1, 2048)
        ids_np = np.fromfile(os.path.join(hess_dir, f"ids_L{L:02d}.i16"), dtype=np.int16).reshape(-1, 8)
        T = X_np.shape[0]
        X_gpu = torch.from_numpy(X_np).to(dev)
        ids_gpu = torch.from_numpy(ids_np).to(dev)

        H_layer = torch.zeros((2048, 2048), dtype=torch.float32, device=dev)
        for s0 in range(0, T, 32768):
            xc = X_gpu[s0 : s0 + 32768].float()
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

        flat_ids = ids_gpu.reshape(-1).to(torch.int64)
        tok_pos = torch.arange(T, device=dev, dtype=torch.int64).unsqueeze(1).expand(T, 8).reshape(-1)
        order = torch.argsort(flat_ids)
        sorted_ids = flat_ids[order]
        sorted_tok = tok_pos[order]
        counts = torch.bincount(sorted_ids, minlength=256)
        offsets_e = torch.zeros(257, dtype=torch.int64, device=dev)
        offsets_e[1:] = torch.cumsum(counts, dim=0)
        offsets_cpu = offsets_e.cpu().tolist()

        mse_g0_t = torch.zeros((), dtype=torch.float64, device=dev)
        mse_u0_t = torch.zeros((), dtype=torch.float64, device=dev)
        mse_d0_t = torch.zeros((), dtype=torch.float64, device=dev)
        mse_g1_t = torch.zeros((), dtype=torch.float64, device=dev)
        mse_u1_t = torch.zeros((), dtype=torch.float64, device=dev)
        mse_d1_t = torch.zeros((), dtype=torch.float64, device=dev)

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
            H_down_b = torch.where(pos_m.view(B, 1, 1), H_down_b, eye512)

            Wg = torch.from_numpy(W_gate_np[e0:e1]).to(dev, dtype=torch.float32)
            Wu = torch.from_numpy(W_up_np[e0:e1]).to(dev, dtype=torch.float32)
            Wd = torch.from_numpy(W_down_np[e0:e1]).to(dev, dtype=torch.float32)

            # 1) SwiGLU-AWQ
            s_awq = search_swiglu_awq_scales(Wu, Wd, H_in_b, H_down_b, nt_b, fmt, lv, mids, ue5m3_lut)
            Wu_eff = Wu / s_awq.unsqueeze(-1)
            Wd_eff = Wd * s_awq.unsqueeze(1)
            inv_s = 1.0 / s_awq
            H_down_eff = H_down_b * (inv_s.unsqueeze(-1) * inv_s.unsqueeze(-2))

            # Build regularized Hessians (asymmetric damp_down supported)
            dm_in = torch.diagonal(H_in_b, dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1)
            H_in_reg = 0.5 * (H_in_b + H_in_b.transpose(-1, -2)) + (damp * dm_in) * eye2048
            dm_dn = torch.diagonal(H_down_eff, dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-12)
            H_dn_reg = 0.5 * (H_down_eff + H_down_eff.transpose(-1, -2)) + (damp_down * dm_dn) * eye512

            # 2) MoE-Reg GPU-GPTQ init
            U_in = compute_cholesky_U(H_in_b, damp=damp)
            W_gu = torch.cat([Wg, Wu_eff], dim=1)
            d_gu0, i_gu0, Q_gu0 = gptq_quantize_batch(W_gu, U_in, fmt, lv, mids, ue5m3_lut)

            U_dn = compute_cholesky_U(H_down_eff, damp=damp_down)
            d_dn0, i_dn0, Q_dn0 = gptq_quantize_batch(Wd_eff, U_dn, fmt, lv, mids, ue5m3_lut)

            mse_g0_t += compute_full_hessian_mse_tensor(Q_gu0[:, :512], Wg, H_in_b)
            mse_u0_t += compute_full_hessian_mse_tensor(Q_gu0[:, 512:] * s_awq.unsqueeze(-1), Wu, H_in_b)
            mse_d0_t += compute_full_hessian_mse_tensor(Q_dn0 / s_awq.unsqueeze(1), Wd, H_down_b)

            # 3) Exact Full-Hessian Discrete Coordinate Descent
            d_gu, i_gu, Q_gu = exact_cd_polish_batch(
                W_gu, H_in_reg, d_gu0, i_gu0, fmt, lv, ue5m3_lut, n_sweeps=n_sweeps
            )
            d_dn, i_dn, Q_dn = exact_cd_polish_batch(
                Wd_eff, H_dn_reg, d_dn0, i_dn0, fmt, lv, ue5m3_lut, n_sweeps=n_sweeps
            )

            mse_g1_t += compute_full_hessian_mse_tensor(Q_gu[:, :512], Wg, H_in_b)
            mse_u1_t += compute_full_hessian_mse_tensor(Q_gu[:, 512:] * s_awq.unsqueeze(-1), Wu, H_in_b)
            mse_d1_t += compute_full_hessian_mse_tensor(Q_dn / s_awq.unsqueeze(1), Wd, H_down_b)

            out_gate[e0:e1] = pack_torch_fn(d_gu[:, :512], i_gu[:, :512]).cpu().numpy()
            out_up[e0:e1]   = pack_torch_fn(d_gu[:, 512:], i_gu[:, 512:]).cpu().numpy()
            out_down[e0:e1] = pack_torch_fn(d_dn, i_dn).cpu().numpy()

        mse_g0 = float(mse_g0_t.item())
        mse_u0 = float(mse_u0_t.item())
        mse_d0 = float(mse_d0_t.item())
        mse_g1 = float(mse_g1_t.item())
        mse_u1 = float(mse_u1_t.item())
        mse_d1 = float(mse_d1_t.item())

        out_gate.tofile(os.path.join(out_tmp_dir, f"L{L:02d}_gate.bin"))
        out_up.tofile(os.path.join(out_tmp_dir, f"L{L:02d}_up.bin"))
        out_down.tofile(os.path.join(out_tmp_dir, f"L{L:02d}_down.bin"))

        dt = time.time() - t0
        g_red = (1.0 - mse_g1 / max(mse_g0, 1e-12)) * 100
        d_red = (1.0 - mse_d1 / max(mse_d0, 1e-12)) * 100
        stats.append(
            dict(
                layer=L,
                mse_g0=mse_g0,
                mse_g1=mse_g1,
                mse_u0=mse_u0,
                mse_u1=mse_u1,
                mse_d0=mse_d0,
                mse_d1=mse_d1,
                sec=round(dt, 2),
            )
        )
        print(
            f"[GPU{gpu_id}] L{L:02d} (AWQ+GPTQ+CD/{fmt}) | "
            f"gate {mse_g0:.1f}->{mse_g1:.1f} ({g_red:+.1f}%) | "
            f"down {mse_d0:.1f}->{mse_d1:.1f} ({d_red:+.1f}%) | {dt:.1f}s",
            flush=True,
        )

        del X_gpu, ids_gpu, H_layer
        torch.cuda.empty_cache()

    f_f16.close()
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(
        description="SwiGLU-AWQ + MoE-Reg GPU-GPTQ + Exact-CD calibration for UE5M3 group-16 MoE experts."
    )
    ap.add_argument("--fmt", required=True, choices=["iq2_nl_g16", "iq3_nl_g16"])
    ap.add_argument("--base-gguf", required=True, help="Quantized base GGUF whose routed experts match --fmt")
    ap.add_argument("--f16-gguf", required=True, help="Original unquantized F16 GGUF")
    ap.add_argument("--hess-dir", required=True, help="Output directory produced by hessian_dump")
    ap.add_argument("--out-gguf", required=True, help="Destination calibrated GGUF path")
    ap.add_argument("--gpus", default="0", help="Comma-separated GPU IDs (1 or 2 GPUs, e.g. '0' or '0,1')")
    ap.add_argument("--damp", type=float, default=0.25, help="Input Hessian damping factor")
    ap.add_argument("--damp-down", type=float, default=0.08, help="Down-projection Hessian damping factor")
    ap.add_argument("--tau-in", type=float, default=4096.0, help="Shrinkage pseudo-count toward layer Hessian")
    ap.add_argument("--batch-exp", type=int, default=32, help="Experts processed per GPU batch")
    ap.add_argument("--sweeps", type=int, default=5, help="Number of Exact-CD full sweeps")
    args = ap.parse_args()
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
            layer_splits[i], gpus[i], args.fmt, args.f16_gguf, args.hess_dir, tmp_dir,
            args.damp, args.damp_down, args.tau_in, args.batch_exp, args.sweeps, f16_offsets
        )
        for i in range(len(gpus))
    ]

    all_stats = []
    if len(gpus) == 1:
        all_stats = process_layer_subset_cd(jobs[0])
    else:
        with ProcessPoolExecutor(max_workers=len(gpus)) as ex:
            for res in ex.map(process_layer_subset_cd, jobs):
                all_stats.extend(res)
    all_stats.sort(key=lambda x: x["layer"])

    print(f"[PATCH] Copying base GGUF -> {args.out_gguf} ...", flush=True)
    shutil.copyfile(args.base_gguf, args.out_gguf)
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

    tot_g0 = sum(s["mse_g0"] for s in all_stats)
    tot_g1 = sum(s["mse_g1"] for s in all_stats)
    tot_u0 = sum(s["mse_u0"] for s in all_stats)
    tot_u1 = sum(s["mse_u1"] for s in all_stats)
    tot_d0 = sum(s["mse_d0"] for s in all_stats)
    tot_d1 = sum(s["mse_d1"] for s in all_stats)
    summary = dict(
        fmt=args.fmt,
        method="awq_gptq_cd",
        damp=args.damp,
        damp_down=args.damp_down,
        tau_in=args.tau_in,
        sweeps=args.sweeps,
        out_gguf=args.out_gguf,
        elapsed_s=round(time.time() - t_all, 1),
        mse_gate_gptq=round(tot_g0, 2),
        mse_gate_cd=round(tot_g1, 2),
        mse_up_gptq=round(tot_u0, 2),
        mse_up_cd=round(tot_u1, 2),
        mse_down_gptq=round(tot_d0, 2),
        mse_down_cd=round(tot_d1, 2),
        layers=all_stats,
    )
    with open(args.out_gguf + ".ptq_stats.json", "w", encoding="utf-8") as fm:
        json.dump(summary, fm, indent=2)
    print(
        f"[COMPLETE] {args.out_gguf} in {summary['elapsed_s']}s | "
        f"gate {tot_g0:.1f}->{tot_g1:.1f} ({(1 - tot_g1 / max(tot_g0, 1e-12)) * 100:+.1f}%) | "
        f"up {tot_u0:.1f}->{tot_u1:.1f} ({(1 - tot_u1 / max(tot_u0, 1e-12)) * 100:+.1f}%) | "
        f"down {tot_d0:.1f}->{tot_d1:.1f} ({(1 - tot_d1 / max(tot_d0, 1e-12)) * 100:+.1f}%)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
