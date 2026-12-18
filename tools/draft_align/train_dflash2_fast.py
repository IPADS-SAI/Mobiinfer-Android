#!/usr/bin/env python3
"""Accelerated Shortlist-Aware DFlash2 Quant-Drift Alignment Trainer.

Lossless optimizations (mathematically equivalent objective & effective batch):
  1. Fused Triton GGML Q4_0 / Q8_0 STE QAT cached once per optimizer step.
  2. Split-KV shared-context GQA attention with packed micro-batching (default M=4).
  3. Shared single-layer torch.compile(dynamic=True) compiled once for all 5 layers.
  4. Optional whole-dataset GPU VRAM preload (zero memmap I/O in inner loop).
  5. Fused AdamW + zero-alloc torch._foreach_* L2SP & EMA updates.
  6. Batched cached-QAT validation + seamless multi-GPU DDP via torchrun.
"""

import argparse
from collections import defaultdict
import json
import math
import os
import struct
import sys
import time
from typing import Dict, List, Optional, Tuple


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_csv_list(raw: str) -> List[str]:
    return [tok.strip() for tok in raw.split(",") if tok.strip()]


def parse_ctrl_id_range(raw: str) -> Optional[Tuple[int, int]]:
    if not raw.strip():
        return None
    parts = [int(x.strip()) for x in raw.split(",")]
    if len(parts) != 2 or parts[0] >= parts[1]:
        raise ValueError(f"--ctrl-id-range must be 'start,end' with start < end, got: {raw!r}")
    return parts[0], parts[1]


def discover_dumped_shards(data_dir: str, explicit_shards: str = "") -> List[str]:
    """Discover shard names that have both <name>.meta.json and <name>_data.htap.f16."""
    if explicit_shards:
        names = parse_csv_list(explicit_shards)
        for s in names:
            for req in (f"{s}.meta.json", f"{s}.bin", f"{s}_data.htap.f16"):
                p = os.path.join(data_dir, req)
                if not os.path.exists(p):
                    raise FileNotFoundError(f"Missing required shard file: {p}")
        return names

    found = []
    for fname in sorted(os.listdir(data_dir)):
        if fname.endswith("_data.htap.f16"):
            sname = fname[: -len("_data.htap.f16")]
            if os.path.exists(os.path.join(data_dir, f"{sname}.meta.json")) and os.path.exists(
                os.path.join(data_dir, f"{sname}.bin")
            ):
                found.append(sname)
    if not found:
        raise FileNotFoundError(f"No dumped shards (*_data.htap.f16 + *.meta.json + *.bin) found in {data_dir}")
    return found


def resolve_bucket_name(shard_name: str, seq_meta: Dict) -> str:
    """Resolve evaluation/sampling bucket name from sequence metadata or shard stem."""
    bk = seq_meta.get("bucket")
    if bk:
        return str(bk)
    for prefix in ("q3k_", "q40_", "q2k_", "ex_"):
        if shard_name.startswith(prefix):
            return shard_name[len(prefix):]
    return shard_name


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Accelerated shortlist-aware DFlash2 quant-drift alignment trainer (QAT + KL/CE/D-PACE/EAL/margin)."
    )
    ap.add_argument("--init-f16", required=True, help="Initial DFlash2 F16 GGUF checkpoint")
    ap.add_argument("--sl-ids-npy", required=True, help="Sorted int32 numpy array of shortlist token IDs")
    ap.add_argument("--sl-out-f32-npy", required=True, help="Initial shortlist LM-head weight [n_sl, n_embd] numpy array")
    ap.add_argument("--out-f16", required=True, help="Output path for best aligned DFlash2 F16 GGUF")
    ap.add_argument("--out-head-npy", default="", help="Optional output path for best trained shortlist head (.npy)")
    ap.add_argument("--base-data-dir", required=True, help="Primary dumped rollout directory containing *.bin/*.meta.json/*_data.*")
    ap.add_argument("--extra-data-dir", default="", help="Optional extra train-only dumped rollout directory")
    ap.add_argument("--shards", default="", help="Comma-separated shard names in --base-data-dir (default: auto-discover)")
    ap.add_argument("--target-io-pt", default="", help="Path to target_io.pt containing 'token_embd.weight' (default: <base-data-dir>/target_io.pt)")
    ap.add_argument("--target-gguf", default="", help="Alternative to --target-io-pt: read token_embd.weight directly from target GGUF")
    ap.add_argument("--ctrl-id-range", default="", help="Optional 'start,end' half-open control-token ID range to assert in shortlist (e.g. 248044,248077 for Qwen4)")
    ap.add_argument("--noncausal-prob", type=float, default=0.20, help="Probability of sampling non-causal intra-block mask (default: 0.20)")
    ap.add_argument("--block-sizes", default="4,6", help="Comma-separated training block sizes B (default: 4,6)")
    ap.add_argument("--block-probs", default="0.45,0.55", help="Comma-separated sampling probabilities for --block-sizes")
    ap.add_argument("--dpace-beta", type=float, default=0.20, help="D-PACE position weighting smoothing factor beta (default: 0.20)")
    ap.add_argument("--qat-trunk", action="store_true", help="Enable Q4_0 STE QAT on fc + all 5 transformer layers")
    ap.add_argument("--qat-sel-mode", choices=["none", "q8_0", "q4_0"], default="q4_0", help="QAT precision for selector weights (default: q4_0)")
    ap.add_argument("--train-head", action="store_true", help="Jointly fine-tune shortlist LM head")
    ap.add_argument("--qat-head", action="store_true", help="Enable Q4_0 STE QAT on shortlist LM head")
    ap.add_argument("--head-lr", type=float, default=2.0e-5)
    ap.add_argument("--head-l2sp", type=float, default=2.0e-3)
    ap.add_argument("--head-eps", type=float, default=1.0e-4)
    ap.add_argument("--eval-qat", action="store_true", help="Evaluate validation checkpoints with QAT enabled")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--eval-mid", action="store_true", help="Run an extra validation pass at mid-epoch")
    ap.add_argument("--anchors-max", type=int, default=56)
    ap.add_argument("--trunk-lr", type=float, default=1.8e-5)
    ap.add_argument("--fc-lr-mult", type=float, default=2.0)
    ap.add_argument("--sel-hid-lr", type=float, default=1.0e-4)
    ap.add_argument("--sel-emb-lr", type=float, default=4.5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.005)
    ap.add_argument("--l2sp-lambda", type=float, default=1.2e-4)
    ap.add_argument("--emb-anchor-reg", type=float, default=1.5e-3)
    ap.add_argument("--unary-w", type=float, default=0.35)
    ap.add_argument("--sel-w", type=float, default=0.65)
    ap.add_argument("--kl-w", type=float, default=0.45)
    ap.add_argument("--sel-topk", type=int, default=24)
    ap.add_argument("--sel-drop", type=float, default=0.12)
    ap.add_argument("--sel-ss-prob", type=float, default=0.30)
    ap.add_argument("--sel-ss-frac", type=float, default=0.50)
    ap.add_argument("--pw-reg", type=float, default=0.001)
    ap.add_argument("--eal-w", type=float, default=1.2)
    ap.add_argument("--eal-tau", type=float, default=1.0)
    ap.add_argument("--margin-w", type=float, default=0.8)
    ap.add_argument("--margin-m", type=float, default=0.5)
    ap.add_argument("--margin-tau", type=float, default=1.0)
    ap.add_argument("--rkl-alpha", type=float, default=0.30)
    ap.add_argument("--srkl-skew", type=float, default=0.10)
    ap.add_argument("--ema-decay", type=float, default=0.992)
    ap.add_argument("--zh-mult", type=int, default=1, help="Upsampling multiplier for 'zh_qa' bucket")
    ap.add_argument("--agent-mult", type=int, default=1, help="Upsampling multiplier for 'agent' bucket")
    ap.add_argument("--seed", type=int, default=1061)
    ap.add_argument("--eval-causal", action="store_true", help="Evaluate using causal intra-block attention")
    ap.add_argument("--export-causal", action="store_true", help="Write dflash.attention.causal=1 when exporting GGUF")
    ap.add_argument("--eval-b1", type=int, default=6, help="First validation block size (default: 6 -> n_draft=5)")
    ap.add_argument("--eval-b2", type=int, default=7, help="Second validation block size (default: 7 -> n_draft=6)")
    ap.add_argument("--eff-batch", type=int, default=4, help="Effective sequences per optimizer step (default: 4)")
    ap.add_argument("--micro-batch", type=int, default=4, help="Packed sequences per forward/backward pass (default: 4)")
    ap.add_argument("--preload-gpu", choices=["auto", "on", "off"], default="auto", help="Preload htap/logits into GPU VRAM (default: auto)")
    ap.add_argument("--no-compile", action="store_true", help="Disable torch.compile on the shared layer body")
    ap.add_argument("--no-length-bucket", action="store_true", help="Disable local 32-seq length bucketing")
    return ap


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()

    import numpy as np
    import torch
    import torch.distributed as dist
    import torch.nn as nn
    import torch.nn.functional as F

    if SCRIPT_DIR not in sys.path:
        sys.path.insert(0, SCRIPT_DIR)

    from dflash2_fast_pt import DFlash2FullModelFast, MASK_TOKEN_ID
    from triton_q4_0 import fake_q4_0_triton, fake_q8_0_triton, ste_from_cached, ste_q4_0_fast, ste_q8_0_fast

    def dpace_weights_batched(probs_gt: torch.Tensor, blk_valid: torch.Tensor, beta: float) -> torch.Tensor:
        """Exact per-sequence D-PACE expected-acceptance position weighting (stop-grad)."""
        with torch.no_grad():
            T = probs_gt.shape[-1]
            a = (1.0 - beta) * probs_gt.float().clamp(0.0, 1.0) + beta
            cp = torch.cumprod(a, dim=-1)
            w = torch.flip(torch.cumsum(torch.flip(cp, dims=[-1]), dim=-1), dims=[-1])
            bv = blk_valid.unsqueeze(-1).float()
            w = w * bv
            denom = (bv.sum(dim=(1, 2), keepdim=True) * T).clamp_min(1.0)
            w_mean = w.sum(dim=(1, 2), keepdim=True) / denom
            return w / w_mean.clamp_min(1e-6)

    def ste_sel_emb(emb: torch.Tensor, mode: str) -> torch.Tensor:
        if mode == "q4_0":
            return ste_q4_0_fast(emb, True, out_bf16=False)
        if mode == "q8_0":
            return ste_q8_0_fast(emb, True, out_bf16=False)
        return emb

    def fake_sel_emb_no_grad(emb: torch.Tensor, mode: str) -> torch.Tensor:
        if mode == "q4_0":
            return fake_q4_0_triton(emb, out_bf16=False)
        if mode == "q8_0":
            return fake_q8_0_triton(emb, out_bf16=False)
        return emb

    def selector_scores_sl_qat_reg(model, out_h_pred, unary_cand, cand_global, pred_ids, qat_sel_mode="q4_0", sel_drop=0.0):
        w_hid = model.get_sel_hidden_w(use_grad=True)
        gate = F.linear(out_h_pred, w_hid)
        p_emb = ste_sel_emb(F.embedding(pred_ids, model.selector_predecessor), qat_sel_mode)
        s_emb = ste_sel_emb(F.embedding(cand_global, model.selector_successor), qat_sel_mode)
        cond = p_emb.float() * gate.float()
        pw_raw = (s_emb.float() * cond.unsqueeze(-2)).sum(dim=-1)
        pw = pw_raw
        if sel_drop > 0.0 and model.training:
            keep = (torch.rand(pred_ids.shape, device=pred_ids.device) >= sel_drop).float().unsqueeze(-1)
            pw = pw * keep
        return unary_cand.float() + pw, p_emb, s_emb, pw_raw

    @torch.no_grad()
    def selector_greedy_walk_sl_qat(model, out_h_pred, logits_sl, sl_ids_t, anchor_tokens, top_k=16, qat_sel_mode="q4_0"):
        orig_prefix = out_h_pred.shape[:-2]
        T = out_h_pred.shape[-2]
        N_flat = int(np.prod(orig_prefix))
        oh = out_h_pred.reshape(N_flat, T, -1)
        lg = logits_sl.reshape(N_flat, T, -1)
        anc_tok = anchor_tokens.reshape(N_flat)

        unary_vals, cand_local = torch.topk(lg, top_k, dim=-1)
        cand_global = sl_ids_t[cand_local]
        w_hid = model.get_sel_hidden_w(use_grad=False)
        gate = F.linear(oh, w_hid).float()
        prev_tok = anc_tok
        sel_preds = torch.empty((N_flat, T), dtype=torch.long, device=cand_global.device)
        s_emb_all = fake_sel_emb_no_grad(F.embedding(cand_global, model.selector_successor), qat_sel_mode).float()
        for pos in range(T):
            p_emb = fake_sel_emb_no_grad(F.embedding(prev_tok, model.selector_predecessor), qat_sel_mode).float()
            cond = p_emb * gate[:, pos, :]
            pw = (s_emb_all[:, pos, :, :] * cond.unsqueeze(1)).sum(dim=-1)
            sc = unary_vals[:, pos, :].float() + pw
            best_k = sc.argmax(dim=-1)
            chosen = cand_global[:, pos, :].gather(1, best_k.unsqueeze(1)).squeeze(1)
            sel_preds[:, pos] = chosen
            prev_tok = chosen
        return sel_preds.reshape(*orig_prefix, T), cand_global[:, :, 0].reshape(*orig_prefix, T)

    def load_shard_files(data_dir, sname, preload_gpu=True, device="cuda"):
        with open(os.path.join(data_dir, f"{sname}.meta.json"), "r", encoding="utf-8") as fm:
            meta = json.load(fm)
        dmeta_path = os.path.join(data_dir, f"{sname}_data.meta.json")
        dmeta = {}
        if os.path.exists(dmeta_path):
            with open(dmeta_path, "r", encoding="utf-8") as fdm:
                dmeta = json.load(fdm)

        N = int(meta["total_tokens"])
        n_enc = int(dmeta.get("n_enc", 10240))
        topk = int(dmeta.get("topk", 16))

        with open(os.path.join(data_dir, f"{sname}.bin"), "rb") as f:
            n_seqs = struct.unpack("<i", f.read(4))[0]
            seqs_tok = [
                np.frombuffer(f.read(struct.unpack("<i", f.read(4))[0] * 4), dtype=np.int32).copy()
                for _ in range(n_seqs)
            ]

        toks_flat = np.empty(N, dtype=np.int32)
        for si, sm in enumerate(meta["seqs"]):
            off, L = sm["offset"], sm["len"]
            toks_flat[off : off + L] = seqs_tok[si]

        htap_path = os.path.join(data_dir, f"{sname}_data.htap.f16")
        tkid_path = os.path.join(data_dir, f"{sname}_data.topk_ids.i32")
        tklg_path = os.path.join(data_dir, f"{sname}_data.topk_logits.f16")

        if preload_gpu:
            x_cpu = np.memmap(htap_path, dtype=np.float16, mode="r", shape=(N, n_enc))
            X_gpu = torch.empty((N, n_enc), dtype=torch.bfloat16, device=device)
            chunk = 32768
            for start in range(0, N, chunk):
                end = min(start + chunk, N)
                X_gpu[start:end].copy_(torch.from_numpy(np.array(x_cpu[start:end], dtype=np.float16)), non_blocking=False)
            del x_cpu
            TK_ID = torch.from_numpy(np.fromfile(tkid_path, dtype=np.int32).reshape(N, topk)).to(device=device)
            TK_LG = torch.from_numpy(np.fromfile(tklg_path, dtype=np.float16).reshape(N, topk)).to(device=device)
            TOKS = torch.from_numpy(toks_flat.astype(np.int64)).to(device=device)
            return {"meta": meta, "n_enc": n_enc, "topk": topk, "X": X_gpu, "TK_ID": TK_ID, "TK_LG": TK_LG, "TOKS": TOKS, "on_gpu": True}
        else:
            X = np.memmap(htap_path, dtype=np.float16, mode="r", shape=(N, n_enc))
            TK_ID = np.memmap(tkid_path, dtype=np.int32, mode="r", shape=(N, topk))
            TK_LG = np.memmap(tklg_path, dtype=np.float16, mode="r", shape=(N, topk))
            return {"meta": meta, "n_enc": n_enc, "topk": topk, "X": X, "TK_ID": TK_ID, "TK_LG": TK_LG, "TOKS": toks_flat, "on_gpu": False}

    def load_target_token_embd(device):
        if args.target_gguf:
            import gguf

            reader = gguf.GGUFReader(args.target_gguf)
            t_map = {t.name: t for t in reader.tensors}
            if "token_embd.weight" not in t_map:
                raise KeyError(f"token_embd.weight not found in {args.target_gguf}")
            arr = gguf.quants.dequantize(t_map["token_embd.weight"].data, t_map["token_embd.weight"].tensor_type)
            return torch.from_numpy(np.array(arr, dtype=np.float32)).to(device=device, dtype=torch.bfloat16)

        io_path = args.target_io_pt or os.path.join(args.base_data_dir, "target_io.pt")
        if not os.path.exists(io_path):
            raise FileNotFoundError(
                f"Target embedding file not found: {io_path}. "
                f"Pass --target-io-pt <path> or --target-gguf <target.gguf>."
            )
        io = torch.load(io_path, map_location="cpu", weights_only=True)
        return io["token_embd.weight"].to(device=device, dtype=torch.bfloat16)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    if is_ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    device = torch.device(f"cuda:{local_rank}" if is_ddp else "cuda:0")
    is_main = rank == 0

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    t0_start = time.time()
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    rng = np.random.default_rng(args.seed)

    per_rank_batch = max(1, args.eff_batch // world_size)
    micro_batch = min(args.micro_batch, per_rank_batch)
    local_grad_accum = max(1, (per_rank_batch + micro_batch - 1) // micro_batch)
    use_compile = not args.no_compile

    tok_embd = load_target_token_embd(device)
    n_vocab = int(tok_embd.shape[0])
    n_embd = int(tok_embd.shape[1])

    sl_ids_np = np.load(args.sl_ids_npy).astype(np.int32)
    n_sl = len(sl_ids_np)
    assert bool(np.all(sl_ids_np[:-1] < sl_ids_np[1:])), "Shortlist IDs must be strictly sorted!"
    ctrl_range = parse_ctrl_id_range(args.ctrl_id_range)
    if ctrl_range is not None:
        c0, c1 = ctrl_range
        ctrl_present = len(set(range(c0, c1)) & set(sl_ids_np.tolist()))
        assert ctrl_present == (c1 - c0), f"Shortlist missing control tokens in [{c0},{c1}): {ctrl_present}/{c1 - c0}"

    sl_ids_t = torch.from_numpy(sl_ids_np.astype(np.int64)).to(device)
    global_to_local = torch.full((max(n_vocab, int(sl_ids_np.max()) + 1),), -1, dtype=torch.long, device=device)
    global_to_local[sl_ids_t] = torch.arange(n_sl, dtype=torch.long, device=device)

    sl_out_f32_np = np.load(args.sl_out_f32_npy).astype(np.float32)
    assert sl_out_f32_np.shape == (n_sl, n_embd), f"Expected {(n_sl, n_embd)}, got {sl_out_f32_np.shape}"

    block_sizes = [int(x) for x in args.block_sizes.split(",")]
    block_probs = np.array([float(x) for x in args.block_probs.split(",")], dtype=np.float64)
    block_probs /= block_probs.sum()

    base_shard_names = discover_dumped_shards(args.base_data_dir, args.shards)
    extra_shard_names = discover_dumped_shards(args.extra_data_dir) if args.extra_data_dir and os.path.isdir(args.extra_data_dir) else []

    skip_ids = set()
    for d in (args.base_data_dir, args.extra_data_dir):
        if d:
            audit_path = os.path.join(d, "leakage_audit.json")
            if os.path.exists(audit_path):
                with open(audit_path, "r", encoding="utf-8") as fa:
                    audit = json.load(fa)
                skip_ids.update(audit.get("cur_skip_src_val_dup_ids", []))

    total_htap_bytes = 0
    for sname in base_shard_names:
        p1 = os.path.join(args.base_data_dir, f"{sname}_data.htap.f16")
        if os.path.exists(p1):
            total_htap_bytes += os.path.getsize(p1)
    for sname in extra_shard_names:
        p2 = os.path.join(args.extra_data_dir, f"{sname}_data.htap.f16")
        if os.path.exists(p2):
            total_htap_bytes += os.path.getsize(p2)

    free_vram, _ = torch.cuda.mem_get_info(device)
    if args.preload_gpu == "auto":
        preload_gpu = (total_htap_bytes + 24 * (1024 ** 3)) < free_vram
    else:
        preload_gpu = args.preload_gpu == "on"

    t_load0 = time.time()
    shards = {}
    train_items = []
    val_sets = defaultdict(list)
    counts = defaultdict(int)
    base_tr_cnt, extra_tr_cnt = 0, 0

    for sname in base_shard_names:
        sh = load_shard_files(args.base_data_dir, sname, preload_gpu=preload_gpu, device=device)
        shards[f"base:{sname}"] = sh
        for si, sm in enumerate(sh["meta"]["seqs"]):
            bk = resolve_bucket_name(sname, sm)
            if sm.get("split", "train") == "train":
                if sm.get("id") in skip_ids:
                    continue
                mult = args.zh_mult if bk == "zh_qa" else (args.agent_mult if bk == "agent" else 1)
                for _ in range(mult):
                    train_items.append((f"base:{sname}", si, sm))
                counts[bk] += mult
                base_tr_cnt += 1
            else:
                val_sets[bk].append((f"base:{sname}", si, sm))

    for sname in extra_shard_names:
        ex_sh = load_shard_files(args.extra_data_dir, sname, preload_gpu=preload_gpu, device=device)
        shards[f"extra:{sname}"] = ex_sh
        for si, sm in enumerate(ex_sh["meta"]["seqs"]):
            if sm.get("split", "train") != "train":
                raise ValueError(f"Non-train sequence in extra shard {sname}: id={sm.get('id')}")
            bk = resolve_bucket_name(sname, sm)
            mult = args.zh_mult if bk == "zh_qa" else (args.agent_mult if bk == "agent" else 1)
            for _ in range(mult):
                train_items.append((f"extra:{sname}", si, sm))
            counts[bk] += mult
            extra_tr_cnt += 1

    val_buckets = sorted(val_sets.keys())
    first_sh = next(iter(shards.values()))
    n_enc = int(first_sh["n_enc"])
    topk = int(first_sh["topk"])
    t_load_s = time.time() - t_load0

    if is_main:
        print(
            f"FAST-v2 SHORTLIST DFlash2 FT | world={world_size} micro_b={micro_batch} accum={local_grad_accum} "
            f"(eff_b={world_size * micro_batch * local_grad_accum}) preload_gpu={preload_gpu} "
            f"({total_htap_bytes / 1024**3:.1f}GiB/{t_load_s:.1f}s) compile={use_compile} "
            f"| n_sl={n_sl} n_enc={n_enc} topk={topk} train_head={args.train_head} qat_sel={args.qat_sel_mode} "
            f"| train={base_tr_cnt}+{extra_tr_cnt}={len(train_items)} {dict(counts)} val_buckets={val_buckets} "
            f"| B={block_sizes} ep={args.epochs} seed={args.seed}",
            flush=True,
        )

    model = DFlash2FullModelFast(args.init_f16).to(device)
    model.init_qat_buffers()
    if use_compile:
        model.enable_compile()

    if args.train_head:
        lm_head_param = nn.Parameter(torch.from_numpy(sl_out_f32_np).to(device))
        lm_head_qbuf = torch.empty(lm_head_param.shape, device=device, dtype=torch.bfloat16)
        init_head_ref = lm_head_param.detach().clone()
        ema_head = lm_head_param.detach().clone() if args.ema_decay > 0.0 else None
    else:
        lm_head_param = None
        lm_head_qbuf = None
        lm_head_frozen_bf16 = torch.from_numpy(sl_out_f32_np).to(device=device, dtype=torch.bfloat16)
        init_head_ref = None
        ema_head = None

    @torch.no_grad()
    def refresh_all_qat(qat_trunk=args.qat_trunk, qat_sel_mode=args.qat_sel_mode, qat_head=args.qat_head, head_tensor=None):
        model.refresh_qat_cache(qat_trunk=qat_trunk, qat_sel_mode=qat_sel_mode)
        if lm_head_qbuf is not None:
            src = lm_head_param.data if head_tensor is None else head_tensor
            if qat_head:
                fake_q4_0_triton(src, out_bf16=True, out=lm_head_qbuf)
            else:
                lm_head_qbuf.copy_(src)

    init_sel_p = model.selector_predecessor.detach().clone().to(dtype=torch.bfloat16)
    init_sel_s = model.selector_successor.detach().clone().to(dtype=torch.bfloat16)

    l2sp_params, l2sp_refs = [], []
    if args.l2sp_lambda > 0.0:
        for n, p in model.named_parameters():
            if n not in ("selector_predecessor", "selector_successor"):
                l2sp_params.append(p)
                l2sp_refs.append(p.detach().clone())

    all_model_params = list(model.parameters())
    ema_params = {n: p.detach().clone() for n, p in model.named_parameters()} if args.ema_decay > 0.0 else None
    ema_p_list = [p for _, p in model.named_parameters()] if ema_params is not None else []
    ema_buf_list = [ema_params[n] for n, _ in model.named_parameters()] if ema_params is not None else []
    if ema_params is not None and ema_head is not None:
        ema_p_list.append(lm_head_param)
        ema_buf_list.append(ema_head)

    @torch.no_grad()
    def eval_val_B(m, head_bf16, items, causal, block_size, sel_qmode, eval_bs=8):
        m.eval()
        T = block_size - 1
        js_s = torch.zeros(T, dtype=torch.long, device=device)
        nb = 0
        valid_items = [(sn, si, sm) for (sn, si, sm) in items if sm["len"] - sm["pref_len"] >= max(10, block_size + 2)]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for st in range(0, len(valid_items), eval_bs):
                grp = valid_items[st : st + eval_bs]
                ancs, lens, kept = [], [], []
                for sn, si, sm in grp:
                    off, L, pref = sm["offset"], sm["len"], sm["pref_len"]
                    a = torch.arange(pref, L - block_size, 4, device=device)[:40]
                    if a.numel() == 0:
                        continue
                    ancs.append(a)
                    lens.append(L)
                    kept.append((sn, si, sm))
                if not kept:
                    continue
                M = len(kept)
                Lmax = ((max(lens) + 63) // 64) * 64
                max_k = max(a.numel() for a in ancs)
                h_pad = torch.zeros((M, Lmax, n_enc), device=device, dtype=torch.bfloat16)
                anc_pad = torch.zeros((M, max_k), device=device, dtype=torch.long)
                blk_tokens = torch.full((M, max_k, block_size), MASK_TOKEN_ID, device=device, dtype=torch.long)
                blk_valid = torch.zeros((M, max_k), device=device, dtype=torch.bool)
                tg = torch.zeros((M, max_k, T), device=device, dtype=torch.long)
                for i, ((sn, si, sm), a) in enumerate(zip(kept, ancs)):
                    sh = shards[sn]
                    off, L = sm["offset"], sm["len"]
                    k = a.numel()
                    if sh["on_gpu"]:
                        h_pad[i, :L] = sh["X"][off : off + L]
                        toks = sh["TOKS"][off : off + L]
                        pm = a.unsqueeze(1) + m.pos_arange[1:block_size].unsqueeze(0)
                        tg[i, :k] = sh["TK_ID"][off + pm - 1, 0].long()
                    else:
                        h_pad[i, :L] = torch.from_numpy(np.array(sh["X"][off : off + L], dtype=np.float16)).to(
                            device=device, dtype=torch.bfloat16
                        )
                        toks = torch.from_numpy(sh["TOKS"][off : off + L].astype(np.int64)).to(device=device)
                        pm = a.unsqueeze(1) + m.pos_arange[1:block_size].unsqueeze(0)
                        tg[i, :k] = torch.from_numpy(np.array(sh["TK_ID"][off + pm.cpu().numpy() - 1, 0], dtype=np.int64)).to(device)
                    anc_pad[i, :k] = a
                    blk_tokens[i, :k, 0] = toks[a]
                    blk_valid[i, :k] = True
                out_h = m.forward_batched(h_pad, blk_tokens, anc_pad, tok_embd, block_size=block_size, causal=causal)
                logits_sl = F.linear(out_h[:, :, 1:, :], head_bf16)
                sel_preds, _ = selector_greedy_walk_sl_qat(
                    m,
                    out_h[:, :, 1:, :],
                    logits_sl,
                    sl_ids_t,
                    blk_tokens[:, :, 0],
                    top_k=16,
                    qat_sel_mode=sel_qmode,
                )
                hit = (sel_preds == tg).to(torch.long).cumprod(dim=-1) * blk_valid.unsqueeze(-1).to(torch.long)
                js_s += hit.sum(dim=(0, 1))
                nb += int(blk_valid.sum().item())
        return float(1.0 + (js_s.double() / max(nb, 1)).sum().item())

    @torch.no_grad()
    def eval_all(m, head_tensor):
        sel_qmode = args.qat_sel_mode if args.eval_qat else "none"
        m.refresh_qat_cache(qat_trunk=args.eval_qat, qat_sel_mode=sel_qmode)
        if head_tensor is None:
            head_bf16 = lm_head_frozen_bf16
        elif args.eval_qat and args.qat_head:
            fake_q4_0_triton(head_tensor, out_bf16=True, out=lm_head_qbuf)
            head_bf16 = lm_head_qbuf
        else:
            lm_head_qbuf.copy_(head_tensor)
            head_bf16 = lm_head_qbuf
        bk_res = {}
        for bk in val_buckets:
            bk_res[bk] = (
                eval_val_B(m, head_bf16, val_sets[bk], args.eval_causal, args.eval_b1, sel_qmode),
                eval_val_B(m, head_bf16, val_sets[bk], args.eval_causal, args.eval_b2, sel_qmode),
            )
        return bk_res

    def comp_score(d):
        if not d:
            return 0.0
        w_bk = 1.0 / len(d)
        return sum(w_bk * (0.45 * d[k][0] + 0.55 * d[k][1]) for k in d)

    def log_eval(tag, d):
        if not d:
            print(f"  [{tag} | no val buckets]", flush=True)
            return
        m1 = np.mean([d[k][0] for k in d])
        m2 = np.mean([d[k][1] for k in d])
        mode = "ca" if args.eval_causal else "nc"
        parts = " | ".join(f"{k}:{d[k][0]:.3f}/{d[k][1]:.3f}" for k in sorted(d.keys()))
        print(f"  [{tag} | {mode} B{args.eval_b1}={m1:.4f} B{args.eval_b2}={m2:.4f}] {parts}", flush=True)

    best_score, best_tag, best_res, best_state, best_head = -1.0, "ep0", None, None, None
    if is_main:
        t_ev0 = time.time()
        r0 = eval_all(model, lm_head_param)
        best_score = comp_score(r0)
        best_res = r0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_head = lm_head_param.detach().cpu().clone() if args.train_head else None
        log_eval(f"ep0 sc={best_score:.4f} ({time.time() - t_ev0:.1f}s)", r0)

    fc_params, trunk_params = [], []
    for name, p in model.named_parameters():
        if name in ("fc", "enc_norm"):
            fc_params.append(p)
        elif name in ("selector_hidden", "selector_predecessor", "selector_successor"):
            continue
        else:
            trunk_params.append(p)

    opt = torch.optim.AdamW(
        [
            {"params": trunk_params, "lr": args.trunk_lr, "base_lr": args.trunk_lr, "weight_decay": args.weight_decay},
            {"params": fc_params, "lr": args.trunk_lr * args.fc_lr_mult, "base_lr": args.trunk_lr * args.fc_lr_mult, "weight_decay": args.weight_decay},
            {"params": [model.selector_hidden], "lr": args.sel_hid_lr, "base_lr": args.sel_hid_lr, "weight_decay": args.weight_decay},
            {"params": [model.selector_predecessor, model.selector_successor], "lr": args.sel_emb_lr, "base_lr": args.sel_emb_lr, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
        fused=True,
    )

    opt_head = None
    if args.train_head:
        opt_head = torch.optim.AdamW(
            [{"params": [lm_head_param], "lr": args.head_lr, "base_lr": args.head_lr, "weight_decay": 0.0}],
            betas=(0.9, 0.95),
            eps=args.head_eps,
            fused=True,
        )

    total_steps = args.epochs * len(train_items)
    warmup = int(0.06 * total_steps)
    step = 0

    def lr_scale(st):
        if st < warmup:
            return (st + 1) / max(warmup, 1)
        prog = (st - warmup) / max(total_steps - warmup, 1)
        return 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    K = args.sel_topk
    ce_w = 1.0 - args.kl_w
    kl_w = args.kl_w

    def compute_batch_loss(batch_specs, causal_flag, B, do_ss):
        T = B - 1
        max_anc = args.anchors_max if B <= 6 else int(args.anchors_max * 0.75)

        kept, ancs, lens = [], [], []
        for sh_name, si, sm, phase in batch_specs:
            off, L, pref = sm["offset"], sm["len"], sm["pref_len"]
            if L - pref < B + 4:
                continue
            n_cand = (L - B - (pref + phase) + 2) // 3
            if n_cand <= 0:
                continue
            a = torch.arange(pref + phase, L - B, 3, device=device)
            if a.numel() > max_anc:
                sel = torch.randperm(a.numel(), device=device)[:max_anc]
                a = a[sel].sort().values
            kept.append((sh_name, si, sm))
            ancs.append(a)
            lens.append(L)
        if not kept:
            return None, None, 0

        M = len(kept)
        Lmax = ((max(lens) + 63) // 64) * 64
        max_k = max(a.numel() for a in ancs)

        h_pad = torch.zeros((M, Lmax, n_enc), device=device, dtype=torch.bfloat16)
        anc_pad = torch.zeros((M, max_k), device=device, dtype=torch.long)
        blk_tokens = torch.full((M, max_k, B), MASK_TOKEN_ID, device=device, dtype=torch.long)
        blk_valid = torch.zeros((M, max_k), device=device, dtype=torch.bool)
        tk_ids = torch.zeros((M, max_k, T, topk), device=device, dtype=torch.long)
        tk_lgs = torch.zeros((M, max_k, T, topk), device=device, dtype=torch.float32)

        for i, ((sh_name, si, sm), a) in enumerate(zip(kept, ancs)):
            sh = shards[sh_name]
            off, L = sm["offset"], sm["len"]
            k = a.numel()
            pm = a.unsqueeze(1) + model.pos_arange[1:B].unsqueeze(0)
            if sh["on_gpu"]:
                h_pad[i, :L] = sh["X"][off : off + L]
                toks = sh["TOKS"][off : off + L]
                prev_idx = off + pm - 1
                tk_ids[i, :k] = sh["TK_ID"][prev_idx].long()
                tk_lgs[i, :k] = sh["TK_LG"][prev_idx].float()
            else:
                h_pad[i, :L] = torch.from_numpy(np.array(sh["X"][off : off + L], dtype=np.float16)).to(
                    device=device, dtype=torch.bfloat16
                )
                toks = torch.from_numpy(sh["TOKS"][off : off + L].astype(np.int64)).to(device=device)
                prev_idx = off + pm.cpu().numpy() - 1
                tk_ids[i, :k] = torch.from_numpy(np.array(sh["TK_ID"][prev_idx], dtype=np.int64)).to(device)
                tk_lgs[i, :k] = torch.from_numpy(np.array(sh["TK_LG"][prev_idx], dtype=np.float32)).to(device)
            anc_pad[i, :k] = a
            blk_tokens[i, :k, 0] = toks[a]
            blk_valid[i, :k] = True

        targets = tk_ids[..., 0]
        bv_t = blk_valid.unsqueeze(-1)
        bv_f = bv_t.float()

        local_tgt = global_to_local[targets]
        in_sl = (local_tgt >= 0) & bv_t
        safe_local_tgt = local_tgt.clamp_min(0)
        in_sl_f = in_sl.float()
        in_sl_sum_m = in_sl_f.sum(dim=(1, 2))
        has_any_m = (in_sl_sum_m > 0.0).float()
        in_sl_denom_m = in_sl_sum_m.clamp_min(1.0)
        valid_pos_cnt_m = (bv_f.sum(dim=(1, 2)) * T).clamp_min(1.0)

        tk_local = global_to_local[tk_ids]
        tk_in_sl = tk_local >= 0
        safe_tk_local = tk_local.clamp_min(0)
        tk_probs_raw = F.softmax(tk_lgs, dim=-1)
        tk_mass = (tk_probs_raw * tk_in_sl.float()).sum(dim=-1, keepdim=True)
        has_tk = tk_mass.squeeze(-1) > 1e-6
        tk_probs_sl = (tk_probs_raw * tk_in_sl.float()) / tk_mass.clamp_min(1e-6)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_h = model.forward_batched(h_pad, blk_tokens, anc_pad, tok_embd, block_size=B, causal=causal_flag)
            out_h_pred = out_h[:, :, 1:, :]
            if args.train_head:
                w_head = ste_from_cached(lm_head_param, lm_head_qbuf)
                logits_sl = F.linear(out_h_pred, w_head)
            else:
                logits_sl = F.linear(out_h_pred, lm_head_frozen_bf16)

        with torch.no_grad():
            _, cand_local = torch.topk(logits_sl, K, dim=-1)
            has_hit = (cand_local == safe_local_tgt.unsqueeze(-1)).any(dim=-1)
            cand_local = cand_local.clone()
            cand_local[..., -1] = torch.where(has_hit | (~in_sl), cand_local[..., -1], safe_local_tgt)
            target_pos = (cand_local == safe_local_tgt.unsqueeze(-1)).float().argmax(dim=-1)
            cand_global = sl_ids_t[cand_local]

            match = cand_global.unsqueeze(-1) == tk_ids.unsqueeze(-2)
            cand_tp = (match.float() * tk_probs_raw.unsqueeze(-2)).sum(dim=-1)
            cand_tp_sum = cand_tp.sum(dim=-1, keepdim=True)
            has_cand_tp = cand_tp_sum.squeeze(-1) > 1e-6
            cand_tp_norm = cand_tp / cand_tp_sum.clamp_min(1e-6)

            pred_ids = torch.cat([blk_tokens[:, :, 0:1], targets[:, :, :-1]], dim=2)
            if do_ss and T > 1:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    sel_preds, _ = selector_greedy_walk_sl_qat(
                        model,
                        out_h_pred.detach(),
                        logits_sl.detach(),
                        sl_ids_t,
                        blk_tokens[:, :, 0],
                        top_k=16,
                        qat_sel_mode=args.qat_sel_mode,
                    )
                use_anc = torch.rand((M, max_k, 1), device=device) < args.sel_ss_frac
                pred_ids[:, :, 1:] = torch.where(use_anc, sel_preds[:, :, :-1], pred_ids[:, :, 1:])

        unary_cand = logits_sl.gather(-1, cand_local)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            sel_scores, p_emb, s_emb, pw_raw = selector_scores_sl_qat_reg(
                model,
                out_h_pred,
                unary_cand,
                cand_global,
                pred_ids,
                qat_sel_mode=args.qat_sel_mode,
                sel_drop=args.sel_drop,
            )

        sel_lp = F.log_softmax(sel_scores, dim=-1)
        sel_ce_raw = -sel_lp.gather(-1, target_pos.unsqueeze(-1)).squeeze(-1)
        sel_ce = torch.where(in_sl, sel_ce_raw, torch.zeros_like(sel_ce_raw))
        sel_kl_fwd = (
            -(cand_tp_norm * sel_lp).sum(dim=-1) + (cand_tp_norm * torch.log(cand_tp_norm.clamp_min(1e-9))).sum(dim=-1)
        ) * has_cand_tp.float()
        if args.rkl_alpha > 0.0:
            q_s = F.softmax(sel_scores, dim=-1)
            mix_ps = ((1.0 - args.srkl_skew) * cand_tp_norm + args.srkl_skew * q_s).clamp_min(1e-9)
            sel_srkl = (q_s * (sel_lp - torch.log(mix_ps))).sum(dim=-1) * has_cand_tp.float()
            sel_kl = (1.0 - args.rkl_alpha) * sel_kl_fwd + args.rkl_alpha * sel_srkl
        else:
            sel_kl = sel_kl_fwd

        p_gt_s = torch.where(in_sl, torch.exp(-sel_ce_raw.detach()), torch.zeros_like(sel_ce_raw))
        w_sel = dpace_weights_batched(p_gt_s, blk_valid, beta=args.dpace_beta)
        loss_sel_m = ((ce_w * sel_ce + kl_w * sel_kl) * w_sel * in_sl_f).sum(dim=(1, 2)) / in_sl_denom_m

        if args.eal_w > 0.0:
            lp_s_raw = (
                -sel_ce_raw
                if args.eal_tau == 1.0
                else F.log_softmax(sel_scores / args.eal_tau, dim=-1).gather(-1, target_pos.unsqueeze(-1)).squeeze(-1)
            )
            lp_s_eal = torch.where(in_sl, lp_s_raw.clamp_min(-20.0), torch.full_like(lp_s_raw, -20.0))
            eal_s_m = (torch.exp(torch.cumsum(lp_s_eal, dim=-1)) * bv_f).sum(dim=(1, 2)) / valid_pos_cnt_m
            loss_sel_m = loss_sel_m - args.eal_w * eal_s_m
        if args.margin_w > 0.0:
            t2v, t2i = sel_scores.topk(2, dim=-1)
            z_neg = torch.where(t2i[..., 0] == target_pos, t2v[..., 1], t2v[..., 0])
            z_tgt = sel_scores.gather(-1, target_pos.unsqueeze(-1)).squeeze(-1)
            loss_sel_m = (
                loss_sel_m
                + args.margin_w
                * (torch.sigmoid((z_neg - z_tgt + args.margin_m) / args.margin_tau) * w_sel * in_sl_f).sum(dim=(1, 2))
                / in_sl_denom_m
            )
        if args.pw_reg > 0.0:
            pw_m = (pw_raw.pow(2).mean(dim=-1) * bv_f).sum(dim=(1, 2)) / valid_pos_cnt_m
            loss_sel_m = loss_sel_m + args.pw_reg * pw_m

        logits_f = logits_sl.float()
        lp_sl = F.log_softmax(logits_f, dim=-1)
        ce_u_raw = -lp_sl.gather(-1, safe_local_tgt.unsqueeze(-1)).squeeze(-1)
        ce_u = torch.where(in_sl, ce_u_raw, torch.zeros_like(ce_u_raw))
        lp_tk = lp_sl.gather(-1, safe_tk_local)
        kl_u_fwd = (
            -(tk_probs_sl * lp_tk).sum(dim=-1) + (tk_probs_sl * torch.log(tk_probs_sl.clamp_min(1e-9))).sum(dim=-1)
        ) * has_tk.float()
        if args.rkl_alpha > 0.0:
            qu_lg = logits_f.gather(-1, safe_tk_local).masked_fill(~tk_in_sl, -1e4)
            qu = F.softmax(qu_lg, dim=-1)
            lqu = F.log_softmax(qu_lg, dim=-1)
            mix_pu = ((1.0 - args.srkl_skew) * tk_probs_sl + args.srkl_skew * qu).clamp_min(1e-9)
            kl_u_srkl = (qu * (lqu - torch.log(mix_pu))).sum(dim=-1) * has_tk.float()
            kl_u = (1.0 - args.rkl_alpha) * kl_u_fwd + args.rkl_alpha * kl_u_srkl
        else:
            kl_u = kl_u_fwd

        p_gt_u = torch.where(in_sl, torch.exp(-ce_u_raw.detach()), torch.zeros_like(ce_u_raw))
        w_u = dpace_weights_batched(p_gt_u, blk_valid, beta=args.dpace_beta)
        loss_u_m = ((ce_w * ce_u + kl_w * kl_u) * w_u * in_sl_f).sum(dim=(1, 2)) / in_sl_denom_m

        if args.eal_w > 0.0:
            lp_u_raw = (
                -ce_u_raw
                if args.eal_tau == 1.0
                else F.log_softmax(logits_f / args.eal_tau, dim=-1).gather(-1, safe_local_tgt.unsqueeze(-1)).squeeze(-1)
            )
            lp_u_eal = torch.where(in_sl, lp_u_raw.clamp_min(-20.0), torch.full_like(lp_u_raw, -20.0))
            eal_u_m = (torch.exp(torch.cumsum(lp_u_eal, dim=-1)) * bv_f).sum(dim=(1, 2)) / valid_pos_cnt_m
            loss_u_m = loss_u_m - args.eal_w * eal_u_m
        if args.margin_w > 0.0:
            t2v, t2i = logits_f.topk(2, dim=-1)
            z_neg = torch.where(t2i[..., 0] == safe_local_tgt, t2v[..., 1], t2v[..., 0])
            z_tgt = logits_f.gather(-1, safe_local_tgt.unsqueeze(-1)).squeeze(-1)
            loss_u_m = (
                loss_u_m
                + args.margin_w
                * (torch.sigmoid((z_neg - z_tgt + args.margin_m) / args.margin_tau) * w_u * in_sl_f).sum(dim=(1, 2))
                / in_sl_denom_m
            )

        loss_anc_m = torch.zeros(M, device=device, dtype=torch.float32)
        if args.emb_anchor_reg > 0.0:
            with torch.no_grad():
                p_ref = F.embedding(pred_ids, init_sel_p).float()
                s_ref = F.embedding(cand_global, init_sel_s).float()
            p_err = ((p_emb.float() - p_ref).pow(2).mean(dim=-1) * bv_f).sum(dim=(1, 2)) / valid_pos_cnt_m
            s_err = ((s_emb.float() - s_ref).pow(2).mean(dim=(-1, -2)) * bv_f).sum(dim=(1, 2)) / valid_pos_cnt_m
            loss_anc_m = (p_err + s_err) * args.emb_anchor_reg

        total_m = (args.unary_w * loss_u_m + args.sel_w * loss_sel_m + loss_anc_m) * has_any_m
        total = total_m.sum() / max(len(batch_specs), 1)
        n_tot = int(blk_valid.sum().item()) * T
        n_oos_t = n_tot - in_sl_sum_m.sum().detach()
        return total, n_oos_t, n_tot

    def eval_and_save(ep_lbl):
        nonlocal best_score, best_tag, best_res, best_state, best_head
        if not is_main:
            if is_ddp:
                dist.barrier()
            return
        t_ev = time.time()
        res = eval_all(model, lm_head_param)
        sc = comp_score(res)
        log_eval(f"{ep_lbl} RAW sc={sc:.4f} ({time.time() - t_ev:.1f}s)", res)
        if sc > best_score:
            best_score, best_tag, best_res = sc, f"{ep_lbl}_raw", res
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if args.train_head:
                best_head = lm_head_param.detach().cpu().clone()
            print(f"    -> NEW BEST ({best_tag}) sc={best_score:.4f}", flush=True)
        if ema_params is not None:
            t_ev2 = time.time()
            saved = {n: p.data.clone() for n, p in model.named_parameters()}
            for n, p in model.named_parameters():
                p.data.copy_(ema_params[n])
            res_e = eval_all(model, ema_head if args.train_head else None)
            sc_e = comp_score(res_e)
            log_eval(f"{ep_lbl} EMA sc={sc_e:.4f} ({time.time() - t_ev2:.1f}s)", res_e)
            if sc_e > best_score:
                best_score, best_tag, best_res = sc_e, f"{ep_lbl}_ema", res_e
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if args.train_head:
                    best_head = ema_head.detach().cpu().clone()
                print(f"    -> NEW BEST ({best_tag}) sc={best_score:.4f}", flush=True)
            for n, p in model.named_parameters():
                p.data.copy_(saved[n])
        if is_ddp:
            dist.barrier()

    def do_optimizer_step(cur_step):
        if is_ddp:
            for p in all_model_params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p.data)
                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
            if lm_head_param is not None:
                if lm_head_param.grad is None:
                    lm_head_param.grad = torch.zeros_like(lm_head_param.data)
                dist.all_reduce(lm_head_param.grad, op=dist.ReduceOp.AVG)

        if args.l2sp_lambda > 0.0:
            with torch.no_grad():
                grads_l, ps_l, refs_l = [], [], []
                for p, r in zip(l2sp_params, l2sp_refs):
                    if p.grad is not None:
                        grads_l.append(p.grad)
                        ps_l.append(p.data)
                        refs_l.append(r)
                if grads_l:
                    torch._foreach_add_(grads_l, ps_l, alpha=args.l2sp_lambda)
                    torch._foreach_add_(grads_l, refs_l, alpha=-args.l2sp_lambda)
        torch.nn.utils.clip_grad_norm_(all_model_params, 1.0)
        sc = lr_scale(cur_step)
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * sc
        opt.step()
        opt.zero_grad(set_to_none=True)

        if opt_head is not None:
            if lm_head_param.grad is not None:
                if args.head_l2sp > 0.0:
                    with torch.no_grad():
                        lm_head_param.grad.add_(lm_head_param.data, alpha=args.head_l2sp)
                        lm_head_param.grad.add_(init_head_ref, alpha=-args.head_l2sp)
                torch.nn.utils.clip_grad_norm_([lm_head_param], 1.0)
            for pg in opt_head.param_groups:
                pg["lr"] = pg["base_lr"] * sc
            opt_head.step()
            opt_head.zero_grad(set_to_none=True)

        if ema_params is not None:
            with torch.no_grad():
                d = args.ema_decay
                torch._foreach_mul_(ema_buf_list, d)
                torch._foreach_add_(ema_buf_list, ema_p_list, alpha=1.0 - d)

        refresh_all_qat()

    for ep in range(1, args.epochs + 1):
        model.train()
        refresh_all_qat()
        perm = rng.permutation(len(train_items))

        if not args.no_length_bucket and micro_batch > 1:
            win = 32
            grouped = []
            for w0 in range(0, len(perm), win):
                sub = perm[w0 : w0 + win]
                sub = sub[np.argsort([train_items[p][2]["len"] for p in sub])]
                for b0 in range(0, len(sub), micro_batch):
                    grouped.append(sub[b0 : b0 + micro_batch])
            rng.shuffle(grouped)
            batches = grouped
        else:
            batches = [perm[b0 : b0 + micro_batch] for b0 in range(0, len(perm), micro_batch)]

        if is_ddp:
            n_pad = ((len(batches) + world_size - 1) // world_size) * world_size
            if n_pad > len(batches):
                batches = batches + batches[: n_pad - len(batches)]
            my_batches = batches[rank::world_size]
        else:
            my_batches = batches

        ss_now = args.sel_ss_prob * min(1.0, 0.5 + 0.5 * (ep - 1))
        mid_b = len(my_batches) // 2

        batch_B = rng.choice(block_sizes, size=len(batches), p=block_probs)
        batch_causal = rng.random(len(batches)) >= args.noncausal_prob
        batch_ss = (rng.random(len(batches)) < ss_now) if ss_now > 0.0 else np.zeros(len(batches), dtype=bool)
        if is_ddp:
            my_B = batch_B[rank::world_size]
            my_causal = batch_causal[rank::world_size]
            my_ss = batch_ss[rank::world_size]
        else:
            my_B, my_causal, my_ss = batch_B, batch_causal, batch_ss

        opt.zero_grad(set_to_none=True)
        if opt_head is not None:
            opt_head.zero_grad(set_to_none=True)

        t_ep = time.time()
        t_eval_in_ep = 0.0
        oos_cnt_gpu = torch.zeros((), dtype=torch.float32, device=device)
        tot_cnt = 0

        for bi, b_pis in enumerate(my_batches):
            B = int(my_B[bi])
            causal_flag = bool(my_causal[bi])
            do_ss = bool(my_ss[bi])
            specs = [(train_items[pi][0], train_items[pi][1], train_items[pi][2], int(rng.integers(0, 3))) for pi in b_pis]

            loss, n_oos_t, n_tot = compute_batch_loss(specs, causal_flag, B, do_ss)
            if loss is not None:
                oos_cnt_gpu += n_oos_t
                tot_cnt += n_tot
                (loss / local_grad_accum).backward()

            step += world_size * len(b_pis)
            if (bi + 1) % local_grad_accum == 0 or (bi + 1) == len(my_batches):
                do_optimizer_step(step - 1)

            if args.eval_mid and (bi + 1) == mid_b:
                t_e0 = time.time()
                eval_and_save(f"ep{ep - 0.5:.1f}")
                t_eval_in_ep += time.time() - t_e0
                model.train()
                refresh_all_qat()

        if is_main:
            oos_pct = 100.0 * float(oos_cnt_gpu.item()) / max(tot_cnt, 1)
            dt_ep = time.time() - t_ep
            print(
                f"  [ep{ep} train wall={dt_ep:.1f}s (pure_train={dt_ep - t_eval_in_ep:.1f}s) "
                f"ss_now={ss_now:.2f} train_oos={oos_pct:.3f}%]",
                flush=True,
            )
        if not val_buckets:
            if is_main:
                best_tag = f"ep{ep}_final_ema" if ema_params is not None else f"ep{ep}_final_raw"
                if ema_params is not None:
                    best_state = {k: ema_params[k].detach().cpu().clone() if k in ema_params else v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    best_head = ema_head.detach().cpu().clone() if args.train_head else None
                else:
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    best_head = lm_head_param.detach().cpu().clone() if args.train_head else None
            if is_ddp:
                dist.barrier()
        else:
            eval_and_save(f"ep{ep}")

    if is_main:
        model.load_state_dict(best_state)
        os.makedirs(os.path.dirname(os.path.abspath(args.out_f16)), exist_ok=True)
        model.export_to_gguf(args.out_f16, causal=args.export_causal)
        head_stats = None
        if args.train_head and args.out_head_npy:
            os.makedirs(os.path.dirname(os.path.abspath(args.out_head_npy)), exist_ok=True)
            bh_f16 = best_head.to(dtype=torch.float16).numpy()
            np.save(args.out_head_npy, bh_f16)
            delta = (best_head.float() - init_head_ref.cpu().float()).abs()
            row_max = delta.max(dim=-1).values
            head_stats = {
                "max_abs_delta": float(delta.max().item()),
                "mean_abs_delta": float(delta.mean().item()),
                "frac_rows_moved_gt_1e-4": float((row_max > 1e-4).float().mean().item()),
                "frac_rows_moved_gt_1e-3": float((row_max > 1e-3).float().mean().item()),
            }
            print(f"Saved best shortlist head to {args.out_head_npy} | {head_stats}", flush=True)
        meta_out = args.out_f16 + ".eval.json"
        with open(meta_out, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "best_tag": best_tag,
                    "best_score": best_score,
                    "best_res": best_res,
                    "n_sl": n_sl,
                    "train_head": args.train_head,
                    "qat_sel_mode": args.qat_sel_mode,
                    "head_stats": head_stats,
                    "wall_s": round(time.time() - t0_start, 1),
                    "world_size": world_size,
                    "micro_batch": micro_batch,
                    "local_grad_accum": local_grad_accum,
                    "preload_gpu": preload_gpu,
                    "compile": use_compile,
                },
                f,
                indent=2,
            )
        print(f"DONE in {time.time() - t0_start:.1f}s! best={best_tag} score={best_score:.4f}", flush=True)

    if is_ddp:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
