#!/usr/bin/env python3
"""Multi-GPU on-policy greedy rollout + bit-exact htap / top-K logit dumper.

Stage 1: Launches one llama-server instance per GPU (optionally accelerated with
         an existing draft GGUF under greedy decoding, which is bit-identical to
         standalone target rollouts) to generate on-policy completions for every
         prompt across one or more shards.
Stage 2: Runs dump_dflash_data_fast in parallel across the same GPUs to record
         tapped layer hidden states (.htap.f16) and top-K target logits
         (.topk_ids.i32, .topk_logits.f16) from the exact target GGUF.

Input prompt shards in --src-prompt-dir may be either:
  - <shard>.meta.json containing {"seqs": [{"id", "split", "prompt", ...}, ...]}
  - <shard>.jsonl     with one JSON object per line:
                      {"id": "...", "split": "train"|"val", "bucket": "...", "prompt": "..."}
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_csv_list(raw: str) -> List[str]:
    return [tok.strip() for tok in raw.split(",") if tok.strip()]


def parse_gpu_ids(raw: str) -> List[int]:
    gpus = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if not gpus:
        raise ValueError("--gpus must specify at least one GPU ID (e.g. '0' or '0,1,2,3')")
    return gpus


def discover_prompt_shards(src_dir: str, explicit_shards: str = "") -> List[Tuple[str, str]]:
    """Return [(shard_name, path), ...] from src_dir."""
    if explicit_shards:
        out = []
        for s in parse_csv_list(explicit_shards):
            meta_p = os.path.join(src_dir, f"{s}.meta.json")
            jsonl_p = os.path.join(src_dir, f"{s}.jsonl")
            if os.path.exists(meta_p):
                out.append((s, meta_p))
            elif os.path.exists(jsonl_p):
                out.append((s, jsonl_p))
            else:
                raise FileNotFoundError(f"Shard '{s}' not found as .meta.json or .jsonl in {src_dir}")
        return out

    found = []
    seen = set()
    for fname in sorted(os.listdir(src_dir)):
        if fname.endswith(".meta.json") and not fname.endswith("_data.meta.json"):
            sname = fname[: -len(".meta.json")]
            found.append((sname, os.path.join(src_dir, fname)))
            seen.add(sname)
    for fname in sorted(os.listdir(src_dir)):
        if fname.endswith(".jsonl"):
            sname = fname[: -len(".jsonl")]
            if sname not in seen:
                found.append((sname, os.path.join(src_dir, fname)))
                seen.add(sname)
    if not found:
        raise FileNotFoundError(f"No prompt *.meta.json or *.jsonl shards found in {src_dir}")
    return found


def load_prompt_items(shard_name: str, path: str) -> List[Dict]:
    """Load prompt records from either .meta.json or .jsonl."""
    if path.endswith(".meta.json"):
        with open(path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        raw_items = meta.get("seqs", [])
    else:
        raw_items = []
        with open(path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                obj.setdefault("id", f"{shard_name}_{idx:05d}")
                raw_items.append(obj)

    items = []
    for idx, sm in enumerate(raw_items):
        prompt = sm.get("prompt")
        if prompt is None:
            raise ValueError(f"Missing 'prompt' field in {path} entry #{idx}")
        items.append({
            "id": sm.get("id", f"{shard_name}_{idx:05d}"),
            "split": sm.get("split", "train"),
            "bucket": sm.get("bucket", shard_name),
            "prompt": prompt,
        })
    return items


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="On-policy greedy rollout + fast hidden-state/top-K logit dumper for draft alignment."
    )
    ap.add_argument("--tgt-model", required=True, help="Target quantized GGUF model path")
    ap.add_argument("--src-prompt-dir", required=True, help="Directory with prompt *.meta.json or *.jsonl shards")
    ap.add_argument("--out-dir", required=True, help="Output directory for rolled-out .bin/.meta.json and _data.*")
    ap.add_argument("--llama-server", default="llama-server", help="Path to llama-server executable (default: llama-server on PATH)")
    ap.add_argument("--dump-bin", default=os.path.join(SCRIPT_DIR, "dump_dflash_data_fast"), help="Path to compiled dump_dflash_data_fast executable")
    ap.add_argument("--draft-gguf", default="", help="Optional draft GGUF for faster greedy on-policy rollouts")
    ap.add_argument("--spec-type", default="draft-dflash", help="Speculative type when --draft-gguf is set (default: draft-dflash)")
    ap.add_argument("--spec-n-max", type=int, default=5, help="Max speculative draft tokens during rollout (default: 5)")
    ap.add_argument("--shards", default="", help="Comma-separated shard names to process (default: auto-discover all)")
    ap.add_argument("--gpus", default="0", help="Comma-separated CUDA GPU IDs (default: 0)")
    ap.add_argument("--base-port", type=int, default=19810, help="Base TCP port for llama-server instances (default: 19810)")
    ap.add_argument("--slots", type=int, default=4, help="Parallel server slots per GPU (default: 4)")
    ap.add_argument("--ctx-size", type=int, default=16384, help="Server context size across slots (default: 16384)")
    ap.add_argument("--dump-n-ctx", type=int, default=4096, help="Context size passed to dump_dflash_data_fast (default: 4096)")
    ap.add_argument("--dump-n-batch", type=int, default=1024, help="Batch size passed to dump_dflash_data_fast (default: 1024)")
    ap.add_argument("--n-gpu-layers", type=int, default=99, help="GPU layers to offload (default: 99)")
    ap.add_argument("--threads", type=int, default=16, help="CPU threads per dump worker (default: 16)")
    ap.add_argument("--max-tokens", type=int, default=512, help="Max generated tokens per prompt (default: 512)")
    ap.add_argument("--layers", default="20,24,28,32,36", help="Comma-separated 0-based target tap layer IDs (default: 20,24,28,32,36)")
    ap.add_argument("--topk", type=int, default=16, help="Top-K target logits per token (default: 16)")
    ap.add_argument("--no-verify", action="store_true", help="Skip top-1 greedy verification during dump")
    ap.add_argument("--target-io-pt", default="", help="Optional target_io.pt path to symlink into --out-dir")
    ap.add_argument("--leakage-audit", default="", help="Optional leakage_audit.json path to symlink into --out-dir")
    return ap


def _wait_health(requests_mod, port: int, timeout: int = 240) -> bool:
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/health"
    while time.time() - t0 < timeout:
        try:
            r = requests_mod.get(url, timeout=2)
            if r.status_code == 200 and r.json().get("status") == "ok":
                return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


def _start_servers(requests_mod, args, gpus: List[int]) -> Tuple[List[Tuple[int, int, subprocess.Popen]], List]:
    procs = []
    log_files = []
    try:
        for idx, g in enumerate(gpus):
            port = args.base_port + idx
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(g)
            cmd = [
                args.llama_server,
                "-m", args.tgt_model,
                "-ngl", str(args.n_gpu_layers),
                "-fa", "on",
                "-c", str(args.ctx_size),
                "-np", str(args.slots),
                "--host", "127.0.0.1",
                "--port", str(port),
                "-t", "8",
                "--no-ui",
            ]
            if args.draft_gguf:
                cmd += [
                    "--spec-type", args.spec_type,
                    "-md", args.draft_gguf,
                    "-ngld", str(args.n_gpu_layers),
                    "--spec-draft-n-max", str(args.spec_n_max),
                ]
            log_path = os.path.join(args.out_dir, f"srv_g{g}.log")
            lf = open(log_path, "w", encoding="utf-8")
            log_files.append(lf)
            p = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
            procs.append((g, port, p))

        print(f"Waiting for {len(procs)} llama-server instances on GPUs {gpus}...", flush=True)
        for g, port, p in procs:
            if not _wait_health(requests_mod, port, timeout=300):
                raise RuntimeError(f"Server on GPU {g} (port {port}) failed to become healthy; check srv_g{g}.log")
        print("All servers healthy!", flush=True)
        return procs, log_files
    except Exception:
        _stop_servers(procs, log_files)
        raise


def _stop_servers(procs: List[Tuple[int, int, subprocess.Popen]], log_files: List):
    for _, _, p in procs:
        if p.poll() is None:
            p.send_signal(signal.SIGTERM)
    t0 = time.time()
    for _, _, p in procs:
        rem = max(0.5, 15.0 - (time.time() - t0))
        try:
            p.wait(timeout=rem)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    for lf in log_files:
        try:
            lf.close()
        except Exception:
            pass


def _tokenize_once(requests_mod, port: int, prompt: str) -> List[int]:
    r = requests_mod.post(
        f"http://127.0.0.1:{port}/tokenize",
        json={"content": prompt, "add_special": True, "parse_special": True},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["tokens"]


def _complete_once(requests_mod, port: int, prompt_toks: List[int], max_tokens: int) -> Tuple[List[int], float]:
    payload = {
        "prompt": prompt_toks,
        "n_predict": max_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "repeat_penalty": 1.0,
        "seed": 42,
        "return_tokens": True,
        "cache_prompt": False,
    }
    r = requests_mod.post(f"http://127.0.0.1:{port}/completion", json=payload, timeout=600)
    r.raise_for_status()
    j = r.json()
    gen_toks = j.get("tokens", [])
    if not gen_toks and j.get("content"):
        rt = requests_mod.post(
            f"http://127.0.0.1:{port}/tokenize",
            json={"content": j["content"], "add_special": False, "parse_special": True},
            timeout=60,
        )
        rt.raise_for_status()
        gen_toks = rt.json()["tokens"]
    tps = j.get("timings", {}).get("predicted_per_second", 0.0)
    return gen_toks, tps


def main() -> int:
    ap = build_arg_parser()
    args = ap.parse_args()

    try:
        import requests
    except ImportError as exc:
        raise SystemExit(
            "error: Python package 'requests' is required to run rollouts. "
            "Install with: pip install requests"
        ) from exc

    gpus = parse_gpu_ids(args.gpus)
    os.makedirs(args.out_dir, exist_ok=True)

    # Resolve binaries early before spawning GPU work
    if not shutil.which(args.llama_server) and not os.path.isfile(args.llama_server):
        raise SystemExit(f"error: llama-server not found: {args.llama_server}")
    if not os.path.isfile(args.dump_bin):
        raise SystemExit(
            f"error: dump_dflash_data_fast binary not found: {args.dump_bin}\n"
            f"Build it first with: tools/draft_align/build_dump_tool.sh <repo-root> <build-dir>"
        )

    for src_opt, dst_name in (
        (args.target_io_pt, "target_io.pt"),
        (args.leakage_audit, "leakage_audit.json"),
    ):
        if src_opt and os.path.exists(src_opt):
            dst = os.path.join(args.out_dir, dst_name)
            if not os.path.exists(dst):
                os.symlink(os.path.abspath(src_opt), dst)

    shard_specs = discover_prompt_shards(args.src_prompt_dir, args.shards)
    print(f"Discovered {len(shard_specs)} shard(s): {[s for s, _ in shard_specs]}", flush=True)

    # Stage 1: On-policy greedy rollouts
    t0_all = time.time()
    need_rollout = []
    for sname, spath in shard_specs:
        out_bin = os.path.join(args.out_dir, f"{sname}.bin")
        out_meta = os.path.join(args.out_dir, f"{sname}.meta.json")
        if os.path.exists(out_bin) and os.path.exists(out_meta):
            print(f"[SKIP rollout] {sname}: already exists", flush=True)
        else:
            need_rollout.append((sname, spath))

    if need_rollout:
        all_tasks = []
        shard_items: Dict[str, List[Dict]] = {}
        for sname, spath in need_rollout:
            items = load_prompt_items(sname, spath)
            shard_items[sname] = items
            for idx, it in enumerate(items):
                all_tasks.append((sname, idx, it))

        print(f"Stage 1: Rolling out {len(all_tasks)} sequences across {len(gpus)} GPU(s) x {args.slots} slots...", flush=True)
        procs, log_files = _start_servers(requests, args, gpus)
        try:
            ports = [port for _, port, _ in procs]
            results: Dict[str, List[Optional[Dict]]] = {sn: [None] * len(items) for sn, items in shard_items.items()}
            lock = threading.Lock()
            done_cnt = [0]
            tot_gen = [0]
            tps_list: List[float] = []
            t_r0 = time.time()

            def run_one(task_idx: int, task):
                sname, idx, it = task
                port = ports[task_idx % len(ports)]
                ptoks = _tokenize_once(requests, port, it["prompt"])
                gtoks, tps = _complete_once(requests, port, ptoks, args.max_tokens)
                full_toks = ptoks + gtoks
                with lock:
                    results[sname][idx] = {
                        "id": it["id"],
                        "split": it["split"],
                        "bucket": it["bucket"],
                        "prompt": it["prompt"],
                        "pref_len": len(ptoks),
                        "gen_len": len(gtoks),
                        "len": len(full_toks),
                        "tokens": full_toks,
                    }
                    done_cnt[0] += 1
                    tot_gen[0] += len(gtoks)
                    if tps > 0:
                        tps_list.append(tps)
                    if done_cnt[0] % 50 == 0 or done_cnt[0] == len(all_tasks):
                        dt = time.time() - t_r0
                        avg_tps = sum(tps_list[-50:]) / max(len(tps_list[-50:]), 1)
                        print(
                            f"  rollout [{done_cnt[0]}/{len(all_tasks)}] gen_toks={tot_gen[0]} "
                            f"agg={tot_gen[0] / max(dt, 1e-3):.0f} tok/s (per-slot={avg_tps:.1f}) {dt:.1f}s",
                            flush=True,
                        )

            max_workers = len(gpus) * args.slots
            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                futs = [ex.submit(run_one, i, t) for i, t in enumerate(all_tasks)]
                for fu in as_completed(futs):
                    fu.result()

            for sname, _ in need_rollout:
                res_list = results[sname]
                out_bin = os.path.join(args.out_dir, f"{sname}.bin")
                out_meta = os.path.join(args.out_dir, f"{sname}.meta.json")
                meta_seqs = []
                offset = 0
                with open(out_bin, "wb") as fb:
                    fb.write(struct.pack("<i", len(res_list)))
                    for item in res_list:
                        toks = item["tokens"]
                        fb.write(struct.pack("<i", len(toks)))
                        fb.write(struct.pack(f"<{len(toks)}i", *toks))
                        meta_seqs.append({
                            "id": item["id"],
                            "split": item["split"],
                            "bucket": item["bucket"],
                            "prompt": item["prompt"],
                            "offset": offset,
                            "pref_len": item["pref_len"],
                            "gen_len": item["gen_len"],
                            "len": item["len"],
                        })
                        offset += len(toks)
                with open(out_meta, "w", encoding="utf-8") as fm:
                    json.dump(
                        {
                            "shard": sname,
                            "n_seqs": len(meta_seqs),
                            "total_tokens": offset,
                            "seqs": meta_seqs,
                        },
                        fm,
                        indent=2,
                        ensure_ascii=False,
                    )
                print(f"  wrote {sname}: {len(meta_seqs)} seqs, {offset} tokens", flush=True)
        finally:
            _stop_servers(procs, log_files)
            time.sleep(1.5)

    # Stage 2: Parallel hidden-state + top-K logit dumping
    need_dump = []
    for sname, _ in shard_specs:
        htap_p = os.path.join(args.out_dir, f"{sname}_data.htap.f16")
        meta_p = os.path.join(args.out_dir, f"{sname}_data.meta.json")
        if os.path.exists(htap_p) and os.path.exists(meta_p):
            print(f"[SKIP dump] {sname}: already exists", flush=True)
        else:
            need_dump.append(sname)

    if need_dump:
        print(f"Stage 2: Dumping htap + top-{args.topk} logits for {len(need_dump)} shard(s) across GPUs {gpus}...", flush=True)
        t_d0 = time.time()

        def dump_one(gpu_id: int, sname: str):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            in_bin = os.path.join(args.out_dir, f"{sname}.bin")
            out_pref = os.path.join(args.out_dir, f"{sname}_data")
            cmd = [
                args.dump_bin,
                "--model", args.tgt_model,
                "--in-bin", in_bin,
                "--out-prefix", out_pref,
                "--layers", args.layers,
                "--topk", str(args.topk),
                "--n-ctx", str(args.dump_n_ctx),
                "--n-batch", str(args.dump_n_batch),
                "--n-gpu-layers", str(args.n_gpu_layers),
                "--threads", str(args.threads),
            ]
            if args.no_verify:
                cmd.append("--no-verify")
            t0 = time.time()
            r = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"dump {sname} on GPU {gpu_id} failed (rc={r.returncode}):\n{r.stderr[-1500:]}")
            v_line = [ln for ln in r.stderr.splitlines() if "VERIFY" in ln]
            v_str = v_line[-1] if v_line else ""
            print(f"  [dump {sname} GPU {gpu_id}] done in {time.time() - t0:.1f}s | {v_str}", flush=True)

        # Schedule at most one dump process per GPU at a time
        gpu_locks = {g: threading.Lock() for g in gpus}

        def run_locked(idx: int, sname: str):
            g = gpus[idx % len(gpus)]
            with gpu_locks[g]:
                dump_one(g, sname)

        with ThreadPoolExecutor(max_workers=len(gpus)) as ex:
            futs = [ex.submit(run_locked, i, sn) for i, sn in enumerate(need_dump)]
            for fu in as_completed(futs):
                fu.result()
        print(f"Stage 2 complete in {time.time() - t_d0:.1f}s!", flush=True)

    print(f"ALL DONE in {time.time() - t0_all:.1f}s -> {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
