#!/usr/bin/env python3
"""Unified Speed, Long-Context, Long-Gen & Multimodal VLM Benchmark Suite.

Works identically against `llama-server` (host/device CLI) and the MobiInfer
Android App Local API (over `adb forward tcp:8080 tcp:8080`) using standard
OpenAI-compatible SSE streaming endpoints.

Symmetric real benchmark dataset packs under `datasets/{en,zh}/` (4 domains x 5 samples each):
  English paper track (`--lang en`, 20 prompts, all <=10K tokens):
    - qa           -> en/mt_bench_top5.jsonl             (MT-Bench 5 everyday categories, 22-172 tok)
    - math         -> en/gsm8k_top5.jsonl                (GSM8K test[0..4], 48-133 tok)
    - code         -> en/humaneval_top5.jsonl            (HumanEval test[0..4], 91-130 tok)
    - long_summary -> en/longbench_gov_report_top5.jsonl (LongBench GovReport first 5 <=10K, 4.1K-9.8K tok)

  Chinese app track (`--lang zh`, 20 prompts, all <=10K tokens):
    - qa           -> zh/coig_cqia_top5.jsonl            (COIG-CQIA everyday QA, 11-24 tok)
    - math         -> zh/gsm8k_zh_top5.jsonl             (GSM8K_zh test[0..4], 47-119 tok)
    - code         -> zh/humaneval_zh_top5.jsonl         (HumanEval-zh test[0..4], 94-140 tok)
    - long_summary -> zh/longbench_vcsum_top5.jsonl      (LongBench VCSUM first 5 <=10K, 5.0K-8.0K tok)

Deferred experimental modes (multi-turn/snapshot, cold-start, sustained thermal)
live under `bench/future_work/`.
"""

from __future__ import annotations

import argparse
import base64
import collections
import hashlib
import json
import math
import random
import statistics
import struct
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

DATASETS_DIR = Path(__file__).resolve().parent / "datasets"

LANG_DATASETS: Dict[str, Dict[str, str]] = {
    "en": {
        "qa": "en/mt_bench_top5.jsonl",
        "math": "en/gsm8k_top5.jsonl",
        "code": "en/humaneval_top5.jsonl",
        "long_summary": "en/longbench_gov_report_top5.jsonl",
    },
    "zh": {
        "qa": "zh/coig_cqia_top5.jsonl",
        "math": "zh/gsm8k_zh_top5.jsonl",
        "code": "zh/humaneval_zh_top5.jsonl",
        "long_summary": "zh/longbench_vcsum_top5.jsonl",
    },
}

DATASET_ALIASES: Dict[str, Tuple[str, Optional[str]]] = {
    "mt_bench": ("qa", "en"),
    "coig_cqia": ("qa", "zh"),
    "qa_zh": ("qa", "zh"),
    "gsm8k": ("math", "en"),
    "gsm8k_zh": ("math", "zh"),
    "humaneval": ("code", "en"),
    "humaneval_zh": ("code", "zh"),
    "gov_report": ("long_summary", "en"),
    "vcsum": ("long_summary", "zh"),
    "longbench": ("long_summary", None),
}

DEFAULT_DOMAINS: Tuple[str, ...] = ("qa", "math", "code", "long_summary")


def load_builtin_datasets(
    lang: str = "en",
    dataset_names: Sequence[str] = DEFAULT_DOMAINS,
    max_input_tokens: int = 0,
) -> List[Dict[str, Any]]:
    """Load verbatim top-5 real benchmark samples from `bench/speed/datasets/{en,zh}/`."""
    if lang == "both":
        langs = ["en", "zh"]
    elif lang in LANG_DATASETS:
        langs = [lang]
    else:
        raise ValueError(f"Unsupported lang '{lang}'. Expected 'en', 'zh', or 'both'.")

    domains: List[str] = []
    for raw in dataset_names:
        key = raw.strip().lower()
        if key == "all":
            domains.extend(DEFAULT_DOMAINS)
        elif key in DEFAULT_DOMAINS:
            domains.append(key)
        elif key in DATASET_ALIASES:
            canon, req_lang = DATASET_ALIASES[key]
            if req_lang is not None and lang != "both" and req_lang != lang:
                raise ValueError(
                    f"Dataset '{raw}' belongs to --lang {req_lang}, not --lang {lang}. "
                    f"Pass --lang {req_lang} or use generic domain names ({list(DEFAULT_DOMAINS)})."
                )
            domains.append(canon)
        else:
            raise ValueError(
                f"Unknown dataset/domain '{raw}'. Expected one of {list(DEFAULT_DOMAINS)}, "
                f"{sorted(DATASET_ALIASES)}, or 'all'."
            )

    prompts: List[Dict[str, Any]] = []
    seen_files = set()
    for lg in langs:
        for dom in domains:
            rel = LANG_DATASETS[lg][dom]
            if rel in seen_files:
                continue
            seen_files.add(rel)
            path = DATASETS_DIR / rel
            if not path.exists():
                raise FileNotFoundError(f"Missing dataset pack file: {path}")
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    if max_input_tokens > 0 and int(row.get("approx_input_tokens", 0)) > max_input_tokens:
                        continue
                    prompts.append(row)
    return prompts


# ---------------------------------------------------------------------------
# Pure-stdlib deterministic PNG generator for VLM multimodal tests
# ---------------------------------------------------------------------------

def make_synthetic_png_bytes(width: int = 256, height: int = 256, seed: int = 42) -> bytes:
    """Create a valid RGB PNG image using only Python stdlib (zlib + struct)."""
    rng = random.Random(seed)
    r0, g0, b0 = rng.randint(20, 180), rng.randint(20, 180), rng.randint(20, 180)
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        gy = (g0 + (y * 255) // max(1, height)) & 0xFF
        for x in range(width):
            rx = (r0 + (x * 255) // max(1, width)) & 0xFF
            bx = (b0 + ((x ^ y) & 0xFF)) & 0xFF
            raw.extend((rx, gy, bx))

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(bytes(raw), level=6))
        + _chunk(b"IEND", b"")
    )


# ---------------------------------------------------------------------------
# Streaming OpenAI HTTP client with TTFT + ITL percentile measurement
# ---------------------------------------------------------------------------

def _percentile(values: Sequence[float], pct: float) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * (pct / 100.0)
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def stream_chat_completion(
    base_url: str,
    model: str,
    messages: List[Dict[str, Any]],
    max_tokens: int,
    temperature: float = 0.0,
    seed: int = 42,
    ignore_eos: bool = False,
    disable_thinking: bool = False,
    cache_prompt: bool = False,
    timeout: float = 600.0,
    api_key: str = "",
) -> Dict[str, Any]:
    """Stream /chat/completions via SSE and capture client TTFT, ITL, and server timings."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "cache_prompt": cache_prompt,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temperature == 0.0:
        payload["top_k"] = 1
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    if ignore_eos:
        payload["ignore_eos"] = True

    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    t_start = time.perf_counter()
    first_tok_t: Optional[float] = None
    prev_tok_t: Optional[float] = None
    itls_ms: List[float] = []
    chunks_text: List[str] = []
    usage: Dict[str, Any] = {}
    timings: Dict[str, Any] = {}
    finish_reason = ""
    chunk_count = 0

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if evt.get("usage"):
                usage = evt["usage"]
            if evt.get("timings"):
                timings = evt["timings"]
            choices = evt.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                piece = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                if piece:
                    now = time.perf_counter()
                    if first_tok_t is None:
                        first_tok_t = now
                    else:
                        assert prev_tok_t is not None
                        itls_ms.append((now - prev_tok_t) * 1000.0)
                    prev_tok_t = now
                    chunks_text.append(piece)
                    chunk_count += 1

    t_end = time.perf_counter()
    wall_ms = (t_end - t_start) * 1000.0
    ttft_ms = ((first_tok_t - t_start) * 1000.0) if first_tok_t is not None else wall_ms
    gen_ms = ((t_end - first_tok_t) * 1000.0) if first_tok_t is not None else 0.0

    full_text = "".join(chunks_text)
    prompt_n = int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0)
    pred_n = int(timings.get("predicted_n") or usage.get("completion_tokens") or chunk_count)

    prefill_tps = timings.get("prompt_per_second")
    if prefill_tps is None and prompt_n > 0 and ttft_ms > 0:
        prefill_tps = prompt_n / (ttft_ms / 1000.0)

    decode_tps = timings.get("predicted_per_second")
    if decode_tps is None and pred_n > 1 and gen_ms > 0:
        decode_tps = (pred_n - 1) / (gen_ms / 1000.0)

    draft_n = timings.get("draft_n")
    draft_acc = timings.get("draft_n_accepted")
    al = round(pred_n / max(pred_n - int(draft_acc), 1), 3) if (draft_acc is not None and pred_n > 0) else None

    return {
        "prompt_tokens": prompt_n,
        "completion_tokens": pred_n,
        "ttft_ms": round(ttft_ms, 2),
        "wall_ms": round(wall_ms, 2),
        "prefill_tps": round(float(prefill_tps), 2) if prefill_tps is not None else None,
        "decode_tps": round(float(decode_tps), 2) if decode_tps is not None else None,
        "itl_p50_ms": round(_percentile(itls_ms, 50) or 0.0, 2) if itls_ms else None,
        "itl_p95_ms": round(_percentile(itls_ms, 95) or 0.0, 2) if itls_ms else None,
        "itl_p99_ms": round(_percentile(itls_ms, 99) or 0.0, 2) if itls_ms else None,
        "draft_n": draft_n,
        "draft_n_accepted": draft_acc,
        "acceptance_len": al,
        "finish_reason": finish_reason,
        "sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:16],
        "output_chars": len(full_text),
        "output_text": full_text,
    }


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------

def _load_prompts(
    prompts_file: Optional[str],
    lang: str,
    datasets: Sequence[str],
    max_input_tokens: int,
) -> List[Dict[str, Any]]:
    if prompts_file:
        rows: List[Dict[str, Any]] = []
        with Path(prompts_file).open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    if max_input_tokens > 0 and int(r.get("approx_input_tokens", 0)) > max_input_tokens:
                        continue
                    rows.append(r)
        return rows
    return load_builtin_datasets(lang=lang, dataset_names=datasets, max_input_tokens=max_input_tokens)


def _summarize_records(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_bucket: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in records:
        by_bucket[str(r.get("bucket", "all"))].append(r)

    def _agg(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        pf = [x["prefill_tps"] for x in items if x.get("prefill_tps") is not None]
        dec = [x["decode_tps"] for x in items if x.get("decode_tps") is not None]
        ttft = [x["ttft_ms"] for x in items if x.get("ttft_ms") is not None]
        itl95 = [x["itl_p95_ms"] for x in items if x.get("itl_p95_ms") is not None]
        als = [x["acceptance_len"] for x in items if x.get("acceptance_len") is not None]
        return {
            "count": len(items),
            "median_prefill_tps": round(statistics.median(pf), 2) if pf else None,
            "median_decode_tps": round(statistics.median(dec), 2) if dec else None,
            "median_ttft_ms": round(statistics.median(ttft), 2) if ttft else None,
            "median_itl_p95_ms": round(statistics.median(itl95), 2) if itl95 else None,
            "mean_acceptance_len": round(statistics.mean(als), 3) if als else None,
        }

    return {
        "overall": _agg(records),
        "by_bucket": {k: _agg(v) for k, v in by_bucket.items()},
    }


def cmd_prefill_decode(args: argparse.Namespace) -> int:
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    prompts = _load_prompts(args.prompts_file, args.lang, datasets, args.max_input_tokens)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    for rep in range(1, args.repeats + 1):
        for item in prompts:
            max_tok = (
                args.max_tokens
                if args.max_tokens > 0
                else int(item.get("recommended_max_tokens") or item.get("max_tokens") or 1024)
            )
            res = stream_chat_completion(
                base_url=args.base_url,
                model=args.model,
                messages=[{"role": "user", "content": item["prompt"]}],
                max_tokens=max_tok,
                temperature=args.temperature,
                seed=args.seed,
                ignore_eos=args.ignore_eos,
                disable_thinking=args.disable_thinking,
                cache_prompt=False,
                timeout=args.timeout,
                api_key=args.api_key,
            )
            res.pop("output_text", None)
            rec = {
                "id": item["id"],
                "dataset": item.get("dataset", ""),
                "domain": item.get("domain", ""),
                "bucket": item.get("bucket", "default"),
                "language": item.get("language", "unknown"),
                "repeat": rep,
                **res,
            }
            records.append(rec)
            al_str = f" AL={rec['acceptance_len']:.2f}" if rec.get("acceptance_len") is not None else ""
            print(
                f"  [r{rep}] {rec['id']:16s} ({rec['bucket']:12s}) "
                f"in={rec['prompt_tokens']:5d} out={rec['completion_tokens']:4d} "
                f"PF={rec['prefill_tps'] or 0:6.1f} Dec={rec['decode_tps'] or 0:5.2f} t/s"
                f"{al_str} TTFT={rec['ttft_ms']:7.1f}ms sha={rec['sha256']}",
                flush=True,
            )

    summary = {
        "mode": "prefill-decode",
        "label": args.label,
        "lang": args.lang,
        "model": args.model,
        "base_url": args.base_url,
        "datasets": datasets,
        "max_tokens": args.max_tokens,
        "ignore_eos": args.ignore_eos,
        "summary": _summarize_records(records),
        "records": records,
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


def _guess_image_mime(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        return "image/jpeg"
    if ext == ".webp":
        return "image/webp"
    if ext == ".gif":
        return "image/gif"
    return "image/png"


def cmd_multimodal(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    images_b64: List[Tuple[str, str, str]] = []
    if args.images:
        for p_str in args.images.split(","):
            s = p_str.strip()
            if not s:
                continue
            p = Path(s)
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            images_b64.append((p.name, _guess_image_mime(p), b64))
    else:
        for idx in range(args.num_synthetic):
            png = make_synthetic_png_bytes(args.image_size, args.image_size, seed=args.seed + idx)
            images_b64.append((f"synthetic_{args.image_size}x{args.image_size}_{idx}.png", "image/png", base64.b64encode(png).decode("ascii")))

    content: List[Dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
        for _, mime, b64 in images_b64
    ]
    content.append({"type": "text", "text": args.prompt})

    records: List[Dict[str, Any]] = []
    for rep in range(1, args.repeats + 1):
        res = stream_chat_completion(
            base_url=args.base_url,
            model=args.model,
            messages=[{"role": "user", "content": content}],
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            seed=args.seed,
            timeout=args.timeout,
            api_key=args.api_key,
        )
        res.pop("output_text", None)
        rec = {
            "id": f"vlm_{len(images_b64)}img_r{rep}",
            "bucket": f"vlm_{len(images_b64)}img",
            "images": [name for name, _, _ in images_b64],
            "repeat": rep,
            **res,
        }
        records.append(rec)
        print(
            f"  [vlm r{rep}] imgs={len(images_b64)} TTFT={rec['ttft_ms']:7.1f}ms "
            f"Dec={rec['decode_tps'] or 0:5.2f} t/s out={rec['completion_tokens']} sha={rec['sha256']}",
            flush=True,
        )

    summary = {
        "mode": "multimodal",
        "label": args.label,
        "image_count": len(images_b64),
        "summary": _summarize_records(records),
        "records": records,
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    a = json.loads(Path(args.a).read_text(encoding="utf-8"))
    b = json.loads(Path(args.b).read_text(encoding="utf-8"))

    a_recs = {(r["id"], r.get("repeat", 1)): r for r in a.get("records", [])}
    b_recs = {(r["id"], r.get("repeat", 1)): r for r in b.get("records", [])}
    common = sorted(set(a_recs) & set(b_recs))
    parity_exact = sum(1 for k in common if a_recs[k].get("sha256") == b_recs[k].get("sha256"))
    parity_pct = (100.0 * parity_exact / len(common)) if common else 0.0

    a_buckets = (a.get("summary") or {}).get("by_bucket") or {}
    b_buckets = (b.get("summary") or {}).get("by_bucket") or {}
    buckets = [k for k in a_buckets if k in b_buckets]

    def _fmt(val: Optional[float]) -> str:
        return "-" if val is None else str(val)

    def _pct_delta(va: Optional[float], vb: Optional[float]) -> str:
        if va is None or vb is None or va == 0:
            return "-"
        return f"{((vb - va) / va) * 100.0:+.1f}%"

    lines = [
        f"# Speed A/B Comparison: `{a.get('label', 'A')}` vs `{b.get('label', 'B')}`",
        "",
        f"- Greedy Output SHA-256 Parity: **{parity_exact}/{len(common)} ({parity_pct:.1f}%)**",
        "",
        "| Dataset / Bucket | A Prefill (t/s) | B Prefill (t/s) | PF Delta | A Decode (t/s) | B Decode (t/s) | Dec Delta | A TTFT (ms) | B TTFT (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for bk in buckets:
        sa, sb = a_buckets[bk], b_buckets[bk]
        lines.append(
            f"| `{bk}` | {_fmt(sa['median_prefill_tps'])} | {_fmt(sb['median_prefill_tps'])} | "
            f"{_pct_delta(sa['median_prefill_tps'], sb['median_prefill_tps'])} | "
            f"{_fmt(sa['median_decode_tps'])} | {_fmt(sb['median_decode_tps'])} | "
            f"{_pct_delta(sa['median_decode_tps'], sb['median_decode_tps'])} | "
            f"{_fmt(sa['median_ttft_ms'])} | {_fmt(sb['median_ttft_ms'])} |"
        )
    oa = (a.get("summary") or {}).get("overall")
    ob = (b.get("summary") or {}).get("overall")
    if oa and ob:
        lines.append(
            f"| **ALL** | **{_fmt(oa['median_prefill_tps'])}** | **{_fmt(ob['median_prefill_tps'])}** | "
            f"**{_pct_delta(oa['median_prefill_tps'], ob['median_prefill_tps'])}** | "
            f"**{_fmt(oa['median_decode_tps'])}** | **{_fmt(ob['median_decode_tps'])}** | "
            f"**{_pct_delta(oa['median_decode_tps'], ob['median_decode_tps'])}** | "
            f"**{_fmt(oa['median_ttft_ms'])}** | **{_fmt(ob['median_ttft_ms'])}** |"
        )
    out = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).write_text(out, encoding="utf-8")
    print(out)
    return 0


def cmd_self_test(_args: argparse.Namespace) -> int:
    en_pack = load_builtin_datasets("en")
    zh_pack = load_builtin_datasets("zh")
    both_pack = load_builtin_datasets("both")
    assert len(en_pack) == 20, f"Expected 20 EN prompts (4x5), got {len(en_pack)}"
    assert len(zh_pack) == 20, f"Expected 20 ZH prompts (4x5), got {len(zh_pack)}"
    assert len(both_pack) == 40, f"Expected 40 EN+ZH prompts, got {len(both_pack)}"

    assert collections.Counter(r["bucket"] for r in en_pack) == {
        "mt_bench": 5, "gsm8k": 5, "humaneval": 5, "gov_report": 5,
    }
    assert collections.Counter(r["bucket"] for r in zh_pack) == {
        "qa_zh": 5, "gsm8k_zh": 5, "humaneval_zh": 5, "vcsum": 5,
    }
    assert all(4000 <= r["approx_input_tokens"] <= 10000 for r in en_pack if r["bucket"] == "gov_report")
    assert all(4000 <= r["approx_input_tokens"] <= 10000 for r in zh_pack if r["bucket"] == "vcsum")

    png = make_synthetic_png_bytes(64, 64, seed=1)
    assert png.startswith(b"\x89PNG\r\n\x1a\n") and len(png) > 100
    assert _percentile([10.0, 20.0, 30.0, 40.0], 50) == 25.0
    print("speed_bench self-test: PASS (en 4x5=20 + zh 4x5=20 real datasets verified)")
    return 0


def _add_common_http_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--model", default="local-model")
    p.add_argument("--label", default="candidate")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--api-key", default="")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="MobiInfer unified speed, long-context & multimodal VLM benchmark runner")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pd = sub.add_parser("prefill-decode", help="Real 4x5 multi-domain, multi-length prefill & decode speed")
    _add_common_http_args(p_pd)
    p_pd.add_argument("--lang", choices=("en", "zh", "both"), default="en", help="Paper EN track (en), App ZH track (zh), or both")
    p_pd.add_argument(
        "--datasets",
        default=",".join(DEFAULT_DOMAINS),
        help="Comma-separated domains (qa,math,code,long_summary) or aliases (mt_bench,gsm8k,humaneval,gov_report,vcsum,all)",
    )
    p_pd.add_argument("--prompts-file", default="", help="Optional custom JSONL overriding --lang/--datasets")
    p_pd.add_argument("--max-input-tokens", type=int, default=0, help="Optional filter skipping prompts above N input tokens")
    p_pd.add_argument("--max-tokens", type=int, default=0, help="Override per-sample generation cap (0 = sample default 1024, natural EOS)")
    p_pd.add_argument("--ignore-eos", action="store_true", help="Force fixed output length for strict A/B decode control")
    p_pd.add_argument("--disable-thinking", action="store_true", help="Send chat_template_kwargs.enable_thinking=false")
    p_pd.add_argument("--repeats", type=int, default=1)

    p_mm = sub.add_parser("multimodal", help="Single/multi-image VLM end-to-end TTFT & decode test")
    _add_common_http_args(p_mm)
    p_mm.add_argument("--images", default="", help="Comma-separated image paths (omit to use deterministic synthetic PNGs)")
    p_mm.add_argument("--num-synthetic", type=int, default=1)
    p_mm.add_argument("--image-size", type=int, default=512)
    p_mm.add_argument("--prompt", default="Describe the colors, structure, and visual details of this image.")
    p_mm.add_argument("--max-tokens", type=int, default=256)
    p_mm.add_argument("--repeats", type=int, default=3)

    p_cmp = sub.add_parser("compare", help="Paired A/B speed + greedy SHA-256 parity comparison")
    p_cmp.add_argument("--a", required=True, help="Baseline results.json")
    p_cmp.add_argument("--b", required=True, help="Candidate results.json")
    p_cmp.add_argument("--out", default="")

    sub.add_parser("self-test", help="Verify committed en/ and zh/ 4x5 real dataset packs, PNG generator, and stats")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    dispatch: Dict[str, Callable[[argparse.Namespace], int]] = {
        "prefill-decode": cmd_prefill_decode,
        "multimodal": cmd_multimodal,
        "compare": cmd_compare,
        "self-test": cmd_self_test,
    }
    return dispatch[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
