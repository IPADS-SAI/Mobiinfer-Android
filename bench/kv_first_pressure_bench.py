#!/usr/bin/env python3
"""KV-First Pressure Ladder 4-Scenario End-to-End & Cold-UFS Benchmark Suite.

Evaluates Group A (Baseline: MoE chunk_paging shrink first, KV stays resident in RAM)
vs Group B (Treatment: Tier 1 llama_memory_trim -> Tier 2 Qwen4 10-layer Full-Attn KV
Flash offload [B1 3:1 async prefetch / B2 QSA top-2048 sparse gather] -> Tier 3 MoE shrink).

Subcommands:
  ufs-bench   Push & run qwen4_kv_ufs_bench_arm64 on device across 16K..128K x Q8_0/F16
              with root drop_caches=3 and /proc/self/io cold-UFS verification.
  e2e         Run the 4 end-to-end Android app scenarios (S1..S4) on a connected Android device
              reusing PR #27 synthetic foreground workloads (01_browser_burst, 04_heavy_3d_game)
              and battery thermal (<43.0 C) safety guards.
  compare     Render unified JSON + Markdown A vs B comparison table from saved JSONs.
  self-test   Run offline validation of parsers, ITL math, prompt builders, and report rendering.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import statistics
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
COEX_DIR = HERE / "coexistence"
TEMPLATES_DIR = COEX_DIR / "templates"
DEFAULT_BUILD_BENCH_DIR = REPO_ROOT / "build-bench"

PKG = "com.mobiinfer.demo"
UI_DUMP_PATH = "/sdcard/ui_kv_first_bench.xml"
TMP_PUSH_PATH = "/data/local/tmp/kv_first_bench_tmp.dat"
REMOTE_BENCH_DIR = "/data/local/tmp/kv_first_bench"
COEX_UFS_SCRATCH = f"{REMOTE_BENCH_DIR}/coex_io_scratch.bin"

PRESSURE_PROPS = (
    "debug.mobiinfer.pressure_low_mb",
    "debug.mobiinfer.pressure_high_mb",
    "debug.mobiinfer.pressure_need_mb",
    "debug.mobiinfer.pressure_cooldown_ms",
)

# Deterministic high-information technical paragraph (~127 Qwen4 tokens per section)
SECTION_PARAS: Tuple[str, ...] = (
    (
        "Modern mobile inference engines for Mixture-of-Experts (MoE) large language models must balance "
        "limited DRAM bandwidth, UFS flash read latency, and Hexagon HTP VTCM capacity across 40 transformer layers. "
        "When experts are streamed dynamically from flash storage into a bounded slot bank, non-uniform per-layer "
        "chunk paging allocates extra resident slots to high-entropy layers while keeping low-entropy layers compact. "
        "Combined with speculative decoding via lightweight DFlash2 or DSpark drafters, multi-token verification "
        "amortizes both dense weight DMA and routed expert reads across four to six tokens per target forward pass. "
        "Meanwhile, Gated Delta Net linear attention layers maintain fixed-size 128x128 recurrent states per head, "
        "enabling bounded memory usage at long context lengths with fast FP16 rollback snapshots during speculative verify."
    ),
    (
        "Under concurrent foreground pressure from mobile browsers, social feeds, or 3D games, Android LMKD "
        "evaluates process PSS and available system memory continuously. Shrinking MoE expert cache slots "
        "first increases expert miss rates on every decode step, amplifying UFS read traffic and stretching "
        "inter-token latency. In contrast, Qwen4's 3:1 GDN-to-Full-Attention layer ratio isolates full KV "
        "caches to only 10 of 40 layers, allowing a KV-first pressure ladder to trim unused KV pages, stream "
        "inactive full-attention layers from flash in a two-slot double buffer behind three GDN layers, or "
        "perform QSA top-2048 block-sparse gather before touching hot MoE expert slots."
    ),
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def percentile(values: Sequence[float], pct: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    idx = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    frac = idx - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 3)


def qwen4_analytical_kv_mib(n_ctx: int, kv_type: str = "q8_0", include_idx: bool = True) -> Dict[str, float]:
    """Exact Qwen4-35B-A3B KV + Indexer + GDN recurrent footprint (matches llama-qwen4-kv-streamer.h)."""
    kv_type_norm = kv_type.lower()
    if kv_type_norm == "f16":
        kv_row_k = 512 * 2
        kv_row_v = 512 * 2
        idx_row_k = 128 * 2
    else:
        # Q8_0: 34 bytes per 32 elements
        kv_row_k = (512 // 32) * 34  # 544 B
        kv_row_v = (512 // 32) * 34  # 544 B
        idx_row_k = (128 // 32) * 34  # 136 B
    n_fa = 10
    full_kv_bytes = n_fa * n_ctx * (kv_row_k + kv_row_v)
    idx_k_bytes = n_fa * n_ctx * idx_row_k if include_idx else 0
    staging_2slot_bytes = 2 * n_ctx * (kv_row_k + kv_row_v)
    # 30 GDN layers: slot0 F32 (2 MiB/L) + 5 FP16 snaps (5 MiB/L) + conv R + PLE
    gdn_recurrent_mib = 228.5625
    mib = 1024.0 * 1024.0
    return {
        "full_10l_kv_mib": round(full_kv_bytes / mib, 3),
        "idx_k_mib": round(idx_k_bytes / mib, 3),
        "staging_2slot_mib": round(staging_2slot_bytes / mib, 3),
        "path_b_saved_mib": round((full_kv_bytes - staging_2slot_bytes) / mib, 3),
        "gdn_recurrent_mib": round(gdn_recurrent_mib, 3),
        "total_kv_and_idx_mib": round((full_kv_bytes + idx_k_bytes) / mib, 3),
    }


TOKENS_PER_SECTION = 176.0


def build_long_prompt(target_tokens: int, tag: str) -> str:
    """Deterministically generate a prompt close to `target_tokens` Qwen4 tokens.

    Empirical calibration on Qwen4 tokenizer: ~176 tokens per formatted section
    (98 sections tokenized to 17,288 tokens including system/chat template).
    Includes unique per-section numeric markers so continuation questions test true
    long-context KV retention rather than generic memorization.
    """
    n_sections = max(4, int(round(max(target_tokens - 350, 700) / TOKENS_PER_SECTION)))
    header = (
        f"You are analyzing a technical specification archive ({tag}, {n_sections} sections). "
        "Read all sections carefully. At the end, provide a structured 6-bullet technical synthesis "
        "citing the exact calibration constants from Section 1, the middle section, and the final section.\n\n"
    )
    lines = [header]
    for i in range(1, n_sections + 1):
        para = SECTION_PARAS[(i - 1) % len(SECTION_PARAS)]
        code_val = (i * 73 + 19) % 997
        lines.append(f"Section {i} [CAL-{i:04d}={code_val}]: {para}")
    lines.append(
        "\nNow write a detailed 6-bullet technical summary covering memory hierarchy, KV streaming, "
        "MoE paging, speculative verification, and the exact CAL constants for Section 1, "
        f"Section {n_sections // 2}, and Section {n_sections}."
    )
    return "\n".join(lines)


def build_followup_prompt(n_sections_turn1: int) -> str:
    return (
        f"Without repeating the full document, list the exact CAL constants from Section 1, "
        f"Section {n_sections_turn1 // 2}, and Section {n_sections_turn1}, then explain in 3 concise "
        "numbered points why offloading full-attention KV layers before shrinking MoE expert slots "
        "protects decode tail latency under Android memory pressure."
    )


def build_bench_runtime_cfg(
    *,
    max_tokens: int,
    label: str,
    kv_type: str,
    prompt_file: Optional[str] = None,
    prompt_files: Optional[Sequence[str]] = None,
    temperature: float = 0.0,
    seed: int = 42,
) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "max_tokens": max_tokens,
        "label": label,
        "cache_type_k": kv_type,
        "cache_type_v": kv_type,
        "temperature": temperature,
        "seed": seed,
    }
    if prompt_files is not None:
        cfg["benchmark_prompt_files"] = list(prompt_files)
    elif prompt_file is not None:
        cfg["benchmark_prompt_file"] = prompt_file
    return cfg


def build_model_prefs_xml(
    model_id: str,
    budget_mb: int,
    context_size: int,
    elastic_resize: bool = True,
    htp_dma_pacing: bool = False,
) -> str:
    return (
        "<?xml version='1.0' encoding='utf-8' standalone='yes' ?>\n"
        "<map>\n"
        f'    <int name="minicpm47_memory_budget_v3_mb" value="{budget_mb}" />\n'
        f'    <boolean name="moe_elastic_resize_enabled" value="{"true" if elastic_resize else "false"}" />\n'
        f'    <string name="selected_model_id">{model_id}</string>\n'
        f'    <int name="context_size_tokens" value="{context_size}" />\n'
        '    <boolean name="minicpm47_memory_budget_reload_pending" value="false" />\n'
        f'    <boolean name="htp_dma_pacing_foreground_enabled" value="{"true" if htp_dma_pacing else "false"}" />\n'
        '    <string name="default_model_applied_id">qwen4-35b-a3b-q2k</string>\n'
        "</map>\n"
    )


def parse_telemetry_from_logs(log_text: str, timings: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Parse MoE slots, pressure events, step/token ITL, KV-first & Path-A/B telemetry from logcat."""
    # 1. Decode step intervals from [moe-ssd] decode lines -> P50 / P99 ITL
    step_ms_list: List[float] = []
    decode_lines: List[Dict[str, Any]] = []
    for m in re.finditer(
        r"\[moe-ssd\]\s+decode\s+#(\d+)\s+tok=(\d+).*?readall=([\d.]+)MiB.*?interval_ms=([\d.]+)\s+span=(\d+)",
        log_text,
    ):
        idx = int(m.group(1))
        tok = int(m.group(2))
        readall_mib = float(m.group(3))
        interval_ms = float(m.group(4))
        span = max(1, int(m.group(5)))
        # Skip step #1 warm/prefill transition outlier if interval_ms is multi-second prefill carry-over
        per_step_ms = interval_ms / span
        decode_lines.append(
            {
                "idx": idx,
                "tok": tok,
                "readall_mib": readall_mib,
                "interval_ms": interval_ms,
                "span": span,
                "per_step_ms": round(per_step_ms, 3),
            }
        )
        if idx >= 2 and 0.1 < per_step_ms < 5000.0:
            step_ms_list.append(per_step_ms)

    # Convert per-step wall latency to effective per-token ITL using measured average accepted tokens/step
    mean_itl_ms: Optional[float] = None
    tokens_per_step = 1.0
    if timings and timings.get("predicted_n") and timings.get("predicted_ms"):
        pred_n = float(timings["predicted_n"])
        pred_ms = float(timings["predicted_ms"])
        if pred_n > 0:
            mean_itl_ms = round(pred_ms / pred_n, 3)
            if step_ms_list:
                # Total decode steps ~ pred_ms / mean(step_ms); tokens/step = pred_n / steps
                avg_step = statistics.mean(step_ms_list)
                if avg_step > 0 and mean_itl_ms > 0:
                    tokens_per_step = max(1.0, avg_step / mean_itl_ms)

    token_itl_samples = [round(s / tokens_per_step, 3) for s in step_ms_list]

    # 2. MoE chunk_paging geometry & pressure shrink / grow events
    chunk_prealloc: Optional[Dict[str, Any]] = None
    m_pre = re.search(
        r"chunk-paging: prealloc\s+(\d+)\s+growth chunk\(s\)\s+\(([\d.]+)\s+MiB\)\s+in\s+([\d.]+)\s+ms\s+->\s+resident=(\d+)/(\d+)\s+\(mapped=([\d.]+)\s+MiB",
        log_text,
    )
    if m_pre:
        chunk_prealloc = {
            "growth_chunks": int(m_pre.group(1)),
            "growth_mib": float(m_pre.group(2)),
            "elapsed_ms": float(m_pre.group(3)),
            "resident": int(m_pre.group(4)),
            "budget": int(m_pre.group(5)),
            "mapped_mib": float(m_pre.group(6)),
        }

    # Initial physical window slots from MoE runtime config
    moe_init_slots: Optional[int] = None
    m_phys = re.search(r"chunk_paging(?: non-uniform| auto-)? geometry:.*?\bphys_avg_W=(\d+)", log_text)
    if m_phys:
        moe_init_slots = int(m_phys.group(1))
    else:
        m_geo = re.search(r"chunk_paging(?: non-uniform| auto-)? geometry:.*?\bW=(\d+)", log_text)
        if m_geo:
            moe_init_slots = int(m_geo.group(1))
        else:
            m_ec = re.search(r"MoE runtime: expert configuration: cache=(\d+)\s+prefetch=(\d+)", log_text)
            if m_ec:
                moe_init_slots = int(m_ec.group(1)) + int(m_ec.group(2))

    # Track chronological tier events to verify KV-First degradation order!
    tier_events: List[Tuple[int, str, Dict[str, Any]]] = []

    shrink_events: List[Dict[str, Any]] = []
    for m in re.finditer(
        r"chunk-paging: pressure-shrink\s+(\d+)\s+chunk\(s\),\s+([\d.]+)\s+MiB freed in\s+([\d.]+)\s+ms.*?resident=(\d+)/(\d+)",
        log_text,
    ):
        ev = {
            "chunks": int(m.group(1)),
            "freed_mib": float(m.group(2)),
            "elapsed_ms": float(m.group(3)),
            "resident": int(m.group(4)),
            "budget": int(m.group(5)),
        }
        shrink_events.append(ev)
        tier_events.append((m.start(), "tier3_moe_shrink", ev))

    grow_events: List[Dict[str, Any]] = []
    for m in re.finditer(
        r"chunk-paging: pressure-grow\s+(\d+)\s+chunk\(s\),\s+([\d.]+)\s+MiB allocated in\s+([\d.]+)\s+ms.*?resident=(\d+)/(\d+)",
        log_text,
    ):
        ev = {
            "chunks": int(m.group(1)),
            "alloc_mib": float(m.group(2)),
            "elapsed_ms": float(m.group(3)),
            "resident": int(m.group(4)),
            "budget": int(m.group(5)),
        }
        grow_events.append(ev)
        tier_events.append((m.start(), "tier3_moe_grow", ev))

    # Worker / JNI pressure step snapshots (supports both Group A legacy and PR #71 KV-First formats)
    pressure_steps: List[Dict[str, Any]] = []
    pr71_moe_slots_series: List[Tuple[int, int]] = []
    pr71_kv_trim_cum_bytes: List[int] = []
    pr71_kv_offload_bytes_series: List[int] = []
    streamer_io_us_vals: List[int] = []
    streamer_stall_us_vals: List[int] = []
    streamer_qsa_us_vals: List[int] = []
    streamer_read_bytes_vals: List[int] = []
    idle_offload_step_ms_vals: List[float] = []

    for m in re.finditer(
        r"moe-pressure(?:-worker)?:\s+([^\n]+)",
        log_text,
    ):
        line = m.group(1)
        m_delta = re.search(r"\bdelta=(-?\d+)", line)
        m_win = re.search(r"\bwindow=(\d+)", line)
        m_pool = re.search(r"\bpool=(\d+)", line)
        m_full = re.search(r"\bfull=(\d+)", line)
        m_gen = re.search(r"\bgeneration=(\d+)", line)
        if m_delta and m_win and m_pool and m_full and m_gen:
            step_d: Dict[str, Any] = {
                "delta_bytes": int(m_delta.group(1)),
                "window_bytes": int(m_win.group(1)),
                "pool_bytes": int(m_pool.group(1)),
                "full_bytes": int(m_full.group(1)),
                "generation": int(m_gen.group(1)),
            }
            m_tier = re.search(r"\btier=(\d+)", line)
            m_mode = re.search(r"\bkv_mode=(\d+)", line)
            m_kvt = re.search(r"\bkv_trim=(\d+)", line)
            m_kvo = re.search(r"\bkv_offload=(\d+)", line)
            m_slots = re.search(r"\bmoe_slots=(\d+)/(\d+)", line)
            if m_tier:
                step_d["pressure_tier"] = int(m_tier.group(1))
            if m_mode:
                step_d["kv_offload_mode"] = int(m_mode.group(1))
            if m_kvt:
                kvt_b = int(m_kvt.group(1))
                step_d["kv_trim_bytes"] = kvt_b
                if kvt_b > 0:
                    pr71_kv_trim_cum_bytes.append(kvt_b)
            if m_kvo:
                kvo_b = int(m_kvo.group(1))
                step_d["kv_offload_bytes"] = kvo_b
                pr71_kv_offload_bytes_series.append(kvo_b)
            if m_slots:
                cur_s, max_s = int(m_slots.group(1)), int(m_slots.group(2))
                if max_s > 0:
                    pr71_moe_slots_series.append((cur_s, max_s))
                    step_d["moe_slots_cur"] = cur_s
                    step_d["moe_slots_max"] = max_s
            pressure_steps.append(step_d)

        m_st = re.search(
            r"streamer\(io_us=(\d+)\s+stall_us=(\d+)\s+qsa_us=(\d+)\s+read_bytes=(\d+)\)",
            line,
        )
        if m_st:
            streamer_io_us_vals.append(int(m_st.group(1)))
            streamer_stall_us_vals.append(int(m_st.group(2)))
            streamer_qsa_us_vals.append(int(m_st.group(3)))
            streamer_read_bytes_vals.append(int(m_st.group(4)))

    # 3. PR #71 KV-First pressure-ladder, Flash KV streaming/idle offload, and nativeMoeStats JSON
    kv_trim_event_bytes = 0
    kv_state_events: List[Tuple[int, str, Optional[float]]] = []  # (offset, state, resident_mib_or_none)

    for m in re.finditer(
        r"pressure-ladder:\s+([^\n]+)",
        log_text,
    ):
        line = m.group(1)
        m_tier = re.search(r"\btier=(\d+)", line)
        m_mode = re.search(r"\bmode=(\d+)", line)
        m_delta = re.search(r"\bdelta=(-?\d+)", line)
        m_kvt = re.search(r"\bkv_trim=(\d+)", line)
        m_kvo = re.search(r"\bkv_offload=(\d+)", line)
        m_moe = re.search(r"\bmoe_freed=(\d+)", line)
        m_slots = re.search(r"\bmoe_slots=(\d+)/(\d+)", line)
        m_step_ms = re.search(r"\bstep_ms=([\d.]+)", line)
        m_st = re.search(
            r"streamer\(io_us=(\d+)\s+stall_us=(\d+)\s+qsa_us=(\d+)\s+read_bytes=(\d+)\)",
            line,
        )
        tier_v = int(m_tier.group(1)) if m_tier else 0
        mode_v = int(m_mode.group(1)) if m_mode else 0
        delta_v = int(m_delta.group(1)) if m_delta else 0
        kvt_v = int(m_kvt.group(1)) if m_kvt else 0
        kvo_v = int(m_kvo.group(1)) if m_kvo else 0
        moe_v = int(m_moe.group(1)) if m_moe else 0

        if kvt_v > 0 and (tier_v == 1 or (kvo_v == 0 and moe_v == 0)):
            kv_trim_event_bytes += kvt_v
            tier_events.append((m.start(), "tier1_kv_trim", {"freed_bytes": kvt_v}))
        elif kvt_v > 0:
            kv_trim_event_bytes += kvt_v
        if kvo_v > 0 and delta_v > 0 and moe_v == 0 and (tier_v == 2 or mode_v in (1, 2)):
            pr71_kv_offload_bytes_series.append(kvo_v)
            tier_events.append((m.start(), "tier2_kv_offload", {"offloaded_bytes": kvo_v, "mode": mode_v}))
            if mode_v == 2 and m_step_ms:
                idle_offload_step_ms_vals.append(float(m_step_ms.group(1)))
        elif delta_v < 0 and mode_v == 0:
            pr71_kv_offload_bytes_series.append(0)
        if moe_v > 0:
            tier_events.append((m.start(), "tier3_moe_shrink", {"freed_bytes": moe_v}))
        if m_slots:
            cur_s, max_s = int(m_slots.group(1)), int(m_slots.group(2))
            if max_s > 0:
                pr71_moe_slots_series.append((cur_s, max_s))
        if m_st:
            streamer_io_us_vals.append(int(m_st.group(1)))
            streamer_stall_us_vals.append(int(m_st.group(2)))
            streamer_qsa_us_vals.append(int(m_st.group(3)))
            streamer_read_bytes_vals.append(int(m_st.group(4)))

    # Tier 1 paged KV trim log lines (moe-pressure-worker / dense-pressure / generic fallback)
    for m in re.finditer(
        r"trimmed paged KV cache,\s+reclaimed\s+([\d.]+)\s+MiB\s+\((\d+)\s+bytes\)",
        log_text,
    ):
        b = int(m.group(2))
        kv_trim_event_bytes += b
        tier_events.append((m.start(), "tier1_kv_trim", {"freed_bytes": b}))

    for m in re.finditer(
        r"(?:llama_memory_trim|kv-first:?\s*tier1)[^\n]*?\bfreed[=_:\s]+([1-9]\d*)\s*(B|KiB|MiB|bytes)?",
        log_text,
        re.IGNORECASE,
    ):
        val = float(m.group(1))
        unit = (m.group(2) or "B").lower()
        if unit == "mib":
            val *= 1024.0 * 1024.0
        elif unit == "kib":
            val *= 1024.0
        kv_trim_event_bytes += int(val)
        tier_events.append((m.start(), "tier1_kv_trim", {"freed_bytes": int(val)}))

    # Tier 2 active Flash KV streaming activation (exact PR #71 format)
    for m in re.finditer(
        r"activated active Flash KV streaming\s*\([^\n]*?staging=([\d.]+)\+([\d.]+)\s*MiB,\s*net_saved=([\d.]+)\s*MiB",
        log_text,
    ):
        staging_mib = round(float(m.group(1)) + float(m.group(2)), 2)
        saved_mib = float(m.group(3))
        tier_events.append((m.start(), "tier2_kv_offload", {"mode": "active_streaming", "staging_mib": staging_mib, "net_saved_mib": saved_mib}))
        kv_state_events.append((m.start(), "active_streaming", staging_mib))

    # Tier 2 idle Flash KV offload succeeded (exact PR #71 format)
    for m in re.finditer(
        r"Tier 2 idle Flash KV offload succeeded\s*\(freed=([\d.]+)\s*MiB,\s*total_offloaded=([\d.]+)\s*MiB",
        log_text,
    ):
        freed_mib = float(m.group(1))
        tier_events.append((m.start(), "tier2_kv_offload", {"mode": "idle_evict", "freed_mib": freed_mib}))
        kv_state_events.append((m.start(), "idle_evict", 0.0))

    # Tier 2 idle Flash KV restore (exact PR #71 format)
    restored_elapsed_ms: Optional[float] = None
    for m in re.finditer(
        r"restored idle Flash KV state\s*\(file=([\d.]+)\s*MiB,\s*ram=([\d.]+)\s*MiB,\s*elapsed=([\d.]+)\s*ms\)",
        log_text,
    ):
        restored_ram_mib = float(m.group(2))
        restored_elapsed_ms = float(m.group(3))
        kv_state_events.append((m.start(), "restored", restored_ram_mib))

    # Explicit generic Tier 2 log hook (strictly excludes startup `kv-offload: app cache dir registered:`)
    for m in re.finditer(
        r"(?:kv-first:?\s*tier2|qwen4[_-]kv[_-]offload|qwen4[_-]kv[_-]streamer|kv[_-]streamer[_-]enable)[^\n]*",
        log_text,
        re.IGNORECASE,
    ):
        if "app cache dir registered" in m.group(0):
            continue
        tier_events.append((m.start(), "tier2_kv_offload", {"line": m.group(0)[:160]}))

    # Parse nativeMoeStats JSON snapshots logged by LlamaEngine (cumulative counters + slot geometry)
    for m in re.finditer(r"\{[^{}]*\"pressure_tier\"[^{}]*\}", log_text):
        try:
            st_json = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if not isinstance(st_json, dict):
            continue
        if isinstance(st_json.get("streamer_prefetch_io_us"), (int, float)):
            streamer_io_us_vals.append(int(st_json["streamer_prefetch_io_us"]))
        if isinstance(st_json.get("streamer_acquire_stall_us"), (int, float)):
            streamer_stall_us_vals.append(int(st_json["streamer_acquire_stall_us"]))
        if isinstance(st_json.get("streamer_qsa_gather_us"), (int, float)):
            streamer_qsa_us_vals.append(int(st_json["streamer_qsa_gather_us"]))
        if isinstance(st_json.get("streamer_bytes_read"), (int, float)):
            streamer_read_bytes_vals.append(int(st_json["streamer_bytes_read"]))
        if isinstance(st_json.get("kv_trimmed_bytes"), (int, float)) and st_json["kv_trimmed_bytes"] > 0:
            pr71_kv_trim_cum_bytes.append(int(st_json["kv_trimmed_bytes"]))
        if isinstance(st_json.get("kv_offloaded_bytes"), (int, float)):
            pr71_kv_offload_bytes_series.append(int(st_json["kv_offloaded_bytes"]))
        cur_s = st_json.get("moe_window_slots_cur")
        max_s = st_json.get("moe_window_slots_max")
        if isinstance(cur_s, int) and isinstance(max_s, int) and max_s > 0:
            pr71_moe_slots_series.append((cur_s, max_s))

    def max_int_field(pattern: str, extra: Sequence[int]) -> int:
        vals = [int(x) for x in re.findall(pattern, log_text)]
        vals.extend(extra)
        return max(vals) if vals else 0

    def last_float_field(pattern: str) -> Optional[float]:
        vals = re.findall(pattern, log_text)
        return float(vals[-1]) if vals else None

    # Cumulative streamer counters: always take max() across repeated step/stats logs, never sum()
    prefetch_io_us = max_int_field(r"\bprefetch_io_us[=:\s]+(\d+)", streamer_io_us_vals)
    acquire_stall_us = max_int_field(r"\bacquire_stall_us[=:\s]+(\d+)", streamer_stall_us_vals)
    qsa_gather_us = max_int_field(r"\bqsa_gather_us[=:\s]+(\d+)", streamer_qsa_us_vals)
    streamer_read_bytes = max(streamer_read_bytes_vals) if streamer_read_bytes_vals else 0
    kv_trim_freed_bytes = max(pr71_kv_trim_cum_bytes) if pr71_kv_trim_cum_bytes else kv_trim_event_bytes

    kv_resident_bytes_log = last_float_field(r"\bkv_resident_bytes[=:\s]+(\d+)")
    offload_save_ms = last_float_field(r"(?:kv_offload_save_ms|state_save_ms|path_a_save_ms)[=:\s]+([\d.]+)")
    if offload_save_ms is None and idle_offload_step_ms_vals:
        offload_save_ms = round(idle_offload_step_ms_vals[-1], 2)
    if offload_save_ms is None:
        kvsnap_save_ms = last_float_field(
            r"\[kv-snapshot\]\s+SAVED\b[^(\n]*\([\d.]+\s*MiB\s+in\s+([\d.]+)\s*ms"
        )
        if kvsnap_save_ms is not None:
            offload_save_ms = round(kvsnap_save_ms, 2)
    offload_reload_ms = last_float_field(r"(?:kv_offload_reload_ms|state_load_ms|path_a_reload_ms)[=:\s]+([\d.]+)")
    if offload_reload_ms is None and restored_elapsed_ms is not None:
        offload_reload_ms = round(restored_elapsed_ms, 2)
    if offload_reload_ms is None:
        kvsnap_reload_matches = re.findall(
            r"(?:\[kv-snapshot\]\s+(?:HIT\s+restored|RESTORED)\b[^\n]*?\bin\s+([\d.]+)\s*ms"
            r"|kvsnap\s+HIT\b[^\n]*?\bload_ms=([\d.]+))",
            log_text,
        )
        kvsnap_reload_vals = [float(a or b) for a, b in kvsnap_reload_matches if (a or b)]
        if kvsnap_reload_vals:
            offload_reload_ms = round(kvsnap_reload_vals[-1], 2)

    # Parse actual KV cache allocation reported by llama_kv_cache (last size/initial value, never double-summing)
    llama_kv_mib: Optional[float] = None
    kv_allocs = re.findall(r"llama_kv_cache:\s+(?:size|initial)\s*=\s*([\d.]+)\s*MiB", log_text)
    if kv_allocs:
        llama_kv_mib = round(float(kv_allocs[-1]), 2)

    # Derive live KV resident RAM in MiB (explicit log > active streaming staging / idle evict > alloc - offloaded)
    kv_resident_mib_log: Optional[float] = (
        round(kv_resident_bytes_log / (1024.0 * 1024.0), 2) if kv_resident_bytes_log is not None else None
    )
    if kv_resident_mib_log is None and kv_state_events:
        kv_state_events.sort(key=lambda t: t[0])
        _, _, last_res_mib = kv_state_events[-1]
        if last_res_mib is not None:
            kv_resident_mib_log = round(last_res_mib, 2)
    if kv_resident_mib_log is None and pr71_kv_offload_bytes_series and llama_kv_mib is not None:
        last_off_mib = pr71_kv_offload_bytes_series[-1] / (1024.0 * 1024.0)
        if last_off_mib > 0:
            kv_resident_mib_log = round(max(0.0, llama_kv_mib - last_off_mib), 2)

    # Sort tier events chronologically
    tier_events.sort(key=lambda t: t[0])
    tier_order: List[str] = []
    for _, kind, _ in tier_events:
        if not tier_order or tier_order[-1] != kind:
            tier_order.append(kind)

    # Detect LMKD / lowmemorykiller kills for com.mobiinfer.demo
    lmkd_hits = re.findall(
        r"(?:lowmemorykiller|lmkd)[^\n]*com\.mobiinfer\.demo[^\n]*",
        log_text,
        re.IGNORECASE,
    )

    # Derive MoE window slots pre / min / post
    budget_chunks = chunk_prealloc["budget"] if chunk_prealloc else None
    pre_chunks = chunk_prealloc["resident"] if chunk_prealloc else None
    resident_series = [pre_chunks] if pre_chunks is not None else []
    for ev in shrink_events:
        resident_series.append(ev["resident"])
        budget_chunks = budget_chunks or ev["budget"]
    for ev in grow_events:
        resident_series.append(ev["resident"])
        budget_chunks = budget_chunks or ev["budget"]
    min_chunks = min(resident_series) if resident_series else None
    post_chunks = resident_series[-1] if resident_series else None

    min_window_bytes = min((s["window_bytes"] for s in pressure_steps), default=None)
    post_window_bytes = pressure_steps[-1]["window_bytes"] if pressure_steps else None
    full_window_bytes = max((s["full_bytes"] for s in pressure_steps), default=None)

    # Scale virtual/physical slots by (resident / budget) when chunk_paging is active,
    # preferring direct PR #71 moe_slots=CUR/MAX telemetry when present.
    def scale_slots(chunks: Optional[int]) -> Optional[float]:
        if moe_init_slots is None:
            return None
        if chunks is None or not budget_chunks:
            return float(moe_init_slots)
        return round(moe_init_slots * (chunks / float(budget_chunks)), 1)

    pre_slots_eff = scale_slots(pre_chunks)
    min_slots_eff = scale_slots(min_chunks)
    post_slots_eff = scale_slots(post_chunks)
    if pr71_moe_slots_series:
        if moe_init_slots is None:
            moe_init_slots = pr71_moe_slots_series[0][1]
        if pre_slots_eff is None:
            pre_slots_eff = float(pr71_moe_slots_series[0][1])
        cur_vals = [c for c, _ in pr71_moe_slots_series]
        min_slots_eff = float(min(cur_vals)) if min_slots_eff is None else min(min_slots_eff, float(min(cur_vals)))
        post_slots_eff = float(cur_vals[-1])

    return {
        "itl_ms": {
            "mean": mean_itl_ms,
            "p50": percentile(token_itl_samples, 50.0) if token_itl_samples else mean_itl_ms,
            "p99": percentile(token_itl_samples, 99.0) if token_itl_samples else mean_itl_ms,
            "step_p50_ms": percentile(step_ms_list, 50.0),
            "step_p99_ms": percentile(step_ms_list, 99.0),
            "tokens_per_step_est": round(tokens_per_step, 2),
            "step_samples": len(step_ms_list),
        },
        "moe_slots": {
            "init_slots": moe_init_slots,
            "pre_slots_eff": pre_slots_eff,
            "min_slots_eff": min_slots_eff,
            "post_slots_eff": post_slots_eff,
            "budget_chunks": budget_chunks,
            "pre_chunks": pre_chunks,
            "min_chunks": min_chunks,
            "post_chunks": post_chunks,
            "full_window_mib": round(full_window_bytes / (1024.0 * 1024.0), 2) if full_window_bytes else None,
            "min_window_mib": round(min_window_bytes / (1024.0 * 1024.0), 2) if min_window_bytes else None,
            "post_window_mib": round(post_window_bytes / (1024.0 * 1024.0), 2) if post_window_bytes else None,
            "shrink_count": len(shrink_events),
            "grow_count": len(grow_events),
            "total_moe_freed_mib": round(sum(e["freed_mib"] for e in shrink_events), 2),
            "total_moe_regrown_mib": round(sum(e["alloc_mib"] for e in grow_events), 2),
        },
        "kv_telemetry": {
            "llama_kv_alloc_mib": llama_kv_mib,
            "kv_resident_mib_log": kv_resident_mib_log,
            "kv_trim_freed_mib": round(kv_trim_freed_bytes / (1024.0 * 1024.0), 3),
            "prefetch_io_us": prefetch_io_us,
            "acquire_stall_us": acquire_stall_us,
            "qsa_gather_us": qsa_gather_us,
            "streamer_read_bytes": streamer_read_bytes,
            "offload_save_ms": offload_save_ms,
            "offload_reload_ms": offload_reload_ms,
            "tier_order": tier_order,
        },
        "moe_ssd_readall_mib_sum": round(sum(d["readall_mib"] for d in decode_lines), 2),
        "lmkd_kill_lines": lmkd_hits,
    }


class DeviceHarness:
    """Generic ADB helper supporting both root (`su`) and debuggable (`run-as`) transports."""

    def __init__(
        self,
        *,
        serial: Optional[str] = None,
        adb_port: Optional[str] = None,
        adb_bin: str = "adb",
        transport: str = "auto",
        device_label: Optional[str] = None,
    ) -> None:
        self.adb_bin = adb_bin
        self.port = str(adb_port or os.environ.get("ANDROID_ADB_SERVER_PORT", "5037"))
        self.serial = serial or os.environ.get("ANDROID_SERIAL") or ""
        self.alias = device_label or self.serial or "android-device"
        if transport == "auto":
            self.transport = self._detect_transport()
        else:
            self.transport = transport

    def _base_adb(self) -> List[str]:
        cmd = [*shlex.split(self.adb_bin), "-P", self.port]
        if self.serial:
            cmd += ["-s", self.serial]
        return cmd

    def _detect_transport(self) -> str:
        res = subprocess.run(
            [*self._base_adb(), "shell", "su -c id"],
            capture_output=True, text=True, errors="replace", timeout=15, check=False,
        )
        if res.returncode == 0 and "uid=0" in res.stdout:
            return "su"
        return "run-as"

    def adb(
        self,
        *args: str,
        check: bool = True,
        timeout: int = 240,
        stdin_text: Optional[str] = None,
    ) -> str:
        res = subprocess.run(
            [*self._base_adb(), *args],
            input=stdin_text,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
        )
        if check and res.returncode != 0:
            raise RuntimeError(
                f"adb {' '.join(args)} failed (rc={res.returncode}): {(res.stderr or res.stdout).strip()}"
            )
        return res.stdout

    def popen_shell(self, cmd: str) -> subprocess.Popen:
        return subprocess.Popen(
            [*self._base_adb(), "shell", cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
        )

    def su(self, cmd: str, check: bool = True, timeout: int = 60) -> str:
        return self.adb("shell", f"su -c {shlex.quote(cmd)}", check=check, timeout=timeout)

    def battery_temp_c(self) -> float:
        out = self.adb("shell", "dumpsys battery | grep temperature", check=False, timeout=15)
        m = re.search(r"temperature:\s*(\d+)", out)
        return int(m.group(1)) / 10.0 if m else 0.0

    def wait_cool(self, temp_limit: float = 43.0) -> float:
        t = self.battery_temp_c()
        while t >= temp_limit:
            print(f"[kv-bench] {self.alias}: battery {t:.1f}C >= {temp_limit:.1f}C, cooling 15s...", file=sys.stderr, flush=True)
            time.sleep(15)
            t = self.battery_temp_c()
        return t

    def memavailable_mb(self) -> int:
        out = self.adb("shell", "grep '^MemAvailable:' /proc/meminfo", check=False, timeout=15)
        m = re.search(r"MemAvailable:\s+(\d+)\s+kB", out)
        return int(m.group(1)) // 1024 if m else -1

    def app_pid(self) -> Optional[int]:
        out = self.adb("shell", f"pidof {PKG}", check=False, timeout=15).strip()
        if not out:
            return None
        first = out.split()[0]
        return int(first) if first.isdigit() else None

    def read_fast_rss_and_avail(self, pid: Optional[int] = None) -> Dict[str, Any]:
        """Lightweight O(1) sampler (never walks PTEs / never touches smaps_rollup or su during decode)."""
        if pid is None:
            pid = self.app_pid()
        if pid is None:
            return {"alive": False, "pid": None, "rss_mb": None, "mem_avail_mb": self.memavailable_mb()}
        out = self.adb(
            "shell",
            f"grep -E '^VmRSS:' /proc/{pid}/status 2>/dev/null; grep '^MemAvailable:' /proc/meminfo 2>/dev/null",
            check=False,
            timeout=15,
        )
        m_rss = re.search(r"VmRSS:\s+(\d+)\s+kB", out)
        m_av = re.search(r"MemAvailable:\s+(\d+)\s+kB", out)
        return {
            "alive": True,
            "pid": pid,
            "rss_mb": round(int(m_rss.group(1)) / 1024.0, 2) if m_rss else None,
            "mem_avail_mb": int(m_av.group(1)) // 1024 if m_av else -1,
        }

    def read_proc_pss_and_io(self, pid: Optional[int] = None) -> Dict[str, Any]:
        """Exact Total PSS (via dumpsys meminfo) + /proc/<pid>/io read_bytes (call at checkpoints only)."""
        if pid is None:
            pid = self.app_pid()
        if pid is None:
            return {"alive": False, "pid": None, "pss_mb": None, "rss_mb": None, "read_bytes": None, "rchar": None}
        # Exact Total PSS via dumpsys meminfo (avoids smaps_rollup mmap_lock stalls on 12 GiB rpcmem maps)
        dm = self.adb("shell", f"dumpsys meminfo {PKG} | grep -E 'TOTAL PSS:|TOTAL:'", check=False, timeout=25)
        m_pss = re.search(r"TOTAL PSS:\s+(\d+)", dm)
        if not m_pss:
            m_pss = re.search(r"TOTAL:\s+(\d+)", dm)
        pss_mb = round(int(m_pss.group(1)) / 1024.0, 2) if m_pss else None

        io_cmd = f"grep -E '^VmRSS:' /proc/{pid}/status 2>/dev/null; cat /proc/{pid}/io 2>/dev/null | grep -E '^(rchar|read_bytes):'"
        if self.transport == "su":
            out = self.su(io_cmd, check=False, timeout=15)
        else:
            out = self.adb("shell", f"run-as {PKG} sh -c {shlex.quote(io_cmd)}", check=False, timeout=15)
        m_rss = re.search(r"^VmRSS:\s+(\d+)\s+kB", out, re.MULTILINE)
        m_rb = re.search(r"^read_bytes:\s+(\d+)", out, re.MULTILINE)
        m_rc = re.search(r"^rchar:\s+(\d+)", out, re.MULTILINE)
        return {
            "alive": True,
            "pid": pid,
            "pss_mb": pss_mb,
            "rss_mb": round(int(m_rss.group(1)) / 1024.0, 2) if m_rss else None,
            "read_bytes": int(m_rb.group(1)) if m_rb else None,
            "rchar": int(m_rc.group(1)) if m_rc else None,
        }

    def read_app_file(self, rel_path: str) -> str:
        if self.transport == "su":
            full = f"/data/user/0/{PKG}/{rel_path}"
            return self.su(f"cat {shlex.quote(full)} 2>/dev/null || true", check=False)
        return self.adb("shell", f"run-as {PKG} sh -c {shlex.quote(f'cat {shlex.quote(rel_path)} 2>/dev/null || true')}", check=False)

    def write_app_file(self, rel_path: str, content: str) -> None:
        if self.transport == "su":
            full = f"/data/user/0/{PKG}/{rel_path}"
            parent = os.path.dirname(full)
            self.adb("shell", f"cat > {TMP_PUSH_PATH}", stdin_text=content, timeout=120)
            self.su(
                f"UG=$(stat -c %u:%g /data/user/0/{PKG}); "
                f"mkdir -p {shlex.quote(parent)} && "
                f"chown \"$UG\" {shlex.quote(parent)} && "
                f"cp {TMP_PUSH_PATH} {shlex.quote(full)} && "
                f"chown \"$UG\" {shlex.quote(full)} && "
                f"chmod 660 {shlex.quote(full)} && "
                f"rm -f {TMP_PUSH_PATH}"
            )
        else:
            parent = os.path.dirname(rel_path)
            mkdir_part = f"mkdir -p {shlex.quote(parent)} && " if parent else ""
            self.adb("shell", f"run-as {PKG} sh -c {shlex.quote(f'{mkdir_part}cat > {shlex.quote(rel_path)}')}", stdin_text=content, timeout=120)

    def remove_app_files(self, *rel_paths: str) -> None:
        if not rel_paths:
            return
        if self.transport == "su":
            quoted = " ".join(shlex.quote(f"/data/user/0/{PKG}/{p}") for p in rel_paths)
            self.su(f"rm -f {quoted}", check=False)
        else:
            quoted = " ".join(shlex.quote(p) for p in rel_paths)
            self.adb("shell", f"run-as {PKG} rm -f {quoted}", check=False)

    def line_count(self, rel_path: str) -> int:
        if self.transport == "su":
            out = self.su(f"wc -l {shlex.quote(f'/data/user/0/{PKG}/{rel_path}')} 2>/dev/null || echo 0", check=False)
        else:
            out = self.adb("shell", f"run-as {PKG} wc -l {shlex.quote(rel_path)} 2>/dev/null || echo 0", check=False)
        tok = (out.strip() or "0").split()[0]
        return int(tok) if tok.isdigit() else 0

    def tail_lines(self, rel_path: str, n: int = 1) -> List[str]:
        if self.transport == "su":
            out = self.su(f"tail -n {n} {shlex.quote(f'/data/user/0/{PKG}/{rel_path}')} 2>/dev/null || true", check=False)
        else:
            out = self.adb("shell", f"run-as {PKG} tail -n {n} {shlex.quote(rel_path)} 2>/dev/null || true", check=False)
        return [ln for ln in out.splitlines() if ln.strip()]

    def setprop(self, name: str, value: str) -> None:
        if self.transport == "su":
            self.su(f"setprop {shlex.quote(name)} {shlex.quote(value)}", check=False)
        else:
            self.adb("shell", f"setprop {shlex.quote(name)} {shlex.quote(value)}", check=False)

    def reset_pressure_props(self) -> None:
        for prop in PRESSURE_PROPS:
            self.setprop(prop, "")

    def send_trim(self, level: str) -> None:
        self.adb("shell", f"am send-trim-memory {PKG} {level}", check=False, timeout=15)

    def drop_caches(self) -> bool:
        if self.transport == "su":
            self.su("sync && echo 3 > /proc/sys/vm/drop_caches", check=False, timeout=30)
            return True
        return False

    def dump_ui_root(self) -> Optional[ET.Element]:
        self.adb("shell", f"uiautomator dump {UI_DUMP_PATH}", check=False, timeout=15)
        xml_text = self.adb("shell", f"cat {UI_DUMP_PATH} 2>/dev/null || true", check=False, timeout=10)
        if not xml_text.strip().startswith("<?xml"):
            return None
        try:
            return ET.fromstring(xml_text)
        except ET.ParseError:
            return None

    def find_ui_center(
        self,
        *,
        resource_id: Optional[str] = None,
        text_any: Optional[Sequence[str]] = None,
        attempts: int = 30,
        sleep_s: float = 0.5,
    ) -> Optional[Tuple[int, int]]:
        bre = re.compile(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]")
        for _ in range(attempts):
            root = self.dump_ui_root()
            if root is not None:
                for node in root.iter("node"):
                    rid = node.attrib.get("resource-id", "")
                    txt = node.attrib.get("text", "")
                    if resource_id and rid != resource_id:
                        continue
                    if text_any and not any(t in txt for t in text_any):
                        continue
                    m = bre.match(node.attrib.get("bounds", ""))
                    if m:
                        l, t, r, b = map(int, m.groups())
                        return (l + r) // 2, (t + b) // 2
            time.sleep(sleep_s)
        return None

    def wake_and_launch(self) -> None:
        self.adb(
            "shell",
            "svc power stayon usb; input keyevent KEYCODE_WAKEUP; "
            "wm dismiss-keyguard; input swipe 540 2000 540 600 300; input keyevent KEYCODE_HOME",
            check=False,
        )
        time.sleep(0.5)
        self.adb("shell", f"am start -W -f 0x10008000 -n {PKG}/.MainActivity", check=False)
        time.sleep(3.0)

    def tap_prompt_chip(self) -> None:
        # Prefer stable resource-id (locale- and copy-independent across v0.5.7+),
        # with fallback to legacy chip text matching.
        pos = self.find_ui_center(resource_id=f"{PKG}:id/btn_suggestion_1", attempts=25, sleep_s=0.5)
        if not pos:
            pos = self.find_ui_center(text_any=("消费短信", "斐波那契", "Fibonacci"), attempts=15, sleep_s=0.5)
        if not pos:
            raise RuntimeError("Could not find prompt chip (btn_suggestion_1 / 消费短信 / 斐波那契 / Fibonacci)")
        self.adb("shell", f"input tap {pos[0]} {pos[1]}")

    def send_followup_ui(self, placeholder_text: str = "continue") -> None:
        et_pos = self.find_ui_center(resource_id=f"{PKG}:id/et_input", attempts=10, sleep_s=0.5)
        if not et_pos:
            # Dismiss any transient keyboard/overlay and refocus MainActivity before retrying
            self.adb("shell", f"input keyevent KEYCODE_WAKEUP; am start -n {PKG}/.MainActivity", check=False)
            time.sleep(1.0)
            et_pos = self.find_ui_center(resource_id=f"{PKG}:id/et_input", attempts=15, sleep_s=0.5)
        if not et_pos:
            raise RuntimeError("Could not find et_input for follow-up turn")
        self.adb("shell", f"input tap {et_pos[0]} {et_pos[1]}")
        time.sleep(0.3)
        self.adb("shell", f"input text {shlex.quote(placeholder_text)}")
        time.sleep(0.3)
        btn_pos = self.find_ui_center(resource_id=f"{PKG}:id/btn_send", attempts=12, sleep_s=0.4)
        if not btn_pos:
            raise RuntimeError("Could not find btn_send for follow-up turn")
        self.adb("shell", f"input tap {btn_pos[0]} {btn_pos[1]}")

    def ensure_coex_assets(self, build_dir: Path) -> None:
        replayer_local = build_dir / "app_workload_replayer_arm64"
        if not replayer_local.is_file():
            raise FileNotFoundError(
                f"Missing {replayer_local}; compile bench/coexistence/app_workload_replayer.cpp first."
            )
        self.adb("shell", f"mkdir -p {REMOTE_BENCH_DIR}/templates")
        self.adb("push", str(replayer_local), f"{REMOTE_BENCH_DIR}/app_workload_replayer")
        self.adb("shell", f"chmod +x {REMOTE_BENCH_DIR}/app_workload_replayer")
        for csv_name in ("01_browser_burst.csv", "04_heavy_3d_game.csv"):
            self.adb("push", str(TEMPLATES_DIR / csv_name), f"{REMOTE_BENCH_DIR}/templates/{csv_name}")
        # Create temporary 256 MiB non-sparse read file for O_DIRECT UFS contention (never touches models)
        self.adb(
            "shell",
            f"if [ ! -f {COEX_UFS_SCRATCH} ]; then dd if=/dev/urandom of={COEX_UFS_SCRATCH} bs=1048576 count=256 >/dev/null 2>&1; fi",
            timeout=120,
        )

    def cleanup_coex_assets(self) -> None:
        self.adb("shell", f"rm -rf {REMOTE_BENCH_DIR}", check=False, timeout=30)

    def start_coex_replayer(self, trace_name: str, duration_s: int = 20, mem_scale: float = 1.0) -> subprocess.Popen:
        cmd = (
            f"{REMOTE_BENCH_DIR}/app_workload_replayer "
            f"--trace {REMOTE_BENCH_DIR}/templates/{trace_name}.csv "
            f"--ufs-file {COEX_UFS_SCRATCH} --duration-s {duration_s} --carry-quota 1 "
            f"--frame-calib-ms 300 --mem-scale {mem_scale}"
        )
        return self.popen_shell(cmd)


class BackgroundSampler:
    """Lightweight O(1) background sampler (VmRSS + MemAvailable every `interval_s`, zero smaps_rollup/su)."""

    def __init__(self, dev: DeviceHarness, interval_s: float = 3.0) -> None:
        self.dev = dev
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.samples: List[Dict[str, Any]] = []
        self._t0 = 0.0

    def start(self) -> None:
        self._t0 = time.monotonic()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> List[Dict[str, Any]]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        return self.samples

    def _loop(self) -> None:
        while not self._stop.is_set():
            st = self.dev.read_fast_rss_and_avail()
            st["t_s"] = round(time.monotonic() - self._t0, 2)
            self.samples.append(st)
            self._stop.wait(self.interval_s)


class LogcatStreamer:
    """Streams `adb logcat -v time` continuously to avoid ring-buffer loss and detect events immediately."""

    def __init__(self, dev: DeviceHarness) -> None:
        self.dev = dev
        self._proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._lines: List[str] = []
        self._lock = threading.Lock()
        self.first_token_event = threading.Event()
        self.first_token_ms: Optional[int] = None

    def start(self) -> None:
        self.first_token_event.clear()
        self.first_token_ms = None
        since = self.dev.adb("shell", "date +%s.%N").strip()
        if not re.fullmatch(r"[0-9]+[.][0-9]{1,9}", since):
            raise RuntimeError("Missing device timestamp for logcat")
        self._proc = subprocess.Popen(
            [*self.dev._base_adb(), "logcat", "-T", since, "-v", "time"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            errors="replace",
        )
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            with self._lock:
                self._lines.append(line)
            if not self.first_token_event.is_set() and "first_token_ms=" in line:
                m = re.search(r"first_token_ms=(\d+)", line)
                if m:
                    self.first_token_ms = int(m.group(1))
                self.first_token_event.set()

    def mark(self) -> int:
        with self._lock:
            return len(self._lines)

    def since(self, mark: int, pid: Optional[int], end: Optional[int] = None) -> str:
        # logcat -v time prints the originating process as Tag(  PID):
        if not pid:
            return ""
        origin = re.compile(rf"[(]\s*{pid}[)]:")
        with self._lock:
            return "".join(line for line in self._lines[mark:end] if origin.search(line))

    def stop(self) -> str:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        with self._lock:
            return "".join(self._lines)


def wait_for_first_token_or_done(
    dev: DeviceHarness,
    bench_rel: str,
    prev_lines: int,
    timeout_s: float = 240.0,
    logcat_streamer: Optional[LogcatStreamer] = None,
    runtime_log_rel: Optional[str] = None,
) -> Tuple[bool, Optional[int]]:
    """Wait until first_token_ms appears (or checkpoint/n_decoded in runtime.log) or benchmark finishes."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if logcat_streamer is not None and logcat_streamer.first_token_event.is_set():
            return True, logcat_streamer.first_token_ms
        if dev.line_count(bench_rel) > prev_lines:
            return False, None
        if runtime_log_rel and (time.monotonic() - t0) > 10.0:
            tail = "\n".join(dev.tail_lines(runtime_log_rel, 4))
            if "send_error:" in tail:
                raise RuntimeError(f"Runtime returned server error during prefill:\n{tail}")
            if "n_decoded =" in tail or "created context checkpoint" in tail:
                return True, int((time.monotonic() - t0) * 1000)
        time.sleep(0.5)
    return False, None


def wait_for_benchmark_record(
    dev: DeviceHarness,
    bench_rel: str,
    prev_lines: int,
    timeout_s: float = 300.0,
    runtime_log_rel: Optional[str] = None,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    last_log_t = 0.0
    while time.monotonic() - t0 < timeout_s:
        if dev.line_count(bench_rel) > prev_lines:
            lines = dev.tail_lines(bench_rel, 1)
            if lines:
                return json.loads(lines[-1])
        elapsed = time.monotonic() - t0
        if runtime_log_rel and elapsed > 3.0:
            tail_lines = dev.tail_lines(runtime_log_rel, 4)
            tail = "\n".join(tail_lines)
            if "send_error:" in tail:
                raise RuntimeError(f"Runtime returned server error before completion:\n{tail}")
            if elapsed - last_log_t >= 20.0:
                last_log_t = elapsed
                last_ln = tail_lines[-1] if tail_lines else "(empty)"
                print(f"[kv-bench] waiting ({elapsed:.0f}s, pid={dev.app_pid()}): {last_ln}", file=sys.stderr, flush=True)
        time.sleep(1.0)
    raise TimeoutError(f"Timed out after {timeout_s}s waiting for benchmark.jsonl entry")


def summarize_pss_series(samples: Sequence[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    pss_vals = [float(s["pss_mb"]) for s in samples if s.get("pss_mb") is not None]
    avail_vals = [int(s["mem_avail_mb"]) for s in samples if s.get("mem_avail_mb") is not None and s["mem_avail_mb"] >= 0]
    if not pss_vals:
        return {"pre_mb": None, "during_mean_mb": None, "peak_mb": None, "min_mb": None, "post_mb": None, "min_mem_avail_mb": min(avail_vals) if avail_vals else None}
    return {
        "pre_mb": round(pss_vals[0], 2),
        "during_mean_mb": round(statistics.mean(pss_vals), 2),
        "peak_mb": round(max(pss_vals), 2),
        "min_mb": round(min(pss_vals), 2),
        "post_mb": round(pss_vals[-1], 2),
        "min_mem_avail_mb": min(avail_vals) if avail_vals else None,
    }


def run_single_turn_app(
    dev: DeviceHarness,
    *,
    model_id: str,
    context_size: int,
    budget_mb: int,
    prompt_text: str,
    max_tokens: int,
    label: str,
    kv_type: str = "q8_0",
    cold: bool = False,
    on_active_decode: Optional[Any] = None,
    timeout_s: float = 300.0,
    temp_limit: float = 43.0,
) -> Dict[str, Any]:
    """Run one clean single-turn Android app execution, capturing full telemetry + PSS + I/O + SHA-256."""
    mdir = f"files/models/{model_id}/models"
    bench_rel = f"{mdir}/benchmark.jsonl"
    prompt_rel = f"{mdir}/prompt_kv_first_s.txt"
    runtime_rel = f"{mdir}/runtime.json"

    runtime_cfg = build_bench_runtime_cfg(
        prompt_file="prompt_kv_first_s.txt",
        max_tokens=max_tokens,
        label=label,
        kv_type=kv_type,
    )
    prefs_xml = build_model_prefs_xml(model_id=model_id, budget_mb=budget_mb, context_size=context_size)

    t_before = dev.wait_cool(temp_limit)
    dev.adb("shell", f"am force-stop {PKG}", check=False)
    if cold:
        dev.drop_caches()

    log_stream: Optional[LogcatStreamer] = None
    sampler: Optional[BackgroundSampler] = None
    samples: List[Dict[str, Any]] = []
    pid_before: Optional[int] = None
    pid_after: Optional[int] = None
    io_start: Dict[str, Any] = {}
    io_end: Dict[str, Any] = {}
    log_text = ""
    hook_meta: Dict[str, Any] = {}
    mid_pss_mb: Optional[float] = None
    try:
        dev.write_app_file("shared_prefs/model_prefs.xml", prefs_xml)
        dev.write_app_file(prompt_rel, prompt_text + "\n")
        dev.write_app_file(runtime_rel, json.dumps(runtime_cfg, ensure_ascii=False))

        prev_lines = dev.line_count(bench_rel)
        log_stream = LogcatStreamer(dev)
        log_stream.start()
        dev.wake_and_launch()
        dev.tap_prompt_chip()

        # Wait briefly for process to exist, record initial PID and I/O baseline
        time.sleep(1.5)
        pid_before = dev.app_pid()
        io_start = dev.read_proc_pss_and_io(pid_before)

        sampler = BackgroundSampler(dev, interval_s=3.0)
        sampler.start()
        if on_active_decode is not None:
            saw_ft, ft_ms = wait_for_first_token_or_done(
                dev, bench_rel, prev_lines, timeout_s=timeout_s * 0.75,
                logcat_streamer=log_stream, runtime_log_rel=f"{mdir}/runtime.log",
            )
            hook_meta["first_token_detected"] = saw_ft
            hook_meta["first_token_ms_hook"] = ft_ms
            if saw_ft:
                hook_res = on_active_decode(dev, pid_before)
                if isinstance(hook_res, dict):
                    hook_meta.update(hook_res)
                # Take one clean mid-pressure exact PSS checkpoint via dumpsys meminfo
                time.sleep(2.5)
                mid_pss_mb = dev.read_proc_pss_and_io(pid_before).get("pss_mb")
        record = wait_for_benchmark_record(
            dev, bench_rel, prev_lines, timeout_s=timeout_s, runtime_log_rel=f"{mdir}/runtime.log"
        )
    finally:
        if sampler is not None:
            samples = sampler.stop()
        if pid_before is not None:
            io_end = dev.read_proc_pss_and_io(pid_before)
        pid_after = dev.app_pid()
        if log_stream is not None:
            log_text = log_stream.stop()
        rt_log_text = dev.read_app_file(f"{mdir}/runtime.log")
        if rt_log_text:
            log_text = log_text + "\n" + rt_log_text
        dev.reset_pressure_props()
        dev.adb("shell", f"am force-stop {PKG}", check=False)
        dev.remove_app_files(runtime_rel, prompt_rel)

    timings = record.get("timings", {})
    response = record.get("response", "")
    parsed = parse_telemetry_from_logs(log_text, timings)
    pss_checkpoints = [p for p in (io_start.get("pss_mb"), mid_pss_mb, io_end.get("pss_mb")) if p is not None]
    pss_sum = summarize_pss_series(samples)
    if pss_checkpoints:
        pss_sum["pre_mb"] = pss_checkpoints[0]
        pss_sum["during_mean_mb"] = round(statistics.mean(pss_checkpoints), 2)
        pss_sum["peak_mb"] = round(max(pss_checkpoints), 2)
        pss_sum["min_mb"] = round(min(pss_checkpoints), 2)
        pss_sum["post_mb"] = pss_checkpoints[-1]
    rss_vals = [float(s["rss_mb"]) for s in samples if s.get("rss_mb") is not None]
    if rss_vals:
        pss_sum["rss_peak_mb"] = round(max(rss_vals), 2)

    ufs_read_delta = None
    if io_start.get("read_bytes") is not None and io_end.get("read_bytes") is not None:
        if io_end["read_bytes"] >= io_start["read_bytes"]:
            ufs_read_delta = io_end["read_bytes"] - io_start["read_bytes"]

    kv_math = qwen4_analytical_kv_mib(context_size, kv_type)
    kv_res_mib = (
        parsed["kv_telemetry"]["kv_resident_mib_log"]
        if parsed["kv_telemetry"]["kv_resident_mib_log"] is not None
        else (parsed["kv_telemetry"]["llama_kv_alloc_mib"] or kv_math["total_kv_and_idx_mib"])
    )

    return {
        "label": label,
        "context_size": context_size,
        "kv_type": kv_type,
        "temp_before_c": round(t_before, 1),
        "temp_after_c": round(dev.battery_temp_c(), 1),
        "pid_before": pid_before,
        "pid_after": pid_after,
        "pid_unchanged": pid_before is not None and pid_before == pid_after,
        "lmkd_kills": len(parsed["lmkd_kill_lines"]),
        "prompt_n": timings.get("prompt_n", 0),
        "prompt_tps": round(float(timings.get("prompt_per_second", 0.0)), 2),
        "predicted_n": timings.get("predicted_n", 0),
        "decode_tps": round(float(timings.get("predicted_per_second", 0.0)), 2),
        "ttft_ms": record.get("ttft_ms"),
        "wall_ms": record.get("wall_ms"),
        "draft_n_accepted": timings.get("draft_n_accepted", 0),
        "draft_n": timings.get("draft_n", 0),
        "response_sha256": sha256_text(response),
        "response_chars": len(response),
        "pss_mb": pss_sum,
        "kv_resident_ram_mb": kv_res_mib,
        "kv_analytical_mb": kv_math,
        "moe_slots": parsed["moe_slots"],
        "itl_ms": parsed["itl_ms"],
        "kv_telemetry": parsed["kv_telemetry"],
        "ufs_read_bytes": ufs_read_delta,
        "moe_ssd_readall_mib_sum": parsed["moe_ssd_readall_mib_sum"],
        "hook_meta": hook_meta,
    }


def run_scenario_1(dev: DeviceHarness, args: argparse.Namespace) -> Dict[str, Any]:
    """Scenario 1: 16K Active Decode + Moderate Pressure (RUNNING_MODERATE + 01_browser_burst)."""
    print("\n=== [Scenario 1] 16K Active Decode + Moderate Pressure ===", file=sys.stderr, flush=True)
    prompt = build_long_prompt(args.s1_prompt_tokens, "S1_16K_MODERATE")

    # 1A. Clean pre-pressure reference (establishes pre-pressure Decode tok/s, ITL, and Golden SHA-256)
    ref = run_single_turn_app(
        dev,
        model_id=args.model,
        context_size=args.s1_ctx,
        budget_mb=args.budget,
        prompt_text=prompt,
        max_tokens=args.s1_max_tokens,
        label=f"{args.arm}_s1_16k_ref",
        kv_type=args.kv_type,
        cold=False,
        timeout_s=args.timeout,
        temp_limit=args.temp_limit,
    )

    # 1B. Moderate pressure during active decode: 01_browser_burst + RUNNING_MODERATE + calibrated watermark
    replayer_holder: Dict[str, Any] = {}

    def inject_moderate(d: DeviceHarness, _pid: Optional[int]) -> Dict[str, Any]:
        avail_before = d.memavailable_mb()
        proc = d.start_coex_replayer("01_browser_burst", duration_s=15, mem_scale=1.0)
        replayer_holder["proc"] = proc
        cal_low = None
        if args.calibrate_watermarks and avail_before > 0:
            # Moderate deficit: ~400 MiB above current available RAM to exercise moderate pressure path
            cal_low = max(1200, avail_before + 300)
            d.setprop("debug.mobiinfer.pressure_low_mb", str(cal_low))
            d.setprop("debug.mobiinfer.pressure_high_mb", str(cal_low + 800))
            d.setprop("debug.mobiinfer.pressure_need_mb", "400")
            d.setprop("debug.mobiinfer.pressure_cooldown_ms", "200")
        d.send_trim("RUNNING_MODERATE")
        time.sleep(2.0)
        # Also send RUNNING_LOW so baseline (which ignores MODERATE) exercises its active trim path
        if args.calibrate_watermarks:
            d.send_trim("RUNNING_LOW")
        return {"avail_before_mb": avail_before, "calibrated_low_mb": cal_low, "trace": "01_browser_burst"}

    try:
        pressured = run_single_turn_app(
            dev,
            model_id=args.model,
            context_size=args.s1_ctx,
            budget_mb=args.budget,
            prompt_text=prompt,
            max_tokens=args.s1_max_tokens,
            label=f"{args.arm}_s1_16k_moderate",
            kv_type=args.kv_type,
            cold=False,
            on_active_decode=inject_moderate,
            timeout_s=args.timeout,
            temp_limit=args.temp_limit,
        )
    finally:
        proc = replayer_holder.get("proc")
        if proc is not None:
            try:
                out, _ = proc.communicate(timeout=25)
                for ln in reversed(out.splitlines()):
                    if '"summary":true' in ln or '"summary": true' in ln:
                        replayer_holder["coex_summary"] = json.loads(ln)
                        break
            except Exception:
                proc.kill()

    lossless = ref["response_sha256"] == pressured["response_sha256"]
    return {
        "scenario": "S1_16K_MODERATE",
        "context_size": args.s1_ctx,
        "kv_type": args.kv_type,
        "pre": ref,
        "during": pressured,
        "coex_replayer": replayer_holder.get("coex_summary"),
        "sha256_check": {
            "ref_sha256": ref["response_sha256"],
            "got_sha256": pressured["response_sha256"],
            "lossless_match": lossless,
        },
        "summary": {
            "total_pss_pre_mb": ref["pss_mb"]["peak_mb"],
            "total_pss_during_peak_mb": pressured["pss_mb"]["peak_mb"],
            "kv_resident_ram_mb": pressured["kv_resident_ram_mb"],
            "moe_slots_pre": pressured["moe_slots"]["pre_slots_eff"],
            "moe_slots_min": pressured["moe_slots"]["min_slots_eff"],
            "decode_tps_pre": ref["decode_tps"],
            "decode_tps_during": pressured["decode_tps"],
            "p50_itl_ms": pressured["itl_ms"]["p50"],
            "p99_itl_ms": pressured["itl_ms"]["p99"],
            "prefetch_io_us": pressured["kv_telemetry"]["prefetch_io_us"],
            "acquire_stall_us": pressured["kv_telemetry"]["acquire_stall_us"],
            "qsa_gather_us": pressured["kv_telemetry"]["qsa_gather_us"],
            "ufs_read_bytes": pressured["ufs_read_bytes"],
            "tier_order": pressured["kv_telemetry"]["tier_order"],
            "lmkd_kills": pressured["lmkd_kills"],
            "lossless_match": lossless,
        },
    }


def run_scenario_2(dev: DeviceHarness, args: argparse.Namespace) -> Dict[str, Any]:
    """Scenario 2: 32K Long Context + Heavy Pressure (RUNNING_CRITICAL + 04_heavy_3d_game)."""
    print("\n=== [Scenario 2] 32K Long Context + Heavy Pressure ===", file=sys.stderr, flush=True)
    prompt = build_long_prompt(args.s2_prompt_tokens, "S2_32K_CRITICAL")

    ref = run_single_turn_app(
        dev,
        model_id=args.model,
        context_size=args.s2_ctx,
        budget_mb=args.budget,
        prompt_text=prompt,
        max_tokens=args.s2_max_tokens,
        label=f"{args.arm}_s2_32k_ref",
        kv_type=args.kv_type,
        cold=False,
        timeout_s=args.timeout,
        temp_limit=args.temp_limit,
    )

    replayer_holder: Dict[str, Any] = {}

    def inject_critical(d: DeviceHarness, _pid: Optional[int]) -> Dict[str, Any]:
        avail_before = d.memavailable_mb()
        proc = d.start_coex_replayer("04_heavy_3d_game", duration_s=15, mem_scale=1.0)
        replayer_holder["proc"] = proc
        cal_low = None
        if args.calibrate_watermarks and avail_before > 0:
            # Heavy pressure: force strong reclamation demand even on 16 GiB RAM devices
            cal_low = max(1800, avail_before + 400)
            d.setprop("debug.mobiinfer.pressure_low_mb", str(cal_low))
            d.setprop("debug.mobiinfer.pressure_high_mb", str(cal_low + 1200))
            d.setprop("debug.mobiinfer.pressure_need_mb", "1200")
            d.setprop("debug.mobiinfer.pressure_cooldown_ms", "150")
        d.send_trim("RUNNING_CRITICAL")
        time.sleep(3.0)
        d.send_trim("RUNNING_CRITICAL")
        return {"avail_before_mb": avail_before, "calibrated_low_mb": cal_low, "trace": "04_heavy_3d_game"}

    try:
        pressured = run_single_turn_app(
            dev,
            model_id=args.model,
            context_size=args.s2_ctx,
            budget_mb=args.budget,
            prompt_text=prompt,
            max_tokens=args.s2_max_tokens,
            label=f"{args.arm}_s2_32k_critical",
            kv_type=args.kv_type,
            cold=False,
            on_active_decode=inject_critical,
            timeout_s=args.timeout,
            temp_limit=args.temp_limit,
        )
    finally:
        proc = replayer_holder.get("proc")
        if proc is not None:
            try:
                out, _ = proc.communicate(timeout=25)
                for ln in reversed(out.splitlines()):
                    if '"summary":true' in ln or '"summary": true' in ln:
                        replayer_holder["coex_summary"] = json.loads(ln)
                        break
            except Exception:
                proc.kill()

    lossless = ref["response_sha256"] == pressured["response_sha256"]
    return {
        "scenario": "S2_32K_CRITICAL",
        "context_size": args.s2_ctx,
        "kv_type": args.kv_type,
        "pre": ref,
        "during": pressured,
        "coex_replayer": replayer_holder.get("coex_summary"),
        "sha256_check": {
            "ref_sha256": ref["response_sha256"],
            "got_sha256": pressured["response_sha256"],
            "lossless_match": lossless,
        },
        "summary": {
            "total_pss_pre_mb": ref["pss_mb"]["peak_mb"],
            "total_pss_during_peak_mb": pressured["pss_mb"]["peak_mb"],
            "kv_resident_ram_mb": pressured["kv_resident_ram_mb"],
            "moe_slots_pre": pressured["moe_slots"]["pre_slots_eff"],
            "moe_slots_min": pressured["moe_slots"]["min_slots_eff"],
            "decode_tps_pre": ref["decode_tps"],
            "decode_tps_during": pressured["decode_tps"],
            "p50_itl_ms": pressured["itl_ms"]["p50"],
            "p99_itl_ms": pressured["itl_ms"]["p99"],
            "prefetch_io_us": pressured["kv_telemetry"]["prefetch_io_us"],
            "acquire_stall_us": pressured["kv_telemetry"]["acquire_stall_us"],
            "qsa_gather_us": pressured["kv_telemetry"]["qsa_gather_us"],
            "ufs_read_bytes": pressured["ufs_read_bytes"],
            "tier_order": pressured["kv_telemetry"]["tier_order"],
            "lmkd_kills": pressured["lmkd_kills"],
            "pid_unchanged": pressured["pid_unchanged"],
            "lossless_match": lossless,
        },
    }


def _idle_offload_restored(background: str, foreground: str) -> bool:
    _, saved, after_save = background.rpartition("Tier 2 idle Flash KV offload succeeded")
    restored = "restored idle Flash KV state"
    return bool(saved) and restored not in after_save and restored in foreground


def _turn_matches(ref: Dict[str, Any], bg: Dict[str, Any], turn: str) -> bool:
    digest = ref[turn]["response_sha256"]
    return (ref[turn]["predicted_n"] > 0 and bg[turn]["predicted_n"] > 0
            and bool(digest) and digest != sha256_text("") and digest == bg[turn]["response_sha256"])


def _run_two_turn_s3(
    dev: DeviceHarness,
    args: argparse.Namespace,
    prompt1: str,
    prompt2: str,
    *,
    do_background_ui_hidden: bool,
    label_prefix: str,
) -> Dict[str, Any]:
    mdir = f"files/models/{args.model}/models"
    bench_rel = f"{mdir}/benchmark.jsonl"
    p1_rel = f"{mdir}/prompt_kv_first_s3_t1.txt"
    p2_rel = f"{mdir}/prompt_kv_first_s3_t2.txt"
    runtime_rel = f"{mdir}/runtime.json"

    runtime_cfg = build_bench_runtime_cfg(
        prompt_files=["prompt_kv_first_s3_t1.txt", "prompt_kv_first_s3_t2.txt"],
        max_tokens=args.s3_max_tokens,
        label=label_prefix,
        kv_type=args.kv_type,
    )
    prefs_xml = build_model_prefs_xml(model_id=args.model, budget_mb=args.budget, context_size=args.s3_ctx)

    t_before = dev.wait_cool(args.temp_limit)
    dev.adb("shell", f"am force-stop {PKG}", check=False)

    log_stream: Optional[LogcatStreamer] = None
    t2_sampler: Optional[BackgroundSampler] = None
    t2_samples: List[Dict[str, Any]] = []
    io_t2_start: Dict[str, Any] = {}
    io_t2_end: Dict[str, Any] = {}
    pid_t1: Optional[int] = None
    pid_t2: Optional[int] = None
    log_text = ""
    try:
        dev.write_app_file("shared_prefs/model_prefs.xml", prefs_xml)
        dev.write_app_file(p1_rel, prompt1 + "\n")
        dev.write_app_file(p2_rel, prompt2 + "\n")
        dev.write_app_file(runtime_rel, json.dumps(runtime_cfg, ensure_ascii=False))

        prev_lines = dev.line_count(bench_rel)
        log_stream = LogcatStreamer(dev)
        log_stream.start()
        dev.wake_and_launch()
        dev.tap_prompt_chip()

        # Turn 1: populate 32K KV + GDN state
        rec1 = wait_for_benchmark_record(
            dev, bench_rel, prev_lines, timeout_s=args.timeout, runtime_log_rel=f"{mdir}/runtime.log"
        )
        pid_t1 = dev.app_pid()
        state_before_bg = dev.read_proc_pss_and_io(pid_t1)

        bg_mark = log_stream.mark()
        resume_mark = bg_mark
        background = ""
        bg_pss_samples: List[float] = []
        pss_after_bg = state_before_bg.get("pss_mb")
        if do_background_ui_hidden:
            dev.adb("shell", "input keyevent KEYCODE_HOME", check=False)
            time.sleep(0.5)
            dev.send_trim("UI_HIDDEN")
            # Returning before the 5 s Android debounce cancels idle eviction.
            for _ in range(15):
                time.sleep(0.8)
                st = dev.read_proc_pss_and_io(pid_t1)
                if st.get("pss_mb") is not None:
                    bg_pss_samples.append(st["pss_mb"])
                if "Tier 2 idle Flash KV offload succeeded" in log_stream.since(bg_mark, pid_t1):
                    break
            if bg_pss_samples:
                pss_after_bg = min(bg_pss_samples)
            resume_mark = log_stream.mark()
            background = log_stream.since(bg_mark, pid_t1, resume_mark)
            # Bring back to foreground
            dev.adb("shell", f"am start -W -n {PKG}/.MainActivity", check=False)
            time.sleep(1.5)

        # Turn 2: continuation prompt after resume
        lines_before_t2 = dev.line_count(bench_rel)
        io_t2_start = dev.read_proc_pss_and_io(pid_t1)
        t2_sampler = BackgroundSampler(dev, interval_s=3.0)
        t2_sampler.start()
        dev.send_followup_ui("go")
        rec2 = wait_for_benchmark_record(
            dev, bench_rel, lines_before_t2, timeout_s=args.timeout, runtime_log_rel=f"{mdir}/runtime.log"
        )
    finally:
        if t2_sampler is not None:
            t2_samples = t2_sampler.stop()
        if pid_t1 is not None:
            io_t2_end = dev.read_proc_pss_and_io(pid_t1)
        pid_t2 = dev.app_pid()
        if log_stream is not None:
            log_text = log_stream.stop()
        rt_log_text = dev.read_app_file(f"{mdir}/runtime.log")
        if rt_log_text:
            log_text = log_text + "\n" + rt_log_text
        dev.reset_pressure_props()
        dev.adb("shell", f"am force-stop {PKG}", check=False)
        dev.remove_app_files(runtime_rel, p1_rel, p2_rel)

    t1_tim = rec1.get("timings", {})
    t2_tim = rec2.get("timings", {})
    foreground = log_stream.since(resume_mark, pid_t1)
    parsed = parse_telemetry_from_logs(log_text, t2_tim)
    idle = parse_telemetry_from_logs(background + foreground)["kv_telemetry"]
    pss_before = state_before_bg.get("pss_mb")
    pss_released = round(pss_before - pss_after_bg, 2) if (pss_before is not None and pss_after_bg is not None) else None
    t2_pss_sum = summarize_pss_series(t2_samples)
    t2_pss_checkpoints = [p for p in (io_t2_start.get("pss_mb"), io_t2_end.get("pss_mb")) if p is not None]
    if t2_pss_checkpoints:
        t2_pss_sum["pre_mb"] = t2_pss_checkpoints[0]
        t2_pss_sum["during_mean_mb"] = round(statistics.mean(t2_pss_checkpoints), 2)
        t2_pss_sum["peak_mb"] = round(max(t2_pss_checkpoints), 2)
        t2_pss_sum["min_mb"] = round(min(t2_pss_checkpoints), 2)
        t2_pss_sum["post_mb"] = t2_pss_checkpoints[-1]
    t2_rss_vals = [float(s["rss_mb"]) for s in t2_samples if s.get("rss_mb") is not None]
    if t2_rss_vals:
        t2_pss_sum["rss_peak_mb"] = round(max(t2_rss_vals), 2)
    ufs_t2 = (
        io_t2_end["read_bytes"] - io_t2_start["read_bytes"]
        if (io_t2_start.get("read_bytes") is not None and io_t2_end.get("read_bytes") is not None and io_t2_end["read_bytes"] >= io_t2_start["read_bytes"])
        else None
    )

    return {
        "label": label_prefix,
        "do_background_ui_hidden": do_background_ui_hidden,
        "temp_before_c": round(t_before, 1),
        "temp_after_c": round(dev.battery_temp_c(), 1),
        "pid_t1": pid_t1,
        "pid_t2": pid_t2,
        "pid_unchanged": pid_t1 is not None and pid_t1 == pid_t2,
        "turn1": {
            "prompt_n": t1_tim.get("prompt_n", 0),
            "predicted_n": t1_tim.get("predicted_n", 0),
            "decode_tps": round(float(t1_tim.get("predicted_per_second", 0.0)), 2),
            "ttft_ms": rec1.get("ttft_ms"),
            "response_sha256": sha256_text(rec1.get("response", "")),
        },
        "background_transition": {
            "offload_restored": _idle_offload_restored(background, foreground),
            "pss_before_bg_mb": pss_before,
            "pss_after_bg_min_mb": pss_after_bg,
            "pss_released_mb": pss_released,
            "offload_save_ms": idle["offload_save_ms"],
            "offload_reload_ms": idle["offload_reload_ms"],
        },
        "turn2": {
            "cache_n": t2_tim.get("cache_n", 0),
            "prompt_n": t2_tim.get("prompt_n", 0),
            "predicted_n": t2_tim.get("predicted_n", 0),
            "decode_tps": round(float(t2_tim.get("predicted_per_second", 0.0)), 2),
            "resume_ttft_ms": rec2.get("ttft_ms"),
            "wall_ms": rec2.get("wall_ms"),
            "response_sha256": sha256_text(rec2.get("response", "")),
            "pss_mb": t2_pss_sum,
            "itl_ms": parsed["itl_ms"],
            "ufs_read_bytes": ufs_t2,
        },
        "moe_slots": parsed["moe_slots"],
        "kv_telemetry": parsed["kv_telemetry"],
        "lmkd_kills": len(parsed["lmkd_kill_lines"]),
    }


def run_scenario_3(dev: DeviceHarness, args: argparse.Namespace) -> Dict[str, Any]:
    """Scenario 3: 32K Background Cold Offload (UI_HIDDEN) + Foreground Restore (Path-A)."""
    print("\n=== [Scenario 3] 32K Background Cold Offload + Foreground Restore ===", file=sys.stderr, flush=True)
    n_sections = max(4, int(round(max(args.s3_prompt_tokens - 350, 700) / TOKENS_PER_SECTION)))
    prompt1 = build_long_prompt(args.s3_prompt_tokens, "S3_32K_BG_OFFLOAD")
    prompt2 = build_followup_prompt(n_sections)

    ref = _run_two_turn_s3(
        dev, args, prompt1, prompt2,
        do_background_ui_hidden=False,
        label_prefix=f"{args.arm}_s3_32k_fg_ref",
    )
    bg = _run_two_turn_s3(
        dev, args, prompt1, prompt2,
        do_background_ui_hidden=True,
        label_prefix=f"{args.arm}_s3_32k_bg_restore",
    )
    first = _turn_matches(ref, bg, "turn1")
    second = _turn_matches(ref, bg, "turn2")
    restored = bg["background_transition"]["offload_restored"]
    lossless = first and second and restored and ref["pid_unchanged"] and bg["pid_unchanged"]
    return {
        "scenario": "S3_32K_BG_OFFLOAD",
        "context_size": args.s3_ctx,
        "kv_type": args.kv_type,
        "ref_fg": ref,
        "bg_restore": bg,
        "sha256_check": {
            "ref_sha256": ref["turn2"]["response_sha256"],
            "got_sha256": bg["turn2"]["response_sha256"],
            "lossless_match": lossless,
        },
        "summary": {
            "turn1_match": first,
            "turn2_match": second,
            "offload_restored": restored,
            "pss_before_bg_mb": bg["background_transition"]["pss_before_bg_mb"],
            "pss_after_bg_mb": bg["background_transition"]["pss_after_bg_min_mb"],
            "pss_released_mb": bg["background_transition"]["pss_released_mb"],
            "offload_save_ms": bg["background_transition"]["offload_save_ms"],
            "offload_reload_ms": bg["background_transition"]["offload_reload_ms"],
            "ref_turn2_ttft_ms": ref["turn2"]["resume_ttft_ms"],
            "resume_ttft_ms": bg["turn2"]["resume_ttft_ms"],
            "decode_tps_after_resume": bg["turn2"]["decode_tps"],
            "p50_itl_ms": bg["turn2"]["itl_ms"]["p50"],
            "p99_itl_ms": bg["turn2"]["itl_ms"]["p99"],
            "ufs_read_bytes_turn2": bg["turn2"]["ufs_read_bytes"],
            "lossless_match": lossless,
        },
    }


def run_scenario_4(dev: DeviceHarness, args: argparse.Namespace) -> Dict[str, Any]:
    """Scenario 4: 10-Round NORMAL <-> CRITICAL Oscillation Stress & Reverse Recovery."""
    print("\n=== [Scenario 4] 10-Round NORMAL <-> CRITICAL Oscillation Stress ===", file=sys.stderr, flush=True)
    mdir = f"files/models/{args.model}/models"
    bench_rel = f"{mdir}/benchmark.jsonl"
    p_init_rel = f"{mdir}/prompt_kv_first_s4_init.txt"
    p_probe_rel = f"{mdir}/prompt_kv_first_s4_probe.txt"
    runtime_rel = f"{mdir}/runtime.json"

    prompt_init = build_long_prompt(args.s4_prompt_tokens, "S4_OSC_10X")
    prompt_probe = (
        "Provide 3 concise bullet points summarizing how MoE chunk paging and KV offload "
        "recover after memory pressure clears."
    )

    # 5 turns inside one persistent app session:
    #   Turn 0: pre-oscillation NORMAL baseline
    #   Turn 1: Round 1 CRITICAL probe
    #   Turn 2: Round 5 CRITICAL probe
    #   Turn 3: Round 10 CRITICAL probe
    #   Turn 4: Post-oscillation NORMAL recovery verification
    runtime_cfg = build_bench_runtime_cfg(
        prompt_files=[
            "prompt_kv_first_s4_init.txt",
            "prompt_kv_first_s4_probe.txt",
            "prompt_kv_first_s4_probe.txt",
            "prompt_kv_first_s4_probe.txt",
            "prompt_kv_first_s4_probe.txt",
        ],
        max_tokens=args.s4_max_tokens,
        label=f"{args.arm}_s4_osc_10x",
        kv_type=args.kv_type,
    )
    prefs_xml = build_model_prefs_xml(model_id=args.model, budget_mb=args.budget, context_size=args.s4_ctx)

    t_before = dev.wait_cool(args.temp_limit)
    dev.adb("shell", f"am force-stop {PKG}", check=False)

    log_stream: Optional[LogcatStreamer] = None
    rounds: List[Dict[str, Any]] = []
    probe_records: Dict[str, Dict[str, Any]] = {}
    crashes = 0
    pid_init: Optional[int] = None
    pid_final: Optional[int] = None
    log_text = ""
    try:
        dev.write_app_file("shared_prefs/model_prefs.xml", prefs_xml)
        dev.write_app_file(p_init_rel, prompt_init + "\n")
        dev.write_app_file(p_probe_rel, prompt_probe + "\n")
        dev.write_app_file(runtime_rel, json.dumps(runtime_cfg, ensure_ascii=False))

        prev_lines = dev.line_count(bench_rel)
        log_stream = LogcatStreamer(dev)
        log_stream.start()
        dev.wake_and_launch()
        dev.tap_prompt_chip()

        # Turn 0: Pre-oscillation NORMAL baseline
        rec_pre = wait_for_benchmark_record(
            dev, bench_rel, prev_lines, timeout_s=args.timeout, runtime_log_rel=f"{mdir}/runtime.log"
        )
        pid_init = dev.app_pid()
        pre_state = dev.read_proc_pss_and_io(pid_init)
        avail_norm = dev.memavailable_mb()
        crit_low = max(2000, avail_norm + 600) if avail_norm > 0 else 8000

        # 10 rounds of CRITICAL <-> NORMAL oscillation
        for rnd in range(1, args.s4_rounds + 1):
            # --- CRITICAL phase ---
            dev.setprop("debug.mobiinfer.pressure_low_mb", str(crit_low))
            dev.setprop("debug.mobiinfer.pressure_high_mb", str(crit_low + 1200))
            dev.setprop("debug.mobiinfer.pressure_need_mb", "800")
            dev.setprop("debug.mobiinfer.pressure_cooldown_ms", "150")
            dev.send_trim("RUNNING_CRITICAL")
            time.sleep(1.5)

            crit_probe_tps = None
            if rnd in (1, 5, args.s4_rounds):
                ln0 = dev.line_count(bench_rel)
                dev.send_followup_ui("go")
                rec_c = wait_for_benchmark_record(
                    dev, bench_rel, ln0, timeout_s=args.timeout, runtime_log_rel=f"{mdir}/runtime.log"
                )
                crit_probe_tps = round(float(rec_c.get("timings", {}).get("predicted_per_second", 0.0)), 2)
                probe_records[f"round_{rnd}_crit"] = {
                    "decode_tps": crit_probe_tps,
                    "ttft_ms": rec_c.get("ttft_ms"),
                    "predicted_n": rec_c.get("timings", {}).get("predicted_n", 0),
                    "response_sha256": sha256_text(rec_c.get("response", "")),
                }

            st_crit = dev.read_proc_pss_and_io(pid_init)
            pid_mid = dev.app_pid()
            if pid_mid != pid_init:
                crashes += 1

            # --- NORMAL recovery phase ---
            # Restore low watermarks and actively drive multi-step idle pressure recovery
            # (step 1 arms sustained-high cooldown, step 2 regrows MoE slots, step 3 restores Flash KV).
            dev.setprop("debug.mobiinfer.pressure_low_mb", "350")
            dev.setprop("debug.mobiinfer.pressure_high_mb", "480")
            dev.setprop("debug.mobiinfer.pressure_need_mb", "70")
            dev.setprop("debug.mobiinfer.pressure_cooldown_ms", "150")
            dev.adb("shell", "input keyevent KEYCODE_WAKEUP", check=False)
            for _ in range(3):
                dev.send_trim("RUNNING_LOW")
                time.sleep(0.6)
            st_norm = dev.read_proc_pss_and_io(pid_init)
            pid_after_r = dev.app_pid()
            if pid_after_r != pid_init:
                crashes += 1

            rounds.append(
                {
                    "round": rnd,
                    "pss_crit_mb": st_crit.get("pss_mb"),
                    "pss_norm_mb": st_norm.get("pss_mb"),
                    "crit_probe_tps": crit_probe_tps,
                    "pid_alive": pid_after_r == pid_init,
                }
            )

        # Final post-oscillation NORMAL recovery verification turn
        dev.reset_pressure_props()
        for _ in range(2):
            dev.send_trim("RUNNING_LOW")
            time.sleep(0.6)
        ln_post = dev.line_count(bench_rel)
        io_post0 = dev.read_proc_pss_and_io(pid_init)
        dev.send_followup_ui("go")
        rec_post = wait_for_benchmark_record(
            dev, bench_rel, ln_post, timeout_s=args.timeout, runtime_log_rel=f"{mdir}/runtime.log"
        )
        io_post1 = dev.read_proc_pss_and_io(pid_init)
    finally:
        pid_final = dev.app_pid()
        if log_stream is not None:
            log_text = log_stream.stop()
        rt_log_text = dev.read_app_file(f"{mdir}/runtime.log")
        if rt_log_text:
            log_text = log_text + "\n" + rt_log_text
        dev.reset_pressure_props()
        dev.adb("shell", f"am force-stop {PKG}", check=False)
        dev.remove_app_files(runtime_rel, p_init_rel, p_probe_rel)

    pre_tim = rec_pre.get("timings", {})
    post_tim = rec_post.get("timings", {})
    parsed = parse_telemetry_from_logs(log_text, post_tim)
    pre_tps = round(float(pre_tim.get("predicted_per_second", 0.0)), 2)
    post_tps = round(float(post_tim.get("predicted_per_second", 0.0)), 2)

    norm_pss_list = [r["pss_norm_mb"] for r in rounds if r.get("pss_norm_mb") is not None]
    crit_pss_list = [r["pss_crit_mb"] for r in rounds if r.get("pss_crit_mb") is not None]
    pss_leak_mb = round(norm_pss_list[-1] - norm_pss_list[0], 2) if len(norm_pss_list) >= 2 else None
    speed_recovery_pct = round(100.0 * post_tps / pre_tps, 1) if pre_tps > 0 else None

    return {
        "scenario": "S4_OSCILLATION_10X",
        "context_size": args.s4_ctx,
        "kv_type": args.kv_type,
        "rounds_count": args.s4_rounds,
        "temp_before_c": round(t_before, 1),
        "temp_after_c": round(dev.battery_temp_c(), 1),
        "pid_init": pid_init,
        "pid_final": pid_final,
        "pid_unchanged": pid_init is not None and pid_init == pid_final,
        "crashes": crashes,
        "pre_turn": {
            "prompt_n": pre_tim.get("prompt_n", 0),
            "predicted_n": pre_tim.get("predicted_n", 0),
            "decode_tps": pre_tps,
            "pss_mb": pre_state.get("pss_mb"),
            "response_sha256": sha256_text(rec_pre.get("response", "")),
        },
        "rounds": rounds,
        "probes": probe_records,
        "post_turn": {
            "prompt_n": post_tim.get("prompt_n", 0),
            "predicted_n": post_tim.get("predicted_n", 0),
            "decode_tps": post_tps,
            "ttft_ms": rec_post.get("ttft_ms"),
            "pss_mb": io_post1.get("pss_mb"),
            "response_sha256": sha256_text(rec_post.get("response", "")),
            "ufs_read_bytes": (
                io_post1["read_bytes"] - io_post0["read_bytes"]
                if (io_post0.get("read_bytes") is not None and io_post1.get("read_bytes") is not None and io_post1["read_bytes"] >= io_post0["read_bytes"])
                else None
            ),
        },
        "moe_slots": parsed["moe_slots"],
        "itl_ms": parsed["itl_ms"],
        "kv_telemetry": parsed["kv_telemetry"],
        "lmkd_kills": len(parsed["lmkd_kill_lines"]),
        "summary": {
            "pre_decode_tps": pre_tps,
            "crit_r1_tps": probe_records.get("round_1_crit", {}).get("decode_tps"),
            "crit_r10_tps": probe_records.get(f"round_{args.s4_rounds}_crit", {}).get("decode_tps"),
            "post_decode_tps": post_tps,
            "speed_recovery_pct": speed_recovery_pct,
            "p50_itl_ms": parsed["itl_ms"]["p50"],
            "p99_itl_ms": parsed["itl_ms"]["p99"],
            "pss_crit_min_mb": min(crit_pss_list) if crit_pss_list else None,
            "pss_norm_r1_mb": norm_pss_list[0] if norm_pss_list else None,
            "pss_norm_r10_mb": norm_pss_list[-1] if norm_pss_list else None,
            "pss_leak_mb": pss_leak_mb,
            "moe_shrink_events": parsed["moe_slots"]["shrink_count"],
            "moe_grow_events": parsed["moe_slots"]["grow_count"],
            "crashes": crashes,
            "pid_unchanged": pid_init is not None and pid_init == pid_final,
        },
    }


def render_ufs_markdown(ufs_records: Sequence[Dict[str, Any]], device: str) -> str:
    lines = [
        f"## Cold UFS 4.x Hardware Microbench (`{device}`, `llama_qwen4_kv_streamer`)",
        "",
        "### Mode B1: 3:1 Async Prefetch (10 Full-Attn Layers, 2-Slot Staging = -80% KV RAM)",
        "",
        "| Context | KV | Full 10L RAM | 2-Slot RAM | Cold UFS IO (0ms) | UFS BW | Stall @7.4ms GDN | Hidden @7.4ms | Stall @8.9ms GDN | Hidden @8.9ms | Cold Verified | Bit-Exact |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|",
    ]
    for r in ufs_records:
        b1_by_win = {int(x["gdn_window_us"]): x for x in r.get("b1_runs", [])}
        w0 = b1_by_win.get(0, {})
        w74 = b1_by_win.get(7400, {})
        w89 = b1_by_win.get(8900, {})
        lines.append(
            f"| {r['n_ctx']//1024}K | `{r['kv_type'].upper()}` | {r['full_10l_ram_mib']:.1f} MiB | {r['staging_2slot_ram_mib']:.1f} MiB | "
            f"{w0.get('prefetch_io_ms', 0):.2f} ms | {w0.get('effective_ufs_gbs', 0):.2f} GiB/s | "
            f"**{w74.get('acquire_stall_ms', 0):.2f} ms** | {w74.get('hidden_pct', 0):.1f}% | "
            f"**{w89.get('acquire_stall_ms', 0):.2f} ms** | {w89.get('hidden_pct', 0):.1f}% | "
            f"{'YES' if all(x.get('cold_ufs_verified') for x in r.get('b1_runs', [])) else 'NO'} | "
            f"{'PASS' if all(x.get('bit_exact') for x in r.get('b1_runs', [])) else 'FAIL'} |"
        )

    lines += [
        "",
        "### Mode B2: QSA Top-2048 Block-Sparse Gather (32 Blocks × 64 Tokens, 10 Full-Attn Layers)",
        "",
        "| Context | KV | Pattern | Logical Read (10L) | Actual UFS Read | I/O Amp | UFS vs Dense | Total 10L Gather | Per-Layer Avg | Per-Layer P99 | Preads | Bit-Exact |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in ufs_records:
        for b2 in r.get("b2_runs", []):
            # Keep default sink_mid_recent and scattered_32 for crisp table (handles legacy JSONs cleanly)
            if b2["pattern"] == "sink_mid_recent" and b2.get("fadvise_random"):
                continue
            lines.append(
                f"| {r['n_ctx']//1024}K | `{r['kv_type'].upper()}` | `{b2['pattern']}` | "
                f"{b2['qsa_gather_bytes']/(1024*1024):.2f} MiB | {b2['ufs_read_bytes']/(1024*1024):.2f} MiB | "
                f"{b2['io_amp_ratio']:.2f}× | {100.0*b2['ufs_vs_dense_ratio']:.1f}% | "
                f"**{b2['qsa_gather_ms']:.2f} ms** | {b2['qsa_gather_per_layer_ms']:.2f} ms | "
                f"{b2['layer_p99_ms']:.2f} ms | {b2['qsa_pread_syscalls']} | "
                f"{'PASS' if b2['bit_exact'] else 'FAIL'} |"
            )
    return "\n".join(lines) + "\n"


def _fmt(v: Any, suffix: str = "") -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "PASS" if v else "FAIL"
    if isinstance(v, float):
        return f"{v:.2f}{suffix}"
    return f"{v}{suffix}"


def render_e2e_markdown(
    baseline: Dict[str, Any],
    treatment: Optional[Dict[str, Any]] = None,
    ufs_records: Optional[Sequence[Dict[str, Any]]] = None,
) -> str:
    """Render unified Markdown table for Group A alone or Group A vs Group B side-by-side."""
    lines = [
        "# KV-First Pressure Ladder — 4-Scenario End-to-End Benchmark Report",
        "",
        f"- **Device**: `{baseline.get('device')}` (`{baseline.get('serial')}`) | **Model**: `{baseline.get('model')}` | **KV Type**: `{baseline.get('kv_type')}`",
        f"- **Group A (Baseline)**: `{baseline.get('arm_label', 'A_baseline')}` @ `{baseline.get('git_commit', 'unknown')}` ({baseline.get('timestamp_utc')})",
    ]
    if treatment:
        lines.append(
            f"- **Group B (Treatment)**: `{treatment.get('arm_label', 'B_treatment')}` @ `{treatment.get('git_commit', 'unknown')}` ({treatment.get('timestamp_utc')})"
        )
    lines.append("")

    if ufs_records:
        lines.append(render_ufs_markdown(ufs_records, baseline.get("device", "android-device")))

    b_sc = baseline.get("scenarios", {})
    t_sc = treatment.get("scenarios", {}) if treatment else {}

    def add_table(title: str, rows: List[Tuple[str, Any, Any]]) -> None:
        lines.append(f"## {title}")
        lines.append("")
        if treatment:
            lines.append("| Metric | Group A (Baseline) | Group B (Treatment) |")
            lines.append("|---|---:|---:|")
            for k, va, vb in rows:
                lines.append(f"| {k} | {va} | {vb} |")
        else:
            lines.append("| Metric | Group A (Baseline) |")
            lines.append("|---|---:|")
            for k, va, _ in rows:
                lines.append(f"| {k} | {va} |")
        lines.append("")

    # S1
    if "S1_16K_MODERATE" in b_sc or "S1_16K_MODERATE" in t_sc:
        sa = b_sc.get("S1_16K_MODERATE", {}).get("summary", {})
        sb = t_sc.get("S1_16K_MODERATE", {}).get("summary", {})
        add_table(
            "Scenario 1: 16K Active Decode + Moderate Pressure (`RUNNING_MODERATE` + `01_browser_burst`)",
            [
                ("Total PSS Pre / During Peak (MB)", f"{_fmt(sa.get('total_pss_pre_mb'))} / {_fmt(sa.get('total_pss_during_peak_mb'))}", f"{_fmt(sb.get('total_pss_pre_mb'))} / {_fmt(sb.get('total_pss_during_peak_mb'))}"),
                ("KV Resident RAM (MB)", _fmt(sa.get("kv_resident_ram_mb")), _fmt(sb.get("kv_resident_ram_mb"))),
                ("MoE Window Slots Pre → Min", f"{_fmt(sa.get('moe_slots_pre'))} → {_fmt(sa.get('moe_slots_min'))}", f"{_fmt(sb.get('moe_slots_pre'))} → {_fmt(sb.get('moe_slots_min'))}"),
                ("Decode tok/s (Pre → During)", f"{_fmt(sa.get('decode_tps_pre'))} → {_fmt(sa.get('decode_tps_during'))}", f"{_fmt(sb.get('decode_tps_pre'))} → {_fmt(sb.get('decode_tps_during'))}"),
                ("P50 / P99 ITL (ms)", f"{_fmt(sa.get('p50_itl_ms'))} / {_fmt(sa.get('p99_itl_ms'))}", f"{_fmt(sb.get('p50_itl_ms'))} / {_fmt(sb.get('p99_itl_ms'))}"),
                ("prefetch_io_us / acquire_stall_us / qsa_gather_us", f"{_fmt(sa.get('prefetch_io_us'))} / {_fmt(sa.get('acquire_stall_us'))} / {_fmt(sa.get('qsa_gather_us'))}", f"{_fmt(sb.get('prefetch_io_us'))} / {_fmt(sb.get('acquire_stall_us'))} / {_fmt(sb.get('qsa_gather_us'))}"),
                ("UFS Read Bytes", _fmt(sa.get("ufs_read_bytes")), _fmt(sb.get("ufs_read_bytes"))),
                ("Degradation Tier Order", str(sa.get("tier_order", [])), str(sb.get("tier_order", []))),
                ("Greedy SHA-256 Lossless", _fmt(sa.get("lossless_match")), _fmt(sb.get("lossless_match"))),
            ],
        )

    # S2
    if "S2_32K_CRITICAL" in b_sc or "S2_32K_CRITICAL" in t_sc:
        sa = b_sc.get("S2_32K_CRITICAL", {}).get("summary", {})
        sb = t_sc.get("S2_32K_CRITICAL", {}).get("summary", {})
        add_table(
            "Scenario 2: 32K Long Context + Heavy Pressure (`RUNNING_CRITICAL` + `04_heavy_3d_game`)",
            [
                ("Total PSS Pre / During Peak (MB)", f"{_fmt(sa.get('total_pss_pre_mb'))} / {_fmt(sa.get('total_pss_during_peak_mb'))}", f"{_fmt(sb.get('total_pss_pre_mb'))} / {_fmt(sb.get('total_pss_during_peak_mb'))}"),
                ("KV Resident RAM (MB)", _fmt(sa.get("kv_resident_ram_mb")), _fmt(sb.get("kv_resident_ram_mb"))),
                ("MoE Window Slots Pre → Min", f"{_fmt(sa.get('moe_slots_pre'))} → {_fmt(sa.get('moe_slots_min'))}", f"{_fmt(sb.get('moe_slots_pre'))} → {_fmt(sb.get('moe_slots_min'))}"),
                ("Decode tok/s (Pre → During)", f"{_fmt(sa.get('decode_tps_pre'))} → {_fmt(sa.get('decode_tps_during'))}", f"{_fmt(sb.get('decode_tps_pre'))} → {_fmt(sb.get('decode_tps_during'))}"),
                ("P50 / P99 ITL (ms)", f"{_fmt(sa.get('p50_itl_ms'))} / {_fmt(sa.get('p99_itl_ms'))}", f"{_fmt(sb.get('p50_itl_ms'))} / {_fmt(sb.get('p99_itl_ms'))}"),
                ("prefetch_io_us / acquire_stall_us / qsa_gather_us", f"{_fmt(sa.get('prefetch_io_us'))} / {_fmt(sa.get('acquire_stall_us'))} / {_fmt(sa.get('qsa_gather_us'))}", f"{_fmt(sb.get('prefetch_io_us'))} / {_fmt(sb.get('acquire_stall_us'))} / {_fmt(sb.get('qsa_gather_us'))}"),
                ("UFS Read Bytes", _fmt(sa.get("ufs_read_bytes")), _fmt(sb.get("ufs_read_bytes"))),
                ("0 LMKD Kills / PID Unchanged", f"{_fmt(sa.get('lmkd_kills'))} / {_fmt(sa.get('pid_unchanged'))}", f"{_fmt(sb.get('lmkd_kills'))} / {_fmt(sb.get('pid_unchanged'))}"),
                ("Degradation Tier Order", str(sa.get("tier_order", [])), str(sb.get("tier_order", []))),
                ("Greedy SHA-256 Lossless", _fmt(sa.get("lossless_match")), _fmt(sb.get("lossless_match"))),
            ],
        )

    # S3
    if "S3_32K_BG_OFFLOAD" in b_sc or "S3_32K_BG_OFFLOAD" in t_sc:
        sa = b_sc.get("S3_32K_BG_OFFLOAD", {}).get("summary", {})
        sb = t_sc.get("S3_32K_BG_OFFLOAD", {}).get("summary", {})
        add_table(
            "Scenario 3: 32K Background Cold Offload (`UI_HIDDEN`) + Foreground Restore (Path-A)",
            [
                ("PSS Before → After BG (MB)", f"{_fmt(sa.get('pss_before_bg_mb'))} → {_fmt(sa.get('pss_after_bg_mb'))}", f"{_fmt(sb.get('pss_before_bg_mb'))} → {_fmt(sb.get('pss_after_bg_mb'))}"),
                ("Instant PSS Released (MB)", _fmt(sa.get("pss_released_mb")), _fmt(sb.get("pss_released_mb"))),
                ("Offload Save / Reload (ms)", f"{_fmt(sa.get('offload_save_ms'))} / {_fmt(sa.get('offload_reload_ms'))}", f"{_fmt(sb.get('offload_save_ms'))} / {_fmt(sb.get('offload_reload_ms'))}"),
                ("Foreground Resume TTFT (ms) [Ref]", f"{_fmt(sa.get('resume_ttft_ms'))} [{_fmt(sa.get('ref_turn2_ttft_ms'))}]", f"{_fmt(sb.get('resume_ttft_ms'))} [{_fmt(sb.get('ref_turn2_ttft_ms'))}]"),
                ("Post-Resume Decode tok/s", _fmt(sa.get("decode_tps_after_resume")), _fmt(sb.get("decode_tps_after_resume"))),
                ("P50 / P99 ITL (ms)", f"{_fmt(sa.get('p50_itl_ms'))} / {_fmt(sa.get('p99_itl_ms'))}", f"{_fmt(sb.get('p50_itl_ms'))} / {_fmt(sb.get('p99_itl_ms'))}"),
                ("Turn 1 SHA-256 Match", _fmt(sa.get("turn1_match")), _fmt(sb.get("turn1_match"))),
                ("Idle Flash KV Saved and Restored", _fmt(sa.get("offload_restored")), _fmt(sb.get("offload_restored"))),
                ("Turn 2 SHA-256 Match", _fmt(sa.get("turn2_match")), _fmt(sb.get("turn2_match"))),
                ("Same-process lossless restore",
                 _fmt(sa.get("lossless_match") if "offload_restored" in sa else None),
                 _fmt(sb.get("lossless_match") if "offload_restored" in sb else None)),
            ],
        )

    # S4
    if "S4_OSCILLATION_10X" in b_sc or "S4_OSCILLATION_10X" in t_sc:
        sa = b_sc.get("S4_OSCILLATION_10X", {}).get("summary", {})
        sb = t_sc.get("S4_OSCILLATION_10X", {}).get("summary", {})
        add_table(
            "Scenario 4: 10-Round `NORMAL ↔ CRITICAL` Oscillation & Reverse Recovery",
            [
                ("Decode tok/s (Pre → Crit R1 → Crit R10 → Post)", f"{_fmt(sa.get('pre_decode_tps'))} → {_fmt(sa.get('crit_r1_tps'))} → {_fmt(sa.get('crit_r10_tps'))} → {_fmt(sa.get('post_decode_tps'))}", f"{_fmt(sb.get('pre_decode_tps'))} → {_fmt(sb.get('crit_r1_tps'))} → {_fmt(sb.get('crit_r10_tps'))} → {_fmt(sb.get('post_decode_tps'))}"),
                ("Speed Recovery (%)", _fmt(sa.get("speed_recovery_pct"), "%"), _fmt(sb.get("speed_recovery_pct"), "%")),
                ("PSS Norm R1 → R10 / Leak (MB)", f"{_fmt(sa.get('pss_norm_r1_mb'))} → {_fmt(sa.get('pss_norm_r10_mb'))} (Δ{_fmt(sa.get('pss_leak_mb'))})", f"{_fmt(sb.get('pss_norm_r1_mb'))} → {_fmt(sb.get('pss_norm_r10_mb'))} (Δ{_fmt(sb.get('pss_leak_mb'))})"),
                ("MoE Shrink / Grow Events", f"{_fmt(sa.get('moe_shrink_events'))} / {_fmt(sa.get('moe_grow_events'))}", f"{_fmt(sb.get('moe_shrink_events'))} / {_fmt(sb.get('moe_grow_events'))}"),
                ("Crashes / PID Unchanged", f"{_fmt(sa.get('crashes'))} / {_fmt(sa.get('pid_unchanged'))}", f"{_fmt(sb.get('crashes'))} / {_fmt(sb.get('pid_unchanged'))}"),
            ],
        )

    return "\n".join(lines) + "\n"


def _make_harness(args: argparse.Namespace) -> DeviceHarness:
    return DeviceHarness(
        serial=args.serial,
        adb_port=str(args.adb_port),
        adb_bin=args.adb,
        transport=args.transport,
        device_label=args.device_label,
    )


def cmd_ufs_bench(args: argparse.Namespace) -> int:
    dev = _make_harness(args)
    bin_local = Path(args.build_dir) / "qwen4_kv_ufs_bench_arm64"
    if not bin_local.is_file():
        raise FileNotFoundError(f"Missing {bin_local}; build bench/qwen4_kv_ufs_bench.cpp first.")

    dev.wait_cool(args.temp_limit)
    remote_bin = "/data/local/tmp/kv_first_qwen4_ufs_bench"
    remote_backing = "/data/local/tmp/kv_first_ufs_backing.bin"
    records: List[Dict[str, Any]] = []
    try:
        dev.adb("push", str(bin_local), remote_bin)
        dev.adb("shell", f"chmod +x {remote_bin}")
        for ctx in [int(x) for x in args.contexts.split(",")]:
            for kv in [x.strip() for x in args.kv_types.split(",")]:
                print(f"[ufs-bench] {dev.alias}: ctx={ctx} kv={kv}...", file=sys.stderr, flush=True)
                cmd = f"{remote_bin} --ctx {ctx} --kv-type {kv} --backing {remote_backing}"
                out = dev.su(cmd, timeout=180) if dev.transport == "su" else dev.adb("shell", cmd, timeout=180)
                records.append(json.loads(out))
    finally:
        dev.adb("shell", f"rm -f {remote_backing} {remote_bin}", check=False)

    payload = {
        "device": dev.alias,
        "serial": dev.serial,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "records": records,
    }
    out_json = Path(args.json_out)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md = render_ufs_markdown(records, dev.alias)
    if args.md_out:
        md_path = Path(args.md_out)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(md, encoding="utf-8")
    print(md)
    return 0


def cmd_e2e(args: argparse.Namespace) -> int:
    dev = _make_harness(args)
    selected = {s.strip() for s in args.scenarios.split(",") if s.strip()}

    git_commit = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True, check=False,
    ).stdout.strip() or "unknown"

    out_json = Path(args.json_out)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    def _checkpoint() -> Dict[str, Any]:
        payload = {
            "arm": args.arm,
            "arm_label": args.arm_label or args.arm,
            "device": dev.alias,
            "serial": dev.serial,
            "model": args.model,
            "kv_type": args.kv_type,
            "budget_mb": args.budget,
            "git_commit": git_commit,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "scenarios": scenarios_out,
        }
        out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return payload

    orig_prefs = dev.read_app_file("shared_prefs/model_prefs.xml")
    scenarios_out: Dict[str, Any] = {}
    need_coex = bool(selected & {"1", "2"})
    try:
        if need_coex:
            dev.ensure_coex_assets(Path(args.build_dir))
        if "1" in selected:
            scenarios_out["S1_16K_MODERATE"] = run_scenario_1(dev, args)
            _checkpoint()
        if "2" in selected:
            scenarios_out["S2_32K_CRITICAL"] = run_scenario_2(dev, args)
            _checkpoint()
        if "3" in selected:
            scenarios_out["S3_32K_BG_OFFLOAD"] = run_scenario_3(dev, args)
            _checkpoint()
        if "4" in selected:
            scenarios_out["S4_OSCILLATION_10X"] = run_scenario_4(dev, args)
            _checkpoint()
    finally:
        dev.reset_pressure_props()
        if need_coex:
            dev.cleanup_coex_assets()
        dev.adb("shell", f"am force-stop {PKG}", check=False)
        if orig_prefs.strip():
            try:
                dev.write_app_file("shared_prefs/model_prefs.xml", orig_prefs)
            except Exception as exc:
                print(f"[kv-bench] WARN: failed to restore model_prefs.xml: {exc}", file=sys.stderr)
        else:
            try:
                dev.remove_app_files("shared_prefs/model_prefs.xml")
            except Exception as exc:
                print(f"[kv-bench] WARN: failed to remove temporary model_prefs.xml: {exc}", file=sys.stderr)
        dev.adb(
            "shell",
            f"rm -f {UI_DUMP_PATH} {TMP_PUSH_PATH}; svc power stayon false; input keyevent KEYCODE_SLEEP",
            check=False,
        )

    result = _checkpoint()

    ufs_records = None
    if args.ufs_json and Path(args.ufs_json).is_file():
        ufs_records = json.loads(Path(args.ufs_json).read_text(encoding="utf-8")).get("records")
    md = render_e2e_markdown(result, None, ufs_records)
    if args.md_out:
        Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md_out).write_text(md, encoding="utf-8")
    print(md)
    if "3" in selected and not scenarios_out["S3_32K_BG_OFFLOAD"]["summary"]["lossless_match"]:
        return 1
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    treat = json.loads(Path(args.treatment).read_text(encoding="utf-8")) if args.treatment else None
    ufs_records = None
    if args.ufs_json and Path(args.ufs_json).is_file():
        ufs_records = json.loads(Path(args.ufs_json).read_text(encoding="utf-8")).get("records")
    md = render_e2e_markdown(base, treat, ufs_records)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(md, encoding="utf-8")
    print(md)
    return 0


def cmd_self_test(_args: argparse.Namespace) -> int:
    # 1. Verify Qwen4 analytical KV math matches llama-qwen4-kv-streamer.h
    m16 = qwen4_analytical_kv_mib(16384, "q8_0")
    assert math.isclose(m16["full_10l_kv_mib"], 170.0, rel_tol=1e-4), m16
    assert math.isclose(m16["staging_2slot_mib"], 34.0, rel_tol=1e-4), m16
    assert math.isclose(m16["path_b_saved_mib"], 136.0, rel_tol=1e-4), m16
    m32_f16 = qwen4_analytical_kv_mib(32768, "f16")
    assert math.isclose(m32_f16["full_10l_kv_mib"], 640.0, rel_tol=1e-4), m32_f16

    # 2. Verify telemetry parser handles BOTH Group A (Baseline) and Group B (KV-First) logs
    sample_log = """
    01-01 10:00:01.000 I MoE runtime: chunk_paging non-uniform geometry: virt_W=80 (cache=72 + prefetch=8) phys_avg_W=64 rows=8 K=8 chunk_slots=8 base=16 budget_chunks=200
    01-01 10:00:01.500 I chunk-paging: prealloc 184 growth chunk(s) (1840.0 MiB) in 42.1 ms -> resident=200/200 (mapped=2000.0 MiB)
    01-01 10:00:02.000 I [moe-ssd] decode #1 tok=6 used=40 layers=40 unique/l=12 miss=4 hit=8 pack=40/40 nth=8 pread_wall=20ms pread_sum=40ms bytes=20MiB par=2.0 io=1000MiB/s readall=25MiB calls=40 realio=800MiB/s interval_ms=120.0 span=1
    01-01 10:00:02.150 I [moe-ssd] decode #2 tok=6 used=40 layers=40 unique/l=12 miss=4 hit=8 pack=40/40 nth=8 pread_wall=20ms pread_sum=40ms bytes=20MiB par=2.0 io=1000MiB/s readall=25MiB calls=40 realio=800MiB/s interval_ms=140.0 span=1
    01-01 10:00:02.300 I [moe-ssd] decode #3 tok=6 used=40 layers=40 unique/l=12 miss=4 hit=8 pack=40/40 nth=8 pread_wall=20ms pread_sum=40ms bytes=20MiB par=2.0 io=1000MiB/s readall=25MiB calls=40 realio=800MiB/s interval_ms=160.0 span=1
    01-01 10:00:02.400 I kv-first tier1 llama_memory_trim freed=64 MiB
    01-01 10:00:02.500 I qwen4_kv_offload path_b prefetch_io_us=18500 acquire_stall_us=120 qsa_gather_us=4200 kv_resident_bytes=35651584
    01-01 10:00:02.600 I chunk-paging: pressure-shrink 40 chunk(s), 400.0 MiB freed in 12.5 ms resident=160/200
    01-01 10:00:02.700 I moe-pressure-worker: mode=async co_resident=1 requested_ms=100 low=2000 high=3000 need=400 cooldown=200 executed=1 delta=-419430400 window=1677721600 pool=2097152000 full=2097152000 generation=2
    """
    parsed = parse_telemetry_from_logs(sample_log, {"predicted_n": 100, "predicted_ms": 4000.0})
    assert parsed["kv_telemetry"]["tier_order"] == ["tier1_kv_trim", "tier2_kv_offload", "tier3_moe_shrink"], parsed
    assert parsed["kv_telemetry"]["prefetch_io_us"] == 18500
    assert parsed["kv_telemetry"]["acquire_stall_us"] == 120
    assert parsed["kv_telemetry"]["qsa_gather_us"] == 4200
    assert parsed["moe_slots"]["min_chunks"] == 160
    assert parsed["itl_ms"]["step_samples"] == 2
    assert parsed["itl_ms"]["p50"] is not None

    # 3. Verify prompt builders
    p16 = build_long_prompt(12288, "TEST")
    assert "CAL-0001=" in p16 and len(p16) > 30000
    print("[self-test] ALL CHECKS PASSED (analytical KV math, Group A/B log parser, tier order, ITL percentiles, prompt builder)")
    return 0


def _add_device_args(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--serial", default=None, help="ADB device serial (or set ANDROID_SERIAL)")
    sp.add_argument("--adb-port", type=int, default=int(os.environ.get("ANDROID_ADB_SERVER_PORT", "5037")), help="ADB server port (default: 5037)")
    sp.add_argument("--adb", default="adb", help="Path to adb binary (default: adb)")
    sp.add_argument("--transport", choices=("auto", "su", "run-as"), default="auto", help="App data transport (default: auto)")
    sp.add_argument("--device-label", default=None, help="Human-readable device label for reports")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="KV-First Pressure Ladder 4-Scenario E2E & Cold-UFS Benchmark Suite")
    sub = p.add_subparsers(dest="cmd", required=True)

    # ufs-bench
    u = sub.add_parser("ufs-bench", help="Run cold UFS B1/B2 microbench on device")
    _add_device_args(u)
    u.add_argument("--contexts", default="16384,32768,65536,131072")
    u.add_argument("--kv-types", default="q8_0,f16")
    u.add_argument("--build-dir", default=str(DEFAULT_BUILD_BENCH_DIR))
    u.add_argument("--temp-limit", type=float, default=43.0)
    u.add_argument("--json-out", required=True)
    u.add_argument("--md-out", default=None)

    # e2e
    e = sub.add_parser("e2e", help="Run 4-scenario Android E2E KV-first pressure suite")
    _add_device_args(e)
    e.add_argument("--arm", choices=("A", "B"), default="A")
    e.add_argument("--arm-label", default=None)
    e.add_argument("--model", default="qwen4-35b-a3b-q2k")
    e.add_argument("--kv-type", default="q8_0", choices=("q8_0", "f16"))
    e.add_argument("--budget", type=int, default=10200)
    e.add_argument("--scenarios", default="1,2,3,4")
    e.add_argument("--s1-ctx", type=int, default=16384)
    e.add_argument("--s1-prompt-tokens", type=int, default=12000)
    e.add_argument("--s1-max-tokens", type=int, default=256)
    e.add_argument("--s2-ctx", type=int, default=32768)
    e.add_argument("--s2-prompt-tokens", type=int, default=24000)
    e.add_argument("--s2-max-tokens", type=int, default=256)
    e.add_argument("--s3-ctx", type=int, default=32768)
    e.add_argument("--s3-prompt-tokens", type=int, default=24000)
    e.add_argument("--s3-max-tokens", type=int, default=96)
    e.add_argument("--s4-ctx", type=int, default=16384)
    e.add_argument("--s4-prompt-tokens", type=int, default=8000)
    e.add_argument("--s4-max-tokens", type=int, default=64)
    e.add_argument("--s4-rounds", type=int, default=10)
    e.add_argument("--calibrate-watermarks", action="store_true", default=True)
    e.add_argument("--no-calibrate-watermarks", dest="calibrate_watermarks", action="store_false")
    e.add_argument("--build-dir", default=str(DEFAULT_BUILD_BENCH_DIR))
    e.add_argument("--temp-limit", type=float, default=43.0)
    e.add_argument("--timeout", type=float, default=360.0)
    e.add_argument("--json-out", required=True)
    e.add_argument("--md-out", default=None)
    e.add_argument("--ufs-json", default=None)

    # compare
    c = sub.add_parser("compare", help="Compare Group A baseline JSON vs Group B treatment JSON")
    c.add_argument("--baseline", required=True)
    c.add_argument("--treatment", default=None)
    c.add_argument("--ufs-json", default=None)
    c.add_argument("--out", default=None)

    # self-test
    sub.add_parser("self-test", help="Run offline unit self-checks")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "self-test":
        return cmd_self_test(args)
    if args.cmd == "compare":
        return cmd_compare(args)
    if args.cmd == "ufs-bench":
        return cmd_ufs_bench(args)
    if args.cmd == "e2e":
        return cmd_e2e(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
