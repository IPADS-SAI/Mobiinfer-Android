#!/usr/bin/env python3
"""Trace concurrent MobiInfer generation and Genshin world entry.

The default layout places Genshin above MobiInfer in native split-screen.
The runner captures Perfetto, screenshots and logs and writes a summary.
World entry is attempted by coordinate after a fixed wait and requires
visual confirmation.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


MOBI_PKG = "com.mobiinfer.demo"
MOBI_ACT = "com.mobiinfer.demo/.MainActivity"
GENSHIN_PKG = "com.miHoYo.Yuanshen"
GENSHIN_ACT = "com.miHoYo.Yuanshen/com.miHoYo.GetMobileInfo.MainActivity"

DEFAULT_TRACE_PROCESSOR = (
    Path.home() / ".agents/skills/android-profiler/references/perfetto/bin/trace_processor"
)


PERFETTO_CONFIG_TEMPLATE = """buffers: {{
  size_kb: 131072
  fill_policy: RING_BUFFER
}}
buffers: {{
  size_kb: 16384
  fill_policy: RING_BUFFER
}}
data_sources: {{
  config {{
    name: "linux.ftrace"
    ftrace_config {{
      ftrace_events: "sched/sched_switch"
      ftrace_events: "sched/sched_waking"
      ftrace_events: "sched/sched_process_exit"
      ftrace_events: "power/cpu_frequency"
      ftrace_events: "vmscan/mm_vmscan_direct_reclaim_begin"
      ftrace_events: "vmscan/mm_vmscan_direct_reclaim_end"
      ftrace_events: "vmscan/mm_vmscan_kswapd_wake"
      ftrace_events: "vmscan/mm_vmscan_kswapd_sleep"
      ftrace_events: "lowmemorykiller/lowmemory_kill"
      ftrace_events: "oom/oom_score_adj_update"
      ftrace_events: "ftrace/print"
      atrace_categories: "gfx"
      atrace_categories: "view"
      atrace_categories: "wm"
      atrace_categories: "am"
      atrace_categories: "dalvik"
      atrace_categories: "memory"
      atrace_apps: "com.miHoYo.Yuanshen"
      atrace_apps: "com.mobiinfer.demo"
    }}
  }}
}}
data_sources: {{
  config {{
    name: "android.surfaceflinger.frametimeline"
  }}
}}
data_sources: {{
  config {{
    name: "linux.sys_stats"
    sys_stats_config {{
      meminfo_period_ms: 100
      vmstat_period_ms: 100
      meminfo_counters: MEMINFO_MEM_TOTAL
      meminfo_counters: MEMINFO_MEM_FREE
      meminfo_counters: MEMINFO_MEM_AVAILABLE
      meminfo_counters: MEMINFO_CACHED
      meminfo_counters: MEMINFO_SWAP_FREE
      meminfo_counters: MEMINFO_SWAP_TOTAL
    }}
  }}
}}
data_sources: {{
  config {{
    name: "linux.process_stats"
    target_buffer: 1
    process_stats_config {{
      scan_all_processes_on_start: true
      proc_stats_poll_ms: 250
    }}
  }}
}}
duration_ms: {duration_ms}
"""


def log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"[{ts}] {msg}", flush=True)


class AdbClient:
    def __init__(self, serial: Optional[str], port: Optional[int] = None) -> None:
        self.serial = serial
        self.env = os.environ.copy()
        if port is not None:
            self.env["ANDROID_ADB_SERVER_PORT"] = str(port)

    def _base_cmd(self) -> List[str]:
        return ["adb", "-s", self.serial] if self.serial else ["adb"]

    def run(
        self,
        args: List[str],
        check: bool = False,
        timeout: Optional[float] = 30.0,
        text: bool = True,
    ) -> subprocess.CompletedProcess:
        return subprocess.run(
            self._base_cmd() + args,
            env=self.env,
            capture_output=True,
            text=text,
            check=check,
            timeout=timeout,
        )

    def shell(
        self, cmd: str, check: bool = False, timeout: Optional[float] = 30.0
    ) -> str:
        res = self.run(["shell", cmd], check=check, timeout=timeout, text=True)
        return res.stdout

    def mark_log_start(self) -> None:
        self.log_start = self.shell("date '+%m-%d %H:%M:%S.%N'").strip()[:18]

    def read_logs(self) -> str:
        return self.shell(f"logcat -d -v time -T {shlex.quote(self.log_start)}")

    def popen_shell(self, cmd: str) -> subprocess.Popen:
        return subprocess.Popen(
            self._base_cmd() + ["shell", cmd],
            env=self.env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def screencap(self, dest: Path) -> None:
        res = self.run(["exec-out", "screencap", "-p"], text=False, timeout=20.0)
        if res.returncode == 0 and res.stdout:
            dest.write_bytes(res.stdout)

    def tap(self, x: int, y: int) -> None:
        self.shell(f"input tap {int(x)} {int(y)}")

    def swipe(self, x1: int, y1: int, x2: int, y2: int, dur_ms: int = 500) -> None:
        self.shell(f"input swipe {int(x1)} {int(y1)} {int(x2)} {int(y2)} {int(dur_ms)}")

    def dump_ui_xml(self) -> Optional[ET.Element]:
        self.shell("uiautomator dump /sdcard/ui_auto.xml >/dev/null 2>&1")
        xml_text = self.shell("cat /sdcard/ui_auto.xml 2>/dev/null")
        if not xml_text.strip():
            return None
        try:
            return ET.fromstring(xml_text)
        except ET.ParseError:
            return None

    def find_node_center(
        self,
        *,
        resource_id: Optional[str] = None,
        text_contains: Optional[str] = None,
        retries: int = 4,
        retry_sleep: float = 0.6,
    ) -> Optional[Tuple[int, int, Tuple[int, int, int, int]]]:
        bounds_re = re.compile(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]")
        for _ in range(retries):
            root = self.dump_ui_xml()
            if root is not None:
                for node in root.iter("node"):
                    rid = node.attrib.get("resource-id", "")
                    txt = node.attrib.get("text", "")
                    if resource_id and rid != resource_id:
                        continue
                    if text_contains and text_contains not in txt:
                        continue
                    m = bounds_re.match(node.attrib.get("bounds", ""))
                    if m:
                        l, t, r, b = map(int, m.groups())
                        return (l + r) // 2, (t + b) // 2, (l, t, r, b)
            time.sleep(retry_sleep)
        return None

    def get_task_info(self, pkg: str) -> Optional[Dict[str, Any]]:
        out = self.shell("am stack list")
        pat = re.compile(
            r"taskId=(\d+):\s+"
            + re.escape(pkg)
            + r"/[^\s]+\s+bounds=\[(\d+),(\d+)\]\[(\d+),(\d+)\].*?visible=(true|false)"
        )
        m = pat.search(out)
        if not m:
            return None
        tid, l, t, r, b, vis = m.groups()
        return {
            "task_id": int(tid),
            "bounds": (int(l), int(t), int(r), int(b)),
            "visible": vis == "true",
        }

    def get_meminfo_mib(self) -> Dict[str, float]:
        out = self.shell("cat /proc/meminfo")
        res: Dict[str, float] = {}
        for key in ("MemTotal", "MemFree", "MemAvailable", "Cached", "SwapTotal", "SwapFree"):
            m = re.search(rf"^{key}:\s+(\d+)\s+kB", out, re.MULTILINE)
            if m:
                res[key] = round(int(m.group(1)) / 1024.0, 1)
        return res

    def get_proc_state(self, pkg: str) -> Dict[str, Any]:
        pid_str = self.shell(f"pidof {pkg}").strip()
        if not pid_str:
            return {"alive": False}
        pid = int(pid_str.split()[0])
        rss_kb = 0
        out = self.shell(
            f"grep -E '^VmRSS:' /proc/{pid}/status 2>/dev/null; "
            f"echo ADJ=$(cat /proc/{pid}/oom_score_adj 2>/dev/null); "
            f"echo CPUSET=$(grep ':cpuset:' /proc/{pid}/cgroup 2>/dev/null); "
            f"echo FREEZE=$(cat /sys/fs/cgroup/apps/uid_*/pid_{pid}/cgroup.freeze 2>/dev/null)"
        )
        m_rss = re.search(r"VmRSS:\s+(\d+)\s+kB", out)
        if m_rss:
            rss_kb = int(m_rss.group(1))
        m_adj = re.search(r"ADJ=(-?\d+)", out)
        m_cpuset = re.search(r"CPUSET=.*:cpuset:(.*)", out)
        m_frz = re.search(r"FREEZE=(\d+)", out)
        return {
            "alive": True,
            "pid": pid,
            "rss_mib": round(rss_kb / 1024.0, 1),
            "oom_score_adj": int(m_adj.group(1)) if m_adj else None,
            "cpuset": m_cpuset.group(1).strip() if m_cpuset else None,
            "cgroup_freeze": int(m_frz.group(1)) if m_frz else None,
        }


def parse_bench_logs(log_text: str) -> Dict[str, Any]:
    benches = []
    for m in re.finditer(
        r"(?:MiniCPM47|MoE runtime:) BENCH[^\n]*wall_ms=(\d+)\s+ttft_ms=(\d+)\s+timings=(\{[^\n]+\})",
        log_text,
    ):
        wall_ms = int(m.group(1))
        ttft_ms = int(m.group(2))
        try:
            timings = json.loads(m.group(3))
        except json.JSONDecodeError:
            timings = {}
        benches.append({"wall_ms": wall_ms, "ttft_ms": ttft_ms, "timings": timings})

    shrinks = []
    for m in re.finditer(
        r"(\d\d-\d\d\s+\d\d:\d\d:\d\d\.\d+).*?slab-release\s+(\d+)\s+group\(s\),\s+([\d.]+)\s+MiB freed,\s+window\s+([\d.]+)\s+MiB left,\s+generation\s+(\d+)",
        log_text,
    ):
        shrinks.append(
            {
                "kind": "slab-release",
                "time": m.group(1),
                "groups": int(m.group(2)),
                "freed_mib": float(m.group(3)),
                "window_left_mib": float(m.group(4)),
                "generation": int(m.group(5)),
            }
        )
    for m in re.finditer(
        r"(\d\d-\d\d\s+\d\d:\d\d:\d\d\.\d+).*?chunk-paging: pressure-shrink\s+(\d+)\s+chunk\(s\),\s+([\d.]+)\s+MiB freed in\s+([\d.]+)\s+ms.*?resident=(\d+)/(\d+)",
        log_text,
    ):
        shrinks.append(
            {
                "kind": "chunk-shrink",
                "time": m.group(1),
                "chunks": int(m.group(2)),
                "freed_mib": float(m.group(3)),
                "elapsed_ms": float(m.group(4)),
                "resident": int(m.group(5)),
                "budget": int(m.group(6)),
            }
        )
    grows = []
    for m in re.finditer(
        r"(\d\d-\d\d\s+\d\d:\d\d:\d\d\.\d+).*?chunk-paging: pressure-grow\s+(\d+)\s+chunk\(s\),\s+([\d.]+)\s+MiB allocated in\s+([\d.]+)\s+ms.*?resident=(\d+)/(\d+)",
        log_text,
    ):
        grows.append(
            {
                "time": m.group(1),
                "chunks": int(m.group(2)),
                "alloc_mib": float(m.group(3)),
                "elapsed_ms": float(m.group(4)),
                "resident": int(m.group(5)),
                "budget": int(m.group(6)),
            }
        )
    prealloc_info = None
    m_pre = re.search(
        r"chunk-paging: prealloc\s+(\d+)\s+growth chunk\(s\)\s+\(([\d.]+)\s+MiB\)\s+in\s+([\d.]+)\s+ms\s+->\s+resident=(\d+)/(\d+)\s+\(mapped=([\d.]+)\s+MiB",
        log_text,
    )
    if m_pre:
        prealloc_info = {
            "growth_chunks": int(m_pre.group(1)),
            "growth_mib": float(m_pre.group(2)),
            "elapsed_ms": float(m_pre.group(3)),
            "resident": int(m_pre.group(4)),
            "full_budget": int(m_pre.group(5)),
            "mapped_mib": float(m_pre.group(6)),
        }

    io_samples = [
        int(x) for x in re.findall(r"\[moe-ssd\][^\n]*?\bio=(\d+)MiB/s", log_text)
    ]
    realio_samples = [
        int(x) for x in re.findall(r"\[moe-ssd\][^\n]*?\brealio=(\d+)MiB/s", log_text)
    ]

    first_token_ms = None
    m_ft = re.findall(r"MiniCPM47 first_token_ms=(\d+)", log_text)
    if m_ft:
        first_token_ms = int(m_ft[-1])

    return {
        "benches": benches,
        "last_bench": benches[-1] if benches else None,
        "first_token_ms": first_token_ms,
        "shrink_events": shrinks,
        "grow_events": grows,
        "chunk_prealloc": prealloc_info,
        "total_freed_mib": round(sum(s["freed_mib"] for s in shrinks), 2),
        "io_mib_s_min": min(io_samples) if io_samples else None,
        "io_mib_s_max": max(io_samples) if io_samples else None,
        "realio_mib_s_avg": (
            round(sum(realio_samples) / len(realio_samples), 1)
            if realio_samples
            else None
        ),
    }


def resolve_trace_processor(explicit: Optional[str]) -> Optional[str]:
    if explicit and Path(explicit).exists():
        return explicit
    if Path(DEFAULT_TRACE_PROCESSOR).exists():
        return str(DEFAULT_TRACE_PROCESSOR)
    return shutil.which("trace_processor")


def run_tp_query(tp_bin: str, session: str, sql: str) -> List[Dict[str, str]]:
    res = subprocess.run(
        [tp_bin, "query", "--remote", session, sql],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"trace_processor query failed: {res.stderr.strip()}")
    # Strip any trailing timing line if stderr merged (stdout is CSV)
    lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
    if not lines:
        return []
    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    return list(reader)


def analyze_perfetto_trace(
    tp_bin: str, trace_path: Path, openworld_start_sec: int
) -> Dict[str, Any]:
    session = f"gfe_{os.getpid()}_{int(time.time())}"
    start_res = subprocess.run(
        [tp_bin, "server", "unix", "--name", session, "--daemonize", str(trace_path)],
        capture_output=True,
        text=True,
    )
    if start_res.returncode != 0:
        raise RuntimeError(
            f"Failed to start trace_processor session: {start_res.stderr.strip()}"
        )

    try:
        per_second = run_tp_query(
            tp_bin,
            session,
            """
            INCLUDE PERFETTO MODULE slices.with_context;
            WITH t0 AS (SELECT trace_start() AS s),
            frames AS (
              SELECT
                CAST((f.ts - t0.s) / 1e9 AS INT) AS sec,
                (f.ts - LAG(f.ts) OVER (ORDER BY f.ts)) / 1e6 AS dt_ms
              FROM thread_or_process_slice f, t0
              WHERE f.process_name = 'com.miHoYo.Yuanshen'
                AND f.name GLOB 'dequeueBuffer -*SurfaceView*Yuanshen*'
            ),
            mem AS (
              SELECT
                CAST((c.ts - t0.s) / 1e9 AS INT) AS sec,
                ROUND(MIN(c.value)/1024.0/1024.0, 0) AS min_avail_mib
              FROM counter c
              JOIN counter_track ct ON c.track_id = ct.id, t0
              WHERE ct.name = 'MemAvailable'
              GROUP BY sec
            ),
            cpu_m AS (
              SELECT
                CAST((s.ts - t0.s) / 1e9 AS INT) AS sec,
                ROUND(SUM(s.dur)/1e6, 1) AS mobi_cpu_ms
              FROM sched_slice s
              JOIN thread th USING (utid)
              JOIN process p USING (upid), t0
              WHERE p.name = 'com.mobiinfer.demo'
              GROUP BY sec
            ),
            cpu_g AS (
              SELECT
                CAST((s.ts - t0.s) / 1e9 AS INT) AS sec,
                ROUND(SUM(s.dur)/1e6, 1) AS genshin_cpu_ms
              FROM sched_slice s
              JOIN thread th USING (utid)
              JOIN process p USING (upid), t0
              WHERE p.name = 'com.miHoYo.Yuanshen'
              GROUP BY sec
            ),
            fagg AS (
              SELECT
                sec,
                COUNT(*) AS fps,
                ROUND(AVG(dt_ms), 1) AS avg_ms,
                ROUND(MAX(dt_ms), 1) AS max_ms,
                SUM(CASE WHEN dt_ms > 50.0 THEN 1 ELSE 0 END) AS gt50,
                SUM(CASE WHEN dt_ms > 100.0 THEN 1 ELSE 0 END) AS gt100
              FROM frames
              WHERE dt_ms IS NOT NULL
              GROUP BY sec
            )
            SELECT
              m.sec,
              m.min_avail_mib,
              COALESCE(f.fps, 0) AS fps,
              COALESCE(f.avg_ms, 0) AS avg_ms,
              COALESCE(f.max_ms, 0) AS max_ms,
              COALESCE(f.gt50, 0) AS gt50,
              COALESCE(f.gt100, 0) AS gt100,
              COALESCE(cm.mobi_cpu_ms, 0) AS mobi_cpu_ms,
              COALESCE(cg.genshin_cpu_ms, 0) AS genshin_cpu_ms
            FROM mem m
            LEFT JOIN fagg f USING (sec)
            LEFT JOIN cpu_m cm USING (sec)
            LEFT JOIN cpu_g cg USING (sec)
            ORDER BY m.sec;
            """,
        )

        openworld_stats = run_tp_query(
            tp_bin,
            session,
            f"""
            INCLUDE PERFETTO MODULE slices.with_context;
            WITH f AS (
              SELECT ts, LAG(ts) OVER (ORDER BY ts) AS prev_ts
              FROM thread_or_process_slice
              WHERE process_name = 'com.miHoYo.Yuanshen'
                AND name GLOB 'dequeueBuffer -*SurfaceView*Yuanshen*'
                AND ts >= trace_start() + {int(openworld_start_sec) * 1000000000}
            ),
            d AS (
              SELECT (ts - prev_ts) / 1e6 AS dt_ms
              FROM f
              WHERE prev_ts IS NOT NULL
            ),
            ranked AS (
              SELECT dt_ms, ROW_NUMBER() OVER (ORDER BY dt_ms) AS rn, COUNT(*) OVER () AS n
              FROM d
            )
            SELECT
              MAX(n) AS total_frames,
              ROUND(AVG(dt_ms), 2) AS avg_ms,
              ROUND(1000.0 / AVG(dt_ms), 2) AS avg_fps,
              ROUND(MAX(CASE WHEN rn = CAST(n*0.50 AS INT) THEN dt_ms END), 2) AS p50_ms,
              ROUND(MAX(CASE WHEN rn = CAST(n*0.95 AS INT) THEN dt_ms END), 2) AS p95_ms,
              ROUND(MAX(CASE WHEN rn = CAST(n*0.99 AS INT) THEN dt_ms END), 2) AS p99_ms,
              ROUND(MAX(dt_ms), 2) AS max_ms,
              SUM(CASE WHEN dt_ms > 40.0 THEN 1 ELSE 0 END) AS gt_40ms,
              SUM(CASE WHEN dt_ms > 50.0 THEN 1 ELSE 0 END) AS gt_50ms,
              SUM(CASE WHEN dt_ms > 100.0 THEN 1 ELSE 0 END) AS gt_100ms
            FROM ranked;
            """,
        )

        reclaim_by_proc = run_tp_query(
            tp_bin,
            session,
            """
            INCLUDE PERFETTO MODULE slices.with_context;
            SELECT
              process_name,
              COUNT(*) AS cnt,
              ROUND(SUM(dur)/1e6, 2) AS total_ms,
              ROUND(MAX(dur)/1e6, 2) AS max_ms
            FROM thread_or_process_slice
            WHERE name = 'mm_vmscan_direct_reclaim'
            GROUP BY process_name
            ORDER BY total_ms DESC
            LIMIT 12;
            """,
        )

        mem_counters = run_tp_query(
            tp_bin,
            session,
            """
            SELECT
              t.name,
              ROUND(MIN(c.value), 0) AS v_min,
              ROUND(MAX(c.value), 0) AS v_max,
              ROUND(MAX(c.value) - MIN(c.value), 0) AS delta
            FROM counter c
            JOIN counter_track t ON c.track_id = t.id
            WHERE t.name IN ('MemAvailable', 'SwapFree', 'pgscan_direct', 'pgsteal_direct', 'pgscan_kswapd', 'pgsteal_kswapd')
            GROUP BY t.name;
            """,
        )

        oom_adj = run_tp_query(
            tp_bin,
            session,
            """
            INCLUDE PERFETTO MODULE android.oom_adjuster;
            SELECT
              process_name,
              ROUND((ts - trace_start())/1e9, 2) AS t_s,
              ROUND(dur/1e9, 2) AS dur_s,
              score,
              bucket
            FROM android_oom_adj_intervals
            WHERE process_name IN ('com.mobiinfer.demo', 'com.miHoYo.Yuanshen')
            ORDER BY ts;
            """,
        )

        lmk_kills = run_tp_query(
            tp_bin,
            session,
            """
            INCLUDE PERFETTO MODULE android.memory.lmk;
            SELECT
              ROUND((ts - trace_start())/1e9, 2) AS t_s,
              process_name,
              oom_score_adj,
              kill_reason
            FROM android_lmk_events
            ORDER BY ts;
            """,
        )

        return {
            "per_second": per_second,
            "openworld_steady": openworld_stats[0] if openworld_stats else {},
            "direct_reclaim_by_process": reclaim_by_proc,
            "mem_counters": mem_counters,
            "oom_adj_intervals": oom_adj,
            "lmk_kills": lmk_kills,
        }
    finally:
        subprocess.run(
            [tp_bin, "server", "kill", session],
            capture_output=True,
            text=True,
            check=False,
        )


def compute_float_bounds(disp_w: int, disp_h: int) -> Tuple[int, int, int, int]:
    if disp_w > disp_h:
        # Landscape: place Genshin floating window cleanly at top-right so MobiInfer's
        # left prompt chip + bottom input bar remain unobstructed.
        left = int(disp_w * 0.58)
        top = 120
        right = disp_w - 100
        bottom = int(disp_h * 0.72)
    else:
        # Portrait: place Genshin floating window in the middle-lower band (48%..82% H)
        # so MobiInfer's welcome prompt chips (~32%..40% H) and bottom input bar stay clear.
        left = int(disp_w * 0.08)
        top = int(disp_h * 0.48)
        right = int(disp_w * 0.92)
        bottom = int(disp_h * 0.82)
    return left, top, right, bottom


def render_markdown_report(summary: Dict[str, Any]) -> str:
    lines: List[str] = []
    layout_label = (
        f"Top/Bottom Split-Screen (Genshin Top {int(summary.get('split_ratio', 0.4)*100)}% / MobiInfer Bottom {int((1-summary.get('split_ratio', 0.4))*100)}%)"
        if summary.get("layout") == "split"
        else "Floating Window (Genshin Floating over MobiInfer Fullscreen)"
    )
    lines.append("# Genshin + MobiInfer Simultaneous Enter-World Trace Report")
    lines.append("")
    lines.append(f"- **Timestamp**: `{summary['timestamp']}`")
    lines.append(f"- **Layout**: `{layout_label}`")
    lines.append(f"- **Device**: `{summary['device']}` (ADB port `{summary['adb_port']}`)")
    lines.append(f"- **Preload Qwen4 before Genshin**: `{summary['preload']}`")
    lines.append(f"- **Trace File**: `{summary['trace_path']}`")
    lines.append("")

    if summary.get("warmup_bench"):
        wb = summary["warmup_bench"]
        wt = wb.get("timings", {})
        lines.append("## 1. Standalone Warmup Baseline (Before Genshin)")
        lines.append(
            f"- **TTFT**: `{wb.get('ttft_ms')} ms` | **Prefill**: `{wt.get('prompt_per_second', 0):.2f} tok/s` | "
            f"**Decode**: `{wt.get('predicted_per_second', 0):.2f} tok/s` (`{wt.get('predicted_n', 0)}` tokens)"
        )
        lines.append("")

    cb = summary.get("collision_log", {})
    lines.append("## 2. Simultaneous Collision Summary (Prompt Fired → Genshin Enter World)")
    if cb.get("last_bench"):
        b = cb["last_bench"]
        t = b.get("timings", {})
        lines.append(
            f"- **MobiInfer Result**: TTFT `{b.get('ttft_ms')} ms`, Prefill `{t.get('prompt_per_second', 0):.2f} tok/s`, "
            f"**Decode `{t.get('predicted_per_second', 0):.2f} tok/s`** (`{t.get('predicted_n', 0)}` tokens, "
            f"draft accept `{t.get('draft_n_accepted', 0)}/{t.get('draft_n', 0)}`)"
        )
    else:
        lines.append(
            f"- **MobiInfer Result**: No final BENCH line captured (first_token_ms=`{cb.get('first_token_ms')}`)"
        )
    lines.append(
        f"- **MobiInfer SSD I/O**: `io={cb.get('io_mib_s_min')}..{cb.get('io_mib_s_max')} MiB/s`, "
        f"`realio avg={cb.get('realio_mib_s_avg')} MiB/s`"
    )
    lines.append(
        f"- **Elastic Slab Releases during collision**: `{len(cb.get('shrink_events', []))}` events, "
        f"total freed `{cb.get('total_freed_mib', 0)} MiB`"
    )
    lines.append(
        f"- **Process states during collision**: MobiInfer={summary.get('mid_mobi_state')}, "
        f"Genshin={summary.get('mid_genshin_state')}"
    )
    lines.append(
        f"- **Process states at end**: MobiInfer={summary.get('end_mobi_state')}, "
        f"Genshin={summary.get('end_genshin_state')}"
    )
    lines.append("")

    tp = summary.get("trace_analysis") or {}
    ow = tp.get("openworld_steady") or {}
    if ow:
        lines.append(
            f"## 3. Genshin Open-World Steady Phase (`t >= {summary['openworld_start_sec']}s`)"
        )
        lines.append(
            f"- **Frames**: `{ow.get('total_frames')}` | **Avg FPS**: `{ow.get('avg_fps')}` | "
            f"**P50/P95/P99/Max**: `{ow.get('p50_ms')} / {ow.get('p95_ms')} / {ow.get('p99_ms')} / {ow.get('max_ms')} ms`"
        )
        lines.append(
            f"- **Jank spikes**: `>40ms={ow.get('gt_40ms')}`, `>50ms={ow.get('gt_50ms')}`, `>100ms={ow.get('gt_100ms')}`"
        )
        lines.append("")

    reclaims = tp.get("direct_reclaim_by_process") or []
    lines.append("## 4. Direct Memory Reclaim & LMK Kills")
    lines.append(f"- **LMK Kills**: `{len(tp.get('lmk_kills') or [])}`")
    if reclaims:
        lines.append("| Process | Direct Reclaim Count | Total (ms) | Max (ms) |")
        lines.append("|---|---:|---:|---:|")
        for r in reclaims:
            lines.append(
                f"| `{r['process_name']}` | {r['cnt']} | {r['total_ms']} | {r['max_ms']} |"
            )
    else:
        lines.append("- **Direct Reclaim**: `0` events across entire trace.")
    lines.append("")

    per_sec = tp.get("per_second") or []
    if per_sec:
        lines.append("## 5. Second-by-Second Timeline")
        lines.append(
            "| sec | MemAvail (MiB) | Genshin FPS | Avg (ms) | Max (ms) | >50ms | >100ms | MobiInfer CPU (ms) | Genshin CPU (ms) |"
        )
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in per_sec:
            lines.append(
                f"| {row['sec']} | {row['min_avail_mib']} | {row['fps']} | {row['avg_ms']} | "
                f"{row['max_ms']} | {row['gt50']} | {row['gt100']} | {row['mobi_cpu_ms']} | {row['genshin_cpu_ms']} |"
            )
        lines.append("")

    return "\n".join(lines)


def wait_for_generation_done(adb: AdbClient, timeout_s: float) -> Tuple[bool, str]:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        logs = adb.read_logs()
        if "Assistant generation complete" in logs or "MiniCPM47 BENCH" in logs or "MoE runtime: BENCH" in logs:
            return True, logs
        time.sleep(1.0)
    return False, adb.read_logs()


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Automate Genshin (top 40% split or floating) + MobiInfer (bottom 60% split or fullscreen) enter-world Perfetto trace."
    )
    ap.add_argument(
        "-s",
        "--device",
        default=os.environ.get("ANDROID_SERIAL"),
        help="ADB device serial (default: $ANDROID_SERIAL or default connected device)",
    )
    ap.add_argument(
        "-P",
        "--adb-port",
        type=int,
        default=int(os.environ.get("ANDROID_ADB_SERVER_PORT") or "5037"),
        help="ADB server port (default: $ANDROID_ADB_SERVER_PORT or 5037)",
    )
    ap.add_argument(
        "--layout",
        choices=("split", "float"),
        default="split",
        help="Window layout: 'split' = top Genshin (40%%) + bottom MobiInfer (60%%) native split-screen (default); 'float' = Genshin floating over MobiInfer",
    )
    ap.add_argument(
        "--split-ratio",
        type=float,
        default=0.40,
        help="Height fraction for top Genshin pane in split layout (default: 0.40 -> Genshin 40%% / MobiInfer 60%%)",
    )
    ap.add_argument(
        "--out-dir",
        default=None,
        help="Output directory (default: build/genshin_test/<layout>_enter_<timestamp>)",
    )
    ap.add_argument(
        "--preload",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Pre-load Qwen4 Q2_K into RAM via one warmup turn before launching Genshin; default False (cold-start stress test)",
    )
    ap.add_argument(
        "--chip-text",
        default="斐波那契",
        help="Substring of MobiInfer welcome prompt chip to tap (default: 斐波那契)",
    )
    ap.add_argument(
        "--gate-wait",
        type=float,
        default=16.0,
        help="Seconds to wait for Genshin floating window to reach the '点击进入' gate (default: 16)",
    )
    ap.add_argument(
        "--enter-delay",
        type=float,
        default=1.2,
        help="Seconds after tapping MobiInfer prompt before tapping Genshin '点击进入' (default: 1.2)",
    )
    ap.add_argument(
        "--trace-duration",
        type=int,
        default=30,
        help="Perfetto trace duration in seconds (default: 30)",
    )
    ap.add_argument(
        "--openworld-start-sec",
        type=int,
        default=12,
        help="Trace second offset used to compute steady open-world FPS percentiles (default: 12)",
    )
    ap.add_argument(
        "--pan-camera",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Perform two camera pan swipes inside Genshin floating window once in open world (default: False; OriginOS may minimize floating window on wide swipes)",
    )
    ap.add_argument(
        "--trace-processor",
        default=None,
        help="Path to Perfetto trace_processor binary",
    )
    args = ap.parse_args()

    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        out_dir = (
            Path(__file__).resolve().parents[2] / "build" / "genshin_test"
            / f"{args.layout}_enter_{ts_tag}"
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    adb = AdbClient(args.device, args.adb_port)
    log(f"Output directory: {out_dir}")

    # Verify device connectivity
    dev_state = adb.run(["get-state"]).stdout.strip()
    if dev_state != "device":
        log(f"ERROR: device {args.device} (port {args.adb_port}) not ready (state='{dev_state}')")
        return 1

    # Keep existing processes and log buffers. Read only entries from each phase.
    adb.mark_log_start()

    # 2. Launch MobiInfer fullscreen
    log("Step 2/6: Launching MobiInfer fullscreen...")
    adb.shell(f"am start --windowingMode 1 -n {MOBI_ACT}")
    time.sleep(2.5)

    warmup_bench = None
    if args.preload:
        log(f"Warming up MobiInfer model by tapping chip matching '{args.chip_text}'...")
        chip = adb.find_node_center(text_contains=args.chip_text, retries=6)
        if not chip:
            log("ERROR: Could not find welcome prompt chip on MobiInfer screen.")
            adb.screencap(out_dir / "err_no_chip.png")
            return 2
        cx, cy, _ = chip
        adb.tap(cx, cy)
        ok, wlogs = wait_for_generation_done(adb, timeout_s=60.0)
        (out_dir / "warmup_logcat.txt").write_text(wlogs, encoding="utf-8")
        w_parsed = parse_bench_logs(wlogs)
        warmup_bench = w_parsed.get("last_bench")
        if ok and warmup_bench:
            wt = warmup_bench.get("timings", {})
            log(
                f"Warmup done: TTFT={warmup_bench['ttft_ms']}ms, "
                f"prefill={wt.get('prompt_per_second', 0):.2f} t/s, "
                f"decode={wt.get('predicted_per_second', 0):.2f} t/s, "
                f"MemAvail={adb.get_meminfo_mib().get('MemAvailable')} MiB"
            )
        else:
            log("WARNING: Warmup did not finish within 60s; continuing anyway.")

        # Open a clean New Chat so the welcome prompt chip is back on screen!
        log("Opening New Chat in MobiInfer so welcome prompt chip is ready...")
        menu = adb.find_node_center(resource_id=f"{MOBI_PKG}:id/btn_menu", retries=5)
        if menu:
            adb.tap(menu[0], menu[1])
            time.sleep(0.8)
            new_btn = adb.find_node_center(
                resource_id=f"{MOBI_PKG}:id/btn_new_conversation", retries=5
            )
            if new_btn:
                adb.tap(new_btn[0], new_btn[1])
                time.sleep(1.0)
            else:
                log("WARNING: btn_new_conversation not found; pressing BACK.")
                adb.shell("input keyevent KEYCODE_BACK")
        else:
            log("WARNING: btn_menu not found.")

    # Cache exact welcome prompt chip coordinates before Genshin floats on top
    chip = adb.find_node_center(text_contains=args.chip_text, retries=6)
    if not chip:
        log("ERROR: Welcome prompt chip not found before launching Genshin.")
        adb.screencap(out_dir / "err_no_chip_pre_genshin.png")
        return 3
    chip_x, chip_y, chip_bounds = chip
    mobi_task = adb.get_task_info(MOBI_PKG)
    disp_w = mobi_task["bounds"][2] if mobi_task else 1440
    disp_h = mobi_task["bounds"][3] if mobi_task else 3168
    log(
        f"MobiInfer ready (display={disp_w}x{disp_h}, chip '{args.chip_text}' at ({chip_x},{chip_y}) bounds={chip_bounds})"
    )
    adb.screencap(out_dir / "00_mobi_ready.png")

    # 3. Launch Genshin Impact in split-screen (top 40% Genshin / bottom 60% MobiInfer) or floating window
    adb.mark_log_start()
    if args.layout == "split":
        log(
            f"Step 3/6: Entering native top/bottom split-screen (Genshin top {int(args.split_ratio*100)}% / MobiInfer bottom {int((1-args.split_ratio)*100)}%)..."
        )
        # Start Genshin in floating mode (--windowingMode 5) first so it creates a live taskId
        # WITHOUT rotating the portrait display to landscape!
        adb.shell(f"am start --windowingMode 5 -n {GENSHIN_ACT} >/dev/null")
        time.sleep(2.5)
        genshin_task = adb.get_task_info(GENSHIN_PKG)
        mobi_task = adb.get_task_info(MOBI_PKG)
        if not genshin_task or not mobi_task:
            log(f"ERROR: Could not find both tasks for split-screen (mobi={mobi_task}, genshin={genshin_task})")
            return 4
        disp_w, disp_h = mobi_task["bounds"][2], mobi_task["bounds"][3]
        # Single clean moveToSideStage with position=0 puts Genshin on TOP and MobiInfer on BOTTOM in portrait!
        adb.shell(
            f"dumpsys activity service SystemUIService WMShell splitscreen moveToSideStage {genshin_task['task_id']} 0 >/dev/null"
        )
        time.sleep(2.0)
        genshin_task = adb.get_task_info(GENSHIN_PKG)
        mobi_task = adb.get_task_info(MOBI_PKG)
        if genshin_task and mobi_task:
            # Ensure Genshin is on TOP (lower y); if reversed, switchSplitPosition once.
            if genshin_task["bounds"][1] > mobi_task["bounds"][1]:
                adb.shell(
                    "dumpsys activity service SystemUIService WMShell splitscreen switchSplitPosition >/dev/null"
                )
                time.sleep(1.2)
                genshin_task = adb.get_task_info(GENSHIN_PKG)
                mobi_task = adb.get_task_info(MOBI_PKG)
            # Drag split divider from current middle to target split_ratio (e.g. 40% height)
            if disp_h > disp_w:
                cur_div_y = (genshin_task["bounds"][3] + mobi_task["bounds"][1]) // 2
                target_div_y = int(disp_h * args.split_ratio)
                if abs(cur_div_y - target_div_y) > 40:
                    adb.swipe(disp_w // 2, cur_div_y, disp_w // 2, target_div_y, 450)
                    time.sleep(1.2)
                    genshin_task = adb.get_task_info(GENSHIN_PKG)
                    mobi_task = adb.get_task_info(MOBI_PKG)
            log(
                f"Split-screen ready: Genshin(TOP)={genshin_task['bounds']}, MobiInfer(BOTTOM)={mobi_task['bounds']}"
            )
    else:
        log("Step 3/6: Launching Genshin Impact as floating window (--windowingMode 5)...")
        adb.shell(f"am start --windowingMode 5 -n {GENSHIN_ACT}")
        time.sleep(2.5)
        mobi_task = adb.get_task_info(MOBI_PKG)
        genshin_task = adb.get_task_info(GENSHIN_PKG)
        if mobi_task:
            disp_w, disp_h = mobi_task["bounds"][2], mobi_task["bounds"][3]
        if genshin_task:
            fl, ft, fr, fb = compute_float_bounds(disp_w, disp_h)
            adb.shell(f"am task resize {genshin_task['task_id']} {fl} {ft} {fr} {fb}")
            time.sleep(0.6)
            genshin_task = adb.get_task_info(GENSHIN_PKG)
            log(f"Resized Genshin floating task #{genshin_task['task_id']} to bounds={genshin_task['bounds']}")
        else:
            log("WARNING: Could not find Genshin taskId in 'am stack list'.")

    # Wait for Genshin to load up to the "点击进入" gate
    log(f"Waiting {args.gate_wait:.0f}s for Genshin to reach '点击进入' gate...")
    gate_deadline = time.time() + args.gate_wait
    while time.time() < gate_deadline:
        rem = int(gate_deadline - time.time())
        if rem > 0 and rem % 6 == 0:
            g_st = adb.get_proc_state(GENSHIN_PKG)
            m_st = adb.get_proc_state(MOBI_PKG)
            mem = adb.get_meminfo_mib()
            log(
                f"  gate wait ({rem}s left): Genshin RSS={g_st.get('rss_mib')} MiB, "
                f"MobiInfer adj={m_st.get('oom_score_adj')} freeze={m_st.get('cgroup_freeze')}, "
                f"MemAvail={mem.get('MemAvailable')} MiB"
            )
        time.sleep(1.0)

    # Refresh bounds & prompt chip coordinates
    orientation_changed = False
    mobi_task = adb.get_task_info(MOBI_PKG)
    genshin_task = adb.get_task_info(GENSHIN_PKG)
    if args.layout == "float" and mobi_task:
        new_w, new_h = mobi_task["bounds"][2], mobi_task["bounds"][3]
        if (new_w, new_h) != (disp_w, disp_h):
            disp_w, disp_h = new_w, new_h
            orientation_changed = True
            log(f"Orientation changed to {disp_w}x{disp_h}; re-positioning Genshin floating window...")
            if genshin_task:
                fl, ft, fr, fb = compute_float_bounds(disp_w, disp_h)
                adb.shell(f"am task resize {genshin_task['task_id']} {fl} {ft} {fr} {fb}")
                time.sleep(0.5)
                genshin_task = adb.get_task_info(GENSHIN_PKG)

    gate_logs = adb.read_logs()
    (out_dir / "gate_load_logcat.txt").write_text(gate_logs, encoding="utf-8")
    adb.screencap(out_dir / "01_gate_ready.png")

    if args.layout == "split" and mobi_task:
        # In split-screen, tap MobiInfer's non-clickable welcome banner area (~mt + 32% of pane height,
        # safely BELOW the clickable toolbar/model-selector at mt+100..320 and ABOVE the prompt chips!)
        # to focus MobiInfer without hiding Genshin or opening the model selector.
        ml, mt, mr, mb = mobi_task["bounds"]
        adb.tap(ml + (mr - ml) // 2, mt + int((mb - mt) * 0.30))
        time.sleep(0.35)
        chip_split = adb.find_node_center(text_contains=args.chip_text, retries=3, retry_sleep=0.3)
        if chip_split:
            chip_x, chip_y, chip_bounds = chip_split
            log(f"Split-screen MobiInfer chip '{args.chip_text}' at ({chip_x},{chip_y}) bounds={chip_bounds}")
        else:
            chip_x = ml + int((mr - ml) * 0.27)
            chip_y = mt + int((mb - mt) * 0.56)
            log(f"Split-screen fallback chip coordinate ({chip_x},{chip_y}) inside {mobi_task['bounds']}")
    elif orientation_changed:
        chip_now = adb.find_node_center(text_contains=args.chip_text, retries=2, retry_sleep=0.3)
        if chip_now:
            chip_x, chip_y, chip_bounds = chip_now
            log(f"Refreshed chip '{args.chip_text}' at ({chip_x},{chip_y}) bounds={chip_bounds}")
        else:
            if disp_w > disp_h:
                chip_x, chip_y = int(disp_w * 0.25), int(disp_h * 0.67)
            else:
                chip_x, chip_y = int(disp_w * 0.27), int(disp_h * 0.35)
            log(f"Orientation changed fallback chip tap coordinate ({chip_x},{chip_y}) for {disp_w}x{disp_h}")
    else:
        log(f"Keeping exact Step 2 chip '{args.chip_text}' coordinate ({chip_x},{chip_y}) bounds={chip_bounds}")

    if not genshin_task:
        log("ERROR: Genshin task disappeared before enter-world collision!")
        return 4

    gl, gt, gr, gb = genshin_task["bounds"]
    enter_x = (gl + gr) // 2
    enter_y = gt + int((gb - gt) * 0.65)
    log(
        f"Genshin bounds={genshin_task['bounds']} -> '点击进入' tap target=({enter_x},{enter_y})"
    )

    # 4. Prepare & start Perfetto trace RIGHT BEFORE firing prompt + entering world
    log(f"Step 4/6: Starting {args.trace_duration}s Perfetto trace...")
    cfg_path = out_dir / "perfetto_cfg.pbtx"
    cfg_path.write_text(
        PERFETTO_CONFIG_TEMPLATE.format(duration_ms=args.trace_duration * 1000),
        encoding="utf-8",
    )
    adb.run(["push", str(cfg_path), "/data/local/tmp/perfetto_float_enter.pbtx"], check=True)
    adb.mark_log_start()

    remote_trace = "/data/misc/perfetto-traces/genshin_float_enter.pftrace"
    pf_proc = adb.popen_shell(
        f"cat /data/local/tmp/perfetto_float_enter.pbtx | perfetto --txt -c - -o {remote_trace}"
    )
    t_trace_start = time.time()
    time.sleep(1.0)

    # 5. Fire MobiInfer prompt FIRST, then IMMEDIATELY float Genshin back on top and tap "点击进入"!
    log(f"Step 5/6: [t={time.time()-t_trace_start:.2f}s] Tapping MobiInfer prompt chip at ({chip_x},{chip_y})...")
    adb.tap(chip_x, chip_y)

    # Wait a short beat and verify MobiInfer actually started loading/generating.
    # On OriginOS, the first tap on the background fullscreen window may only dismiss
    # the floating window and focus MobiInfer; if so, tap the prompt chip cleanly now!
    time.sleep(0.6)
    early_log = adb.read_logs()
    if (
        "Sending user prompt" not in early_log
        and "MiniCPM47 request" not in early_log
        and "MoE runtime: request" not in early_log
        and "Loading model" not in early_log
        and "loadMiniCPM47Model" not in early_log
    ):
        log("  (First tap focused MobiInfer; tapping prompt chip cleanly now...)")
        chip_retry = adb.find_node_center(text_contains=args.chip_text, retries=2, retry_sleep=0.2)
        if chip_retry:
            chip_x, chip_y, _ = chip_retry
        adb.tap(chip_x, chip_y)
        time.sleep(max(0.4, args.enter_delay - 0.6))
    else:
        time.sleep(max(0.2, args.enter_delay - 0.6))

    if args.layout == "float":
        log(f"  [t={time.time()-t_trace_start:.2f}s] Bringing Genshin floating window back on top & tapping '点击进入' at ({enter_x},{enter_y})...")
        adb.shell(f"am start --windowingMode 5 -n {GENSHIN_ACT} >/dev/null")
        time.sleep(0.45)
    else:
        log(f"  [t={time.time()-t_trace_start:.2f}s] Tapping '点击进入' inside top split Genshin pane at ({enter_x},{enter_y})...")
    # Tap twice inside the Genshin canvas (0.35s apart) to guarantee '点击进入' registers cleanly
    adb.tap(enter_x, enter_y)
    time.sleep(0.35)
    adb.tap(enter_x, enter_y)

    # Mid-collision snapshot (~6s after tapping enter world)
    time.sleep(5.5)
    mid_mobi_state = adb.get_proc_state(MOBI_PKG)
    mid_genshin_state = adb.get_proc_state(GENSHIN_PKG)
    mid_mem = adb.get_meminfo_mib()
    log(
        f"  [t={time.time()-t_trace_start:.2f}s] Mid-collision: "
        f"MobiInfer(adj={mid_mobi_state.get('oom_score_adj')}, cpuset={mid_mobi_state.get('cpuset')}, freeze={mid_mobi_state.get('cgroup_freeze')}), "
        f"Genshin(RSS={mid_genshin_state.get('rss_mib')} MiB, adj={mid_genshin_state.get('oom_score_adj')}), "
        f"MemAvail={mid_mem.get('MemAvailable')} MiB"
    )
    adb.screencap(out_dir / "02_during_collision.png")

    # Optional camera pan inside Genshin floating window once open world is rendered
    if args.pan_camera:
        wait_until_pan = (t_trace_start + args.trace_duration - 8.0) - time.time()
        if wait_until_pan > 0:
            time.sleep(wait_until_pan)
        pan_y = gt + int((gb - gt) * 0.55)
        pan_x1 = gl + int((gr - gl) * 0.30)
        pan_x2 = gl + int((gr - gl) * 0.75)
        log(f"  [t={time.time()-t_trace_start:.2f}s] Panning camera inside Genshin floating window...")
        adb.swipe(pan_x1, pan_y, pan_x2, pan_y, 600)
        time.sleep(1.5)
        adb.swipe(pan_x2, pan_y, pan_x1, pan_y, 600)

    # Wait for Perfetto trace to complete
    log("Waiting for Perfetto trace to finish...")
    pf_out, pf_err = pf_proc.communicate(timeout=args.trace_duration + 30)
    if pf_proc.returncode != 0:
        log(f"ERROR: Perfetto exited {pf_proc.returncode}: {pf_err.strip()}")
        return 5
    log(f"Perfetto finished: {pf_err.strip().splitlines()[-1] if pf_err.strip() else 'OK'}")

    local_trace = out_dir / "collision.pftrace"
    adb.run(["pull", remote_trace, str(local_trace)], check=True, timeout=60.0)
    log(f"Pulled trace: {local_trace} ({local_trace.stat().st_size / (1024*1024):.1f} MB)")

    # Wait a bit longer if MobiInfer is still finishing its reply so we capture final BENCH tok/s
    done, coll_logs = wait_for_generation_done(adb, timeout_s=35.0)
    (out_dir / "collision_logcat.txt").write_text(coll_logs, encoding="utf-8")
    adb.screencap(out_dir / "03_after_collision.png")

    end_mobi_state = adb.get_proc_state(MOBI_PKG)
    end_genshin_state = adb.get_proc_state(GENSHIN_PKG)
    end_mem = adb.get_meminfo_mib()
    coll_parsed = parse_bench_logs(coll_logs)

    # 6. Run PerfettoSQL trace analysis
    log("Step 6/6: Running trace_processor analysis...")
    tp_bin = resolve_trace_processor(args.trace_processor)
    trace_analysis: Optional[Dict[str, Any]] = None
    if tp_bin:
        try:
            trace_analysis = analyze_perfetto_trace(
                tp_bin, local_trace, args.openworld_start_sec
            )
        except Exception as exc:
            log(f"WARNING: trace_processor analysis failed: {exc}")
    else:
        log("WARNING: trace_processor not found; skipping SQL trace analysis.")

    summary: Dict[str, Any] = {
        "timestamp": ts_tag,
        "layout": args.layout,
        "split_ratio": args.split_ratio,
        "device": args.device,
        "adb_port": args.adb_port,
        "preload": args.preload,
        "chip_text": args.chip_text,
        "enter_delay_s": args.enter_delay,
        "trace_duration_s": args.trace_duration,
        "openworld_start_sec": args.openworld_start_sec,
        "trace_path": str(local_trace),
        "warmup_bench": warmup_bench,
        "collision_generation_completed": done,
        "collision_log": coll_parsed,
        "mid_mobi_state": mid_mobi_state,
        "mid_genshin_state": mid_genshin_state,
        "mid_mem_mib": mid_mem,
        "end_mobi_state": end_mobi_state,
        "end_genshin_state": end_genshin_state,
        "end_mem_mib": end_mem,
        "trace_analysis": trace_analysis,
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report_path = out_dir / "report.md"
    report_md = render_markdown_report(summary)
    report_path.write_text(report_md, encoding="utf-8")

    log(f"DONE! Report saved to: {report_path}")
    print("\n" + "=" * 72)
    print(report_md)
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
