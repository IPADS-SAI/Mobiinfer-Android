#!/usr/bin/env python3
"""Warm-cache production probes for B07 prefill prefetch threshold 511/512/513.

Independent run command (repository root):

    PYTHONDONTWRITEBYTECODE=1 python3 -B tests/test-moe-prefetch-threshold.py \
      --lib-dir "$RELEASE_LIB" \
      --debug-lib-dir "$DEBUG_LIB" \
      --hotpath-data "$FIXTURE" \
      --work-dir "$WORK/build" \
      --out-dir "$WORK/logs"

The script only reads production source/library files and the read-only hotpath
fixture.  It builds a probe executable and a deterministic 3-layer qwen35moe
fixture in --work-dir, writes raw logs to --out-dir, and does not modify any
shared build file or production source.  It checks the existing #42/#43 pure
policy assertions (test-moe-wt3-opt) and records real production branch hits.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]

PROBE_CPP = r"""
#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

int g_probe_phase = 0;

namespace {
std::vector<std::string> g_nodes;
bool g_collect = false;

bool eval_cb(struct ggml_tensor * t, bool ask, void * /*ud*/) {
    if (ask && g_collect && t && t->name[0]) {
        g_nodes.emplace_back(t->name);
    }
    return true;
}

long read_proc_io(const char * key) {
    FILE * f = fopen("/proc/self/io", "r");
    if (!f) return -1;
    char line[256];
    long v = -1;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, key, strlen(key)) == 0) {
            char * p = strchr(line, ':');
            if (p) { v = strtol(p + 1, nullptr, 10); break; }
        }
    }
    fclose(f);
    return v;
}

void setenv_if(const char * k, const char * v) { setenv(k, v, 1); }

uint64_t logits_hash(const float * logits, int n) {
    if (!logits) return 0;
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < n; ++i) {
        uint32_t bits = 0;
        memcpy(&bits, logits + i, sizeof(bits));
        for (int b = 0; b < 4; ++b) {
            h ^= (bits >> (8 * b)) & 255u;
            h *= 1099511628211ULL;
        }
    }
    return h;
}

struct model_guard { llama_model * p = nullptr; ~model_guard(){ if (p) llama_model_free(p); } };
struct ctx_guard { llama_context * p = nullptr; ~ctx_guard(){ if (p) llama_free(p); } };

int decode_n(llama_context * ctx, const std::vector<llama_token> & toks, int start_pos, bool collect, int phase) {
    const int n = (int) toks.size();
    llama_batch batch = llama_batch_init(n, 0, 1);
    batch.n_tokens = n;
    for (int i = 0; i < n; ++i) {
        batch.token[i] = toks[(size_t) i];
        batch.pos[i] = start_pos + i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (i == n - 1) ? 1 : 0;
    }
    g_nodes.clear();
    g_collect = collect;
    g_probe_phase = phase;
    fprintf(stderr, "PROBE_PHASE_BEGIN phase=%d n=%d\n", phase, n);
    fflush(stderr);
    const int rc = llama_decode(ctx, batch);
    g_probe_phase = 0;
    g_collect = false;
    fprintf(stderr, "PROBE_PHASE_END phase=%d rc=%d\n", phase, rc);
    fflush(stderr);
    llama_batch_free(batch);
    return rc;
}

void summarize_nodes(const char * tag) {
    std::map<std::string,int> cnt;
    for (const auto & n : g_nodes) cnt[n]++;
    printf("nodes[%s] total=%zu", tag, g_nodes.size());
    for (const char * key : {"prefill_pf_logits", "prefill_pf_topk", "prefetch_router_logits", "prefetch_topk", "ffn_moe_logits", "ffn_moe_topk", "ffn_moe_slots"}) {
        int c = 0;
        for (const auto & kv : cnt) {
            if (kv.first.rfind(key, 0) == 0) c += kv.second;
        }
        printf(" %s=%d", key, c);
    }
    printf("\n");
}
} // namespace

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s MODEL EXPERTS WARM_ROWS TARGET_ROWS [SLOT_BANK]\n", argv[0]);
        return 2;
    }
    const char * model_path = argv[1];
    const char * experts = argv[2];
    const int warm_rows = atoi(argv[3]);
    const int target_rows = atoi(argv[4]);
    const int slot_bank = argc > 5 ? atoi(argv[5]) : 4;

    unsetenv("LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS");
    setenv_if("LLAMA_MOE_PREFILL_BANKS", "2");
    setenv_if("LLAMA_MOE_PREFILL_PREFETCH", "1");
    setenv_if("LLAMA_MOE_PREFILL_SPLIT", "0");
    setenv_if("LLAMA_MOE_EXPERT_READY", "1");
    setenv_if("LLAMA_MOE_PREFILL_WARM_ROWS", "8");
    setenv_if("LLAMA_MOE_DECODE_WINDOW", "4");
    setenv_if("LLAMA_MOE_WINDOW_MAX_ROWS", "1");
    setenv_if("LLAMA_MOE_LOOKAHEAD_PREFETCH", "0");
    setenv_if("LLAMA_MOE_IO_THREADS", "2");
    setenv_if("LLAMA_MOE_O_DIRECT", "0");
    setenv_if("LLAMA_MOE_PARK_WINDOW", "0");

    ggml_backend_load_all();
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.use_mmap = false;
    mp.use_extra_bufts = false;
    mp.moe_experts_path = experts;
    mp.moe_slot_bank = slot_bank;
    model_guard mg;
    mg.p = llama_model_load_from_file(model_path, mp);
    if (!mg.p) { fprintf(stderr, "model load failed\n"); return 1; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = std::max(warm_rows + 8, target_rows);
    cp.n_ubatch = cp.n_batch;
    cp.n_threads = 2;
    cp.n_threads_batch = 2;
    cp.offload_kqv = false;
    cp.op_offload = false;
    cp.cb_eval = eval_cb;
    cp.cb_eval_user_data = nullptr;
    ctx_guard cg;
    cg.p = llama_init_from_model(mg.p, cp);
    if (!cg.p) { fprintf(stderr, "context init failed\n"); return 1; }

    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(mg.p));
    std::vector<llama_token> toks((size_t) target_rows);
    for (int i = 0; i < target_rows; ++i) toks[(size_t) i] = (llama_token) (1 + (i % std::max(1, vocab - 1)));

    std::vector<llama_token> warm_toks((size_t) warm_rows);
    for (int i = 0; i < warm_rows; ++i) warm_toks[(size_t) i] = toks[(size_t) (i % target_rows)];

    int pos = 0;
    int rc = decode_n(cg.p, warm_toks, pos, false, 1);
    if (rc != 0) { fprintf(stderr, "warm decode failed rc=%d\n", rc); return 1; }
    pos += warm_rows;
    std::vector<llama_token> one = { toks[0] };
    rc = decode_n(cg.p, one, pos, false, 2);
    if (rc != 0) { fprintf(stderr, "drain decode failed rc=%d\n", rc); return 1; }
    pos += 1;

    const long rchar0 = read_proc_io("rchar");
    const long readb0 = read_proc_io("read_bytes");
    const int64_t unique0 = llama_moe_total_unique(cg.p);
    const int64_t miss0 = llama_moe_total_miss(cg.p);

    rc = decode_n(cg.p, toks, pos, true, 3);
    const long rchar1 = read_proc_io("rchar");
    const long readb1 = read_proc_io("read_bytes");
    const int64_t unique1 = llama_moe_total_unique(cg.p);
    const int64_t miss1 = llama_moe_total_miss(cg.p);
    if (rc != 0) { fprintf(stderr, "target decode failed rc=%d\n", rc); return 1; }

    const float * logits = llama_get_logits_ith(cg.p, -1);
    int best = -1;
    float bestv = -1e30f;
    if (logits) {
        for (int i = 0; i < vocab; ++i) {
            if (logits[i] > bestv) { bestv = logits[i]; best = i; }
        }
    }
    printf("RESULT target_rows=%d warm_rows=%d decode_rc=%d token=%d logits_hash=%016llx\n",
           target_rows, warm_rows, rc, best,
           (unsigned long long) logits_hash(logits, vocab));
    printf("COUNTERS delta_unique=%lld delta_miss=%lld total_unique=%lld total_miss=%lld rchar_delta=%ld read_bytes_delta=%ld\n",
           (long long) (unique1 - unique0), (long long) (miss1 - miss0),
           (long long) unique1, (long long) miss1,
           rchar1 - rchar0, readb1 - readb0);
    summarize_nodes("target");
    fprintf(stderr, "target_done rchar_delta=%ld prefetch_all_rows_env=%s warm_rows_api=%d\n",
            rchar1 - rchar0,
            getenv("LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS") ? getenv("LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS") : "<unset>",
            llama_moe_prefill_warm_rows(cg.p));
    return 0;
}
"""


def run(cmd: list[str], *, env: dict[str, str] | None = None, cwd: Path | None = None,
        timeout: int = 180) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(str(x) for x in cmd), flush=True)
    return subprocess.run(cmd, text=True, capture_output=True, env=env, cwd=cwd, timeout=timeout)


def save_log(out_dir: Path, name: str, text: str) -> None:
    (out_dir / name).write_text(text, encoding="utf-8")


def generate_qwen35_fixture(repo: Path, out_dir: Path) -> tuple[Path, Path]:
    """Write a deterministic 3-layer qwen35moe GGUF + extracted experts."""
    import numpy as np  # existing repository dependency

    gguf_py = repo / "gguf-py"
    if str(gguf_py) not in sys.path:
        sys.path.insert(0, str(gguf_py))
    import gguf

    out_dir.mkdir(parents=True, exist_ok=True)
    model = out_dir / "tiny-full.gguf"
    experts = out_dir / "experts"
    rng = np.random.default_rng(5163)
    EMB, HEAD, HD, FF, EFF, SHEFF, VOC = 32, 4, 8, 64, 8, 8, 32
    NEXP, USED, NL = 4, 2, 3

    w = gguf.GGUFWriter(str(model), "qwen35moe")
    w.add_name("tiny-qwen35moe-threshold-fixture")
    w.add_context_length(2048)
    w.add_embedding_length(EMB)
    w.add_block_count(NL)
    w.add_feed_forward_length(FF)
    w.add_expert_feed_forward_length(EFF)
    w.add_expert_shared_feed_forward_length(SHEFF)
    w.add_head_count(HEAD)
    w.add_head_count_kv(HEAD)
    w.add_expert_count(NEXP)
    w.add_expert_used_count(USED)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_dimension_count(HD)
    w.add_rope_dimension_sections([2, 2, 2, 2])
    w.add_rope_freq_base(10000.0)
    w.add_full_attention_interval(2)  # at least one recurrent layer for hybrid memory
    w.add_ssm_conv_kernel(4)
    w.add_ssm_inner_size(16)
    w.add_ssm_state_size(4)
    w.add_ssm_time_step_rank(4)
    w.add_ssm_group_count(2)
    w.add_tokenizer_model("none")
    w.add_vocab_size(VOC)

    def ones(shape):
        return np.ascontiguousarray(np.ones(shape, dtype=np.float32), dtype=np.float32)

    def zeros(shape):
        return np.ascontiguousarray(np.zeros(shape, dtype=np.float32), dtype=np.float32)

    def norm(shape):
        return np.ascontiguousarray(rng.normal(0.0, 0.05, shape), dtype=np.float32)

    tensors: list[tuple[str, np.ndarray]] = [
        ("token_embd.weight", ones((VOC, EMB))),
        ("output_norm.weight", ones((EMB,))),
        ("output.weight", norm((VOC, EMB))),
    ]
    for il in range(NL):
        p = f"blk.{il}."
        tensors += [
            (p + "attn_norm.weight", ones((EMB,))),
            (p + "post_attention_norm.weight", ones((EMB,))),
        ]
        recurrent = ((il + 1) % 2 != 0)
        if recurrent:
            tensors += [
                (p + "attn_qkv.weight", zeros((32, EMB))),
                (p + "attn_gate.weight", zeros((16, EMB))),
                (p + "ssm_conv1d.weight", zeros((32, 4))),
                (p + "ssm_dt.bias", zeros((4,))),
                (p + "ssm_a", zeros((4,))),
                (p + "ssm_beta.weight", zeros((4, EMB))),
                (p + "ssm_alpha.weight", zeros((4, EMB))),
                (p + "ssm_norm.weight", ones((4,))),
                (p + "ssm_out.weight", zeros((EMB, 16))),
            ]
        else:
            tensors += [
                (p + "attn_q.weight", zeros((HD * HEAD * 2, EMB))),
                (p + "attn_k.weight", zeros((HD * HEAD, EMB))),
                (p + "attn_v.weight", zeros((HD * HEAD, EMB))),
                (p + "attn_output.weight", zeros((EMB, HD * HEAD))),
                (p + "attn_q_norm.weight", ones((HD,))),
                (p + "attn_k_norm.weight", ones((HD,))),
            ]
        ginp = zeros((NEXP, EMB))
        # Deterministic routed experts 0 and 1: warm cache only populates those.
        ginp[0, :] = 1.0
        ginp[1, :] = 1.0
        tensors += [
            (p + "ffn_gate_inp_shexp.weight", zeros((EMB,))),
            (p + "ffn_gate_shexp.weight", zeros((SHEFF, EMB))),
            (p + "ffn_up_shexp.weight", zeros((SHEFF, EMB))),
            (p + "ffn_down_shexp.weight", zeros((EMB, SHEFF))),
            (p + "ffn_gate_inp.weight", ginp),
            (p + "ffn_gate_exps.weight", zeros((NEXP, EFF, EMB))),
            (p + "ffn_up_exps.weight", zeros((NEXP, EFF, EMB))),
            (p + "ffn_down_exps.weight", zeros((NEXP, EMB, EFF))),
        ]
    for name, arr in tensors:
        w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = run(
        [sys.executable, "-B", str(repo / "tools/moe/experts.py"), "extract",
         "--model", str(model), "--out-dir", str(experts), "--force"],
        env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError("fixture extraction failed: " + proc.stdout + proc.stderr)
    return model, experts


def generate_qwen3moe_fixture(repo: Path, out_dir: Path) -> tuple[Path, Path]:
    """Write a deterministic 3-layer qwen3moe GGUF + extracted experts.

    qwen3moe's graph does not call build_expert_lookahead; this fixture therefore
    exercises the slot-runtime build_prefill_pf_request else branch at 511 (false)
    and 512/513 (true), and provides a 3rd layer so last_prefill_layer >= 1.
    """
    import numpy as np

    gguf_py = repo / "gguf-py"
    if str(gguf_py) not in sys.path:
        sys.path.insert(0, str(gguf_py))
    import gguf

    out_dir.mkdir(parents=True, exist_ok=True)
    model = out_dir / "tiny-full.gguf"
    experts = out_dir / "experts"
    rng = np.random.default_rng(5163)
    EMB, HEAD, HD, FF, EFF, VOC = 32, 4, 8, 64, 8, 32
    NEXP, USED, NL = 4, 2, 3

    w = gguf.GGUFWriter(str(model), "qwen3moe")
    w.add_name("tiny-qwen3moe-3l-threshold-fixture")
    w.add_context_length(2048)
    w.add_embedding_length(EMB)
    w.add_block_count(NL)
    w.add_feed_forward_length(FF)
    w.add_expert_feed_forward_length(EFF)
    w.add_head_count(HEAD)
    w.add_head_count_kv(HEAD)
    w.add_expert_count(NEXP)
    w.add_expert_used_count(USED)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_dimension_count(HD)
    w.add_rope_freq_base(10000.0)
    w.add_tokenizer_model("none")
    w.add_vocab_size(VOC)

    def ones(shape):
        return np.ascontiguousarray(np.ones(shape, dtype=np.float32), dtype=np.float32)

    def zeros(shape):
        return np.ascontiguousarray(np.zeros(shape, dtype=np.float32), dtype=np.float32)

    def norm(shape):
        return np.ascontiguousarray(rng.normal(0.0, 0.05, shape), dtype=np.float32)

    gate_exps = zeros((NEXP, EFF, EMB))
    up_exps = zeros((NEXP, EFF, EMB))
    down_exps = zeros((NEXP, EMB, EFF))
    tensors: list[tuple[str, np.ndarray]] = [
        ("token_embd.weight", ones((VOC, EMB))),
        ("output_norm.weight", ones((EMB,))),
        ("output.weight", norm((VOC, EMB))),
    ]
    for il in range(NL):
        p = f"blk.{il}."
        ginp = zeros((NEXP, EMB))
        ginp[0, :] = 1.0
        ginp[1, :] = 1.0
        tensors += [
            (p + "attn_norm.weight", ones((EMB,))),
            (p + "attn_q.weight", zeros((EMB, EMB))),
            (p + "attn_k.weight", zeros((EMB, EMB))),
            (p + "attn_v.weight", zeros((EMB, EMB))),
            (p + "attn_output.weight", zeros((EMB, EMB))),
            (p + "attn_q_norm.weight", ones((HD,))),
            (p + "attn_k_norm.weight", ones((HD,))),
            (p + "ffn_norm.weight", ones((EMB,))),
            (p + "ffn_gate_inp.weight", ginp),
            (p + "ffn_gate_exps.weight", gate_exps),
            (p + "ffn_up_exps.weight", up_exps),
            (p + "ffn_down_exps.weight", down_exps),
        ]
    for name, arr in tensors:
        w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = run(
        [sys.executable, "-B", str(repo / "tools/moe/experts.py"), "extract",
         "--model", str(model), "--out-dir", str(experts), "--force"],
        env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError("qwen3moe fixture extraction failed: " + proc.stdout + proc.stderr)
    return model, experts


def parse_probe_result(stdout: str, stderr: str, rows: int) -> dict:
    result = {}
    m = re.search(r"RESULT target_rows=(\d+) warm_rows=(\d+) decode_rc=(-?\d+) token=(-?\d+) logits_hash=([0-9a-f]+)", stdout)
    if not m:
        raise AssertionError(f"missing RESULT for rows={rows}: {stdout!r}")
    result["target_rows"] = int(m.group(1))
    result["warm_rows"] = int(m.group(2))
    result["decode_rc"] = int(m.group(3))
    result["token"] = int(m.group(4))
    result["logits_hash"] = m.group(5)

    m = re.search(r"COUNTERS delta_unique=(-?\d+) delta_miss=(-?\d+) total_unique=(-?\d+) total_miss=(-?\d+) rchar_delta=(-?\d+) read_bytes_delta=(-?\d+)", stdout)
    if not m:
        raise AssertionError(f"missing COUNTERS for rows={rows}")
    result["counters"] = {
        "delta_unique": int(m.group(1)),
        "delta_miss": int(m.group(2)),
        "total_unique": int(m.group(3)),
        "total_miss": int(m.group(4)),
        "rchar_delta": int(m.group(5)),
        "read_bytes_delta": int(m.group(6)),
    }

    m = re.search(r"nodes\[target\] total=(\d+)(.*)", stdout)
    if not m:
        raise AssertionError(f"missing nodes[target] for rows={rows}")
    nodes = {"total": int(m.group(1))}
    for k, v in re.findall(r"(\w+)=(\d+)", m.group(2)):
        nodes[k] = int(v)
    result["nodes"] = nodes

    target_lines = sorted(set(
        line for line in stderr.splitlines()
        if f"prefill-accel-chunk: tok={rows} " in line
    ))
    target_log = {}
    if target_lines:
        line = target_lines[-1]
        for key in ("dec_ram_hits", "pf_submitted", "pf_hits"):
            mm = re.search(rf"{key}=(\d+)", line)
            if mm:
                target_log[key] = int(mm.group(1))
        target_log["line"] = line
    result["target_log"] = target_log
    m = re.search(r"target_done rchar_delta=(-?\d+) prefetch_all_rows_env=([^ ]+) warm_rows_api=(-?\d+)", stderr)
    result["env_unset"] = bool(m and m.group(2) == "<unset>")
    result["warm_rows_api"] = int(m.group(3)) if m else None
    return result


def make_gdb_script(src_dir: Path) -> str:
    g = src_dir / "llama-graph.cpp"
    p = src_dir / "llama-moe-slot-prefill.cpp"
    s = src_dir / "llama-moe-slot.cpp"
    def threshold_line(source: Path) -> int:
        matches = [i for i, line in enumerate(source.read_text().splitlines(), 1)
                   if "pf_all_rows = llama_moe_slot_runtime::prefill_prefetch_all_rows_threshold()" in line]
        if len(matches) != 1:
            raise RuntimeError(f"expected one threshold read in {source}, got {matches}")
        return matches[0]

    graph, prefill, slot = map(threshold_line, (g, p, s))
    lines = [
        "set pagination off",
        "set breakpoint pending on",
        "start",
        # Breakpoint 2: graph threshold read / decision
        f"break {g.name}:{graph + 0}",
        "condition 2 g_probe_phase == 3",
        "commands 2",
        "silent",
        'printf "G_READ n_tokens=%d\\n", ubatch.n_tokens',
        "continue",
        "end",
        f"break {g.name}:{graph + 4}",
        "condition 3 g_probe_phase == 3",
        "commands 3",
        "silent",
        'printf "G_DECIDE n_tokens=%d use_all=%d\\n", ubatch.n_tokens, use_all',
        "continue",
        "end",
        # Breakpoint 4/5: build_prefill_pf_request threshold branch
        f"break {p.name}:{prefill + 1}",
        "condition 4 g_probe_phase == 3",
        "commands 4",
        "silent",
        'printf "P_ELSE n_rows=%d pf_all_rows=%d pred=%p\\n", n_rows, pf_all_rows, lookahead_pred',
        "continue",
        "end",
        f"break {p.name}:{prefill + 2}",
        "condition 5 g_probe_phase == 3",
        "commands 5",
        "silent",
        'printf "P_ALL n_rows=%d pf_all_rows=%d\\n", n_rows, pf_all_rows',
        "continue",
        "end",
        # Breakpoint 6/7: process() non-chained threshold branch
        f"break {s.name}:{slot + 0}",
        "condition 6 g_probe_phase == 3",
        "commands 6",
        "silent",
        'printf "S_READ n_rows=%d\\n", n_rows',
        "continue",
        "end",
        f"break {s.name}:{slot + 2}",
        "condition 7 g_probe_phase == 3",
        "commands 7",
        "silent",
        'printf "S_ALL n_rows=%d pf_all_rows=%d\\n", n_rows, pf_all_rows',
        "continue",
        "end",
        "continue",
    ]
    return "\n".join(lines) + "\n"


def parse_gdb_hits(text: str) -> dict:
    hits = {
        "graph_read": [],
        "graph_decide": [],
        "prefill_else": [],
        "prefill_all": [],
        "slot_read": [],
        "slot_all": [],
    }
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("G_READ "):
            m = re.search(r"n_tokens=(\d+)", line)
            if m:
                hits["graph_read"].append(int(m.group(1)))
        elif line.startswith("G_DECIDE "):
            m = re.search(r"n_tokens=(\d+) use_all=(\d+)", line)
            if m:
                hits["graph_decide"].append({"n_tokens": int(m.group(1)), "use_all": int(m.group(2))})
        elif line.startswith("P_ELSE "):
            m = re.search(r"n_rows=(\d+) pf_all_rows=(\d+) pred=(\S+)", line)
            if m:
                hits["prefill_else"].append({"n_rows": int(m.group(1)), "pf_all_rows": int(m.group(2)), "pred": m.group(3)})
        elif line.startswith("P_ALL "):
            m = re.search(r"n_rows=(\d+) pf_all_rows=(\d+)", line)
            if m:
                hits["prefill_all"].append({"n_rows": int(m.group(1)), "pf_all_rows": int(m.group(2))})
        elif line.startswith("S_READ "):
            m = re.search(r"n_rows=(\d+)", line)
            if m:
                hits["slot_read"].append(int(m.group(1)))
        elif line.startswith("S_ALL "):
            m = re.search(r"n_rows=(\d+) pf_all_rows=(\d+)", line)
            if m:
                hits["slot_all"].append({"n_rows": int(m.group(1)), "pf_all_rows": int(m.group(2))})
    return hits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib-dir", type=Path, required=True)
    ap.add_argument("--debug-lib-dir", type=Path, required=True)
    ap.add_argument("--hotpath-data", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--warm-rows", type=int, default=16)
    args = ap.parse_args()

    repo = ROOT
    work = args.work_dir.resolve()
    out = args.out_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    summary: dict = {
        "repo": str(repo),
        "lib_dir": str(args.lib_dir),
        "debug_lib_dir": str(args.debug_lib_dir),
        "warm_rows": args.warm_rows,
        "policy": {},
        "release": {"qwen35moe": {}, "qwen3moe_3l": {}, "hotpath_qwen3moe_2l": {}},
        "gdb": {"qwen35moe": {}, "qwen3moe_3l": {}, "hotpath_qwen3moe_2l": {}},
        "missing": [],
    }

    # 1. Existing #42/#43 host policy/regression assertions (compiled from this source tree).
    policy_bin = work / "test-moe-wt3-opt"
    proc = run([
        "g++", "-std=c++17", "-O0",
        "-I", str(repo / "Android-App/MobiInfer-Android/app/src/main/cpp"),
        "-I", str(repo / "vendor"), "-pthread",
        str(repo / "tests/test-moe-wt3-opt.cpp"), "-o", str(policy_bin),
    ])
    save_log(out, "policy-build.log", proc.stdout + proc.stderr)
    if proc.returncode != 0:
        raise AssertionError("test-moe-wt3-opt build failed; see policy-build.log")
    proc = run([str(policy_bin)])
    save_log(out, "policy.log", proc.stdout + proc.stderr)
    if proc.returncode != 0 or "ALL WT-3 HOST TESTS PASSED!" not in proc.stdout:
        raise AssertionError("existing #42/#43 policy test failed; see policy.log")
    required_policy = (
        "[PASS] test_prefill_prefetch_all_rows_policy (511/512/513 & disable boundaries)",
        "[PASS] test_expand_predicted_experts_b08",
    )
    for line in required_policy:
        if line not in proc.stdout:
            raise AssertionError(f"missing existing policy assertion: {line}")
    summary["policy"] = {"rc": proc.returncode, "all_passed": True, "existing_policy_lines": list(required_policy)}

    # 2. Deterministic 3-layer qwen35moe fixture (hits build_expert_lookahead graph branch).
    q35_model, q35_experts = generate_qwen35_fixture(repo, work / "fixture-qwen35moe")
    q3_model, q3_experts = generate_qwen3moe_fixture(repo, work / "fixture-qwen3moe-3l")
    hot_model = args.hotpath_data / "tiny-full.gguf"
    hot_experts = args.hotpath_data / "experts"
    for p in (q35_model, q35_experts, q3_model, q3_experts, hot_model, hot_experts):
        if not p.exists():
            raise AssertionError(f"required fixture path missing: {p}")

    # 3. Compile the probe against the existing production shared library (no shared build edits).
    probe_src = work / "probe_threshold.cpp"
    probe_bin = work / "probe_threshold"
    probe_src.write_text(PROBE_CPP, encoding="utf-8")
    proc = run([
        "g++", "-std=c++17", "-O0", "-g3",
        "-I", str(repo / "include"), "-I", str(repo / "ggml/include"),
        str(probe_src),
        "-L", str(args.lib_dir), f"-Wl,-rpath,{args.lib_dir}",
        "-lllama", "-lggml", "-lggml-base",
        "-o", str(probe_bin),
    ])
    save_log(out, "probe-build.log", proc.stdout + proc.stderr)
    if proc.returncode != 0:
        raise AssertionError("probe build failed; see probe-build.log")

    env_release = os.environ.copy()
    env_release["LD_LIBRARY_PATH"] = str(args.lib_dir)
    env_release.pop("LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS", None)
    env_release["PYTHONDONTWRITEBYTECODE"] = "1"

    # 4. Release production probes at 511/512/513 rows under warm cache.
    fixtures = {
        "qwen35moe": (q35_model, q35_experts, 4),
        "qwen3moe_3l": (q3_model, q3_experts, 4),
        "hotpath_qwen3moe_2l": (hot_model, hot_experts, 4),
    }
    for fname, (model, experts, bank) in fixtures.items():
        for rows in (511, 512, 513):
            proc = run([
                str(probe_bin), str(model), str(experts), str(args.warm_rows), str(rows), str(bank),
            ], env=env_release)
            save_log(out, f"release-{fname}-{rows}.out", proc.stdout)
            save_log(out, f"release-{fname}-{rows}.err", proc.stderr)
            if proc.returncode != 0:
                raise AssertionError(f"release probe failed fixture={fname} rows={rows} rc={proc.returncode}")
            parsed = parse_probe_result(proc.stdout, proc.stderr, rows)
            summary["release"][fname][str(rows)] = parsed
            if not parsed["env_unset"]:
                raise AssertionError(f"LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS leaked for {fname}/{rows}")
            if parsed["decode_rc"] != 0:
                raise AssertionError(f"target decode failed for {fname}/{rows}")

    # Assertions on release production behavior.
    q35 = summary["release"]["qwen35moe"]
    assert q35["511"]["nodes"].get("prefill_pf_logits") == 1, "qwen35moe 511 must build graph prefill_pf_logits"
    assert q35["511"]["nodes"].get("prefill_pf_topk") == 1, "qwen35moe 511 must build graph prefill_pf_topk"
    for rows in (512, 513):
        assert q35[str(rows)]["nodes"].get("prefill_pf_logits", 0) == 0, f"qwen35moe {rows} must skip graph prefill_pf_logits"
        assert q35[str(rows)]["nodes"].get("prefill_pf_topk", 0) == 0, f"qwen35moe {rows} must skip graph prefill_pf_topk"
    assert q35["511"]["target_log"].get("pf_submitted", 0) < q35["512"]["target_log"].get("pf_submitted", 0), "qwen35moe 512 must prefetch more than 511"
    assert q35["511"]["target_log"].get("pf_submitted", 0) < q35["513"]["target_log"].get("pf_submitted", 0), "qwen35moe 513 must prefetch more than 511"
    q35_outs = {(q35[str(r)]["token"], q35[str(r)]["logits_hash"]) for r in (511, 512, 513)}
    assert len(q35_outs) == 1 and next(iter(q35_outs))[0] >= 0, "qwen35moe fixed output mismatch across threshold rows"

    q3 = summary["release"]["qwen3moe_3l"]
    for rows in (511, 512, 513):
        assert q3[str(rows)]["nodes"].get("prefill_pf_logits", 0) == 0, "qwen3moe graph has no prefill-prefetch node path"
        assert q3[str(rows)]["target_log"], f"missing prefill-accel-chunk log for qwen3moe_3l {rows}"
    assert q3["511"]["target_log"].get("pf_submitted", -1) == 0, "qwen3moe_3l 511 slot threshold must not submit"
    assert q3["512"]["target_log"].get("pf_submitted", 0) == 8, "qwen3moe_3l 512 must submit 4 all-row + 4 early-kick"
    assert q3["513"]["target_log"].get("pf_submitted", 0) == 8, "qwen3moe_3l 513 must submit 4 all-row + 4 early-kick"
    q3_outs = {(q3[str(r)]["token"], q3[str(r)]["logits_hash"]) for r in (511, 512, 513)}
    assert len(q3_outs) == 1 and next(iter(q3_outs))[0] >= 0, "qwen3moe_3l fixed output mismatch across threshold rows"

    hot = summary["release"]["hotpath_qwen3moe_2l"]
    for rows in (511, 512, 513):
        assert hot[str(rows)]["nodes"].get("prefill_pf_logits", 0) == 0, "qwen3moe has no graph prefill-prefetch node path"
        assert hot[str(rows)]["target_log"], f"missing prefill-accel-chunk log for hotpath {rows}"
    # 2-layer qwen3moe: last_prefill_layer=0, so build_prefill_pf_request is not reached for
    # layer+1; 512/513 only get prefetch_first_layer's early-kick (+4).
    assert hot["511"]["target_log"].get("pf_submitted", -1) == 0, "hotpath 511 must not submit prefetch"
    assert hot["512"]["target_log"].get("pf_submitted", 0) == 4, "hotpath 512 only early-kick submits 4"
    assert hot["513"]["target_log"].get("pf_submitted", 0) == 4, "hotpath 513 only early-kick submits 4"

    # 5. gdb line-hit probe on the frozen debug production library (read-only original library).
    gdb_bin = shutil.which("gdb")
    if not gdb_bin:
        summary["missing"].append("gdb unavailable: production branch line-hit counts not measured")
    else:
        src_dir = repo / "src"
        gdb_script = work / "branch-hits.gdb"
        gdb_script.write_text(make_gdb_script(src_dir), encoding="utf-8")
        env_debug = env_release.copy()
        env_debug["LD_LIBRARY_PATH"] = str(args.debug_lib_dir)
        for fname, (model, experts, bank) in fixtures.items():
            for rows in (511, 512, 513):
                proc = run([
                    gdb_bin, "-q", "-batch", "-x", str(gdb_script),
                    "--args", str(probe_bin), str(model), str(experts), str(args.warm_rows), str(rows), str(bank),
                ], env=env_debug, timeout=240)
                save_log(out, f"gdb-{fname}-{rows}.log", proc.stdout + proc.stderr)
                if proc.returncode != 0:
                    raise AssertionError(f"gdb probe failed fixture={fname} rows={rows} rc={proc.returncode}")
                hits = parse_gdb_hits(proc.stdout)
                summary["gdb"][fname][str(rows)] = hits

        gq35 = summary["gdb"]["qwen35moe"]
        assert [x["n_tokens"] for x in gq35["511"]["graph_decide"]] == [511]
        assert [x["use_all"] for x in gq35["511"]["graph_decide"]] == [0]
        assert len(gq35["511"]["graph_read"]) == 1
        assert gq35["511"]["prefill_else"] == []
        for rows in (512, 513):
            assert [x["n_tokens"] for x in gq35[str(rows)]["graph_decide"]] == [rows]
            assert [x["use_all"] for x in gq35[str(rows)]["graph_decide"]] == [1]
            assert len(gq35[str(rows)]["graph_read"]) == 1
            assert gq35[str(rows)]["prefill_else"] == [{"n_rows": rows, "pf_all_rows": 512, "pred": "(nil)"}]
            assert gq35[str(rows)]["prefill_all"] == [{"n_rows": rows, "pf_all_rows": 512}]

        gq3 = summary["gdb"]["qwen3moe_3l"]
        for rows in (511, 512, 513):
            assert gq3[str(rows)]["graph_read"] == [] and gq3[str(rows)]["graph_decide"] == []
        assert gq3["511"]["prefill_else"] == [{"n_rows": 511, "pf_all_rows": 512, "pred": "(nil)"}]
        assert gq3["511"]["prefill_all"] == []
        for rows in (512, 513):
            assert gq3[str(rows)]["prefill_else"] == [{"n_rows": rows, "pf_all_rows": 512, "pred": "(nil)"}]
            assert gq3[str(rows)]["prefill_all"] == [{"n_rows": rows, "pf_all_rows": 512}]

        ghot = summary["gdb"]["hotpath_qwen3moe_2l"]
        for rows in (511, 512, 513):
            assert ghot[str(rows)]["graph_read"] == [] and ghot[str(rows)]["graph_decide"] == []
            # 2-layer fixture: last_prefill_layer=0, no next-layer prefetch judgment is reached.
            assert ghot[str(rows)]["prefill_else"] == []
            assert ghot[str(rows)]["prefill_all"] == []
        summary["missing"].append(
            "hotpath_qwen3moe_2l: 2-layer fixture does not reach build_prefill_pf_request or graph branch; "
            "covered by qwen3moe_3l (slot judgment) and qwen35moe (graph branch)"
        )

        # Static guard for the unreachable second slot read site.
        hparams = (repo / "src/llama-hparams.h").read_text(encoding="utf-8")
        assert "#define LLAMA_MAX_EXPERTS 512" in hparams
        all_slot_hits = []
        for fname in summary["gdb"]:
            for rows in ("511", "512", "513"):
                all_slot_hits += summary["gdb"][fname][rows]["slot_read"]
                all_slot_hits += summary["gdb"][fname][rows]["slot_all"]
        assert all_slot_hits == [], "unexpected the non-chained slot branch hits with <=512 experts"
        summary["missing"].append(
            "production slot judgment llama-moe-slot.cpp: 0 hits in all runs (unreachable for n_expert<=512)"
        )
        summary["slot_process_non_chained"] = {
            "hits": 0,
            "status": "MISSING_UNREACHABLE",
            "reason": "LLAMA_MAX_EXPERTS=512 and prefill_pf_chained returns before the non-chained slot branch for n_expert<=512; split branch also returns",
        }

    save_log(out, "summary.json", json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    print("\n=== B07 warm-cache production probe summary ===")
    for fname in ("qwen35moe", "qwen3moe_3l", "hotpath_qwen3moe_2l"):
        for rows in (511, 512, 513):
            r = summary["release"][fname][str(rows)]
            nodes = r["nodes"]
            log = r["target_log"]
            print(
                f"{fname} rows={rows}: token={r['token']} hash={r['logits_hash']} "
                f"graph(prefill_pf_logits={nodes.get('prefill_pf_logits', 0)},"
                f"prefill_pf_topk={nodes.get('prefill_pf_topk', 0)}) "
                f"slot_log(pf_submitted={log.get('pf_submitted')},pf_hits={log.get('pf_hits')}) "
                f"read(delta_unique={r['counters']['delta_unique']},delta_miss={r['counters']['delta_miss']},"
                f"rchar={r['counters']['rchar_delta']},read_bytes={r['counters']['read_bytes_delta']})"
            )
            if summary["gdb"][fname]:
                h = summary["gdb"][fname][str(rows)]
                print(
                    f"  gdb: graph_read={h['graph_read']} graph_decide={h['graph_decide']} "
                    f"prefill_else={h['prefill_else']} prefill_all={h['prefill_all']} "
                    f"slot_read={h['slot_read']} slot_all={h['slot_all']}"
                )
    if "slot_process_non_chained" in summary:
        print(f"slot_process_non_chained: hits={summary['slot_process_non_chained']['hits']} "
              f"status={summary['slot_process_non_chained']['status']} ({summary['slot_process_non_chained']['reason']})")
    if summary["missing"]:
        print("MISSING/缺测:")
        for item in sorted(set(summary["missing"])):
            print(" -", item)
    print("ALL B07 THRESHOLD PROBES PASSED (production branch miss recorded above if any)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
