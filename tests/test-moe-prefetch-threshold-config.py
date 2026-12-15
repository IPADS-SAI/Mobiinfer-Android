#!/usr/bin/env python3
"""Production-path regression for LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS (Issue #28 B07).

Covers C03 (prefill prefetch decisions), C16 (requested vs parsed vs executed
threshold, unset/empty/invalid/0/256, independent processes) and C17 (fixed
model/input/greedy decode settings, with the greedy token and logits hash
recorded per configuration). Matching inputs and cache states must yield the
same greedy token across thresholds. Keep floating-point hashes for diagnosis
because the slot paths can differ at the bit level.

This test drives real production ``llama_decode`` with tiny deterministic
qwen3moe and qwen35moe fixtures generated from the repository's own gguf-py and
tools/moe/experts.py.  It compares independent processes for:
  * unset, empty, invalid ("abc"), explicit 0, explicit 256;
  * cold cache and warmed cache (one prior decode with LLAMA_MOE_PREFILL_WARM_ROWS);
  * fixed row counts and the 255/256/257 and 511/512/513 boundaries.
It deliberately does NOT re-test the pure parser helpers already pinned by
tests/test-moe-wt3-opt.cpp / tests/test-moe-config.cpp.  Instead it observes the
production decisions through prefetch submission counters, greedy tokens and,
when an instrumented production copy is supplied, the emitted decision lines at
the two reads in llama-graph.cpp and llama-moe-slot-prefill.cpp.

Standalone command from the repository root (no build files are modified):
    python3 tests/test-moe-prefetch-threshold-config.py --lib-dir /path/to/libllama/dir
Optional direct branch-line verification with an instrumented production copy
(see the T0033 evidence script; never the checked-in production tree):
    python3 tests/test-moe-prefetch-threshold-config.py \
        --lib-dir /path/to/libllama/dir \
        --instrumented-lib-dir /path/to/instrumented/libllama/dir \
        --log-dir /path/to/raw-logs
Dependencies: python3 + numpy + a C++17 compiler, all already used by the repo.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PROBE_SRC = r'''
#include "llama.h"
#include "ggml-backend.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

static uint64_t fnv1a(const float * p, int n) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < n; ++i) {
        uint32_t b;
        std::memcpy(&b, p + i, sizeof(b));
        for (int k = 0; k < 4; ++k) {
            h ^= (uint8_t)((b >> (8 * k)) & 255);
            h *= 1099511628211ULL;
        }
    }
    return h;
}

int main(int argc, char ** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s <model.gguf> <experts_dir> <rows> <warm:0|1>\n", argv[0]);
        return 2;
    }
    const char * model_path = argv[1];
    const char * experts = argv[2];
    const int rows = std::atoi(argv[3]);
    const bool warm = std::atoi(argv[4]) != 0;

    ggml_backend_load_all();
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.use_mmap = false;
    mp.use_extra_bufts = false;
    mp.moe_experts_path = experts;
    mp.moe_slot_bank = 8;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) { std::fprintf(stderr, "error: model load failed\n"); return 1; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = rows > 64 ? rows : 64;
    cp.n_ubatch = rows > 64 ? rows : 64;
    cp.n_threads = 2;
    cp.n_threads_batch = 2;
    cp.offload_kqv = false;
    cp.op_offload = false;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { std::fprintf(stderr, "error: ctx init failed\n"); llama_model_free(model); return 1; }
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    if (vocab != 32) {
        std::fprintf(stderr, "error: unexpected fixture vocab=%d\n", vocab);
        llama_free(ctx); llama_model_free(model); llama_backend_free(); return 1;
    }

    auto run_batch = [&](int n, llama_token tok, llama_pos pos0) -> int {
        llama_batch b = llama_batch_init(n, 0, 1);
        for (int i = 0; i < n; ++i) {
            b.token[i] = tok;
            b.pos[i] = pos0 + i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = (i == n - 1) ? 1 : 0;
        }
        b.n_tokens = n;
        int rc = llama_decode(ctx, b);
        llama_batch_free(b);
        return rc;
    };

    int pos = 0;
    if (warm) {
        int rc = run_batch(16, 2, pos);
        if (rc != 0) { std::fprintf(stderr, "error: warm decode rc=%d\n", rc); return 1; }
        pos += 16;
    }
    int rc = run_batch(rows, 1, pos);
    if (rc != 0) { std::fprintf(stderr, "error: target decode rc=%d\n", rc); return 1; }

    const float * logits = llama_get_logits_ith(ctx, -1);
    if (!logits) { std::fprintf(stderr, "error: null logits\n"); return 1; }
    int best = 0;
    float bestv = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < vocab; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) {
            std::fprintf(stderr, "error: non-finite logit at %d\n", i);
            llama_free(ctx); llama_model_free(model); llama_backend_free(); return 1;
        }
        if (i == 0 || v > bestv) { bestv = v; best = i; }
    }
    uint64_t h = fnv1a(logits, vocab);
    std::printf("rows=%d warm=%d greedy=%d logits_fn=%016llx unique=%lld miss=%lld full_rows_cfg=%d\n",
                rows, warm ? 1 : 0, best, (unsigned long long) h,
                (long long) llama_moe_total_unique(ctx),
                (long long) llama_moe_total_miss(ctx),
                (int) llama_moe_prefill_warm_rows(ctx));
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
'''


# ── tiny deterministic fixtures (mirrors b04-fixture / hotpath generators) ──
EMBD = 32
N_HEAD = 2
HEAD_DIM = EMBD // N_HEAD
N_HEAD_KV = 2
FF = 64
FF_EXP = 32
FF_SHEXP = 32
SSM_CONV = 4
SSM_STATE = 8
SSM_DT = 2
SSM_GROUP = 1
SSM_INNER = SSM_STATE * SSM_DT
VOCAB = 32
CTX = 2048
SEED = 4701
N_EXPERT = 8
N_USED = 2


def make_fixture(arch: str, layers: int, out_root: Path) -> tuple[Path, Path]:
    import numpy as np

    sys.path.insert(0, str(ROOT / "gguf-py"))
    import gguf  # noqa: E402

    out = out_root / arch
    out.mkdir(parents=True, exist_ok=True)
    model = out / "tiny-full.gguf"
    rng = np.random.default_rng(SEED)

    def normal(shape):
        return np.ascontiguousarray(rng.normal(0.0, 0.05, size=shape), dtype=np.float32)

    def ones(shape):
        return np.ascontiguousarray(np.ones(shape, dtype=np.float32), dtype=np.float32)

    w = gguf.GGUFWriter(str(model), arch)
    w.add_name(f"tiny-{arch}-fixture")
    w.add_context_length(CTX)
    w.add_embedding_length(EMBD)
    w.add_block_count(layers)
    w.add_feed_forward_length(FF)
    w.add_expert_feed_forward_length(FF_EXP)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_expert_count(N_EXPERT)
    w.add_expert_used_count(N_USED)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_dimension_count(HEAD_DIM)
    w.add_rope_freq_base(10000.0)
    w.add_tokenizer_model("none")
    w.add_vocab_size(VOCAB)
    if arch == "qwen35moe":
        w.add_expert_shared_feed_forward_length(FF_SHEXP)
        w.add_rope_dimension_sections([HEAD_DIM // 4] * 4)
        w.add_full_attention_interval(4)
        w.add_ssm_conv_kernel(SSM_CONV)
        w.add_ssm_inner_size(SSM_INNER)
        w.add_ssm_state_size(SSM_STATE)
        w.add_ssm_time_step_rank(SSM_DT)
        w.add_ssm_group_count(SSM_GROUP)

    tensors = [
        ("token_embd.weight", normal((VOCAB, EMBD))),
        ("output_norm.weight", ones((EMBD,))),
        ("output.weight", normal((VOCAB, EMBD))),
    ]
    for il in range(layers):
        p = f"blk.{il}."
        tensors.append((p + "attn_norm.weight", ones((EMBD,))))
        if arch == "qwen35moe":
            tensors.append((p + "post_attention_norm.weight", ones((EMBD,))))
            if (il + 1) % 4 != 0:
                key_dim = SSM_STATE * SSM_GROUP
                value_dim = SSM_STATE * SSM_DT
                conv_dim = key_dim * 2 + value_dim
                tensors += [
                    (p + "attn_qkv.weight", normal((key_dim * 2 + value_dim, EMBD))),
                    (p + "attn_gate.weight", normal((value_dim, EMBD))),
                    (p + "ssm_conv1d.weight", normal((conv_dim, SSM_CONV))),
                    (p + "ssm_dt.bias", normal((SSM_DT,))),
                    (p + "ssm_a", ones((SSM_DT,)) * -1.0),
                    (p + "ssm_beta.weight", normal((SSM_DT, EMBD))),
                    (p + "ssm_alpha.weight", normal((SSM_DT, EMBD))),
                    (p + "ssm_norm.weight", ones((SSM_STATE,))),
                    (p + "ssm_out.weight", normal((EMBD, value_dim))),
                ]
            else:
                tensors += [
                    (p + "attn_q.weight", normal((N_HEAD * 2 * HEAD_DIM, EMBD))),
                    (p + "attn_k.weight", normal((N_HEAD_KV * HEAD_DIM, EMBD))),
                    (p + "attn_v.weight", normal((N_HEAD_KV * HEAD_DIM, EMBD))),
                    (p + "attn_output.weight", normal((EMBD, N_HEAD * HEAD_DIM))),
                    (p + "attn_q_norm.weight", ones((HEAD_DIM,))),
                    (p + "attn_k_norm.weight", ones((HEAD_DIM,))),
                ]
            tensors += [
                (p + "ffn_gate_inp_shexp.weight", normal((EMBD,))),
                (p + "ffn_gate_shexp.weight", normal((FF_SHEXP, EMBD))),
                (p + "ffn_up_shexp.weight", normal((FF_SHEXP, EMBD))),
                (p + "ffn_down_shexp.weight", normal((EMBD, FF_SHEXP))),
            ]
        else:
            tensors += [
                (p + "attn_q.weight", normal((EMBD, EMBD))),
                (p + "attn_k.weight", normal((EMBD, EMBD))),
                (p + "attn_v.weight", normal((EMBD, EMBD))),
                (p + "attn_output.weight", normal((EMBD, EMBD))),
                (p + "attn_q_norm.weight", ones((HEAD_DIM,))),
                (p + "attn_k_norm.weight", ones((HEAD_DIM,))),
                (p + "ffn_norm.weight", ones((EMBD,))),
            ]
        tensors += [
            (p + "ffn_gate_inp.weight", normal((N_EXPERT, EMBD))),
            (p + "ffn_gate_exps.weight", normal((N_EXPERT, FF_EXP, EMBD))),
            (p + "ffn_up_exps.weight", normal((N_EXPERT, FF_EXP, EMBD))),
            (p + "ffn_down_exps.weight", normal((N_EXPERT, EMBD, FF_EXP))),
        ]
    for name, arr in tensors:
        w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    experts_dir = out / "experts"
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    subprocess.run(
        [sys.executable, "-B", str(ROOT / "tools" / "moe" / "experts.py"), "extract",
         "--model", str(model), "--out-dir", str(experts_dir)],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
    )
    return model, experts_dir


def compile_probe(lib_dir: Path, src_cpp: Path, out_bin: Path, cxx: str) -> None:
    subprocess.run(
        [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra",
         "-I", str(ROOT / "include"), "-I", str(ROOT / "ggml" / "include"),
         str(src_cpp), "-L", str(lib_dir),
         "-Wl,-rpath," + str(lib_dir), "-lllama", "-lggml", "-lggml-base",
         "-o", str(out_bin)],
        check=True,
    )


def base_env(lib_dir: Path, threshold: str | None) -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "LD_LIBRARY_PATH": str(lib_dir),
        "LLAMA_MOE_PREFILL_PREFETCH": "1",
        "LLAMA_MOE_PREFILL_BANKS": "2",
        "LLAMA_MOE_EXPERT_READY": "1",
        "LLAMA_MOE_DECODE_WINDOW": "2",
        "LLAMA_MOE_PREFILL_WARM_ROWS": "8",
        "LLAMA_MOE_VERIFY_SLOT": "1",
        "LLAMA_MOE_PREFILL_PREFETCH_TOPK": "1",
        "LLAMA_MOE_IO_THREADS": "2",
    }
    if threshold is not None:
        env["LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS"] = threshold
    return env


CFG_VALUE = {
    "unset": None,
    "empty": "",
    "invalid": "abc",
    "zero": "0",
    "256": "256",
}

RE_GREEDY = re.compile(r"rows=(\d+) warm=(\d+) greedy=(\d+) logits_fn=([0-9a-f]+) unique=(\d+) miss=(\d+) full_rows_cfg=(\d+)")
RE_SUB = re.compile(r"pf_submitted=(\d+)")


def parse_case(stdout: str, stderr: str, rows: int, warm: int) -> dict:
    m = RE_GREEDY.search(stdout)
    if not m:
        raise AssertionError(f"probe output missing summary: {stdout!r}")
    if int(m.group(1)) != rows or int(m.group(2)) != warm:
        raise AssertionError(f"probe echoed unexpected rows/warm: {stdout!r}")
    subs = set()
    for line in stderr.splitlines():
        if "prefill-accel-summary:" not in line:
            continue
        msub = RE_SUB.search(line)
        if msub:
            subs.add(int(msub.group(1)))
    if len(subs) > 1:
        raise AssertionError(f"inconsistent pf_submitted values in summary: {sorted(subs)}")
    graph = [line for line in stderr.splitlines() if line.startswith("[T0033][GRAPH]")]
    prefill = [line for line in stderr.splitlines() if line.startswith("[T0033][PREFILL]")]
    slot = [line for line in stderr.splitlines() if line.startswith("[T0033][SLOT]")]
    first = [line for line in stderr.splitlines() if line.startswith("[T0033][FIRST]")]
    greedy = int(m.group(3))
    if greedy < 0 or greedy >= VOCAB:
        raise AssertionError(f"probe returned out-of-range greedy token {greedy}")
    return {
        "greedy": greedy,
        "logits_fn": m.group(4),
        "unique": int(m.group(5)),
        "miss": int(m.group(6)),
        "full_rows_cfg": int(m.group(7)),
        "pf_submitted": next(iter(subs)) if subs else 0,
        "graph": graph,
        "prefill": prefill,
        "slot": slot,
        "first": first,
        "stderr": stderr,
        "stdout": stdout,
    }


def run_case(probe: Path, lib_dir: Path, model: Path, experts: Path,
             cfg: str, rows: int, warm: int, log_dir: Path | None, tag: str) -> dict:
    env = base_env(lib_dir, CFG_VALUE[cfg])
    proc = subprocess.run(
        [str(probe), str(model), str(experts), str(rows), str(warm)],
        env=env, text=True, capture_output=True, timeout=120,
    )
    if log_dir is not None:
        safe = f"{tag}_{cfg}_r{rows}_w{warm}"
        (log_dir / f"{safe}.out").write_text(proc.stdout, encoding="utf-8")
        (log_dir / f"{safe}.err").write_text(proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise AssertionError(
            f"probe failed rc={proc.returncode} tag={tag} cfg={cfg} rows={rows} warm={warm}\n"
            f"stderr:\n{proc.stderr[-4000:]}"
        )
    res = parse_case(proc.stdout, proc.stderr, rows, warm)
    res.update({"cfg": cfg, "rows": rows, "warm": warm, "tag": tag})
    return res


def expect(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def expect_same_greedy(model: str, rows: int, warm: int, cases: dict) -> None:
    tokens = {cfg: cases[cfg]["greedy"] for cfg in CFG_VALUE}
    expect(len(set(tokens.values())) == 1,
           f"{model} rows={rows} warm={warm} greedy tokens diverged by threshold: {tokens}")


def trace_lines_for(case: dict, prefix: str, rows: int, target: int | None = None) -> list[str]:
    lines = []
    for line in case[prefix]:
        if f" rows={rows} " not in line + " ":
            continue
        if target is not None and f"target={target} " not in line:
            continue
        lines.append(line)
    return lines


def run_instrumented_check(probe: Path, lib_dir: Path, fixtures: dict, log_dir: Path | None) -> None:
    tag = "instr"
    q3_model, q3_experts = fixtures["qwen3moe"]
    q35_model, q35_experts = fixtures["qwen35moe"]

    # qwen3moe never calls build_expert_lookahead's threshold branch; the slot
    # runtime prefill request builder receives lookahead_pred == nullptr, so its
    # threshold read is exercised directly.
    c = run_case(probe, lib_dir, q3_model, q3_experts, "unset", 512, 0, log_dir, tag)
    p = trace_lines_for(c, "prefill", 512, 1)
    expect(p and any("threshold=512 pred=null all=1" in x for x in p),
           f"qwen3moe unset rows512 expected prefill threshold=512 all=1, got {p}")
    expect(not c["graph"], "qwen3moe must not enter llama-graph.cpp threshold branch")
    expect(not c["slot"], "qwen3moe chained path must not hit llama-moe-slot.cpp step-3 read")

    c = run_case(probe, lib_dir, q3_model, q3_experts, "empty", 512, 0, log_dir, tag)
    p = trace_lines_for(c, "prefill", 512, 1)
    expect(p and any("threshold=512 pred=null all=1" in x for x in p),
           f"qwen3moe empty rows512 expected default threshold=512 all=1, got {p}")
    expect(not c["graph"], "qwen3moe empty must not enter llama-graph.cpp threshold branch")

    c = run_case(probe, lib_dir, q3_model, q3_experts, "zero", 512, 0, log_dir, tag)
    p = trace_lines_for(c, "prefill", 512, 1)
    expect(p and any("threshold=0 pred=null all=0" in x for x in p),
           f"qwen3moe explicit 0 expected prefill threshold=0 all=0, got {p}")

    c = run_case(probe, lib_dir, q3_model, q3_experts, "invalid", 512, 0, log_dir, tag)
    p = trace_lines_for(c, "prefill", 512, 1)
    expect(p and any("threshold=0 pred=null all=0" in x for x in p),
           f"qwen3moe invalid expected atoi->0 all=0, got {p}")

    c = run_case(probe, lib_dir, q3_model, q3_experts, "256", 256, 0, log_dir, tag)
    p = trace_lines_for(c, "prefill", 256, 1)
    expect(p and any("threshold=256 pred=null all=1" in x for x in p),
           f"qwen3moe explicit 256 at rows256 expected all=1, got {p}")

    # qwen35moe also enters the graph threshold decision in build_expert_lookahead.
    c = run_case(probe, lib_dir, q35_model, q35_experts, "unset", 256, 1, log_dir, tag)
    g = [x for x in trace_lines_for(c, "graph", 256) if "il=0 " in x]
    expect(g and any("threshold=512 warmed=1 gate_768=0 use_all=0" in x for x in g),
           f"qwen35moe warm rows256 unset expected graph use_all=0, got {g}")
    for target in (1, 2):
        p = trace_lines_for(c, "prefill", 256, target)
        expect(p and all("pred=nonnull" in x and "threshold=unread" in x for x in p),
               f"qwen35moe warm rows256 unset target={target} expected prediction path, got {p}")

    for cfg, thr in (("empty", 512), ("invalid", 0), ("zero", 0)):
        c = run_case(probe, lib_dir, q35_model, q35_experts, cfg, 256, 1, log_dir, tag)
        g = [x for x in trace_lines_for(c, "graph", 256) if "il=0 " in x]
        expect(g and any(f"threshold={thr} warmed=1 gate_768=0 use_all=0" in x for x in g),
               f"qwen35moe warm rows256 cfg={cfg} expected graph threshold={thr} use_all=0, got {g}")
        for target in (1, 2):
            p = trace_lines_for(c, "prefill", 256, target)
            expect(p and all("pred=nonnull" in x and "threshold=unread" in x for x in p),
                   f"qwen35moe warm rows256 cfg={cfg} target={target} expected prediction path, got {p}")

    c = run_case(probe, lib_dir, q35_model, q35_experts, "unset", 256, 0, log_dir, tag)
    g = [x for x in trace_lines_for(c, "graph", 256) if "il=0 " in x]
    expect(g and all("warmed=0 gate_768=0 use_all=0" in x for x in g),
           f"qwen35moe cold rows256 expected graph warmed=0 use_all=0, got {g}")
    for target in (1, 2):
        p = trace_lines_for(c, "prefill", 256, target)
        expect(p and all("pred=nonnull" in x for x in p),
               f"qwen35moe cold rows256 target={target} expected prediction path, got {p}")

    c = run_case(probe, lib_dir, q35_model, q35_experts, "256", 256, 1, log_dir, tag)
    g = [x for x in trace_lines_for(c, "graph", 256) if "il=0 " in x]
    expect(g and any("threshold=256 warmed=1 gate_768=0 use_all=1" in x for x in g),
           f"qwen35moe warm rows256 cfg256 expected graph use_all=1, got {g}")
    for target in (1, 2):
        p = trace_lines_for(c, "prefill", 256, target)
        expect(p and all("threshold=256 pred=null all=1" in x for x in p),
               f"qwen35moe warm rows256 cfg256 target={target} expected prefill all=1, got {p}")

    c = run_case(probe, lib_dir, q35_model, q35_experts, "unset", 512, 1, log_dir, tag)
    g = [x for x in trace_lines_for(c, "graph", 512) if "il=0 " in x]
    expect(g and any("threshold=512 warmed=1 gate_768=0 use_all=1" in x for x in g),
           f"qwen35moe warm rows512 unset expected graph use_all=1, got {g}")
    for target in (1, 2):
        p = trace_lines_for(c, "prefill", 512, target)
        expect(p and all("threshold=512 pred=null all=1" in x for x in p),
               f"qwen35moe warm rows512 unset target={target} expected prefill all=1, got {p}")

    c = run_case(probe, lib_dir, q35_model, q35_experts, "zero", 512, 1, log_dir, tag)
    g = [x for x in trace_lines_for(c, "graph", 512) if "il=0 " in x]
    expect(g and any("threshold=0 warmed=1 gate_768=0 use_all=0" in x for x in g),
           f"qwen35moe warm rows512 zero expected graph threshold=0 use_all=0, got {g}")
    for target in (1, 2):
        p = trace_lines_for(c, "prefill", 512, target)
        expect(p and all("pred=nonnull" in x and "threshold=unread" in x for x in p),
               f"qwen35moe warm rows512 zero target={target} expected prediction path, got {p}")

    c = run_case(probe, lib_dir, q35_model, q35_experts, "unset", 512, 0, log_dir, tag)
    g = [x for x in trace_lines_for(c, "graph", 512) if "il=0 " in x]
    expect(g and all("warmed=0 gate_768=0 use_all=0" in x for x in g),
           f"qwen35moe cold rows512 unset expected graph use_all=0, got {g}")

    c = run_case(probe, lib_dir, q35_model, q35_experts, "unset", 768, 0, log_dir, tag)
    g = [x for x in trace_lines_for(c, "graph", 768) if "il=0 " in x]
    expect(g and any("threshold=512 warmed=0 gate_768=1 use_all=1" in x for x in g),
           f"qwen35moe cold rows768 unset expected graph gate_768->use_all=1, got {g}")
    for target in (1, 2):
        p = trace_lines_for(c, "prefill", 768, target)
        expect(p and all("threshold=512 pred=null all=1" in x for x in p),
               f"qwen35moe cold rows768 unset target={target} expected prefill all=1, got {p}")

    c = run_case(probe, lib_dir, q35_model, q35_experts, "256", 255, 1, log_dir, tag)
    g = [x for x in trace_lines_for(c, "graph", 255) if "il=0 " in x]
    expect(g and any("threshold=256 warmed=1 gate_768=0 use_all=0" in x for x in g),
           f"qwen35moe warm rows255 cfg256 expected graph use_all=0, got {g}")
    for target in (1, 2):
        p = trace_lines_for(c, "prefill", 255, target)
        expect(p and all("pred=nonnull" in x and "threshold=unread" in x for x in p),
               f"qwen35moe warm rows255 cfg256 target={target} expected prediction path, got {p}")

    print("PASS: instrumented production-copy reads verified "
          "(llama-graph.cpp and llama-moe-slot-prefill.cpp; llama-moe-slot.cpp fallback read not hit)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lib-dir", default=os.environ.get("LLAMA_LIB_DIR", ""),
                    help="directory containing libllama/libggml shared libraries")
    ap.add_argument("--instrumented-lib-dir", default=os.environ.get("LLAMA_INSTRUMENTED_LIB_DIR", ""),
                    help="optional instrumented production-copy lib dir (emits [T0033] decision lines)")
    ap.add_argument("--cxx", default=os.environ.get("CXX", "g++"))
    ap.add_argument("--log-dir", default="", help="optional directory for raw probe stdout/stderr per case")
    ap.add_argument("--keep", action="store_true", help="keep temp fixtures/probe directory")
    args = ap.parse_args()

    if not args.lib_dir:
        ap.error("--lib-dir (or LLAMA_LIB_DIR) is required")
    lib_dir = Path(args.lib_dir).resolve()
    if not (lib_dir / "libllama.so").exists() and not list(lib_dir.glob("libllama.so.*")):
        ap.error(f"libllama not found in --lib-dir {lib_dir}")
    log_dir = Path(args.log_dir).resolve() if args.log_dir else None
    if log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)

    tmp_ctx = tempfile.TemporaryDirectory(prefix="t0033-prefetch-threshold-")
    tmp = Path(tmp_ctx.name)
    try:
        fixtures = {
            "qwen3moe": make_fixture("qwen3moe", 3, tmp / "fixtures"),
            "qwen35moe": make_fixture("qwen35moe", 4, tmp / "fixtures"),
        }
        probe_cpp = tmp / "probe.cpp"
        probe_cpp.write_text(PROBE_SRC, encoding="utf-8")
        probe = tmp / "probe-release"
        compile_probe(lib_dir, probe_cpp, probe, args.cxx)

        # ── C16/C03: fixed rows=256, independent processes, 5 configs × cold/warm ──
        print("== fixed rows=256, independent processes ==")
        for model_name in ("qwen3moe", "qwen35moe"):
            model, experts = fixtures[model_name]
            cold, warm = {}, {}
            for cfg in CFG_VALUE:
                cold[cfg] = run_case(probe, lib_dir, model, experts, cfg, 256, 0, log_dir, model_name)
                warm[cfg] = run_case(probe, lib_dir, model, experts, cfg, 256, 1, log_dir, model_name)
                for r in (cold[cfg], warm[cfg]):
                    print(f"{model_name} rows=256 cfg={cfg:<7} warm={r['warm']} "
                          f"greedy={r['greedy']} logits_fn={r['logits_fn']} pf_submitted={r['pf_submitted']} "
                          f"unique={r['unique']} miss={r['miss']}")

            expect_same_greedy(model_name, 256, 0, cold)
            expect_same_greedy(model_name, 256, 1, warm)
            if model_name == "qwen3moe":
                # Only the slot-prefill request-builder decision runs here.
                for cfg in ("unset", "empty", "invalid", "zero"):
                    expect(cold[cfg]["pf_submitted"] == 0,
                           f"qwen3moe cold rows256 cfg={cfg} should not prefetch-all, got {cold[cfg]['pf_submitted']}")
                    expect(warm[cfg]["pf_submitted"] == 0,
                           f"qwen3moe warm rows256 cfg={cfg} should not prefetch-all, got {warm[cfg]['pf_submitted']}")
                expect(cold["256"]["pf_submitted"] == N_EXPERT,
                       f"qwen3moe cold rows256 cfg=256 expected {N_EXPERT}, got {cold['256']['pf_submitted']}")
                expect(warm["256"]["pf_submitted"] == N_EXPERT,
                       f"qwen3moe warm rows256 cfg=256 expected {N_EXPERT}, got {warm['256']['pf_submitted']}")
            else:
                # qwen35moe: graph gate suppresses the decision while cold at rows<768.
                base_cold = {cfg: cold[cfg]["pf_submitted"] for cfg in CFG_VALUE}
                expect(len(set(base_cold.values())) == 1 and next(iter(base_cold.values())) < 2 * N_EXPERT,
                       f"qwen35moe cold rows256 expected identical non-all decisions, got {base_cold}")
                for cfg in ("unset", "empty", "invalid", "zero"):
                    expect(warm[cfg]["pf_submitted"] < 2 * N_EXPERT,
                           f"qwen35moe warm rows256 cfg={cfg} should stay below all-rows, "
                           f"got {warm[cfg]['pf_submitted']}")
                    expect(warm[cfg]["pf_submitted"] == warm["unset"]["pf_submitted"],
                           f"qwen35moe warm rows256 cfg={cfg} differs from unset: {warm[cfg]}")
                expect(warm["256"]["pf_submitted"] >= 2 * N_EXPERT,
                       f"qwen35moe warm rows256 cfg=256 expected both target layers all-rows, "
                       f"got {warm['256']['pf_submitted']}")

        # ── fixed rows=512: layer-0 early kick is unconditional (8 experts),
        # so the threshold decision is visible as +8 for the next MoE layer. ──
        print("== fixed rows=512 (layer-0 unconditional kick + threshold decision) ==")
        q3_model, q3_experts = fixtures["qwen3moe"]
        q35_model, q35_experts = fixtures["qwen35moe"]
        for model_name in ("qwen3moe", "qwen35moe"):
            model, experts = fixtures[model_name]
            for warm in (0, 1):
                results = {}
                for cfg in CFG_VALUE:
                    r = run_case(probe, lib_dir, model, experts, cfg, 512, warm, log_dir, model_name)
                    results[cfg] = r
                    print(f"{model_name} rows=512 cfg={cfg:<7} warm={warm} greedy={r['greedy']} "
                          f"logits_fn={r['logits_fn']} pf_submitted={r['pf_submitted']} "
                          f"unique={r['unique']} miss={r['miss']}")
                    if model_name == "qwen3moe":
                        # qwen3moe has no graph threshold branch; slot runtime read
                        # governs the next layer only. First-layer kick always adds 8.
                        if cfg in ("unset", "empty", "256"):
                            expect(r["pf_submitted"] == 2 * N_EXPERT,
                                   f"qwen3moe rows512 cfg={cfg} warm={warm} expected 8 first + 8 next, got {r['pf_submitted']}")
                        else:
                            expect(r["pf_submitted"] == N_EXPERT,
                                   f"qwen3moe rows512 cfg={cfg} warm={warm} expected only 8 first, got {r['pf_submitted']}")
                    else:
                        # qwen35moe cold rows512 is still below the 768 cold gate,
                        # so the graph threshold decision stays off for every config.
                        if warm == 0:
                            expect(r["pf_submitted"] < 2 * N_EXPERT,
                                   f"qwen35moe cold rows512 cfg={cfg} must stay under all-rows, got {r['pf_submitted']}")
                        elif cfg in ("unset", "empty", "256"):
                            expect(r["pf_submitted"] >= 2 * N_EXPERT,
                                   f"qwen35moe warm rows512 cfg={cfg} expected all-rows, got {r['pf_submitted']}")
                        else:
                            expect(r["pf_submitted"] < 2 * N_EXPERT,
                                   f"qwen35moe warm rows512 cfg={cfg} expected disabled, got {r['pf_submitted']}")
                expect_same_greedy(model_name, 512, warm, results)
                # Parse-equivalent configs must take the same production decision.
                summary = [results[c]["pf_submitted"] for c in CFG_VALUE]
                if model_name == "qwen3moe":
                    expect(results["unset"]["pf_submitted"] == results["empty"]["pf_submitted"] ==
                           results["256"]["pf_submitted"] == 2 * N_EXPERT,
                           f"qwen3moe rows512 warm={warm} default/256 decisions diverged: {summary}")
                    expect(results["invalid"]["pf_submitted"] == results["zero"]["pf_submitted"] ==
                           N_EXPERT,
                           f"qwen3moe rows512 warm={warm} invalid/zero decisions diverged: {summary}")
                elif warm == 0:
                    vals = {results[c]["pf_submitted"] for c in CFG_VALUE}
                    expect(len(vals) == 1 and next(iter(vals)) < 2 * N_EXPERT,
                           f"qwen35moe cold rows512 expected identical non-all decisions, got {summary}")
                else:
                    expect(results["unset"]["pf_submitted"] == results["empty"]["pf_submitted"] ==
                           results["256"]["pf_submitted"] and
                           results["unset"]["pf_submitted"] >= 2 * N_EXPERT,
                           f"qwen35moe warm rows512 default/256 decisions diverged: {summary}")
                    expect(results["invalid"]["pf_submitted"] == results["zero"]["pf_submitted"] and
                           results["invalid"]["pf_submitted"] < 2 * N_EXPERT,
                           f"qwen35moe warm rows512 invalid/zero decisions diverged: {summary}")

        # ── boundary rows: equality and adjacent rows ──
        print("== boundary rows (255/256/257 and 511/512/513, cold=768 gate) ==")
        checks = [
            # (model, cfg, rows, warm, expected predicate, label)
            ("qwen3moe", "256", 255, 0, lambda r: r["pf_submitted"] == 0, "explicit256 below"),
            ("qwen3moe", "256", 256, 0, lambda r: r["pf_submitted"] == N_EXPERT, "explicit256 equal"),
            ("qwen3moe", "256", 257, 0, lambda r: r["pf_submitted"] == N_EXPERT, "explicit256 above"),
            ("qwen3moe", "unset", 511, 0, lambda r: r["pf_submitted"] == 0, "default512 below"),
            ("qwen3moe", "unset", 512, 0, lambda r: r["pf_submitted"] == 2 * N_EXPERT, "default512 equal (+first kick)"),
            ("qwen3moe", "unset", 513, 0, lambda r: r["pf_submitted"] == 2 * N_EXPERT, "default512 above (+first kick)"),
            ("qwen35moe", "256", 255, 1, lambda r: r["pf_submitted"] < 2 * N_EXPERT, "warm explicit256 below"),
            ("qwen35moe", "256", 256, 1, lambda r: r["pf_submitted"] >= 2 * N_EXPERT, "warm explicit256 equal"),
            ("qwen35moe", "256", 257, 1, lambda r: r["pf_submitted"] >= 2 * N_EXPERT, "warm explicit256 above"),
            ("qwen35moe", "unset", 511, 1, lambda r: r["pf_submitted"] < 2 * N_EXPERT, "warm default512 below"),
            ("qwen35moe", "unset", 513, 1, lambda r: r["pf_submitted"] >= 2 * N_EXPERT, "warm default512 above"),
            ("qwen35moe", "unset", 768, 0, lambda r: r["pf_submitted"] >= 2 * N_EXPERT, "cold 768 gate overrides cache"),
            ("qwen35moe", "zero", 768, 0, lambda r: r["pf_submitted"] < 2 * N_EXPERT, "cold 768 disabled threshold"),
        ]
        for model_name, cfg, rows, warm, pred, label in checks:
            model, experts = fixtures[model_name]
            r = run_case(probe, lib_dir, model, experts, cfg, rows, warm, log_dir, model_name)
            print(f"{model_name} rows={rows} cfg={cfg:<7} warm={warm} greedy={r['greedy']} "
                  f"logits_fn={r['logits_fn']} pf_submitted={r['pf_submitted']} [{label}]")
            expect(pred(r), f"{model_name} {label} rows={rows} cfg={cfg} warm={warm} "
                            f"unexpected pf_submitted={r['pf_submitted']}")

        if args.instrumented_lib_dir:
            instr_dir = Path(args.instrumented_lib_dir).resolve()
            if not (instr_dir / "libllama.so").exists() and not list(instr_dir.glob("libllama.so.*")):
                ap.error(f"libllama not found in --instrumented-lib-dir {instr_dir}")
            instr_probe = tmp / "probe-instrumented"
            compile_probe(instr_dir, probe_cpp, instr_probe, args.cxx)
            run_instrumented_check(instr_probe, instr_dir, fixtures, log_dir)

        print("PASS: test-moe-prefetch-threshold-config "
              "(unset/empty/invalid/0/256, cold/warm, equality boundaries, fixed-input greedy tokens compared)")
        return 0
    finally:
        if args.keep:
            print(f"kept temp dir: {tmp}")
        else:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    sys.exit(main())
