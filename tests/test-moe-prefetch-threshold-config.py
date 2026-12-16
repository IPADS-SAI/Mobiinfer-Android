#!/usr/bin/env python3
"""Compare production MoE prefill outputs across prefetch configurations.

Run with --lib-dir <build>/bin. test-moe-wt3-opt checks the threshold policy.
The warm 4-expert cases from test-moe-prefetch-threshold.py share this runner.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gguf-py"))
import gguf  # noqa: E402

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
N_USED = 2


def make_fixture(arch: str, layers: int, experts: int, out_root: Path) -> tuple[Path, Path]:
    out = out_root / f"{arch}-{layers}L-{experts}E"
    out.mkdir(parents=True, exist_ok=True)
    model = out / "tiny-full.gguf"
    rng = np.random.default_rng(SEED)

    def normal(shape):
        return np.ascontiguousarray(rng.normal(0.0, 0.05, size=shape), dtype=np.float32)

    def ones(shape):
        return np.ascontiguousarray(np.ones(shape, dtype=np.float32), dtype=np.float32)

    # Hybrid memory requires both full attention and recurrent layers.
    attention_interval = 2 if layers == 3 else 4
    w = gguf.GGUFWriter(str(model), arch)
    w.add_name(f"tiny-{arch}-fixture")
    w.add_context_length(CTX)
    w.add_embedding_length(EMBD)
    w.add_block_count(layers)
    w.add_feed_forward_length(FF)
    w.add_expert_feed_forward_length(FF_EXP)
    w.add_head_count(N_HEAD)
    w.add_head_count_kv(N_HEAD_KV)
    w.add_expert_count(experts)
    w.add_expert_used_count(N_USED)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_dimension_count(HEAD_DIM)
    w.add_rope_freq_base(10000.0)
    w.add_tokenizer_model("none")
    w.add_vocab_size(VOCAB)
    if arch == "qwen35moe":
        w.add_expert_shared_feed_forward_length(FF_SHEXP)
        w.add_rope_dimension_sections([HEAD_DIM // 4] * 4)
        w.add_full_attention_interval(attention_interval)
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
            if (il + 1) % attention_interval != 0:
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
            (p + "ffn_gate_inp.weight", normal((experts, EMBD))),
            (p + "ffn_gate_exps.weight", normal((experts, FF_EXP, EMBD))),
            (p + "ffn_up_exps.weight", normal((experts, FF_EXP, EMBD))),
            (p + "ffn_down_exps.weight", normal((experts, EMBD, FF_EXP))),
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
        check=True, stdout=subprocess.DEVNULL, env=env,
    )
    return model, experts_dir


def compile_probe(lib_dir: Path, src_cpp: Path, out_bin: Path, cxx: str) -> None:
    subprocess.run(
        [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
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


def scenarios(arch: str, experts: int):
    # Every comparison starts with prefetch-all disabled on the same input.
    if experts == 4:
        for rows in (511, 512, 513):
            yield rows, True, (None,)
        return

    for warm in (False, True):
        for rows in (256, 512):
            yield rows, warm, (None, "", "abc", "256")
    warm = arch == "qwen35moe"
    for rows in (255, 257):
        yield rows, warm, ("256",)
    for rows in (511, 513):
        yield rows, warm, (None,)
    if warm:
        yield 768, False, (None,)


def check_prefill(probe: Path, lib_dir: Path, model: Path, pack: Path,
                  bank: int, rows: int, warm: bool, thresholds: tuple, logs: Path | None) -> None:
    reference = None
    for threshold in ("0", *thresholds):
        label = "default" if threshold is None else threshold or "empty"
        name = f"{model.parent.name}-rows{rows}-warm{int(warm)}-{label}"
        result = subprocess.run(
            [probe, model, pack, str(bank), str(rows), str(int(warm))],
            env=base_env(lib_dir, threshold), capture_output=True, text=True, timeout=60,
        )
        if logs:
            (logs / f"{name}.log").write_text(result.stderr + result.stdout, encoding="utf-8")
        if result.returncode:
            raise RuntimeError(f"{name} failed ({result.returncode})\n{result.stderr[-2000:]}")
        logits = np.asarray(result.stdout.split(), dtype=np.float32)
        if logits.shape != (VOCAB,) or not np.isfinite(logits).all():
            raise AssertionError(f"{name} missing or invalid logits")
        if reference is None:
            reference = logits
        if logits.argmax() != reference.argmax():
            raise AssertionError(f"{name} greedy {logits.argmax()} != disabled {reference.argmax()}")
        np.testing.assert_allclose(logits, reference, rtol=1e-4, atol=1e-5, err_msg=name)
    print(f"PASS {model.parent.name} rows={rows} warm={int(warm)} greedy={reference.argmax()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib-dir", default=os.environ.get("LLAMA_LIB_DIR"))
    parser.add_argument("--cxx", default=os.environ.get("CXX", "g++"))
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--keep", action="store_true", help="keep generated fixtures and probe")
    args = parser.parse_args()
    if not args.lib_dir:
        parser.error("--lib-dir or LLAMA_LIB_DIR is required")
    lib_dir = Path(args.lib_dir).resolve()
    if args.log_dir:
        args.log_dir.mkdir(parents=True, exist_ok=True)

    tmp = Path(tempfile.mkdtemp(prefix="moe-prefetch-"))
    try:
        probe = tmp / "probe"
        compile_probe(lib_dir, ROOT / "tests" / "test-moe-prefetch-threshold.cpp", probe, args.cxx)
        for arch, layers, experts in (("qwen3moe", 3, 8), ("qwen35moe", 4, 8),
                                      ("qwen3moe", 3, 4), ("qwen35moe", 3, 4)):
            model, pack = make_fixture(arch, layers, experts, tmp)
            for rows, warm, thresholds in scenarios(arch, experts):
                check_prefill(probe, lib_dir, model, pack, experts, rows, warm, thresholds, args.log_dir)
    finally:
        if args.keep:
            print(f"Fixtures and probe saved in {tmp}")
        else:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
