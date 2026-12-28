#!/usr/bin/env python3
"""Unified Accuracy & Lossless Parity Benchmark Suite for MobiInfer.

Covers three complementary benchmark families plus speculative/quantization parity:
  1. LongBench (long-context real-world tasks, 4K-16K input, natural-EOS output):
     - gov_report      (EN government report summarization, ROUGE-L)
     - vcsum           (ZH meeting transcript summarization, ROUGE-L)
     - multifieldqa_en (EN long-document QA, QA F1)
     - multifieldqa_zh (ZH long-document QA, QA F1)
     - repobench_p     (Repository-level code completion, Edit Similarity)
  2. RULER (deterministic long-context stress, 4K/8K/16K/32K, zero external deps):
     - ruler_niah_mk   (Multi-Key Needle-in-a-Haystack)
     - ruler_niah_mv   (Multi-Value Needle-in-a-Haystack)
     - ruler_vt        (Multi-hop Variable Tracking)
     - ruler_fwe       (Frequent Words Extraction)
  3. Reasoning & Coding (short input, long CoT / code generation with generous EOS cap):
     - gsm8k           (Grade-school math, Pass@1)
     - math500         (Competition math, Pass@1)
     - humaneval       (Python synthesis with sandboxed unit tests, Pass@1)
     - ceval / mmlu    (Optional bilingual multiple-choice knowledge check)

Works against any OpenAI-compatible HTTP endpoint (llama-server on GPU/CPU or
the MobiInfer Android Local API via `adb forward`).
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import difflib
import hashlib
import json
import math
import os
import random
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Task registry & generous natural-EOS generation ceilings
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TaskSpec:
    name: str
    suite: str
    language: str
    metric: str
    default_limit: int
    default_max_tokens: int
    description: str


TASK_REGISTRY: Dict[str, TaskSpec] = {
    # Suite 1: LongBench (real-world long-context summarization, QA, code)
    "gov_report": TaskSpec(
        "gov_report", "longbench", "en", "rouge_l", 50, 1024,
        "LongBench GovReport EN long-document summarization (4K-12K in)",
    ),
    "vcsum": TaskSpec(
        "vcsum", "longbench", "zh", "rouge_l", 50, 1024,
        "LongBench VCSUM ZH meeting transcript summarization (4K-16K in)",
    ),
    "multifieldqa_en": TaskSpec(
        "multifieldqa_en", "longbench", "en", "qa_f1", 50, 512,
        "LongBench MultiFieldQA-EN long-document QA",
    ),
    "multifieldqa_zh": TaskSpec(
        "multifieldqa_zh", "longbench", "zh", "qa_f1", 50, 512,
        "LongBench MultiFieldQA-ZH long-document QA",
    ),
    "repobench_p": TaskSpec(
        "repobench_p", "longbench", "code", "edit_sim", 50, 256,
        "LongBench RepoBench-P cross-file code completion",
    ),
    # Suite 2: RULER (deterministic multi-length precision stress)
    "ruler_niah_mk": TaskSpec(
        "ruler_niah_mk", "ruler", "en", "exact_recall", 20, 192,
        "RULER Multi-Key NIAH (4 distractors, exact key retrieval)",
    ),
    "ruler_niah_mv": TaskSpec(
        "ruler_niah_mv", "ruler", "en", "multi_recall", 20, 192,
        "RULER Multi-Value NIAH (4 dispersed values for one key)",
    ),
    "ruler_vt": TaskSpec(
        "ruler_vt", "ruler", "en", "multi_recall", 20, 192,
        "RULER Variable Tracking (5-hop pointer chain across context)",
    ),
    "ruler_fwe": TaskSpec(
        "ruler_fwe", "ruler", "en", "multi_recall", 20, 192,
        "RULER Frequent Words Extraction (top-3 codeword aggregation)",
    ),
    # Suite 3: Reasoning & Coding (generous natural-EOS ceilings)
    "gsm8k": TaskSpec(
        "gsm8k", "reasoning", "en", "pass@1", 200, 2048,
        "GSM8K grade-school math (natural EOS, 2048 cap)",
    ),
    "math500": TaskSpec(
        "math500", "reasoning", "en", "pass@1", 100, 4096,
        "MATH-500 competition math (natural EOS, 4096 cap)",
    ),
    "humaneval": TaskSpec(
        "humaneval", "reasoning", "code", "pass@1", 164, 1024,
        "HumanEval-164 Python synthesis (sandboxed execution)",
    ),
    "ceval": TaskSpec(
        "ceval", "reasoning", "zh", "accuracy", 200, 32,
        "C-Eval Chinese knowledge multiple-choice",
    ),
    "mmlu": TaskSpec(
        "mmlu", "reasoning", "en", "accuracy", 200, 32,
        "MMLU English knowledge multiple-choice",
    ),
}

SUITE_TASKS: Dict[str, List[str]] = {
    "longbench": ["gov_report", "vcsum", "multifieldqa_en", "multifieldqa_zh", "repobench_p"],
    "ruler": ["ruler_niah_mk", "ruler_niah_mv", "ruler_vt", "ruler_fwe"],
    "reasoning": ["gsm8k", "math500", "humaneval"],
    "knowledge": ["ceval", "mmlu"],
    "all": [
        "gov_report", "vcsum", "multifieldqa_en", "multifieldqa_zh", "repobench_p",
        "ruler_niah_mk", "ruler_niah_mv", "ruler_vt", "ruler_fwe",
        "gsm8k", "math500", "humaneval", "ceval", "mmlu",
    ],
}

# ---------------------------------------------------------------------------
# Text normalization & scoring utilities (zero heavy dependencies)
# ---------------------------------------------------------------------------

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]")
_PUNCT_RE = re.compile(r"[^\w\s\u4e00-\u9fff]", re.UNICODE)
_EN_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> (or template-prefilled ...</think>) reasoning blocks."""
    if "</think>" in text:
        if "<think>" in text:
            cleaned = _THINK_BLOCK_RE.sub("", text).strip()
        else:
            cleaned = text.rsplit("</think>", 1)[-1].strip()
        if cleaned:
            return cleaned
    return text.strip()


def tokenize_bilingual(text: str, lang: str = "auto") -> List[str]:
    """Tokenize into CJK single characters and lowercase ASCII/Latin words."""
    text = strip_thinking(text).lower()
    text = _PUNCT_RE.sub(" ", text)
    if lang == "en":
        text = _EN_ARTICLES_RE.sub(" ", text)
    tokens: List[str] = []
    for chunk in text.split():
        buf: List[str] = []
        for ch in chunk:
            if _CJK_RE.match(ch):
                if buf:
                    tokens.append("".join(buf))
                    buf = []
                tokens.append(ch)
            else:
                buf.append(ch)
        if buf:
            tokens.append("".join(buf))
    return tokens


def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    """Memory-efficient O(min(m, n)) LCS length."""
    if not a or not b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for x in a:
        curr = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            if x == y:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    return prev[-1]


def score_rouge_l(pred: str, refs: Sequence[str], lang: str = "en") -> float:
    """Compute max ROUGE-L F1 across reference summaries in [0.0, 1.0]."""
    p_toks = tokenize_bilingual(pred, lang=lang)
    if not p_toks or not refs:
        return 0.0
    # Bound token sequence length to keep O(m*n) fast on very long outputs.
    p_toks = p_toks[:1200]
    best = 0.0
    for ref in refs:
        r_toks = tokenize_bilingual(ref, lang=lang)[:1200]
        if not r_toks:
            continue
        lcs = _lcs_length(p_toks, r_toks)
        if lcs == 0:
            continue
        prec = lcs / len(p_toks)
        rec = lcs / len(r_toks)
        f1 = 2.0 * prec * rec / (prec + rec)
        if f1 > best:
            best = f1
    return best


def score_qa_f1(pred: str, refs: Sequence[str], lang: str = "en") -> float:
    """Compute max bilingual token-overlap F1 across ground-truth answers."""
    p_toks = tokenize_bilingual(pred, lang=lang)
    if not p_toks or not refs:
        return 0.0
    p_counts = collections.Counter(p_toks)
    best = 0.0
    for ref in refs:
        r_toks = tokenize_bilingual(ref, lang=lang)
        if not r_toks:
            continue
        r_counts = collections.Counter(r_toks)
        common = sum((p_counts & r_counts).values())
        if common == 0:
            continue
        prec = common / len(p_toks)
        rec = common / len(r_toks)
        f1 = 2.0 * prec * rec / (prec + rec)
        if f1 > best:
            best = f1
    return best


def _extract_first_code_line(text: str) -> str:
    text = strip_thinking(text)
    if "```" in text:
        parts = text.split("```")
        if len(parts) >= 2:
            block = parts[1]
            # Strip optional language tag on first line
            lines = block.splitlines()
            if lines and re.fullmatch(r"[A-Za-z0-9_+-]{1,16}", lines[0].strip()):
                lines = lines[1:]
            text = "\n".join(lines)
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("//") or s.startswith("/*"):
            continue
        return s
    return text.strip()


def score_edit_sim(pred: str, refs: Sequence[str]) -> float:
    """Compute normalized edit similarity (RepoBench-P convention)."""
    p_line = _extract_first_code_line(pred)
    if not p_line or not refs:
        return 0.0
    best = 0.0
    for ref in refs:
        r_line = _extract_first_code_line(ref)
        if not r_line:
            continue
        sim = difflib.SequenceMatcher(None, p_line, r_line).ratio()
        if sim > best:
            best = sim
    return best


def score_multi_recall(pred: str, expected_items: Sequence[str]) -> float:
    """Fraction of expected target strings present in prediction (case-insensitive)."""
    if not expected_items:
        return 0.0
    hay = strip_thinking(pred).lower()
    hits = sum(1 for item in expected_items if str(item).lower() in hay)
    return hits / len(expected_items)


def _extract_last_boxed(text: str) -> Optional[str]:
    """Extract content of the last balanced \\boxed{...} expression."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out: List[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def _strip_outer_parens(s: str) -> str:
    s = s.strip()
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        depth = 0
        balanced = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    balanced = False
                    break
        if balanced and depth == 0:
            s = s[1:-1].strip()
        else:
            break
    return s


def _normalize_number(raw: str) -> Optional[float]:
    s = _strip_outer_parens(raw.strip().replace(",", "").replace("$", "").replace("%", "").rstrip("."))
    # Handle simple rational a/b, (a)/(b), or -(a)/(b)
    frac_m = re.fullmatch(
        r"(-?)\s*\(?\s*(-?\d+(?:\.\d+)?)\s*\)?\s*/\s*\(?\s*(-?\d+(?:\.\d+)?)\s*\)?",
        s,
    )
    if frac_m:
        sign = -1.0 if frac_m.group(1) == "-" else 1.0
        denom = float(frac_m.group(3))
        return sign * float(frac_m.group(2)) / denom if denom != 0 else None
    try:
        return float(s)
    except ValueError:
        return None


def extract_gsm8k_answer(text: str) -> Optional[str]:
    cleaned = strip_thinking(text)
    m = re.search(r"####\s*([^\n]+)", cleaned)
    if m:
        return m.group(1).strip()
    boxed = _extract_last_boxed(cleaned)
    if boxed:
        return boxed
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", cleaned)
    return nums[-1] if nums else None


def score_gsm8k(pred: str, gold: str) -> float:
    g_raw = extract_gsm8k_answer(gold) or gold
    p_raw = extract_gsm8k_answer(pred)
    if p_raw is None:
        return 0.0
    g_num = _normalize_number(g_raw)
    p_num = _normalize_number(p_raw)
    if g_num is not None and p_num is not None:
        return 1.0 if math.isclose(g_num, p_num, rel_tol=1e-4, abs_tol=1e-4) else 0.0
    return 1.0 if p_raw.strip() == g_raw.strip() else 0.0


def _normalize_math_expr(expr: str) -> str:
    s = expr.strip()
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("$", "").replace(" ", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    # Convert \frac{a}{b} -> a/b when simple
    s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    return s.rstrip(".")


def score_math500(pred: str, gold: str) -> float:
    cleaned = strip_thinking(pred)
    p_raw = _extract_last_boxed(cleaned)
    if p_raw is None:
        lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        p_raw = lines[-1] if lines else ""
    g_raw = _extract_last_boxed(gold) or gold
    p_norm = _normalize_math_expr(p_raw)
    g_norm = _normalize_math_expr(g_raw)
    if not p_norm:
        return 0.0
    if p_norm == g_norm:
        return 1.0
    # Numeric equivalence fallback (handles e.g. 1/2 vs 0.5 and -\frac{1}{2} vs -0.5)
    p_num = _normalize_number(p_norm)
    g_num = _normalize_number(g_norm)
    if p_num is not None and g_num is not None:
        if math.isclose(p_num, g_num, rel_tol=1e-4, abs_tol=1e-4):
            return 1.0
    return 0.0


def extract_python_code(prompt: str, completion: str, entry_point: str = "") -> str:
    # Strip <think> blocks without stripping leading indentation needed by raw function bodies
    cleaned = completion
    if "</think>" in cleaned:
        if "<think>" in cleaned:
            cleaned = _THINK_BLOCK_RE.sub("", cleaned)
        else:
            cleaned = cleaned.rsplit("</think>", 1)[-1]
        cleaned = cleaned.lstrip("\r\n")
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", cleaned, re.DOTALL | re.IGNORECASE)
    body = m.group(1) if m else cleaned
    if entry_point:
        sig_re = re.compile(rf"^\s*def\s+{re.escape(entry_point)}\b", re.MULTILINE)
        if sig_re.search(body):
            # Preserve prompt preamble (imports & helper functions defined before entry_point)
            m_prompt = sig_re.search(prompt)
            preamble = prompt[: m_prompt.start()] if m_prompt else ""
            return preamble + body
    elif re.search(r"^def\s+", body, re.MULTILINE) and prompt.strip():
        return body
    return prompt + body


def run_humaneval_sandbox(program: str, test_code: str, entry_point: str, timeout: float = 5.0) -> Tuple[bool, str]:
    """Run generated HumanEval code in a resource-bounded temp-dir subprocess (not an OS container)."""
    script = f"{program}\n\n{test_code}\n\ncheck({entry_point})\n"

    def _apply_rlimits() -> None:
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
            resource.setrlimit(resource.RLIMIT_CPU, (max(1, int(math.ceil(timeout)) + 1), max(1, int(math.ceil(timeout)) + 1)))
            resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024**2, 16 * 1024**2))
        except Exception:
            pass

    with tempfile.TemporaryDirectory(prefix="mobi_humaneval_") as td:
        script_path = Path(td) / "solution.py"
        script_path.write_text(script, encoding="utf-8")
        minimal_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": td,
            "TMPDIR": td,
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        popen_kwargs: Dict[str, Any] = {
            "cwd": td,
            "env": minimal_env,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "start_new_session": True,
        }
        if os.name == "posix":
            popen_kwargs["preexec_fn"] = _apply_rlimits
        try:
            proc = subprocess.Popen([sys.executable, str(script_path)], **popen_kwargs)
            try:
                stdout, stderr = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    proc.kill()
                proc.communicate()
                return False, f"timeout>{timeout}s"
            if proc.returncode == 0:
                return True, ""
            return False, (stderr or stdout).strip()[-400:]
        except Exception as exc:
            return False, str(exc)


def extract_mc_choice(pred: str) -> Optional[str]:
    cleaned = strip_thinking(pred).strip()
    if not cleaned:
        return None
    # 1. Explicit answer phrase (case-insensitive)
    m = re.search(
        r"(?:THE\s+ANSWER\s+IS|ANSWER\s*(?:IS)?|答案|选项)\s*[:：是为]?\s*\(?([ABCD])\)?\b",
        cleaned,
        re.IGNORECASE,
    )
    if m:
        return m.group(1).upper()
    # 2. Leading option letter (e.g. "B." or "(C)")
    m = re.match(r"^\s*\(?([ABCD])\)?(?:[\.\)\s：:]|$)", cleaned)
    if m:
        return m.group(1)
    # 3. Standalone uppercase option letter (avoids matching English article "a")
    matches = re.findall(r"\b([ABCD])\b", cleaned)
    if matches:
        return matches[-1]
    return None


# ---------------------------------------------------------------------------
# Deterministic offline RULER generator (4K / 8K / 16K / 32K)
# ---------------------------------------------------------------------------

_HAYSTACK_DOMAINS = [
    ("hydrology", "watershed", "aquifer", "sediment", "estuary", "tributary", "basalt", "runoff"),
    ("metallurgy", "annealing", "martensite", "crucible", "ductility", "sintering", "alloy", "tempering"),
    ("cartography", "meridian", "isobar", "projection", "triangulation", "bathymetry", "datum", "contour"),
    ("botany", "xylem", "cambium", "rhizome", "inflorescence", "stomata", "mycorrhiza", "cotyledon"),
    ("acoustics", "reverberation", "harmonic", "transducer", "impedance", "attenuation", "decibel", "resonance"),
    ("navigation", "sextant", "azimuth", "ephemeris", "declination", "dead-reckoning", "chronometer", "bearing"),
    ("optics", "refraction", "birefringence", "collimator", "interferometer", "aperture", "diffraction", "prism"),
    ("thermodynamics", "enthalpy", "isentropic", "convection", "emissivity", "calorimeter", "latent", "gradient"),
]

_HAYSTACK_VERBS = [
    "calibrated", "documented", "stabilized", "partitioned", "interpolated",
    "verified", "archived", "reconciled", "synthesized", "monitored",
]

_HAYSTACK_REGIONS = [
    "northern ridge", "coastal shelf", "highland basin", "eastern corridor",
    "central observatory", "southern terrace", "western station", "alpine valley",
]

_FWE_POOL = [
    "amber", "brisk", "cedar", "delta", "ember", "flint", "grove", "haven",
    "ivory", "joker", "knoll", "latch", "maple", "nexus", "olive", "plume",
    "quartz", "ridge", "slate", "topaz", "umbra", "valor", "waltz", "xenon",
    "yarrow", "zephyr", "cobalt", "garnet", "heron", "linden", "osprey", "verge",
]


def _make_unique_sentence(rng: random.Random, idx: int) -> str:
    dom = _HAYSTACK_DOMAINS[idx % len(_HAYSTACK_DOMAINS)]
    verb = _HAYSTACK_VERBS[(idx * 7 + rng.randint(0, 9)) % len(_HAYSTACK_VERBS)]
    reg = _HAYSTACK_REGIONS[(idx * 3 + rng.randint(0, 7)) % len(_HAYSTACK_REGIONS)]
    a, b, c = rng.sample(dom[1:], 3)
    code = f"{dom[0][:3].upper()}-{idx:04d}-{rng.randint(10, 99)}"
    val = round(rng.uniform(1.1, 98.9), 2)
    return (
        f"Log {code} from the {reg} {verb} {a} against {b} and {c} "
        f"during {dom[0]} survey cycle {idx + 1} with residual drift {val}."
    )


def _approx_tokens(text: str) -> int:
    """Rough bilingual token estimator (~3.8 chars/tok EN, ~1.5 chars/tok ZH)."""
    cjk = len(_CJK_RE.findall(text))
    other = len(text) - cjk
    return max(1, int(cjk / 1.4 + other / 3.9))


def _build_haystack_segments(rng: random.Random, target_tokens: int, n_slots: int) -> List[str]:
    """Generate non-repeating haystack paragraphs summing to ~target_tokens."""
    # Leave headroom for instructions and needles
    budget = max(256, int(target_tokens * 0.90))
    per_slot = max(40, budget // max(1, n_slots))
    segments: List[str] = []
    sent_idx = rng.randint(100, 9000)
    for _ in range(n_slots):
        lines: List[str] = []
        toks = 0
        while toks < per_slot:
            s = _make_unique_sentence(rng, sent_idx)
            sent_idx += 1
            lines.append(s)
            toks += _approx_tokens(s)
        segments.append(" ".join(lines))
    return segments


def generate_ruler_samples(
    task: str,
    ctx_size: int,
    count: int,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Deterministically synthesize RULER stress samples at target ctx_size."""
    rng = random.Random(f"{task}:{ctx_size}:{seed}")
    samples: List[Dict[str, Any]] = []

    for i in range(count):
        if task == "ruler_niah_mk":
            keys = [f"KEY-{rng.choice(['ALPHA','BRAVO','CORAL','DRIFT','FLORA','GLINT'])}{rng.randint(100,999)}" for _ in range(4)]
            vals = [f"{rng.randint(100000, 999999)}" for _ in range(4)]
            target_idx = rng.randrange(4)
            segs = _build_haystack_segments(rng, ctx_size, 5)
            chunks: List[str] = [segs[0]]
            for k, v, seg in zip(keys, vals, segs[1:]):
                chunks.append(f"Special reference record: the magic code for {k} is {v}.")
                chunks.append(seg)
            prompt = (
                "Read the archival log below carefully and answer the final question accurately.\n\n"
                + "\n\n".join(chunks)
                + f"\n\nQuestion: What is the exact magic code for {keys[target_idx]}? "
                "Reply with only the 6-digit code."
            )
            samples.append({
                "id": f"ruler_niah_mk_{ctx_size}_{i:03d}",
                "task": task,
                "ctx_target": ctx_size,
                "prompt": prompt,
                "expected": [vals[target_idx]],
            })

        elif task == "ruler_niah_mv":
            key = f"VAULT-{rng.randint(100, 999)}"
            vals = [f"{rng.randint(10000, 99999)}" for _ in range(4)]
            segs = _build_haystack_segments(rng, ctx_size, 5)
            chunks = [segs[0]]
            for v, seg in zip(vals, segs[1:]):
                chunks.append(f"Audit note: one of the authorization pins for {key} is {v}.")
                chunks.append(seg)
            prompt = (
                "Read the complete document below. Multiple authorization pins are listed for the same vault.\n\n"
                + "\n\n".join(chunks)
                + f"\n\nQuestion: List ALL 4 authorization pins associated with {key}, separated by commas."
            )
            samples.append({
                "id": f"ruler_niah_mv_{ctx_size}_{i:03d}",
                "task": task,
                "ctx_target": ctx_size,
                "prompt": prompt,
                "expected": vals,
            })

        elif task == "ruler_vt":
            var_names = [f"V{rng.choice('ABCDEFGHJKLMNPQRSTWXYZ')}{rng.randint(10, 99)}" for _ in range(5)]
            # Ensure distinct variable names
            while len(set(var_names)) < 5:
                var_names = [f"V{rng.choice('ABCDEFGHJKLMNPQRSTWXYZ')}{rng.randint(10, 99)}" for _ in range(5)]
            init_val = f"{rng.randint(10000, 99999)}"
            distractor_var = f"Z{rng.randint(100, 999)}"
            distractor_val = f"{rng.randint(10000, 99999)}"
            stmts = [
                f"MEMO: Assign VAR {var_names[0]} = {init_val}.",
                f"MEMO: Assign VAR {distractor_var} = {distractor_val}.",
                f"MEMO: Assign VAR {var_names[1]} = VAR {var_names[0]}.",
                f"MEMO: Assign VAR {var_names[2]} = VAR {var_names[1]}.",
                f"MEMO: Assign VAR {var_names[3]} = VAR {var_names[2]}.",
                f"MEMO: Assign VAR {var_names[4]} = VAR {var_names[3]}.",
            ]
            segs = _build_haystack_segments(rng, ctx_size, len(stmts) + 1)
            chunks = [segs[0]]
            for st, seg in zip(stmts, segs[1:]):
                chunks.append(st)
                chunks.append(seg)
            prompt = (
                "Track all variable assignments across the log below.\n\n"
                + "\n\n".join(chunks)
                + f"\n\nQuestion: List ALL variable names that hold the value {init_val}, separated by commas."
            )
            samples.append({
                "id": f"ruler_vt_{ctx_size}_{i:03d}",
                "task": task,
                "ctx_target": ctx_size,
                "prompt": prompt,
                "expected": var_names,
            })

        elif task == "ruler_fwe":
            chosen = rng.sample(_FWE_POOL, 18)
            top3 = chosen[:3]
            others = chosen[3:]
            bag: List[str] = []
            for idx_w, w in enumerate(top3):
                bag.extend([w] * (14 - idx_w))
            for w in others:
                bag.extend([w] * rng.randint(2, 5))
            # Scale up bag proportionally to target token budget
            while _approx_tokens(" ".join(bag)) < int(ctx_size * 0.85):
                # Keep top3 strictly dominant
                for idx_w, w in enumerate(top3):
                    bag.extend([w] * 6)
                for w in others:
                    bag.extend([w] * rng.randint(1, 2))
            rng.shuffle(bag)
            # Group into readable lines of 20 tokens
            lines = [" ".join(bag[j:j + 20]) for j in range(0, len(bag), 20)]
            prompt = (
                "The following coded stream contains repeated codewords. "
                "Identify the 3 most frequent codewords in the stream.\n\n"
                + "\n".join(lines)
                + "\n\nQuestion: What are the top 3 most frequent codewords? List only the 3 words separated by commas."
            )
            samples.append({
                "id": f"ruler_fwe_{ctx_size}_{i:03d}",
                "task": task,
                "ctx_target": ctx_size,
                "prompt": prompt,
                "expected": top3,
            })
        else:
            raise ValueError(f"Unknown RULER task: {task}")

    return samples


# ---------------------------------------------------------------------------
# Dataset loading & HuggingFace preparation
# ---------------------------------------------------------------------------

def _format_longbench_prompt(task: str, row: Dict[str, Any]) -> str:
    ctx = row.get("context", "")
    inp = row.get("input", "")
    if task == "gov_report":
        return (
            "You are given a report by a government agency. Write a one-page summary of the report.\n\n"
            f"Report:\n{ctx}\n\nNow, write a clear, comprehensive summary of the report."
        )
    if task == "vcsum":
        return (
            "下面有一段会议记录，请你阅读后，写一段简洁准确的会议总结，涵盖主要讨论议题、关键观点与最终结论。\n\n"
            f"会议记录：\n{ctx}\n\n会议总结："
        )
    if task == "multifieldqa_en":
        return (
            "Read the following text and answer the question briefly and accurately.\n\n"
            f"{ctx}\n\nQuestion: {inp}\nAnswer:"
        )
    if task == "multifieldqa_zh":
        return (
            "阅读以下文字并用中文简明准确地回答问题：\n\n"
            f"{ctx}\n\n问题：{inp}\n回答："
        )
    if task == "repobench_p":
        return (
            "Please complete the code given below. Output only the next line of code.\n\n"
            f"{ctx}{inp}"
        )
    return f"{ctx}\n\n{inp}".strip()


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _save_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def _download_hf_dataset_to_jsonl(task: str, out_path: Path, hf_endpoint: Optional[str] = None) -> int:
    """Download a public benchmark split via huggingface datasets into normalized JSONL."""
    if hf_endpoint:
        os.environ["HF_ENDPOINT"] = hf_endpoint
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Downloading HuggingFace datasets requires `pip install datasets`. "
            "Alternatively place pre-downloaded JSONL files into --data-dir."
        ) from exc

    rows: List[Dict[str, Any]] = []
    if task in ("gov_report", "vcsum", "multifieldqa_en", "multifieldqa_zh", "repobench_p"):
        hf_cfg = "repobench-p" if task == "repobench_p" else task
        ds = load_dataset("THUDM/LongBench", hf_cfg, split="test", trust_remote_code=True)
        for idx, r in enumerate(ds):
            answers = r.get("answers") or []
            if isinstance(answers, str):
                answers = [answers]
            rows.append({
                "id": f"{task}_{idx:04d}",
                "task": task,
                "prompt": _format_longbench_prompt(task, r),
                "answers": answers,
                "length": r.get("length", 0),
            })
    elif task == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        for idx, r in enumerate(ds):
            rows.append({
                "id": f"gsm8k_{idx:04d}",
                "task": task,
                "prompt": (
                    "Solve the following math problem step by step. "
                    "Put your final numerical answer after '#### '.\n\n"
                    f"Question: {r['question']}"
                ),
                "answer": r["answer"],
            })
    elif task == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        for idx, r in enumerate(ds):
            rows.append({
                "id": f"math500_{idx:04d}",
                "task": task,
                "prompt": (
                    "Solve the following competition math problem carefully. "
                    "Put your final answer inside \\boxed{}.\n\n"
                    f"Problem: {r['problem']}"
                ),
                "answer": r["answer"],
                "level": r.get("level"),
                "subject": r.get("subject"),
            })
    elif task == "humaneval":
        ds = load_dataset("openai/openai_humaneval", split="test")
        for idx, r in enumerate(ds):
            rows.append({
                "id": r.get("task_id", f"humaneval_{idx:04d}"),
                "task": task,
                "prompt": r["prompt"],
                "test": r["test"],
                "entry_point": r["entry_point"],
            })
    elif task == "mmlu":
        ds = load_dataset("cais/mmlu", "all", split="test")
        labels = ["A", "B", "C", "D"]
        for idx, r in enumerate(ds):
            choices = "\n".join(f"{labels[j]}. {c}" for j, c in enumerate(r["choices"]))
            ans = labels[r["answer"]] if isinstance(r["answer"], int) else str(r["answer"])
            rows.append({
                "id": f"mmlu_{idx:04d}",
                "task": task,
                "prompt": (
                    "Answer the following multiple-choice question. "
                    "Respond with only the single option letter (A, B, C, or D).\n\n"
                    f"{r['question']}\n{choices}\nAnswer:"
                ),
                "answer": ans,
            })
    elif task == "ceval":
        subjects = [
            "computer_network", "operating_system", "computer_architecture",
            "college_physics", "college_chemistry", "high_school_mathematics",
            "law", "modern_chinese_history", "clinical_medicine",
            "chinese_language_and_literature", "probability_and_statistics",
            "discrete_mathematics", "college_economics", "logic",
        ]
        idx = 0
        for subj in subjects:
            ds = load_dataset("ceval/ceval-exam", subj, split="val")
            for r in ds:
                choices = "\n".join(f"{k}. {r[k]}" for k in ("A", "B", "C", "D"))
                rows.append({
                    "id": f"ceval_{subj}_{idx:04d}",
                    "task": task,
                    "subject": subj,
                    "prompt": (
                        "请回答以下单项选择题，只输出正确选项字母（A、B、C 或 D）。\n\n"
                        f"{r['question']}\n{choices}\n答案："
                    ),
                    "answer": r["answer"],
                })
                idx += 1
    else:
        raise ValueError(f"Unsupported download task: {task}")

    return _save_jsonl(out_path, rows)


def load_task_samples(
    task: str,
    data_dir: Path,
    ctx_sizes: Sequence[int],
    limit: Optional[int],
    seed: int = 42,
    auto_download: bool = False,
    hf_endpoint: Optional[str] = None,
) -> List[Dict[str, Any]]:
    spec = TASK_REGISTRY[task]
    eff_limit = spec.default_limit if limit is None else limit

    if spec.suite == "ruler":
        out: List[Dict[str, Any]] = []
        per_ctx = eff_limit if eff_limit > 0 else spec.default_limit
        for ctx in ctx_sizes:
            out.extend(generate_ruler_samples(task, ctx, per_ctx, seed=seed))
        return out

    jsonl_path = data_dir / f"{task}.jsonl"
    if not jsonl_path.exists():
        if auto_download:
            print(f"[prepare] Downloading {task} -> {jsonl_path} ...", flush=True)
            _download_hf_dataset_to_jsonl(task, jsonl_path, hf_endpoint=hf_endpoint)
        else:
            raise FileNotFoundError(
                f"Dataset file not found: {jsonl_path}. "
                f"Run `python3 bench/accuracy/run_accuracy_bench.py prepare --tasks {task} --data-dir {data_dir}` "
                f"or pass --download."
            )

    rows = _load_jsonl(jsonl_path)
    if eff_limit > 0 and len(rows) > eff_limit:
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(len(rows)), eff_limit))
        rows = [rows[i] for i in indices]
    return rows


# ---------------------------------------------------------------------------
# OpenAI-compatible HTTP client
# ---------------------------------------------------------------------------

def query_openai_chat(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float = 0.0,
    seed: int = 42,
    timeout: float = 600.0,
    api_key: str = "",
    system_prompt: Optional[str] = None,
    disable_thinking: bool = False,
) -> Dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    messages: List[Dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": False,
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    body = json.loads(raw)

    choice = body["choices"][0]
    msg = choice.get("message", {})
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    full_text = f"<think>{reasoning}</think>\n{content}" if reasoning and "<think>" not in content else content
    usage = body.get("usage") or {}
    timings = body.get("timings") or {}

    return {
        "content": content,
        "full_text": full_text,
        "finish_reason": choice.get("finish_reason", ""),
        "prompt_tokens": usage.get("prompt_tokens") or timings.get("prompt_n") or 0,
        "completion_tokens": usage.get("completion_tokens") or timings.get("predicted_n") or 0,
        "prompt_tps": timings.get("prompt_per_second"),
        "decode_tps": timings.get("predicted_per_second"),
        "wall_ms": round(elapsed_ms, 2),
        "sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:16],
    }


def score_sample(task: str, sample: Dict[str, Any], pred_text: str) -> Tuple[float, Dict[str, Any]]:
    spec = TASK_REGISTRY[task]
    meta: Dict[str, Any] = {}
    if task in ("gov_report", "vcsum"):
        refs = sample.get("answers") or [sample.get("answer", "")]
        return score_rouge_l(pred_text, refs, lang=spec.language), meta
    if task in ("multifieldqa_en", "multifieldqa_zh"):
        refs = sample.get("answers") or [sample.get("answer", "")]
        return score_qa_f1(pred_text, refs, lang=spec.language), meta
    if task == "repobench_p":
        refs = sample.get("answers") or [sample.get("answer", "")]
        return score_edit_sim(pred_text, refs), meta
    if spec.suite == "ruler":
        expected = sample.get("expected") or []
        return score_multi_recall(pred_text, expected), meta
    if task == "gsm8k":
        return score_gsm8k(pred_text, sample.get("answer", "")), meta
    if task == "math500":
        return score_math500(pred_text, sample.get("answer", "")), meta
    if task == "humaneval":
        prog = extract_python_code(sample["prompt"], pred_text, entry_point=sample["entry_point"])
        ok, err = run_humaneval_sandbox(prog, sample["test"], sample["entry_point"])
        if err:
            meta["exec_error"] = err
        return (1.0 if ok else 0.0), meta
    if task in ("ceval", "mmlu"):
        got = extract_mc_choice(pred_text)
        gold = str(sample.get("answer", "")).strip().upper()
        meta["pred_choice"] = got
        return (1.0 if got == gold else 0.0), meta
    raise ValueError(f"No scorer for task: {task}")


# ---------------------------------------------------------------------------
# Parity comparison & report rendering
# ---------------------------------------------------------------------------

def compute_parity(run_dir: Path, ref_dir: Path, task: str) -> Optional[Dict[str, Any]]:
    cur_file = run_dir / f"{task}.predictions.jsonl"
    ref_file = ref_dir / f"{task}.predictions.jsonl"
    if not cur_file.exists() or not ref_file.exists():
        return None
    cur_map = {r["id"]: r for r in _load_jsonl(cur_file)}
    ref_map = {r["id"]: r for r in _load_jsonl(ref_file)}
    common_ids = sorted(set(cur_map) & set(ref_map))
    if not common_ids:
        return None
    exact = 0
    mismatches: List[str] = []
    for sid in common_ids:
        if cur_map[sid].get("sha256") == ref_map[sid].get("sha256"):
            exact += 1
        else:
            mismatches.append(sid)
    return {
        "compared": len(common_ids),
        "exact_match": exact,
        "parity_pct": round(100.0 * exact / len(common_ids), 2),
        "mismatch_ids": mismatches[:10],
    }


def render_markdown_report(summary: Dict[str, Any]) -> str:
    lines = [
        f"# Accuracy Benchmark Report — `{summary.get('label', 'run')}`",
        "",
        f"- Model: `{summary.get('model')}` | Endpoint: `{summary.get('base_url')}`",
        f"- Temperature: `{summary.get('temperature')}` | Seed: `{summary.get('seed')}`",
        "",
        "| Task | Suite | Metric | Samples | Score (%) | Truncated | Avg Prompt Tok | Avg Gen Tok | Median Decode t/s | Parity (%) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.get("tasks", []):
        dec = f"{row['median_decode_tps']:.2f}" if row.get("median_decode_tps") else "-"
        par = f"{row['parity']['parity_pct']:.1f}%" if row.get("parity") else "-"
        lines.append(
            f"| `{row['task']}` | {row['suite']} | {row['metric']} | {row['n_samples']} | "
            f"**{row['score_pct']:.2f}** | {row['truncated']} | {row['avg_prompt_tokens']:.0f} | "
            f"{row['avg_completion_tokens']:.0f} | {dec} | {par} |"
        )
    lines.append("")
    return "\n".join(lines)


def resolve_tasks(suite: Optional[str], tasks_csv: Optional[str]) -> List[str]:
    if tasks_csv:
        tasks = [t.strip() for t in tasks_csv.split(",") if t.strip()]
    else:
        tasks = list(SUITE_TASKS[suite or "all"])
    unknown = [t for t in tasks if t not in TASK_REGISTRY]
    if unknown:
        raise ValueError(f"Unknown task(s): {unknown}. Available: {sorted(TASK_REGISTRY)}")
    return tasks


def export_speed_pack(
    data_dir: Path,
    out_path: Path,
    ctx_sizes: Sequence[int],
    seed: int = 42,
) -> int:
    """Export a representative real-task phone speed pack from prepared datasets."""
    pack: List[Dict[str, Any]] = []
    # Include RULER 4K/8K/16K (always available offline)
    for ctx in ctx_sizes:
        if ctx > 16384:
            continue
        sample = generate_ruler_samples("ruler_niah_mk", ctx, 1, seed=seed)[0]
        pack.append({
            "id": f"ruler_mk_{ctx // 1024}k",
            "bucket": f"{ctx // 1024}k",
            "source": "ruler_niah_mk",
            "language": "en",
            "max_tokens": 128,
            "prompt": sample["prompt"],
        })
    # Include real LongBench / Reasoning samples if present in data_dir
    real_picks = [
        ("gov_report", "long_en_summary", "en", 512, 2),
        ("vcsum", "long_zh_summary", "zh", 512, 2),
        ("multifieldqa_zh", "long_zh_qa", "zh", 256, 1),
        ("repobench_p", "long_code", "code", 256, 2),
        ("gsm8k", "short_math", "en", 512, 2),
        ("humaneval", "short_code", "code", 512, 2),
    ]
    rng = random.Random(seed)
    for task, bucket, lang, max_tok, k in real_picks:
        p = data_dir / f"{task}.jsonl"
        if not p.exists():
            continue
        rows = _load_jsonl(p)
        chosen = rng.sample(rows, min(k, len(rows)))
        for idx, r in enumerate(chosen):
            pack.append({
                "id": f"{task}_{idx}",
                "bucket": bucket,
                "source": task,
                "language": lang,
                "max_tokens": max_tok,
                "prompt": r["prompt"],
            })
    return _save_jsonl(out_path, pack)


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------

def cmd_prepare(args: argparse.Namespace) -> int:
    tasks = resolve_tasks(args.suite, args.tasks)
    data_dir = Path(args.data_dir)
    ctx_sizes = [int(x) for x in args.ctx_sizes.split(",") if x.strip()]
    for t in tasks:
        spec = TASK_REGISTRY[t]
        if spec.suite == "ruler":
            samples = load_task_samples(t, data_dir, ctx_sizes, args.limit, seed=args.seed)
            out_p = data_dir / f"{t}.jsonl"
            n = _save_jsonl(out_p, samples)
            print(f"[prepare] Generated {n} RULER samples -> {out_p}")
        else:
            out_p = data_dir / f"{t}.jsonl"
            if out_p.exists() and not args.overwrite:
                print(f"[prepare] Exists (skip): {out_p} ({len(_load_jsonl(out_p))} rows)")
                continue
            n = _download_hf_dataset_to_jsonl(t, out_p, hf_endpoint=args.hf_endpoint)
            print(f"[prepare] Saved {n} rows -> {out_p}")
    if args.export_speed_pack:
        n = export_speed_pack(data_dir, Path(args.export_speed_pack), ctx_sizes, seed=args.seed)
        print(f"[prepare] Exported {n} speed-pack prompts -> {args.export_speed_pack}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    tasks = resolve_tasks(args.suite, args.tasks)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx_sizes = [int(x) for x in args.ctx_sizes.split(",") if x.strip()]
    ref_dir = Path(args.parity_ref) if args.parity_ref else None

    task_summaries: List[Dict[str, Any]] = []
    for t in tasks:
        spec = TASK_REGISTRY[t]
        samples = load_task_samples(
            t, data_dir, ctx_sizes, args.limit,
            seed=args.seed, auto_download=args.download, hf_endpoint=args.hf_endpoint,
        )
        max_tok = args.max_tokens if args.max_tokens > 0 else spec.default_max_tokens
        print(f"[run] {t} ({len(samples)} samples, max_tokens={max_tok}, workers={args.workers})", flush=True)

        def _eval_one(sample: Dict[str, Any]) -> Dict[str, Any]:
            res = query_openai_chat(
                base_url=args.base_url,
                model=args.model,
                prompt=sample["prompt"],
                max_tokens=max_tok,
                temperature=args.temperature,
                seed=args.seed,
                timeout=args.timeout,
                api_key=args.api_key,
                disable_thinking=args.disable_thinking,
            )
            sc, meta = score_sample(t, sample, res["full_text"])
            return {
                "id": sample["id"],
                "task": t,
                "ctx_target": sample.get("ctx_target"),
                "score": round(sc, 6),
                "finish_reason": res["finish_reason"],
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "prompt_tps": res["prompt_tps"],
                "decode_tps": res["decode_tps"],
                "wall_ms": res["wall_ms"],
                "sha256": res["sha256"],
                "prediction": res["full_text"],
                **meta,
            }

        records: List[Dict[str, Any]] = []
        t0 = time.perf_counter()
        if args.workers <= 1:
            for idx, s in enumerate(samples, 1):
                rec = _eval_one(s)
                records.append(rec)
                if idx % max(1, len(samples) // 5) == 0 or idx == len(samples):
                    avg_sc = 100.0 * sum(r["score"] for r in records) / len(records)
                    print(f"  [{t}] {idx}/{len(samples)} score={avg_sc:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(_eval_one, s) for s in samples]
                for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                    records.append(fut.result())
                    if idx % max(1, len(samples) // 5) == 0 or idx == len(samples):
                        avg_sc = 100.0 * sum(r["score"] for r in records) / len(records)
                        print(f"  [{t}] {idx}/{len(samples)} score={avg_sc:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)
            # Keep deterministic ID ordering
            order = {s["id"]: i for i, s in enumerate(samples)}
            records.sort(key=lambda r: order.get(r["id"], 0))

        _save_jsonl(out_dir / f"{t}.predictions.jsonl", records)
        scores = [r["score"] for r in records]
        dec_vals = [r["decode_tps"] for r in records if r.get("decode_tps")]
        trunc = sum(1 for r in records if r.get("finish_reason") == "length")
        parity = compute_parity(out_dir, ref_dir, t) if ref_dir else None

        by_ctx: Dict[str, float] = {}
        if spec.suite == "ruler":
            groups: Dict[int, List[float]] = collections.defaultdict(list)
            for r in records:
                if r.get("ctx_target"):
                    groups[int(r["ctx_target"])].append(r["score"])
            by_ctx = {str(k): round(100.0 * statistics.mean(v), 2) for k, v in sorted(groups.items())}

        task_summaries.append({
            "task": t,
            "suite": spec.suite,
            "metric": spec.metric,
            "n_samples": len(records),
            "score_pct": round(100.0 * (statistics.mean(scores) if scores else 0.0), 2),
            "truncated": trunc,
            "avg_prompt_tokens": round(statistics.mean(r["prompt_tokens"] for r in records), 1) if records else 0.0,
            "avg_completion_tokens": round(statistics.mean(r["completion_tokens"] for r in records), 1) if records else 0.0,
            "median_decode_tps": round(statistics.median(dec_vals), 2) if dec_vals else None,
            "by_ctx": by_ctx or None,
            "parity": parity,
        })

    summary = {
        "label": args.label,
        "model": args.model,
        "base_url": args.base_url,
        "temperature": args.temperature,
        "seed": args.seed,
        "tasks": task_summaries,
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    md = render_markdown_report(summary)
    (out_dir / "report.md").write_text(md, encoding="utf-8")

    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["task", "suite", "metric", "n_samples", "score_pct", "truncated",
                        "avg_prompt_tokens", "avg_completion_tokens", "median_decode_tps"],
        )
        writer.writeheader()
        for row in task_summaries:
            writer.writerow({k: row[k] for k in writer.fieldnames})

    print("\n" + md)
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    a_dir = Path(args.a)
    b_dir = Path(args.b)
    a_res = json.loads((a_dir / "results.json").read_text(encoding="utf-8"))
    b_res = json.loads((b_dir / "results.json").read_text(encoding="utf-8"))
    a_map = {r["task"]: r for r in a_res["tasks"]}
    b_map = {r["task"]: r for r in b_res["tasks"]}
    tasks = [t for t in a_map if t in b_map]

    lines = [
        f"# Accuracy A/B Comparison: `{a_res.get('label', 'A')}` vs `{b_res.get('label', 'B')}`",
        "",
        "| Task | Metric | A (%) | B (%) | Delta (pp) | Greedy Parity (%) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for t in tasks:
        ra, rb = a_map[t], b_map[t]
        delta = rb["score_pct"] - ra["score_pct"]
        par = compute_parity(b_dir, a_dir, t)
        par_str = f"{par['parity_pct']:.1f}%" if par else "-"
        lines.append(
            f"| `{t}` | {ra['metric']} | {ra['score_pct']:.2f} | {rb['score_pct']:.2f} | "
            f"{delta:+.2f} | {par_str} |"
        )
    out = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).write_text(out, encoding="utf-8")
    print(out)
    return 0


def cmd_self_test(_args: argparse.Namespace) -> int:
    # 1. Verify RULER generation across 4K/8K/16K/32K
    for task in SUITE_TASKS["ruler"]:
        for ctx in (4096, 8192):
            s1 = generate_ruler_samples(task, ctx, 2, seed=42)
            s2 = generate_ruler_samples(task, ctx, 2, seed=42)
            assert s1 == s2, f"Non-deterministic RULER generation for {task}"
            assert _approx_tokens(s1[0]["prompt"]) >= int(ctx * 0.70), (
                f"RULER {task}@{ctx} too short: {_approx_tokens(s1[0]['prompt'])}"
            )
            assert score_multi_recall(", ".join(s1[0]["expected"]), s1[0]["expected"]) == 1.0

    # 2. Verify scorers
    assert score_rouge_l("The agency reduced costs by 10 percent.", ["The agency reduced costs by 10 percent."], "en") > 0.99
    assert score_rouge_l("会议决定下周发布新版本并完善长上下文测试。", ["会议决定下周发布新版本并完善长上下文测试。"], "zh") > 0.99
    assert score_qa_f1("<think>let me check</think>Beijing", ["Beijing"], "en") == 1.0
    assert score_edit_sim("```python\nreturn x + 1\n```", ["return x + 1"]) == 1.0
    assert score_gsm8k("Step 1... #### 1,234.5", "#### 1234.5") == 1.0
    assert score_math500("Therefore \\boxed{\\dfrac{1}{2}}.", "\\boxed{0.5}") == 1.0
    ok, err = run_humaneval_sandbox("def add(a, b):\n    return a + b\n", "def check(fn):\n    assert fn(2, 3) == 5", "add")
    assert ok, f"HumanEval sandbox failed: {err}"

    # 3. Verify speed-pack export
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "speed_pack.jsonl"
        n = export_speed_pack(Path(td), p, [4096, 8192, 16384])
        assert n == 3 and len(_load_jsonl(p)) == 3

    print("accuracy_bench self-test: PASS")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="MobiInfer unified accuracy & parity benchmark runner")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Download/materialize JSONL datasets into --data-dir")
    p_prep.add_argument("--suite", choices=sorted(SUITE_TASKS), default="all")
    p_prep.add_argument("--tasks", default="", help="Comma-separated task names overriding --suite")
    p_prep.add_argument("--data-dir", default="bench/accuracy/data")
    p_prep.add_argument("--ctx-sizes", default="4096,8192,16384")
    p_prep.add_argument("--limit", type=int, default=None)
    p_prep.add_argument("--seed", type=int, default=42)
    p_prep.add_argument("--hf-endpoint", default=os.environ.get("HF_ENDPOINT", ""))
    p_prep.add_argument("--overwrite", action="store_true")
    p_prep.add_argument("--export-speed-pack", default="", help="Optional path to export representative speed-bench JSONL")

    p_run = sub.add_parser("run", help="Evaluate an OpenAI-compatible model endpoint")
    p_run.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    p_run.add_argument("--model", default="local-model")
    p_run.add_argument("--label", default="candidate")
    p_run.add_argument("--suite", choices=sorted(SUITE_TASKS), default="all")
    p_run.add_argument("--tasks", default="")
    p_run.add_argument("--data-dir", default="bench/accuracy/data")
    p_run.add_argument("--out-dir", required=True)
    p_run.add_argument("--ctx-sizes", default="4096,8192,16384")
    p_run.add_argument("--limit", type=int, default=None, help="Per-task sample cap (0 = full split)")
    p_run.add_argument("--max-tokens", type=int, default=0, help="Override per-task natural-EOS token cap (0 = task default)")
    p_run.add_argument("--temperature", type=float, default=0.0)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--workers", type=int, default=1)
    p_run.add_argument("--timeout", type=float, default=600.0)
    p_run.add_argument("--api-key", default="")
    p_run.add_argument("--disable-thinking", action="store_true")
    p_run.add_argument("--download", action="store_true")
    p_run.add_argument("--hf-endpoint", default=os.environ.get("HF_ENDPOINT", ""))
    p_run.add_argument("--parity-ref", default="", help="Reference run_dir for greedy output parity check")

    p_cmp = sub.add_parser("compare", help="Compare two accuracy benchmark result directories")
    p_cmp.add_argument("--a", required=True)
    p_cmp.add_argument("--b", required=True)
    p_cmp.add_argument("--out", default="")

    sub.add_parser("self-test", help="Run offline scorer & RULER generator self-checks")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "prepare":
        return cmd_prepare(args)
    if args.cmd == "run":
        return cmd_run(args)
    if args.cmd == "compare":
        return cmd_compare(args)
    if args.cmd == "self-test":
        return cmd_self_test(args)
    raise ValueError(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
