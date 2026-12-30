#!/usr/bin/env python3
"""Exact router top-k rounding audit for a declared finite-precision write model.

What this certifies
-------------------
A snapshot gives the observed router logits ``g`` (one token) and a declared
rounding-error model

    true_logit_i = g_i + sum_l A_il eps_l + eta_i,
    |eps_l| <= 1, |eta_i| <= r_i.

``A`` collects shared rounding generators (for example one BF16 write of the
hidden state, seen through every router weight); ``r`` is an independent
per-logit residual box (for example a per-row logit write).  The selected set
``K`` is preserved for *every* admissible error exactly when

    min_{i in K, j not in K} (g_i - g_j - sum_l |A_il - A_jl| - r_i - r_j) > 0.

The minimum is attained by a sign vertex of the generator box.  The tool prints
the exact rational margin, the critical cross pair, and optionally its witness
sign vector.  All arithmetic is :class:`fractions.Fraction` (stdlib only).

What this does not do
---------------------
It does not model a real kernel by itself: the caller must supply a sound
generator matrix / residual for the write schedule being studied.  It is an
offline host tool; it changes no runtime code and makes no speed claim.

Input JSON (schema ``mobiinfer.router-rounding-audit.v1``)::

    {
      "schema": "mobiinfer.router-rounding-audit.v1",
      "g": [ ... n observed logits ... ],
      "A": [[ ... m generators ... ], ...],   # optional, default no generators
      "r": [ ... n nonnegative radii ... ],    # optional, default zeros
      "K": [ ... selected expert indices ... ],  # optional
      "k": 1,                                   # optional: observed top-k if K absent
      "meta": { ... free-form provenance ... }  # optional, ignored
    }

Decimal JSON numbers are read as exact decimals (json parse_float=Fraction).

Exit codes: 0 = audit completed (certified or not); 1 = ``--require-certified``
and not certified; 2 = malformed input.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from fractions import Fraction

SCHEMA_IN = "mobiinfer.router-rounding-audit.v1"
SCHEMA_OUT = "mobiinfer.router-rounding-audit.result.v1"
DEFAULT_REL_BF16 = Fraction(1, 256)  # |bf16(x) - x| <= 2^-8 |x|, finite normal


class AuditInputError(ValueError):
    """The snapshot is not a well-formed rounding-audit case."""


def as_fraction(x, where="value"):
    """Convert a JSON scalar (int / Fraction / float / rational string) exactly."""
    if isinstance(x, bool):
        raise AuditInputError(f"{where}: bool is not a number")
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x)
    if isinstance(x, float):
        if not math.isfinite(x):
            raise AuditInputError(f"{where}: non-finite number")
        return Fraction(x)  # exact binary value
    if isinstance(x, str):
        try:
            return Fraction(x)
        except (ValueError, ZeroDivisionError) as exc:
            raise AuditInputError(f"{where}: not a rational number: {x!r}") from exc
    raise AuditInputError(f"{where}: unsupported value type {type(x).__name__}")


def _as_nonneg_number_list(x, name, n=None):
    if not isinstance(x, list):
        raise AuditInputError(f"{name}: expected a list")
    if n is not None and len(x) != n:
        raise AuditInputError(f"{name}: expected length {n}, got {len(x)}")
    out = [as_fraction(v, f"{name}[{i}]") for i, v in enumerate(x)]
    if any(v < 0 for v in out):
        raise AuditInputError(f"{name}: radii must be nonnegative")
    return out


def observed_topk(g, k):
    """Indices of the observed top-k (descending score, index tie-break)."""
    n = len(g)
    if not isinstance(k, int) or isinstance(k, bool) or not (1 <= k < n):
        raise AuditInputError(f"k must be an integer in [1, {max(n - 1, 0)}], got {k!r}")
    return sorted(range(n), key=lambda i: (-g[i], i))[:k]


def normalise_case(obj):
    """Validate a loaded JSON object and return exact Fraction fields.

    Returns a dict with keys ``g, A, r, K, meta``.  ``A`` is a list of n rows
    (possibly empty rows when no generator is declared).
    """
    if not isinstance(obj, dict):
        raise AuditInputError("top-level JSON value must be an object")
    schema = obj.get("schema")
    if schema is not None and schema != SCHEMA_IN:
        raise AuditInputError(f"unsupported schema: {schema!r}")
    if "g" not in obj:
        raise AuditInputError("missing 'g' (observed logits)")
    g = [as_fraction(v, f"g[{i}]") for i, v in enumerate(obj["g"])] if isinstance(obj["g"], list) else None
    if g is None:
        raise AuditInputError("g: expected a list of logits")
    n = len(g)
    if n < 2:
        raise AuditInputError("g: at least two logits are required")

    Aobj = obj.get("A")
    if Aobj is None:
        Aobj = [[] for _ in range(n)]
    if not isinstance(Aobj, list) or len(Aobj) != n:
        raise AuditInputError(f"A: expected a list of {n} rows")
    A = []
    m = None
    for i, row in enumerate(Aobj):
        if not isinstance(row, list):
            raise AuditInputError(f"A[{i}]: expected a list")
        if m is None:
            m = len(row)
        elif len(row) != m:
            raise AuditInputError(f"A[{i}]: row length {len(row)} differs from {m}")
        A.append([as_fraction(v, f"A[{i}][{l}]") for l, v in enumerate(row)])
    if m is None:
        A = [[] for _ in range(n)]
        m = 0

    if "r" in obj and obj["r"] is not None:
        r = _as_nonneg_number_list(obj["r"], "r", n)
    else:
        r = [Fraction(0) for _ in range(n)]

    Kobj = obj.get("K")
    if Kobj is not None:
        if "k" in obj:
            raise AuditInputError("give either K or k, not both")
        if not isinstance(Kobj, list):
            raise AuditInputError("K: expected a list of expert indices")
        try:
            K = [int(v) for v in Kobj]
        except (TypeError, ValueError) as exc:
            raise AuditInputError("K: indices must be integers") from exc
        if any(isinstance(v, bool) or int(v) != v for v in Kobj):
            raise AuditInputError("K: indices must be integers")
        if not K:
            raise AuditInputError("K: selected set must be nonempty")
        if len(set(K)) != len(K):
            raise AuditInputError("K: duplicate indices")
        if any(i < 0 or i >= n for i in K):
            raise AuditInputError("K: index outside [0, n)")
        if len(K) == n:
            raise AuditInputError("K: cannot be all experts")
    else:
        k = obj.get("k", 1)
        K = observed_topk(g, k)

    meta = obj.get("meta")
    if meta is not None and not isinstance(meta, dict):
        raise AuditInputError("meta: expected an object")
    return {"g": g, "A": A, "r": r, "K": sorted(set(K)), "meta": meta or {}}


def pair_radius(ai, aj):
    """Exact rho_ij = sum_l |ai_l - aj_l|."""
    return sum((abs(a - b) for a, b in zip(ai, aj)), Fraction(0))


def cross_margin(g, A, r, K):
    """Return ``(margin, i, j)`` for the exact mixed zonotope certificate.

    ``i`` is the critical selected expert, ``j`` the critical outsider.
    """
    n = len(g)
    Kset = set(K)
    if not Kset or Kset == set(range(n)):
        raise AuditInputError("K must be a nonempty proper subset")
    m = len(A[0]) if A else 0
    best = None
    bi = bj = None
    for i in sorted(Kset):
        gi = g[i]
        for j in range(n):
            if j in Kset:
                continue
            rho = sum((abs(A[i][l] - A[j][l]) for l in range(m)), Fraction(0))
            v = gi - g[j] - rho - r[i] - r[j]
            if best is None or v < best:
                best, bi, bj = v, i, j
    return best, bi, bj


def witness_eps(A, i, j):
    """Sign vertex minimising the i-vs-j gap (list of -1 / +1).

    For zero coefficients either sign is optimal; +1 is chosen.
    """
    return [1 if (A[j][l] - A[i][l]) >= 0 else -1 for l in range(len(A[i]))]


def verify_witness(A, i, j, eps):
    """Check that ``eps`` is a box point and that it attains -rho on the gap."""
    m = len(A[i])
    if len(eps) != m or any(e not in (-1, 1) for e in eps):
        return False
    lhs = sum((A[i][l] - A[j][l]) * eps[l] for l in range(m))
    rho = sum((abs(A[i][l] - A[j][l]) for l in range(m)), Fraction(0))
    return lhs == -rho


def hidden_rounding_model(weights, hidden, rel=DEFAULT_REL_BF16, round_logits=False):
    """Build (g, A, r) for one BF16 write of the hidden vector.

    ``weights`` is n x d (router rows), ``hidden`` is d.  The hidden vector is
    rounded once to BF16: ``delta_c = rel * |h_c|``, one shared generator per
    hidden coordinate, and ``A_ic = W_ic * delta_c``.  If ``round_logits`` is
    true, each logit is rounded once more: an independent residual
    ``r_i = rel * (|g_i| + sum_c |A_ic|)``.  ``rel = 2^-8`` is the BF16
    round-to-nearest bound for finite normal magnitudes.
    """
    W = [[as_fraction(v, f"weights[{i}][{c}]") for c, v in enumerate(row)] for i, row in enumerate(weights)]
    h = [as_fraction(v, f"hidden[{c}]") for c, v in enumerate(hidden)]
    rel = as_fraction(rel, "rel")
    if rel < 0:
        raise AuditInputError("rel must be nonnegative")
    n = len(W)
    if n == 0:
        raise AuditInputError("weights must have at least one row")
    d = len(h)
    if any(len(row) != d for row in W):
        raise AuditInputError("weights/hidden dimension mismatch")
    g = [sum((W[i][c] * h[c] for c in range(d)), Fraction(0)) for i in range(n)]
    delta = [rel * abs(h[c]) for c in range(d)]
    A = [[W[i][c] * delta[c] for c in range(d)] for i in range(n)]
    if round_logits:
        r = [rel * (abs(g[i]) + sum((abs(A[i][c]) for c in range(d)), Fraction(0)))
             for i in range(n)]
    else:
        r = [Fraction(0) for _ in range(n)]
    return g, A, r


def certify_case(case, witness=False):
    """Run the exact audit on a normalised case; return the JSON result dict."""
    g, A, r, K = case["g"], case["A"], case["r"], case["K"]
    n = len(g)
    m = len(A[0]) if A else 0
    margin, i, j = cross_margin(g, A, r, K)
    verdict = "certified" if margin > 0 else "not_certified"
    result = {
        "schema": SCHEMA_OUT,
        "verdict": verdict,
        "selected": list(K),
        "n": n,
        "m": m,
        "model": "zonotope+residual" if m else "residual-box",
        "criterion": "min_{i in K, j not in K} g_i - g_j - sum_l |A_il-A_jl| - r_i - r_j > 0",
        "critical_pair": {"inside": i, "outside": j},
        "margin": {"rational": str(margin), "float": _as_finite_float(margin)},
    }
    if witness:
        result["witness_eps"] = witness_eps(A, i, j)
    return result


def _as_finite_float(x):
    try:
        v = float(x)
    except (OverflowError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _load_obj(path):
    if path == "-":
        raw = sys.stdin.read()
    else:
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()
    try:
        return json.loads(raw, parse_float=Fraction)
    except json.JSONDecodeError as exc:
        raise AuditInputError(f"invalid JSON: {exc}") from exc


def _apply_cli_overrides(obj, args):
    if args.k is not None and args.selected is not None:
        raise AuditInputError("use either --k or --selected, not both")
    if args.k is not None:
        obj = dict(obj)
        obj.pop("K", None)
        obj["k"] = args.k
    if args.selected is not None:
        try:
            sel = [int(x) for x in args.selected.split(",") if x.strip() != ""]
        except ValueError as exc:
            raise AuditInputError("--selected must be a comma-separated integer list") from exc
        obj = dict(obj)
        obj.pop("k", None)
        obj["K"] = sel
    return obj


def build_parser():
    p = argparse.ArgumentParser(
        prog="rounding_audit.py",
        description="Exact router top-k rounding certificate for a JSON snapshot (stdlib only).",
    )
    p.add_argument("input", help="snapshot JSON path, or - for stdin")
    p.add_argument("--k", type=int, default=None,
                   help="override K with the observed top-k (k experts, 1 <= k < n)")
    p.add_argument("--selected", default=None,
                   help="override K with a comma-separated expert index list")
    p.add_argument("--witness", action="store_true",
                   help="include the adversarial sign vertex of the critical pair")
    p.add_argument("--require-certified", action="store_true",
                   help="exit 1 unless the verdict is certified")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        obj = _load_obj(args.input)
        obj = _apply_cli_overrides(obj, args)
        case = normalise_case(obj)
    except AuditInputError as exc:
        print(f"rounding_audit: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"rounding_audit: cannot read {args.input}: {exc}", file=sys.stderr)
        return 2
    result = certify_case(case, witness=args.witness)
    print(json.dumps(result, indent=2, sort_keys=True))
    if args.require_certified and result["verdict"] != "certified":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
