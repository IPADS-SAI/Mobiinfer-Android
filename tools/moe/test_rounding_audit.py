#!/usr/bin/env python3
"""Unit tests for tools/moe/rounding_audit.py (stdlib only, no device).

Run:
    python3 -m unittest tools/moe/test_rounding_audit.py -v
"""
from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import rounding_audit as RA  # noqa: E402

TOOL = os.path.join(HERE, "rounding_audit.py")


def _corner_margin(g, A, r, K):
    n = len(g)
    m = len(A[0]) if A and A[0] else 0
    outside = [j for j in range(n) if j not in set(K)]
    best = None
    r_choices = [(-v, v) for v in r]
    for eps in itertools.product((-1, 1), repeat=m):
        for eta in itertools.product(*r_choices):
            lo = min(g[i] + sum(A[i][l] * eps[l] for l in range(m)) + eta[i] for i in K)
            hi = max(g[j] + sum(A[j][l] * eps[l] for l in range(m)) + eta[j] for j in outside)
            v = lo - hi
            if best is None or v < best:
                best = v
    return best


class ExactSmallTests(unittest.TestCase):
    def test_top1_and_topk_match_corner_enumeration(self):
        import random
        rng = random.Random(20261230)
        for _ in range(40):
            n = rng.randint(2, 5)
            m = rng.randint(1, 5)
            g = [Fraction(rng.randint(-4, 4), rng.randint(1, 3)) for _ in range(n)]
            A = [[Fraction(rng.randint(-3, 3)) for _ in range(m)] for _ in range(n)]
            r = [Fraction(rng.randint(0, 2), 2) for _ in range(n)]
            k = rng.randint(1, n - 1)
            order = sorted(range(n), key=lambda i: (-g[i], i))[:k]
            K = sorted(order)
            margin, i, j = RA.cross_margin(g, A, r, K)
            self.assertEqual(margin, _corner_margin(g, A, r, K))
            self.assertIn(i, K)
            self.assertNotIn(j, K)
            self.assertEqual(margin > 0, all(
                min(g[t] + sum(A[t][l] * eps[l] for l in range(m)) - r[t] for t in K) >
                max(g[u] + sum(A[u][l] * eps[l] for l in range(m)) + r[u]
                    for u in range(n) if u not in K)
                for eps in itertools.product((-1, 1), repeat=m)
            ))

    def test_witness_attains_pair_radius(self):
        import random
        rng = random.Random(7)
        for _ in range(25):
            n = rng.randint(2, 5)
            m = rng.randint(1, 5)
            g = [Fraction(rng.randint(-5, 5)) for _ in range(n)]
            A = [[Fraction(rng.randint(-3, 3)) for _ in range(m)] for _ in range(n)]
            K = [0]
            margin, i, j = RA.cross_margin(g, A, [Fraction(0)] * n, K)
            eps = RA.witness_eps(A, i, j)
            self.assertTrue(RA.verify_witness(A, i, j, eps))
            got = g[i] - g[j] + sum((A[i][l] - A[j][l]) * eps[l] for l in range(m))
            self.assertEqual(got, margin)

    def test_observed_topk_tie_break(self):
        g = [Fraction(1), Fraction(2), Fraction(2), Fraction(0)]
        self.assertEqual(RA.observed_topk(g, 1), [1])
        self.assertEqual(RA.observed_topk(g, 2), [1, 2])
        self.assertEqual(RA.observed_topk(g, 3), [1, 2, 0])

    def test_hidden_rounding_model_construction(self):
        W = [[Fraction(1), Fraction(-1)], [Fraction(0), Fraction(2)], [Fraction(3), Fraction(0)]]
        h = [Fraction(2), Fraction(-1)]
        g, A, r = RA.hidden_rounding_model(W, h)
        self.assertEqual(g, [Fraction(3), Fraction(-2), Fraction(6)])
        delta = [Fraction(1, 256) * 2, Fraction(1, 256) * 1]
        self.assertEqual(A, [[W[i][c] * delta[c] for c in range(2)] for i in range(3)])
        self.assertEqual(r, [Fraction(0)] * 3)
        _, _, r2 = RA.hidden_rounding_model(W, h, round_logits=True)
        for i in range(3):
            self.assertEqual(r2[i], Fraction(1, 256) * (abs(g[i]) + sum(abs(v) for v in A[i])))
        self.assertEqual(RA.hidden_rounding_model(W, h, rel=Fraction(0))[1],
                         [[Fraction(0), Fraction(0)] for _ in range(3)])

    def test_radius_only_matches_box(self):
        g = [Fraction(2), Fraction(0), Fraction(-1)]
        r = [Fraction(1, 2), Fraction(1, 4), Fraction(1, 8)]
        m, i, j = RA.cross_margin(g, [[] for _ in g], r, [0])
        self.assertEqual(m, Fraction(2) - Fraction(0) - Fraction(1, 2) - Fraction(1, 4))
        self.assertEqual((i, j), (0, 1))

    def test_verify_witness_rejects_non_vertex(self):
        A = [[Fraction(1), Fraction(-2)], [Fraction(0), Fraction(1)]]
        i, j = 0, 1
        good = RA.witness_eps(A, i, j)
        self.assertTrue(RA.verify_witness(A, i, j, good))
        self.assertFalse(RA.verify_witness(A, i, j, [0, 0]))
        self.assertFalse(RA.verify_witness(A, i, j, [1]))


class SchemaTests(unittest.TestCase):
    def _base(self):
        return {"g": [1, 0], "A": [[1, 0], [0, 1]], "r": [0, 0], "K": [0]}

    def test_accepts_well_formed(self):
        c = RA.normalise_case(self._base())
        margin, i, j = RA.cross_margin(c["g"], c["A"], c["r"], c["K"])
        self.assertEqual(margin, Fraction(-1))  # 1 - 0 - (|1-0| + |0-1|) = -1

    def test_rejects_bad_shapes_and_sets(self):
        for mut in (
            lambda o: o.update(K=[0, 1]),
            lambda o: o.update(K=[]),
            lambda o: o.update(K=[3]),
            lambda o: o.update(K=[0, 0]),
            lambda o: o.update(A=[[1], [0, 1]]),
            lambda o: o.update(r=[-1, 0]),
            lambda o: o.update(g=[1]),
            lambda o: o.update(k=1),
        ):
            o = self._base()
            mut(o)
            with self.assertRaises(RA.AuditInputError):
                RA.normalise_case(o)

    def test_k_observed_override(self):
        o = {"g": [5, 3, 4, 1], "k": 2}
        c = RA.normalise_case(o)
        self.assertEqual(c["K"], [0, 2])

    def test_schema_and_missing_fields(self):
        with self.assertRaises(RA.AuditInputError):
            RA.normalise_case({"g": [1, 0], "schema": "other"})
        with self.assertRaises(RA.AuditInputError):
            RA.normalise_case({"A": []})


class CliTests(unittest.TestCase):
    def _run(self, obj, *args, raw=None):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "case.json")
            with open(path, "w", encoding="utf-8") as f:
                f.write(raw if raw is not None else json.dumps(obj))
            return subprocess.run(
                [sys.executable, "-B", TOOL, path, *args],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )

    def test_cli_certified_and_not_certified(self):
        good = {"g": [10, 0], "A": [[0, 0], [0, 0]], "K": [0]}
        p = self._run(good, "--require-certified")
        self.assertEqual(p.returncode, 0, p.stderr)
        out = json.loads(p.stdout)
        self.assertEqual(out["verdict"], "certified")
        self.assertEqual(out["margin"]["rational"], "10")
        bad = {"g": [1, 0], "A": [[1, 0], [0, 1]], "K": [0]}
        p = self._run(bad, "--require-certified")
        self.assertEqual(p.returncode, 1)
        self.assertEqual(json.loads(p.stdout)["verdict"], "not_certified")

    def test_cli_k_override_and_witness(self):
        import random
        rng = random.Random(3)
        A = [[rng.randint(-2, 2) for _ in range(4)] for _ in range(5)]
        g = [rng.randint(-3, 3) for _ in range(5)]
        p = self._run({"g": g, "A": A}, "--k", "2", "--witness")
        self.assertEqual(p.returncode, 0, p.stderr)
        out = json.loads(p.stdout)
        self.assertEqual(len(out["selected"]), 2)
        self.assertEqual(len(out["witness_eps"]), 4)
        c = RA.normalise_case({"g": g, "A": A, "k": 2})
        wi, wj = out["critical_pair"]["inside"], out["critical_pair"]["outside"]
        self.assertTrue(RA.verify_witness(c["A"], wi, wj, out["witness_eps"]))

    def test_cli_rejects_bad_input(self):
        p = self._run(None, raw="{not json")
        self.assertEqual(p.returncode, 2)
        self.assertIn("invalid JSON", p.stderr)
        p = self._run({"g": [1, 0], "A": [[1, 0]]})
        self.assertEqual(p.returncode, 2)
        self.assertIn("expected a list of 2 rows", p.stderr)

    def test_cli_selected_override(self):
        case = {"g": [3, 5, 4], "K": [0]}
        p = self._run(case, "--selected", "1,2")
        self.assertEqual(p.returncode, 0, p.stderr)
        out = json.loads(p.stdout)
        self.assertEqual(out["selected"], [1, 2])
        self.assertEqual(out["verdict"], "certified")


if __name__ == "__main__":
    unittest.main()
