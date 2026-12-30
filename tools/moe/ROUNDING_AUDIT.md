# Router top-k rounding audit (`rounding_audit.py`)

`rounding_audit.py` is a zero-dependency, host-side audit for one MoE router
decision. Given the observed logits and a declared model of the rounding error
affecting them, it returns an exact certificate that the observed top-k set
survives every error allowed by that model, or the critical cross pair and a
witness sign vertex explaining why it cannot be certified. It needs no phone,
backend, model file, or third-party Python package.

It is an offline analysis tool. It changes no runtime code, runs no kernel, and
makes no speed claim.

## Model and exact criterion

A snapshot declares

```
true_logit_i = g_i + sum_l A_il * eps_l + eta_i,    |eps_l| <= 1,  |eta_i| <= r_i.
```

`A` holds shared rounding generators. A typical source is one BF16 write of the
hidden vector: the same rounding error of hidden coordinate `c` reaches every
router logit through `W[i][c]` (see `hidden_rounding_model` below). `r` is an
independent per-logit residual box, e.g. one logit write per row.

For a selected set `K` and cross pair `i in K`, `j not in K`, the worst-case gap
between the two logits is

```
g_i - g_j - sum_l |A_il - A_jl| - r_i - r_j.
```

Each linear term is minimised by a sign vertex of the box, and each residual by
its endpoint, so the same formula is also a witness. Therefore `K` is preserved
for **every** admissible error exactly when the minimum over all cross pairs is
strictly positive:

```
min_{i in K, j not in K} (g_i - g_j - sum_l |A_il - A_jl| - r_i - r_j) > 0.
```

Shared coefficients that are equal in rows `i` and `j` cancel from the pair
radius, which is the reason to prefer the generator form over independent
per-logit intervals. With `m = 0` the same test is the independent residual-box
bound. All arithmetic is `fractions.Fraction`; decimal JSON numbers are parsed
as exact decimals (`json.loads(..., parse_float=Fraction)`).

## Snapshot format

```json
{
  "schema": "mobiinfer.router-rounding-audit.v1",
  "g": [4.0, 1.0, 0.0],
  "A": [[0.5], [0.2], [0.2]],
  "r": [0.0, 0.0, 0.0],
  "K": [0, 1],
  "meta": {"note": "free form; ignored"}
}
```

| field | meaning |
|---|---|
| `g` | required list of `n >= 2` observed logits |
| `A` | optional `n x m` shared-generator matrix; absent means `m = 0` |
| `r` | optional list of `n` nonnegative independent residual radii; default `0` |
| `K` | optional selected index list, nonempty and not all experts |
| `k` | optional observed top-`k` selector (by descending `g`, smaller index breaks ties); default `1`; cannot be combined with `K` |
| `meta` | optional object, ignored by the audit |

Malformed snapshots exit with code 2 and never print a verdict. The schema name
is checked when present.

Run:

```sh
python3 tools/moe/rounding_audit.py snapshot.json --k 8 --witness --require-certified
```

The JSON result contains `verdict` (`certified` / `not_certified`), the exact
rational and float margins, `critical_pair`, and (with `--witness`) the sign
vector `witness_eps`. Exit codes: 0 = audit completed; 1 = `--require-certified`
was given and the verdict is not `certified`; 2 = malformed input.

`not_certified` means an admissible point of the declared error set (the sign
vertex on the critical pair, or residual endpoints) can make an outsider at
least tie the weakest selected logit. It is not a claim that a particular
kernel or device actually produced that error. `certified` covers the top-k set
membership, not the order within `K`.

## Building `g`, `A`, and `r` from a write schedule

The module exposes a helper for the simple, explicit shared-write case:

```python
from rounding_audit import hidden_rounding_model

g, A, r = hidden_rounding_model(W, h, round_logits=True)
```

For router rows `W` (`n x d`) and hidden vector `h` (`d`), this models one BF16
write of the hidden vector followed by the router matmul and (optionally) one
BF16 write of each logit:

```
g_i       = sum_c W_ic h_c
delta_c   = rel * |h_c|                    (one shared generator per hidden coord)
A_ic      = W_ic * delta_c
r_i       = rel * (|g_i| + sum_c |A_ic|)   (only when round_logits=True)
```

`rel` defaults to `1/256 = 2^-8`, the round-to-nearest BF16 relative bound for
finite normal values. The caller is responsible for the part that matters most:
making the declared writes match the kernel being studied. Additional
independent writes add their radii to `r`; a shared write adds a column to `A`
with its downstream coefficient in every row. A fused operation with no write
contributes nothing. The report accompanying this prototype records the
synthetic emulation checks and their limits.

## Tests

```sh
python3 -B -m unittest -v tools/moe/test_rounding_audit.py
```

The stdlib tests compare small exact instances against enumeration of every
box corner and residual endpoint, check the witness attains the pair radius,
check the observed top-k tie-break, exercise the snapshot validator, and run
the CLI through certified / not-certified / malformed cases. The test file is
registered in `scripts/run-regression-suite.sh` (L0 offline Python tier).

## Limitations

* The error model is an adversarial box. A real rounded dot product is
  deterministic given its inputs and may use a much smaller correlated error
  set; the certificate is a conservative, condition-checkable envelope.
* `A` and `r` are inputs. If they do not soundly cover the actual kernel write
  schedule, the certificate does not apply to that kernel. No device or model
  accuracy validation is implied by a successful run.
* Exact `Fraction` evaluation is intended for report-sized audit cases and CI
  tests; it deliberately trades speed for an unambiguous verdict. There is no
  runtime call path.
* This does not replace the existing route statistics / gate tools
  (`expert_routing_stats.py`, `router_overlap.py`, `gate_diff.py`): those
  observe routes, this one checks whether a proposed rounding-error bound can
  change them.
