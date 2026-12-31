# Duplex B=1 attribution

Android `OmniPerf` turn records retain their existing fields and append B=1
attribution. The session performance JSON exposes the same counters and times.
No environment flag is required; these diagnostics do not change decoding.

Each reason has `b1_<reason>_calls` and `b1_<reason>_ms` fields:

| Reason | Meaning |
| --- | --- |
| `step0` | Initial LISTEN/SPEAK decision of each decode invocation, before speculation. |
| `no_rows` | Draft request budget is zero (including reply/unit tails and capacity caps). |
| `empty_draft` | A positive draft request produced no usable tokens, including draft guards, failures and cleanup failures. |
| `suspended` | Speculation was already suspended when selecting the target-only path. |
| `unavailable` | No speculative context is configured. |

The five reason counts sum exactly to `b1_calls`. Their times sum to `b1_ms`
before formatting; printed times may differ by rounding. Step zero takes
precedence over suspended/unavailable. A cleanup failure belongs to the current
`empty_draft` call; subsequent target-only calls belong to `suspended`.

`b1_empty_confidence_calls` and `b1_empty_confidence_ms` are a **subset** of
`empty_draft`: at least one DSpark attempt rejected its first confidence row,
no implementation supplied tokens, and draft cleanup succeeded. Do not add
this subset again when summing reasons. Other empty drafts include n-gram
misses, safe-context guards and decode/cleanup failures; they are not all errors.

Times cover the existing single-token target evaluation interval, excluding
draft generation and end-token/unit-close evaluations. Use `b1_ms / decode_ms`
for B=1 time share; call count per decoded token is not a timing measurement.
