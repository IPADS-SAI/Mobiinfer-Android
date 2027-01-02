# Full-duplex logcat A/B comparison

Offline, stdlib-only Python 3 tool for MiniCPM-o full-duplex captures:

```sh
python3 bench/omni_duplex_ab/omni_duplex_ab.py summarize A.log
python3 bench/omni_duplex_ab/omni_duplex_ab.py compare A.log B.log --metrics decode_tps,b1_calls,b1_ms,b1_share,tts_rtf
python3 bench/omni_duplex_ab/omni_duplex_ab.py compare A.log B.log --json
python3 -m unittest discover -s bench/omni_duplex_ab -p 'test_*.py' -v
```

Capture one process with serial sessions per file; logcat prefixes are ignored.
Use matched inputs, model/configuration, thermal conditions and session counts
for A (baseline) and B (candidate). Run both cold and warm voice/video cases;
keep their captures separate. This tool compares capture distributions, not
matched turn IDs (IDs can reset); it does not certify token parity or speedups.

All numeric `OmniPerf` turn fields are collected, including future additions.
`turn_id` identifies a record and is excluded from statistics. All outcomes are
included. `tokens_per_turn` aliases `decode_tok`; `b1_share` and
`b1_<reason>_share` divide the respective milliseconds by positive `decode_ms`.
Missing/nonfinite fields and undefined ratios are omitted, never zero-filled.
Each metric has its own n, median, nearest-rank p90 and arithmetic mean.
Comparison delta is B median minus A median; delta% is relative to A median
and omitted when A is zero. One-sided metrics have no delta. `--metrics`
filters comparison rows; JSON retains full A/B summaries for inspection.

Begin elapsed statistics include successful and failed begins, with `ok` counts
reported separately. The latest preceding snapshot hit/miss labels the next
begin only; any begin consumes that label. Unclassified begins are `unknown`.
Interleaved processes/sessions cannot be associated reliably; filter captures
before use. Snapshot event/save counts and hit token/restore-time statistics,
the last Stage-2 attribution (including
engaged/total and failure counters), and last speech budget are also reported
when present. Unreadable files fail nonzero. No device is contacted or changed.

Tests run in the existing Python & Script Tests CI job through the explicit
L0 registration in `scripts/run-regression-suite.sh`.
