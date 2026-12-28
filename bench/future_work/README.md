# `bench/future_work/` — Deferred Evaluation Dimensions

This directory holds benchmark specifications and experimental harness code for dimensions that are **deferred for future work** and intentionally excluded from the active regression matrix:

1. **Multi-Turn Dialogue & KV / Draft Snapshot Resume (`multi-turn`)**
   - Shared-prefix KV reuse across 6+ sequential turns on a 4K–8K document.
   - Mid-dialogue `.kv.bin` + `.dft.bin` snapshot reload hook verifying TTFT recovery and post-resume speculative acceptance length.
2. **Cold-Start Model Load & First-Token TTFT (`cold-start`)**
   - Cold page-cache eviction (`bench/dropcache.py`) + server/app restart hook measuring true cold load + first-token latency.
3. **Sustained Thermal Steady-State & Energy (`thermal`)**
   - 5–10 minute continuous generation loop sampling SoC/battery temperature (°C) and instantaneous power (mW) to measure steady-state throttle ratio and `J/token`.

An experimental prototype runner is preserved in [`run_future_bench.py`](run_future_bench.py) for when these tracks are prioritized.
