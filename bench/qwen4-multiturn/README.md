# Qwen4 multi-turn regression

Start a single-slot loopback OpenAI-compatible chat server without authentication with the model and draft loaded.
Use a fresh process for each run. For Android, forward its loopback port first.
The runner uses only the Python standard library.

```sh
python3 bench/qwen4-multiturn/run.py --base-url http://127.0.0.1:8080 \
  --model qwen4-35b-a3b --output /tmp/qwen4-cold-1.jsonl
```

Use the model alias accepted by the server. The URL excludes `/v1`. The output
must be a new file. For a paired experiment, restart with
`LLAMA_Q4_TARGET_SYNC_SCOPE=3` and then `0`, keeping the device, weights,
draft depth, memory settings and context fixed. Verify the effective settings
in the server log. Repeat with fresh output paths.

The runner restores an arithmetic exchange, asks for an introduction, a sky
color explanation and examples, then checks a six-digit code across two turns.
Each request includes the actual preceding replies. Greedy decoding, seed 42,
thinking disabled and 128 tokens per turn keep the test short. A length stop
alone is expected. This exercises chat completions, not the Android UI, image
tools or app-specific memory policy.

Exit 1 on the first transport, decoding or content failure. A disconnected
server needs device logs to distinguish a crash from other errors. Each JSONL
row includes the response or error, wall time, and server timings when available
(`predicted_per_second`, draft counts and acceptance fraction). Inspect replies
even after a pass. Chinese text, scattering, fragmentation, repetition and
exact recall checks are heuristics and cannot establish factual correctness.
Do not publish raw device logs.

Run offline tests with `cd bench/qwen4-multiturn && python3 -B -m unittest`.

## Long-input regression for #460

Run once with `--case long-first` and again after a server restart with
`--case long-followup`. Both send the same synthetic Chinese city report
request (roughly 800 user tokens on Qwen4). The second starts with 你好 and
includes the actual reply. These cases use temperature 0.6, a 24-token greeting
limit and a 384-token report limit. A pass checks transport and basic output
integrity only. Record the effective prompt length, which varies by template.
Compare 16K paged KV and 4K nonpaged KV on the same device and model.
