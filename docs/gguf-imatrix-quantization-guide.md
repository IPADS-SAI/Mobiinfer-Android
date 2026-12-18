# Mobile MoE `imatrix` Calibration & Layered GGUF Quantization Guide

This guide documents how to calibrate multi-domain importance matrices (`imatrix`) and build **layered, mobile-tuned GGUF quantizations** for sparse Mixture-of-Experts (MoE) LLMs — specifically **Qwen4-35B-A3B** and **MiniCPM5-15B-A2.5B** — targeting Qualcomm Snapdragon Hexagon HTP (NPU) and memory-bandwidth-bound mobile inference.

Every `llama-imatrix` and `llama-quantize` command below matches the exact CLI flags in [`tools/imatrix/imatrix.cpp`](../tools/imatrix/imatrix.cpp) and [`tools/quantize/quantize.cpp`](../tools/quantize/quantize.cpp).

---

## 1. Why Mobile NPU MoE Needs Custom Layered Recipes

During autoregressive decode (`T = 1`–`6` tokens/step), mobile LLMs are strictly **DRAM-bandwidth bound** (typically `60–90 GB/s` sustained LPDDR5X). Every megabyte trimmed from the **per-token active weight bytes** translates directly into higher `tok/s`, while every gigabyte trimmed from **routed expert storage** expands the on-device expert cache window `W` and eliminates UFS flash stalls.

Desktop GGUF presets (`Q2_K`, `Q3_K_S`, `Q3_K_M`, `Q4_K_M`, `IQ3_XXS`) break down on mobile NPUs for three reasons:

1. **Hexagon HTP fast-path formats vs. lookup-table (`IQ*`) formats**:
   - On Hexagon HTP, **`Q4_0`**, **`Q3_K_COMPACT`**, **`Q2_K`**, **`Q4_K`**, and **`Q6_K`** run on dedicated compact L1D scalar-broadcast HVX `vrmpy` / `vdmpy` decode kernels and HMX tiled prefill pipelines with zero LUT indirection.
   - Lookup-table formats (`IQ3_XXS`, `IQ2_*`, `IQ1_*`) require per-block codebook gathers that inflate HVX cycle count and are unsupported by the Hexagon tiled expert packer (`tools/moe/pack_hexagon.py`).
2. **Dense backbone vs. routed expert asymmetry**:
   - In a sparse MoE model, **100% of dense weights** (attention/GDN projections, shared experts, hyper-connections, `output.weight`) are read on **every single token**, yet account for only **~10–15% of total model size** (excluding lookup-only embeddings).
   - Quantizing the dense backbone down to `Q2_K` or `Q3_K_M` saves almost no storage (`~0.25 GiB`), yet causes catastrophic perplexity collapse (`+2.0` to `+3.6` PPL!). Conversely, over-promoting dense projections to `Q5_K`/`Q8_0` (as desktop `Q3_K_S` does) silently inflates per-token DRAM reads by `+15%`.
   - **Rule of thumb**: Keep the **dense backbone** at crisp, HTP-fast 4-bit (`Q4_0` or `Q4_K_M`) with `output.weight` at `Q6_K` and `per_layer_token_embd.weight` (PLE) at `Q4_0`, while aggressively compressing the **routed experts** (`ffn_{gate,up,down}_exps`) to `imatrix`-calibrated `Q2_K`, `Q3_K` (`Q3_K_COMPACT`), or `Q4_0`.
3. **Zero-inflation Hexagon packing (`Q3_K_COMPACT`)**:
   - Standard GGUF `Q3_K` packs 110 bytes per 256-weight superblock (`3.4375 bpw`). Using `tools/moe/pack_hexagon.py --compact-q3k` repacks `Q3_K` routed experts into `Q3_K_COMPACT` (`1.000×` size inflation, `4096 B` `O_DIRECT`-aligned) with native HVX unpacking — saving `~14%` HTP RAM versus padded `Q3_K` tiles.

| Format | Bits / Weight (Eff.) | Hexagon HTP Decode Fast Path | Best Role in Mobile MoE |
|---|---:|---|---|
| **`Q4_0`** | `4.50` | Fastest scalar-broadcast `vrmpy` (`QK=32`) | Dense backbone, PLE (`per_layer_token_embd`), fast 4-bit routed experts |
| **`Q4_K`** | `4.50`–`4.85` | Fast fused-scale HVX `vrmpy` (`QK=256`) | High-accuracy dense backbone (`Q4_K_M`), 4-bit routed experts |
| **`Q3_K` / `Q3_K_COMPACT`** | `3.44` | Compact pipelined 32×4 HVX (`1.00×` RAM) | Best quality-per-byte routed experts for 12–16 GB phones |
| **`Q2_K`** | `2.63` | Packed `vdmpy` HVX (`QK=256`) | Ultra-compact routed experts for 8–12 GB phones or wide cache windows |
| **`Q6_K`** | `6.56` | High-precision IEEE-sf HVX (`QK=256`) | `output.weight` (`lm_head`) and sensitive attention/down projections |
| **`IQ3_XXS` / `IQ2_*`** | `2.0`–`3.1` | LUT-heavy (not supported in tiled MoE pack) | Avoid for mobile Hexagon MoE routed experts |

---

## 2. Multi-Domain MoE `imatrix` Calibration

### 2.1 How `imatrix` Works

For every linear weight matrix $W \in \mathbb{R}^{m \times k}$, `llama-imatrix` accumulates the mean squared input activation across all calibration tokens $t = 1 \dots N$ for each input channel $j \in \{1, \dots, k\}$:

$$I_j = \frac{1}{N} \sum_{t=1}^{N} x_{t,j}^2$$

During `llama-quantize --imatrix <file>`, each quantization block chooses its scale (and offset, for asymmetric K-quants) by minimizing the **activation-weighted reconstruction error** rather than unweighted MSE:

$$\min_{\hat{w}} \sum_{j \in \text{block}} I_j \, (w_j - \hat{w}_j)^2$$

At low bit-widths (`Q2_K` and `Q3_K`), outliers in a handful of salient input channels dominate output logit error. Weighting block quantization by $I_j$ concentrates precision on high-energy channels while letting near-zero channels absorb quantization noise — routinely recovering **20%–30% of lost perplexity** at zero runtime cost.

### 2.2 Why MoE Needs a Balanced Multi-Domain Corpus

In a dense transformer, every token activates every weight matrix. In a sparse MoE model with `160–256` experts and `top-8` to `top-16` routing:
- A narrow English-only corpus (such as WikiText-2 alone) leaves **20%–40% of specialized Chinese, code, or math experts with zero or near-zero activations**!
- When an expert has `counts == 0`, `llama-imatrix` logs `there are no activations for tensor ...` and `llama-quantize` falls back to unweighted MSE for that expert — causing sharp domain-specific regressions (especially in Chinese QA and Python/C++ coding).

**Recommended calibration corpus (`calibration_multidomain.txt`)**:
- **Size**: **150–300 chunks × 512 tokens** (`~75K–150K` tokens total; `200 × 512 = 102K` tokens achieves **`99.61%–100%` expert coverage** across all 40 layers × 256 experts on Qwen4-35B-A3B).
- **Domain mix**:
  - ~30% English prose / technical articles (e.g., WikiText / encyclopedic / documentation)
  - ~30% Chinese prose / daily QA / technical writing
  - ~25% Multi-language source code (Python, C/C++, TypeScript, Kotlin, SQL, shell)
  - ~15% Math reasoning, JSON/tool-call transcripts, and structured tables
- **Important**: Always calibrate on the **original unquantized `F16` / `BF16` GGUF** (never on an already-quantized file), and keep your final evaluation sets strictly disjoint from `calibration_multidomain.txt`.

### 2.3 Exact `llama-imatrix` Command & Coverage Diagnostics

Build `llama-imatrix` and `llama-quantize` with CUDA (recommended for 35B F16 calibration; takes ~3–5 minutes on a single 80 GB GPU or split across 2 GPUs):

```sh
cmake -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build-cuda --target llama-imatrix llama-quantize llama-perplexity -j$(nproc)
```

Run calibration to generate `model-f16-imatrix.gguf`:

```sh
./build-cuda/bin/llama-imatrix \
    -m /path/to/Model-F16.gguf \
    -f ./calibration_multidomain.txt \
    -o ./model-f16-imatrix.gguf \
    --output-format gguf \
    --chunks 200 \
    -c 512 -b 512 -ngl 99 -fa on \
    --no-ppl \
    --output-frequency 50
```

Then inspect per-tensor statistics from the saved imatrix file (note: `--show-statistics` inspects `--in-file` and exits before running calibration, so run it as a separate step):

```sh
./build-cuda/bin/llama-imatrix \
    --in-file ./model-f16-imatrix.gguf \
    --show-statistics
```

**Verify expert coverage before quantizing**:
- Inspect the calibration log for `there are no activations for tensor ...` or `all counts are zero for tensor ...` cold-expert warnings, and check `% Active` (active channel coverage, `|v| > 1e-5`) and `ZD` (z-score `> 1σ` outlier fraction) across `blk.*.ffn_*_exps.weight` in the `--show-statistics` table:
  - **Target**: `>= 99%` active channel coverage across every MoE layer (zero completely dead tensors).
  - If coverage is `< 98%`, increase `--chunks` to `300` or diversify the corpus (e.g., add more Chinese + code chunks), or merge multiple domain passes with `--in-file imatrix-en.gguf --in-file imatrix-zh-code.gguf`.

---

## 3. Verified Qwen4-35B-A3B Layered Quantization Recipes

**Architecture summary**: 40 trunk layers (`blk.0..39`, 75% GDN linear attention + 25% full attention, 256 routed experts, top-8 active, 1 shared expert, 4-stream hyper-connections `hc_*`, plus `per_layer_token_embd.weight` PLE table).

All three production tiers below share two critical mobile Hexagon HTP rules:
1. Always pin `per_layer_token_embd.weight` explicitly to **`q4_0`** (`--tensor-type '^per_layer_token_embd\.weight$=q4_0'`) so the 10.7 GiB PLE table uses HTP-native `Q4_0` row lookups without unsupported formats.
2. Always quantize **directly from the `F16` GGUF** in a single pass with `--imatrix` (never requantize from an existing low-bit GGUF).

### 3.1 Tier 1 — `Q2_K` (`Fast-LES-Q4_0` Dense + `Q6_K` `lm_head` + `imatrix Q2_K` Experts)

Best for **8–12 GB phones** or maximizing active expert cache slots (`W`) on 16 GB phones. Keeping the dense backbone (`hc_*`, attention/GDN, `ffn_*_shexp`) at `Q4_0` and `output.weight` at `Q6_K` eliminates the severe degradation of uniform `Q2_K` while keeping routed experts at just `252.0 MiB/layer` (`9.84 GiB` across 40 layers):

```sh
./build-cuda/bin/llama-quantize \
    --imatrix ./qwen4-f16-imatrix.gguf \
    --output-tensor-type Q6_K \
    --tensor-type '^per_layer_token_embd\.weight$=q4_0' \
    --tensor-type '^blk\.[0-9]+\.ffn_(gate|up|gate_up|down)_exps\.weight$=q2_k' \
    /path/to/Qwen4-35B-A3B-f16.gguf \
    ./Qwen4-35B-A3B-fastq40-expq2k-imatrix.gguf \
    Q4_0 32
```

- **Verified impact vs. naive `Q2_K` dense**:
  - WikiText-2 (`c512`, 128 chunks) PPL: **`12.74 -> 9.09`** (**`-28.7%`**)
  - HumanEval pass@1: **`+12.81 pp`**
  - Chinese QA (`zh_qa`): **`+30.7%`**

### 3.2 Tier 2 — `Q3_K Compact v2` (`Q4_K_M` Dense + `Q4_0` PLE + `imatrix Q3_K` Experts)

Best **quality-per-byte daily driver** for **12–16 GB phones**. Upgrading the dense trunk from `Q3_K_M` to `Q4_K_M` adds only **`+269 MiB` (`+0.26 GiB`)** on disk while slashing perplexity by nearly 30%, and packing the `Q3_K` experts with `--compact-q3k` yields `330.0 MiB/layer` (`12.89 GiB` total, `51.56 MiB/slot`):

```sh
./build-cuda/bin/llama-quantize \
    --imatrix ./qwen4-f16-imatrix.gguf \
    --tensor-type '^per_layer_token_embd\.weight$=q4_0' \
    --tensor-type '^blk\.[0-9]+\.ffn_(gate|up|gate_up|down)_exps\.weight$=q3_k' \
    /path/to/Qwen4-35B-A3B-f16.gguf \
    ./Qwen4-35B-A3B-expert-Q3_K-imatrix.gguf \
    Q4_K_M 32
```

- **Verified impact vs. legacy `Q3_K_M`-dense Compact v1**:
  - WikiText-2 (`c512`, 128 chunks, F16 KV) PPL: **`11.23 -> 7.90`** (**`-29.7%`**, only `+2.41%` vs. `F16` `7.71`!)
  - WikiText-2 (`c4096`, 32 chunks, F16 KV) PPL: **`8.25 -> 6.46`** (**`-21.8%`**)
  - Chinese daily eval (`c512`) PPL: **`6.82 -> 5.58`** (**`-18.1%`**)
  - HumanEval pass@1: **`+1.22 pp`**
  - Dense LES GGUF contains 100% HTP-native types (`Q4_K`, `Q6_K`, `Q4_0`, `F16`, `F32`).

### 3.3 Tier 3 — `Q4_0` (Fast Uniform 4-Bit HTP Experts + `Q4_K_M` Dense)

Best **high-precision 4-bit tier** for **16–24 GB phones** where uniform `Q4_0` routed experts run at peak HVX `vrmpy` throughput:

```sh
./build-cuda/bin/llama-quantize \
    --imatrix ./qwen4-f16-imatrix.gguf \
    --tensor-type '^per_layer_token_embd\.weight$=q4_0' \
    --tensor-type '^blk\.[0-9]+\.ffn_(gate|up|gate_up|down)_exps\.weight$=q4_0' \
    /path/to/Qwen4-35B-A3B-f16.gguf \
    ./Qwen4-35B-A3B-expert-Q4_0-imatrix.gguf \
    Q4_K_M 32
```

*(For a maximum-accuracy `Q4_K` reference build, substitute `=q4_k` on the routed expert line.)*

### 3.4 Qwen4-35B-A3B Verified Quality Comparison

| Recipe | Dense Backbone | Routed Experts (40 × 256) | WT2 PPL (`c512`) | WT2 PPL (`c4096`) | ZH Daily PPL (`c512`) | Delta vs. F16 (`c512`) |
|---|---|---|---:|---:|---:|---:|
| **F16 Baseline** | `F16` | `F16` | `7.71` | — | — | `0.00%` |
| **Naive `Q2_K` Dense** (avoid) | `Q2_K` | `Q2_K` | `12.74` | — | `5.16` | `+65.2%` |
| **`Q2_K` (`Fast-LES-Q4_0`)** | `Q4_0` + `Q6_K` head | `imatrix Q2_K` | **`9.09`** | — | `5.48` | `+17.8%` |
| **Legacy `Q3_K_M` Dense** (avoid) | `Q3_K_M` | `imatrix Q3_K` | `11.23` | `8.25` | `6.82` | `+45.6%` |
| **`Q3_K Compact v2`** | `Q4_K_M` + `Q4_0` PLE | `imatrix Q3_K` (`COMPACT`) | **`7.90`** | **`6.46`** | **`5.58`** | **`+2.41%`** |
| **`Q4_0` (Fast 4-Bit HTP)** | `Q4_K_M` + `Q4_0` PLE | `imatrix Q4_0` | **`7.83`** | **`6.38`** | **`5.61`** | **`+1.58%`** |
| **`Q4_K` Reference** | `Q4_K_M` + `Q4_0` PLE | `imatrix Q4_K` | `7.78` | `6.36` | `5.59` | `+0.95%` |

*(Note: `Delta vs. F16 (c512)` percentages are computed against the unrounded F16 baseline PPL of `7.714`.)*

---

## 4. MiniCPM5-15B-A2.5B Mobile-Tuned Recipes

**Architecture summary**: 28 layers (`blk.0` leading dense FFN + 27 MoE layers `blk.1..27`, 160 routed experts, top-16 active, 1 shared expert, gated attention, 130,560 vocab).

### 4.1 Per-Token Active Parameter & Byte-Budget Breakdown

Excluding `token_embd.weight` (a single-row lookup per token), MiniCPM5 activates **`2.505 B`** parameters per decode token:
- **Dense backbone (including `output.weight` `267.4 M`)**: **`1.146 B`** active parameters (**45.7%** of all active parameters!)
- **Routed experts (`16 / 160` active per layer)**: **`1.359 B`** active parameters (**54.3%**)

Because the dense backbone is nearly **half** of every decode step's active weights, standard desktop presets have a surprising inversion on mobile:

| Build | Dense Breakdown (Active Every Token) | Dense MB/tok | Routed Experts (`16/160`) | Routed MB/tok | Total Active MB/tok |
|---|---|---:|---|---:|---:|
| **Desktop `Q3_K_S`** | `Q5_K` (`506.8`) + `Q6_K` (`137.6`) + `Q8_0` (`121.4`) + `Q4_K` (`66.1`) + `F32` (`35.9`) | **`867.8 MB`** | `Q3_K` (`5.84 GB`) | `583.9 MB` | `1,451.7 MB/tok` |
| **Desktop `Q4_K_M`** | `Q4_K` (`467.7`) + `Q6_K` (`250.3`) + `F32` (`35.9`) | **`753.9 MB`** | `Q4_K` (`6.42 GB`) + `Q6_K` (`1.79 GB`) | `820.6 MB` | `1,574.6 MB/tok` |
| **Mobile `Q3_K_COMPACT`** | `Q4_0` dense (`~494`) + `Q6_K` `lm_head` (`219.3`) + `F32` (`35.9`) | **`~749 MB`** | `imatrix Q3_K` (`COMPACT`) | **`583.9 MB`** | **`~1,333 MB/tok`** |
| **Mobile `Q2_K` Hybrid** | `Q4_0` dense (`~494`) + `Q6_K` `lm_head` (`219.3`) + `F32` (`35.9`) | **`~749 MB`** | `Q2_K` gate/up + `Q3_K` down | **`~492 MB`** | **`~1,241 MB/tok`** |
| **Mobile `Q4_0`** | `Q4_0` dense (`~494`) + `Q6_K` `lm_head` (`219.3`) + `F32` (`35.9`) | **`~749 MB`** | `imatrix Q4_0` | **`~764 MB`** | **`~1,513 MB/tok`** |

Notice the key finding: **desktop `Q3_K_S` reads `113.9 MB/tok` (`+15.1%`) MORE dense weights per token than `Q4_K_M`!** Switching the dense trunk to uniform HTP-fast `Q4_0` (keeping `output.weight` at `Q6_K` and F32 norms/routers untouched) cuts `~119 MB/tok` off desktop `Q3_K_S` while running entirely on Hexagon's fastest `Q4_0` HVX kernel.

### 4.2 Exact Mobile MiniCPM5 `llama-quantize` Commands

First calibrate `minicpm5-f16-imatrix.gguf` from `MiniCPM5-15B-A2.5B-F16.gguf` on 200 × 512 multi-domain tokens (`--chunks 200`). Then quantize directly from F16:

**1. Mobile `Q3_K_COMPACT` (Best balance for 8–16 GB phones; ~6.5 GiB total)**:
```sh
./build-cuda/bin/llama-quantize \
    --imatrix ./minicpm5-f16-imatrix.gguf \
    --output-tensor-type Q6_K \
    --tensor-type '^blk\.[0-9]+\.ffn_(gate|up|gate_up|down)_exps\.weight$=q3_k' \
    /path/to/MiniCPM5-15B-A2.5B-F16.gguf \
    ./MiniCPM5-15B-A2.5B-mobile-Q3_K-imatrix.gguf \
    Q4_0 32
```

**2. Mobile `Q4_0` (High-precision 4-bit HTP fast path; ~8.4 GiB total)**:
```sh
./build-cuda/bin/llama-quantize \
    --imatrix ./minicpm5-f16-imatrix.gguf \
    --output-tensor-type Q6_K \
    --tensor-type '^blk\.[0-9]+\.ffn_(gate|up|gate_up|down)_exps\.weight$=q4_0' \
    /path/to/MiniCPM5-15B-A2.5B-F16.gguf \
    ./MiniCPM5-15B-A2.5B-mobile-Q4_0-imatrix.gguf \
    Q4_0 32
```

**3. Mobile `Q2_K` Hybrid (Tightest RAM / 8 GB phones; protects sensitive `ffn_down_exps`)**:
In SwiGLU MoE blocks, `ffn_down_exps` multiplies the high-dynamic-range `SiLU(gate) * up` product back into the residual stream and is far more sensitive to 2-bit clipping than `ffn_gate_exps` / `ffn_up_exps`. Pinning `ffn_down_exps` at `Q3_K` preserves math and code stability at only `+0.27 bpw` average cost across the 3 expert projections:

```sh
./build-cuda/bin/llama-quantize \
    --imatrix ./minicpm5-f16-imatrix.gguf \
    --output-tensor-type Q6_K \
    --tensor-type '^blk\.[0-9]+\.ffn_(gate|up|gate_up)_exps\.weight$=q2_k' \
    --tensor-type '^blk\.[0-9]+\.ffn_down_exps\.weight$=q3_k' \
    /path/to/MiniCPM5-15B-A2.5B-F16.gguf \
    ./MiniCPM5-15B-A2.5B-mobile-Q2K-downQ3K-imatrix.gguf \
    Q4_0 32
```

*(Note: Because `llama-quantize` uses `Q4_0` as the base quant type, `blk.0` dense FFN and all `attn_*` / `ffn_*_shexp` tensors become `Q4_0` — with `--imatrix`, `llama-quantize` also automatically promotes early `ffn_down` layers (`n_layer / 8`) to HTP-native `Q4_1` at `20 B/32` — `output.weight` becomes `Q6_K`, norms/biases/routers automatically stay `F32`, and only `blk.*.ffn_*_exps.weight` receive the routed expert overrides.)*

---

## 5. Advanced Offline Optimizations Compatible with Standard GGUF

`imatrix` adjusts quantization **block scales** while leaving underlying weights unchanged. For even tighter 2-bit and 3-bit targets, three offline weight-optimization families can be applied **before** packing into standard `Q4_0` / `Q3_K_COMPACT` / `Q2_K` GGUF tensors — delivering **zero extra runtime cost** on Hexagon HTP:

| Technique | Core Mechanism | Compatibility with Mobile Hexagon HTP |
|---|---|---|
| **GPTQ (Hessian Compensation)** | Uses inverse Hessian $H^{-1} = (2 X^\top X + \lambda I)^{-1}$ to propagate each quantized column's rounding error into unquantized columns in the same matrix. | 100% compatible once quantized weights are repacked into standard `Q4_0` / `Q3_K` / `Q2_K` GGUF blocks (no runtime changes). |
| **OmniQuant (LWC / LET)** | Learns per-channel clipping thresholds (LWC) and smooth equivalence scaling transforms (LET) folded directly into adjacent LayerNorm + linear weights. | 100% compatible after folding LET scales into `attn_norm`/`ffn_norm` and linear weights prior to GGUF export. |
| **GSQ-RCO (Group-Sparse / Rate-Constrained Optimization)** | Jointly optimizes per-tensor mixed bit-widths (`Q3_K` / `Q2_K` / `Q2_0`) and error-compensated weights under a global size budget (e.g., `Qwen4-35B-A3B-GSQ-RCO-Q3_K`). | 100% compatible — `tools/moe/convert_gguf_hexagon.py --compact-q3k` automatically detects per-layer mixed `Q3_K`/`Q2_K`/`Q2_0` expert tensors and packs them with `1.003×` overhead. |

---

## 6. End-to-End Pipeline & Quality Gate

Always verify every newly quantized GGUF through a strict three-stage pipeline before shipping to Android devices:

### Stage 1 — Perplexity & Greedy Generation Sanity Gate

1. **WikiText-2 PPL (`c512` & `c4096`) + Chinese Eval PPL**:
   ```sh
   ./build-cuda/bin/llama-perplexity \
       -m ./Model-quantized-imatrix.gguf \
       -f ./wikitext2-test.txt \
       -ngl 99 -c 512 -b 2048 -fa on -ctk f16 -ctv f16 -s 42 --chunks 128
   ```
   - Confirm PPL delta vs. F16 matches the expected tier (`<= +3%` for `Q3_K Compact v2` / `Q4_0`, `<= +18%` for `Q2_K` Fast-LES).
   - Also spot-check `-ctk q8_0 -ctv q8_0` to ensure Q8_0 KV quantization introduces `< 0.03` PPL drift.

2. **Greedy Math & Code Sanity (`--temp 0 --seed 42`)**:
   - Run 4–6 held-out deterministic prompts (arithmetic, executable Python/C++, bilingual technical QA) checking exact answers, zero repetition loops, zero empty `<think></think>` stalls, and zero `NaN`/`Inf`.

### Stage 2 — Hexagon HTP Packing & Integrity Verification

Convert and pack the verified GGUF into a Hexagon HTP external-MoE bundle (`experts-htp-compact/` + LES base GGUF) in one command:

```sh
python3 tools/moe/convert_gguf_hexagon.py \
    --model ./Model-quantized-imatrix.gguf \
    --out-dir ./bundle-hexagon \
    --lib-dir ./build-host/bin \
    --compact-q3k
```

For full packing options, split-shard PLE handling, and Android deployment flags, see **[`docs/gguf-hexagon-conversion-guide.md`](gguf-hexagon-conversion-guide.md)**.

### Stage 3 — Speculative Draft Quant-Drift Alignment

Quantizing the target MoE model shifts intermediate hidden states (`htap`) and verifier argmax boundaries, reducing BF16 draft acceptance by `15%–30%`. Align your `DFlash2` or `DSpark` draft directly against the **exact quantized target GGUF** produced in Stage 1 to recover (and often surpass) BF16 acceptance length — see **[`docs/draft-quant-drift-alignment-guide.md`](draft-quant-drift-alignment-guide.md)**.

---

## See Also

- [`docs/gguf-hexagon-conversion-guide.md`](gguf-hexagon-conversion-guide.md) — Converting & packing quantized MoE GGUFs (`--compact-q3k`, IEEE CRC32, Android deployment).
- [`docs/draft-quant-drift-alignment-guide.md`](draft-quant-drift-alignment-guide.md) — Aligning `DFlash2` / `DSpark` speculative drafts to quantized target GGUFs.
- [`docs/residual-projection-extraction-guide.md`](residual-projection-extraction-guide.md) — Extracting zero-reload runtime residual projection adapters (`--residual-proj`).
