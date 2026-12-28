# Mobile MoE `imatrix` Calibration & Layered GGUF Quantization Guide

This guide documents how to calibrate multi-domain importance matrices (`imatrix`) and build **layered, mobile-tuned GGUF quantizations** for sparse Mixture-of-Experts (MoE) LLMs — specifically **Qwen4-35B-A3B** and **MiniCPM5-15B-A2.5B** — targeting Qualcomm Snapdragon Hexagon HTP (NPU) and memory-bandwidth-bound mobile inference.

Every `llama-imatrix` and `llama-quantize` command below matches the exact CLI flags in [`tools/imatrix/imatrix.cpp`](../tools/imatrix/imatrix.cpp) and [`tools/quantize/quantize.cpp`](../tools/quantize/quantize.cpp).

---

## 1. Why Mobile NPU MoE Needs Custom Layered Recipes

During autoregressive decode (`T = 1`–`6` tokens/step), mobile LLMs are strictly **DRAM-bandwidth bound** (typically `60–90 GB/s` sustained LPDDR5X). Every megabyte trimmed from the **per-token active weight bytes** translates directly into higher `tok/s`, while every gigabyte trimmed from **routed expert storage** expands the on-device expert cache window `W` and eliminates UFS flash stalls.

Desktop GGUF presets (`Q2_K`, `Q3_K_S`, `Q3_K_M`, `Q4_K_M`, `IQ3_XXS`) break down on mobile NPUs for three reasons:

1. **Hexagon HTP native formats (scalar/K-quants & 16-entry `vlut16` `IQ*_NL*`) vs. unsupported desktop multi-codebook `IQ*` formats**:
   - On Hexagon HTP, **`Q4_0`**, **`Q3_K_COMPACT`**, **`Q2_K`**, **`Q4_K`**, and **`Q6_K`** run on dedicated compact L1D scalar-broadcast HVX `vrmpy` / `vdmpy` decode kernels and HMX tiled prefill pipelines.
   - In addition, Hexagon HTP natively accelerates **16-entry `vlut16` nonlinear Lloyd-Max formats** — **`IQ4_NL`** (`4.50 bpw`, `QK=32`), **`IQ5_NL_G16`** (`5.50 bpw`, `QK=16`, UE5M3 scale), **`IQ3_NL_G16`** (`3.50 bpw`, `QK=16`, UE5M3 scale), and **`IQ2_NL_G16`** (`2.50 bpw`, `QK=16`, UE5M3 scale) — with 0-spill HVX `vlut16` decode kernels, software-pipelined HMX prefill dequantizers, pure-HVX `GET_ROWS`, and **`1.000×` zero-bloat** tiled packing in `tools/moe/pack_hexagon.py`. These formats enable **Pure-NPU Zero-K-Quant** builds (`IQ5_NL_G16` + `IQ4_NL` dense backbone + `IQ3_NL_G16` or `IQ2_NL_G16` routed experts) with zero K-quant tensors anywhere in the GGUF.
   - By contrast, desktop multi-codebook lookup-table formats (**`IQ3_XXS`**, **`IQ2_XXS`**, **`IQ2_XS`**, **`IQ2_S`**, **`IQ1_S`**, **`IQ1_M`**, **`IQ3_S`**, **`IQ4_XS`**) rely on large multi-entry codebook gathers that inflate HVX cycle count and are **not supported** by the Hexagon tiled expert packer (`tools/moe/pack_hexagon.py`).
2. **Dense backbone vs. routed expert asymmetry**:
   - In a sparse MoE model, **100% of dense weights** (attention/GDN projections, shared experts, hyper-connections, `output.weight`) are read on **every single token**, yet account for only **~10–15% of total model size** (excluding lookup-only embeddings).
   - Quantizing the dense backbone down to `Q2_K` or `Q3_K_M` saves almost no storage (`~0.25 GiB`), yet causes catastrophic perplexity collapse (`+2.0` to `+3.6` PPL!). Conversely, over-promoting dense projections to `Q5_K`/`Q8_0` (as desktop `Q3_K_S` does) silently inflates per-token DRAM reads by `+15%`.
   - **Rule of thumb**: Keep the **dense backbone** at crisp, HTP-fast 4-bit/5-bit (**Pure-NPU `IQ4_NL` + `IQ5_NL_G16`**, or `Q4_0`/`Q4_K_M` + `Q6_K` `output.weight`) with `per_layer_token_embd.weight` (PLE) at `IQ4_NL` or `Q4_0`, while compressing the **routed experts** (`ffn_{gate,up,down}_exps`) to PTQ/imatrix-calibrated `IQ3_NL_G16`, `IQ2_NL_G16`, `Q3_K` (`Q3_K_COMPACT`), `Q2_K`, or `IQ4_NL`/`Q4_0`.
3. **Zero-inflation Hexagon packing (`1.000×`)**:
   - All Hexagon NPU-native `IQ*_NL*` formats (`IQ4_NL`, `IQ5_NL_G16`, `IQ3_NL_G16`, `IQ2_NL_G16`, plus group-32 `IQ3_NL`/`IQ2_NL`) pack into `1.000×` zero-padding tiles (`576 B` / `32×32` for `IQ4_NL`; `1408 B` / `896 B` / `640 B` per `32×64` tile for `IQ5`/`IQ3`/`IQ2`).
   - Standard GGUF `Q3_K` packs 110 bytes per 256-weight superblock (`3.4375 bpw`). Using `tools/moe/pack_hexagon.py --compact-q3k` repacks `Q3_K` routed experts into `Q3_K_COMPACT` (`1.000×` size inflation, `4096 B` `O_DIRECT`-aligned) with native HVX unpacking — saving `~14%` HTP RAM versus padded `Q3_K` tiles.

| Format | Bits / Weight (Eff.) | Block Size (`QK`) | Hexagon HTP Fast Path | Best Role in Mobile MoE |
|---|---:|---:|---|---|
| **`IQ4_NL`** | `4.50` | `32` | Native HVX `vlut16` + HMX + `GET_ROWS` (`1.000×` tile) | `token_embd`, `per_layer_token_embd` (PLE), Pure-NPU dense backbone, 4-bit routed experts |
| **`IQ5_NL_G16`** | `5.50` | `16` | Native HVX `vlut16` + HMX (`UE5M3` scale, `1.000×` tile) | Zero-K-quant replacement for `Q5_K`/`Q6_K` on `output.weight`, `attn_v`, `attn_qkv`, `attn_output`, `ffn_down_shexp`, `ssm_out` |
| **`IQ3_NL_G16`** | `3.50` | `16` | Native HVX `vlut16` + HMX (`UE5M3` scale, `1.000×` tile) | Primary Pure-NPU 3.5-bit routed experts (`SwiGLU-AWQ + MoE-Reg GPTQ`) |
| **`IQ2_NL_G16`** | `2.50` | `16` | Native HVX `vlut16` + HMX (`UE5M3` scale, `1.000×` tile) | Ultra-compact Pure-NPU 2.5-bit routed experts (`AWQ + GPTQ + Exact-CD`) |
| **`Q4_0`** | `4.50` | `32` | Scalar-broadcast `vrmpy` + HMX + `GET_ROWS` (`1.000×` tile) | Classic dense backbone, PLE (`per_layer_token_embd`), fast 4-bit routed experts |
| **`Q4_K`** | `4.50`–`4.85` | `256` | Fused-scale HVX `vrmpy` (`1.111×` tile) | High-accuracy K-quant dense backbone (`Q4_K_M`), 4-bit routed experts |
| **`Q3_K` / `Q3_K_COMPACT`** | `3.44` | `256` | Compact pipelined 32×4 HVX (`1.000×` compact RAM) | K-quant routed experts for 12–16 GB phones |
| **`Q2_K`** | `2.63` | `256` | Packed `vdmpy` HVX (`1.000×` tile) | K-quant 2-bit routed experts for 8–12 GB phones |
| **`Q6_K`** | `6.56` | `256` | High-precision IEEE-sf HVX (`1.067×` tile) | K-quant `output.weight` (`lm_head`) and sensitive projections |
| **`IQ3_XXS`, `IQ2_XXS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `IQ3_S`, `IQ4_XS`** | `1.5`–`4.25` | `256` | Multi-codebook desktop LUT (**unsupported** in Hexagon tiled MoE pack) | Avoid for mobile Hexagon MoE — use `IQ{2,3,4,5}_NL*` instead |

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

## 5. Pure-NPU Zero-K-Quant Recipes & Hessian PTQ Calibration (`tools/moe/ptq/`)

While `imatrix` improves per-block scale selection, combining Hexagon's **16-entry `vlut16` nonlinear formats** (`IQ4_NL`, `IQ5_NL_G16`, `IQ3_NL_G16`, `IQ2_NL_G16`) with second-order offline PTQ (**SwiGLU-AWQ + MoE-Regularized GPTQ + Exact-CD**) achieves near-FP16 accuracy at `3.50 bpw` (and strong 2.5-bit recovery at `2.50 bpw`) with **zero K-quant tensors** and **zero inference tax** on Hexagon HTP.

### 5.1 Pure-NPU Zero-K-Quant Base Quantization

Build a strict Zero-K-Quant base GGUF directly from `F16` using `IQ4_NL` as the base type, `IQ5_NL_G16` for sensitive dense projections and `output.weight`, and `IQ3_NL_G16` (or `IQ2_NL_G16`) for routed experts:

```sh
./build-cuda/bin/llama-quantize \
    --imatrix ./model-f16-imatrix.gguf \
    --token-embedding-type iq4_nl \
    --output-tensor-type iq5_nl_g16 \
    --tensor-type "attn_v\.weight=iq5_nl_g16" \
    --tensor-type "attn_qkv\.weight=iq5_nl_g16" \
    --tensor-type "attn_output\.weight=iq5_nl_g16" \
    --tensor-type "ffn_down_shexp\.weight=iq5_nl_g16" \
    --tensor-type "ssm_out\.weight=iq5_nl_g16" \
    --tensor-type "ffn_.*_exps\.weight=iq3_nl_g16" \
    /path/to/Model-F16.gguf \
    ./Model-PureNPU-IQ5G16-IQ4NL-expIQ3G16-imatrix.gguf \
    IQ4_NL 16
```

*(For 2.5-bit routed experts, replace `iq3_nl_g16` with `iq2_nl_g16`.)*

**Two critical flags to watch**:
1. **Prevent silent K-quant promotion (`--output-tensor-type iq5_nl_g16` and `--tensor-type "attn_qkv\.weight=iq5_nl_g16"`)**:
   - In `src/llama-quant.cpp`, `output.weight` defaults to `Q6_K` unless `--output-tensor-type` is specified.
   - `category_is_attn_v()` groups both `attn_v.weight` and `attn_qkv.weight` together and auto-promotes them to `Q5_K` under `LLAMA_FTYPE_MOSTLY_IQ4_NL` whenever `n_gqa >= 4`. Including both `--tensor-type "attn_v\.weight=iq5_nl_g16"` and `--tensor-type "attn_qkv\.weight=iq5_nl_g16"` guarantees **zero K-quant tensors** in the output GGUF.
2. **`per_layer_token_embd.weight` (PLE) 64-bit / `IQ4_NL` / `Q4_0` handling**:
   - On Qwen4-35B-A3B, `per_layer_token_embd.weight` is ~`10.7 GiB` at `4.50 bpw` (exceeding 4 GiB, so Hexagon HTP uses 64-bit byte-offset addressing in `GET_ROWS` together with `GGML_HEXAGON_DMA64=1`).
   - In `src/llama-quant.cpp`, `per_layer_token_embd.weight` follows `--token-embedding-type` by default — so `--token-embedding-type iq4_nl` quantizes both `token_embd.weight` and `per_layer_token_embd.weight` into HTP-native `IQ4_NL` (with pure-HVX `GET_ROWS` parity with `Q4_0`). If you instead want to pin PLE independently (for example, keeping `Q4_0` PLE under a K-quant recipe), pass an explicit `--tensor-type '^per_layer_token_embd\.weight$=q4_0'` (or `=iq4_nl`).

### 5.2 Second-Order Hessian PTQ Calibration (`tools/moe/ptq/`)

After producing the quantized base GGUF above, run the offline GPU PTQ pipeline in [`tools/moe/ptq/`](../tools/moe/ptq/README.md) to replace only the routed expert tensors (`blk.*.ffn_{gate,up,down}_exps.weight`) with second-order calibrated weights while keeping the Pure-NPU dense backbone byte-for-byte identical:

1. **Capture per-expert Hessians** (`tools/moe/ptq/hessian_dump.cpp`):
   Collects per-layer input activations `X_L*.fp16`, routing IDs `ids_L*.i16`, and per-expert FP64 down-projection Hessians `H_down_L*.f32` from the original `F16` GGUF.
2. **SwiGLU-AWQ + MoE-Regularized GPU-GPTQ** (`tools/moe/ptq/ptq_calibrate.py`):
   Solves per-expert algebraic SwiGLU smoothing scales ($W_{\text{up}}' = S^{-1} W_{\text{up}}$, $W_{\text{down}}' = W_{\text{down}} S$, $H_{\text{down}}' = S^{-1} H_{\text{down}} S^{-1}$) followed by shrinkage-regularized full-Hessian GPTQ (`--damp 0.25 --tau-in 4096`) with 3-candidate discrete scale polish.
3. **Exact Full-Hessian Discrete Coordinate Descent (`Exact-CD`)** (`tools/moe/ptq/cd_polish_calibrate.py`):
   Applies 5 alternating sweeps of exact column codebook argmin + exact 16-column UE5M3 scale argmin (strongly recommended for 2.5-bit `IQ2_NL_G16`).
4. **Pack to Zero-Bloat Hexagon LES** (`tools/moe/convert_gguf_hexagon.py` / `tools/moe/pack_hexagon.py`):
   Produces a `1.000×` zero-bloat, `4096 B` `O_DIRECT`-aligned Hexagon LES bundle with per-expert IEEE CRC32 checksums.

See [`tools/moe/ptq/README.md`](../tools/moe/ptq/README.md) for complete build instructions, CLI invocations, fused CuPy NVRTC kernel options (`PTQ_DISABLE_FUSED_CUDA=1` fallback), and CPU unit tests.

---

## 6. Other Offline Optimizations Compatible with Standard GGUF

`imatrix` adjusts quantization **block scales** while leaving underlying weights unchanged. Beyond the built-in `tools/moe/ptq/` pipeline for `IQ{2,3}_NL_G16`, three offline weight-optimization families also target standard `Q4_0` / `Q3_K_COMPACT` / `Q2_K` GGUF tensors at zero runtime cost on Hexagon HTP:

| Technique | Core Mechanism | Compatibility with Mobile Hexagon HTP |
|---|---|---|
| **GPTQ (Hessian Compensation)** | Uses inverse Hessian $H^{-1} = (2 X^\top X + \lambda I)^{-1}$ to propagate each quantized column's rounding error into unquantized columns in the same matrix. | 100% compatible once quantized weights are repacked into standard `Q4_0` / `Q3_K` / `Q2_K` GGUF blocks (no runtime changes). |
| **OmniQuant (LWC / LET)** | Learns per-channel clipping thresholds (LWC) and smooth equivalence scaling transforms (LET) folded directly into adjacent LayerNorm + linear weights. | 100% compatible after folding LET scales into `attn_norm`/`ffn_norm` and linear weights prior to GGUF export. |
| **GSQ-RCO (Group-Sparse / Rate-Constrained Optimization)** | Jointly optimizes per-tensor mixed bit-widths (`Q3_K` / `Q2_K` / `Q2_0`) and error-compensated weights under a global size budget (e.g., `Qwen4-35B-A3B-GSQ-RCO-Q3_K`). | 100% compatible — `tools/moe/convert_gguf_hexagon.py --compact-q3k` automatically detects per-layer mixed `Q3_K`/`Q2_K`/`Q2_0` expert tensors and packs them with `1.003×` overhead. |

---

## 7. End-to-End Pipeline & Quality Gate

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

- [`tools/moe/ptq/README.md`](../tools/moe/ptq/README.md) — Hexagon NPU Zero-K-Quant PTQ calibration toolset (`hessian_dump`, `SwiGLU-AWQ + MoE-Reg GPTQ`, `Exact-CD`, fused CuPy NVRTC kernels).
- [`docs/gguf-hexagon-conversion-guide.md`](gguf-hexagon-conversion-guide.md) — Converting & packing quantized MoE GGUFs (`IQ*_NL*`, `--compact-q3k`, IEEE CRC32, Android deployment).
- [`docs/draft-quant-drift-alignment-guide.md`](draft-quant-drift-alignment-guide.md) — Aligning `DFlash2` / `DSpark` speculative drafts to quantized target GGUFs.
- [`docs/residual-projection-extraction-guide.md`](residual-projection-extraction-guide.md) — Extracting zero-reload runtime residual projection adapters (`--residual-proj`).
