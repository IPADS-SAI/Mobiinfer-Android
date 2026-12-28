# Hexagon NPU Zero-K-Quant PTQ Calibration Toolset (`tools/moe/ptq`)

This directory contains the offline Post-Training Quantization (PTQ) calibration
toolset for Qualcomm Snapdragon Hexagon HTP (NPU) **16-entry `vlut16` nonlinear
formats** (`IQ4_NL`, `IQ2_NL_G16`, `IQ3_NL_G16`, `IQ5_NL_G16`).

All calibrated weights are packed directly into standard GGUF tensors and
converted with [`tools/moe/pack_hexagon.py`](../pack_hexagon.py) into
**`1.000×` zero-bloat**, `4096 B` `O_DIRECT`-aligned Hexagon LES bundles —
delivering second-order PTQ quality improvements with **zero inference tax** on
device.

---

## 1. Hexagon NPU-Native `vlut16` Nonlinear Formats

Unlike desktop multi-codebook `IQ*` formats (`IQ3_XXS`, `IQ2_S`, `IQ1_S`,
`IQ4_XS`), the formats below use compact symmetric Lloyd-Max codebooks decoded
natively in HVX registers via `vlut16` with zero padding in Hexagon tiled
layouts:

| Format | GGML Type ID | Group Size (`QK`) | Scale Format | Bytes / Block | Bits / Weight | Hexagon Tile Size | Disk Inflation | Typical Role |
|---|---:|---:|---|---:|---:|---|---:|---|
| **`IQ4_NL`** | `20` | `32` | FP16 | `18 B` | `4.50` | `576 B` / `32×32` | **`1.000×`** | Embeddings (`token_embd`, PLE), dense backbone, 4-bit experts |
| **`IQ5_NL_G16`** | `47` | `16` | UE5M3 (`uint8`) | `11 B` | `5.50` | `1408 B` / `32×64` | **`1.000×`** | Zero-K-quant high-precision replacement for `Q5_K`/`Q6_K` (`output.weight`, `attn_v`, `attn_qkv`, `attn_output`, `ffn_down_shexp`, `ssm_out`) |
| **`IQ3_NL_G16`** | `46` | `16` | UE5M3 (`uint8`) | `7 B` | `3.50` | `896 B` / `32×64` | **`1.000×`** | Primary 3.5-bit routed MoE experts (`SwiGLU-AWQ + MoE-Reg GPTQ`) |
| **`IQ2_NL_G16`** | `45` | `16` | UE5M3 (`uint8`) | `5 B` | `2.50` | `640 B` / `32×64` | **`1.000×`** | Ultra-compact 2.5-bit routed MoE experts (`AWQ + GPTQ + Exact-CD`) |
| `IQ3_NL` / `IQ2_NL` | `44` / `43` | `32` | FP16 | `14 B` / `10 B` | `3.50` / `2.50` | `896 B` / `640 B` / `32×64` | **`1.000×`** | Group-32 FP16-scale variants (also supported by `pack_hexagon.py`) |

---

## 2. Pure-NPU Zero-K-Quant Recipes

To build a **100% Pure-NPU Zero-K-Quant** GGUF (no `Q5_K` or `Q6_K` anywhere in
the file), quantize the base GGUF from F16 using `IQ4_NL` as the base type and
explicitly override sensitive dense tensors to `IQ5_NL_G16`:

```sh
# 1. Pure-NPU Zero-K-Quant base with IQ3_NL_G16 routed experts (3.50 bpw)
./build/bin/llama-quantize \
    --imatrix /path/to/model-f16-imatrix.gguf \
    --token-embedding-type iq4_nl \
    --output-tensor-type iq5_nl_g16 \
    --tensor-type "attn_v\.weight=iq5_nl_g16" \
    --tensor-type "attn_qkv\.weight=iq5_nl_g16" \
    --tensor-type "attn_output\.weight=iq5_nl_g16" \
    --tensor-type "ffn_down_shexp\.weight=iq5_nl_g16" \
    --tensor-type "ssm_out\.weight=iq5_nl_g16" \
    --tensor-type "ffn_.*_exps\.weight=iq3_nl_g16" \
    /path/to/model-f16.gguf \
    /path/to/model-purenpu-iq3g16-imatrix.gguf \
    IQ4_NL 16
```

For ultra-compact 2.5-bit routed experts, replace `iq3_nl_g16` on the last
`--tensor-type` rule with `iq2_nl_g16`.

> **Why `--output-tensor-type iq5_nl_g16` and `--tensor-type "attn_qkv\.weight=iq5_nl_g16"` are required**:
> In `src/llama-quant.cpp`, `output.weight` defaults to `Q6_K` when
> `--output-tensor-type` is omitted, and `category_is_attn_v()` classifies both
> `attn_v.weight` and `attn_qkv.weight` as attention-V tensors that auto-promote
> to `Q5_K` under `LLAMA_FTYPE_MOSTLY_IQ4_NL` when `n_gqa >= 4`. Pinning both
> flags to `iq5_nl_g16` guarantees a strict **Zero-K-Quant** model.

---

## 3. Step-by-Step PTQ Calibration Pipeline

> **Model geometry note**: The current calibration scripts (`hessian_dump.cpp`,
> `ptq_calibrate.py`, and `cd_polish_calibrate.py`) target the **Qwen4-35B-A3B**
> MoE geometry (`40` routed layers × `256` experts × `n_embd = 2048` ×
> `n_ff = 512` × `top-8`) as a starting point. To calibrate another MoE
> architecture, update the corresponding dimension constants (`N_LAYERS`,
> `N_EXPERTS`, `N_EMBD`, `N_FF`, `N_TOPK` in `hessian_dump.cpp` and the tensor
> shapes in `ptq_calibrate.py` / `cd_polish_calibrate.py`).

### Directory Contents

| File | Purpose |
|---|---|
| `hessian_dump.cpp` | Captures per-layer input activations `X_L*.fp16`, routing IDs `ids_L*.i16`, per-expert FP64 down-projection Hessians `H_down_L*.f32`, and SwiGLU activation statistics from an F16 GGUF. |
| `ptq_calibrate.py` | Runs **SwiGLU-AWQ** + **MoE-Regularized GPU-GPTQ** (`--damp 0.25 --tau-in 4096`) and patches the 120 routed expert tensors in-place into a copy of the base GGUF. |
| `cd_polish_calibrate.py` | Runs **SwiGLU-AWQ + MoE-Reg GPTQ + Exact Full-Hessian Discrete Coordinate Descent (`Exact-CD`)** (5 alternating codebook + UE5M3 scale sweeps) for `IQ2_NL_G16`, `IQ3_NL_G16` and layer-wise Mix23. |
| `fused_ptq_kernels.py` | CuPy NVRTC fused CUDA C++ kernels (`quantize_blocks_weighted_cuda`, `gptq_quantize_batch_cuda`, `exact_cd_polish_cuda`) with zero external `nvcc` dependency. |
| `nl_packers.py` | Bit-exact CPU NumPy and GPU PyTorch packers/unpackers/dequantizers for `IQ2_NL`, `IQ2_NL_G16`, and `IQ3_NL_G16`. |
| `gguf_io.py` | Pure-Python GGUF v2/v3 header parser and byte-size validator for in-place expert patching. |
| `verify_dequant.cpp` | C++ helper calling `ggml_get_type_traits()->to_float` to verify bit-exact parity between Python packers and `ggml-quants.c`. |
| `test_nl_packers.py` | CPU-only `unittest` suite verifying UE5M3 conversion, bit layouts, roundtrip accuracy, and `gguf_io` validation. |

### Step 1 — Build `llama-quantize`, `hessian_dump`, and `verify_dequant`

Build the main CMake project first (with `-DGGML_CUDA=ON` on a GPU workstation for
fast Hessian capture):

```sh
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build --target llama-imatrix llama-quantize llama-perplexity llama ggml -j$(nproc)

# Build hessian_dump against the repo build tree
g++ -O3 -std=c++17 -fopenmp \
    tools/moe/ptq/hessian_dump.cpp \
    -Iinclude -Iggml/include \
    -Lbuild/bin -Wl,-rpath,'$ORIGIN' \
    -lllama -lggml -lggml-base \
    -o build/bin/hessian_dump

# Optional: build verify_dequant for bit-exact C++ dequant verification
g++ -O3 -std=c++17 \
    tools/moe/ptq/verify_dequant.cpp \
    -Iggml/include \
    -Lbuild/bin -Wl,-rpath,'$ORIGIN' \
    -lggml-base \
    -o build/bin/verify_dequant
```

### Step 2 — Capture Multi-Domain `imatrix` and Per-Expert Hessians

```sh
# 2a. Compute imatrix (for dense backbone + initial expert quantization)
./build/bin/llama-imatrix \
    -m /path/to/model-f16.gguf \
    -f /path/to/calibration_multidomain.txt \
    -o /path/to/model-f16-imatrix.gguf \
    --output-format gguf --chunks 400 -c 512 -b 512 -ngl 99 -fa on --no-ppl

# 2b. Dump per-layer activations and exact per-expert H_down Hessians
CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=16 \
./build/bin/hessian_dump \
    /path/to/model-f16.gguf \
    /path/to/calibration_multidomain.txt \
    /path/to/hessians \
    400 512 4
```

### Step 3 — Quantize Base GGUF & Calibrate Routed Experts (`SwiGLU-AWQ + MoE-Reg GPTQ`)

Generate the base GGUF with `./build/bin/llama-quantize` (Section 2), then run
`ptq_calibrate.py`:

```sh
python3 tools/moe/ptq/ptq_calibrate.py \
    --fmt iq3_nl_g16 \
    --method awq_gptq \
    --base-gguf /path/to/model-purenpu-iq3g16-imatrix.gguf \
    --f16-gguf /path/to/model-f16.gguf \
    --hess-dir /path/to/hessians \
    --out-gguf /path/to/model-purenpu-iq3g16-awq-gptq.gguf \
    --gpus 0,1 \
    --damp 0.25 \
    --tau-in 4096 \
    --batch-exp 32
```

### Step 4 — Optional Exact-CD Polish (Recommended for 2.5-bit `IQ2_NL_G16`)

For 2.5-bit `IQ2_NL_G16` (or to squeeze maximum accuracy out of `IQ3_NL_G16`),
run `cd_polish_calibrate.py` which initializes with `SwiGLU-AWQ + MoE-Reg GPTQ`
and applies 5 full sweeps of exact discrete coordinate descent over both
codebook indices and UE5M3 block scales:

```sh
python3 tools/moe/ptq/cd_polish_calibrate.py \
    --fmt iq2_nl_g16 \
    --base-gguf /path/to/model-purenpu-iq2g16-imatrix.gguf \
    --f16-gguf /path/to/model-f16.gguf \
    --hess-dir /path/to/hessians \
    --out-gguf /path/to/model-purenpu-iq2g16-awq-gptq-cd.gguf \
    --gpus 0,1 \
    --damp 0.25 \
    --damp-down 0.08 \
    --tau-in 4096 \
    --sweeps 5
```

### Step 5 — Pack into a Zero-Bloat Hexagon LES Bundle

Pack the calibrated GGUF into a `1.000×` zero-bloat, `4096 B` `O_DIRECT`-aligned
Hexagon LES bundle (see [`docs/gguf-hexagon-conversion-guide.md`](../../../docs/gguf-hexagon-conversion-guide.md)):

```sh
python3 tools/moe/convert_gguf_hexagon.py \
    --model /path/to/model-purenpu-iq3g16-awq-gptq.gguf \
    --out-dir /path/to/bundle-purenpu-iq3g16 \
    --lib-dir ./build-host/bin
```

---

## 4. Fused CuPy NVRTC Kernels & Fallback

`fused_ptq_kernels.py` JIT-compiles three register-resident CUDA C++ kernels via
CuPy NVRTC (no external `nvcc` required, cached automatically on disk) and runs
directly on PyTorch's active CUDA stream:

1. `quantize_blocks_weighted_cuda` — 3-seed + 3-iter weighted Lloyd-Max + UE5M3/FP16 scale search.
2. `gptq_quantize_batch_cuda` — per-block weighted Lloyd-Max + 3-scale inner GPTQ compensation.
3. `exact_cd_polish_cuda` — multi-sweep register-resident Exact-CD (Phase 1 column codebook + Phase 2 16-col UE5M3 scale).

If CuPy is not installed or you want to force the reference zero-sync PyTorch
implementation for differential testing, set:

```sh
export PTQ_DISABLE_FUSED_CUDA=1
```

---

## 5. Running CPU Unit Tests

No GPU or PyTorch installation is required to verify the packers and GGUF parser:

```sh
python3 -B -m unittest discover -s tools/moe/ptq -p 'test_*.py' -v
```

## Optional W8A8-aware expert calibration

Both `ptq_calibrate.py` and `cd_polish_calibrate.py` accept `--int-hmx auto`
to refine Qwen4 routed gate and up projections. Down projections retain
their base PTQ result. An explicit group size (`256`, `512`, `1024`, `2048`
or `4096`) refines all three projections. Add `--int-hmx-fwht` for signed
FWHT-32. Match these settings at
[inference](../../../docs/gguf-hexagon-conversion-guide.md#experimental-integer-hmx-prefill)
and set `GGML_HEXAGON_INT_HMX_MOE=1` or `only`.

Choose the expert format of the **base** GGUF. Both scripts support
`iq2_nl_g16`, `iq3_nl_g16` and `mix23`. The first script also supports
`iq4_nl` and `iq5_nl_g16`. With `--fmt mix23` the base GGUF determines which
layers use HQ2 or HQ3. Gate, up and down must use the same format within
each layer. For example, run Exact-CD with W8A8 replay as follows.

```sh
python3 tools/moe/ptq/cd_polish_calibrate.py \
    --fmt mix23 --int-hmx auto \
    --base-gguf /path/to/model-mix23.gguf \
    --f16-gguf /path/to/model-f16.gguf \
    --hess-dir /path/to/hessians \
    --out-gguf /path/to/model-mix23-cd-w8a8.gguf --gpus 0
```

The output directory needs space for the staged GGUF and the temporary
expert tensors. The tool checks input dimensions and patch sizes and replaces
the output GGUF only after all expert tensors have been written. Use Step 5
to rebuild the device bundle from that output.

For new calibration captures, append `--all-rows` to the `hessian_dump`
command in Step 2. By default the last layer can see just one output row per
sequence. The flag requests logits at every position so every layer sees the
full calibration input. This increases memory usage. Reduce `n_seq` if needed.
The capture records the first and last layer token counts in `meta.json`.

After base PTQ, the pass replays up to 128 routed samples per expert. A
candidate scale must reduce simulated W8A8 squared error for its output
channel without increasing either the ordinary dequantized error on those
samples or the Hessian-weighted error. Experts without samples retain their
base PTQ result. The output keeps the original HQ layout. Inspect
`int_hmx_coverage` and the per-layer `int_hmx_replay` fields in
`<output.gguf>.ptq_stats.json` for sample counts, changed output channels
and replay error. The simulator approximates DSP arithmetic. Validate on
held-out data and the target device before deploying.

Omit both INT HMX flags to skip the pass. The replay tests use CPU PyTorch
and run with the unit test command above. They are skipped if PyTorch is
unavailable.

## Optional W8A8-aware dense calibration

Use the F16 model and its matching HQ GGUF. First capture a bounded number
of evenly spaced F32 input rows per dense projection. Use a new file for the
samples. The example processes up to eight 512-token chunks in one sequence
at a time and keeps 256 rows per projection.

```sh
./build/bin/hessian_dump model-f16.gguf calibration.txt inputs.gguf \
    8 512 1 --dense-rows 256
python3 tools/moe/ptq/dense_calibrate.py \
    --base-gguf model-hq.gguf --f16-gguf model-f16.gguf \
    --samples inputs.gguf --out-gguf model-hq-int.gguf \
    --int-hmx auto --device cuda > dense-report.json
```

The capture requests all output rows, which increases memory use. Lower
the chunk length or sequence count if needed. Keep at least as many input
tokens as requested rows. Use a separate corpus to check model quality.

The patcher accepts HQ2, HQ3 and HQ5 with 16 weights per block and
`IQ4_NL` with 32. It copies the GGUF and rewrites eligible 2D
`blk.*.weight` tensors, leaving embeddings, output weights and routed
expert tensors unchanged. It requires a matching matrix of samples for
every selected projection. Missing inputs, inconsistent shapes and
invalid scales abort the patch before publication.

Use `--device cpu` for CPU replay. Select `--int-hmx auto` to match
automatic dense shape selection or specify the same fixed group size as
the runtime. Add `--int-hmx-fwht` when evaluating with signed FWHT-32.
The resulting GGUF can also run with integer HMX disabled.
The report gives simulated squared error before and after refinement
and the number of channels changed for each tensor. These measurements
describe the calibration rows. Check perplexity, logits and prefill
throughput on the target device with the intended runtime settings.
