# Converting MoE GGUF Models for Qualcomm Hexagon HTP (MobiInfer-Android)

This guide explains how to run quantized Mixture-of-Experts (MoE) GGUF models — including **Qwen4-35B-A3B** (standard and **GSQ-RCO-Q3_K**), **MiniCPM5-15B-A2.5B**, **Qwen3.5-35B-A3B**, and **Qwen3-30B-A3B** — on Qualcomm Snapdragon Hexagon HTP (NPU) using MobiInfer-Android.

---

## 1. Quick Decision Table: Direct Single-File GGUF vs Hexagon LES

MobiInfer-Android supports **two** ways to run MoE models on Hexagon HTP:

| Scenario | Recommended Mode | Why |
|---|---|---|
| **15B MoE on 12–16 GB phone** (e.g., `MiniCPM5-15B-A2.5B-Q3_K_S` / `Q4_K_M`) | **Direct single-file GGUF** (no conversion needed) | Auto-marks resident 3D `Q3_K` routed experts as `Q3_K_COMPACT` (`-911 MiB` HTP0 RAM vs standard tiled), repacks in parallel in ~2.5 s, runs in **1-split pure HTP0**. |
| **15B MoE on 8 GB phone**, or want **~1.5 s instant cold start** | **Hexagon LES (`--compact-q3k`)** | Elastic `W=64` runs in `~3.6 GiB` HTP0 RAM; full-resident `W=160` preloads in ~1.5 s and automatically bypasses CPU slot splits (**1-split pure HTP0**). |
| **30B–35B MoE on 12–16 GB phone** (e.g., `Qwen4-35B-A3B`, **`GSQ-RCO-Q3_K`**, `Qwen3.5-35B-A3B`) | **Hexagon LES (`--compact-q3k`)** (required) | Routed experts (`11–18 GiB`) stream on demand from UFS with `O_DIRECT` into an elastic HTP0 window (`W=64..168`) while dense/attention/SSM weights stay resident on HTP0. |
| **35B MoE on 24 GB phone** (`W == n_expert`) | **Hexagon LES (`--compact-q3k`)** | Full-resident identity fastpath preloads all 256 experts at startup and runs **1-split pure HTP0** with zero per-step UFS reads. |

---

## 2. Supported Quantization Types & Mixed-Precision Packing

Hexagon HTP LES packing (`--compact-q3k`) supports **both uniform and per-layer mixed-precision** MoE GGUFs (such as `GSQ-RCO-Q3_K`):

| Routed Expert Type | Packed Layout (`--compact-q3k` / default) | Disk Inflation vs Raw GGUF | Notes |
|---|---|---:|---|
| **`IQ4_NL`** | `hexagon-tiled-v1` (`576 B` / `32×32` tile) | **`1.000×`** (zero bloat!) | Native HMX + HVX `vlut16` (`4.50 bpw`, `QK=32`). Requires `ne[0] % 32 == 0`. |
| **`IQ5_NL_G16`** | `hexagon-tiled-v1` (`1408 B` / `32×64` tile) | **`1.000×`** (zero bloat!) | Native HMX + HVX `vlut16` (`5.50 bpw`, `QK=16`, UE5M3 scale). Zero-K-quant replacement for `Q5_K`/`Q6_K`. Requires `ne[0] % 64 == 0`. |
| **`IQ3_NL_G16`** | `hexagon-tiled-v1` (`896 B` / `32×64` tile) | **`1.000×`** (zero bloat!) | Native HMX + HVX `vlut16` (`3.50 bpw`, `QK=16`, UE5M3 scale). Recommended 3.5-bit PTQ format (`tools/moe/ptq/`). Requires `ne[0] % 64 == 0`. |
| **`IQ2_NL_G16`** | `hexagon-tiled-v1` (`640 B` / `32×64` tile) | **`1.000×`** (zero bloat!) | Native HMX + HVX `vlut16` (`2.50 bpw`, `QK=16`, UE5M3 scale). Recommended 2.5-bit PTQ format (`tools/moe/ptq/`). Requires `ne[0] % 64 == 0`. |
| **`IQ3_NL` / `IQ2_NL`** | `hexagon-tiled-v1` (`896 B` / `640 B` per `32×64` tile) | **`1.000×`** (zero bloat!) | Group-32 FP16-scale `vlut16` variants (`3.50` / `2.50 bpw`). Requires `ne[0] % 64 == 0`. |
| **`Q3_K`** | `hexagon-tiled-q3k-compact-v1` (`--compact-q3k`) | **`1.000×`** (zero bloat!) | Saves ~14% disk & HTP0 RAM vs legacy `hexagon-tiled-v1` (`1.164×`). Requires `ne[0] % 256 == 0`. |
| **`Q2_0`** | `hexagon-tiled-v1` (native `HTP_TYPE_Q2_0`) | **`1.000×`** | Used in GSQ-RCO-Q3_K (`blk.0/1/37`). Requires `ne[0] % 64 == 0`. |
| **`Q2_K`** | `hexagon-tiled-v1` | **`1.000×`** | Native HMX + HVX kernels. |
| **`Q4_0` / `Q8_0`** | `hexagon-tiled-v1` | **`1.000×`** | Native HMX + HVX kernels. |
| **`Q4_K`** | `hexagon-tiled-v1` | `1.111×` | Native HMX + HVX kernels. |
| **`Q5_K`** | `hexagon-tiled-v1` | `1.091×` | Native HMX + HVX kernels. |
| **`Q6_K`** | `hexagon-tiled-v1` | `1.067×` | Native HMX + HVX kernels. |
| **Multi-codebook desktop `IQ*` (`IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ3_S`, `IQ3_XXS`, `IQ4_XS`, `IQ1_S`, `IQ1_M`)** | Not supported for LES packing | — | Use NPU-native `vlut16` formats (`IQ4_NL`, `IQ5_NL_G16`, `IQ3_NL_G16`, `IQ2_NL_G16`) or scalar/K-quant builds (e.g., `GSQ-RCO-Q3_K` instead of `GSQ-RCO-IQ3_S`). |

> **Per-expert integrity**: `pack_hexagon.py` writes per-expert IEEE CRC32 checksums (`hexagon_conversion.expert_checksums`) and per-file SHA-256 hashes into `manifest.json`. The Android runtime verifies CRC32 on every loaded expert before executing DSP kernels.

---

## 3. Prerequisites & Building the Host Packer Library

Conversion runs on any Linux/x86_64 host (no Android device or Qualcomm Hexagon SDK required).

### 3.1 Python Environment
- Python **3.10+** with `numpy` and `gguf-py` from this repository:
  ```sh
  pip install -e ./gguf-py
  ```

### 3.2 Build `libggml-base.so` + Host `libggml-hexagon.so` Shim
The offline packer calls the exact C++ repacker (`ggml/src/ggml-hexagon/htp-repack.cpp`) via a tiny host-only shared library shim so there is never any layout drift between offline packing and the Android DSP skeleton:

```sh
# 1. Configure & build libggml-base.so on your host machine
cmake -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-host --target ggml-base -j$(nproc)

# 2. Build the host-only Hexagon packer shim into build-host/bin/libggml-hexagon.so
tools/moe/build_host_pack.sh . build-host
```

Verify both libraries exist:
```sh
ls -lh build-host/bin/libggml-base.so build-host/bin/libggml-hexagon.so
```

---

## 4. One-Command Conversion (Recommended)

Use `tools/moe/convert_gguf_hexagon.py` to run the entire pipeline (`extract -> verify -> strip -> pack --compact-q3k`) in a single command:

```sh
python3 tools/moe/convert_gguf_hexagon.py \
    --model /path/to/Model-Q3_K.gguf \
    --out-dir /path/to/output-bundle \
    --lib-dir build-host/bin \
    --compact-q3k
```

What this produces:
```text
/path/to/output-bundle/
├── models/
│   └── Model-Q3_K-les.gguf         # Stripped base GGUF (dense/attn/norm/router/PLE/MTP)
└── experts-htp-compact/
    ├── layer_000.bin               # Hexagon-packed routed experts (layer 0)
    ├── ...
    ├── layer_NNN.bin
    └── manifest.json               # Layout metadata, SHA-256 hashes & per-expert IEEE CRC32
```

### Useful Flags
- `--compact-q3k`: Enable zero-inflation `hexagon-tiled-q3k-compact-v1` for all `Q3_K` routed tensors (mixed non-`Q3_K` tensors automatically use standard tiled layout).
- `--extra-ple-gguf <path>`: For split Qwen4 / GSQ-RCO GGUFs where `per_layer_token_embd.weight` lives in a separate shard (see Section 6.1).
- `--layers 0-39`: Override routed layer range. By default, when `nextn_predict_layers > 0`, MTP layers are automatically excluded from LES extraction and kept resident in the base GGUF.
- `--workers N`: Parallel layer-packing threads (default: `min(8, cpu_count)`).
- `--expert-order <order.json>`: Optional hot/cold physical expert permutation (`dpsk-pack-order-v1`).
- `--keep-raw`: Keep intermediate `experts-raw/` directory instead of deleting it after packing.

---

## 5. Step-by-Step Pipeline (Manual Control)

If you prefer to run each stage explicitly (for example, to inspect raw experts or apply hot/cold reordering before packing):

```sh
# 1. Extract routed MoE experts to layer-major raw shards
python3 tools/moe/experts.py extract \
    --model /path/to/Model-Q3_K.gguf \
    --out-dir /path/to/work/experts-raw

# 2. Verify extracted bytes match the source GGUF bit-for-bit
python3 tools/moe/experts.py verify \
    --model /path/to/Model-Q3_K.gguf \
    --experts /path/to/work/experts-raw

# 3. Strip extracted routed experts from the base GGUF
python3 tools/moe/strip_experts.py \
    --model /path/to/Model-Q3_K.gguf \
    --experts /path/to/work/experts-raw \
    --out /path/to/bundle/models/Model-Q3_K-les.gguf

# 4. Pack experts for Hexagon HTP (use --compact-q3k for Q3_K_COMPACT + IEEE CRC32)
python3 tools/moe/pack_hexagon.py \
    --experts /path/to/work/experts-raw \
    --out-dir /path/to/bundle/experts-htp-compact \
    --lib-dir build-host/bin \
    --compact-q3k
```

---

## 6. Architecture-Specific Notes

### 6.1 Qwen4-35B-A3B & `GSQ-RCO-Q3_K`

`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` publishes the `Q3_K` build as a **2-shard split GGUF**:
- Shard 1: `Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf` (`15.46 GiB`, 911 tensors: 40 trunk layers + 1 MTP layer `blk.40`, mixed `71 Q3_K / 42 Q2_K / 5 Q2_0 / 2 Q5_K` routed trunk experts, `Q8_0`/`BF16` dense weights, **zero IQ tensors**).
- Shard 2: Standalone PLE / n-gram table (`ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` or any Qwen4 GGUF containing `per_layer_token_embd.weight` such as a `Q4_0` PLE table).

Convert directly in **one command** without manually merging shards:

```sh
python3 tools/moe/convert_gguf_hexagon.py \
    --model Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf \
    --extra-ple-gguf ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
    --out-dir ./qwen4-gsq-rco-q3k-bundle \
    --lib-dir build-host/bin \
    --compact-q3k
```

What happens automatically:
- Trunk layers `0–39` (`120` routed tensors) are extracted and packed into `experts-htp-compact/` (`11.77 GiB -> 11.80 GiB`, **`1.0027×` inflation** — only `+32 MiB` overhead!).
- MTP layer `blk.40` stays in the stripped base GGUF.
- `per_layer_token_embd.weight` is embedded verbatim into `models/Qwen4-35B-A3B-GSQ-RCO-Q3_K-les.gguf` and `split.*` metadata is removed so the output is a single self-contained LES base GGUF.
- **Optional Runtime Residual Projection (`edit.safetensors`, ~1.3 MB)**: Pass `--residual-proj /path/to/edit.safetensors --residual-proj-scale 1.0` at runtime (or place it alongside the model for Android App loading) for zero-reload activation steering on HTP0. To extract and validate your own benign runtime projection adapters, see [`docs/residual-projection-extraction-guide.md`](residual-projection-extraction-guide.md).

> **General multi-shard GGUFs** (where routed expert tensors themselves span multiple shards): merge first with `llama-gguf-split --merge first-00001-of-0000N.gguf merged.gguf`, then run `convert_gguf_hexagon.py --model merged.gguf ...`.

### 6.2 MiniCPM5-15B-A2.5B (`Q3_K_S` / `Q4_K_M` + `DSpark`)

MiniCPM5-15B-A2.5B has **2 leading dense layers (`blk.0..1`) + 27 MoE layers (`blk.2..28`, 160 experts, top-16)**:
- **12–16 GB phones (easiest)**: Load `MiniCPM5-15B-A2.5B-Q3_K_S.gguf` **directly as a single file**! MobiInfer-Android automatically marks all 81 routed `Q3_K` tensors as `Q3_K_COMPACT` (`6.46 GiB` HTP0 RAM vs `7.37 GiB`, 1-split pure HTP0).
- **8 GB phones or ~1.5 s cold start**: Convert with `convert_gguf_hexagon.py --compact-q3k`:
  - `experts-htp-compact/` is `5.44 GiB` (`1.000×` zero inflation).
  - Run with `LLAMA_MOE_DECODE_WINDOW=64` (~`3.60 GiB` HTP0 RAM on 8 GB phones) or `LLAMA_MOE_DECODE_WINDOW=160` (full-resident identity **1-split pure HTP0**, ~`1.5 s` parallel preload, no `LLAMA_MOE_WINDOW_MAX_ROWS` override needed for `DSpark`).
- **Optional `DSpark` draft**: Quantize `MiniCPM5-15B-A2.5B-DSpark.gguf` to `Q4_0` (`llama-quantize ... Q4_0`, ~235 MiB) and pass `--spec-type draft-dspark -md MiniCPM5-15B-A2.5B-DSpark-Q4_0.gguf`.

### 6.3 Qwen3.5-35B-A3B / Qwen3-30B-A3B

Standard single-file GGUFs convert directly with `convert_gguf_hexagon.py --model <model.gguf> --out-dir <bundle> --lib-dir build-host/bin --compact-q3k`.

---

## 7. Deploying & Running on Android

### 7.1 Bundle Directory Layout on Device
Copy the generated `models/` and `experts-htp-compact/` directories (plus any optional draft model, `mmproj` vision projector, or residual projection file) onto your Android device:

```text
<bundle-dir>/
├── models/
│   ├── Model-les.gguf
│   ├── Draft-Q4_0.gguf         # optional (DFlash2 / DSpark)
│   └── mmproj-Q8_0.gguf        # optional (Vision)
└── experts-htp-compact/
    ├── layer_000.bin ...
    └── manifest.json
```

### 7.2 Running via Android CLI (`llama-cli` / `llama-server`)

```sh
export LD_LIBRARY_PATH=/path/to/mobiinfer/bin
export ADSP_LIBRARY_PATH="/path/to/mobiinfer/bin;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp"
export GGML_HEXAGON_OPPOLL=1
export GGML_HEXAGON_DMA64=1

# Elastic LES mode (e.g., 35B Qwen4 / GSQ-RCO-Q3_K on 12 GB phone: W=64)
export LLAMA_MOE_HTP_PACKED_DIR=/path/to/bundle/experts-htp-compact
export LLAMA_MOE_DECODE_WINDOW=64
export LLAMA_MOE_SHARED_PF_DEC_POOL=1
export LLAMA_MOE_O_DIRECT=1

./llama-cli \
    -m /path/to/bundle/models/Qwen4-35B-A3B-GSQ-RCO-Q3_K-les.gguf \
    --moe-experts /path/to/bundle/experts-htp-compact \
    --moe-slot-bank 256 \
    -ngl 99 -t 4 -c 8192 -b 512 -ub 512 \
    -p "Explain mixed-precision MoE quantization."
```

For **full-resident 1-split identity mode** (when `W == n_expert`, e.g., `MiniCPM5` with `W=160` on a 16 GB phone or `Qwen4` with `W=256` on a 24 GB phone), simply set `LLAMA_MOE_DECODE_WINDOW=<n_expert>` — the runtime preloads all experts in parallel at startup and executes every batch size in `graph splits = 1` pure `HTP0`.

---

## 8. Troubleshooting

| Error Message | Cause & Fix |
|---|---|
| `backend cannot allocate compact Q3_K expert tensor` | Your Android DSP skeleton (`libggml-htp-v*.so`) is older than the packer. Rebuild `libggml-htp-v*.so` from the same repository revision. |
| `compact Q3_K experts require a checksum index` | `manifest.json` is missing `hexagon_conversion.expert_checksums`. Re-pack using the current `tools/moe/pack_hexagon.py --compact-q3k`. |
| `routed expert tensors use unsupported Hexagon pack quant type(s)` | Model uses unsupported desktop multi-codebook `IQ*` routed expert quantizations (`IQ2_S`, `IQ3_S`, `IQ4_XS`, `IQ1_*`, etc.). Use NPU-native `vlut16` builds (`IQ4_NL`, `IQ3_NL_G16`, `IQ2_NL_G16`, `IQ5_NL_G16`) or K-quant/scalar builds (`Q2_K`, `Q3_K`, `Q4_K`, `Q4_0`, `GSQ-RCO-Q3_K`). |
| `split.count > 1` error | Pass `--extra-ple-gguf <ngram.gguf>` for Qwen4/GSQ-RCO PLE shards, or merge shards first with `llama-gguf-split --merge`. |

---

## Experimental integer HMX prefill

Integer HMX is off by default. To try it on tiled Hexagon weights, set the
options before the backend loads. Deploy the Android host library and DSP
libraries together. Both must support Hexagon interface ABI version 11, even
when integer HMX is disabled. The GGUF and tiled weight formats are unchanged.

```sh
export GGML_HEXAGON_INT_HMX=auto
export GGML_HEXAGON_INT_HMX_MOE=0
export GGML_HEXAGON_INT_HMX_FWHT=0
```

| Variable | Values |
|---|---|
| `GGML_HEXAGON_INT_HMX` | `0` disables integer HMX. `auto` selects prefill shapes. `256`, `512`, `1024`, `2048` or `4096` override shape selection with a fixed K group size. `1` is an alias for `2048`. |
| `GGML_HEXAGON_INT_HMX_MOE` | `0` selects dense projections, `1` includes routed experts, and `only` restricts integer HMX to routed experts. Requires the first option. |
| `GGML_HEXAGON_INT_HMX_FWHT` | `1` applies a signed 32-point Walsh–Hadamard transform to both operands. The default is `0`. |

The corresponding Android debug properties are `debug.mobiinfer.int_hmx`,
`debug.mobiinfer.int_hmx_moe` and `debug.mobiinfer.int_hmx_fwht`. Set these
before starting the app and restart the process after changing them. The
backend reads the settings once. Disk KV snapshots created with integer
prefill are separated by the resolved mode, expert scope, transform, batch
size, microbatch size and placement of transformer layers on HTP. The key
also accounts for grouped HTP devices and the actual quantized weights on
HTP when using tensor overrides such as `-ot` or `--cpu-moe`. Disabling runtime
weight repacking, changing the fusion mask or expert pipeline, or increasing
the expert HVX-first window into the integer range can also change the key. CPU-only
models and runs with integer prefill disabled keep their original keys.

The DSP expands `IQ2_NL_G16`, `IQ3_NL_G16`, `IQ4_NL`, `IQ5_NL_G16`, `Q4_0`
and `Q8_0` tiles directly to signed bytes in VTCM. It quantizes activations
per row and K group, subtracts the unsigned zero point through the HMX
bias and combines group results in FP32. The GGUF and packed expert files
stay compressed. Existing models can use the feature without conversion.
For optional W8A8-aware PTQ, see
[routed experts](../tools/moe/ptq/README.md#optional-w8a8-aware-expert-calibration)
and [dense projections](../tools/moe/ptq/README.md#optional-w8a8-aware-dense-calibration).

Automatic selection targets dense projections with at least 768 input rows,
input width K from 1536 to 4096 and output width from 1024 to 32768. For
routed gate and up projections, it requires K from 1536 to 2048 and output
width up to 32768. It uses one K group per projection and selects the
following minimum batch sizes for reusing quantized activations.

| Experts selected per token | Minimum input tokens per batch |
|---|---|
| 8 or more | 512 |
| 4 to 7 | 1024 |
| 2 or 3 with up to 16 experts in the layer | 1024 |

Automatic routing also requires at least one full 64-token tile per group
of experts. Divide the number of logical experts by the number selected per
token and round up to get the number of groups. For example, a 256-expert
layer needs 2048 tokens for top-8 or 4096 tokens for top-4. Count all slots
even when the weights are sharded.

The same arithmetic applies to every active expert in the projection.
The integer kernel pads short routes to a tile and writes only the selected
rows. Split prefill preserves rows filled by an earlier pass.

Use the actual microbatch size to check eligibility. A long prompt can be
split into smaller graphs. For example, the Android server's dense path
defaults to at most 512 rows per microbatch. On a device with enough memory
and a batch size of at least 1024, set `debug.mobiinfer.ubatch=1024` to test
larger graphs. Set `debug.mobiinfer.htp_profile=1` to check dispatch and
disable it before measuring throughput.

All modes require a supported HMX operation with default precision, at least
64 input tokens per operation, K and output width divisible by 64, K at
most 8192, aligned buffers and sufficient VTCM. Routed projections run on
one HTP per operation. Layer placement across separate HTPs is supported.
An operation split across a group of HTPs keeps the original routed kernel.
Single-token decode, unsupported fusions and ineligible operations keep
the existing path.

For a device check, set `GGML_HEXAGON_DEVICES=1` and
`GGML_HEXAGON_PROFILE=1` and run `test-hexagon-int-hmx` with the feature
off and on. The test checks sampled CPU reference outputs and DSP hit counts.
Use `--sweep` to cover larger shapes. In a model trace, `int_hmx=N` counts
projections, including each expert and each half of a gate/up pair.
`int_pair=1` marks a routed gate/up pair, `int_glu=1` marks fused dense or
routed SwiGLU and `int_cache=1` marks activation reuse across routed experts.
For batches of 2049 to 4096 tokens with K = 2048, the paired kernel may
use up to 8 MiB of temporary DSP memory for A8 rows (`int_ddr=1`).
If the allocation fails, the separate projections can still quantize per
expert.

On v79 and newer, the backend can fuse an IQ2 or IQ3 gate/up pair with
SwiGLU for 2048 to 4096 tokens, K = 2048, output width 512, eight routes
and a single K group. This requires two private intermediate buffers and
a single contiguous expert set. The kernel packs all activations before
writing the first output, reusing one intermediate for A8 storage when
the batch exceeds VTCM. The two projections must feed SwiGLU directly.
Split prefill, visible intermediate views and unsupported activation strides
keep SwiGLU separate.

In automatic expert mode, a tiled HQ2 or HQ3 down projection with K = 512,
width 2048, eight routes and 512 to 4096 tokens can pass its FP16 HMX result
directly to the next weighted sum. The DSP transfers half of each row and
widens it to F32 before weighting. The sum retains its F32 reduction order.
This requires a single private consumer in the same DSP request. Graph outputs,
views, skipped routes and split operations keep the full F32 transfer.
The profile marker `half_down=1` identifies the smaller transfer. It does
not count as an integer projection.

To check both sides of the cache limit on a device with 8 MiB of VTCM,
keep profiling enabled and set `GGML_HEXAGON_INT_HMX=auto` and
`GGML_HEXAGON_INT_HMX_MOE=1`. Run `test-hexagon-int-hmx --check-ddr` for
4093 rows and `test-hexagon-int-hmx --check-uncached` for 4097 rows.
Both require integer dispatch. The first also requires a successful DDR
allocation, and the second checks that the kernel packs each expert separately.
On a supported device, `--check-swiglu` also compares fused routed outputs
byte for byte with two projections and a standalone SwiGLU, including
skipped routes and overlapping input and output storage. It also checks
that an exposed view of the gate stays intact and prevents fusion.
Use `--check-down` to compare the private down projection with a visible
F32 result, including overlapping storage and shared expert outputs.

The extra rounding can change logits and generated tokens. Compare quality and
prefill time for the same prompts, batch sizes and model on the target device.

---

## See Also

- [`docs/gguf-imatrix-quantization-guide.md`](gguf-imatrix-quantization-guide.md) — Multi-domain MoE `imatrix` calibration, Pure-NPU Zero-K-Quant (`IQ4_NL` / `IQ{2,3,5}_NL_G16`) recipes, and mobile-tuned layered quantization (`Qwen4-35B-A3B`, `MiniCPM5-15B-A2.5B`).
- [`tools/moe/ptq/README.md`](../tools/moe/ptq/README.md) — Hexagon NPU second-order PTQ calibration toolset (`hessian_dump`, `SwiGLU-AWQ + MoE-Reg GPTQ`, `Exact-CD`, fused CuPy NVRTC kernels).
- [`docs/draft-quant-drift-alignment-guide.md`](draft-quant-drift-alignment-guide.md) — Aligning `DFlash2` / `DSpark` speculative drafts to quantized target GGUFs.
- [`docs/residual-projection-extraction-guide.md`](residual-projection-extraction-guide.md) — Extracting zero-reload runtime residual projection adapters (`--residual-proj`).
