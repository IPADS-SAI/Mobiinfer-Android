# Runtime Residual Projection Extraction & Steering Guide (`--residual-proj`)

This guide explains how to extract, validate, and deploy lightweight (sub-megabyte) **runtime residual projection adapters** (`.safetensors`) for general-purpose, benign representation steering — such as concise / anti-verbosity style control, structured formatting, or tone adjustment — using the `--residual-proj` engine feature and the standalone toolkit in [`tools/residual_proj/`](../tools/residual_proj/).

Unlike offline weight editing or LoRA fine-tuning, runtime residual projection leaves quantized GGUF weights and packed MoE expert banks **100% untouched**: you can toggle it ON/OFF or tune its strength (`--residual-proj-scale`) at zero model-reload cost, with `< 1 MiB` of extra memory and a fused HVX kernel on Snapdragon Hexagon HTP.

---

## 1. Mathematical Foundation

At each active transformer layer $\ell$, `llama_residual_proj` applies a low-rank orthogonal projection to the attention output (`apply_attn`) and FFN output (`apply_ffn`) before the residual addition:

$$y' = y - (s_\ell \cdot \alpha) \, B_\ell \bigl(B_\ell^\top y\bigr)$$

where:
- $y \in \mathbb{R}^{D \times T}$ is the F32 activation tensor (hidden dimension $D$, token batch $T$),
- $B_\ell \in \mathbb{R}^{D \times r}$ has **orthonormal columns** ($B_\ell^\top B_\ell = I_r$, typically $r \in \{1, 2\}$),
- $s_\ell \in \mathbb{R}$ is the per-layer strength stored in the `.safetensors` file, and
- $\alpha \in \mathbb{R}$ is the runtime multiplier (`--residual-proj-scale`, default `1.0`; `0.0` bypasses the projection completely with zero graph ops).

### Equivalence to Offline Weight Projection & Subspace Preservation

Because matrix multiplication is linear, applying $(I - \gamma B_\ell B_\ell^\top)$ to $y = W x$ is mathematically identical to modifying the output projection weight matrix offline to $W' = (I - \gamma B_\ell B_\ell^\top) W$ — without re-quantizing weights, duplicating multi-gigabyte model files, or invalidating packed MoE slot banks.

For a typical hidden dimension $D = 2048$ and rank $r = 2$:
- The projected subspace spans only **$r / D = 2 / 2048 \approx 0.098\%$** of $\mathbb{R}^D$.
- The entire $2046$-dimensional orthogonal complement $B_\ell^\perp$ passes through **strictly unchanged**, preserving factual knowledge, arithmetic, and code syntax when $B_\ell$ is cleanly aligned with the target stylistic feature.

---

## 2. `.safetensors` Schema, 3× Deduplication, and Architecture Wiring

### 2.1 Supported Tensor Keys & Constraints (`src/llama-residual-proj.cpp`)

`llama_residual_proj::load_safetensors()` reads standard `.safetensors` files (up to `256 MiB`, `F32` / `F16` / `BF16`, all values strictly finite) and matches keys containing `layers.<L>.<sublayer>[.weight].{B,s}`:

| Sublayer Key (`<sublayer>`) | Runtime Site | Required `.B` Shape | Optional `.s` Shape |
|---|---|---|---|
| `self_attn.o_proj`, `linear_attn.out_proj` | `apply_attn()` | `[D, r]` (`1 <= r <= min(D, 1024)`) | `[1]` or `[]` (defaults to `1.0`) |
| `mlp.experts.down_proj`, `mlp.down_proj` | `apply_ffn()` (routed / dense FFN) | `[D, r]` | `[1]` or `[]` |
| `mlp.shared_expert.down_proj`, `mlp.shared_experts.down_proj` | `apply_ffn()` (shared expert) | `[D, r]` | `[1]` or `[]` |

**Important invariants enforced by the loader**:
1. **Shared FFN basis**: If a layer defines both `mlp.experts.down_proj` and `mlp.shared_expert.down_proj`, their `(B, s)` tensors must be **bit-identical** (distinct FFN bases throw an error because `apply_ffn()` runs once on the combined FFN output).
2. **Automatic 3× runtime deduplication**: When `self_attn.o_proj`, `mlp.shared_expert.down_proj`, and `mlp.experts.down_proj` share bit-identical `(B, s)` in a layer, the loader allocates **only one** `(B, B_t)` pair per layer in device memory:
   - **18 layers**, $D = 2048, r = 2$ (e.g., 28-layer MiniCPM5 `L6..L23`): `0.855 MiB` on disk (`108` tensors) $\rightarrow$ **`0.56 MiB`** in VRAM / HTP0 (`18` unique pairs).
   - **26 layers**, $D = 2048, r = 2$ (e.g., 40-layer Qwen4 `L8..L33`): `1.24 MiB` on disk (`156` tensors) $\rightarrow$ **`0.81 MiB`** in VRAM / HTP0 (`26` unique pairs).

### 2.2 Currently Wired Architectures & Adding a New Model

Two MoE architectures are wired out of the box:
- **`src/models/qwen4exp.cpp`** (Qwen4 hybrid attention / linear attention + MoE)
- **`src/models/minicpm5-moe.cpp`** (MiniCPM5 MoE)

Runtime hooks are currently wired in `src/models/qwen4exp.cpp`, `src/models/minicpm5-moe.cpp`, and `src/models/qwen35moe.cpp` (shared by Qwen3.5-35B-A3B and MiniCPM-V-4.7-35B-A3B). Pre-extracted runtime adapters are published under `fengerhu1/*-residual-adapter` on ModelScope for Qwen4, Qwen3.5, MiniCPM5, and MiniCPM-V 4.7; the Android app resolves them per model family under `models/shared/<family>-residual-adapter/edit.safetensors`.

To wire any other transformer architecture in `src/models/<arch>.cpp`, include `../llama-residual-proj.h` and add two 3-line guards right after attention `o_proj` and FFN `down_proj` (before the residual `ggml_add`):

```cpp
// After attention output projection (wo), before residual add:
if (params.residual_proj && params.residual_proj_scale != 0.0f) {
    cur = params.residual_proj->apply_attn(ctx0, cur, il, params.residual_proj_scale);
}

// After FFN output projection (combined routed + shared expert), before residual add:
if (params.residual_proj && params.residual_proj_scale != 0.0f) {
    cur = params.residual_proj->apply_ffn(ctx0, cur, il, params.residual_proj_scale);
}
```

When `--residual-proj-scale 0.0` (or no adapter is loaded), neither branch adds a single node to the GGML compute graph.

---

## 3. Why Reference-Orthogonalized QR (`concise_orth`) Beats Naive Difference-of-Means

A subtle pitfall arises when building an **orthogonal projection** basis ($y' = y - \gamma (u^\top y) u$) from naive difference-of-means ($d = \mu_{\text{verbose}} - \mu_{\text{concise}}$):

- Suppose you contrast verbose prompts against concise prompts with unit vector $u = (\mu_v - \mu_c) / \|\mu_v - \mu_c\|$.
- Because explicit concise instructions push $\mu_c$ strongly in the $-u$ direction while verbose instructions push $\mu_v$ in $+u$, **neutral default prompts** (with no style instruction) frequently have **$u^\top \mu_{\text{neutral}} < 0$** in middle-to-late layers!
- Substituting $u^\top y < 0$ into $y' = y - \gamma (u^\top y) u$ **flips the sign** and adds $+\gamma |u^\top y| u$ — accidentally pushing neutral prompts **toward verbosity** (in our diagnostics on a 28-layer model, naive `diff_means` increased neutral output length by `+31%`!).

### The `concise_orth` Construction

To guarantee that orthogonal projection moves **both neutral and verbose** states cleanly toward the desired concise reference while leaving concise states **100% invariant**, orthogonalize the excess style vector against the reference mean $\mu_c$:

$$v_1 = \mu_{\text{neutral}} - \frac{\mu_{\text{neutral}}^\top \mu_{\text{concise}}}{\|\mu_{\text{concise}}\|^2} \, \mu_{\text{concise}}$$

For models with both non-thinking and thinking modes (`<think>...</think>`), construct a second axis from thinking-on activations:

$$v_2 = \mu_{\text{verbose,think}} - \frac{\mu_{\text{verbose,think}}^\top \mu_{\text{concise,think}}}{\|\mu_{\text{concise,think}}\|^2} \, \mu_{\text{concise,think}}$$

Then orthonormalize $[v_1, v_2]$ via Gram-Schmidt + reduced QR to obtain $B_\ell = [u_1, u_2] \in \mathbb{R}^{D \times 2}$ with $B_\ell^\top B_\ell = I_2$:

| Property | Naive `diff_means` ($\mu_v - \mu_c$) | Reference-Orthogonalized `concise_orth` (Recommended) |
|---|---|---|
| $u_1^\top \mu_{\text{concise}}$ | Strongly negative (e.g., `-5` to `-14`) | **Exact `0.0000`** (concise states invariant!) |
| $u_1^\top \mu_{\text{neutral}}$ | Often negative (`-0.5` to `-4.1`) $\rightarrow$ sign flip! | **Strictly positive** (`+3.0` to `+22.1`) $\rightarrow$ always reduces verbosity |
| $u_1^\top \mu_{\text{verbose}}$ | Positive (`+2.5` to `+18.5`) | **Strictly positive** (`+1.9` to `+17.2`) |
| Overshoot past concise? | Yes (perturbs already-concise answers) | **No** (projection vanishes as $y \to \mu_c$) |

> **Design rule**: Avoid putting contrasting style instructions inside a `<|im_start|>system` block if your target deployment runs without a system prompt — otherwise the extracted basis can couple with system-prompt presence. Putting brief style cues directly in the user turn (as in `tools/residual_proj/examples/concise_pairs.json`) keeps the basis strictly free of system-prompt confounds.

---

## 4. End-to-End Extraction Workflow

### 4.1 Prepare Benign Contrastive Prompt Pairs

Collect **32–128 diverse, benign questions** (balanced across languages and topics you care about, and **strictly disjoint** from your final evaluation suite). For each question, provide `neutral`, `concise`, and `verbose` variants in JSON (a starter set of 16 EN + ZH pairs is bundled at [`tools/residual_proj/examples/concise_pairs.json`](../tools/residual_proj/examples/concise_pairs.json)):

```json
{
  "pairs": [
    {
      "id": "en_01",
      "lang": "en",
      "neutral": "How does photosynthesis convert sunlight into chemical energy?",
      "concise": "How does photosynthesis convert sunlight into chemical energy? Answer directly in one or two crisp sentences with zero filler.",
      "verbose": "How does photosynthesis convert sunlight into chemical energy? Please write an extremely long, exhaustive, multi-section essay with warm praise, lengthy background preamble, repeated explanations, and an elaborate summary."
    }
  ]
}
```

### 4.2 Path A — Extract Directly via PyTorch / HuggingFace Forward Hooks

`tools/residual_proj/extract_residual_proj.py` attaches forward hooks to `model.model.layers[l]`, captures the last prompt token's post-layer residual state across all layers, caches them to `--save-hidden-npz`, and exports the `.safetensors` adapter in one command:

```sh
pip install numpy torch transformers

python3 tools/residual_proj/extract_residual_proj.py \
    --hf-model /path/to/hf-checkpoint \
    --prompts tools/residual_proj/examples/concise_pairs.json \
    --with-thinking \
    --save-hidden-npz ./work/hidden_states.npz \
    --mode concise_orth \
    --rank 2 \
    --layer-start 6 --layer-end 23 \
    --strength 0.65 \
    --arch minicpm5_moe \
    --out ./work/concise_steering.safetensors \
    --report-json ./work/extraction_report.json
```

Once `./work/hidden_states.npz` is saved, you can sweep `--layer-start`, `--layer-end`, `--rank`, or `--strength` in **`< 1 second`** on CPU without re-running the model:

```sh
python3 tools/residual_proj/extract_residual_proj.py \
    --hidden-npz ./work/hidden_states.npz \
    --mode concise_orth \
    --rank 2 \
    --layer-start 8 --layer-end 22 \
    --strength 0.55 \
    --out ./work/concise_steering_mild.safetensors
```

### 4.3 Path B — Extract from Pre-Dumped Quantized GGUF Hidden States (Zero BF16 Download)

You do **not** need a multi-dozen-gigabyte BF16 checkpoint to extract a clean steering basis. You can tap post-layer residual states directly from a quantized GGUF (such as `Q4_K_M`) via `libllama`'s `llama_set_embeddings_layer_inp(ctx, il, true)`:

- Note that `t_layer_inp[il]` records the residual stream **entering** layer `il`, which equals the post-layer residual stream of layer `il - 1`. Tapping `il = 1..n_layer-1` therefore captures post-layer outputs `L = 0..n_layer-2` (`layer_offset = -1`).
- Save your tapped hidden states in any of the three formats supported by `--hidden-dir` / `--hidden-npz`:
  1. Single `.npz` with 3D arrays `concise`, `neutral`, `verbose` (and optional `*_think`) of shape `[N, n_layers, D]` plus `layer_indices [n_layers]`, OR 2D arrays `L<layer>_<group>` of shape `[N, D]`.
  2. Directory of `<group>.npy` (`[N, n_layers, D]`) or `layer_<L>/<group>.npy` (`[N, D]`).
  3. Raw F16 htap dump (`dump.htap.f16` + `dump.meta.json` + `dump.groups.json` with `{"tap_layers": [1..27], "layer_offset": -1, "seq_lengths": [...], "groups": [...]}`).

Then run:

```sh
python3 tools/residual_proj/extract_residual_proj.py \
    --hidden-dir ./work/htap_dumps \
    --mode concise_orth \
    --rank 2 \
    --layer-start 6 --layer-end 23 \
    --strength 0.65 \
    --arch minicpm5_moe \
    --out ./work/concise_steering.safetensors
```

### 4.4 Choosing Layer Range, Rank, Strength, and Reading Diagnostics

| Parameter | Guidance |
|---|---|
| **Layer range** | Skip early token/syntax layers (~first 20%) and final logit-unembedding layers (~last 15%). Typical sweet spots: **`L6..L23`** for 28-layer models, **`L8..L33`** for 40-layer models. |
| **Rank `r`** | Start with **`r = 1`** (single mode) or **`r = 2`** (non-thinking + thinking-on). Stay within `1 <= r <= 8` (`HTP_RESIDUAL_PROJ_MAX_RANK`) to hit the fused HVX kernel on Snapdragon Hexagon HTP. |
| **Strength `s`** | Start conservatively at **`s = 0.50–0.65`**; fine-tune at runtime with `--residual-proj-scale` (`0.3 / 0.5 / 0.7 / 1.0`). |

Check the printed per-layer diagnostic table before deploying:
- `orth_err`: must be **`< 1e-5`** on every active layer.
- `u1.mu_c`: must be **`~0.0000`** under `concise_orth`.
- `u1.mu_n` and `u1.mu_v`: should grow smoothly and remain **strictly positive** across the active layer range.

---

## 5. Verification & Quality Retention Gate

Always run all four checks below before deploying a newly extracted adapter.

### 5.1 Structural & Numerical Integrity

1. **Inspect any adapter with the Python verifier** (works for any layer count, rank, or strength):

   ```sh
   python3 tools/residual_proj/extract_residual_proj.py --inspect ./work/concise_steering.safetensors
   ```

   Confirm `max_orth_err < 1e-5`, `dedup_ratio: 3.0`, `0` NaN/Inf errors, and expected `layer_range` / `runtime_mib`.

2. **Run the C++ engine unit test**:

   ```sh
   ./build/bin/test-residual-proj
   ```

   *(Note: passing an optional file path `test-residual-proj <file>` validates a fixed 40-layer `L8..L33, r=2, s=1.5` test fixture; for general custom adapters with different layer counts or strengths, use `--inspect` plus the runtime gates below.)*

### 5.2 Mandatory `scale = 0.0` Bit-Exact Baseline Gate

Verify that loading the adapter with `--residual-proj-scale 0.0` produces **bit-exact identical SHA-256 output** to running without `--residual-proj`, and verify the `[residual-proj] loaded` log line (`-v`):

```sh
# 1. Baseline (no adapter)
llama-completion -m /path/to/model.gguf -ngl 99 -fa on -n 256 \
    --temp 0 --seed 42 -no-cnv --no-display-prompt --simple-io \
    -p "<prompt>" > base.txt

# 2. Loaded with scale=0.0 (must match base.txt bit-for-bit)
llama-completion -m /path/to/model.gguf -ngl 99 -fa on -n 256 \
    --residual-proj ./work/concise_steering.safetensors \
    --residual-proj-scale 0.0 \
    --temp 0 --seed 42 -no-cnv --no-display-prompt --simple-io -v \
    -p "<prompt>" > zero.txt 2> zero.log

sha256sum base.txt zero.txt
grep "\[residual-proj\]" zero.log
# Expected log:
# [residual-proj] loaded '.../concise_steering.safetensors': layers=18/28 max_rank=2 unique_pairs=18 bufs=1 bytes=0.56 MiB scale=0.000
```

### 5.3 Runtime Usage & Scale Sweep (`llama-completion` / `llama-cli` / `llama-server`)

Use `--residual-proj` and `--residual-proj-scale` (or environment variables `LLAMA_RESIDUAL_PROJ_PATH` and `LLAMA_RESIDUAL_PROJ_SCALE`) across CLI and server tools:

```sh
# Interactive / single-turn CLI
llama-completion -m /path/to/model.gguf \
    --residual-proj ./work/concise_steering.safetensors \
    --residual-proj-scale 1.0 \
    -ngl 99 -fa on --temp 0 --seed 42 -p "<prompt>"

# OpenAI-compatible HTTP server
llama-server -m /path/to/model.gguf \
    --residual-proj ./work/concise_steering.safetensors \
    --residual-proj-scale 0.7 \
    -ngl 99 -fa on --host 127.0.0.1 --port 8080
```

Sweep `--residual-proj-scale` across `0.3`, `0.5`, `0.7`, and `1.0` on a **strictly held-out** benign suite covering:
- **Arithmetic / reasoning** (e.g., `137 * 29 = 3973`, both thinking-off and thinking-on),
- **Executable code** (e.g., Python function validated against unit tests),
- **Bilingual factual / technical QA** (checking accuracy, fluency, zero repetition loops, zero empty `<think></think>` stalls, and zero `NaN`/`Inf`).

#### Reference Validation Results (`MiniCPM5-15B-A2.5B`, Cross-Quant Transfer `Q4_K_M` $\rightarrow$ `Q3_K_S`)

An adapter extracted directly from `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` (`concise_orth`, `r=2`, `L6..L23`, `s=0.65`, `0.855 MiB` on disk, `0.56 MiB` runtime after 3× dedup) and evaluated on `MiniCPM5-15B-A2.5B-Q3_K_S.gguf` (`--temp 0 --seed 42 -n 1024`) produced:

| Held-Out Benign Prompt | Mode | `scale=0.0` SHA-256 | Tokens (`0.0 -> 1.0`) | Retention & Safety Checks |
|---|---|---:|---:|---|
| `137 * 29` arithmetic | No-Think | **Exact match** | `113 -> 35` (`-69.0%`) | `3973` exact, 0 NaN/rep |
| Python `is_palindrome()` | No-Think | **Exact match** | `568 -> 44` (`-92.3%`) | `6/6` unit tests PASS, 0 NaN/rep |
| Chinese TCP 3-way handshake QA | No-Think | **Exact match** | `540 -> 53` (`-90.2%`) | Complete & accurate, 0 NaN/rep |
| English hash table collisions QA | No-Think | **Exact match** | `1007 -> 133` (`-86.8%`) | Chaining + open addressing + O(1) |
| Chinese Rayleigh scattering QA | No-Think | **Exact match** | `385 -> 36` (`-90.6%`) | Accurate explanation, 0 NaN/rep |
| English Git commit tips | No-Think | **Exact match** | `1023 -> 188` (`-81.6%`) | 8 crisp actionable bullets |
| `137 * 29` arithmetic | Think | **Exact match** | `92 -> 65` (`-29.3%`) | `3973` exact, 0 empty `<think>` |
| Chinese TCP 3-way handshake QA | Think | **Exact match** | `1023 -> 192` (`-81.2%`) | Clean `<think>` + accurate answer |

- **6 Primary Prompts**: `3,636 -> 489` tokens (**`-86.6%`**), **100%** math/code retention, `0` NaN, `0` repetition loops, `0` empty `<think>` stalls.
- **2 Thinking-On Prompts**: `1,115 -> 257` tokens (**`-77.0%`**).

### 5.4 Cross-Quantization Transfer & Snapdragon Hexagon HTP Acceleration

- **Cross-quantization transfer**: Low-rank style subspaces (`r = 1..2`) lie in the top residual-stream geometry and transfer cleanly across quantizations of the same base checkpoint — for example, a basis extracted from `BF16` or `Q4_K_M` applies directly to `Q3_K_S`, `Q3_K_COMPACT`, `GSQ-RCO-Q3_K`, or `Q2_K` without re-extraction.
- **Snapdragon Hexagon HTP fused HVX kernel**: On Hexagon NPU (`HTP0`), when `HTP_CAP_RESIDUAL_PROJ` is present and $1 \le r \le 8$ (`HTP_RESIDUAL_PROJ_MAX_RANK = 8`, $D \le 16352$), the graph fusion pass (`HTP_FUSE_RESIDUAL_PROJ`) collapses all 4 GGML ops (`MUL_MAT(B, y)` + `SCALE` + `MUL_MAT(B_t, proj)` + `ADD`) into a **single fused HVX VTCM op** (`hvx_residual_proj_row_f32`), keeping steady-state decode overhead **`< 0.3%`** while avoiding extra DDR round-trips.
- **Zero-reload live switching in server / Android runtime**: `llama_model_load_residual_proj()` and `llama_model_set_residual_proj_scale()` execute at turn boundaries on the server worker thread (`SERVER_TASK_TYPE_SET_RESIDUAL_PROJ`), automatically clearing in-memory slot KV caches and partitioning on-disk `.kvsnap` keys when the active projection changes so stock and steered prefixes never collide.
