# Runtime Residual Projection Extraction Toolkit (`tools/residual_proj/`)

Standalone CLI and unit tests for extracting, validating, and inspecting low-rank `.safetensors` runtime residual projection adapters compatible with `--residual-proj` / `--residual-proj-scale` in MobiInfer / `llama.cpp`.

For full mathematical background, architecture wiring, and end-to-end verification procedures, see **[`docs/residual-projection-extraction-guide.md`](../../docs/residual-projection-extraction-guide.md)**.

## Dependencies

- **Core mode (`--hidden-npz`, `--hidden-dir`, `--inspect`, and unit tests)**: Python 3.9+ and `numpy` only (pure-Python `.safetensors` reader/writer built in).
- **HuggingFace extraction (`--hf-model`)**: `pip install torch transformers`.

## Quick Start

### 1. Extract Directly from a HuggingFace Model (PyTorch Forward Hooks)

```sh
python3 tools/residual_proj/extract_residual_proj.py \
    --hf-model /path/to/model \
    --prompts tools/residual_proj/examples/concise_pairs.json \
    --with-thinking \
    --save-hidden-npz ./hidden_states.npz \
    --mode concise_orth \
    --rank 2 \
    --layer-start 6 --layer-end 23 \
    --strength 0.65 \
    --out ./concise_steering.safetensors \
    --report-json ./extraction_report.json
```

### 2. Fast Re-Export from Cached Hidden States (`.npz` or Directory)

Iterate on `--layer-start`, `--layer-end`, `--rank`, `--strength`, or `--mode` in `< 1 s` without re-running the model:

```sh
python3 tools/residual_proj/extract_residual_proj.py \
    --hidden-npz ./hidden_states.npz \
    --mode concise_orth \
    --rank 2 \
    --layer-start 6 --layer-end 23 \
    --strength 0.65 \
    --out ./concise_steering.safetensors
```

Or from a directory of `.npy` / `.htap.f16` hidden-state dumps:

```sh
python3 tools/residual_proj/extract_residual_proj.py \
    --hidden-dir ./hidden_dumps \
    --mode concise_orth \
    --rank 2 \
    --layer-start 6 --layer-end 23 \
    --strength 0.65 \
    --out ./concise_steering.safetensors
```

### 3. Inspect & Validate Any `.safetensors` Adapter

Checks binary header layout, tensor shapes/dtypes, finite values (`0 NaN/Inf`), column orthonormality (`||B^T B - I||_max`), shared-FFN invariant, within-layer deduplication ratio, and runtime memory footprint:

```sh
python3 tools/residual_proj/extract_residual_proj.py --inspect ./concise_steering.safetensors
```

### 4. Run with `llama-completion` / `llama-cli` / `llama-server`

```sh
# Bit-exact baseline check (must match SHA-256 without --residual-proj)
llama-completion -m /path/to/model.gguf \
    --residual-proj ./concise_steering.safetensors \
    --residual-proj-scale 0.0 \
    --temp 0 --seed 42 -p "..."

# Active steering (sweep scale 0.3 / 0.5 / 0.7 / 1.0)
llama-completion -m /path/to/model.gguf \
    --residual-proj ./concise_steering.safetensors \
    --residual-proj-scale 1.0 \
    --temp 0 --seed 42 -p "..."
```

### 5. Run Unit Tests

```sh
python3 -m unittest discover -s tools/residual_proj -v
```
