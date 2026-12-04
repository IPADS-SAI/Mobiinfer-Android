# Convert Qwen4-35B-A3B for Hexagon

Run these commands from the repository root in the Python environment for the HF converter. Set the following paths to the downloaded HF checkpoints, output directory, host build of this repository and Qwen4-compatible quantizer. Allow space for the intermediate F16 GGUF and both expert layouts.

```sh
: "${TARGET_HF:?}" "${DRAFT_HF:?}" "${OUT:?}" "${HOST_BUILD:?}" "${QUANTIZE:?}"
mkdir -p "$OUT/models"
python3 convert_hf_to_gguf.py "$TARGET_HF" --no-mtp --outtype f16 --outfile "$OUT/trunk-f16.gguf"
"$QUANTIZE" "$OUT/trunk-f16.gguf" "$OUT/trunk-Q3_K_M.gguf" Q3_K_M
python3 tools/moe/experts.py extract --model "$OUT/trunk-Q3_K_M.gguf" --out-dir "$OUT/experts-raw"
python3 tools/moe/experts.py verify --model "$OUT/trunk-Q3_K_M.gguf" --experts "$OUT/experts-raw"
python3 tools/moe/strip_experts.py --model "$OUT/trunk-Q3_K_M.gguf" --experts "$OUT/experts-raw" --out "$OUT/models/qwen4-les-hexagon.gguf"
tools/moe/build_host_pack.sh . "$HOST_BUILD"
python3 tools/moe/pack_hexagon.py --experts "$OUT/experts-raw" --out-dir "$OUT/experts-htp-tiled" --lib-dir "$HOST_BUILD/bin"

python3 convert_hf_to_gguf.py "$DRAFT_HF" --target-model-dir "$TARGET_HF" --outtype f16 --outfile "$OUT/draft-f16.gguf"
"$QUANTIZE" "$OUT/draft-f16.gguf" "$OUT/models/Qwen4-35B-A3B-Dflash2-Q8_0.gguf" Q8_0
```

The Android text runtime uses the stripped trunk, the tiled expert directory and the external Q8_0 draft. The trunk keeps the trained PLE n-gram embedding table. For an F16 export with the MTP tensors, omit `--no-mtp`. Validate that export against the original HF checkpoint with `python3 tools/moe/validate_qwen4.py . "$OUT/model-f16-mtp.gguf" "$TARGET_HF"`.
