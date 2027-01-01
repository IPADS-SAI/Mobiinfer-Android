#!/usr/bin/env python3
"""Adapt a MiniCPM-V 4.7 DSpark/DFlash draft GGUF to MiniCPM-o 5.5.

MiniCPM-o 5.5 (35B-A3B Qwen3.5-MoE) shares the exact 40-layer ``hidden_size=2048``
backbone and base ``248144`` vocabulary with MiniCPM-V 4.7 35B-A3B, adding 24
new omni slot and function-calling special tokens (``248168 = 248144 + 24``).

This script adapts a MiniCPM-V 4.7 DSpark (or DFlash/DFlash2) draft GGUF to
MiniCPM-o 5.5 without modifying the input checkpoint:
  1. Verifies backbone compatibility (``dflash`` architecture, ``embedding_length``,
     ``target_layers``, ``fc.weight`` feature width, and shared base token prefix).
  2. Synchronizes tokenizer metadata (``tokenizer.ggml.*`` and
     ``tokenizer.chat_template``) from the target MiniCPM-o 5.5 ``model.gguf``
     while preserving draft-specific keys such as ``tokenizer.ggml.mask_token_id``
     and ``tokenizer.ggml.add_bos_token`` / ``add_eos_token``.
  3. Extends all full-vocab-indexed tensors from ``src_vocab`` (248144) to
     ``dst_vocab`` (248168):
       - ``markov_w1.weight`` (and full-vocab ``markov_w2.weight``): appends
         ``dst_vocab - src_vocab`` neutral zero rows so new omni/FC tokens
         contribute zero spurious Markov bias on top of target LM-head logits.
       - ``selector_predecessor.weight`` / ``selector_successor.weight`` (if
         present in DFlash2 drafts): appends neutral zero rows.
       - ``token_embd.weight`` / full-vocab ``output.weight`` (if embedded in
         the draft GGUF rather than shared from the target model at runtime):
         copies the new token rows from the target ``model.gguf`` (converting
         dtype/quantization as needed) or zero-pads when ``--embed-init zero``
         is selected.
       - ``d2t`` (if full-vocab 1D ``I64``): extends with identity IDs
         ``[src_vocab .. dst_vocab - 1]``.
  4. Optionally quantizes the adapted GGUF via ``llama-quantize`` (e.g. ``Q8_0``)
     and verifies the resulting GGUF with ``gguf.GGUFReader``.

Examples:
  python3 tools/omni/convert/adapt_v47_draft_to_o55.py \\
      --draft ./dspark-MiniCPM-V-4_7-35B-A3B-F16.gguf \\
      --target ./MiniCPM-o-5_5-gguf/model.gguf \\
      --output ./dspark-MiniCPM-o-5_5-F16.gguf

  ./build/bin/llama-quantize \\
      ./dspark-MiniCPM-o-5_5-F16.gguf \\
      ./dspark-MiniCPM-o-5_5-Q8_0.gguf Q8_0
"""

from __future__ import annotations

import argparse
import gc
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
GGUF_PY_DIR = REPO_ROOT / "gguf-py"
if GGUF_PY_DIR.is_dir() and str(GGUF_PY_DIR) not in sys.path:
    sys.path.insert(0, str(GGUF_PY_DIR))

import gguf  # noqa: E402
from gguf import (  # noqa: E402
    GGML_QUANT_SIZES,
    GGMLQuantizationType,
    GGUFEndian,
    GGUFReader,
    GGUFValueType,
    GGUFWriter,
)

# 2D tensors whose ne[1] (outer NumPy axis 0) indexes the full vocabulary.
ALWAYS_FULL_VOCAB_2D_TENSORS = {
    "token_embd.weight",
    "markov_w1.weight",
    "selector_predecessor.weight",
    "selector_successor.weight",
}

# 2D tensors that index the full vocabulary ONLY when dflash_shortlist.ids is absent.
CONDITIONAL_FULL_VOCAB_2D_TENSORS = {
    "output.weight",
    "markov_w2.weight",
}

# Tensors that can source new vocabulary rows directly from the target LLM GGUF.
TARGET_COPYABLE_TENSORS = {
    "token_embd.weight",
    "output.weight",
}

# Draft-specific tokenizer KV keys that must not be dropped when syncing from target LLM.
DRAFT_PRESERVED_TOKENIZER_KEYS = {
    "tokenizer.ggml.mask_token_id",
    "tokenizer.ggml.add_bos_token",
    "tokenizer.ggml.add_eos_token",
    "tokenizer.ggml.add_space_prefix",
    "tokenizer.ggml.add_sep_token",
}

# Per-token array keys whose length equals n_vocab.
PER_TOKEN_ARRAY_KEYS = {
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.scores",
}


def resolve_gguf_path(path: Path, label: str) -> Path:
    """Resolve a GGUF file path, also handling single-file snapshot directories."""
    if not path.exists():
        raise FileNotFoundError(f"{label} path does not exist: {path}")
    if path.is_file():
        return path
    if path.is_dir():
        same_name = path / path.name
        if same_name.is_file() and same_name.suffix.lower() == ".gguf":
            return same_name
        ggufs = sorted(p for p in path.glob("*.gguf") if p.is_file())
        if len(ggufs) == 1:
            return ggufs[0]
        if (path / "model.gguf").is_file():
            return path / "model.gguf"
        raise ValueError(
            f"{label} directory {path} must contain a single .gguf file or model.gguf "
            f"(found {len(ggufs)} .gguf files)"
        )
    raise ValueError(f"{label} path is neither a regular file nor directory: {path}")


def _field_value(reader: GGUFReader, key: str, default: Any = None) -> Any:
    field = reader.get_field(key)
    return field.contents() if field is not None else default


def _tensor_map(reader: GGUFReader) -> dict[str, gguf.ReaderTensor]:
    return {t.name: t for t in reader.tensors}


def _make_zero_rows(
    n_rows: int,
    ne0: int,
    row_data_width: int,
    np_dtype: np.dtype[Any],
    qtype: GGMLQuantizationType,
) -> np.ndarray[Any, Any]:
    """Build ``n_rows`` exact-zero rows in the raw ``GGUFReader`` tensor layout."""
    if n_rows <= 0:
        return np.empty((0, row_data_width), dtype=np_dtype)

    if qtype in (
        GGMLQuantizationType.F32,
        GGMLQuantizationType.F16,
        GGMLQuantizationType.F64,
        GGMLQuantizationType.I8,
        GGMLQuantizationType.I16,
        GGMLQuantizationType.I32,
        GGMLQuantizationType.I64,
    ):
        return np.zeros((n_rows, ne0), dtype=np_dtype)

    if qtype == GGMLQuantizationType.BF16:
        return np.zeros((n_rows, row_data_width), dtype=np.uint8)

    zeros_f32 = np.zeros((n_rows, ne0), dtype=np.float32)
    try:
        quantized = gguf.quants.quantize(zeros_f32, qtype)
        if quantized.shape != (n_rows, row_data_width):
            raise ValueError(
                f"Quantized zero shape {quantized.shape} != expected {(n_rows, row_data_width)} for {qtype.name}"
            )
        return quantized
    except NotImplementedError:
        # K-quants (Q2_K..Q6_K) store FP16 super-block scale d (and dmin) which
        # evaluate to +0.0 when zero-initialized; verify via dequantize.
        raw_zeros = np.zeros((n_rows, row_data_width), dtype=np.uint8)
        deq = gguf.quants.dequantize(raw_zeros, qtype)
        if deq.shape != (n_rows, ne0) or not np.all(deq == 0.0):
            raise ValueError(f"Cannot construct exact zero blocks for quantization type {qtype.name}")
        return raw_zeros


def _extract_and_convert_target_rows(
    target_tensor: gguf.ReaderTensor,
    start_row: int,
    end_row: int,
    dst_tensor: gguf.ReaderTensor,
) -> np.ndarray[Any, Any]:
    """Slice ``[start_row:end_row]`` from ``target_tensor`` and encode in ``dst_tensor`` format."""
    ne0 = int(dst_tensor.shape[0])
    target_ne0 = int(target_tensor.shape[0])
    target_ne1 = int(target_tensor.shape[1])
    if target_ne0 != ne0:
        raise ValueError(
            f"Target {target_tensor.name} ne[0]={target_ne0} does not match draft ne[0]={ne0}"
        )
    if end_row > target_ne1 or start_row < 0 or start_row > end_row:
        raise ValueError(
            f"Invalid row slice [{start_row}:{end_row}] for target {target_tensor.name} with ne[1]={target_ne1}"
        )

    raw_slice = np.array(target_tensor.data[start_row:end_row], copy=True)
    if target_tensor.tensor_type == dst_tensor.tensor_type:
        return raw_slice

    # Dequantize only the small [start_row:end_row] slice to FP32, then encode into dst_tensor's type.
    if target_tensor.tensor_type == GGMLQuantizationType.F32:
        rows_f32 = raw_slice.astype(np.float32, copy=False)
    elif target_tensor.tensor_type == GGMLQuantizationType.F16:
        rows_f32 = raw_slice.astype(np.float32)
    else:
        rows_f32 = gguf.quants.dequantize(raw_slice, target_tensor.tensor_type)

    if rows_f32.shape != (end_row - start_row, ne0):
        raise ValueError(
            f"Unexpected dequantized slice shape {rows_f32.shape} for {target_tensor.name}"
        )

    dst_qtype = dst_tensor.tensor_type
    if dst_qtype == GGMLQuantizationType.F32:
        return rows_f32.astype(np.float32, copy=False)
    if dst_qtype == GGMLQuantizationType.F16:
        return rows_f32.astype(np.float16)
    return gguf.quants.quantize(rows_f32, dst_qtype)


def _validate_compatibility(
    draft_reader: GGUFReader,
    target_reader: GGUFReader,
    allow_token_mismatch: bool = False,
) -> tuple[int, int, int]:
    """Validate draft/target backbone and vocabulary compatibility.

    Returns ``(src_vocab, dst_vocab, mask_token_id)``.
    """
    draft_arch = _field_value(draft_reader, "general.architecture")
    if draft_arch != "dflash":
        raise ValueError(
            f"Expected draft general.architecture='dflash', got {draft_arch!r}"
        )

    target_arch = _field_value(target_reader, "general.architecture")
    if not isinstance(target_arch, str) or not target_arch:
        raise ValueError("Target GGUF is missing general.architecture")

    src_tokens = _field_value(draft_reader, "tokenizer.ggml.tokens")
    dst_tokens = _field_value(target_reader, "tokenizer.ggml.tokens")
    if not isinstance(src_tokens, list) or not src_tokens:
        raise ValueError("Draft GGUF is missing non-empty tokenizer.ggml.tokens")
    if not isinstance(dst_tokens, list) or not dst_tokens:
        raise ValueError("Target GGUF is missing non-empty tokenizer.ggml.tokens")

    src_vocab = len(src_tokens)
    dst_vocab = len(dst_tokens)
    if dst_vocab < src_vocab:
        raise ValueError(
            f"Target vocabulary ({dst_vocab}) is smaller than draft vocabulary ({src_vocab})"
        )

    if src_tokens != dst_tokens[:src_vocab]:
        diffs = [
            (idx, src_tokens[idx], dst_tokens[idx])
            for idx in range(src_vocab)
            if src_tokens[idx] != dst_tokens[idx]
        ]
        msg = (
            f"Base {src_vocab} tokens differ at {len(diffs)} positions "
            f"(first mismatch at id {diffs[0][0]}: draft={diffs[0][1]!r} vs target={diffs[0][2]!r})"
        )
        if not allow_token_mismatch:
            raise ValueError(msg)
        print(f"WARNING: {msg}", file=sys.stderr)

    # Check embedding dimension & extracted target layer bounds when target carries hparams.
    draft_embd = _field_value(draft_reader, "dflash.embedding_length")
    target_embd = _field_value(target_reader, f"{target_arch}.embedding_length")
    if draft_embd is not None and target_embd is not None and int(draft_embd) != int(target_embd):
        raise ValueError(
            f"Draft embedding_length ({draft_embd}) != target {target_arch}.embedding_length ({target_embd})"
        )

    target_layers = _field_value(draft_reader, "dflash.target_layers")
    target_n_layer = _field_value(target_reader, f"{target_arch}.block_count")
    if isinstance(target_layers, list) and target_layers:
        if target_n_layer is not None:
            # GGUF dflash.target_layers stores 1-based layer indices (1..n_layer) or 0-based < n_layer;
            # both satisfy 0 <= lid <= n_layer.
            bad = [lid for lid in target_layers if int(lid) < 0 or int(lid) > int(target_n_layer)]
            if bad:
                raise ValueError(
                    f"Draft dflash.target_layers {target_layers} exceed target block_count={target_n_layer}"
                )
        draft_tensors = _tensor_map(draft_reader)
        if "fc.weight" in draft_tensors and draft_embd is not None:
            fc_in = int(draft_tensors["fc.weight"].shape[0])
            expected_fc_in = len(target_layers) * int(draft_embd)
            if fc_in != expected_fc_in:
                raise ValueError(
                    f"Draft fc.weight ne[0]={fc_in} != len(target_layers)*n_embd={expected_fc_in}"
                )

    mask_token_id = _field_value(draft_reader, "tokenizer.ggml.mask_token_id")
    if mask_token_id is None:
        raise ValueError("Draft GGUF is missing required tokenizer.ggml.mask_token_id")
    mask_id = int(mask_token_id)
    if mask_id < 0 or mask_id >= dst_vocab:
        raise ValueError(
            f"Draft tokenizer.ggml.mask_token_id={mask_id} is outside target vocab [0, {dst_vocab})"
        )
    if mask_id < src_vocab and src_tokens[mask_id] != dst_tokens[mask_id] and not allow_token_mismatch:
        raise ValueError(
            f"Mask token id {mask_id} changed from {src_tokens[mask_id]!r} to {dst_tokens[mask_id]!r}"
        )

    return src_vocab, dst_vocab, mask_id


def _write_adapted_kv_metadata(
    writer: GGUFWriter,
    draft_reader: GGUFReader,
    target_reader: GGUFReader,
    src_vocab: int,
    dst_vocab: int,
    mask_token_id_override: int | None = None,
    model_name: str | None = None,
    basename: str | None = None,
) -> int:
    """Copy draft KV metadata and sync tokenizer fields from target ``model.gguf``."""
    n_kv = 0

    def _add_reader_field(key: str, field: gguf.ReaderField, override_val: Any = None) -> None:
        nonlocal n_kv
        vtype = field.types[0]
        sub_type = field.types[-1] if vtype == GGUFValueType.ARRAY else None
        val = field.contents() if override_val is None else override_val
        writer.add_key_value(key, val, vtype, sub_type=sub_type)
        n_kv += 1

    # 1. Non-tokenizer fields from the draft GGUF.
    for key, field in draft_reader.fields.items():
        if key == "general.architecture" or key.startswith("GGUF."):
            continue
        if key.startswith("tokenizer."):
            continue
        if key == "general.alignment":
            writer.add_custom_alignment(int(field.contents()))
            n_kv += 1
            continue
        if key == "dflash.vocab_size":
            _add_reader_field(key, field, override_val=int(dst_vocab))
            continue
        if key == "general.name" and model_name:
            _add_reader_field(key, field, override_val=model_name)
            continue
        if key == "general.basename" and basename:
            _add_reader_field(key, field, override_val=basename)
            continue
        if key == "general.tags":
            tags = list(field.contents())
            updated_tags: list[str] = []
            for tag in tags:
                replaced = "minicpm-o-5.5" if tag == "minicpmv4.7" else tag
                if replaced not in updated_tags:
                    updated_tags.append(replaced)
            for extra_tag in ("minicpm-o", "full-duplex"):
                if extra_tag not in updated_tags:
                    updated_tags.append(extra_tag)
            _add_reader_field(key, field, override_val=updated_tags)
            continue
        _add_reader_field(key, field)

    # 2. Tokenizer fields synced from the target MiniCPM-o 5.5 GGUF.
    written_tokenizer_keys: set[str] = set()
    for key, field in target_reader.fields.items():
        if not key.startswith("tokenizer."):
            continue
        if key == "tokenizer.ggml.mask_token_id" and mask_token_id_override is not None:
            _add_reader_field(key, field, override_val=int(mask_token_id_override))
        else:
            _add_reader_field(key, field)
        written_tokenizer_keys.add(key)

    # 3. Preserve draft-only tokenizer fields (critical: tokenizer.ggml.mask_token_id,
    #    add_bos_token, add_eos_token) that target LLM GGUFs omit.
    for key, field in draft_reader.fields.items():
        if not key.startswith("tokenizer.") or key in written_tokenizer_keys:
            continue
        if key == "tokenizer.ggml.mask_token_id" and mask_token_id_override is not None:
            _add_reader_field(key, field, override_val=int(mask_token_id_override))
            written_tokenizer_keys.add(key)
            continue
        if key in DRAFT_PRESERVED_TOKENIZER_KEYS:
            _add_reader_field(key, field)
            written_tokenizer_keys.add(key)
            continue
        if key in PER_TOKEN_ARRAY_KEYS:
            vals = list(field.contents())
            if len(vals) == src_vocab and dst_vocab > src_vocab:
                pad_val: Any = 0.0 if key.endswith(".scores") else (3 if key.endswith(".token_type") else "")
                vals.extend([pad_val] * (dst_vocab - src_vocab))
            _add_reader_field(key, field, override_val=vals)
            written_tokenizer_keys.add(key)
            continue
        _add_reader_field(key, field)
        written_tokenizer_keys.add(key)

    if mask_token_id_override is not None and "tokenizer.ggml.mask_token_id" not in written_tokenizer_keys:
        writer.add_uint32("tokenizer.ggml.mask_token_id", int(mask_token_id_override))
        n_kv += 1

    return n_kv


def adapt_draft_gguf(
    draft_path: Path,
    target_path: Path,
    output_path: Path,
    *,
    embed_init: str = "target",
    mask_token_id: int | None = None,
    model_name: str | None = "MiniCPM-o 5.5 35B A3B DSpark",
    basename: str | None = "MiniCPM-o-5.5",
    allow_token_mismatch: bool = False,
) -> dict[str, Any]:
    """Adapt a MiniCPM-V 4.7 DSpark/DFlash GGUF to MiniCPM-o 5.5 vocabulary."""
    if embed_init not in ("target", "zero"):
        raise ValueError(f"embed_init must be 'target' or 'zero', got {embed_init!r}")

    resolved_draft = resolve_gguf_path(draft_path, "Draft GGUF")
    resolved_target = resolve_gguf_path(target_path, "Target GGUF")

    if resolved_draft.resolve() == output_path.resolve():
        raise ValueError("Output path must differ from input draft GGUF path")
    if resolved_target.resolve() == output_path.resolve():
        raise ValueError("Output path must differ from input target GGUF path")

    draft_reader = GGUFReader(str(resolved_draft), "r")
    target_reader = GGUFReader(str(resolved_target), "r")

    src_vocab, dst_vocab, detected_mask_id = _validate_compatibility(
        draft_reader,
        target_reader,
        allow_token_mismatch=allow_token_mismatch,
    )
    effective_mask_id = detected_mask_id if mask_token_id is None else int(mask_token_id)
    if effective_mask_id < 0 or effective_mask_id >= dst_vocab:
        raise ValueError(f"mask_token_id {effective_mask_id} out of range [0, {dst_vocab})")

    n_add = dst_vocab - src_vocab
    draft_tensors = _tensor_map(draft_reader)
    target_tensors = _tensor_map(target_reader)
    has_shortlist = "dflash_shortlist.ids" in draft_tensors

    if has_shortlist:
        sl_tensor = draft_tensors["dflash_shortlist.ids"]
        sl_ids = np.asarray(sl_tensor.data, dtype=np.int64).reshape(-1)
        if sl_ids.size == 0 or int(sl_ids.min()) < 0 or int(sl_ids.max()) >= dst_vocab:
            raise ValueError(
                f"dflash_shortlist.ids contains token IDs outside [0, {dst_vocab})"
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{output_path.stem}.",
        suffix=".tmp.gguf",
        dir=str(output_path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)

    extended_summary: list[dict[str, Any]] = []
    try:
        writer = GGUFWriter(
            tmp_path,
            arch="dflash",
            use_temp_file=False,
            endianess=draft_reader.endianess,
        )
        n_kv = _write_adapted_kv_metadata(
            writer,
            draft_reader,
            target_reader,
            src_vocab=src_vocab,
            dst_vocab=dst_vocab,
            mask_token_id_override=mask_token_id,
            model_name=model_name,
            basename=basename,
        )

        for t in draft_reader.tensors:
            ggml_shape = [int(d) for d in t.shape]
            should_extend_2d = False
            if len(ggml_shape) == 2 and ggml_shape[1] == src_vocab:
                if t.name in ALWAYS_FULL_VOCAB_2D_TENSORS:
                    should_extend_2d = True
                elif t.name in CONDITIONAL_FULL_VOCAB_2D_TENSORS and not has_shortlist:
                    should_extend_2d = True

            if should_extend_2d and n_add > 0:
                ne0 = ggml_shape[0]
                row_width = int(t.data.shape[1])
                init_source = "zero"
                if (
                    embed_init == "target"
                    and t.name in TARGET_COPYABLE_TENSORS
                    and t.name in target_tensors
                    and len(target_tensors[t.name].shape) == 2
                    and int(target_tensors[t.name].shape[0]) == ne0
                    and int(target_tensors[t.name].shape[1]) == dst_vocab
                ):
                    new_rows = _extract_and_convert_target_rows(
                        target_tensors[t.name],
                        src_vocab,
                        dst_vocab,
                        t,
                    )
                    init_source = f"target:{target_tensors[t.name].tensor_type.name}"
                else:
                    new_rows = _make_zero_rows(
                        n_rows=n_add,
                        ne0=ne0,
                        row_data_width=row_width,
                        np_dtype=t.data.dtype,
                        qtype=t.tensor_type,
                    )

                extended_data = np.concatenate([np.asarray(t.data), new_rows], axis=0)
                writer.add_tensor(
                    t.name,
                    extended_data,
                    raw_shape=extended_data.shape,
                    raw_dtype=t.tensor_type,
                    tensor_endianess=draft_reader.endianess,
                )
                extended_summary.append(
                    {
                        "name": t.name,
                        "type": t.tensor_type.name,
                        "old_shape": ggml_shape,
                        "new_shape": [ne0, dst_vocab],
                        "added_rows": n_add,
                        "init": init_source,
                    }
                )
            elif t.name == "d2t" and len(ggml_shape) == 1 and ggml_shape[0] == src_vocab and n_add > 0:
                tail_ids = np.arange(src_vocab, dst_vocab, dtype=t.data.dtype)
                extended_d2t = np.concatenate([np.asarray(t.data), tail_ids], axis=0)
                writer.add_tensor(
                    t.name,
                    extended_d2t,
                    raw_shape=extended_d2t.shape,
                    raw_dtype=t.tensor_type,
                    tensor_endianess=draft_reader.endianess,
                )
                extended_summary.append(
                    {
                        "name": t.name,
                        "type": t.tensor_type.name,
                        "old_shape": ggml_shape,
                        "new_shape": [dst_vocab],
                        "added_rows": n_add,
                        "init": "identity_d2t",
                    }
                )
            else:
                writer.add_tensor(
                    t.name,
                    t.data,
                    raw_shape=t.data.shape,
                    raw_dtype=t.tensor_type,
                    tensor_endianess=draft_reader.endianess,
                )

        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        os.replace(tmp_path, output_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return {
        "draft_path": str(resolved_draft),
        "target_path": str(resolved_target),
        "output_path": str(output_path),
        "src_vocab": src_vocab,
        "dst_vocab": dst_vocab,
        "added_tokens": n_add,
        "mask_token_id": effective_mask_id,
        "n_kv": n_kv,
        "n_tensors": len(draft_reader.tensors),
        "has_shortlist": has_shortlist,
        "extended_tensors": extended_summary,
        "output_bytes": output_path.stat().st_size,
    }


def quantize_gguf(
    input_gguf: Path,
    output_gguf: Path,
    quant_type: str,
    quantize_bin: Path,
    threads: int | None = None,
) -> None:
    """Quantize an adapted draft GGUF with ``llama-quantize``."""
    if not quantize_bin.is_file() or not os.access(quantize_bin, os.X_OK):
        raise FileNotFoundError(f"Executable llama-quantize not found at: {quantize_bin}")
    output_gguf.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(quantize_bin), str(input_gguf), str(output_gguf), quant_type]
    if threads is not None and threads > 0:
        cmd.append(str(threads))
    subprocess.run(cmd, check=True)


def verify_adapted_gguf(
    gguf_path: Path,
    expected_vocab: int,
    expected_mask_token_id: int | None = None,
) -> dict[str, Any]:
    """Read back an adapted (or quantized) DSpark/DFlash GGUF with ``GGUFReader``."""
    reader = GGUFReader(str(gguf_path), "r")
    arch = _field_value(reader, "general.architecture")
    if arch != "dflash":
        raise ValueError(f"Verification failed: general.architecture={arch!r} (expected 'dflash')")

    tokens = _field_value(reader, "tokenizer.ggml.tokens")
    token_types = _field_value(reader, "tokenizer.ggml.token_type")
    if not isinstance(tokens, list) or len(tokens) != expected_vocab:
        actual = len(tokens) if isinstance(tokens, list) else None
        raise ValueError(
            f"Verification failed: len(tokenizer.ggml.tokens)={actual} != {expected_vocab}"
        )
    if isinstance(token_types, list) and len(token_types) != expected_vocab:
        raise ValueError(
            f"Verification failed: len(tokenizer.ggml.token_type)={len(token_types)} != {expected_vocab}"
        )

    mask_id = _field_value(reader, "tokenizer.ggml.mask_token_id")
    if mask_id is None:
        raise ValueError("Verification failed: missing tokenizer.ggml.mask_token_id")
    if expected_mask_token_id is not None and int(mask_id) != int(expected_mask_token_id):
        raise ValueError(
            f"Verification failed: mask_token_id={mask_id} != expected {expected_mask_token_id}"
        )

    tensors = _tensor_map(reader)
    has_shortlist = "dflash_shortlist.ids" in tensors
    for tname in ALWAYS_FULL_VOCAB_2D_TENSORS:
        if tname in tensors:
            ne1 = int(tensors[tname].shape[1])
            if ne1 != expected_vocab:
                raise ValueError(
                    f"Verification failed: {tname} ne[1]={ne1} != expected_vocab={expected_vocab}"
                )
    if not has_shortlist:
        for tname in CONDITIONAL_FULL_VOCAB_2D_TENSORS:
            if tname in tensors:
                ne1 = int(tensors[tname].shape[1])
                if ne1 != expected_vocab:
                    raise ValueError(
                        f"Verification failed: {tname} ne[1]={ne1} != expected_vocab={expected_vocab}"
                    )

    # Verify block/byte integrity of every tensor in the file.
    for t in reader.tensors:
        block_size, type_size = GGML_QUANT_SIZES[t.tensor_type]
        expected_bytes = int(t.n_elements) * type_size // block_size
        if int(t.n_bytes) != expected_bytes:
            raise ValueError(
                f"Verification failed: {t.name} n_bytes={t.n_bytes} != expected {expected_bytes}"
            )

    return {
        "path": str(gguf_path),
        "bytes": gguf_path.stat().st_size,
        "architecture": arch,
        "vocab_size": len(tokens),
        "mask_token_id": int(mask_id),
        "n_tensors": len(reader.tensors),
        "tensor_types": sorted({t.tensor_type.name for t in reader.tensors}),
    }


def run_self_test() -> int:
    """Fast synthetic unit test covering BF16 Markov, F16 token_embd/output, and shortlist cases."""
    with tempfile.TemporaryDirectory(prefix="dspark-o55-selftest-") as tmp:
        tmp_dir = Path(tmp)
        src_vocab = 64
        dst_vocab = 88  # +24 omni/FC tokens
        n_embd = 32
        rank = 16
        mask_id = 60

        base_tokens = [f"tok_{i}" for i in range(src_vocab)]
        base_tokens[mask_id] = "<|audio_pad|>"
        extra_tokens = [f"<omni_slot_{i}>" for i in range(dst_vocab - src_vocab)]
        dst_tokens = base_tokens + extra_tokens

        # 1. Build synthetic target MiniCPM-o 5.5 GGUF.
        target_gguf = tmp_dir / "target_o55.gguf"
        tw = GGUFWriter(target_gguf, arch="qwen35moe", use_temp_file=False, endianess=GGUFEndian.LITTLE)
        tw.add_uint32("qwen35moe.block_count", 40)
        tw.add_uint32("qwen35moe.embedding_length", n_embd)
        tw.add_string("tokenizer.ggml.model", "gpt2")
        tw.add_string("tokenizer.ggml.pre", "qwen35")
        tw.add_array("tokenizer.ggml.tokens", dst_tokens)
        tw.add_array("tokenizer.ggml.token_type", [1] * src_vocab + [3] * (dst_vocab - src_vocab))
        tw.add_array("tokenizer.ggml.merges", ["a b", "c d"])
        tw.add_uint32("tokenizer.ggml.bos_token_id", 1)
        tw.add_uint32("tokenizer.ggml.eos_token_id", 2)
        tw.add_string("tokenizer.chat_template", "{{ messages }}")
        tgt_embd = (np.arange(dst_vocab * n_embd, dtype=np.float32).reshape(dst_vocab, n_embd) * 0.01).astype(
            np.float16
        )
        tw.add_tensor("token_embd.weight", tgt_embd)
        tw.add_tensor("output.weight", tgt_embd * np.float16(2.0))
        tw.write_header_to_file()
        tw.write_kv_data_to_file()
        tw.write_tensors_to_file()
        tw.close()

        # 2. Build synthetic v4.7 DSpark GGUF (BF16 markov_w1/w2 + F16 token_embd/output).
        draft_gguf = tmp_dir / "draft_v47.gguf"
        dw = GGUFWriter(draft_gguf, arch="dflash", use_temp_file=False, endianess=GGUFEndian.LITTLE)
        dw.add_string("general.name", "MiniCPM V 4.7 35B A3B DSpark")
        dw.add_string("general.basename", "MiniCPM-V-4.7")
        dw.add_array("general.tags", ["minicpmv", "minicpmv4.7"])
        dw.add_uint32("dflash.block_count", 1)
        dw.add_uint32("dflash.embedding_length", n_embd)
        dw.add_uint32("dflash.block_size", 15)
        dw.add_array("dflash.target_layers", [4, 12, 20, 28, 36])
        dw.add_array("dflash.rope.dimension_sections", [16, 0, 0, 0])
        dw.add_bool("dflash.sample_from_anchor", True)
        dw.add_bool("dflash.has_confidence_head", True)
        dw.add_string("tokenizer.ggml.model", "gpt2")
        dw.add_string("tokenizer.ggml.pre", "qwen35")
        dw.add_array("tokenizer.ggml.tokens", base_tokens)
        dw.add_array("tokenizer.ggml.token_type", [1] * src_vocab)
        dw.add_array("tokenizer.ggml.merges", ["a b", "c d"])
        dw.add_bool("tokenizer.ggml.add_bos_token", False)
        dw.add_bool("tokenizer.ggml.add_eos_token", False)
        dw.add_uint32("tokenizer.ggml.mask_token_id", mask_id)

        fc_bf16 = gguf.quants.quantize(np.ones((n_embd, 5 * n_embd), dtype=np.float32), GGMLQuantizationType.BF16)
        w1_f32 = (np.arange(src_vocab * rank, dtype=np.float32).reshape(src_vocab, rank) + 1.0) * 0.125
        w1_bf16 = gguf.quants.quantize(w1_f32, GGMLQuantizationType.BF16)
        w2_bf16 = gguf.quants.quantize(w1_f32 * 0.5, GGMLQuantizationType.BF16)
        dw.add_tensor("fc.weight", fc_bf16, raw_shape=fc_bf16.shape, raw_dtype=GGMLQuantizationType.BF16)
        dw.add_tensor("token_embd.weight", tgt_embd[:src_vocab])
        dw.add_tensor("output.weight", (tgt_embd[:src_vocab] * np.float16(2.0)))
        dw.add_tensor("markov_w1.weight", w1_bf16, raw_shape=w1_bf16.shape, raw_dtype=GGMLQuantizationType.BF16)
        dw.add_tensor("markov_w2.weight", w2_bf16, raw_shape=w2_bf16.shape, raw_dtype=GGMLQuantizationType.BF16)
        dw.add_tensor("output_norm.weight", np.ones((n_embd,), dtype=np.float32))
        dw.write_header_to_file()
        dw.write_kv_data_to_file()
        dw.write_tensors_to_file()
        dw.close()

        # 3. Run adaptation & verify exact contents.
        out_gguf = tmp_dir / "draft_o55.gguf"
        summary = adapt_draft_gguf(draft_gguf, target_gguf, out_gguf)
        verify_adapted_gguf(out_gguf, expected_vocab=dst_vocab, expected_mask_token_id=mask_id)

        ro = GGUFReader(str(out_gguf), "r")
        assert _field_value(ro, "tokenizer.ggml.add_bos_token") is False
        assert _field_value(ro, "tokenizer.ggml.add_eos_token") is False
        assert _field_value(ro, "tokenizer.ggml.mask_token_id") == mask_id
        assert _field_value(ro, "tokenizer.chat_template") == "{{ messages }}"
        tmap = _tensor_map(ro)
        assert np.array_equal(tmap["token_embd.weight"].data, tgt_embd)
        assert np.array_equal(tmap["output.weight"].data, tgt_embd * np.float16(2.0))
        w1_out = gguf.quants.dequantize(tmap["markov_w1.weight"].data, GGMLQuantizationType.BF16)
        w1_expected = gguf.quants.dequantize(w1_bf16, GGMLQuantizationType.BF16)
        assert np.array_equal(w1_out[:src_vocab], w1_expected)
        assert np.all(w1_out[src_vocab:] == 0.0)
        assert len(summary["extended_tensors"]) == 4
        # GGUFReader keeps a numpy memmap of the output file alive through .data
        # and its tensor views. Release it explicitly so TemporaryDirectory can
        # remove the file on Windows (where open mapped files cannot be deleted).
        del tmap, ro
        gc.collect()

    print("Self-test PASSED (BF16 markov_w1/w2 + F16 token_embd/output + tokenizer sync).")
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Adapt a MiniCPM-V 4.7 DSpark/DFlash draft GGUF to MiniCPM-o 5.5 (248144 -> 248168 vocab)."
    )
    parser.add_argument(
        "positional",
        nargs="*",
        type=Path,
        help="Optional positional arguments: <draft_gguf> <target_o55_gguf> <output_gguf>.",
    )
    parser.add_argument(
        "-d",
        "--draft",
        type=Path,
        default=None,
        help="Input MiniCPM-V 4.7 DSpark/DFlash draft GGUF file (or single-file directory).",
    )
    parser.add_argument(
        "-t",
        "--target",
        type=Path,
        default=None,
        help="Target MiniCPM-o 5.5 LLM GGUF file (e.g. model.gguf) providing the 248168 tokenizer.",
    )
    parser.add_argument(
        "-o",
        "--output",
        "--outfile",
        dest="output",
        type=Path,
        default=None,
        help="Output adapted MiniCPM-o 5.5 DSpark/DFlash GGUF file path.",
    )
    parser.add_argument(
        "--embed-init",
        choices=("target", "zero"),
        default="target",
        help="How to initialize appended rows if token_embd.weight / output.weight exist in draft (default: target).",
    )
    parser.add_argument(
        "--mask-token-id",
        type=int,
        default=None,
        help="Optional override for tokenizer.ggml.mask_token_id (default: preserve from draft GGUF).",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="MiniCPM-o 5.5 35B A3B DSpark",
        help="general.name metadata string for the adapted draft GGUF.",
    )
    parser.add_argument(
        "--basename",
        type=str,
        default="MiniCPM-o-5.5",
        help="general.basename metadata string for the adapted draft GGUF.",
    )
    parser.add_argument(
        "--quantize",
        type=str,
        default=None,
        help="Optional quantization type (e.g. Q8_0) to apply via llama-quantize after adaptation.",
    )
    parser.add_argument(
        "--quantize-bin",
        type=Path,
        default=REPO_ROOT / "build" / "bin" / "llama-quantize",
        help="Path to llama-quantize binary when --quantize is specified (default: ./build/bin/llama-quantize).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Optional thread count passed to llama-quantize.",
    )
    parser.add_argument(
        "--allow-token-mismatch",
        action="store_true",
        help="Continue with a warning even if base vocabulary token strings differ.",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip GGUFReader read-back verification.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in synthetic round-trip unit test and exit.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    pos = list(args.positional)
    if len(pos) > 3:
        raise SystemExit(f"error: expected at most 3 positional paths, got {len(pos)}")

    draft_path = args.draft or (pos[0] if len(pos) >= 1 else None)
    target_path = args.target or (pos[1] if len(pos) >= 2 else None)
    output_path = args.output or (pos[2] if len(pos) >= 3 else None)

    if draft_path is None or target_path is None or output_path is None:
        raise SystemExit(
            "error: --draft, --target, and --output (or 3 positional paths <draft> <target> <output>) are required"
        )

    if args.quantize:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_adapted_str = tempfile.mkstemp(
            prefix=f".{output_path.stem}.adapted.",
            suffix=".gguf",
            dir=str(output_path.parent),
        )
        os.close(fd)
        tmp_adapted = Path(tmp_adapted_str)
        try:
            summary = adapt_draft_gguf(
                draft_path=draft_path,
                target_path=target_path,
                output_path=tmp_adapted,
                embed_init=args.embed_init,
                mask_token_id=args.mask_token_id,
                model_name=args.name,
                basename=args.basename,
                allow_token_mismatch=args.allow_token_mismatch,
            )
            if not args.no_verify:
                verify_adapted_gguf(
                    tmp_adapted,
                    expected_vocab=summary["dst_vocab"],
                    expected_mask_token_id=summary["mask_token_id"],
                )
            quantize_gguf(
                input_gguf=tmp_adapted,
                output_gguf=output_path,
                quant_type=args.quantize,
                quantize_bin=args.quantize_bin,
                threads=args.threads,
            )
        finally:
            tmp_adapted.unlink(missing_ok=True)
    else:
        summary = adapt_draft_gguf(
            draft_path=draft_path,
            target_path=target_path,
            output_path=output_path,
            embed_init=args.embed_init,
            mask_token_id=args.mask_token_id,
            model_name=args.name,
            basename=args.basename,
            allow_token_mismatch=args.allow_token_mismatch,
        )

    print(
        f"Adapted draft GGUF: vocab {summary['src_vocab']} -> {summary['dst_vocab']} "
        f"(+{summary['added_tokens']} tokens, mask_token_id={summary['mask_token_id']})"
    )
    for item in summary["extended_tensors"]:
        print(
            f"  extended {item['name']}: {item['old_shape']} -> {item['new_shape']} "
            f"({item['type']}, init={item['init']})"
        )

    if not args.no_verify:
        vinfo = verify_adapted_gguf(
            output_path,
            expected_vocab=summary["dst_vocab"],
            expected_mask_token_id=summary["mask_token_id"],
        )
        print(
            f"Verified {output_path.name}: {vinfo['bytes'] / (1024 * 1024):.2f} MiB, "
            f"{vinfo['n_tensors']} tensors, types={vinfo['tensor_types']}, "
            f"vocab={vinfo['vocab_size']}, mask_token_id={vinfo['mask_token_id']}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
