#!/usr/bin/env python3
"""Offline Hot-Cold + Co-Activation MoE expert repacker (`dpsk-pack-order-v1`).

MobiInfer-Android natively supports per-layer physical expert permutations via
``manifest.json["expert_order"]`` (``format: "dpsk-pack-order-v1"``,
``direction: "position_to_logical"``) with zero runtime format changes:
logical expert IDs stay unchanged in router/slot/LRU tables while file offsets
and physical CRC32 entries use ``expert_to_pos[logical]``.

This tool provides three subcommands:

1. ``plan`` — Compute a hot-cold + co-activation ``dpsk-pack-order-v1`` JSON
   from per-layer activation frequency and co-activation matrices (or raw
   ``.topk.u8`` routing traces):
     * Hot head (``pos 0..hot_head-1``): descending activation frequency so
       Cold Boot / Progressive Boot reads one contiguous sequential extent.
     * Warm/cold tail (``pos hot_head..E-1``), or per-band intervals via
       ``--bands``: clustered via greedy nearest-neighbor + 2-opt TSP on the
       co-activation matrix so co-activated misses land adjacent on disk.

2. ``repack`` — Permute an existing tiled/packed expert directory (out-of-place
   via ``--out-dir`` or in-place via ``--in-place``), updating:
     * ``layer_*.bin`` expert chunks (``new[pos] = old[order[pos]]``),
     * ``hexagon_conversion.files_sha256``,
     * ``hexagon_conversion.expert_checksums[*].crc32`` (and
       ``materialized_experts`` when present), and
     * ``expert_order`` (or removing it with ``--inverse``).

3. ``verify`` — Independently check whole-file SHA-256, every expert CRC32,
   bijection invariants, and (with ``--reference-dir``) 100% logical-expert
   round-trip byte equality against the identity pack.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import time
import zlib
from contextlib import contextmanager
from pathlib import Path
from typing import Any


@contextmanager
def atomic_file(path: Path, mode: str = "w"):
    """Write via a sibling temp file + atomic ``os.replace``."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open(mode) as handle:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def crc32_u32(data: bytes | memoryview) -> int:
    """IEEE CRC32 matching ``llama_moe_expert_crc32``."""
    return zlib.crc32(data) & 0xFFFFFFFF


def sha256_hex(data: bytes | memoryview) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_bijection(values: Any, count: int, where: str) -> list[int]:
    if not isinstance(values, list) or len(values) != count:
        raise ValueError(f"{where}: expected a list of {count} expert ids")
    seen = bytearray(count)
    out: list[int] = []
    for idx, val in enumerate(values):
        if not isinstance(val, int) or isinstance(val, bool) or not 0 <= val < count:
            raise ValueError(f"{where}[{idx}]: invalid expert id {val!r}")
        if seen[val]:
            raise ValueError(f"{where}: duplicate expert id {val} (not a bijection)")
        seen[val] = 1
        out.append(val)
    return out


def invert_permutation(perm: list[int]) -> list[int]:
    inv = [0] * len(perm)
    for idx, val in enumerate(perm):
        inv[val] = idx
    return inv


def canonical_orders_sha256(orders: dict[int, list[int]]) -> str:
    canonical = json.dumps(
        {str(layer): orders[layer] for layer in sorted(orders)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def parse_expert_order(document: Any, layers: list[int], count: int) -> dict[int, list[int]]:
    """Parse a ``dpsk-pack-order-v1`` dict into ``layer -> (position -> logical)``."""
    if not isinstance(document, dict):
        raise ValueError("expert_order document must be a JSON object")
    fmt = document.get("format")
    if fmt is not None and fmt != "dpsk-pack-order-v1":
        raise ValueError(f"unsupported expert_order format {fmt!r}")
    direction = document.get("direction", "position_to_logical")
    if direction in ("position_to_logical", "position->logical"):
        pos_to_log = True
    elif direction in ("logical_to_position", "logical->position"):
        pos_to_log = False
    else:
        raise ValueError(f"unsupported expert_order direction {direction!r}")

    orders_obj = document.get("orders", document)
    if not isinstance(orders_obj, dict):
        raise ValueError("expert_order must contain an 'orders' object")

    expected = {str(layer) for layer in layers}
    actual = {str(k) for k in orders_obj}
    if actual != expected:
        raise ValueError(
            f"expert_order layers mismatch: missing={sorted(expected - actual)} "
            f"extra={sorted(actual - expected)}"
        )

    parsed: dict[int, list[int]] = {}
    for layer in layers:
        vals = validate_bijection(orders_obj[str(layer)], count, f"orders[{layer}]")
        if not pos_to_log:
            vals = invert_permutation(vals)
        parsed[layer] = vals
    return parsed


def load_expert_order(path: Path, layers: list[int], count: int) -> dict[int, list[int]]:
    return parse_expert_order(json.loads(path.read_text(encoding="utf-8")), layers, count)


def build_order_document(
    orders: dict[int, list[int]],
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ordered_layers = sorted(orders)
    doc: dict[str, Any] = {
        "format": "dpsk-pack-order-v1",
        "direction": "position_to_logical",
        "orders_sha256": canonical_orders_sha256(orders),
        "orders": {str(layer): orders[layer] for layer in ordered_layers},
    }
    if metadata:
        doc["metadata"] = metadata
    return doc


# ---------------------------------------------------------------------------
# Planning: Hot-Cold + Co-Activation Clustering (Greedy NN + 2-opt TSP)
# ---------------------------------------------------------------------------

def cluster_coactivation_path(
    nodes: list[int],
    coact_row: list[list[float]],
    freq_row: list[float],
    metric: str = "raw",
    use_2opt: bool = True,
    max_2opt_iters: int = 200,
    top_k: int = 8,
) -> list[int]:
    """Order ``nodes`` to maximize adjacent co-activation weight along an open path."""
    m = len(nodes)
    if m <= 2:
        return list(nodes)

    # Build dense local similarity matrix W[i][j] (symmetric, diagonal = -1)
    weights: list[list[float]] = [[-1.0] * m for _ in range(m)]
    for i in range(m):
        u = nodes[i]
        pu = freq_row[u] * top_k
        row_u = coact_row[u]
        wi = weights[i]
        for j in range(i + 1, m):
            v = nodes[j]
            c = float(row_u[v])
            if metric == "jaccard":
                pv = freq_row[v] * top_k
                denom = pu + pv - c
                val = c / denom if denom > 1e-12 else 0.0
            elif metric == "raw":
                val = c
            else:
                raise ValueError(f"unsupported similarity metric {metric!r}")
            wi[j] = val
            weights[j][i] = val

    # Greedy nearest-neighbor starting at the highest-frequency node in this group
    start = max(range(m), key=lambda idx: (freq_row[nodes[idx]], -nodes[idx]))
    visited = bytearray(m)
    path = [start]
    visited[start] = 1
    cur = start
    for _ in range(m - 1):
        wcur = weights[cur]
        best_idx = -1
        best_score = -1.0
        for cand in range(m):
            if visited[cand]:
                continue
            sc = wcur[cand]
            if sc > best_score or (
                sc == best_score
                and best_idx >= 0
                and (freq_row[nodes[cand]], -nodes[cand])
                > (freq_row[nodes[best_idx]], -nodes[best_idx])
            ):
                best_score = sc
                best_idx = cand
        path.append(best_idx)
        visited[best_idx] = 1
        cur = best_idx

    if use_2opt and m >= 4:
        improved = True
        iters = 0
        while improved and iters < max_2opt_iters:
            improved = False
            iters += 1
            for i in range(m - 2):
                a, b = path[i], path[i + 1]
                wab = weights[a][b]
                wa = weights[a]
                wb = weights[b]
                for j in range(i + 2, m):
                    c = path[j]
                    if j + 1 < m:
                        d = path[j + 1]
                        gain = (wa[c] + wb[d]) - (wab + weights[c][d])
                    else:
                        gain = wa[c] - wab
                    if gain > 1e-12:
                        path[i + 1 : j + 1] = reversed(path[i + 1 : j + 1])
                        b = path[i + 1]
                        wab = weights[a][b]
                        wb = weights[b]
                        improved = True

    return [nodes[idx] for idx in path]


def compute_hotcold_orders(
    freq: list[list[float]],
    coact: list[list[list[float]]],
    hot_head: int = 128,
    bands: list[int] | None = None,
    metric: str = "raw",
    use_2opt: bool = True,
    top_k: int = 8,
) -> dict[int, list[int]]:
    """Build per-layer ``position -> logical`` permutations.

    * If ``bands`` is None:
        - ``pos 0..hot_head-1``: top-``hot_head`` experts in descending frequency.
        - ``pos hot_head..E-1``: co-activation clustered via greedy NN + 2-opt.
    * If ``bands`` is provided (strictly increasing cutoffs, e.g. ``[64, 128, 192]``):
        - ``pos 0..bands[0]-1``: descending frequency.
        - each subsequent band ``[bands[k], bands[k+1])`` (and final tail
          ``[bands[-1], E)``): co-activation clustered within that band so every
          band boundary preserves an exact single-extent top-``W`` prefix.
    """
    n_layer = len(freq)
    if n_layer == 0:
        raise ValueError("empty frequency profile")
    n_expert = len(freq[0])
    if len(coact) != n_layer:
        raise ValueError(f"coact layer count {len(coact)} != freq layer count {n_layer}")
    if bands is not None:
        clean_bands = sorted(set(bands))
        if not clean_bands or clean_bands[0] < 0 or clean_bands[-1] > n_expert:
            raise ValueError(f"invalid band cutoffs {bands!r} for n_expert={n_expert}")
        if clean_bands[-1] != n_expert:
            clean_bands.append(n_expert)
    else:
        if not 0 <= hot_head <= n_expert:
            raise ValueError(f"hot_head={hot_head} out of range [0, {n_expert}]")
        clean_bands = None

    orders: dict[int, list[int]] = {}
    for layer in range(n_layer):
        frow = [float(x) for x in freq[layer]]
        crow = coact[layer]
        if len(frow) != n_expert or len(crow) != n_expert:
            raise ValueError(f"layer {layer}: shape mismatch against n_expert={n_expert}")
        ranked = sorted(range(n_expert), key=lambda e: (-frow[e], e))
        if clean_bands is not None:
            out: list[int] = ranked[: clean_bands[0]]
            prev = clean_bands[0]
            for end in clean_bands[1:]:
                if end > prev:
                    out.extend(
                        cluster_coactivation_path(
                            ranked[prev:end],
                            crow,
                            frow,
                            metric=metric,
                            use_2opt=use_2opt,
                            top_k=top_k,
                        )
                    )
                prev = end
            orders[layer] = out
        else:
            head = ranked[:hot_head]
            tail = cluster_coactivation_path(
                ranked[hot_head:],
                crow,
                frow,
                metric=metric,
                use_2opt=use_2opt,
                top_k=top_k,
            )
            orders[layer] = head + tail
        validate_bijection(orders[layer], n_expert, f"computed order layer {layer}")
    return orders


def load_profile_matrices(
    profile_path: Path | None,
    trace_paths: list[Path] | None,
    n_layer: int | None,
    n_expert: int,
    top_k: int,
) -> tuple[list[list[float]], list[list[list[float]]]]:
    if profile_path is not None:
        if profile_path.suffix == ".json":
            doc = json.loads(profile_path.read_text(encoding="utf-8"))
            freq = doc.get("freq_bal", doc.get("freq"))
            coact = doc.get("coact_bal", doc.get("coact"))
            if freq is None or coact is None:
                raise ValueError(f"{profile_path}: JSON profile must contain 'freq' and 'coact'")
            return freq, coact
        import numpy as np  # optional dependency for .npz profiles

        data = np.load(profile_path)
        freq_arr = data["freq_bal"] if "freq_bal" in data else data["freq"]
        coact_arr = data["coact_bal"] if "coact_bal" in data else data["coact"]
        return freq_arr.tolist(), coact_arr.tolist()

    if not trace_paths:
        raise ValueError("plan requires either --profile or --traces")
    if n_layer is None or n_layer <= 0:
        raise ValueError("--layers is required when planning from raw --traces")

    import numpy as np  # optional dependency for .topk.u8 traces

    freq_bal = np.zeros((n_layer, n_expert), dtype=np.float64)
    coact_bal = np.zeros((n_layer, n_expert, n_expert), dtype=np.float64)
    weight = 1.0 / len(trace_paths)
    for path in trace_paths:
        raw = np.fromfile(path, dtype=np.uint8)
        row_elems = n_layer * top_k
        if raw.size == 0 or raw.size % row_elems != 0:
            raise ValueError(f"{path}: size {raw.size} not divisible by layers*top_k={row_elems}")
        n_tok = raw.size // row_elems
        arr = raw.reshape(n_tok, n_layer, top_k)
        for layer in range(n_layer):
            a = arr[:, layer, :]
            cnt = np.bincount(a.ravel(), minlength=n_expert)
            freq_bal[layer] += weight * (cnt / (n_tok * top_k))
            x = np.zeros((n_tok, n_expert), dtype=np.float32)
            rows = np.repeat(np.arange(n_tok), top_k)
            x[rows, a.ravel()] = 1.0
            c = (x.T @ x).astype(np.float64)
            np.fill_diagonal(c, 0.0)
            coact_bal[layer] += weight * (c / n_tok)
    return freq_bal.tolist(), coact_bal.tolist()


# ---------------------------------------------------------------------------
# Manifest layout & Repack / Verify engine
# ---------------------------------------------------------------------------

def extract_layer_layout(manifest: dict[str, Any], pack_dir: Path, count: int) -> dict[int, dict[str, Any]]:
    per_file: dict[str, list[dict[str, Any]]] = {}
    for entry in manifest.get("entries", []):
        per_file.setdefault(entry["repacked_file"], []).append(entry)
    if not per_file:
        raise ValueError("manifest contains no entries")

    checksum_map = manifest.get("hexagon_conversion", {}).get("expert_checksums", {})
    layout: dict[int, dict[str, Any]] = {}
    for filename, entries in per_file.items():
        layers = {int(e["layer"]) for e in entries}
        if len(layers) != 1:
            raise ValueError(f"expert file {filename} mixes multiple layers: {sorted(layers)}")
        layer = layers.pop()
        path = pack_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"missing layer blob: {path}")
        size = path.stat().st_size
        if count <= 0 or size % count != 0:
            raise ValueError(f"{path}: size {size} not divisible by expert_count {count}")
        stride = size // count
        if stride <= 0:
            raise ValueError(f"{path}: empty expert stride")
        if filename in checksum_map:
            meta_stride = int(checksum_map[filename]["stride"])
            if meta_stride != stride:
                raise ValueError(
                    f"{path}: file stride {stride} != expert_checksums.stride {meta_stride}"
                )
        layout[layer] = {
            "file": filename,
            "stride": stride,
            "size": size,
            "families": len(entries),
        }
    return layout


def _read_exact(fd: int, offset: int, size: int, label: str) -> bytes:
    buf = bytearray()
    while len(buf) < size:
        chunk = os.pread(fd, size - len(buf), offset + len(buf))
        if not chunk:
            raise IOError(f"{label}: unexpected EOF at offset {offset + len(buf)}")
        buf.extend(chunk)
    return bytes(buf)


def _write_exact(fd: int, offset: int, data: bytes | memoryview) -> None:
    mv = memoryview(data)
    written = 0
    total = len(mv)
    while written < total:
        n = os.pwrite(fd, mv[written:], offset + written)
        if n <= 0:
            raise IOError(f"short pwrite at offset {offset + written}")
        written += n


def repack_layer_out_of_place(
    src_path: Path,
    dst_path: Path,
    stride: int,
    count: int,
    src_perm: list[int],
    old_crcs: list[int] | None,
) -> dict[str, Any]:
    """Write ``dst[pos] = src[src_perm[pos]]`` and verify per-expert CRC32 & file SHA-256."""
    t0 = time.time()
    tmp_path = dst_path.with_name(f"{dst_path.name}.{os.getpid()}.tmp")
    new_crcs: list[int] = [0] * count
    file_hasher = hashlib.sha256()

    src_fd = os.open(src_path, os.O_RDONLY)
    dst_fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        for pos in range(count):
            old_pos = src_perm[pos]
            data = _read_exact(src_fd, old_pos * stride, stride, str(src_path))
            crc = crc32_u32(data)
            if old_crcs is not None and crc != int(old_crcs[old_pos]):
                raise ValueError(
                    f"{src_path.name}: source CRC32 mismatch at old_pos={old_pos}: "
                    f"got {crc}, expected {old_crcs[old_pos]}"
                )
            _write_exact(dst_fd, pos * stride, data)
            file_hasher.update(data)
            new_crcs[pos] = crc
        os.fsync(dst_fd)
    except Exception:
        os.close(dst_fd)
        os.close(src_fd)
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    os.close(dst_fd)
    os.close(src_fd)
    os.replace(tmp_path, dst_path)

    return {
        "file": dst_path.name,
        "sha256": file_hasher.hexdigest(),
        "crc32": new_crcs,
        "chunks": count,
        "stride": stride,
        "elapsed_s": round(time.time() - t0, 2),
    }


def repack_layer_in_place(
    path: Path,
    stride: int,
    count: int,
    src_perm: list[int],
    old_crcs: list[int] | None,
) -> dict[str, Any]:
    """Permute ``path`` in place via cycle-following: ``new[pos] = old[src_perm[pos]]``."""
    t0 = time.time()
    done = bytearray(count)
    written_crcs = [0] * count
    fd = os.open(path, os.O_RDWR)
    try:
        for start in range(count):
            if done[start]:
                continue
            first = _read_exact(fd, start * stride, stride, str(path))
            first_crc = crc32_u32(first)
            if old_crcs is not None and first_crc != int(old_crcs[start]):
                raise ValueError(
                    f"{path.name}: source CRC32 mismatch at old_pos={start}: "
                    f"got {first_crc}, expected {old_crcs[start]}"
                )
            cur = start
            while True:
                nxt = src_perm[cur]
                if nxt == start:
                    _write_exact(fd, cur * stride, first)
                    written_crcs[cur] = first_crc
                    done[cur] = 1
                    break
                if done[nxt]:
                    raise RuntimeError(f"{path.name}: permutation cycle hit visited pos {nxt}")
                data = _read_exact(fd, nxt * stride, stride, str(path))
                crc = crc32_u32(data)
                if old_crcs is not None and crc != int(old_crcs[nxt]):
                    raise ValueError(
                        f"{path.name}: source CRC32 mismatch at old_pos={nxt}: "
                        f"got {crc}, expected {old_crcs[nxt]}"
                    )
                _write_exact(fd, cur * stride, data)
                written_crcs[cur] = crc
                done[cur] = 1
                cur = nxt
        os.fsync(fd)

        # Full sequential verification pass to compute whole-file SHA-256 & confirm CRC32s
        file_hasher = hashlib.sha256()
        for pos in range(count):
            data = _read_exact(fd, pos * stride, stride, str(path))
            crc = crc32_u32(data)
            if crc != written_crcs[pos]:
                raise ValueError(
                    f"{path.name}: post-write CRC32 mismatch at pos={pos}: "
                    f"got {crc}, expected {written_crcs[pos]}"
                )
            file_hasher.update(data)
    finally:
        os.close(fd)

    return {
        "file": path.name,
        "sha256": file_hasher.hexdigest(),
        "crc32": written_crcs,
        "chunks": count,
        "stride": stride,
        "elapsed_s": round(time.time() - t0, 2),
    }


def remap_materialized_experts(
    materialized: list[int],
    src_perm: list[int],
) -> list[int]:
    """Remap physical indices through ``new[pos] = old[src_perm[pos]]``."""
    old_to_new = invert_permutation(src_perm)
    return sorted(old_to_new[int(old_pos)] for old_pos in materialized)


def verify_layer_file(
    pack_dir: Path,
    filename: str,
    stride: int,
    count: int,
    expected_sha256: str | None,
    expected_crcs: list[int] | None,
    ref_dir: Path | None,
    pos_to_logical: list[int] | None,
) -> dict[str, Any]:
    path = pack_dir / filename
    file_hasher = hashlib.sha256()
    crc_mismatches = 0
    ref_mismatches = 0

    fd = os.open(path, os.O_RDONLY)
    ref_fd = os.open(ref_dir / filename, os.O_RDONLY) if ref_dir is not None else -1
    try:
        for pos in range(count):
            data = _read_exact(fd, pos * stride, stride, str(path))
            file_hasher.update(data)
            if expected_crcs is not None:
                got_crc = crc32_u32(data)
                if got_crc != int(expected_crcs[pos]):
                    crc_mismatches += 1
            if ref_fd >= 0:
                logical = pos_to_logical[pos] if pos_to_logical is not None else pos
                ref_data = _read_exact(ref_fd, logical * stride, stride, str(ref_dir / filename))
                if data != ref_data:
                    ref_mismatches += 1
    finally:
        os.close(fd)
        if ref_fd >= 0:
            os.close(ref_fd)

    got_sha = file_hasher.hexdigest()
    sha_ok = expected_sha256 is None or got_sha == expected_sha256
    return {
        "file": filename,
        "sha256": got_sha,
        "sha256_ok": sha_ok,
        "crc_checked": count if expected_crcs is not None else 0,
        "crc_mismatches": crc_mismatches,
        "ref_checked": count if ref_dir is not None else 0,
        "ref_mismatches": ref_mismatches,
    }


# ---------------------------------------------------------------------------
# CLI subcommands
# ---------------------------------------------------------------------------

def cmd_plan(args: argparse.Namespace) -> int:
    bands = None
    if args.bands:
        bands = [int(tok.strip()) for tok in args.bands.split(",") if tok.strip()]
    freq, coact = load_profile_matrices(
        profile_path=args.profile,
        trace_paths=args.traces,
        n_layer=args.layers,
        n_expert=args.experts,
        top_k=args.top_k,
    )
    orders = compute_hotcold_orders(
        freq=freq,
        coact=coact,
        hot_head=args.hot_head,
        bands=bands,
        metric=args.metric,
        use_2opt=not args.no_2opt,
        top_k=args.top_k,
    )
    doc = build_order_document(
        orders,
        metadata={
            "strategy": "hotcold_banded" if bands else f"hotcold_w{args.hot_head}",
            "hot_head": args.hot_head,
            "bands": bands,
            "metric": args.metric,
            "two_opt": not args.no_2opt,
        },
    )
    out_path = args.out.expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_file(out_path, "w") as handle:
        json.dump(doc, handle, indent=2)
        handle.write("\n")
    print(
        json.dumps(
            {
                "out": str(out_path),
                "layers": len(orders),
                "experts": len(next(iter(orders.values()))),
                "orders_sha256": doc["orders_sha256"],
                "strategy": doc["metadata"]["strategy"],
            }
        )
    )
    return 0


def cmd_repack(args: argparse.Namespace) -> int:
    in_dir = args.in_dir.expanduser().resolve()
    if args.in_place:
        if args.out_dir is not None:
            raise SystemExit("pass either --in-place or --out-dir, not both")
        out_dir = in_dir
    else:
        if args.out_dir is None:
            raise SystemExit("repack requires either --out-dir or --in-place")
        out_dir = args.out_dir.expanduser().resolve()
        if out_dir == in_dir:
            raise SystemExit("--out-dir equals --in-dir; pass --in-place explicitly")

    manifest_path = in_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    count = int(manifest["model"]["expert_count"])
    layout = extract_layer_layout(manifest, in_dir, count)
    layers = sorted(layout)

    has_existing_order = bool(manifest.get("expert_order"))
    if args.inverse:
        if not has_existing_order:
            raise SystemExit("--inverse requires an input manifest that already contains expert_order")
        order = (
            load_expert_order(args.order.expanduser().resolve(), layers, count)
            if args.order is not None
            else parse_expert_order(manifest["expert_order"], layers, count)
        )
        src_by_layer = {layer: invert_permutation(order[layer]) for layer in layers}
    else:
        if has_existing_order:
            raise SystemExit("input manifest already contains expert_order; pass --inverse first")
        if args.order is None:
            raise SystemExit("forward repack requires --order <dpsk-pack-order-v1.json>")
        order = load_expert_order(args.order.expanduser().resolve(), layers, count)
        src_by_layer = {layer: order[layer] for layer in layers}

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "in_dir": str(in_dir),
                    "out_dir": str(out_dir),
                    "inverse": args.inverse,
                    "layers": len(layers),
                    "experts": count,
                    "orders_sha256": canonical_orders_sha256(order),
                }
            )
        )
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    hc_in = manifest.get("hexagon_conversion", {})
    old_checksums_map = hc_in.get("expert_checksums", {})

    started = time.time()
    layer_results: dict[int, dict[str, Any]] = {}

    def _process(layer: int) -> tuple[int, dict[str, Any]]:
        info = layout[layer]
        fname = info["file"]
        stride = info["stride"]
        old_crcs = old_checksums_map[fname]["crc32"] if fname in old_checksums_map else None
        if args.in_place:
            res = repack_layer_in_place(in_dir / fname, stride, count, src_by_layer[layer], old_crcs)
        else:
            res = repack_layer_out_of_place(
                in_dir / fname, out_dir / fname, stride, count, src_by_layer[layer], old_crcs
            )
        return layer, res

    workers = max(1, int(args.workers))
    if workers == 1 or args.in_place:
        for layer in layers:
            l_id, res = _process(layer)
            layer_results[l_id] = res
            print(
                f"layer {l_id:3d} {res['file']}: sha256={res['sha256'][:16]} "
                f"crc32={res['chunks']}/{count} ({res['elapsed_s']:.2f}s)",
                flush=True,
            )
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_process, layer) for layer in layers]
            for fut in concurrent.futures.as_completed(futs):
                l_id, res = fut.result()
                layer_results[l_id] = res
                print(
                    f"layer {l_id:3d} {res['file']}: sha256={res['sha256'][:16]} "
                    f"crc32={res['chunks']}/{count} ({res['elapsed_s']:.2f}s)",
                    flush=True,
                )

    # Build updated manifest preserving all non-permuted metadata
    result = json.loads(json.dumps(manifest))
    if "hexagon_conversion" in result or any(fname in old_checksums_map for fname in [layout[l]["file"] for l in layers]):
        hc = result.setdefault("hexagon_conversion", {})
        if "files_sha256" in hc:
            files_sha = dict(hc["files_sha256"])
            for layer in layers:
                files_sha[layout[layer]["file"]] = layer_results[layer]["sha256"]
            hc["files_sha256"] = files_sha
        if "expert_checksums" in hc:
            ec_out = dict(hc["expert_checksums"])
            for layer in layers:
                fname = layout[layer]["file"]
                if fname not in ec_out:
                    continue
                shard = dict(ec_out[fname])
                # Double-check permuted CRC array matches recomputed bytes 100%
                expected_perm_crcs = [int(old_checksums_map[fname]["crc32"][p]) for p in src_by_layer[layer]]
                if layer_results[layer]["crc32"] != expected_perm_crcs:
                    raise RuntimeError(f"{fname}: permuted CRC32 table disagrees with written bytes")
                shard["crc32"] = layer_results[layer]["crc32"]
                if "materialized_experts" in shard:
                    shard["materialized_experts"] = remap_materialized_experts(
                        shard["materialized_experts"], src_by_layer[layer]
                    )
                ec_out[fname] = shard
            hc["expert_checksums"] = ec_out

    if args.inverse:
        result.pop("expert_order", None)
    else:
        result["expert_order"] = build_order_document(order)

    out_manifest = out_dir / "manifest.json"
    with atomic_file(out_manifest, "w") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")

    elapsed = round(time.time() - started, 2)
    report = {
        "in_dir": str(in_dir),
        "out_dir": str(out_dir),
        "in_place": bool(args.in_place),
        "inverse": bool(args.inverse),
        "layers": len(layers),
        "experts_per_layer": count,
        "total_experts": len(layers) * count,
        "orders_sha256": result.get("expert_order", {}).get("orders_sha256"),
        "elapsed_s": elapsed,
        "per_layer": {
            str(layer): {
                "file": layer_results[layer]["file"],
                "sha256": layer_results[layer]["sha256"],
                "stride": layer_results[layer]["stride"],
            }
            for layer in layers
        },
    }
    if args.report:
        report_path = args.report.expanduser().resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_file(report_path, "w") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")
    print(
        f"repack done: {len(layers)} layers, {len(layers) * count} experts, "
        f"orders_sha256={report['orders_sha256']} ({elapsed:.2f}s)"
    )
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    pack_dir = args.dir.expanduser().resolve()
    ref_dir = args.reference_dir.expanduser().resolve() if args.reference_dir else None
    manifest = json.loads((pack_dir / "manifest.json").read_text(encoding="utf-8"))
    count = int(manifest["model"]["expert_count"])
    layout = extract_layer_layout(manifest, pack_dir, count)
    layers = sorted(layout)

    pos_to_logical: dict[int, list[int]] | None = None
    if manifest.get("expert_order"):
        pos_to_logical = parse_expert_order(manifest["expert_order"], layers, count)
        declared_sha = manifest["expert_order"].get("orders_sha256")
        actual_sha = canonical_orders_sha256(pos_to_logical)
        if declared_sha and declared_sha != actual_sha:
            raise SystemExit(
                f"expert_order.orders_sha256 mismatch: manifest={declared_sha} computed={actual_sha}"
            )

    hc = manifest.get("hexagon_conversion", {})
    files_sha = hc.get("files_sha256", {})
    expert_crcs = hc.get("expert_checksums", {})

    t0 = time.time()
    workers = max(1, int(args.workers))
    results: dict[int, dict[str, Any]] = {}

    def _check(layer: int) -> tuple[int, dict[str, Any]]:
        info = layout[layer]
        fname = info["file"]
        res = verify_layer_file(
            pack_dir=pack_dir,
            filename=fname,
            stride=info["stride"],
            count=count,
            expected_sha256=files_sha.get(fname),
            expected_crcs=expert_crcs[fname]["crc32"] if fname in expert_crcs else None,
            ref_dir=ref_dir,
            pos_to_logical=pos_to_logical[layer] if pos_to_logical else None,
        )
        return layer, res

    if workers == 1:
        for layer in layers:
            l_id, res = _check(layer)
            results[l_id] = res
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for fut in concurrent.futures.as_completed([ex.submit(_check, l) for l in layers]):
                l_id, res = fut.result()
                results[l_id] = res

    sha_ok_layers = sum(1 for r in results.values() if r["sha256_ok"])
    crc_checked = sum(r["crc_checked"] for r in results.values())
    crc_bad = sum(r["crc_mismatches"] for r in results.values())
    ref_checked = sum(r["ref_checked"] for r in results.values())
    ref_bad = sum(r["ref_mismatches"] for r in results.values())

    summary = {
        "dir": str(pack_dir),
        "reference_dir": str(ref_dir) if ref_dir else None,
        "has_expert_order": pos_to_logical is not None,
        "layers_verified": len(layers),
        "sha256_matched_layers": sha_ok_layers,
        "crc32_checked_experts": crc_checked,
        "crc32_mismatches": crc_bad,
        "roundtrip_checked_experts": ref_checked,
        "roundtrip_mismatches": ref_bad,
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(json.dumps(summary, indent=2))
    if sha_ok_layers != len(layers) or crc_bad > 0 or ref_bad > 0:
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline hot-cold + co-activation MoE expert repacker (dpsk-pack-order-v1)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="Compute dpsk-pack-order-v1 JSON from routing profiles/traces.")
    p_plan.add_argument("--profile", type=Path, help="Profile .npz or .json with freq and coact arrays")
    p_plan.add_argument("--traces", type=Path, nargs="+", help="One or more raw uint8 .topk.u8 traces")
    p_plan.add_argument("--layers", type=int, help="Number of MoE layers (required with --traces)")
    p_plan.add_argument("--experts", type=int, default=256, help="Number of experts per layer (default: 256)")
    p_plan.add_argument("--top-k", type=int, default=8, help="Experts activated per token (default: 8)")
    p_plan.add_argument("--hot-head", type=int, default=128, help="Hot prefix sorted by descending frequency")
    p_plan.add_argument(
        "--bands",
        type=str,
        default=None,
        help="Optional comma-separated progressive-boot band cutoffs (e.g. '64,128,192')",
    )
    p_plan.add_argument("--metric", choices=["raw", "jaccard"], default="raw")
    p_plan.add_argument("--no-2opt", action="store_true", help="Disable 2-opt refinement after greedy NN")
    p_plan.add_argument("--out", required=True, type=Path, help="Output dpsk-pack-order-v1 JSON path")
    p_plan.set_defaults(func=cmd_plan)

    p_rep = sub.add_parser("repack", help="Repack an expert pack directory according to a dpsk-pack-order-v1 JSON.")
    p_rep.add_argument("--in-dir", required=True, type=Path, help="Source expert pack directory")
    p_rep.add_argument("--out-dir", type=Path, help="Destination directory (leaves --in-dir untouched)")
    p_rep.add_argument("--in-place", action="store_true", help="Permute --in-dir in place via cycle-following")
    p_rep.add_argument("--order", type=Path, help="dpsk-pack-order-v1 JSON (optional with --inverse)")
    p_rep.add_argument("--inverse", action="store_true", help="Restore ordered pack back to identity layout")
    p_rep.add_argument("--workers", type=int, default=4, help="Parallel layer workers for out-of-place repack")
    p_rep.add_argument("--dry-run", action="store_true", help="Validate manifest and order without writing")
    p_rep.add_argument("--report", type=Path, help="Optional JSON summary report path")
    p_rep.set_defaults(func=cmd_repack)

    p_ver = sub.add_parser("verify", help="Verify SHA-256, expert CRC32s, and logical byte-equality.")
    p_ver.add_argument("--dir", required=True, type=Path, help="Expert pack directory to verify")
    p_ver.add_argument(
        "--reference-dir",
        type=Path,
        default=None,
        help="Optional identity source pack directory for 100%% logical-expert byte-equality check",
    )
    p_ver.add_argument("--workers", type=int, default=4, help="Parallel layer verification workers")
    p_ver.set_defaults(func=cmd_verify)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
