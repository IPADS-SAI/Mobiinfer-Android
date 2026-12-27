#ifndef GGML_HEXAGON_SYNC_H
#define GGML_HEXAGON_SYNC_H

// Host-side Hexagon peer-dependency flush planner.
//
// Motivation:
//   Each ggml_hexagon_session accumulates operations into an open `op_batch`
//   and records upstream producers in `virt_peers` (same physical NPU) or
//   `phys_peers` (cross physical NPU). Those peer sets are normally drained
//   only when the consumer batch is flushed (`flush_async()` -> `flush_peers()`).
//
//   When dual-HTP splits create round-trip or chained cross-session
//   dependencies (e.g. HTP1[B1] -> HTP0[A1] -> HTP1[B2] on two virtual HTP
//   sessions sharing one physical NPU, or A -> B -> C -> A), recording the
//   return edge without breaking already-open pending chains allows `B2` to
//   append into `HTP1`'s still-open `B1` batch or leaves mutually referencing
//   pending batches. When `HTP0` later flushes `A1`, `flush_peers()` flushes
//   `HTP1` (`B1+B2`) before `A1` executes, inverting causal execution order
//   (`B2` consumes stale output before `A1` runs) and corrupting speculative
//   draft / greedy decode outputs.
//
// This header is deliberately dependency-free (no Hexagon SDK headers) so the
// peer-dependency flush planner can be unit-tested directly on the host.

static inline void ggml_hexagon_plan_peer_dependency_flushes(
        bool   self_has_pending,
        bool   peer_has_open_batch,
        bool   peer_has_peers,
        bool   flush_peer_batch,
        bool & flush_self,
        bool & flush_peer,
        bool & flush_peer_peers) {
    const bool peer_has_pending = peer_has_open_batch || peer_has_peers;

    // If both consumer (`self`) and producer (`peer`) already hold unflushed
    // work (an open op_batch or unflushed peer dependencies), flush `self`
    // first to seal its earlier batch before introducing the new incoming edge
    // from `peer`.
    flush_self = self_has_pending && peer_has_pending;

    // On same-physical-NPU virtual peers (`flush_peer_batch == true`), there is
    // no cross-NPU hardware fence separating batches, so also flush `peer`
    // (including its peers and open batch) whenever `peer` has pending work.
    // That guarantees `peer`'s producer batch is closed and submitted ahead of
    // `self`, preventing later round-trip ops on `peer` from coalescing into
    // the producer batch.
    //
    // On cross-physical-NPU paths (`flush_peer_batch == false`), hardware
    // fences order execution across devices, so `peer`'s open batch can remain
    // open to coalesce the upcoming copy/fence signal. However, if `peer`
    // itself still carries unflushed `virt_peers`/`phys_peers`, drain ONLY
    // `peer->flush_peers()` so `peer` has out-degree 0 before adding the edge
    // `self -> peer` — preventing both 2-session `phys` cycles and 3-session
    // mixed `virt + phys` deadlocks while preserving `peer`'s open batch.
    flush_peer       = flush_peer_batch && peer_has_pending;
    flush_peer_peers = !flush_peer && peer_has_peers;
}

#endif // GGML_HEXAGON_SYNC_H
