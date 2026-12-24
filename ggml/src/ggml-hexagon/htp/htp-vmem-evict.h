#ifndef HTP_VMEM_EVICT_H
#define HTP_VMEM_EVICT_H

// Victim selection policy for 32-bit CDSP VMEM eviction in prep_op_bufs()
// (v73 / v75 / v79 where extended 40-bit DMA is unavailable).
//
// Pure header with no DSP, FastRPC, or HAP dependencies so host unit tests
// exercise the exact production ranking and metadata update logic.
//
// Why not linear slot-0 scan or pure LRU?
//   - Linear slot-0 scan suffers from Slot-0 LIFO ping-pong (mmap_buf() inserts
//     into the lowest free slot, which the next overflow immediately evicts) and
//     shreds low-index permanent small buffers (compute scratch, KV/GDN state).
//   - Pure LRU hits Belady's cyclic thrash (0% hit rate) on a 40-layer transformer
//     pass whenever working set > max_vmem.
//
// 5-tier eviction order (lower tier evicted first):
//   Tier 0: Stale / dead mappings (age > HTP_VMEM_STALE_AGE) -> oldest first,
//           largest tie-break. Clears orphaned prefill / resized buffers.
//   Tier 1: Mature probation large mappings (32..384 MiB, reuse_hits == 0,
//           age > HTP_VMEM_GRACE_AGE) -> largest first, MRU tie-break. Recycles
//           1-shot overflow / cold bufs in minimal HAP_munmap2 calls (huge
//           >= 384 MiB mappings route to Tier 2.2 to avoid VA fragmentation).
//   Tier 2: Cyclic non-hot large mappings (size >= 32 MiB, not hot-looping):
//           * subtier 0: mature XL (128..384 MiB, age > HTP_VMEM_GRACE_AGE) -> MRU
//           * subtier 1: mature large (32..128 MiB, age > HTP_VMEM_GRACE_AGE) -> MRU
//           * subtier 2: recently-used large (age <= HTP_VMEM_GRACE_AGE) OR non-stale
//             huge buffers (size >= HTP_VMEM_HUGE_BYTES, e.g. lm_head / large dense slabs)
//             -> LRU (oldest first). Protects active intra-layer buffers (dense
//             Attention->MoE->SharedExp and MoE Phase A->Phase B) from immediate
//             self-eviction, and prevents evicting huge >= 384 MiB mappings whose VA
//             holes are immediately fragmented by smaller cyclic MoE layers (causing
//             repeated full-table defrag storms).
//   Tier 3: Small non-stale mappings (< 32 MiB) -> probation first, then LRU.
//           Protects tiny hot scratch / KV / GDN buffers from syscall storms.
//   Tier 4: Hot-looping large mappings (size >= 32 MiB, hot_streak >= 2 and
//           age <= 4) -> oldest first, smallest tie-break. Protects every-layer
//           monolithic MoE / active draft / active dense chunks.

#include <stdbool.h>
#include <stdint.h>

#define HTP_VMEM_STALE_AGE    256u
#define HTP_VMEM_HOT_GAP      4u
#define HTP_VMEM_GRACE_AGE    4u
#define HTP_VMEM_HOT_STREAK   2u
#define HTP_VMEM_LARGE_BYTES  (32ULL * 1024ULL * 1024ULL)
#define HTP_VMEM_XL_BYTES     (128ULL * 1024ULL * 1024ULL)
#define HTP_VMEM_HUGE_BYTES   (384ULL * 1024ULL * 1024ULL)

struct htp_vmem_evict_meta {
    uint64_t last_used_seq; // batch sequence when last mapped or reused
    uint32_t reuse_hits;    // saturating reuse count since mapped (0 = probation)
    uint32_t hot_streak;    // consecutive short-gap reuses (gap <= HTP_VMEM_HOT_GAP)
};

struct htp_vmem_evict_key {
    uint8_t  tier;
    uint8_t  subtier;
    uint64_t primary;   // smaller is preferred for eviction
    uint64_t secondary; // smaller is preferred for eviction
};

static inline void htp_vmem_evict_meta_clear(struct htp_vmem_evict_meta * meta) {
    meta->last_used_seq = 0u;
    meta->reuse_hits    = 0u;
    meta->hot_streak    = 0u;
}

static inline void htp_vmem_evict_meta_init(struct htp_vmem_evict_meta * meta, uint64_t cur_seq) {
    meta->last_used_seq = cur_seq;
    meta->reuse_hits    = 0u;
    meta->hot_streak    = 0u;
}

static inline void htp_vmem_evict_note_reuse(struct htp_vmem_evict_meta * meta, uint64_t cur_seq) {
    if (cur_seq > meta->last_used_seq) {
        const uint64_t gap = (meta->last_used_seq != 0u) ? (cur_seq - meta->last_used_seq) : UINT64_MAX;
        if (meta->reuse_hits < UINT32_MAX) {
            meta->reuse_hits++;
        }
        if (gap <= (uint64_t) HTP_VMEM_HOT_GAP) {
            if (meta->hot_streak < UINT32_MAX) {
                meta->hot_streak++;
            }
        } else {
            meta->hot_streak = 0u;
        }
        meta->last_used_seq = cur_seq;
    }
}

static inline struct htp_vmem_evict_key htp_vmem_evict_make_key(
        uint64_t size, const struct htp_vmem_evict_meta * meta, uint64_t cur_seq) {
    const uint64_t last = meta->last_used_seq;
    const uint64_t age  = (cur_seq >= last) ? (cur_seq - last) : 0u;
    struct htp_vmem_evict_key k;

    if (age > (uint64_t) HTP_VMEM_STALE_AGE) {
        // Tier 0: stale / dead mapping -> LRU, largest first
        k.tier      = 0u;
        k.subtier   = 0u;
        k.primary   = last;
        k.secondary = UINT64_MAX - size;
        return k;
    }

    if (size >= HTP_VMEM_LARGE_BYTES) {
        const bool is_hot = (meta->hot_streak >= HTP_VMEM_HOT_STREAK) && (age <= (uint64_t) HTP_VMEM_HOT_GAP);
        if (is_hot) {
            // Tier 4: hot-looping large -> oldest first, smallest tie-break
            k.tier      = 4u;
            k.subtier   = 0u;
            k.primary   = last;
            k.secondary = size;
            return k;
        }
        if (age <= (uint64_t) HTP_VMEM_GRACE_AGE || size >= HTP_VMEM_HUGE_BYTES) {
            // Tier 2.2: recently-used large buffer within the active intra-layer window
            // (age <= 4) OR non-stale huge buffer (>= 384 MiB, e.g. lm_head / large dense).
            // Protects active intra-layer buffers from self-eviction, and avoids punching
            // >= 384 MiB VA holes that smaller cyclic MoE buffers immediately fragment
            // (triggering full-table defrag storms). Stale huge buffers (age > 256) are
            // still reclaimed first in Tier 0.
            k.tier      = 2u;
            k.subtier   = 2u;
            k.primary   = last;
            k.secondary = UINT64_MAX - size;
            return k;
        }
        if (meta->reuse_hits == 0u) {
            // Tier 1: mature probation large -> largest first, then MRU
            k.tier      = 1u;
            k.subtier   = 0u;
            k.primary   = UINT64_MAX - size;
            k.secondary = UINT64_MAX - last;
            return k;
        }
        // Tier 2.0/2.1: mature cyclic non-hot large -> XL before 32..128 MiB, then MRU, largest tie-break
        k.tier      = 2u;
        k.subtier   = (size >= HTP_VMEM_XL_BYTES) ? 0u : 1u;
        k.primary   = UINT64_MAX - last;
        k.secondary = UINT64_MAX - size;
        return k;
    }

    // Tier 3: small non-stale mapping -> probation first, then LRU, largest tie-break
    k.tier      = 3u;
    k.subtier   = (meta->reuse_hits == 0u) ? 0u : 1u;
    k.primary   = last;
    k.secondary = UINT64_MAX - size;
    return k;
}

static inline bool htp_vmem_evict_key_better(struct htp_vmem_evict_key cand, struct htp_vmem_evict_key best) {
    if (cand.tier != best.tier) {
        return cand.tier < best.tier;
    }
    if (cand.subtier != best.subtier) {
        return cand.subtier < best.subtier;
    }
    if (cand.primary != best.primary) {
        return cand.primary < best.primary;
    }
    return cand.secondary < best.secondary;
}

#endif // HTP_VMEM_EVICT_H
