// Pure decision helper for chunk-paging memory pressure (backend-agnostic).
// Kept header-only so host tests can cover steady-state vs urgent demand
// reclaim watermarks without a Hexagon device.
#pragma once

#include "llama-moe-chunk-pager.h"
#include "llama-moe-pool-plan.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace llama_moe {

enum class paging_motion : uint8_t {
    hold = 0,
    release_pool_trim,
    release_pool_unbind,
    release_chunks,
    restore_pool,
    restore_chunks,
};

inline paging_motion select_paging_motion(chunk_pager::verdict verdict,
                                          pool_pressure_action pool_action,
                                          bool pool_mode, bool restore_ready) {
    if (pool_mode) {
        if (pool_action == pool_pressure_action::trim_one) {
            return paging_motion::release_pool_trim;
        }
        if (pool_action == pool_pressure_action::restore_one) {
            return paging_motion::restore_pool;
        }
        if (pool_action == pool_pressure_action::unbind_logical &&
            verdict == chunk_pager::verdict::free_one) {
            return paging_motion::release_pool_unbind;
        }
        return paging_motion::hold;
    }
    if (verdict == chunk_pager::verdict::free_one) {
        return paging_motion::release_chunks;
    }
    if (verdict == chunk_pager::verdict::grow_one && restore_ready) {
        return paging_motion::restore_chunks;
    }
    return paging_motion::hold;
}

inline bool paging_motion_releases(paging_motion motion) {
    return motion == paging_motion::release_pool_trim ||
            motion == paging_motion::release_pool_unbind ||
            motion == paging_motion::release_chunks;
}

inline bool paging_motion_restores(paging_motion motion) {
    return motion == paging_motion::restore_pool ||
            motion == paging_motion::restore_chunks;
}

struct paging_pressure_input {
    int64_t avail_kb = 0;
    int32_t low_mb = 0;
    int32_t high_mb = 0;
    int32_t need_mb = 0;
    size_t current_bytes = 0;
    size_t pressure_full_bytes = 0;
    bool pool_mode = false;
    int32_t full_budget = 0;
    int32_t pager_budget = 0;
    int32_t resident = 0;
    int32_t base_total = 0;
    int32_t shortage_sum = 0;
    bool can_grow = false;
    int8_t last_dir = 0;
    bool shrink_low_explicit = false;
    bool grow_high_explicit = false;
    bool prealloc = false;
    size_t chunk_bytes = 0;
    chunk_pager::watermarks configured_watermarks;
    pool_pressure_state pool_state;
};

struct paging_pressure_plan {
    chunk_pager::decide_input decide_in;
    chunk_pager::watermarks wm;
    chunk_pager::decision decision;
    pool_pressure_action pool_action = pool_pressure_action::hold;
    int64_t low_eff_kb = 0;
    bool restore_watermark_ok = false;
    bool pool_mode = false;
    int32_t full_budget = 0;
    paging_motion motion = paging_motion::hold;
};

/// 纯决策：把 pager 统一水位、池物理动作、调用方恢复水位合成唯一动作。
inline paging_pressure_plan decide_paging_pressure(const paging_pressure_input & in) {
    paging_pressure_plan out;
    auto & di = out.decide_in;
    const int64_t caller_low_kb = (int64_t) in.low_mb * 1024;
    di.memavail_kb  = in.avail_kb;
    di.shortage_sum = in.shortage_sum;
    di.resident     = in.resident;
    di.budget       = in.pool_mode ? in.pager_budget : in.full_budget;
    di.base_total   = in.base_total;
    di.can_grow     = in.can_grow;
    di.override_low_kb = caller_low_kb;   // 外部覆盖
    di.last_dir     = in.last_dir;
    out.wm = in.configured_watermarks;
    if (!in.pool_mode) {
        // 未显式配置 SHRINK_LOW_MB / GROW_HIGH_MB 时直接遵从调用方水位，
        // 避免 16 GB 大模型默认 1536/3072 MiB 把正常低余量误判为持续受压；
        // 显式 env 覆盖时在稳态 (need_mb <= 0) 下优先遵从显式水位。
        if (!in.shrink_low_explicit) {
            out.wm.shrink_low_kb = caller_low_kb;
        }
        if (!in.grow_high_explicit) {
            out.wm.grow_high_kb  = (int64_t) in.high_mb * 1024;
        }
        if (in.shrink_low_explicit && !in.grow_high_explicit &&
                out.wm.grow_high_kb <= out.wm.shrink_low_kb) {
            out.wm.grow_high_kb = std::max(in.configured_watermarks.grow_high_kb,
                    out.wm.shrink_low_kb + 1024);
        } else if (in.grow_high_explicit && !in.shrink_low_explicit &&
                out.wm.shrink_low_kb >= out.wm.grow_high_kb) {
            out.wm.shrink_low_kb = std::min(in.configured_watermarks.shrink_low_kb,
                    std::max<int64_t>(0, out.wm.grow_high_kb - 1024));
        }
        di.override_low_kb = out.wm.shrink_low_kb;
        if (in.prealloc) {
            out.wm.grow_needs_shortage = false;
        }
    }
    if (in.shrink_low_explicit) {
        di.override_low_kb = out.wm.shrink_low_kb;
    }
    if (!out.wm.valid()) {
        out.wm = chunk_pager::watermarks{};
    }
    if (in.need_mb > 0) {
        // Explicit urgent demand reclaim (e.g. lazy mmproj pre-load): honor the
        // caller's elevated low_mb instead of letting steady-state SHRINK_LOW_MB
        // suppress MoE chunk shrink and fall through to Tier-2 Flash KV Streaming.
        di.override_low_kb = std::max(out.wm.shrink_low_kb, caller_low_kb);
    }
    out.decision = chunk_pager::decide(di, out.wm);
    out.low_eff_kb = std::max(out.wm.shrink_low_kb, di.override_low_kb);
    const bool explicit_steady_grow = in.grow_high_explicit && in.need_mb <= 0;
    const int32_t eff_high_mb = explicit_steady_grow
            ? (int32_t) (out.wm.grow_high_kb / 1024)
            : in.high_mb;
    const int32_t eff_need_mb = explicit_steady_grow ? 0 : in.need_mb;
    out.restore_watermark_ok = pressure_restore_watermark_ok(
            in.avail_kb, out.wm.grow_high_kb, eff_high_mb, eff_need_mb,
            (int64_t) ((in.chunk_bytes + 1023) / 1024));
    if (in.pool_mode) {
        out.pool_action = decide_pool_pressure(in.avail_kb < out.low_eff_kb,
                out.restore_watermark_ok, in.pool_state);
    }
    const bool restore_ready = in.current_bytes < in.pressure_full_bytes &&
            out.restore_watermark_ok;
    out.motion = select_paging_motion(out.decision.v, out.pool_action,
            in.pool_mode, restore_ready);
    out.pool_mode = in.pool_mode;
    out.full_budget = in.full_budget;
    return out;
}

/// Remaining chunk-reclaim byte target for execute_paging_release() after any
/// pf_delta_pool release.
/// - When `avail_refreshed` is true, `avail_kb` already includes `delta_freed`,
///   so chunk reclamation must cover the full remaining `(low_eff_kb - avail_kb)`
///   deficit without double-counting `delta_freed`.
/// - When `avail_refreshed` is false (MemAvailable probe failed), `avail_kb` is
///   still pre-delta, so deduct `delta_freed` once from the pre-delta deficit.
inline size_t paging_release_chunk_deficit_bytes(
        int64_t low_eff_kb, int64_t avail_kb,
        size_t delta_freed, bool avail_refreshed) {
    if (low_eff_kb <= avail_kb) {
        return 0;
    }
    const uint64_t diff_kb = (uint64_t) (low_eff_kb - avail_kb);
    const size_t raw_deficit = diff_kb > std::numeric_limits<size_t>::max() / 1024ULL
            ? std::numeric_limits<size_t>::max()
            : (size_t) diff_kb * 1024ULL;
    if (avail_refreshed) {
        return raw_deficit;
    }
    return raw_deficit > delta_freed ? raw_deficit - delta_freed : 0;
}

struct paging_chunk_reclaim_result {
    size_t  chunk_freed = 0;
    int32_t n_freed     = 0;
};

/// Reclaim chunks via `free_next()` until `chunk_freed` covers `deficit_bytes`
/// (or no reclaimable chunk remains). When `delta_freed == 0` and
/// `deficit_bytes == 0`, frees at most one chunk (single-step shrink); when
/// `delta_freed > 0` already covered the deficit (`deficit_bytes == 0`),
/// frees zero chunks.
template <typename FreeNextFn>
inline paging_chunk_reclaim_result reclaim_paging_chunks_to_deficit(
        size_t deficit_bytes, size_t delta_freed, FreeNextFn && free_next) {
    paging_chunk_reclaim_result res;
    if (delta_freed > 0 && deficit_bytes == 0) {
        return res;
    }
    for (;;) {
        const size_t one = free_next();
        if (one == 0) {
            break;
        }
        res.chunk_freed += one;
        ++res.n_freed;
        if (deficit_bytes == 0 || res.chunk_freed >= deficit_bytes) {
            break;
        }
    }
    return res;
}

} // namespace llama_moe
