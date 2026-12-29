// Backend-agnostic pool sizing plan for the semi-global MoE chunk pool.
// Kept separate so host tests can lock down BUDGET/MAX_MAPS/reserve clamps.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace llama_moe {

struct pool_plan {
    int32_t pool_chunks = 0;      // 实际可创建的池 chunk 数
    int32_t resident_budget = 0;  // churn 时 pager 的 resident 上限；0 = 不设预算
};

/// request: LLAMA_MOE_CHUNK_POOL_CHUNKS
/// budget_mb: LLAMA_MOE_CHUNK_BUDGET_MB (0 = 不限)
/// chunk_bytes: 每个 chunk 的 payload 字节
/// max_maps: LLAMA_MOE_CHUNK_MAX_MAPS (0 = 不限)
/// map_reserve: 给非 MoE/clone/quarantine 预留的映射数
inline pool_plan plan_chunk_pool(int32_t request, int32_t n_layers, int32_t chunks_per_layer,
                                 int32_t budget_mb, size_t chunk_bytes,
                                 int32_t max_maps, int32_t map_reserve, bool churn, int32_t base_chunks = 1) {
    if (request <= 0 || n_layers <= 0 || base_chunks < 1 || chunks_per_layer <= base_chunks || chunk_bytes == 0) {
        return {};
    }
    const int64_t total = (int64_t) n_layers * chunks_per_layer;
    const int64_t base_total = (int64_t) n_layers * base_chunks;
    int64_t eff = std::min<int64_t>((int64_t) request,
            (int64_t) n_layers * (chunks_per_layer - base_chunks));
    if (max_maps > 0) {
        eff = std::min<int64_t>(eff,
                std::max<int64_t>(0, (int64_t) max_maps - n_layers - map_reserve));
    }
    if (budget_mb > 0) {
        const int64_t want_total = ((int64_t) budget_mb * 1024 * 1024) / (int64_t) chunk_bytes;
        eff = std::min<int64_t>(eff, std::max<int64_t>(0, want_total - base_total));
    }
    eff = std::max<int64_t>(0, eff);
    pool_plan p;
    p.pool_chunks = (int32_t) std::min<int64_t>(eff, total);
    if (churn) {
        p.resident_budget = (int32_t) std::min<int64_t>(total, base_total + p.pool_chunks);
    }
    return p;
}


/// Per-chunk payload used by the pager budget. init_chunk_paging() derives it
/// from the *actual* arena bytes (`ggml_backend_buffer_get_size()`, i.e. HTP
/// tiled stride/alignment and buffer padding included) as
/// base_bytes / n_layers / base_chunks. Keep the same integer arithmetic in
/// the auto-selection gate: raw prefill `ggml_nbytes()/ne[2]` is smaller than
/// the HTP allocation on this model (14,868,480 vs 17,301,504 B/chunk), so a
/// gate using the estimate can pass while init clamps the pool to zero.
inline size_t pool_chunk_bytes_from_base(size_t base_bytes, int32_t n_layers, int32_t base_chunks) {
    if (n_layers <= 0 || base_chunks < 1) {
        return 0;
    }
    return base_bytes / (size_t) n_layers / (size_t) base_chunks;
}

/// Auto-selection gate for the default cross-layer paging layout. The runtime
/// cannot page without at least one growth backing: a pool that clamps to zero
/// is a hard error for an explicit global pool, and a pager capped at base_total
/// silently loses its growth path. Before committing default_global, check that
/// MAX_MAPS - reserve and the byte budget still leave room for one growth chunk.
/// Explicit global-pool requests bypass this gate and keep the hard error.
///
/// `chunk_bytes` must be the same physical per-chunk value that
/// init_chunk_paging() later feeds to plan_chunk_pool(); use
/// pool_auto_growth_capacity_from_base() when the real base bytes are known.
inline bool pool_auto_growth_capacity(int32_t request, int32_t n_layers, int32_t chunks_per_layer,
                                      int32_t budget_mb, size_t chunk_bytes,
                                      int32_t max_maps, int32_t map_reserve,
                                      int32_t base_chunks = 1) {
    if (n_layers <= 0 || base_chunks < 1 || chunks_per_layer <= base_chunks) return false;
    const int64_t total = (int64_t) n_layers * chunks_per_layer;
    const int64_t base_total = (int64_t) n_layers * base_chunks;
    int64_t resident = total;
    if (max_maps > 0) {
        const int64_t growth_maps = std::max<int64_t>(0, (int64_t) max_maps - n_layers - map_reserve);
        resident = std::min<int64_t>(resident, base_total + growth_maps);
    }
    if (budget_mb > 0 && chunk_bytes > 0) {
        const int64_t budget_chunks = ((int64_t) budget_mb * 1024 * 1024) / (int64_t) chunk_bytes;
        resident = std::min<int64_t>(resident, std::max<int64_t>(base_total, budget_chunks));
    }
    if (resident <= base_total) return false;
    if (request <= 0) return true;
    if (chunk_bytes == 0) return false;
    return plan_chunk_pool(request, n_layers, chunks_per_layer, budget_mb, chunk_bytes,
                           max_maps, map_reserve, /*churn=*/true, base_chunks).pool_chunks > 0;
}

/// Byte-budget gate fed by the physical base bytes that init_chunk_paging()
/// will use after build_arenas(). The caller sums the real arena sizes, so
/// heterogeneous layers each contribute their own HTP allocation, while this
/// helper still uses the exact integer average that init uses for its scalar
/// budget. A zero result means this auto layout has no growth chunk; the caller
/// must rebuild the ordinary per-layer window instead of letting init throw.
inline bool pool_auto_growth_capacity_from_base(int32_t request, int32_t n_layers,
                                                int32_t chunks_per_layer, int32_t budget_mb,
                                                size_t base_bytes, int32_t max_maps,
                                                int32_t map_reserve, int32_t base_chunks = 1) {
    if (n_layers <= 0 || base_chunks < 1 || base_bytes == 0) return false;
    const size_t chunk_bytes = pool_chunk_bytes_from_base(base_bytes, n_layers, base_chunks);
    if (chunk_bytes == 0) return false;
    return pool_auto_growth_capacity(request, n_layers, chunks_per_layer, budget_mb,
                                     chunk_bytes, max_maps, map_reserve, base_chunks);
}

/// The byte gate is an auto-selection policy. An explicit
/// LLAMA_MOE_GLOBAL_POOL=1 request must keep its original hard error instead of
/// being silently downgraded to the shared bank when the pool clamps to zero.
inline bool auto_paging_byte_gate_applies(bool auto_selected, bool explicit_global) {
    return auto_selected && !explicit_global;
}

/// Pressure restore target in payload bytes:
/// - pool: base + target pool payload (independent of churn/budget)
/// - non-pool with budget: budget_chunks * chunk_bytes
/// - non-pool without budget: configured full window bytes
inline size_t pool_pressure_full_bytes(int32_t pool_chunks_eff, int32_t base_total,
                                       int32_t pool_target, size_t chunk_bytes,
                                       size_t full_bytes, int32_t budget_chunks) {
    if (pool_chunks_eff > 0) {
        return chunk_bytes * (size_t) (base_total + pool_target);
    }
    if (budget_chunks > 0) {
        return chunk_bytes * (size_t) budget_chunks;
    }
    return full_bytes;
}

/// Use the same cost for the watermarks and the actual mapping. Older
/// ungrouped layouts only provide the average chunk size.
template <typename Group>
inline size_t pool_group_chunk_bytes(const Group & group, size_t fallback_bytes) {
    return group.chunk_bytes > 0 ? group.chunk_bytes : fallback_bytes;
}

/// A rounded, per-layout partition need not have the base layers' mean
/// chunk size. Snapshot the current targets, independently of live entries.
template <typename Group>
inline size_t pool_group_pressure_full_bytes(size_t base_bytes, const std::vector<Group> & groups,
                                             size_t fallback_bytes) {
    size_t full = base_bytes;
    for (const auto & group : groups) {
        if (group.target > 0) {
            full += (size_t) group.target * pool_group_chunk_bytes(group, fallback_bytes);
        }
    }
    return full;
}

/// Physical pool pressure action (explicit LLAMA_MOE_CHUNK_POOL_CHUNKS>0).
/// The pager's `resident` only counts logical bindings, so a freshly-created
/// explicit pool has resident == base_total while every growth backing is
/// mapped on the free stack. Low water must still be able to trim those idle
/// backings; only an empty free stack requires querying the pager's
/// base/protection rules before unbinding a live chunk. The reverse also
/// holds: a trim may shrink the churn budget to base_total, but that must not
/// block restoring physical backings up to `target` once pressure clears.
enum class pool_pressure_action : uint8_t {
    hold = 0,
    trim_one = 1,          // unmap+free one idle backing from the free stack
    restore_one = 2,       // re-create+map one backing up to `target`
    unbind_logical = 3,    // no idle backing: caller may query the pager and unbind one
};

struct pool_pressure_state {
    int32_t alive = 0;          // mapped pool backings
    int32_t target = 0;         // desired mapped backings
    int32_t floor = 0;          // keep at least this many mapped
    size_t  free_entries = 0;   // idle backings on the free stack
    bool    trim_enabled = false;
    bool    decode_active = false;
    bool    alloc_blocked = false;
};

inline pool_pressure_action decide_pool_pressure(bool low_pressure,
                                                 bool restore_allowed,
                                                 const pool_pressure_state & in) {
    if (low_pressure) {
        if (in.trim_enabled && !in.decode_active && in.free_entries > 0 &&
            in.alive > in.floor) {
            return pool_pressure_action::trim_one;
        }
        return pool_pressure_action::unbind_logical;
    }
    if (restore_allowed && !in.alloc_blocked && in.alive < in.target) {
        return pool_pressure_action::restore_one;
    }
    return pool_pressure_action::hold;
}

/// Restore requires BOTH watermarks to be satisfied: the internal pager growth
/// watermark (grow_high_kb) and the pressure callback's own reserve
/// (high_mb + need_mb). The next chunk's mapped bytes must also fit above the
/// reserve. All arithmetic is 64-bit KiB; negative need_mb means "no extra
/// reserve" (same convention as the pressure API).
inline bool pressure_restore_watermark_ok(int64_t avail_kb, int64_t grow_high_kb,
                                          int32_t high_mb, int32_t need_mb,
                                          int64_t next_chunk_kb) {
    const int64_t caller_reserve_kb =
            ((int64_t) high_mb + (need_mb > 0 ? (int64_t) need_mb : 0)) * 1024;
    const int64_t reserve_kb = std::max(grow_high_kb, caller_reserve_kb);
    return avail_kb >= reserve_kb + std::max<int64_t>(0, next_chunk_kb);
}

/// Partition `total_chunks` across heterogeneous weight-layout groups
/// proportionally to `group_layers[g]` (largest-remainder / Hamilton method),
/// capping each group at `group_caps[g]`. When `total_chunks` is at least the
/// number of eligible groups (`group_layers[g] > 0 && cap > 0`), every
/// eligible group is guaranteed at least 1 chunk so no quantization tier is
/// starved of elastic growth. Sum of returned targets equals
/// `min(total_chunks, sum(eligible caps))`.
inline std::vector<int32_t> partition_chunk_pool_targets(
        int32_t total_chunks,
        const std::vector<int32_t> & group_layers,
        const std::vector<int32_t> & group_caps) {
    const size_t G = group_layers.size();
    std::vector<int32_t> out(G, 0);
    if (G == 0 || total_chunks <= 0) {
        return out;
    }
    auto cap_of = [&](size_t g) -> int32_t {
        return g < group_caps.size() ? std::max<int32_t>(0, group_caps[g]) : total_chunks;
    };
    int64_t total_cap = 0;
    size_t eligible = 0;
    for (size_t g = 0; g < G; ++g) {
        if (group_layers[g] > 0 && cap_of(g) > 0) {
            total_cap += cap_of(g);
            ++eligible;
        }
    }
    if (total_cap <= 0 || eligible == 0) {
        return out;
    }
    int32_t remaining = (int32_t) std::min<int64_t>(total_chunks, total_cap);

    while (remaining > 0) {
        int64_t active_layers = 0;
        for (size_t g = 0; g < G; ++g) {
            if (group_layers[g] > 0 && out[g] < cap_of(g)) {
                active_layers += group_layers[g];
            }
        }
        if (active_layers <= 0) break;

        struct rem_entry {
            size_t  gid;
            int64_t rem;
            int32_t layers;
        };
        std::vector<rem_entry> rems;
        rems.reserve(G);
        int32_t assigned_round = 0;
        for (size_t g = 0; g < G; ++g) {
            const int32_t cap = cap_of(g);
            if (group_layers[g] <= 0 || out[g] >= cap) continue;
            const int64_t num = (int64_t) remaining * group_layers[g];
            const int32_t add = (int32_t) std::min<int64_t>(num / active_layers, cap - out[g]);
            out[g] += add;
            assigned_round += add;
            if (out[g] < cap) {
                rems.push_back({ g, num % active_layers, group_layers[g] });
            }
        }
        remaining -= assigned_round;
        if (remaining <= 0 || rems.empty()) break;

        std::sort(rems.begin(), rems.end(), [](const rem_entry & a, const rem_entry & b) {
            if (a.rem != b.rem) return a.rem > b.rem;
            if (a.layers != b.layers) return a.layers > b.layers;
            return a.gid < b.gid;
        });
        int32_t gave = 0;
        for (const auto & r : rems) {
            if (remaining <= 0) break;
            if (out[r.gid] < cap_of(r.gid)) {
                ++out[r.gid];
                --remaining;
                ++gave;
            }
        }
        if (gave == 0) break;
    }

    // Guarantee >= 1 chunk per eligible group when total budget allows.
    const int32_t budget_total = (int32_t) std::min<int64_t>(total_chunks, total_cap);
    if (budget_total >= (int32_t) eligible) {
        for (size_t g = 0; g < G; ++g) {
            if (group_layers[g] <= 0 || cap_of(g) <= 0 || out[g] > 0) continue;
            size_t donor = G;
            for (size_t d = 0; d < G; ++d) {
                if (out[d] > 1 && (donor == G || out[d] > out[donor])) {
                    donor = d;
                }
            }
            if (donor < G) {
                --out[donor];
                ++out[g];
            }
        }
    }
    return out;
}

/// Select the most under-filled group (`alive < target`) for pool restore.
/// Compares fill ratios `alive / target` using exact cross-multiplication
/// (`a.alive * b.target < b.alive * a.target`), tie-breaking by largest deficit
/// `(target - alive)` then smallest group id. Returns -1 if all groups are full.
template <typename Alive, typename Target>
inline int32_t select_pool_group_for_restore(size_t count, Alive alive, Target target) {
    int32_t best = -1;
    for (size_t g = 0; g < count; ++g) {
        if (target(g) <= 0 || alive(g) >= target(g)) continue;
        if (best < 0) {
            best = (int32_t) g;
            continue;
        }
        const size_t b = (size_t) best;
        const int64_t lhs = (int64_t) alive(g) * target(b);
        const int64_t rhs = (int64_t) alive(b) * target(g);
        if (lhs < rhs || (lhs == rhs && target(g) - alive(g) > target(b) - alive(b))) {
            best = (int32_t) g;
        }
    }
    return best;
}

inline int32_t select_pool_group_for_restore(
        const std::vector<int32_t> & group_alive,
        const std::vector<int32_t> & group_target) {
    return select_pool_group_for_restore(std::min(group_alive.size(), group_target.size()),
            [&](size_t g) { return group_alive[g]; },
            [&](size_t g) { return group_target[g]; });
}
} // namespace llama_moe
