#pragma once

// MoE 运行时配置 env 的**纯解析函数**。
//
// 这些开关（`LLAMA_MOE_LAYER_WINDOWS` / `LLAMA_MOE_EVICT[_LAYERS]` /
// `LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH` / `LLAMA_MOE_PREFETCH_REFRESH`）过去把
// 非法输入静默忽略：一次配置笔误不会报错，只会让上机 A/B 白跑。把解析抽到这里
// 是为了能在 host 上直接单测（`tests/test-moe-config.cpp`，不需要模型/后端/HTP）。
//
// **约束：解析语义与运行期默认行为逐位不变。** 非法项仍按原行为处理（跳过 / 截断 /
// 返回 0 / 抛错），只是额外返回 `ignored` / `warnings`，让调用方能把「你写的配置
// 没生效」打进日志。默认配置（env 未设或为空）不产生任何诊断。
//
// 头文件不依赖 llama / ggml / 后端，也不 include 其它项目头文件（避免把
// `llama-moe-slot-manager.h` 的既有告警带进新的编译单元、污染告警基线）。

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace llama_moe {
namespace config {

// ── LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH ────────────────────────────────────
//
// 预取深度既要装得进 slot bank，又要有上限（再深 gate 预测精度会崩）。
// 语义（`llama-moe-slot.h` 旧实现，保持不变）：
//   负数            -> 0（关闭）
//   > max_depth(16) -> 16
//   bank < 2*depth+8 -> 0（bank 太小，预取静默关闭）
inline constexpr int max_prefetch_depth = 16;

inline int normalize_prefetch_depth(int bank, int requested) {
    const int depth = requested < 0 ? 0 : (requested > max_prefetch_depth ? max_prefetch_depth : requested);
    return bank >= 2 * depth + 8 ? depth : 0;
}

// Proportional low-W prefetch slot scaling: when decode_window <= 48 and neither
// prefetch depth nor explicit chunk geometry was manually overridden, cap default
// prefetch_slots (<= 2 at W <= 32, <= 4 at 32 < W <= 48) so small decode windows
// do not reserve excessive prefetch slots at the expense of window_max_rows or RAM.
inline int32_t scale_low_w_prefetch_slots(
        int32_t decode_window,
        int32_t prefetch_slots,
        bool    explicit_override) {
    if (explicit_override || decode_window <= 0 || prefetch_slots <= 0 || decode_window > 48) {
        return prefetch_slots;
    }
    const int32_t cap = decode_window <= 32 ? 2 : 4;
    return std::min(prefetch_slots, cap);
}

// LLAMA_MOE_PREFILL_WARM_THREADS: auto uses all available workers up to four.
// Row count affects pacing, not the number of workers.
inline int resolve_prefill_warm_threads(int env_threads, int io_threads, size_t n_jobs) {
    if (n_jobs == 0) {
        return 0;
    }
    const int max_th = std::min(4, std::max(1, io_threads));
    int want = env_threads;
    if (want <= 0) {
        want = max_th;
    }
    want = std::min(max_th, std::max(1, want));
    return (int) std::min<size_t>((size_t) want, n_jobs);
}

// Decide whether a prefill ubatch should run warm_from_prefill():
//   - Decode / tiny ubatches (<= 8 tokens): never warm.
//   - Cold decode cache (!cache_warmed): warm once on the first wide prefill
//     ubatch so all subsequent prompt chunks immediately get dec_ram_hit.
//   - Already-warmed decode cache: only refresh on the caller-designated final
//     prefill batch's last ubatch (is_final_chunk && moe_prefill_final), avoiding
//     redundant mid-prompt memcpy, cache thrashing, and synchronize() stalls.
inline bool should_enable_prefill_warm(
        bool is_final_chunk,
        bool moe_prefill_final,
        bool cache_warmed,
        int32_t ubatch_tokens) {
    if (ubatch_tokens <= 8) {
        return false;
    }
    if (!cache_warmed) {
        return true;
    }
    return is_final_chunk && moe_prefill_final;
}

// Decide whether prefill warming on an already-warmed layer may evict stale
// resident Decode slots (Tail Prefill-Warm):
//   - Cold layer (!dec_warmed_once): always allowed (initial cold fill).
//   - Warm layer on a short follow-up prompt (prefill_turn_tokens <= warm_rows):
//     NEVER evict hot prior-turn Decode residents (preserves Turn-2+ zero-evict
//     behavior while still touching hits and filling any free backed slots).
//   - Warm layer at the tail of a long multi-chunk prompt
//     (is_tail_warm && prefill_turn_tokens > warm_rows, e.g. 4K-128K prompts
//     where Chunk 0 warmed thousands of tokens ago): allow evicting stale cold
//     residents so the prompt's tail topic/instruction experts populate the
//     Decode LRU/LRFU window before Token 0.
inline bool should_prefill_warm_allow_evict(
        bool    dec_warmed_once,
        bool    is_tail_warm,
        int64_t prefill_turn_tokens,
        int32_t warm_rows) {
    if (!dec_warmed_once) {
        return true;
    }
    if (!is_tail_warm || warm_rows <= 0) {
        return false;
    }
    return prefill_turn_tokens > (int64_t) warm_rows;
}

// Decide whether a 32-bit Hexagon VMEM backend (v73/v75/v79, dma64=0) should
// auto-enable dynamic per-layer MoE decode arenas when LLAMA_MOE_DYNAMIC_WINDOW
// is unset, preventing 3 monolithic >1.5 GiB family buffers from thrashing
// HAP_mmap/HAP_munmap ~240x/step across the 3.2 GiB 32-bit DSP VA limit.
inline bool should_auto_enable_32bit_vmem_dynamic_window(
        bool    env_present,
        bool    env_value,
        bool    phase_reuse,
        int32_t decode_window,
        bool    has_hexagon_32bit_vmem) {
    if (env_present) {
        return env_value;
    }
    return has_hexagon_32bit_vmem && !phase_reuse && decode_window > 0;
}

// Resolve default ownership_group when LLAMA_MOE_OWNERSHIP_GROUP is unset:
// on 32-bit Hexagon VMEM targets (dma64=0), pack each layer's (gate, up, down)
// into 1 unified rpcmem arena per layer (ownership_group=1) instead of one
// giant multi-layer part that splits across opt_mbuf_static boundaries.
// When LLAMA_MOE_OWNERSHIP_GROUP is explicitly set (including =0 for all layers),
// the explicit value is always honored.
inline int32_t resolve_default_ownership_group(
        bool    env_present,
        int32_t env_ownership_group,
        int32_t n_layers,
        bool    has_hexagon_32bit_vmem) {
    if (n_layers <= 0) {
        return 1;
    }
    if (env_present) {
        return (env_ownership_group > 0)
            ? std::min<int32_t>(env_ownership_group, n_layers)
            : n_layers;
    }
    return has_hexagon_32bit_vmem ? 1 : n_layers;
}

// Greedy size-capped uniform-slab grouping for 32-bit VMEM devices:
// pack contiguous layers [start, end) into each arena group up to max_bytes
// (and at most max_layers layers per group), advancing at least one layer per
// group even if a single layer exceeds max_bytes.
inline std::vector<std::pair<size_t, size_t>> build_arena_group_ranges(
        const std::vector<size_t> & layer_bytes,
        size_t max_bytes,
        size_t max_layers) {
    std::vector<std::pair<size_t, size_t>> ranges;
    const size_t n = layer_bytes.size();
    if (n == 0) {
        return ranges;
    }
    const size_t cap_layers = std::max<size_t>(1, max_layers);
    size_t il = 0;
    while (il < n) {
        const size_t start = il;
        size_t acc_bytes = 0;
        while (il < n && (il - start) < cap_layers) {
            const size_t lbytes = layer_bytes[il];
            if (il > start && (lbytes > max_bytes || acc_bytes > max_bytes - lbytes)) {
                break;
            }
            acc_bytes += lbytes;
            ++il;
        }
        ranges.emplace_back(start, il);
    }
    return ranges;
}

// Map a layer index to its arena group index.
// When arena_group_ranges is non-empty (e.g. LLAMA_MOE_OWNERSHIP_MAX_MIB > 0),
// locate the [first, second) range containing il; otherwise divide by
// max(1, ownership_group). Returns -1 if il is out of range / uncovered.
inline int32_t layer_to_arena_group(
        size_t il,
        size_t n_layers,
        int32_t ownership_group,
        const std::vector<std::pair<size_t, size_t>> & arena_group_ranges) {
    if (!arena_group_ranges.empty()) {
        for (size_t g = 0; g < arena_group_ranges.size(); ++g) {
            if (il >= arena_group_ranges[g].first && il < arena_group_ranges[g].second) {
                return (int32_t) g;
            }
        }
        return -1;
    }
    if (il >= n_layers) {
        return -1;
    }
    return (int32_t) (il / (size_t) std::max<int32_t>(1, ownership_group));
}

// LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS: threshold at which prefill prefetches all
// experts for the next layer instead of running the lookahead router. <= 0 disables.
inline constexpr int default_prefill_prefetch_all_rows = 512;

inline int parse_prefill_prefetch_all_rows(const char * env_value) {
    return (env_value && *env_value) ? std::atoi(env_value) : default_prefill_prefetch_all_rows;
}

inline int prefill_prefetch_all_rows_threshold() {
    return parse_prefill_prefetch_all_rows(std::getenv("LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS"));
}

inline bool should_prefill_prefetch_all(int32_t n_rows, int threshold) {
    return threshold > 0 && n_rows >= threshold;
}

// Physics-derived auto threshold for switching between router lookahead and
// prefetch-all during prefill based on uncached UFS bytes per layer:
//   ufs_all_mb = max(0, n_expert - effective_window) * expert_bytes / 1e6
// - <= 125 MB/layer (e.g. Q2_K W>=144): threshold 576 (ub=512 uses lookahead to
//   save ~24% UFS IO; >=576 / ub=1024 uses prefetch-all with ~0 exposed stall).
// - > 125 MB/layer (e.g. Q3_K W<=128, Q4_0 W<=96, low-W Q2_K): threshold 768
//   (ub=512..767 uses lookahead to save 31-40% UFS IO; ub=1024 uses prefetch-all).
inline int resolve_adaptive_prefill_all_rows(
        int32_t n_expert, int32_t effective_window, size_t expert_bytes) {
    if (n_expert <= 0 || expert_bytes == 0) {
        return default_prefill_prefetch_all_rows;
    }
    const int32_t uncached = std::max<int32_t>(0, n_expert - std::max<int32_t>(0, effective_window));
    const double ufs_mb = ((double) uncached * (double) expert_bytes) / 1.0e6;
    return (ufs_mb <= 125.0) ? 576 : 768;
}

// Physics-derived lookahead top-K per token during prefill when explicit
// LLAMA_MOE_PREFILL_PREFETCH_TOPK is unset:
// - Compute-balanced regime (ufs_mb <= 125 MB/L and n_rows >= 384, e.g. Q2_K W>=144 ub=512):
//   2*n_expert_used (16) slashes synchronous Wave-2 extra stalls while Wave-1 stays in HTP shadow.
// - Large IO-bound / cold-boot chunks (ufs_mb > 125 MB/L and n_rows >= 512, e.g. cold
//   progressive-boot ub=512 or Q3_K/Q4_0 ub=512): 1.5*n_expert_used (12) cuts the ~1,000+
//   synchronous Wave-2 extra misses (39 barriers + shattered 1-expert LBA reads) without
//   paying 2*K false-positive bandwidth.
// - Smaller chunks (n_rows < 384, or IO-bound 384..511): tight n_expert_used (8).
inline int resolve_adaptive_prefill_topk(
        int32_t n_expert, int32_t n_expert_used, int32_t effective_window,
        size_t expert_bytes, int32_t n_rows) {
    const int base_k = std::max<int>(1, (int) n_expert_used);
    if (n_rows < 384 || n_expert <= 0 || expert_bytes == 0) {
        return std::min<int>((int) std::max<int32_t>(1, n_expert), base_k);
    }
    const int32_t uncached = std::max<int32_t>(0, n_expert - std::max<int32_t>(0, effective_window));
    const double ufs_mb = ((double) uncached * (double) expert_bytes) / 1.0e6;
    const int want = (ufs_mb <= 125.0)
        ? (base_k * 2)
        : ((n_rows >= 512) ? (base_k + (base_k + 1) / 2) : base_k);
    return std::min<int>((int) n_expert, want);
}

// ── Predicted expert candidate expansion (Issue #28 B08) ──────────────────
//
// `all_ids` is column-major [ranks_total, rows] where entry (row, j) lives at
// `row * ranks_total + j`, and block `kb` occupies ranks `[kb * width, (kb+1) * width)`.
//   - Single-row (`rows == 1`): preserves rank order AND retains duplicates (no `seen` work).
//   - Multi-row (`rows > 1`): interleaves by rank across rows, deduplicating via caller-owned
//     `seen` scratch so steady-state decode allocates zero bytes.
inline void expand_predicted_experts(
        const int32_t * all_ids,
        int32_t rows,
        int32_t ranks_total,
        int32_t kb,
        int32_t block_stride,
        int32_t active_width,
        int32_t n_expert,
        std::vector<int32_t> & pred,
        std::vector<uint8_t> & seen) {
    pred.clear();
    if (!all_ids || rows <= 0 || block_stride <= 0 || active_width <= 0 || ranks_total <= 0 || kb < 0 || n_expert <= 0) {
        return;
    }
    if ((uint64_t) kb + 1 > (uint64_t) ranks_total / (uint64_t) block_stride) {
        return;
    }
    const int32_t width = std::min(block_stride, active_width);
    const size_t pred_cap = (size_t) width * (size_t) rows;
    if (pred.capacity() < pred_cap) {
        pred.reserve(pred_cap);
    }
    const size_t base = (size_t) kb * (size_t) block_stride;
    if (rows == 1) {
        for (int32_t rank = 0; rank < width; ++rank) {
            const int32_t expert = all_ids[base + (size_t) rank];
            if (expert >= 0 && expert < n_expert) {
                pred.push_back(expert);
            }
        }
        return;
    }
    if (seen.size() != (size_t) n_expert) {
        seen.resize((size_t) n_expert);
    }
    std::memset(seen.data(), 0, seen.size());
    for (int32_t rank = 0; rank < width; ++rank) {
        for (int32_t row = 0; row < rows; ++row) {
            const int32_t expert = all_ids[(size_t) row * (size_t) ranks_total + base + (size_t) rank];
            if (expert >= 0 && expert < n_expert && !seen[(size_t) expert]) {
                seen[(size_t) expert] = 1;
                pred.push_back(expert);
            }
        }
    }
}

inline void expand_predicted_experts(
        const int32_t * all_ids,
        int32_t rows,
        int32_t ranks_total,
        int32_t kb,
        int32_t width,
        int32_t n_expert,
        std::vector<int32_t> & pred,
        std::vector<uint8_t> & seen) {
    expand_predicted_experts(all_ids, rows, ranks_total, kb, width, width, n_expert, pred, seen);
}

// ── Per-layer resize width validation & clamping (Issue #28 B09) ──────────
enum class layer_resize_status {
    ok_positive,
    ok_bank_only,
    err_size_mismatch,
    err_negative,
    err_mixed_zero,
};

struct layer_resize_plan {
    layer_resize_status status = layer_resize_status::ok_bank_only;
    size_t bad_layer = 0;
    int32_t bad_width = 0;
    std::vector<int32_t> clamped;
    int32_t max_w = 0;
};

inline layer_resize_plan validate_layer_resize_widths(
        const std::vector<int32_t> & widths,
        const std::vector<uint8_t> & enabled,
        int32_t min_width,
        int32_t max_width = 1024) {
    layer_resize_plan plan;
    if (widths.size() != enabled.size()) {
        plan.status = layer_resize_status::err_size_mismatch;
        return plan;
    }
    int n_positive = 0;
    int n_zero = 0;
    for (size_t il = 0; il < enabled.size(); ++il) {
        if (!enabled[il]) {
            continue;
        }
        if (widths[il] < 0) {
            plan.status = layer_resize_status::err_negative;
            plan.bad_layer = il;
            plan.bad_width = widths[il];
            return plan;
        }
        if (widths[il] == 0) {
            ++n_zero;
        } else {
            ++n_positive;
        }
    }
    if (n_positive > 0 && n_zero > 0) {
        plan.status = layer_resize_status::err_mixed_zero;
        return plan;
    }
    if (n_positive == 0) {
        plan.status = layer_resize_status::ok_bank_only;
        return plan;
    }
    plan.status = layer_resize_status::ok_positive;
    plan.clamped.assign(enabled.size(), 0);
    for (size_t il = 0; il < enabled.size(); ++il) {
        if (!enabled[il]) {
            continue;
        }
        int32_t w = std::max<int32_t>(widths[il], min_width);
        w = std::min<int32_t>(w, max_width);
        plan.clamped[il] = w;
        plan.max_w = std::max(plan.max_w, w);
    }
    return plan;
}

enum class resize_failure_recovery {
    keep_old_window,      // atomic local replacement failed -> preserve existing window
    fallback_shared_bank, // non-atomic full rebuild failed after release -> drop to shared bank
};

inline resize_failure_recovery classify_resize_failure_recovery(bool allow_atomic) {
    return allow_atomic
            ? resize_failure_recovery::keep_old_window
            : resize_failure_recovery::fallback_shared_bank;
}

// ── LLAMA_MOE_LAYER_WINDOWS ───────────────────────────────────────────────
//
// 格式 `层:宽度[,...]`，未列出的层用 base（= 全局 decode window）。
// 行为与旧实现一致：
//   * 空串 / nullptr : 全部用 base；
//   * 宽度夹到 [lo, hi]（lo = max(1, n_expert_used)，hi = 1024）；
//   * 负层号 / 越界层号 / 宽度 <= 0 : **跳过该项**，继续解析后面的项；
//   * 缺少 `:` 或宽度不是数字 : **停止解析**（已解析的项仍生效）；
//   * 同层重复出现 : 后者覆盖前者。
// 被跳过/截断的项写进 `ignored`，调用方负责打日志（旧实现完全静默）。
struct layer_windows {
    std::vector<int32_t>    widths;    // 大小 = max(n_layers, 0)，初值 base
    std::vector<std::string> ignored;  // 每个未生效的项一条说明
};

namespace detail {

inline std::string window_item_text(const char * p) {
    const char * end = p;
    while (*end && *end != ',') ++end;
    return std::string(p, (size_t) (end - p));
}

inline std::string window_layer_range(int32_t n_layers) {
    return "[0," + std::to_string((long long) n_layers) + ")";
}

} // namespace detail

inline layer_windows parse_layer_windows(const char * spec, int32_t n_layers, int32_t base,
                                         int32_t lo, int32_t hi) {
    layer_windows out;
    out.widths.assign(n_layers > 0 ? (size_t) n_layers : 0, base);
    if (base <= 0 || !spec || !*spec || n_layers <= 0) {
        return out;                     // 未启用窗口 / 没有按层覆盖
    }

    const char * p = spec;
    while (*p) {
        while (*p == ' ' || *p == ',') ++p;
        if (!*p) break;

        const char * item = p;
        char * end = nullptr;
        const long il = std::strtol(p, &end, 10);
        if (end == p || *end != ':') {
            out.ignored.push_back("stopped at '" + detail::window_item_text(item) +
                                  "': expected layer:width");
            break;
        }
        p = end + 1;
        const long w = std::strtol(p, &end, 10);
        if (end == p) {
            out.ignored.push_back("stopped at '" + detail::window_item_text(item) +
                                  "': expected width after ':'");
            break;
        }
        p = end;

        if (il >= 0 && il < n_layers && w > 0) {
            out.widths[(size_t) il] = (int32_t) std::min<long>(std::max<long>(w, lo), hi);
        } else if (il < 0 || il >= n_layers) {
            out.ignored.push_back("ignored '" + detail::window_item_text(item) +
                                  "': layer out of range " + detail::window_layer_range(n_layers));
        } else {
            out.ignored.push_back("ignored '" + detail::window_item_text(item) +
                                  "': width must be > 0");
        }
    }
    return out;
}

// The user-facing layer numbers are routed ordinals. Dense blocks and MTP
// do not consume ordinals. All runtime and allocation lookups use GGUF indices.
inline layer_windows resolve_layer_windows(const char * spec, const std::vector<int32_t> & routed,
                                            size_t n_layers, int32_t base, int32_t top_k) {
    auto parsed = parse_layer_windows(spec, int32_t(routed.size()), base, top_k, 1024);
    std::vector<int32_t> absolute(n_layers);
    for (size_t i = 0; i < routed.size(); ++i) {
        absolute.at((size_t) routed[i]) = parsed.widths[i];
    }
    parsed.widths = std::move(absolute);
    return parsed;
}

// ── LLAMA_MOE_EVICT / LLAMA_MOE_EVICT_LAYERS ──────────────────────────────
//
// `LLAMA_MOE_EVICT = lru（默认）| lfu | lfu<N> | lrfu | lrfu<H>`；
//   - lfu<N>: `<N>` 是计数减半周期（0 / 缺省 = 不衰减）；
//   - lrfu<H>: Log2-space LRFU，`<H>` 是 token 半衰期（缺省 = 24）。
enum class evict_policy { lru, lfu, lrfu };

static constexpr uint32_t kDefaultLrfuHalfLife = 24;

struct evict_spec {
    evict_policy policy;
    uint32_t decay;        // lfu: decay period; lrfu: token half-life
    std::string error;     // 非空 = 调用方必须抛错（旧行为）
    std::string warning;   // 非空 = 值按旧行为解释，但配置可能写错了

    evict_spec() : policy(evict_policy::lru), decay(0) {}
};

inline evict_spec parse_evict_spec(const char * value, const char * what) {
    evict_spec out;
    if (!value || !*value || std::strcmp(value, "lru") == 0) {
        return out;                     // 默认 lru
    }
    if (std::strncmp(value, "lrfu", 4) == 0) {
        out.policy = evict_policy::lrfu;
        out.decay  = kDefaultLrfuHalfLife;
        const char * suffix = value + 4;
        if (*suffix) {
            char * end = nullptr;
            const unsigned long parsed = std::strtoul(suffix, &end, 10);
            if (!(*suffix >= '0' && *suffix <= '9') || *end || parsed == 0) {
                out.warning = std::string("half-life suffix '") + suffix +
                              "' is not a positive integer; using " + std::to_string((unsigned long) out.decay);
            } else {
                out.decay = (uint32_t) std::min<unsigned long>(parsed, UINT32_MAX);
            }
        }
        return out;
    }
    if (std::strncmp(value, "lfu", 3) != 0) {
        out.error = std::string(what) + " must be lru | lfu | lfu<N> | lrfu | lrfu<H>";
        return out;
    }

    out.policy = evict_policy::lfu;
    const char * suffix = value + 3;
    if (*suffix) {
        char * end = nullptr;
        // 与旧实现一致：strtoul 的成功/失败都不报错；解析不出来就是 0。
        out.decay = (uint32_t) std::strtoul(suffix, &end, 10);
        if (!(*suffix >= '0' && *suffix <= '9') || *end) {
            out.warning = std::string("decay suffix '") + suffix +
                          "' is not a plain integer; using " + std::to_string((unsigned long) out.decay);
        }
    }
    return out;
}

struct evict_layers {
    std::map<int32_t, evict_spec> layers;  // 层号 -> 覆盖；同层后者胜
    std::string error;                     // 非空 = 调用方必须抛错
    std::vector<std::string> warnings;     // 非致命异常（旧实现静默接受）
};

inline evict_layers parse_evict_layers(const char * value) {
    evict_layers out;
    if (!value || !*value) {
        return out;
    }

    const std::string spec(value);
    size_t pos = 0;
    while (pos <= spec.size()) {
        const size_t comma = spec.find(',', pos);
        const std::string item = spec.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        pos = comma == std::string::npos ? spec.size() + 1 : comma + 1;
        if (item.empty()) continue;

        const size_t colon = item.find(':');
        if (colon == std::string::npos) {
            out.error = "LLAMA_MOE_EVICT_LAYERS expects layer:policy[,...]";
            return out;
        }

        const std::string layer_text = item.substr(0, colon);
        char * end = nullptr;
        const long parsed = std::strtol(layer_text.c_str(), &end, 10);
        const int32_t layer = (int32_t) parsed;
        if (end == layer_text.c_str() || *end) {
            // 旧实现不检查 end：'abc:lru' 会被当成 layer 0。保持数值不变，只记录告警。
            out.warnings.push_back("layer '" + layer_text + "' is not a plain integer; using " +
                                   std::to_string((long long) layer));
        }
        if (layer < 0) {
            out.error = "LLAMA_MOE_EVICT_LAYERS: layer must be >= 0";
            return out;
        }

        const evict_spec parsed_spec = parse_evict_spec(item.substr(colon + 1).c_str(), "LLAMA_MOE_EVICT_LAYERS");
        if (!parsed_spec.error.empty()) {
            out.error = parsed_spec.error;
            return out;
        }
        if (!parsed_spec.warning.empty()) {
            out.warnings.push_back("layer " + std::to_string((long long) layer) + ": " + parsed_spec.warning);
        }
        out.layers[layer] = parsed_spec;   // 重复层号：后者覆盖（旧行为）
    }
    return out;
}

// ── LLAMA_MOE_PREFETCH_REFRESH 前置条件 ───────────────────────────────────
//
// REFRESH 依赖 Ready window + 打开的预取；不满足时旧实现直接抛
// `LLAMA_MOE_PREFETCH_REFRESH requires ...`。这里把判据拆成标志位，
// 让单测能覆盖每个前置条件，也让运行期错误信息能指出**到底缺哪一个**。
struct refresh_state {
    bool managers_active;   // Ready window 的 slot manager 已建立
    bool window_mode;       // 预取走 decode 窗口
    bool matmul_split;      // matmul_split > 0
    bool prefetch_enabled;  // depth 归一化后 > 0
    int  read_n;            // 每层预读多少个专家（<=0 = 关）
    int  horizon;           // 跨层流水 horizon（<=1 = 只预测下一层）
    bool io_budget;         // LLAMA_MOE_EXPERT_IO_BUDGET != 0
    bool h1_front;          // LLAMA_MOE_PREFETCH_H1_FRONT != 0
};

enum refresh_requirement : unsigned {
    refresh_ready_window   = 1u << 0,
    refresh_split_zero     = 1u << 1,
    refresh_horizon_gt_one = 1u << 2,
    refresh_prefetch_read  = 1u << 3,
    refresh_io_budget_zero = 1u << 4,
    refresh_h1_front_zero  = 1u << 5,
};

inline unsigned prefetch_refresh_missing(const refresh_state & state) {
    unsigned missing = 0;
    if (!state.managers_active || !state.window_mode) missing |= refresh_ready_window;
    if (state.matmul_split)                        missing |= refresh_split_zero;
    if (state.horizon <= 1)                        missing |= refresh_horizon_gt_one;
    if (!state.prefetch_enabled || state.read_n <= 0) missing |= refresh_prefetch_read;
    if (state.io_budget)                           missing |= refresh_io_budget_zero;
    if (state.h1_front)                            missing |= refresh_h1_front_zero;
    return missing;
}

inline std::string refresh_missing_text(unsigned missing) {
    struct entry { unsigned bit; const char * text; };
    static const entry entries[] = {
        { refresh_ready_window,   "ready-window" },
        { refresh_split_zero,     "matmul_split=0" },
        { refresh_horizon_gt_one, "horizon>1" },
        { refresh_prefetch_read,  "prefetch/read>0" },
        { refresh_io_budget_zero, "io-budget=0" },
        { refresh_h1_front_zero,  "h1-front=0" },
    };
    std::string out;
    for (const entry & e : entries) {
        if (!(missing & e.bit)) continue;
        if (!out.empty()) out += ", ";
        out += e.text;
    }
    return out;
}

// Auto-LRFU eviction threshold (evaluated against cache slots excluding the K
// lookahead prefetch reserve slots): enables LRFU (and auto pf_probation) on
// partial windows up to cache<=128 (e.g. 16 GB Q3_K W=128+pf12 = 140 slots),
// while keeping high-residency windows (e.g. Q2_K W=176+pf16) and all-resident
// windows (window_width >= n_expert) on lightweight LRU.
inline constexpr int32_t kAutoLrfuMaxCacheSlots = 128;

inline bool should_auto_enable_lrfu(
        int32_t window_width, int32_t prefetch_slots, int32_t n_expert) {
    if (window_width <= 0) {
        return false;
    }
    if (n_expert > 0 && window_width >= n_expert) {
        return false;
    }
    const int32_t pf = std::max<int32_t>(0, prefetch_slots);
    const int32_t cache_slots = (window_width > pf) ? (window_width - pf) : window_width;
    return cache_slots <= kAutoLrfuMaxCacheSlots;
}

// Resolve whether prefetch probation should be enabled for a managed layer:
//   - Explicit LLAMA_MOE_PF_PROBATION=0/1 always takes precedence.
//   - Otherwise auto-enable whenever a non-LRU eviction policy (LRFU/LFU) is active,
//     preventing newly-prefetched experts (with -inf LRFU / 0 LFU score) from being
//     self-cannibalized by sibling prefetches and ensuring speculative demote() works.
inline bool effective_pf_probation(bool has_explicit, bool explicit_val, bool non_lru_evict) {
    return has_explicit ? explicit_val : non_lru_evict;
}

} // namespace config
} // namespace llama_moe
