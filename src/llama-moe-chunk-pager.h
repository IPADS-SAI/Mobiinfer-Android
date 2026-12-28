#pragma once

// Chunk 分页器：MoE decode 窗口的 chunk 级常驻/分类账本（backend 无关）。
//
// 设计见 exps/chunk-paging-20261119/DESIGN.md。要点：
//   - chunk = slots_per_chunk 个**连续**逻辑 slot；chunk 是页表映射/解映射的最小单位。
//   - 每层 chunk 0 是 base chunk：graph 的 dec 张量引用它，必须常驻（DESIGN §3.2）。
//   - 三态：cold（未映射/absent）→ warm（已映射、可回收）→ hot（已映射、受保护）。
//   - 同一 age（= 同一次 decode 边界）刚 apply_alloc 的 chunk 在当次边界**不会被回收**，
//     避免"预算满 → free 腾位 → alloc → 又 free 新块"的 alloc/free 抖动（review P1-6）。
//   - 本类**不做任何 backend 操作**；runtime 在 decode 边界按 action 调
//     alloc/free 原语（staging buffer、ext_prepare、slab_bind_sparse…）。
//   - 每次 next() 最多给出**一个** alloc 或一个 free，保证单次操作有界。
//
// ── 给 runtime 的调用约定（decode 边界，串行）────────────────────────────────
//   每个 decode 边界（llama_decode 已返回、队列静默，DESIGN §3.4）：
//     1. 回放上一 token 的 slot 事件：
//        - 命中已常驻 chunk 的访问 → touch(layer, slot, age)（返回 true）；
//        - 命中不了（chunk absent）→ **不要** 在批内映射，按"该层已常驻 slot 全满
//          且发生了 slot 级淘汰"调 note_shortage(layer)（信号累加）；
//        - pin/selected lease → set_protected(layer, chunk, on)；
//        - slot 增删后 → set_live_slots(layer, chunk, n)（空 chunk 优先被回收）。
//     2. 调度：a = next(age)。a.none() → 本边界无动作。否则按 a.k 走**一个**
//        backend 事务：
//          alloc → 建 staging part + buffer + ext_prepare + slab_bind_sparse；
//                  成功后 apply_alloc(a.layer, a.chunk, age)；
//          free  → unbind peer + ext_unmap + buffer free；成功后
//                  apply_free(a.layer, a.chunk)（或带 age 的 strict 变体）。
//        事务失败则回滚并且**不**调 apply_*：pager 状态不变，下一次 next() 会
//        给出同一动作（next() 是 const、幂等，未 apply 前重复调用结果稳定）。
//        注意：本边界刚 alloc 的 chunk 不会被本边界的 free 回收；若它是唯一候选，
//        next() 给 none（宁可暂时超预算/不增长，也不抖动）。
//     3. 预算/压力：set_budget()/set_hot_age() 只改参数，不立即回收；随后在边界
//        循环 next() + apply_free() 逐个 free 到预算内（一次一个）。
//   顺序约定：先 touch/note/set_*，再 next()。hot/protected/base chunk 永不被
//   next() 选为 free 目标；apply_free() 也会拒绝它们（strict 变体还拒绝按
//   hot_age 判定的 hot，防止用旧 age 回收刚好被 touch 的 chunk）。
//
// 确定性：同一输入序列（构造 cfg + touch/note/set_* 顺序）→ 同一动作序列；实现
// 不用 RNG/时钟/线程，所有并列一律按 (layer, chunk) 升序 tie-break。hot_age 语义：
// 0 = 只有 protected 算 hot；>0 = age - last_age <= hot_age（且 last_age > 0）算 hot。
//
// 线程模型：调用方串行（decode 边界）。本类不加锁。

#include <algorithm>
#include <climits>
#include <cstdint>
#include <utility>
#include <vector>

namespace llama_moe {

// Automatic cross-layer chunk paging only works when the window geometry matches
// the K8 backing count that the read/upload path already uses: W / slots_per_chunk
// peers (2..8), equally dividing the window. Auto-selection must check this before
// it commits to paging; otherwise a legacy `LLAMA_MOE_K8_BACKINGS=4` setup with
// W80 would select paging and then fail context creation in the hard validation.
inline bool chunk_geometry_matches_k8(int32_t window_width, int32_t slots_per_chunk,
                                      int32_t k8_backings) {
    if (window_width <= 0 || slots_per_chunk <= 0) return false;
    if (k8_backings < 2 || k8_backings > 8) return false;
    if (window_width % slots_per_chunk != 0) return false;
    const int32_t chunks = window_width / slots_per_chunk;
    return chunks >= 2 && chunks <= 8 && chunks == k8_backings;
}

// Worst-case slots a layer must keep resident for one batch: the union of
// rows × top_k experts (capped by the expert count) plus the prefetch reserve
// (omitted when live_union is active, because runtime live_union_admit yields
// in-flight prefetch before demand allocation whenever |U| > avail + evictable).
// Auto-selection and the runtime hard validation both use this function so they
// cannot disagree about whether a base fits.
inline int64_t chunk_required_base_slots(int32_t rows, int32_t n_expert_used,
                                         int32_t n_expert, int32_t prefetch_slots,
                                         bool live_union = false) {
    const int64_t r = (int64_t) std::max(1, rows);
    int64_t need = r * (int64_t) std::max(0, n_expert_used);
    if (n_expert > 0) need = std::min<int64_t>(need, n_expert);
    if (!live_union) {
        need += (int64_t) std::max(0, prefetch_slots);
    }
    return need;
}

// Unclamped base chunk count for that requirement. Callers compare it with the
// window's chunk count: auto-selection falls back to the per-layer window when
// it would consume the last growth page, explicit paging rejects with a
// diagnostic.
inline int32_t chunk_base_chunks_for(int32_t slots_per_chunk, int32_t rows,
                                     int32_t n_expert_used, int32_t n_expert,
                                     int32_t prefetch_slots, bool live_union = false) {
    if (slots_per_chunk <= 0) return 1;
    const int64_t need = chunk_required_base_slots(rows, n_expert_used, n_expert, prefetch_slots, live_union);
    return (int32_t) std::max<int64_t>(1, (need + slots_per_chunk - 1) / slots_per_chunk);
}

// Preserve resident capacity under MAX_MAPS when live_union lowers base_chunks:
// all base chunks of a layer share a single permanent DMA mapping, whereas each
// growth chunk consumes its own mapping. Shrinking base_chunks while MAX_MAPS is
// the binding ceiling (no tighter pool or byte/chunk budget) therefore reduces
// total resident chunks (base_total + growth_maps) without saving any maps.
inline bool chunk_live_union_should_keep_pf_base(int32_t n_layers, int32_t chunks_per_layer,
                                                 int32_t lu_base_chunks, int32_t pf_base_chunks,
                                                 int32_t max_maps, int32_t map_reserve,
                                                 int32_t pool_chunks, int32_t budget_mb,
                                                 int32_t budget_chunks_cfg) {
    if (n_layers <= 0 || chunks_per_layer < 2) return false;
    if (pf_base_chunks <= lu_base_chunks) return false;
    if (pf_base_chunks > chunks_per_layer - 1) return false;
    if (max_maps <= 0 || pool_chunks > 0 || budget_mb > 0 || budget_chunks_cfg > 0) return false;
    const int64_t map_budget  = (int64_t) max_maps - map_reserve;
    const int64_t growth_maps = std::max<int64_t>(0, map_budget - n_layers);
    const int64_t lu_eff      = (int64_t) n_layers * lu_base_chunks + growth_maps;
    const int64_t total       = (int64_t) n_layers * chunks_per_layer;
    return lu_eff < total;
}

// Complete auto-selection predicate: K8 geometry *and* enough capacity to keep
// at least one growth page. W80/D8 with rows=8, top_k=8, prefetch=8 and
// slots_per_chunk=22 needs ceil(72/22)=4 base chunks out of 4, so paging cannot
// grow; auto-selection must keep the per-layer window instead of failing context
// creation.
inline bool chunk_geometry_has_growth_page(int32_t window_width, int32_t slots_per_chunk,
                                           int32_t k8_backings, int32_t rows,
                                           int32_t n_expert_used, int32_t n_expert,
                                           int32_t prefetch_slots, bool live_union = false) {
    if (!chunk_geometry_matches_k8(window_width, slots_per_chunk, k8_backings)) return false;
    const int32_t chunks = window_width / slots_per_chunk;
    return chunk_base_chunks_for(slots_per_chunk, rows, n_expert_used, n_expert,
                                 prefetch_slots, live_union) < chunks;
}

class chunk_pager {
public:
    enum class cls : uint8_t {
        cold = 0, // absent：无 buffer、无映射、该段 slot 全部无效
        warm = 1, // mapped，可被回收
        hot  = 2, // mapped，受保护（selected/pin/近期访问），不可回收
    };

    enum class kind : uint8_t {
        none  = 0,
        alloc = 1, // 为一个"容量不足"的层分配一个 absent chunk
        free  = 2, // 回收一个最合适的 cold/warm chunk（超预算或腾位置）
    };

    struct config {
        int32_t n_layers = 0;          // MoE 层数
        int32_t slots_per_layer = 0;   // 每层窗口宽度（含 prefetch 区）
        int32_t slots_per_chunk = 10;  // 一个 chunk 的 slot 数（用户要求 10）
        // 预算：常驻 chunk 总数上限；0 = 不限（全窗）。
        int32_t max_resident_chunks = 0;
        // hot 判定：0 = 只有显式 protected 才算 hot；>0 = 常驻且 age - last_age <= hot_age
        // （且 last_age > 0，即真的被 touch/alloc 过）算 hot。
        int64_t hot_age = 0;
        // 每层常驻的 base chunk 数；0 = **按批宽自动推导**（见 base_chunks_for()）。
        // >0 = 显式指定（旧的实现只支持 1）。base chunk 的 dec 张量在运行时对应的
        // 每层 `.dec` 视图上必须活着，所以 pager 保证 base 永不回收。
        int32_t base_chunks = 0;
        // 自动推导 base 容量用的批宽（= 窗口要覆盖的最大行数 window_max_rows）。
        // 每层 base 容量必须 >= min(rows × n_expert_used, n_expert)：
        // 这是"该批在最坏情况下的专家并集"，多行批在窗口里跑的前提。
        // rows <= 1 时退化为旧的 base_chunks = 1。
        int32_t rows = 1;
        int32_t n_expert_used = 0;     // top-k（0 = 不启用 rows 推导）
        int32_t n_expert = 0;          // 全库专家数（0 = 不做 n_expert 上限夹紧）
        // 预读暂存区的 slot 数（= prefetch_slots）。自动推导 base 容量时**必须**把它
        // 算进去：paging 下分配/淘汰只在 base chunk 内进行，而预读会把 slot 标成
        // kSlotPending 占住（主路径分配和淘汰都跳过它）。只按"最坏并集"算 base，
        // DEPTH>0 时会因余量被 pending 吃掉而在运行期抛
        // "requires more than N unique experts in one graph"（2026-12-02 真机复现）。
        // runtime 通常显式传 base_chunks；本字段保证**自动推导**路径与之一致。
        int32_t prefetch_slots = 0;
        // When live_union is active, runtime live_union_admit yields in-flight
        // prefetch on demand pressure, so static +prefetch_slots base reserve is omitted.
        bool    live_union     = false;
        // 每个 shortage 信号允许连续 apply_alloc 的 chunk 数（1 = 旧行为）。
        // 目的：增长期容量爬坡太慢（每 token 只长 1 chunk）；runtime 通过
        // LLAMA_MOE_CHUNK_GROW_BURST 设置，host 测试用显式值验证语义。
        // 上限仍由 ops_max（tick 循环）与 absent/base/预算约束。
        int32_t grow_burst = 1;
        // 内存富余度门限（KB）：下一个 alloc 之后可用内存不得低于此值。
        // 0 = 关闭 headroom 判据（旧行为：只看 shortage）。runtime 通过
        // LLAMA_MOE_CHUNK_GROW_FLOOR_MB 设置；host 测试直接注入 memavail_kb。
        int64_t grow_floor_kb = 0;
        // 把读到的 MemAvailable 注入 pager（INT64_MIN = 未知，不施加门限）。
        // **pager 自己绝不读 /proc**：这样内存判据在 host 上可确定性测试。
        int64_t memavail_kb = INT64_MIN;
    };

    // 为什么这次给了这个动作（trace 的 `reason` 字段）。
    enum class reason : uint8_t {
        none            = 0,
        shortage        = 1, // 有容量不足信号（发生了 slot 级淘汰）
        headroom        = 2, // 没有新 shortage，但内存富余 → 提前把容量长起来
        grow_shortage   = 3, // decide(): 缺槽位 且 内存富余 → 增长
        grow_headroom   = 4, // decide(): 内存富余（无 shortage 要求时）→ 增长
        shrink_lowmem   = 5, // decide(): 内存低于释放阈值 → 回收
        hold_hysteresis = 6, // decide(): 处于滞回带 → 保持不动
        rebalance_free  = 7, // online rebalance: free donor chunk for higher-miss receiver
        rebalance_alloc = 8, // online rebalance: allocate freed chunk to receiver in same group
    };

    // Online miss-rate-driven asymmetric W_l chunk rebalancing parameters.
    // Migrates chunks from saturated/low-miss layers to high-miss layers within the
    // same quant group at fixed RAM budget, bounded by hysteresis and cooldowns.
    struct rebalance_config {
        bool    enabled               = false; // opt-in on pager; runtime toggles via env
        double  ema_alpha             = 0.05;  // EMA smoothing factor in (0, 1] (low variance)
        double  hysteresis_ratio      = 2.0;   // receiver_miss >= donor_miss * ratio + eff_min_delta
        double  min_delta             = 0.25;  // absolute floor on miss_ema gap (misses/step)
        double  min_miss_rate_delta   = 0.04;  // scale-invariant miss-rate gap floor (4% of access_ema)
        int32_t warmup_steps          = 16;    // minimum observations per layer before migrating
        int32_t cooldown_steps        = 24;    // per-layer obs-step cooldown after donate/receive
        int32_t global_cooldown_steps = 2;     // minimum global obs steps between rebalance moves
        int32_t min_floor_chunks      = 0;     // donor chunk floor (0 = auto: max(base, min(2, chunks-1)))
    };

    // Pressure-only eviction policy used when over_budget() triggers shrink
    // (e.g., elastic compute temporarily borrowing chunks or low-memory shrink).
    // Normal Decode ordering (evict_priority / online rebalance) is unchanged.
    // During over_budget() shrink, layers are protected down to their configured
    // floor (or an automatic floor derived from budget() / n_layers_) whenever
    // feasible, and candidates are ordered deepest resident layer first, then
    // optional compute_margin (higher shed first), then Decode evict_priority
    // (higher shed first), then highest chunk index when weighted/margined.
    // If configured floors exceed budget() or every layer above its floor is
    // non-evictable (hot/protected/same-age/skipped), eviction relaxes to
    // base_chunks_ so pressure shrink still makes progress safely.
    struct elastic_eviction_config {
        int32_t              min_floor_chunks = 0; // 0 = automatic floor derived from budget() / n_layers_
        std::vector<int32_t> resident_floor;       // optional per-layer floor override (0 = min/auto floor)
        std::vector<int32_t> compute_margin;       // optional per-layer compute slack (higher shed first)
    };

    struct action {
        kind    k     = kind::none;
        int32_t layer = -1;
        int32_t chunk = -1;
        reason  why   = reason::none;
        // 决策时用的注入值（诊断/trace 用，-1 = 未知）。**不是** RNG，不影响确定性。
        int64_t memavail_kb = -1;

        bool none() const { return k == kind::none; }
    };

    // ── 统一水位判定（P2）────────────────────────────────────────────────────
    // 增长与释放**共用同一套判据**。之前增长看 shortage、释放看外部传进来的
    // low_mb，是两套独立逻辑，会互相打架（一边释放一边增长）。
    // 这里是**纯函数**：不读 /proc（memavail 由调用方注入）、不改状态、无 RNG，
    // 因此 host 单测可以精确覆盖每条边界。
    enum class verdict : uint8_t {
        hold     = 0,
        grow_one = 1, // 长一个 chunk（具体长哪个由 runtime 决定）
        free_one = 2, // 回收一个 chunk（具体回收哪个走 pick_free，base/hot/protected 保护不变）
    };

    struct watermarks {
        // 单位 KB。必须 shrink_low < grow_high，两者之间的带是滞回区。
        int64_t grow_high_kb     = 3ll * 1024 * 1024;        // 3 GiB
        int64_t shrink_low_kb    = 3ll * 512 * 1024;         // 1.5 GiB
        // 增长是否**必须**有 shortage 信号。false = 内存富余就长（headroom 模式）。
        // 默认 true：没有需求信号就不要把全窗无脑映射满。
        bool    grow_needs_shortage = true;
        bool valid() const { return grow_high_kb > shrink_low_kb && shrink_low_kb >= 0; }
    };

    struct decide_input {
        int64_t memavail_kb  = INT64_MIN; // INT64_MIN = 未知
        int32_t shortage_sum = 0;         // 各层 pending_shortage 之和
        int32_t resident     = 0;
        int32_t budget       = 0;         // 0 = 全窗（不限）
        int32_t base_total   = 0;         // base_chunks * n_layers（不可回收下限）
        bool    can_grow     = true;      // 还有 absent chunk 且未被 alloc_blocked 停住
        // 外部覆盖（pressure_step 的 low_mb 口子）：>0 时把释放阈值抬到
        // max(shrink_low, override_low)。只影响释放方向，不抬增长阈值。
        int64_t override_low_kb = 0;
        // 上一次的方向（滞回用）：-1 释放 / +1 增长 / 0 无历史。
        int8_t  last_dir = 0;
    };

    struct decision {
        verdict v   = verdict::hold;
        reason  why = reason::none;
        int8_t  dir = 0;   // 决策后的方向（hold 时沿用 last_dir）
        const char * name() const {
            switch (why) {
                case reason::grow_shortage:   return "grow_shortage";
                case reason::grow_headroom:   return "grow_headroom";
                case reason::shrink_lowmem:   return "shrink_lowmem";
                case reason::hold_hysteresis: return "hold_hysteresis";
                default:                      return "hold";
            }
        }
    };

    // 规则（顺序敏感 —— 先释放后增长，才能杜绝"一边释放一边增长"）：
    //   1) memavail 未知（INT64_MIN 或 <0）→ hold（fail-safe）。
    //   2) resident <= base_total → 没有可回收的 chunk；若内存低于下限也只 hold。
    //   3) memavail < max(shrink_low, override_low) → free_one（**不看 shortage**）。
    //   4) memavail > grow_high 且 can_grow：
    //        shortage>0 或 !grow_needs_shortage → grow_one。
    //   5) 其余（滞回带 / 预算满 / 无增长目标）→ hold_hysteresis，方向沿用 last_dir。
    // 预算满**不会**单独导致 free：腾位置只在内存真的低于下限（规则 3）才做。
    static decision decide(const decide_input & in, const watermarks & wm);

    // Startup preallocation & progressive-boot RAM safety reserve (KiB) for
    // init_chunk_paging(), try_prealloc_one(), and progressive_boot_step().
    // Leaves a cushion above shrink_low (shrink_low + 150 MiB, clamped to
    // grow_high when both watermarks are explicit) instead of pinning startup
    // prealloc all the way up at grow_high, while preserving the legacy
    // 1200 MiB default when neither watermark env var is explicitly configured.
    static int64_t resolve_prealloc_reserve_kib(
            bool    grow_high_explicit,
            int64_t grow_high_kb,
            bool    shrink_low_explicit,
            int64_t shrink_low_kb) {
        constexpr int64_t kDefaultReserveKiB = 1200LL * 1024;
        constexpr int64_t kPreallocBufferAboveShrinkKiB = 150LL * 1024;
        if (shrink_low_explicit && shrink_low_kb > 0) {
            const int64_t target = shrink_low_kb <= INT64_MAX - kPreallocBufferAboveShrinkKiB
                    ? shrink_low_kb + kPreallocBufferAboveShrinkKiB
                    : INT64_MAX;
            if (grow_high_explicit && grow_high_kb > 0) {
                return std::min<int64_t>(std::max<int64_t>(shrink_low_kb, grow_high_kb), target);
            }
            return target;
        }
        if (grow_high_explicit && grow_high_kb > 0) {
            return grow_high_kb;
        }
        return kDefaultReserveKiB;
    }

    // Safety reserve (KiB) for elastic_compute chunk repayment in
    // restore_window_slabs(). Allows reclaiming temporarily lent chunks after
    // shrink_elastic_compute() frees the burst compute buffer back to the OS,
    // as long as MemAvailable stays >= shrink_low + 128 MiB (clamped to
    // grow_high if lower), without being blocked by the higher grow_high
    // threshold. Returns 0 when neither watermark is explicitly configured.
    static int64_t resolve_repay_reserve_kib(
            bool    grow_high_explicit,
            int64_t grow_high_kb,
            bool    shrink_low_explicit,
            int64_t shrink_low_kb) {
        constexpr int64_t kRepayBufferAboveShrinkKiB = 128LL * 1024;
        if (shrink_low_explicit && shrink_low_kb > 0) {
            const int64_t target = shrink_low_kb <= INT64_MAX - kRepayBufferAboveShrinkKiB
                    ? shrink_low_kb + kRepayBufferAboveShrinkKiB
                    : INT64_MAX;
            if (grow_high_explicit && grow_high_kb > 0) {
                return std::min<int64_t>(std::max<int64_t>(shrink_low_kb, grow_high_kb), target);
            }
            return target;
        }
        if (grow_high_explicit && grow_high_kb > 0) {
            return grow_high_kb;
        }
        return 0;
    }

    // Temporary pager budget cap for restore_window_slabs(target_bytes) when
    // repaying chunks temporarily lent to elastic_compute. Prevents permanent
    // chunk leaks if pager->budget() was tightened while the burst compute
    // buffer was active, without exceeding full_budget.
    static int32_t resolve_repay_budget(
            int32_t prev_budget,
            int32_t full_budget,
            int32_t resident_chunks,
            size_t  target_bytes,
            size_t  chunk_bytes) {
        if (prev_budget <= 0 || target_bytes == 0 || full_budget <= prev_budget) {
            return prev_budget;
        }
        const size_t denom = std::max<size_t>(1, chunk_bytes);
        const size_t need_chunks = (target_bytes / denom) + ((target_bytes % denom) ? 1u : 0u);
        const int64_t capped_need = need_chunks > (size_t) INT32_MAX
                ? (int64_t) INT32_MAX
                : (int64_t) need_chunks;
        const int64_t want = std::max<int64_t>(prev_budget, (int64_t) resident_chunks + capped_need);
        return (int32_t) std::min<int64_t>(full_budget, want);
    }

    // 构造即初始化：每层 base_chunks 个 chunk 直接标记为常驻（warm）。
    // 非法几何（width 不整除、base 越界、预算越界）抛 std::invalid_argument。
    explicit chunk_pager(const config & cfg);

    // ── 只读查询 ────────────────────────────────────────────────────────────
    int32_t n_layers() const { return n_layers_; }
    int32_t chunks_per_layer() const { return chunks_per_layer_; }
    int32_t slots_per_layer() const { return slots_per_layer_; }
    int32_t slots_per_chunk() const { return slots_per_chunk_; }
    int32_t resident_chunks() const { return resident_total_; }
    int32_t budget() const { return max_resident_; }
    int32_t grow_burst() const { return grow_burst_; }
    int64_t hot_age() const { return hot_age_; }
    // 每层常驻的 base chunk 数（自动推导或显式），以及由此得到的**每层 base 容量**
    // （slot 数）。base 容量必须 >= min(rows × top_k, n_expert)，否则该批宽不能走窗口。
    int32_t base_chunks() const { return base_chunks_; }
    int32_t base_slots() const { return base_slots_; }
    int64_t grow_floor_kb() const { return grow_floor_kb_; }
    int64_t memavail_kb() const { return memavail_kb_; }

    // slot 所在的 chunk（页表是连续段：chunk = slot / slots_per_chunk）。越界抛异常。
    int32_t chunk_of_slot(int32_t slot) const;
    // chunk 的第一个逻辑 slot。
    int32_t chunk_first_slot(int32_t chunk) const;
    int32_t chunk_slots(int32_t chunk) const; // 最后一个 chunk 可能比 slots_per_chunk 短

    bool resident(int32_t layer, int32_t chunk) const;
    cls  class_of(int32_t layer, int32_t chunk, int64_t age) const;

    // 每层常驻 / 缺失（absent = cold）chunk 数，**含** base chunk。越界抛异常。
    // 供 trace / 事件日志：resident + absent == chunks_per_layer()。
    int32_t resident_chunks_in_layer(int32_t layer) const;
    int32_t absent_chunks_in_layer(int32_t layer) const;
    // 该层待处理的容量不足信号数（诊断；apply_alloc 会消耗一次）。
    int32_t pending_shortage(int32_t layer) const;
    // 是否任一层还有 absent chunk（= 全窗是否还有空闲 chunk）。trace/诊断用。
    // 注意与 has_alloc_target() 的区别：有 absent 但 pending_shortage==0 的层**不是**
    // 分配目标，所以 has_absent_any()==true 不意味着 next() 会增长。
    bool has_absent_any() const;
    // 是否存在可分配目标：某层 pending_shortage > 0 **且**该层还有 absent chunk。
    // 这是 next() shortage 分支的精确守卫：false 时 next() 返回 none（既不 alloc，
    // 也不 free 腾位置——腾出来也没有目标可分配，只会白丢 slots_per_chunk 个专家）。
    bool has_alloc_target() const;

    // chunk 的完整状态快照（供 trace / 事件日志；只读）。
    struct chunk_info {
        bool    resident   = false;
        cls     class_     = cls::cold; // = class_of(layer, chunk, age)
        bool    base       = false;     // chunk < base_chunks_：永不可回收
        bool    protected_ = false;     // pin/selected lease 生效中
        int32_t live_slots = 0;         // 有效 slot 数；0 = 空 chunk（优先回收）
        int64_t last_age   = 0;         // 最近 touch/alloc 的年龄；0 = 从未
        int32_t first_slot = 0;         // 页表：该 chunk 的第一个逻辑 slot
        int32_t n_slots    = 0;         // 页表：该 chunk 的 slot 数
    };
    chunk_info info(int32_t layer, int32_t chunk, int64_t age) const;

    // ── 边界输入（decode 结束后 / alloc-free 之后调用）──────────────────────
    // 记录一次 slot 访问。chunk 必须已常驻；返回 false 表示 chunk 不在（调用方应
    // 走 note_shortage()，批内不做映射）。
    bool touch(int32_t layer, int32_t slot, int64_t age);
    // 该层已常驻的 slot 全部占满、发生了 slot 级淘汰：容量不足信号，待下一个
    // alloc action 处理。同一层多次 note 会累加（用于挑选最缺的层）；每次 note
    // 增加的量为 cfg.grow_burst（默认 1 = 旧行为），apply_alloc 每次消费 1。
    void note_shortage(int32_t layer);
    // pin / selected lease：protected 的 chunk 永不回收。
    void set_protected(int32_t layer, int32_t chunk, bool on);
    // runtime 在 slot 增删后同步该 chunk 的有效 slot 数（空 chunk 优先回收）。
    void set_live_slots(int32_t layer, int32_t chunk, int32_t n);
    // 压力/配置变化：收紧或放宽预算；下一次 next() 会先回收超出的部分。
    void set_budget(int32_t max_resident_chunks);
    void set_hot_age(int64_t hot_age);
    // 注入当前可用内存（KB）与富余门限（KB）。0 门限 = 关闭 headroom 判据。
    // INT64_MIN 表示"未知"：不施加门限（等价于关闭）。两者都只改参数，不立即动作。
    void set_memavail_kb(int64_t kb);
    void set_grow_floor_kb(int64_t kb);
    // 下一个 alloc 之后，可用内存是否仍 >= 门限。runtime 用 chunk 字节数当
    // `need_kb` 再做一次精确判断；pager 用 0 判断"当前是否富余"。
    bool memavail_allows(int64_t need_kb) const;
    // 是否有内存富余（门限关闭 / 内存未知 → false，即 headroom 不参与决策）。
    bool memavail_rich() const { return memavail_allows(0); }

    // ── 边界决策（不修改状态；apply_* 才提交）───────────────────────────────
    // 返回至多一个动作：
    //   1) 超预算 → free 一个最合适的 warm（空 chunk 优先 → 最老 → 层/组序）；
    //   2) 有 shortage 且预算未满 → alloc 一个最缺层里的下一个 absent chunk
    //      （shortage 最大者优先，并列取小层号；层内取最小 absent chunk）；
    //   3) 有 shortage 且**存在可分配目标**（某层 shortage>0 且该层有 absent）：
    //      预算未满 → alloc（reason=shortage）；预算已满 → free 一个（腾位置），
    //      下一次再 alloc；
    //   4) 有 shortage 但**没有可分配目标**（shortage 只落在已满层 / 全窗已满）→ none：
    //      腾位置也没有地方可分配，回收只会白丢 slots_per_chunk 个专家
    //      （review V12 / V12b；守卫为 has_alloc_target()，比 has_absent_any() 精确）；
    //   5) **headroom 增长**（P2，默认关闭）：没有 shortage 时，只要
    //      预算未满 + 内存富余（memavail_rich()）+ 还有 absent chunk，也 alloc 一个
    //      （reason=headroom）。层选择与 shortage 无关：优先**常驻最少**的层（并列取
    //      小层号），再取最小 absent chunk —— 这样增长是"把所有层一起抬起来"，而不是
    //      把某个热点层单独堆满；公平抬升同时让下一次 miss 落在**最空**的层上。
    //      它只是把"迟早要长"的容量提前长出来，不改变淘汰策略、不改批内行为；
    //   6) 否则 none。
    // 没有可回收候选（只剩 hot/protected/base，或只有同一 age 刚 alloc 的 chunk）时
    // 返回 none：宁可暂时超预算/不增长，也不破坏保护语义、不制造 alloc/free 抖动。
    // next() 是 const：未 apply 前重复调用结果完全一致（`why`/`memavail_kb` 也一样）。
    action next(int64_t age, const std::vector<int32_t> & skip_free_layers = {}) const;

    // ── 事务前置检查（runtime 可用它断言 action 合法）────────────────────────
    // 是否可回收：常驻、非 base、非 protected、class != hot，且**不是同一 age 刚分配**
    // （同一边界新分配的 chunk 不回收，防抖动）。越界返回 false。
    bool can_free(int32_t layer, int32_t chunk, int64_t age) const;
    // 是否可分配：chunk 非 base 且当前 absent。越界返回 false。
    bool can_alloc(int32_t layer, int32_t chunk) const;

    // 提交 alloc：该 chunk 变为常驻（warm），live_slots=0，清除该层一次 shortage。
    void apply_alloc(int32_t layer, int32_t chunk, int64_t age);
    // 提交 free：该 chunk 变为 absent（cold），live_slots=0，last_age=0。
    // 拒绝 base / absent / protected（逻辑错误 → std::invalid_argument）。
    void apply_free(int32_t layer, int32_t chunk);
    // strict 变体：额外拒绝按 hot_age 判定为 hot 的 chunk（runtime 把 age 一并
    // 传入时，可以防止用旧 age 回收了刚好被 touch 的 chunk），也拒绝同一 age 刚
    // apply_alloc 的 chunk（与 can_free()/next() 完全一致）。
    void apply_free(int32_t layer, int32_t chunk, int64_t age);

    // Optional per-layer eviction priority (higher value = evict first; empty = legacy
    // tie-break order). Used so MoE models with non-uniform expert entropy (e.g. Qwen4)
    // shed concentrated late layers before shrinking dispersed early/mid layers.
    void set_evict_priority(std::vector<int32_t> priority);
    const std::vector<int32_t> & evict_priority() const { return evict_priority_; }
    bool has_evict_priority() const { return evict_priority_.size() == (size_t) n_layers_; }

    // Configure pressure-only eviction floors and compute margins (throws on
    // invalid values without mutating existing configuration).
    void set_elastic_eviction_config(const elastic_eviction_config & cfg);
    const elastic_eviction_config & get_elastic_eviction_config() const { return elastic_eviction_cfg_; }
    int32_t effective_pressure_floor(int32_t layer) const;

    // ── Online miss-rate-driven asymmetric W_l rebalancing ────────────────────
    // Configure online rebalancing thresholds/cooldowns (throws on invalid values).
    void set_rebalance_config(const rebalance_config & rcfg);
    const rebalance_config & get_rebalance_config() const { return rebalance_cfg_; }
    bool online_rebalance_enabled() const { return rebalance_cfg_.enabled; }

    // Optional quant-group assignment per paging layer (empty = all layers share group 0).
    // Online rebalancing only migrates chunks between donor and receiver in the SAME group
    // (guaranteeing identical per-chunk byte size and pool backing compatibility).
    void set_layer_groups(std::vector<int32_t> groups);
    const std::vector<int32_t> & layer_groups() const { return layer_groups_; }
    int32_t layer_group(int32_t layer) const;

    // Record exact per-layer decode access & miss counts for EMA tracking.
    // Must be called on every decode step (including miss_count == 0) so saturated layers
    // decay their miss_ema cleanly.
    void note_layer_access(int32_t layer, int32_t accessed, int32_t missed);

    // Notify pager that a free returned with reason::rebalance_free succeeded on donor_layer.
    // Arms the paired rebalance_alloc on the same quant group and starts donor cooldown.
    void note_rebalance_free(int32_t donor_layer, int64_t age);

    // Convenience overload: applies strict free and arms rebalance_alloc if why == rebalance_free.
    void apply_free(int32_t layer, int32_t chunk, int64_t age, reason why);

    // True if a rebalance_alloc is pending completion OR a valid donor->receiver pair passes
    // warmup, hysteresis, cooldown, floor, and quant-group gates at `age`.
    bool has_rebalance_candidate(int64_t age, const std::vector<int32_t> & skip_free_layers = {}) const;
    bool rebalance_pending() const { return rebalance_pending_active_; }
    int32_t effective_rebalance_floor() const;

    // Per-layer online telemetry queries (for diagnostics & unit tests).
    double  layer_miss_ema(int32_t layer) const;
    double  layer_access_ema(int32_t layer) const;
    double  layer_hit_rate(int32_t layer) const;
    int64_t layer_obs_steps(int32_t layer) const;

    // ── 诊断 ────────────────────────────────────────────────────────────────
    struct stats {
        uint64_t allocs = 0;               // apply_alloc 次数
        uint64_t frees = 0;                // apply_free 次数
        // 预算已满时仍被 apply 的 alloc 次数。正常路径应恒为 0：预算满时 next()
        // 先给 free 腾位置，runtime 只有在 resident < budget 时才应 apply_alloc。
        // 非 0 = runtime 违约（诊断用，不改变 apply_alloc 的接受行为）。
        uint64_t alloc_rejected_budget = 0;
        // 高于预算时执行的回收次数（压力路径：set_budget 收紧后逐个 free）。
        uint64_t frees_while_over_budget = 0;
        // Online miss-rate-driven rebalance statistics.
        uint64_t rebalance_moves = 0;
    };
    const stats & counters() const { return stats_; }

private:
    struct chunk_state {
        bool     resident  = false;
        bool     protected_ = false;
        int32_t  live_slots = 0;
        int64_t  last_age  = 0;  // 最近一次 touch/alloc 的年龄（0 = 从未 touch）
        int64_t  alloc_age = -1; // 最近一次 apply_alloc 的年龄（-1 = base / 从未 alloc）
    };

    size_t index(int32_t layer, int32_t chunk) const;
    bool valid_layer(int32_t layer) const;
    bool valid_chunk(int32_t chunk) const;
    bool over_budget() const;
    int32_t auto_pressure_floor() const;
    int32_t configured_pressure_floor(int32_t layer) const;
    bool pressure_floors_fit_budget() const;
    // 选一个可回收的 warm chunk；返回 false 表示没有候选。
    // `pressure == true` 仅用于 over_budget() 压力收缩路径。
    bool pick_free(int64_t age, int32_t & layer, int32_t & chunk,
                   const std::vector<int32_t> & skip_layers = {},
                   bool pressure = false) const;
    // 选一个需要增长且还有 absent chunk 的层；返回 false 表示没有候选。
    // `by_shortage`：优先 shortage 最大者（false 时优先常驻最少者）。并列取小层号。
    bool pick_alloc(int32_t & layer, int32_t & chunk, bool by_shortage) const;
    // 该层是否还有 absent chunk。
    bool has_absent(int32_t layer) const;
    bool layer_in_cooldown(int32_t layer) const;
    int32_t pick_donor_chunk(int32_t donor_layer, int64_t age) const;
    bool pick_rebalance_pair(int64_t age, const std::vector<int32_t> & skip_free_layers,
                             int32_t & out_receiver, int32_t & out_donor,
                             int32_t & out_donor_chunk) const;
    bool pick_rebalance_alloc(int32_t & out_layer, int32_t & out_chunk) const;
    // 每层 base 的硬需求（slot）：min(rows*top_k, n_expert) + prefetch_slots，
    // rows 按 >= 1 计（单行也是 top_k 个 slot）。构造器用它校验 base 容量。
    static int64_t required_base_slots(const config & cfg);
    // base_chunks_ 的自动推导：ceil(required_base_slots() / slots_per_chunk)，
    // 且不超过 chunks_per_layer()-1（不允许把整窗都锁成 base）。
    static int32_t base_chunks_for(const config & cfg, int32_t chunks_per_layer);

    int32_t n_layers_ = 0;
    int32_t slots_per_layer_ = 0;
    int32_t slots_per_chunk_ = 0;
    int32_t chunks_per_layer_ = 0;
    int32_t max_resident_ = 0;
    int64_t hot_age_ = 0;
    int32_t base_chunks_ = 1;
    int32_t base_slots_ = 0;
    int32_t grow_burst_ = 1;
    int32_t resident_total_ = 0;
    int64_t grow_floor_kb_ = 0;
    int64_t memavail_kb_ = INT64_MIN;
    // headroom 增长用的水位（grow_high_kb == 0 = 关闭）。
    // runtime 用 LLAMA_MOE_CHUNK_GROW_FLOOR_MB 设置 grow_high_kb。
    watermarks headroom_wm_;

    std::vector<chunk_state> chunks_;   // [layer * chunks_per_layer_ + chunk]
    std::vector<int32_t>     shortage_; // 每层待处理的容量不足信号计数
    std::vector<int32_t>     evict_priority_; // 可选：每层回收优先级（越大越先回收）
    elastic_eviction_config  elastic_eviction_cfg_;
    std::vector<int32_t>     layer_groups_;   // optional quant-group id per layer (empty = all 0)
    rebalance_config         rebalance_cfg_;
    std::vector<double>      miss_ema_;            // per-layer EMA of misses per decode step
    std::vector<double>      access_ema_;          // per-layer EMA of unique accesses per step
    std::vector<double>      lower_miss_mem_;      // remembered miss_ema before last growth (anti-oscillation)
    std::vector<int32_t>     lower_chunks_mem_;    // resident chunk count associated with lower_miss_mem_ (-1 = none)
    std::vector<int64_t>     obs_steps_;           // per-layer decode observations recorded
    std::vector<int64_t>     last_rebalance_step_; // per-layer obs_step of last donate/receive (-1 = never)
    int64_t                  global_obs_step_ = 0;
    int64_t                  last_global_rebalance_step_ = -1;
    int64_t                  last_global_rebalance_age_  = -1;
    bool                     rebalance_pending_active_   = false;
    int32_t                  rebalance_pending_donor_    = -1;
    int32_t                  rebalance_pending_group_    = -1;
    stats stats_;
};

} // namespace llama_moe
