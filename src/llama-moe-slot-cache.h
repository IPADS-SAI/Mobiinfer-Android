// S0.1：A/B 共用的 per-slot 缓存 facade（host-testable，不依赖 HTP / llama runtime）。
//
// 定位（设计见 exps/elastic-window-20261116/S0-RUNTIME-API.md §4/§5）：
//   - slot_table（src/llama-moe-slot-state.*）是**内容状态**的唯一真相：
//     5 态、content_epoch、refs/io_refs、family 就绪、backing 绑定；
//   - 本类把「物理 slab 生命周期 + 段级操作」编排在 slot_table 上，并把
//     A（间接地址表）/ B（固定 VA）的差异收敛到一个 callback 接口 adapter_ops；
//   - 本类不认识 HTP、不持有 graph/窗口几何、不分配真实内存。
//
// 合同（owner 线程串行调用；本类不做内部同步，与 runtime 的 decode 安全点一致）：
//
//   1. graph_generation() 恒为 0：本类不掌握任何图/窗口几何。acquire/grow/release
//      只改物理 slab 与 slot 状态，**绝不**改窗口宽度/geometry（S0-RUNTIME-API §6）。
//      adapter 的 binding_generation() 由 adapter 自己维护（A：attach/detach 递增；
//      B：不动），本类只透传。
//
//   2. refs 的唯一真相是 slot_table（Lead 决策 2026-11-17）：本类不缓存 ref 计数，
//      refs_for_slab()/io_refs_for_slab() 每次从 slot_table 派生；交给
//      adapter.release() 的 refs/io_refs 也是派生值，必须为 0 才会调用释放。
//      物理侧（slab_owner/backend）只能断言/派生，不能独立加计数。
//      S0 S3：ref 必须用 token 释放（ref_token 携带 table/epoch），整数 slot 的
//      release 已被移除 —— 迟到的 release 不能偷走下一代槽的引用。本类的
//      add_ref/release_ref/add_io_ref/release_io_ref 直接返回/接受 ref_token；
//      load() 自己持有的那个 io_ref token 按 slot 保存在 load_io_ 里。
//
//   3. release 不整请求拒绝、不夹 geometry（Lead 决策 2026-11-17）：
//      release_bytes(target) 从最冷的 slab 开始释放，只放到 min_working_set 为止；
//      返回实际释放字节 + shortfall + below_min_working_set，几何保持不变，
//      调用方在 evict / backing 可用后重试。target_bytes == 0 表示“只释放一个最冷 slab”。
//
//   4. 失败事务（与 llama_moe_slab_owner 的两阶段语义一致）：
//      - acquire/grow：先物理准备 → 再 bind_backing → 再 attach；任一步失败都回滚
//        刚建的物理块（adapter.release），旧 slab / 旧绑定 / 统计不变；
//      - release（S0 S2 两阶段 + R1 释放窗口）：can_release_backing(id) dry-run →
//        begin_release_backing(id) 进入 release window（该 backing 被冻结：默认
//        begin_load 跳过它、preferred 指向它也拒绝、begin_evict/unbind 拒绝，
//        防止 adapter 物理释放期间又有 demand load 把它填回）→ adapter 物理
//        unmap/free（失败 → cancel_release_backing(id) 回到 none，可重试）→
//        confirm_physical_release(id)（physical_done）→ commit_release_backing(id)。
//        commit 若仍失败（异常路径）用 force_commit_release_backing(id) 兜底并计数。
//
//   5. epoch/ABA 由 slot_table 保证；load() 额外持有一个 io_ref 表示“I/O 在飞”，
//      family 全部就绪（READY）或 load_failed() 时释放。因此 LOADING 槽不会被
//      evict/release，旧 token 的 complete_family 会被 slot_table 计入
//      stale_completions 并拒绝。
//
//   6. 容量允许空洞：acquire 的范围只需当前 UNBACKED，不要求连续；有效容量 =
//      slot_table.capacity()（非 UNBACKED 的个数），valid_bitmap() 给出位图。
#pragma once

#include "llama-moe-slot-state.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace llama_moe {

/// A = 间接地址表（M0–M2），B = 固定 VA 稀疏 backing（M3）。
enum class slab_backend_kind : uint8_t {
    none = 0,
    indirect_table = 1,
    fixed_va = 2,
};

/// adapter 返回的物理 slab 句柄；0 = 无效。句柄只在 attach/释放周期内有效。
struct slab_handle {
    uint64_t id = 0;
    bool valid() const { return id != 0; }

    friend bool operator==(const slab_handle & a, const slab_handle & b) { return a.id == b.id; }
    friend bool operator!=(const slab_handle & a, const slab_handle & b) { return a.id != b.id; }
};

/// 一次物理准备（acquire/grow 共用）。first_slot 供 B 计算固定 VA（A 忽略）。
struct slab_backing_req {
    int32_t capacity_slots = 0;
    size_t  bytes = 0;
    int64_t tag = 0;
    int32_t first_slot = 0;
};

/// 物理释放请求。refs/io_refs 是**从 slot_table 派生**的值，adapter 应断言为 0；
/// adapter 不得自行维护/自增引用计数。
struct slab_release_req {
    slab_handle handle;
    int32_t capacity_slots = 0;
    size_t  bytes = 0;
    int64_t tag = 0;
    int32_t first_slot = 0;
    uint32_t refs = 0;
    uint32_t io_refs = 0;
};

struct adapter_stats {
    uint64_t acquires = 0;
    uint64_t acquires_failed = 0;
    uint64_t grows = 0;
    uint64_t grows_failed = 0;
    uint64_t releases = 0;
    uint64_t releases_failed = 0;
    uint64_t attaches = 0;
    uint64_t detaches = 0;
    uint64_t binding_generation = 0;
    uint64_t mapping_epoch = 0;
    uint64_t reserve_calls = 0;
    uint64_t live_slabs = 0;
    size_t   live_bytes = 0;
};

/// A/B 适配器回调。全部在 owner 线程串行调用；必须短、不阻塞、不抛异常。
/// 失败返回 false（或 acquire/grow 把 out 留空）；异常按失败处理（由调用方兜底）。
struct adapter_ops {
    slab_backend_kind kind = slab_backend_kind::none;
    /// true 仅用于 B：物理增删不改变 slot 的 graph 可见地址（attach/detach 可为空操作）。
    bool stable_addresses = false;
    void * self = nullptr;

    bool (*acquire)(void * self, const slab_backing_req & req, slab_handle & out) = nullptr;
    bool (*grow)(void * self, slab_handle parent, const slab_backing_req & req,
                 slab_handle & out) = nullptr;
    bool (*release)(void * self, const slab_release_req & req) = nullptr;
    bool (*attach)(void * self, slab_handle slab, int32_t first_slot, int32_t count) = nullptr;
    void (*detach)(void * self, slab_handle slab) = nullptr;
    uint64_t (*binding_generation)(void * self) = nullptr;
    void (*stats)(void * self, adapter_stats * out) = nullptr;
};

struct slot_cache_config {
    slab_backend_kind backend = slab_backend_kind::none;
    /// 逻辑 slot 上界（layer init 冻结）。有效容量可以因空洞更小。
    int32_t capacity_slots = 0;
    int32_t n_slabs_max = 2;
    uint8_t required_families = (uint8_t) FAM_ALL;
    /// 释放下限：释放后 capacity 不得低于它；0 = 不设下限。
    int32_t min_working_set = 0;
};

struct slot_cache_release_opts {
    /// 释放前先把该 slab 上的 READY 槽 evict 掉（只对 refs/io_refs==0 的槽生效）。
    bool evict_cold_first = true;
    /// shutdown/测试用：忽略 min_working_set（生产路径不要打开）。
    bool ignore_min_working_set = false;
};

struct release_result {
    size_t   requested_bytes = 0;
    size_t   released_bytes = 0;
    size_t   shortfall_bytes = 0;
    int32_t  released_slabs = 0;
    int32_t  evicted_slots = 0;
    int32_t  skipped_busy_slabs = 0;      // 有 refs/在飞 I/O/LOADING，无法释放
    int32_t  release_failures = 0;        // adapter.release 返回 false
    bool     below_min_working_set = false; // 因下限而提前停止
    bool     rejected = false;            // 一块都没释放
};

struct slab_snapshot {
    slab_handle handle;
    int64_t  tag = 0;
    int32_t  first_slot = 0;
    int32_t  count = 0;
    size_t   bytes = 0;
    bool     attached = false;
    // 派生自 slot_table（不是本类缓存的计数）
    uint32_t refs = 0;
    uint32_t io_refs = 0;
    int32_t  ready_slots = 0;
    int32_t  loading_slots = 0;
    int32_t  empty_slots = 0;
};

struct cache_stats {
    uint64_t acquires = 0;
    uint64_t acquires_failed = 0;
    uint64_t acquire_rollbacks = 0;
    uint64_t grows = 0;
    uint64_t grows_failed = 0;
    uint64_t grow_rollbacks = 0;
    uint64_t releases = 0;
    uint64_t release_failed = 0;
    uint64_t below_min_refusals = 0;
    uint64_t attaches = 0;
    uint64_t detaches = 0;
    uint64_t loads = 0;
    uint64_t loads_ready = 0;
    uint64_t loads_failed = 0;
    uint64_t evictions = 0;
    uint64_t released_bytes = 0;
    uint64_t shortfall_bytes = 0;
    uint64_t max_slabs_refusals = 0;
    uint64_t release_state_mismatch = 0;
    uint64_t shutdown_leaks = 0;
};

class slot_cache {
public:
    slot_cache();
    ~slot_cache();

    slot_cache(const slot_cache &) = delete;
    slot_cache & operator=(const slot_cache &) = delete;

    /// 校验 config/adapter 组合后初始化。失败时对象保持未初始化（不发布任何状态）。
    /// 要求：backend != none、capacity_slots > 0、n_slabs_max >= 1、
    /// 0 <= min_working_set <= capacity_slots、adapter.kind == backend、
    /// fixed_va ⇒ stable_addresses 且 indirect_table ⇒ !stable_addresses、
    /// acquire/release/attach/detach 回调非空。
    bool init(const slot_cache_config & cfg, const adapter_ops & ops);
    void shutdown();
    bool initialized() const { return initialized_; }
    const slot_cache_config & config() const { return cfg_; }

    // ── 物理 slab ───────────────────────────────────────────────────────────
    /// 在 [first_slot, first_slot+count) 上新建一块物理 slab 并发布。
    /// 该范围必须当前 UNBACKED；slab 数不得超过 n_slabs_max。
    bool acquire(int32_t first_slot, int32_t count, size_t bytes, int64_t tag = -1);
    /// 在 parent 所在层再加一块（parent 不动），语义同 acquire。
    bool grow(slab_handle parent, int32_t first_slot, int32_t count, size_t bytes, int64_t tag = -1);
    /// 显式挂/摘计算可见性：A 的 attach 会递增 binding_generation，B 是空操作。
    bool attach(slab_handle slab);
    bool detach(slab_handle slab);
    /// S0 S4：释放窗口内把这个 slab 的 EMPTY 槽排除在默认选槽之外，避免 demand
    /// load 立刻把刚腾出的槽填回、导致 release 饥饿。显式 preferred 会覆盖它。
    bool quarantine(slab_handle slab);
    bool unquarantine(slab_handle slab);
    bool is_quarantined(slab_handle slab) const;
    /// 释放单块（respect min_working_set；可先 evict 冷槽）。物理失败时状态不变，可重试。
    /// 走 R1 释放窗口（begin/cancel|confirm/commit），物理释放期间该 backing 被冻结。
    bool release_slab(slab_handle slab, const slot_cache_release_opts & opts = slot_cache_release_opts());
    /// 从最冷的 slab 开始释放，直到 target_bytes 或 min_working_set。
    /// target_bytes == 0 ⇒ 只释放一个最冷 slab。返回实际释放字节 + shortfall。
    release_result release_bytes(size_t target_bytes,
                                 const slot_cache_release_opts & opts = slot_cache_release_opts());
    /// 释放全部（忽略 min；仍跳过 refs>0 的 slab 并计入 shutdown_leaks）。
    bool release_all();

    // ── 内容 ───────────────────────────────────────────────────────────────
    /// begin_load + 持一个 io_ref（I/O 在飞）。无空间/重复 expert 时返回无效 token。
    /// preferred 有效时优先在该 slab 内选槽（即使它被 quarantine，S0 S4）。
    load_token load(int64_t expert, slab_handle preferred = slab_handle{});
    /// family 完成；全部 required family 就绪时进入 READY 并释放 load() 的 io_ref。
    bool family_ready(load_token token, uint8_t family);
    /// I/O 失败/取消：释放 load() 持有的 io_ref 并 abort_load（槽回 EMPTY，保留
    /// backing 绑定）。after_drain 用于 owner 已确认无在飞 I/O、强制回收泄漏 io_ref
    /// 的恢复路径（S0 S7）。
    bool load_failed(load_token token, abort_mode mode = abort_mode::normal);
    bool touch(int32_t slot, uint64_t now);
    /// READY（或 EMPTY）且 refs/io_refs==0 才成功；EMPTY 槽转一圈后仍保留绑定。
    bool evict(int32_t slot);
    /// 按冷序 evict 至多 budget 个，返回实际 evict 数。
    int32_t evict_cold(size_t budget);
    int32_t find_ready(int64_t expert) const;

    // ── refs（唯一真相 = slot_table；本类只转发 token/派生计数）────────────
    /// 返回 ref_token（非 READY/越界 → 无效 token）；释放必须用同一个 token，
    /// 这样迟到的 release 不能偷走下一代槽的引用（S0 S3）。
    ref_token add_ref(int32_t slot, uint64_t now = 0);
    bool release_ref(ref_token token);
    /// 只允许 LOADING/READY（EVICTING 拒绝，S0 S5）。
    ref_token add_io_ref(int32_t slot);
    bool release_io_ref(ref_token token);

    // ── 视图 ───────────────────────────────────────────────────────────────
    int32_t capacity() const;      // 有效容量 = 非 UNBACKED 的 slot 数
    /// S0 S6：EMPTY+LOADING+READY（排除卡住的 EVICTING）；正常应与 capacity 相等。
    int32_t usable_slots() const;
    int32_t stuck_evicting() const;
    /// 默认 begin_load 可用的 EMPTY 槽数（排除 quarantine 与 release-window backing）。
    int32_t allocatable_slots() const;
    /// 该 slab 的 R1 释放窗口状态（none / release_in_progress / physical_done）；
    /// 未知句柄返回 none。
    backing_release_state release_state(slab_handle slab) const;
    int32_t n_slots() const;
    int32_t free_slots() const;
    std::vector<uint64_t> valid_bitmap() const;   // 每 bit 一个 slot（LSB = slot 0）
    int32_t valid_count() const { return capacity(); }

    int32_t n_slabs() const { return (int32_t) slabs_.size(); }
    bool slab_info(slab_handle slab, slab_snapshot * out) const;
    std::vector<slab_snapshot> slabs() const;

    uint32_t refs_for_slab(slab_handle slab) const;      // 从 slot_table 派生
    uint32_t io_refs_for_slab(slab_handle slab) const;   // 从 slot_table 派生

    const slot_table & table() const { return table_; }
    slot_stats table_stats() const { return table_.stats(); }
    cache_stats stats() const { return stats_; }

    /// 恒为 0：本类不掌握图/窗口几何，任何物理操作都不改变它（S0-RUNTIME-API §6）。
    uint64_t graph_generation() const { return 0; }
    /// 透传 adapter 的 binding_generation（A 的 attach/detach 会递增，B 不动）。
    uint64_t binding_generation() const;
    adapter_stats adapter_stats_snapshot() const;

private:
    struct slab_record {
        slab_handle handle;
        uint64_t    backing_id = 0;
        int64_t     tag = 0;
        int32_t     first_slot = 0;
        int32_t     count = 0;
        size_t      bytes = 0;
        bool        attached = false;
        uint64_t    seq = 0;
    };

    slab_record *       find_record(slab_handle slab);
    const slab_record * find_record(slab_handle slab) const;
    int32_t             find_record_index(slab_handle slab) const;

    bool range_is_unbacked(int32_t first_slot, int32_t count) const;
    uint32_t derived_refs(const slab_record & rec, bool io) const;
    bool slab_is_releasable(const slab_record & rec) const;
    bool evict_slab_slots(const slab_record & rec, int32_t * evicted);
    bool release_one(int32_t record_index, bool respect_min, size_t * released_bytes);
    std::vector<slab_handle> cold_order() const;
    uint64_t slab_coldness(const slab_record & rec) const;

    slot_cache_config cfg_;
    adapter_ops       ops_;
    slot_table        table_;
    std::vector<slab_record> slabs_;
    std::vector<ref_token>   load_io_;    // 每 slot：load() 持有的 io_ref token（无效=未持）
    cache_stats               stats_;
    uint64_t                  clock_ = 0; // load/touch 的单调时间
    uint64_t                  slab_seq_ = 0;
    uint64_t                  backing_seq_ = 0;
    bool                      initialized_ = false;
};

} // namespace llama_moe
