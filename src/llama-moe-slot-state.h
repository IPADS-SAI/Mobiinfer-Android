// S0：A/B 共用的 per-slot 专家缓存状态机（host-testable，不绑定 HTP）。
//
// 目的：把“slot 是缓存位置，不是永久属于某个 expert”落成统一协议：
//   UNBACKED -> EMPTY -> LOADING -> READY -> EVICTING -> EMPTY
// 有效容量 = 处于 EMPTY/LOADING/READY/EVICTING 的 slot 数，不是最大下标；
// 允许有效位图出现空洞，因此不能再用连续 active_width 表示容量。
//
// A（间接地址表）和 B（固定 VA 稀疏 backing）共用本状态机：
//   - backing_id/offset 表示 slot 位于哪个 backing 的哪个偏移（A: 地址表项；
//     B: 固定 VA allocation），本文件不关心 backing 是普通分配还是 HAP 固定 VA；
//   - EMPTY 槽**仍绑定 backing**：backing_id/backing_offset 在
//     EMPTY -> LOADING -> READY -> EVICTING -> EMPTY 全生命周期保留，只有
//     unbind_backing()/commit_release_backing() 才会清零。否则 evict 后重新装入
//     时调用方会拿不到地址。
//
// 释放顺序（S2/R1，契约 S0-RUNTIME-API §4.1）：
//   ① can_release_backing(id)        dry-run 只读前置检查（不改状态）
//   ①' begin_release_backing(id)     进入 release window：冻结该 backing，禁止任何
//      begin_load（默认选槽跳过，preferred 指向它直接拒绝）与 begin_evict/unbind
//   ② adapter 执行物理 unmap/free；失败 -> cancel_release_backing() 回到 none 可重试
//   ②' confirm_physical_release(id)  adapter 报告物理成功后进入 physical_done
//   ③ commit_release_backing(id)     仅 physical_done 可提交；force+assert 清零槽、
//      删 backing。commit 在 release_in_progress/none/未知时返回 false 且状态显式
//      保留（release_commit_refused++），绝不会静默绑定到已释放 backing。
//      legacy 单阶段 direct commit（state==none）已停用：必须显式 open window。
//      force_commit_release_backing() 仅 physical_done 可用，用于 commit 异常恢复；
//      本文件不碰 VA。
//
// 其他约定：
//   - init()/can_init()：要求 **backings_.empty()** 且无 READY/LOADING/EVICTING/
//     refs/io_refs；否则返回 false 且不改任何状态（R2）。调用方必须先
//     commit/unbind 全部 backing 再 init，避免 init 忘记已绑定物理块。
//     init 成功清空 slot/backing/quarantine，但**保留 slot_stats_**（R8）；
//     content_epoch 保持单调，table_id 不变（旧 load_token 仍被拒）。
//   - bind_backing 拒绝 backing_id==0（0 是 UNBACKED 哨兵，R7）。
//   - complete_family() 的 family 必须是非零 FAM_ALL 子集；全部 required family
//     完成前状态停在 LOADING，find_ready() 返回 -1（family 原子就绪）。
//     已 READY 的 token 再次 complete 返回 false，但不计入 stale_completions；
//     只有 epoch/state 已不匹配（evict 后复用、release 后 UNBACKED、重初始化）
//     才计入 stale_completions。duplicate family 位计数保证可观测。
//   - load_token 携带 (table_id, slot, expert, content_epoch)：跨表/错 expert 的
//     token 被拒绝并记 token_mismatch；epoch 过期记 stale_completions（S9）。
//   - refs 只在 READY 时加且返回 ref_token；io_refs 只在 LOADING/READY 加
//     （EVICTING 拒绝，S5）。release_ref/release_io_ref 必须带 token：table/epoch
//     不匹配记 ref_stale 并返回 false，不能偷走下一代槽的引用（S3）。
//   - begin_evict() 要求 refs==io_refs==0；也接受 EMPTY（free_slots 减一，
//     finish_evict 恢复）。release_in_progress/physical_done 的 backing 冻结，
//     begin_evict/unbind 拒绝。粘住的 EVICTING 不计入 usable_slots()（S6），
//     stuck_evicting() 报告其数量。allocatable_slots() 进一步排除 quarantine 与
//     release window 的 EMPTY 槽（R4）。
//   - 同一 expert 最多一个 LOADING/READY slot；begin_load 拒绝重复。
//   - abort_load(normal) 要求 refs/io_refs 已归零；abort_load(after_drain) 由
//     owner 在确认 drain 后强制回收泄漏 io_ref 的 LOADING 槽（S7），并计入
//     forced_aborts；loading_with_io_refs() 用于泄漏诊断。
//   - begin_load 支持 preferred backing 与 quarantine_backing()：默认选槽跳过
//     quarantine 和 release-window backing，避免 demand load 立刻填回、release
//     饥饿（S4/R1）；preferred 指向 quarantine backing 仍允许，指向 release window
//     backing 返回无效 token（不做 fallback），保证释放语义不被 preferred 绕过。
//   - abort_load 对已失效 token 计入 abort_stale（R5）。
//   - add_ref() 会刷新 last_use（S10）；touch() 是显式 LRU 更新；now==0 时
//     add_ref/touch 都用单调 +1 刷新（R6），不会把热槽写成 0（最冷）。
//   - validate() 是 host-only 全量不变式检查器；每个操作后应为空字符串（T9）。
//
// 锁：本类不做内部同步；runtime 必须在 owner 线程串行调用（与现有 slot
// runtime 的 decode 安全点一致）。io_refs/refs 的保护语义见方法注释。
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace llama_moe {

enum class slot_state : uint8_t {
    UNBACKED = 0,
    EMPTY,
    LOADING,
    READY,
    EVICTING,
};

enum slot_family : uint8_t {
    FAM_GATE = 1u << 0,
    FAM_UP   = 1u << 1,
    FAM_DOWN = 1u << 2,
    FAM_ALL  = FAM_GATE | FAM_UP | FAM_DOWN,
};

enum class abort_mode : uint8_t {
    normal = 0,     // refs/io_refs 必须已归零
    after_drain,    // owner 已确认无在飞 I/O；强制回收泄漏的 io_ref
};

/// R1：per-backing 物理释放窗口。none -> release_in_progress -> physical_done
/// -> (commit) backing 删除；release_in_progress 可 cancel 回 none。
enum class backing_release_state : uint8_t {
    none = 0,
    release_in_progress,
    physical_done,
};

// Layer zero preserves the local expert IDs used by per-layer tables.
constexpr int64_t layer_expert_key(int32_t layer, int32_t expert) {
    return layer < 0 || expert < 0 ? -1 : (int64_t(layer) << 32) | uint32_t(expert);
}

struct slot_info {
    int64_t    expert = -1;
    slot_state state  = slot_state::UNBACKED;
    uint64_t   backing_id = 0;
    uint32_t   backing_offset = 0;
    uint64_t   content_epoch = 0;   // 每次重新 LOADING/EVICTING 递增
    uint32_t   refs = 0;            // 计算使用者；>0 禁止 evict/release
    uint32_t   io_refs = 0;         // 异步 I/O 使用者；>0 禁止 evict
    uint8_t    families = 0;        // 已完成的 family 位
    uint64_t   last_use = 0;        // begin_load / add_ref / touch 更新
};

struct load_token {
    int32_t  slot = -1;
    uint64_t epoch = 0;
    int64_t  expert = -1;   // S9：身份校验
    uint64_t table = 0;     // S9：发出 token 的 slot_table
    bool valid() const { return slot >= 0; }
    explicit operator bool() const { return valid(); }
};

struct ref_token {
    int32_t  slot = -1;
    uint64_t epoch = 0;
    uint64_t table = 0;
    bool valid() const { return slot >= 0; }
    explicit operator bool() const { return valid(); }
};

struct slot_stats {
    uint64_t loads = 0;
    uint64_t loads_ready = 0;
    uint64_t evictions = 0;
    uint64_t evictions_done = 0;
    uint64_t stale_completions = 0;
    uint64_t loads_aborted = 0;
    uint64_t forced_aborts = 0;          // abort_mode::after_drain
    uint64_t abort_blocked_io = 0;       // normal abort refused by io_refs
    uint64_t ref_stale = 0;              // release_ref/release_io_ref epoch/table mismatch
    uint64_t ref_underflow = 0;          // release with refs/io_refs == 0
    uint64_t token_mismatch = 0;         // wrong table/expert in load_token/ref_token
    uint64_t abort_stale = 0;            // abort_load token no longer LOADING/current epoch
    uint64_t duplicate_family_completions = 0;
    uint64_t release_refused = 0;          // begin_release precondition failed
    uint64_t release_commit_refused = 0;   // commit while not physical_done / unknown
    uint64_t release_forced = 0;           // force_commit or physical_done anomaly clear
    uint64_t release_begin_refused = 0;    // begin_release on an already-open window
    uint64_t release_cancel_refused = 0;   // cancel not in release_in_progress
    uint64_t release_confirm_refused = 0;  // confirm not in release_in_progress (incl. second confirm)
    uint64_t release_force_refused = 0;    // force not from physical_done
    uint64_t backing_released = 0;
};

class slot_table {
public:
    static constexpr uint64_t no_preferred_backing = ~uint64_t(0);

    /// S1/R2：只有 backings_ 为空、每个 slot 都是 UNBACKED/EMPTY 且
    /// refs==io_refs==0 时才允许 init() 重初始化；否则 init() 返回 false 且
    /// 不做任何修改。
    bool can_init() const;
    /// 清空 slot/backing/quarantine 并分配 table_id（首次 init 时）。stats 保留
    /// （R8）。调用前必须 commit/unbind 全部 backing（R2）。成功返回 true。
    /// required_families: 非零 FAM_ALL 子集（0 视为 FAM_ALL）。
    bool init(int32_t n_slots, uint8_t required_families = FAM_ALL);

    /// 把一个 backing 的 K 个连续 slot 绑定到 [first, first+K)。
    /// 这些 slot 必须当前 UNBACKED；backing_id != 0 且不能已存在（R7）。
    bool bind_backing(uint64_t backing_id, int32_t first, int32_t count);
    /// 已 EMPTY/UNBACKED 且 backing 不在 release window 才允许，纯状态解绑。
    bool unbind_backing(uint64_t backing_id);

    /// S2 阶段①：dry-run，只读。true = 当前槽状态允许释放（全 EMPTY/UNBACKED
    /// 且 refs/io_refs==0）；不修改状态与统计。
    bool can_release_backing(uint64_t backing_id) const;
    /// R1：进入 release window（该 backing 冻结，禁止 refill/evict/unbind）。
    /// 要求 backing 存在、release_state==none 且 can_release 成立。
    bool begin_release_backing(uint64_t backing_id);
    /// R1：adapter 报告物理 unmap/free 成功；release_in_progress -> physical_done。
    /// 仅 release_in_progress 有效；第二次 confirm 返回 false +
    /// release_confirm_refused（不再 idempotent）。
    bool confirm_physical_release(uint64_t backing_id);
    /// R1：物理释放失败 -> 取消窗口，回 none（状态仍可重新装载/重试）。
    /// 仅 release_in_progress 可取消；physical_done 不能取消（物理已释放）。
    /// 非法状态返回 false + release_cancel_refused。cancel **不清 quarantine**：
    /// 若调用方用 quarantine 停预读，取消后需显式 unquarantine_backing()。
    bool cancel_release_backing(uint64_t backing_id);
    /// S2/R1 阶段③：仅 physical_done 可提交（force+assert 清零槽/删 backing）。
    /// release_in_progress/none/未知一律返回 false + release_commit_refused；
    /// legacy direct commit（先 can/物理、后直接 commit）已停用。
    bool commit_release_backing(uint64_t backing_id);
    /// R1 恢复路径：**仅 physical_done**（物理已确认）可用；强制清零槽/删 backing，
    /// release_forced++。release_in_progress/none/未知返回 false +
    /// release_force_refused（debug 下调用方应断言 physical_done）。调用方必须确认
    /// 物理释放已发生，否则会丢失 backing 元数据。
    bool force_commit_release_backing(uint64_t backing_id);
    /// R1 查询：未知 backing 返回 none（与已提交后不可区分）。
    backing_release_state release_state(uint64_t backing_id) const;

    /// S4：释放窗口内把该 backing 的 EMPTY 槽排除在默认选槽之外。
    /// preferred_backing 显式指定时优先在该 backing 内选槽（即使它被 quarantine）。
    bool quarantine_backing(uint64_t backing_id);
    bool unquarantine_backing(uint64_t backing_id);
    bool is_quarantined(uint64_t backing_id) const;

    /// 选一个 EMPTY slot 开始加载指定 expert。没有空间、expert<0 或同一 expert
    /// 已有 LOADING/READY slot 时返回无效 token（重复装载会破坏 expert_to_slot）。
    /// preferred_backing != no_preferred_backing 时优先该 backing：
    ///   - release-window backing：直接返回无效 token，不回退；
    ///   - quarantine backing：显式 preferred 仍允许；
    ///   - unknown / 已 release 的 id：视作无偏好，回退到默认非 quarantine/
    ///     非 release-window 选槽。
    load_token begin_load(int64_t expert, uint64_t now = 0,
                          uint64_t preferred_backing = no_preferred_backing);

    /// 标记某个 family 完成；全部完成后 READY。token 必须仍属于同一
    /// table/slot/expert/epoch，否则返回 false 并计入对应计数器。
    bool complete_family(load_token token, uint8_t family);
    bool complete_load(load_token token, uint8_t families = FAM_ALL);

    /// 放弃一次未完成的 LOADING。normal 要求 refs/io_refs 已归零；after_drain
    /// 由 owner 在确认无在飞 I/O 后强制回收泄漏的 io_ref。成功后 slot 回到
    /// EMPTY、保留 backing_id/offset、恢复 free slot；stats.loads_aborted++，
    /// after_drain 另计 forced_aborts。失败时状态不变。
    bool abort_load(load_token token, abort_mode mode = abort_mode::normal);

    /// 更新 READY slot 的最近使用时间（LRU）。非 READY/越界返回 false；不改变
    /// 状态和统计。now==0 与 add_ref 一致按单调 +1 刷新（R6），不会写成最冷 0。
    bool touch(int32_t slot, uint64_t now = 0);

    /// 查找 READY slot；不增加 refs。调用方需要 add_ref 后才能执行计算。
    int32_t find_ready(int64_t expert) const;

    /// S3/S10：计算引用。返回 ref_token（非 READY 返回无效 token）；同时把
    /// last_use 更新为 now（now==0 时按单调 +1 刷新，调用方有真实时钟应传入）。
    ref_token add_ref(int32_t slot, uint64_t now = 0);
    /// 只接受 add_ref 返回的 token：table/epoch 不匹配 → ref_stale++/false；
    /// refs==0 → ref_underflow++/false。
    bool release_ref(ref_token token);

    /// S5：异步 I/O 引用。只允许 LOADING/READY（EVICTING 拒绝），返回 token。
    ref_token add_io_ref(int32_t slot);
    bool release_io_ref(ref_token token);

    /// READY/EMPTY 且 refs/io_refs 为 0 才能开始 evict。
    bool begin_evict(int32_t slot);
    bool finish_evict(int32_t slot); // EVICTING -> EMPTY，保留 backing_id/offset

    /// 按 last_use 从冷到热返回候选（不改变状态），最多 budget 个。
    std::vector<int32_t> evict_candidates(size_t budget) const;

    slot_info get(int32_t slot) const;
    slot_stats stats() const { return stats_; }
    int32_t capacity() const;       // EMPTY+LOADING+READY+EVICTING（不变）
    int32_t usable_slots() const;   // EMPTY+LOADING+READY（排除卡住的 EVICTING）
    int32_t allocatable_slots() const; // 默认 begin_load 可用的 EMPTY（排除 quarantine/release）
    int32_t stuck_evicting() const; // 当前 EVICTING 槽数
    int32_t loading_with_io_refs() const; // S7 诊断：LOADING 且 io_refs>0
    int32_t n_slots() const { return (int32_t) slots_.size(); }
    int32_t free_slots() const { return free_; }
    const std::vector<slot_info> & slots() const { return slots_; }
    bool valid() const { return !slots_.empty(); }

    /// T9：host-only 全量不变式检查器；空字符串 = 所有不变式成立。
    std::string validate() const;

    static const char * state_name(slot_state s);

private:
    int32_t find_free_in_backing(uint64_t backing_id) const;
    int32_t find_free_slot(uint64_t preferred_backing) const;
    bool backing_all_releasable(uint64_t backing_id) const;
    bool backing_quarantined(uint64_t backing_id) const;
    void map_expert(int64_t expert, int32_t slot);
    void unmap_expert(int64_t expert);

    std::vector<slot_info> slots_;
    std::unordered_map<int64_t, int32_t> expert_to_slot_;
    struct backing_info {
        int32_t first = 0;
        int32_t count = 0;
        bool    quarantined = false;
        backing_release_state release_state = backing_release_state::none;
    };
    std::unordered_map<uint64_t, backing_info> backings_;
    uint8_t required_families_ = FAM_ALL;
    uint64_t epoch_seq_ = 0;
    uint64_t table_id_ = 0;
    int32_t free_ = 0;
    slot_stats stats_;
};

} // namespace llama_moe
