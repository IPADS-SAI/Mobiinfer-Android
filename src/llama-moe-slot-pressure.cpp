// MoE slot runtime: memory pressure controller (pressure_step), release/restore,
// slab fallback pool, and baseless global slot pool.

#include "llama-moe-slot-impl.h"

using namespace llama_moe_detail;

namespace {

template <typename Impl>
void finalize_window_resize(Impl & self) {
    self.recompute_window_bytes();
    ++self.window_generation;
    self.compute_window_max_rows();
    self.resolve_live_union_rows();   // 释放/恢复不改物理宽度：live-union 行数需按当前容量重算
    self.lookahead.window_mode = self.prefetch_slots > 0;
}


enum class paging_motion : uint8_t {
    hold = 0,
    release_pool_trim,
    release_pool_unbind,
    release_chunks,
    restore_pool,
    restore_chunks,
};


paging_motion select_paging_motion(llama_moe::chunk_pager::verdict verdict,
                                   llama_moe::pool_pressure_action pool_action,
                                   bool pool_mode, bool restore_ready) {
    if (pool_mode) {
        if (pool_action == llama_moe::pool_pressure_action::trim_one) {
            return paging_motion::release_pool_trim;
        }
        if (pool_action == llama_moe::pool_pressure_action::restore_one) {
            return paging_motion::restore_pool;
        }
        if (pool_action == llama_moe::pool_pressure_action::unbind_logical &&
            verdict == llama_moe::chunk_pager::verdict::free_one) {
            return paging_motion::release_pool_unbind;
        }
        return paging_motion::hold;
    }
    if (verdict == llama_moe::chunk_pager::verdict::free_one) {
        return paging_motion::release_chunks;
    }
    if (verdict == llama_moe::chunk_pager::verdict::grow_one && restore_ready) {
        return paging_motion::restore_chunks;
    }
    return paging_motion::hold;
}


bool paging_motion_releases(paging_motion motion) {
    return motion == paging_motion::release_pool_trim ||
            motion == paging_motion::release_pool_unbind ||
            motion == paging_motion::release_chunks;
}


bool paging_motion_restores(paging_motion motion) {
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
    llama_moe::chunk_pager::watermarks configured_watermarks;
    llama_moe::pool_pressure_state pool_state;
};


struct paging_pressure_plan {
    llama_moe::chunk_pager::decide_input decide_in;
    llama_moe::chunk_pager::watermarks wm;
    llama_moe::chunk_pager::decision decision;
    llama_moe::pool_pressure_action pool_action = llama_moe::pool_pressure_action::hold;
    int64_t low_eff_kb = 0;
    bool restore_watermark_ok = false;
    bool pool_mode = false;
    int32_t full_budget = 0;
    paging_motion motion = paging_motion::hold;
};


/// 纯决策：把 pager 统一水位、池物理动作、调用方恢复水位合成唯一动作。
paging_pressure_plan decide_paging_pressure(const paging_pressure_input & in) {
    paging_pressure_plan out;
    auto & di = out.decide_in;
    di.memavail_kb  = in.avail_kb;
    di.shortage_sum = in.shortage_sum;
    di.resident     = in.resident;
    di.budget       = in.pool_mode ? in.pager_budget : in.full_budget;
    di.base_total   = in.base_total;
    di.can_grow     = in.can_grow;
    di.override_low_kb = (int64_t) in.low_mb * 1024;   // 外部覆盖
    di.last_dir     = in.last_dir;
    out.wm = in.configured_watermarks;
    if (!in.pool_mode) {
        // 未显式配置 SHRINK_LOW_MB / GROW_HIGH_MB 时直接遵从调用方水位，
        // 避免 16 GB 大模型默认 1536/3072 MiB 把正常低余量误判为持续受压；
        // 显式 env 覆盖时优先遵从显式水位。
        if (!in.shrink_low_explicit) {
            out.wm.shrink_low_kb = (int64_t) in.low_mb * 1024;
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
        out.wm = llama_moe::chunk_pager::watermarks{};
    }
    out.decision = llama_moe::chunk_pager::decide(di, out.wm);
    out.low_eff_kb = std::max(out.wm.shrink_low_kb, di.override_low_kb);
    const int32_t eff_high_mb = in.grow_high_explicit
            ? (int32_t) (out.wm.grow_high_kb / 1024)
            : in.high_mb;
    const int32_t eff_need_mb = in.grow_high_explicit ? 0 : in.need_mb;
    out.restore_watermark_ok = llama_moe::pressure_restore_watermark_ok(
            in.avail_kb, out.wm.grow_high_kb, eff_high_mb, eff_need_mb,
            (int64_t) ((in.chunk_bytes + 1023) / 1024));
    if (in.pool_mode) {
        out.pool_action = llama_moe::decide_pool_pressure(in.avail_kb < out.low_eff_kb,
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


template <typename Impl>
void record_paging_pressure_plan(Impl & self,
                                 const paging_pressure_plan & plan,
                                 int64_t avail_kb, int32_t low_mb) {
    const auto & di = plan.decide_in;
    if (!self.chunk_paging_low_override_logged && plan.low_eff_kb != di.override_low_kb) {
        self.chunk_paging_low_override_logged = true;
        moe_log("chunk-paging: release threshold uses max(SHRINK_LOW_MB=%lld, "
                "caller low_mb=%lld) = %lld MB; caller asked for %d MB but the "
                "unified watermark is stricter (set LLAMA_MOE_CHUNK_SHRINK_LOW_MB=%d "
                "to match the caller)",
                (long long) (plan.wm.shrink_low_kb / 1024),
                (long long) (di.override_low_kb / 1024), (long long) (plan.low_eff_kb / 1024),
                (int) low_mb, (int) low_mb);
    }
    if (self.chunk_paging_trace && plan.decision.v != llama_moe::chunk_pager::verdict::hold) {
        moe_profile_log("{\"ev\":\"chunk-paging-watermark\",\"decision\":\"%s\","
                "\"memavail_kb\":%lld,\"shortage\":%d,\"resident\":%d,\"budget\":%d,"
                "\"base_total\":%d,\"grow_high_kb\":%lld,\"shrink_low_kb\":%lld,"
                "\"override_low_kb\":%lld}",
                plan.decision.name(), (long long) avail_kb, (int) di.shortage_sum,
                (int) di.resident, (int) di.budget, (int) di.base_total,
                (long long) plan.wm.grow_high_kb, (long long) plan.wm.shrink_low_kb,
                (long long) di.override_low_kb);
    }
    self.chunk_paging_last_dir = plan.decision.dir;
}


template <typename Impl>
int64_t restore_suspended_pressure(Impl & self,
                                   long avail_kb, int32_t high_mb, int32_t need_mb,
                                   int32_t cooldown_ms, int64_t now) {
    if (self.paging_quarantined_bytes) return 0;
    const int64_t reserve_kb = std::max<int64_t>((int64_t) high_mb + std::max(0, need_mb),
            self.env.chunk_grow_high_mb()) * 1024;
    if (avail_kb < std::max(reserve_kb, self.chunk_paging_grow_floor_kb) +
            (int64_t) ((self.suspended_base_bytes + 1023) / 1024)) {
        self.pressure_high_since_us = 0;
        return 0;
    }
    if (!self.pressure_high_since_us) self.pressure_high_since_us = now;
    if (now - self.pressure_high_since_us < (int64_t) std::max(0, cooldown_ms) * 1000) return 0;
    self.lookahead.drain();
    self.drain_prefill_workers(true);
    self.layer_width = self.suspended_layer_width;
    self.decode_window = self.suspended_decode_window;
    self.prefetch_slots = self.suspended_prefetch;
    self.window_max_rows = self.suspended_rows;
    self.chunk_paging = true;
    self.live_union_active = self.env.live_union && self.prefetch_unified && self.matmul_split == 0;
    try {
        self.restore_layer_window_layout();
        self.build_arenas();
        std::string why;
        if (!self.bind_decode_tensors(why)) throw std::runtime_error(why);
        self.init_chunk_paging(true);
        self.init_chunk_pool(reserve_kb);
        self.resolve_live_union_rows();
    } catch (const std::exception & e) {
        self.drop_decode_window_locked();
        self.pager.reset();
        self.chunk_paging = false;
        self.live_union_active = false;
        self.pressure_high_since_us = 0;
        moe_log("chunk-paging: bank retained after restore failure: %s", e.what());
        return 0;
    }
    self.lookahead.enabled = self.suspended_prefetch > 0;
    self.lookahead.window_mode = true;
    if (self.lookahead.enabled) {
        self.lookahead.read_n = self.lookahead_configured_read_n;
    }
    self.configure_adaptive_lookahead(self.lookahead.enabled ? self.lookahead.depth : 0);
    self.suspended_layer_width.clear();
    self.pressure_full_bytes = self.current_pressure_target();
    self.pressure_restore_chunks = 0;
    self.pressure_high_since_us = 0;
    ++self.window_generation;
    moe_log("chunk-paging: restored from shared bank, mapped=%zu", self.chunk_paging_mapped_bytes);
    return -(int64_t) self.chunk_paging_mapped_bytes;
}


template <typename Impl>
int64_t execute_global_pressure_low(Impl & self,
                                    int64_t avail_kb, int32_t low_mb,
                                    int64_t now, int64_t cooldown_us) {
    self.release_pf_delta_pool();
    self.pressure_high_since_us = 0;
    const int64_t deficit_kb = (int64_t) low_mb * 1024 - avail_kb;
    size_t reclaimable = 0;
    if (!self.chunk_pool_groups.empty()) {
        for (const auto & grp : self.chunk_pool_groups) {
            const size_t cb = grp.chunk_bytes > 0 ? grp.chunk_bytes : self.chunk_paging_chunk_bytes;
            reclaimable += (size_t) std::max(0, grp.alive - grp.floor) * cb;
        }
    } else {
        reclaimable = (size_t) std::max(0, self.chunk_pool_alive - self.chunk_pool_floor) *
                self.chunk_paging_chunk_bytes;
    }
    if (self.default_global && self.shared_bank && !self.pf_delta_pool_active &&
        deficit_kb > (int64_t) (reclaimable / 1024)) {
        const size_t mapped = self.chunk_paging_mapped_bytes;
        self.suspended_base_bytes = mapped - self.chunk_pool_bytes;
        self.suspended_layer_width = self.layer_width;
        self.suspended_decode_window = self.decode_window;
        self.suspended_prefetch = self.prefetch_slots;
        self.suspended_rows = self.window_max_rows;
        self.drop_decode_window_locked();
        self.lookahead.enabled = false;
        self.pager.reset();
        self.chunk_paging = false;
        self.live_union_active = false;
        self.was_window = false;
        self.chunk_paging_mapped_bytes = 0;
        moe_log("chunk-paging: switched to shared bank, prior mapped=%zu", mapped);
        return (int64_t) (mapped - std::min(mapped, self.paging_quarantined_bytes));
    }
    self.chunk_pool_target = self.chunk_pool_alive;
    self.sync_pool_group_targets_to_alive();
    self.sync_pool_pager_budget();
    if (now < self.pressure_next_release_us || self.chunk_pool_alive <= self.chunk_pool_floor) return 0;
    self.pressure_next_release_us = now + cooldown_us;
    const auto freed = self.chunk_pool_ledger.free.empty()
            ? self.reclaim_growth_pages(1) : self.trim_chunk_pool_one();
    self.chunk_pool_target = self.chunk_pool_alive;
    self.sync_pool_group_targets_to_alive();
    self.sync_pool_pager_budget();
    if (freed) ++self.pressure_restore_chunks;
    return freed;
}


template <typename Impl>
int64_t execute_global_pressure_high(Impl & self,
                                     long avail_mb, int32_t high_mb, int32_t need_mb,
                                     int64_t now, int64_t cooldown_us) {
    if (avail_mb < (int64_t) high_mb + std::max(0, need_mb)) {
        self.pressure_high_since_us = 0;
        return 0;
    }
    if (self.chunk_pool_target >= self.chunk_paging_pool_chunks_eff) return 0;
    if (!self.pressure_high_since_us) self.pressure_high_since_us = now;
    if (now - self.pressure_high_since_us < cooldown_us ||
        now < self.pressure_next_restore_us) return 0;
    if (!self.pressure_restore_chunks) {
        // Restore the ordinary demand-growth allowance without mapping
        // spare pages that were never resident before pressure.
        self.chunk_pool_target = self.chunk_paging_pool_chunks_eff;
        self.restore_pool_group_targets_full();
        self.sync_pool_pager_budget();
        return 0;
    }
    const int32_t grow_gid = self.select_group_for_target_grow();
    if (grow_gid < 0) return 0;
    ++self.chunk_pool_target;
    ++self.chunk_pool_groups[(size_t) grow_gid].target;
    const auto added = self.restore_chunk_pool_one(
            ((int64_t) high_mb + std::max(0, need_mb)) * 1024, grow_gid);
    if (!added) {
        --self.chunk_pool_target;
        --self.chunk_pool_groups[(size_t) grow_gid].target;
    } else {
        --self.pressure_restore_chunks;
    }
    self.sync_pool_pager_budget();
    self.pressure_next_restore_us = now + cooldown_us;
    return -(int64_t) added;
}


template <typename Impl>
bool try_pregrow_fallback_pool(Impl & self,
                               long avail_mb, int32_t low_mb, int64_t now,
                               int64_t cooldown_us) {
    const long prelow = low_mb + self.pool_prelow_mb;
    if (avail_mb >= low_mb && avail_mb < prelow &&
        self.pool_target_depth > (int32_t) self.fallback_pool.size() &&
        now >= self.pressure_next_pregrow_us) {
        const size_t added = self.grow_pool_to(self.pool_target_depth);
        if (added > 0) {
            self.pressure_next_pregrow_us = now + cooldown_us;
            if (moe_resize_profile()) {
                moe_profile_log("{\"ev\":\"slab-pool-pregrow\",\"bytes_alloc\":%zu,"
                                "\"pool\":%zu,\"window_bytes\":%zu,\"generation\":%llu}",
                                added, self.fallback_pool.size(), self.window_bytes,
                                (unsigned long long) self.window_generation);
            }
            return true;
        }
    }
    return false;
}


// The normal high-watermark restore path can expand this budget again. A
// decode tick or pending progressive boot must not immediately undo a shrink.
template <typename Impl>
void hold_paging_shrink(Impl & self) {
    if (self.progressive_boot.pending()) {
        self.progressive_boot.cancel();
    }
    self.chunk_paging_budget_chunks = self.pager->resident_chunks();
    self.pager->set_budget(self.chunk_paging_budget_chunks);
}

template <typename Impl>
int64_t execute_paging_release(Impl & self,
                               const paging_pressure_plan & plan, paging_motion motion,
                               int64_t now, int64_t cooldown_us, int64_t avail_kb,
                               llama_moe::pressure_gate_state & gate_state) {
    self.pressure_high_since_us = 0;
    size_t freed = 0;
    if (plan.pool_mode) {
        if (motion == paging_motion::release_pool_trim) {
            // target 保持不变：压力回落后 restore 分支要把这些 backing
            // 重新映射回来。trim_chunk_pool_one 自己会 sync 逻辑预算。
            freed = self.trim_chunk_pool_one();
        } else {
            if (!self.chunk_paging_pool_dormant) {
                (void) self.chunk_paging_free_next();
            }
            freed = self.trim_chunk_pool_one();
        }
    } else {
        const int64_t t_rel = now_ns();
        const size_t deficit_bytes = plan.low_eff_kb > avail_kb
                ? (size_t) (plan.low_eff_kb - avail_kb) * 1024 : 0;
        int32_t n_freed = 0;
        for (;;) {
            const size_t one = self.chunk_paging_free_next();
            if (one == 0) break;
            freed += one;
            ++n_freed;
            if (deficit_bytes == 0 || freed >= deficit_bytes) break;
        }
        if (n_freed > 0) {
            hold_paging_shrink(self);
            const double rel_ms = (now_ns() - t_rel) / 1e6;
            moe_log("chunk-paging: pressure-shrink %d chunk(s), %.2f MiB freed in %.1f ms (%.2f ms/chunk), resident=%d/%d",
                    (int) n_freed, freed / 1024.0 / 1024.0, rel_ms, rel_ms / n_freed,
                    (int) self.pager->resident_chunks(), (int) plan.full_budget);
        }
    }
    if (freed > 0) {
        if (self.progressive_boot.pending()) {
            self.progressive_boot.cancel();
        }
        // 成功收缩：下一次释放要等 cooldown；恢复从"现在"起算等待期，
        // 不允许紧接着的增长绕过去。
        llama_moe::pressure_note_release(gate_state, now, cooldown_us);
        llama_moe::pressure_note_restore(gate_state, now, cooldown_us);
        self.pressure_next_release_us = gate_state.next_release_us;
        self.pressure_next_restore_us = gate_state.next_restore_us;
        if (moe_resize_profile()) {
            moe_profile_log("{\"ev\":\"chunk-paging-shrink\",\"reason\":\"shrink_lowmem\","
                            "\"memavail_kb\":%lld,\"freed\":%zu,\"resident\":%d}",
                            (long long) avail_kb, freed, (int) self.pager->resident_chunks());
        }
        return (int64_t) freed;
    }
    // 没有可释放的 chunk：释放尝试也算一次映射决策，按 cooldown 节流，
    // 避免每个回调都去扫一遍页表；不动 restore 时钟。
    llama_moe::pressure_note_release(gate_state, now, cooldown_us);
    self.pressure_next_release_us = gate_state.next_release_us;
    return 0;
}


template <typename Impl>
int64_t execute_paging_restore(Impl & self,
                               const paging_pressure_plan & plan,
                               int32_t high_mb, int32_t need_mb, int64_t avail_kb,
                               int64_t now, int32_t cooldown_ms,
                               llama_moe::pressure_gate_state & gate_state) {
    // 恢复一个 chunk：只认 restore 时钟（上面的 gate 已校验）。
    const size_t target = self.restore_step_mb > 0
            ? ((size_t) self.restore_step_mb << 20) : 0;
    size_t alloc = 0;
    if (plan.pool_mode) {
        // restore_watermark_ok 已同时核对内部水位和调用方 high+need；
        // 池恢复不再经过 pager 预算（trim 后预算可能已缩到 base）。
        alloc = self.restore_chunk_pool_one(
                ((int64_t) high_mb + std::max(0, need_mb)) * 1024);
    } else {
        const int64_t t_grow = now_ns();
        const int64_t floor_kb = std::max(plan.wm.grow_high_kb,
                ((int64_t) high_mb + std::max(0, need_mb)) * 1024);
        const int64_t chunk_kb = (int64_t) ((self.chunk_paging_chunk_bytes + 1023) / 1024);
        const int32_t prev_budget = self.pager->budget();
        self.pager->set_budget(plan.full_budget);
        int32_t n_alloc = 0;
        for (;;) {
            if (n_alloc > 0) {
                if (target > 0 && alloc >= target) break;
                const long cur_avail = pressure_read_avail_kb();
                if (cur_avail < 0 || cur_avail - chunk_kb < floor_kb) break;
            }
            const size_t one = self.chunk_paging_alloc_next();
            if (one == 0) break;
            alloc += one;
            ++n_alloc;
        }
        if (n_alloc > 0) {
            if (self.pager->resident_chunks() < plan.full_budget) {
                self.pager->set_budget(self.pager->resident_chunks());
            }
            const double grow_ms = (now_ns() - t_grow) / 1e6;
            moe_log("chunk-paging: pressure-grow %d chunk(s), %.2f MiB allocated in %.1f ms (%.2f ms/chunk), resident=%d/%d",
                    (int) n_alloc, alloc / 1024.0 / 1024.0, grow_ms, grow_ms / n_alloc,
                    (int) self.pager->resident_chunks(), (int) plan.full_budget);
        } else {
            self.pager->set_budget(prev_budget);
        }
    }
    if (alloc > 0) {
        if (llama_moe::should_try_frid_reentry_after_pressure_restore(
                alloc, plan.pool_mode,
                self.full_resident_identity_active.load(std::memory_order_acquire),
                self.pager->resident_chunks(), plan.full_budget)) {
            self.try_reenter_full_resident_identity();
        }
        self.pressure_high_since_us = 0;
        const int64_t gap_us = (target > 0 ? (int64_t) self.restore_gap_ms
                                           : (int64_t) cooldown_ms) * 1000;
        // 刚恢复完：既不允许立刻再恢复，也不允许下一次低水位回调在
        // restore_gap 内把刚恢复的 chunk 又释放掉（旧实现会丢掉
        // next_release_us 的保护，导致反复 alloc/free）。
        llama_moe::pressure_note_restore(gate_state, now, gap_us);
        llama_moe::pressure_note_release(gate_state, now, gap_us);
        self.pressure_next_restore_us = gate_state.next_restore_us;
        self.pressure_next_release_us = gate_state.next_release_us;
        if (moe_resize_profile()) {
            moe_profile_log("{\"ev\":\"chunk-paging-grow\",\"reason\":\"%s\","
                            "\"memavail_kb\":%lld,\"alloc\":%zu,\"resident\":%d}",
                            plan.decision.name(), (long long) avail_kb, alloc,
                            (int) self.pager->resident_chunks());
        }
        return -(int64_t) alloc;
    }
    return 0;
}


template <typename Impl>
int64_t execute_non_paging_pressure(Impl & self,
                                    long avail_mb, int32_t low_mb, int32_t high_mb,
                                    int32_t need_mb, int32_t cooldown_ms, size_t current_bytes,
                                    int64_t now, int64_t cooldown_us) {
    llama_moe::non_paging_pressure_input in;
    in.now_us           = now;
    in.avail_mb         = avail_mb;
    in.low_mb           = low_mb;
    in.high_mb          = high_mb;
    in.need_mb          = need_mb;
    in.restore_delay_ms = self.restore_delay_ms;
    in.restore_step_mb  = self.restore_step_mb;
    in.current_bytes    = current_bytes;
    in.full_bytes       = self.pressure_full_bytes;

    llama_moe::non_paging_pressure_state pst;
    pst.gate.next_release_us = self.pressure_next_release_us;
    pst.gate.next_restore_us = self.pressure_next_restore_us;
    pst.high_since_us        = self.pressure_high_since_us;

    const auto dec = llama_moe::decide_non_paging_pressure(in, pst);
    self.pressure_high_since_us = pst.high_since_us;
    if (dec.action == llama_moe::non_paging_action::release) {
        const size_t freed = !self.k8_reclaim_layers.empty()
                ? self.k8_release_one() : self.release_window_slabs(dec.target_bytes);
        llama_moe::note_non_paging_release_result(pst, now, cooldown_us, freed);
        self.pressure_next_release_us = pst.gate.next_release_us;
        self.pressure_next_restore_us = pst.gate.next_restore_us;
        if (freed > 0) {
            return (int64_t) freed;
        }
    } else if (dec.action == llama_moe::non_paging_action::restore) {
        const size_t alloc = !self.k8_reclaim_layers.empty()
                ? self.k8_restore_one() : self.restore_window_slabs(dec.target_bytes);
        if (alloc > 0) {
            llama_moe::note_non_paging_restore_result(
                    pst, now, dec.target_bytes, self.restore_gap_ms, cooldown_ms, alloc);
            self.pressure_high_since_us   = pst.high_since_us;
            self.pressure_next_restore_us = pst.gate.next_restore_us;
            self.pressure_next_release_us = pst.gate.next_release_us;
            return -(int64_t) alloc;
        }
    }
    return 0;
}


template <typename Impl>
void trim_idle_fallback_pool(Impl & self,
                             long avail_mb, int32_t low_mb, int64_t now,
                             int64_t cooldown_us) {
    if (llama_moe::should_trim_idle_fallback_pool(
            self.pool_base_depth, self.fallback_pool.size(), avail_mb, low_mb,
            self.pool_trim_mb, now, self.pressure_next_trim_us)) {
        size_t trimmed = 0;
        while ((int32_t) self.fallback_pool.size() > self.pool_base_depth) {
            trimmed += self.fallback_pool.back()->bytes;
            self.fallback_pool.pop_back();
        }
        if (trimmed > 0) {
            self.recompute_window_bytes();
            self.pressure_next_trim_us = now + cooldown_us;
            if (moe_resize_profile()) {
                moe_profile_log("{\"ev\":\"slab-pool-trim\",\"bytes_freed\":%zu,"
                                "\"pool\":%zu,\"window_bytes\":%zu,\"generation\":%llu}",
                                trimmed, self.fallback_pool.size(), self.window_bytes,
                                (unsigned long long) self.window_generation);
            }
        }
    }
}

} // namespace

size_t llama_moe_slot_runtime::prefill_reclaim_bytes(int32_t n_rows) const {
    auto & rt = *pimpl;
    // Only direct per-layer growth chunks return physical memory on release.
    // The pooled path already lends its free mappings to delta without an mmap.
    if (!rt.pf_delta_pool_active || !rt.chunk_paging || !rt.pager ||
        rt.chunk_paging_pool_chunks_eff != 0 || rt.env.k8_view ||
        n_rows <= rt.window_max_rows || rt.full_resident_identity_active.load(std::memory_order_acquire)) {
        return 0;
    }
    // Keep the live bank across consecutive prefill chunks. Decode releases
    // it, and rollback resets turn_tokens so a partial allocation can recover.
    if (rt.pf_delta_in_use.load(std::memory_order_acquire) &&
        rt.prefill_turn_tokens.load(std::memory_order_acquire) > 0) {
        return 0;
    }
    int64_t missing_kb = 0;
    {
        std::lock_guard<std::mutex> lock(rt.pf_delta_mutex);
        for (const auto & group : rt.pf_delta_groups) {
            const int32_t missing = llama_moe::pf_delta_missing_chunks(
                group.base_target, rt.pf_delta_chunk_slots, n_rows, rt.model.hparams.n_expert_used,
                (int32_t) group.ledgers[0].chunks.size(), (int32_t) group.ledgers[1].chunks.size());
            if (missing <= 0) {
                continue;
            }
            if (group.expert_stride > (std::numeric_limits<size_t>::max() - 1023) / rt.pf_delta_chunk_slots) {
                return 0;
            }
            const size_t bytes = size_t(rt.pf_delta_chunk_slots) * group.expert_stride;
            const int64_t chunk_kb = int64_t((bytes + 1023) / 1024);
            if (chunk_kb > (std::numeric_limits<int64_t>::max() - missing_kb) / missing) {
                return 0;
            }
            missing_kb += missing * chunk_kb;
        }
    }
    if (missing_kb == 0) {
        return 0;
    }
    const int64_t hard_floor_kb = llama_moe::pf_delta_sync_hard_floor_kb(
        rt.chunk_paging_grow_floor_kb, rt.effective_pf_delta_shrink_low_kb());
    return llama_moe::pf_delta_reclaim_bytes(pressure_read_avail_kb(), hard_floor_kb, missing_kb);
}

size_t llama_moe_slot_runtime::reclaim_for_prefill(int32_t n_rows) {
    auto & rt = *pimpl;
    // Read the pager's mutable counters only after the previous graph drains.
    if (decode_in_flight() || !rt.pager ||
        rt.pager->resident_chunks() <= rt.pager->n_layers() * rt.pager->base_chunks()) {
        return 0;
    }
    const size_t deficit = prefill_reclaim_bytes(n_rows);
    if (deficit == 0) {
        return 0;
    }
    if (rt.pressure_full_bytes == 0) {
        rt.pressure_full_bytes = rt.current_pressure_target();
    }
    // The caller synchronized the backends. Reuse the slab teardown so
    // lookahead, prefill I/O and async preallocation drain before unmapping.
    const size_t freed = rt.release_window_slabs(deficit);
    if (freed > 0) {
        hold_paging_shrink(rt);
        rt.pressure_high_since_us = 0;
        moe_log("shared-pf-pool: reclaimed %.1f MiB of Decode growth for prefill "
                "(deficit %.1f MiB, resident=%d)", freed / 1048576.0,
                deficit / 1048576.0, rt.pager->resident_chunks());
    }
    return freed;
}

size_t llama_moe_slot_runtime::reclaim_growth_for_reset(int32_t low_mb) {
    auto & rt = *pimpl;
    if (low_mb <= 0 || decode_in_flight()) {
        return 0;
    }
    const long avail_kb = pressure_read_avail_kb();
    const int64_t caller_low_kb = (int64_t) low_mb * 1024;
    if (avail_kb < 0 || avail_kb >= caller_low_kb) {
        return 0;
    }
    const int64_t target_low_kb = std::max(rt.effective_pf_delta_shrink_low_kb(), caller_low_kb);
    const size_t deficit_bytes = (size_t) (target_low_kb - avail_kb) * 1024ULL;
    size_t freed = 0;

    // 1) Baseless global packed pool: shrink-only (high_mb far above avail_kb so target never grows).
    if (rt.global_slots) {
        constexpr int64_t kNoGrowHighMb = (int64_t) 1 << 40;
        const int64_t rc = rt.packed_pressure(avail_kb, (int32_t) (target_low_kb / 1024),
                kNoGrowHighMb, rt.packed_target, /*synchronized=*/true);
        return rc > 0 ? (size_t) rc : 0;
    }

    // 2) Chunk-paging (global pool OR direct per-layer growth chunks above base):
    //    strictly preserves base chunks, never switches to bank-only, and never grows.
    if (rt.chunk_paging && rt.pager) {
        if (rt.pressure_full_bytes == 0) {
            rt.pressure_full_bytes = rt.current_pressure_target();
        }
        if (rt.global_pressure) {
            if (!rt.was_window || !rt.chunk_pool_ledger.quarantined.empty()) {
                return 0;
            }
            rt.lookahead.drain();
            rt.drain_prefill_workers(true);
            rt.release_pf_delta_pool();
            rt.pressure_high_since_us = 0;
            while (freed < deficit_bytes && rt.chunk_pool_alive > rt.chunk_pool_floor) {
                const int64_t one = rt.chunk_pool_ledger.free.empty()
                        ? rt.reclaim_growth_pages(1)
                        : (int64_t) rt.trim_chunk_pool_one();
                if (one <= 0) {
                    break;
                }
                freed += (size_t) one;
                ++rt.pressure_restore_chunks;
            }
            if (freed > 0) {
                rt.chunk_pool_target = rt.chunk_pool_alive;
                rt.sync_pool_group_targets_to_alive();
                rt.sync_pool_pager_budget();
            }
        } else if (rt.chunk_paging_pool_chunks_eff > 0) {
            if (rt.chunk_pool_alive > rt.chunk_pool_floor) {
                freed += rt.release_window_slabs(deficit_bytes);
                if (freed > 0) {
                    if (rt.progressive_boot.pending()) {
                        rt.progressive_boot.cancel();
                    }
                    rt.pressure_high_since_us = 0;
                }
            }
        } else if (rt.pager->resident_chunks() > rt.pager->n_layers() * rt.pager->base_chunks()) {
            freed += rt.release_window_slabs(deficit_bytes);
            if (freed > 0) {
                hold_paging_shrink(rt);
                rt.pressure_high_since_us = 0;
            }
        }
    }

    // 3) Trim any excess idle fallback_pool entries above pool_base_depth (never touches base window).
    size_t pool_trimmed = 0;
    while ((int32_t) rt.fallback_pool.size() > rt.pool_base_depth) {
        pool_trimmed += rt.fallback_pool.back()->bytes;
        rt.fallback_pool.pop_back();
    }
    if (pool_trimmed > 0) {
        rt.recompute_window_bytes();
        freed += pool_trimmed;
    }

    if (freed > 0) {
        moe_log("conversation-reset: reclaimed %.1f MiB of MoE growth "
                "(deficit %.1f MiB, pool_trimmed %.1f MiB)",
                freed / 1048576.0, deficit_bytes / 1048576.0, pool_trimmed / 1048576.0);
    }
    return freed;
}


int32_t llama_moe_slot_runtime::impl::fallback_width_env() const {
    if (fallback_width_profile > 0) {
        return fallback_width_profile;
    }
    const int32_t w = env.slab_fallback_w;
    if (w <= prefetch_slots + 1) {
        return 0;
    }
    return w;
}



bool llama_moe_slot_runtime::impl::pool_enabled() const {
    return ownership_group == 1 && env.slab_pool && fallback_width_env() > 0;
}



// Callers have quiesced workers and staged every replacement. Publish
// complete views before giving up any old backing.
void llama_moe_slot_runtime::impl::publish_pressure_layers(
        staged_layers & staged, arena_set & arenas,
        const std::vector<int32_t> & widths, bool to_pool) {
    invalidate_all_dsp_fastpath();
    const size_t grp_div = (size_t) std::max(1, (int) ownership_group);
    for (auto & kv : staged) {
        const size_t il = kv.first;
        auto & sc = kv.second;
        dec_bindings.publish(il, sc.views);
        drop_layer_state_locked(il);
        sc.publish(layers[il]);
        layers[il].window_width = layer_width[il] = widths[il];
        layers[il].window_start = 0;
        layer_arena[il] = to_pool ? -2 : (int32_t) (il / grp_div);
        if (il < layer_generation.size()) {
            ++layer_generation[il];
        }
    }
    for (auto & kv : arenas) {
        const int32_t g = kv.first;
        if (to_pool) {
            window_arenas[(size_t) g].reset();
            fallback_active[(size_t) g] = std::move(kv.second);
        } else {
            if ((size_t) g >= window_arenas.size()) {
                window_arenas.resize((size_t) n_arena_groups);
            }
            window_arenas[(size_t) g] = std::move(kv.second);
        }
    }
}



// An arena can be reused for another layer only if all families share the
// same canonical prefill layout and backend buffer type/base.
bool llama_moe_slot_runtime::impl::compatible_fallback(const moe_window_arena & arena, size_t il) const {
    if (arena.entries.empty() || !arena.k8_entries.empty()) {
        return false;
    }
    const size_t src_il = arena.entries.front().il;
    if (src_il >= layers.size() || il >= layers.size()) {
        return false;
    }
    const auto & src = layers[src_il];
    const auto & dst = layers[il];
    if (src.bindings.size() != dst.bindings.size()) {
        return false;
    }
    const auto & L_dst = model.layers[il];
    const ggml_tensor * pf_dst[4] = {
        L_dst.ffn_gate_up_exps, L_dst.ffn_gate_exps, L_dst.ffn_up_exps, L_dst.ffn_down_exps
    };
    for (const auto & e : arena.entries) {
        if (e.fam < 0 || e.fam >= 4 || !pf_dst[e.fam] || !e.t) {
            return false;
        }
    }
    return std::equal(src.bindings.begin(), src.bindings.end(), dst.bindings.begin(),
            [](const binding & a, const binding & b) {
                if (!a.tensor || !b.tensor || a.tiled_bytes != b.tiled_bytes) {
                    return false;
                }
                if (a.tensor == b.tensor || (a.tensor->view_src && a.tensor->view_src == b.tensor->view_src)) {
                    return true;
                }
                if (a.tensor->view_src || b.tensor->view_src) {
                    return false;
                }
                return a.tensor->type == b.tensor->type &&
                       a.tensor->ne[0] == b.tensor->ne[0] &&
                       a.tensor->ne[1] == b.tensor->ne[1] &&
                       ggml_backend_buffer_get_type(a.tensor->buffer) ==
                           ggml_backend_buffer_get_type(b.tensor->buffer);
            });
}



// Materialize one consistent ranking before sorting. A Ready window
// owns its mappings in the manager, independently of the Prefill bank.
void llama_moe_slot_runtime::impl::sort_cold_windows(std::vector<int32_t> & candidates, bool groups) {
    std::vector<int64_t> resident(groups ? window_arenas.size() : layers.size(), 0);
    for (int32_t id : candidates) {
        const size_t begin = groups ? group_begin(id) : (size_t) id;
        const size_t end   = groups ? group_end(id)   : (size_t) id + 1;
        for (size_t il = begin; il < end; ++il) {
            auto & state = layers[il];
            if (!state.enabled) continue;
            std::lock_guard<std::mutex> lock(state.mutex);
            resident[(size_t) id] += state.manager
                    ? state.manager->occupancy_of(nullptr).resident
                    : std::count_if(state.expert_to_slot.begin(), state.expert_to_slot.end(),
                                    [](int32_t slot) { return slot != kSlotFree; });
        }
    }
    std::sort(candidates.begin(), candidates.end(), [&](int32_t a, int32_t b) {
        return resident[(size_t) a] != resident[(size_t) b]
                ? resident[(size_t) a] < resident[(size_t) b]
                : a > b;
    });
}



size_t llama_moe_slot_runtime::impl::release_pool(size_t target_bytes) {
    const int32_t fbw = fallback_width_env();
    if (fbw <= 0 || !dynamic_window || decode_window <= 0) {
        return 0;
    }
    if (slab_widths.empty()) {
        slab_widths = layer_width;
    }
    lookahead.drain();
    drain_prefill_workers(true);
    release_pf_delta_pool();
    std::vector<int32_t> cand;
    for (size_t il = 0; il < layers.size(); ++il) {
        if (layers[il].enabled && window_arenas[il] && !fallback_active[il] && layer_width[il] > fbw) {
            cand.push_back((int32_t) il);
        }
    }
    if (cand.empty()) {
        return 0;
    }
    sort_cold_windows(cand, false);
    arena_set created;
    staged_layers staged;
    std::vector<int32_t> reused;
    auto widths = layer_width;
    try {
        reused.reserve(cand.size());
        size_t freed_est = 0;
        for (int32_t il : cand) {
            if (!created.empty() && freed_est >= target_bytes) break;
            widths[(size_t) il] = fbw;
            auto & arena = created[il];
            auto it = std::find_if(fallback_pool.begin(), fallback_pool.end(),
                    [&](const auto & a) { return a && compatible_fallback(*a, (size_t) il); });
            const bool warm = it != fallback_pool.end();
            if (warm) {
                arena = std::move(*it);
                fallback_pool.erase(it);
                reused.push_back(il);
                const auto & L = model.layers[(size_t) il];
                const ggml_tensor * pf[4] = {
                    L.ffn_gate_up_exps, L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps
                };
                for (auto & e : arena->entries) {
                    if (e.fam < 0 || e.fam >= 4 || !pf[e.fam] || !e.t) {
                        throw std::runtime_error("missing fallback family");
                    }
                    e.il = (size_t) il;
                    const std::string name = std::string(ggml_get_name(pf[e.fam])) + ".dec";
                    ggml_set_name(e.t, name.c_str());
                }
            } else {
                arena = moe_window_arena::create(model, env, widths, prefetch_slots,
                                                 (size_t) il, (size_t) il + 1, false, true);
                if (!arena) throw std::runtime_error("empty fallback arena");
            }
            const size_t old_bytes = window_arenas[(size_t) il]->bytes;
            const size_t added = warm ? 0 : arena->bytes;
            if (old_bytes > added) freed_est += old_bytes - added;
        }
        staged = stage_window_layers(created, widths, prefetch_slots);
    } catch (const std::exception & e) {
        moe_log("decode-cache: slab pool release failed: %s; keeping old window", e.what());
        for (int32_t il : reused) {
            if (created.count(il) && created[il]) {
                fallback_pool.push_back(std::move(created[il]));
            }
        }
        return 0;
    }
    const size_t before = window_bytes;
    publish_pressure_layers(staged, created, widths, true);
    finalize_window_resize(*this);
    moe_log("decode-cache: slab-pool release %d layer(s) (warm_reused=%d) to %d slots, %.2f MiB freed",
            (int) staged.size(), (int) reused.size(), (int) fbw,
            (before > window_bytes ? before - window_bytes : 0) / 1024.0 / 1024.0);
    return before > window_bytes ? before - window_bytes : 0;
}



size_t llama_moe_slot_runtime::impl::restore_pool(size_t target_bytes) {
    if (slab_widths.empty()) {
        return 0;
    }
    arena_set created;
    staged_layers staged;
    auto widths = layer_width;
    try {
        size_t allocated = 0;
        for (size_t il = 0; il < layers.size(); ++il) {
            if (!fallback_active[il]) continue;
            if (target_bytes > 0 && allocated >= target_bytes) break;
            widths[il] = slab_widths[il];
            auto & arena = created[(int32_t) il];
            arena = moe_window_arena::create(model, env, widths, prefetch_slots,
                                             il, il + 1, false, true);
            if (!arena) throw std::runtime_error("empty restore arena");
            allocated += arena->bytes;
        }
        if (created.empty()) {
            return 0;
        }
        fallback_pool.reserve(fallback_pool.size() + created.size());
        staged = stage_window_layers(created, widths, prefetch_slots);
    } catch (const std::exception & e) {
        moe_log("decode-cache: slab pool restore failed: %s; keeping fallback windows", e.what());
        return 0;
    }
    const size_t before = window_bytes;
    publish_pressure_layers(staged, created, widths, false);
    for (const auto & kv : staged) {
        fallback_pool.push_back(std::move(fallback_active[kv.first]));
    }
    // Safety cap on idle pool bytes (default 512 MiB or configured budget).
    size_t pool_bytes_total = 0;
    for (auto & a : fallback_pool) if (a) pool_bytes_total += a->bytes;
    const size_t pool_cap = pool_budget_bytes ? pool_budget_bytes : ((size_t) 512 << 20);
    while (pool_bytes_total > pool_cap && !fallback_pool.empty()) {
        pool_bytes_total -= fallback_pool.back()->bytes;
        fallback_pool.pop_back();
    }
    if (pool_target_depth > 0) {
        while ((int32_t) fallback_pool.size() > pool_target_depth) {
            fallback_pool.pop_back();
        }
    }
    finalize_window_resize(*this);
    moe_log("decode-cache: slab-pool restore %d layer(s), %.2f MiB active",
            (int) staged.size(), window_bytes / 1024.0 / 1024.0);
    return before < window_bytes ? window_bytes - before : 0;
}



/// Grow the idle fallback pool up to target depth (bounded by pool_budget_bytes).
size_t llama_moe_slot_runtime::impl::grow_pool_to(int32_t target) {
    if (!pool_enabled() || !dynamic_window || decode_window <= 0 ||
            target <= (int32_t) fallback_pool.size()) {
        return 0;
    }
    const int32_t fbw = fallback_width_env();
    std::vector<size_t> active;
    for (size_t il = 0; il < layers.size(); ++il) {
        if (layers[il].enabled && layer_width[il] > fbw) {
            active.push_back(il);
        }
    }
    if (active.empty()) {
        return 0;
    }
    size_t total = 0;
    for (const auto & a : fallback_pool) {
        if (a) total += a->bytes;
    }
    size_t added = 0;
    std::vector<int32_t> widths(layers.size(), fbw);
    while ((int32_t) fallback_pool.size() < target) {
        const size_t il = active[fallback_pool.size() % active.size()];
        try {
            auto a = moe_window_arena::create(model, env, widths, prefetch_slots,
                                              il, il + 1, false, true);
            if (!a) break;
            if (pool_budget_bytes > 0 &&
                    (total >= pool_budget_bytes || a->bytes > pool_budget_bytes - total)) {
                pool_target_depth = (int32_t) fallback_pool.size();
                break;
            }
            fallback_pool.push_back(std::move(a));
            added += fallback_pool.back()->bytes;
            total += fallback_pool.back()->bytes;
        } catch (const std::exception & e) {
            moe_log("decode-cache: slab pool allocation failed: %s", e.what());
            break;
        }
    }
    if (added > 0) {
        recompute_window_bytes();
        moe_log("decode-cache: slab pool prealloc %zu x %d slots, %.2f MiB",
                fallback_pool.size(), (int) fbw, total / 1024.0 / 1024.0);
    }
    return added;
}



size_t llama_moe_slot_runtime::impl::release_with_fallback(size_t target_bytes) {
    if (pool_enabled()) {
        return release_pool(target_bytes);
    }
    const int32_t fbw = fallback_width_env();
    if (fbw <= 0 || !dynamic_window || decode_window <= 0) {
        return 0;
    }
    if (slab_widths.empty()) {
        slab_widths = layer_width;
    }
    lookahead.drain();
    drain_prefill_workers(true);
    release_pf_delta_pool();
    std::vector<int32_t> cand;
    for (int32_t g = 0; g < (int32_t) window_arenas.size(); ++g) {
        if (!window_arenas[(size_t) g]) continue;
        for (size_t il = group_begin(g); il < group_end(g); ++il) {
            if (layers[il].enabled && layer_width[il] > fbw) {
                cand.push_back(g);
                break;
            }
        }
    }
    if (cand.size() < 2) {
        return 0;
    }
    sort_cold_windows(cand, true);
    auto widths = layer_width;
    size_t net_est = 0;
    int32_t n_groups = 0;
    for (int32_t g : cand) {
        // Always leave at least one group on its original plan.
        if ((size_t) n_groups + 1 >= cand.size() || (n_groups > 0 && net_est >= target_bytes)) {
            break;
        }
        for (size_t il = group_begin(g); il < group_end(g); ++il) {
            if (!layers[il].enabled || widths[il] <= fbw) continue;
            net_est += layer_window_bytes_per_slot(il) * (size_t) (widths[il] - fbw);
            widths[il] = fbw;
        }
        ++n_groups;
    }
    for (auto & w : widths) {
        w = std::max(0, w - prefetch_slots);
    }
    const size_t before = window_bytes;
    const bool ok = resize_decode_window_layers(widths);
    if (!ok) {
        moe_log("decode-cache: slab fallback shrink failed; keeping old window");
        return 0;
    }
    const size_t after = window_bytes;
    const size_t freed = before > after ? before - after : 0;
    moe_log("decode-cache: slab-fallback release %d group(s) to %d slots, %.2f MiB freed",
            (int) n_groups, (int) fbw, freed / 1024.0 / 1024.0);
    if (moe_resize_profile()) {
        moe_profile_log("{\"ev\":\"slab-fallback-release\",\"groups\":%d,\"fallback_width\":%d,"
                        "\"bytes_freed\":%zu,\"window_bytes\":%zu,\"generation\":%llu}",
                        (int) n_groups, (int) fbw, freed, window_bytes,
                        (unsigned long long) window_generation);
    }
    return freed;
}



size_t llama_moe_slot_runtime::impl::restore_from_fallback(size_t target_bytes) {
    if (pool_enabled()) {
        return restore_pool(target_bytes);
    }
    if (!dynamic_window || decode_window <= 0 || slab_widths.empty() || slab_widths == layer_width) {
        return 0;
    }
    auto widths = slab_widths;
    for (auto & w : widths) {
        w = std::max(0, w - prefetch_slots);
    }
    const size_t before = window_bytes;
    const bool ok = resize_decode_window_layers(widths);
    if (!ok) {
        return 0;
    }
    const size_t after = window_bytes;
    const size_t alloc = after > before ? after - before : 0;
    moe_log("decode-cache: slab-fallback restore %.2f MiB allocated", alloc / 1024.0 / 1024.0);
    if (moe_resize_profile()) {
        moe_profile_log("{\"ev\":\"slab-fallback-restore\",\"bytes_alloc\":%zu,"
                        "\"window_bytes\":%zu,\"generation\":%llu}",
                        alloc, window_bytes, (unsigned long long) window_generation);
    }
    return alloc;
}



/// P3 控制器：应用层（Android onTrimMemory）每次回调调用一次。
/// low/high/need 单位 MB；返回 >0 = 释放字节，<0 = 新分配字节（取负），0 = 无动作。
/// 内部有 cooldown 与 hysteresis；失败/无需动作返回 0。
/// Reclaim up to `count` physical growth backings under global memory pressure.
/// Picks the coldest eligible backings (fewest live experts, oldest access age),
/// unbinds their layer chunks, and physically trims each freed backing.
/// Never throws on unexpected pool state; returns total bytes freed.
int64_t llama_moe_slot_runtime::impl::reclaim_growth_pages(int count) {
    lookahead.drain();
    drain_prefill_workers(true);
    release_pf_delta_pool();
    chunk_paging_refresh();
    const int before = chunk_pool_alive;
    struct page {
        int idx, live = 0;
        uint64_t age = 0;
        bool eligible = true;
        std::vector<std::pair<int,int>> bindings;
    };
    std::vector<page> pages;
    for (size_t i = 0; i < chunk_pool.size(); ++i) {
        auto & pc = chunk_pool[i];
        if (!pc.buf || !pc.slots || !pc.slots->bindings) continue;
        page v{(int)i, 0, 0, true, {}};
        for (int il : chunk_paging_layers) {
            auto & st = layers[(size_t)il];
            for (int g = pager->base_chunks(); g < pager->chunks_per_layer(); ++g) {
                if (chunk_pool_ledger.owner_at(il,g) != (int)i) continue;
                v.bindings.emplace_back(il,g);
                v.eligible &= pager->can_free(chunk_paging_pl(il), g, chunk_paging_age);
                for (int off = 0; off < st.k8_group_width; ++off) {
                    const int slot = g*st.k8_group_width+off, e = st.slot_to_expert[(size_t)slot];
                    if (e < 0) { if (e == kSlotPending) v.eligible = false; continue; }
                    if (st.pinned_experts[(size_t)e]) v.eligible = false;
                    ++v.live;
                    v.age += st.slot_age[(size_t)slot];
                }
            }
        }
        if (v.eligible && !v.bindings.empty()) pages.push_back(std::move(v));
    }
    std::sort(pages.begin(),pages.end(),[](const page & a,const page & b) {
        return std::tie(a.live,a.age,a.idx)<std::tie(b.live,b.age,b.idx);
    });
    int dropped = 0;
    size_t freed = 0;
    bool stopped = false;
    for (int i = 0; i < count && (size_t)i < pages.size() && !stopped; ++i) {
        auto & v = pages[(size_t)i];
        for (auto binding : v.bindings) {
            const int il = binding.first, g = binding.second;
            auto & st = layers[(size_t)il];
            std::lock_guard<std::mutex> lock(st.mutex);
            for (int off = 0; off < st.k8_group_width; ++off) {
                const int src = g * st.k8_group_width + off;
                if (st.slot_to_expert[(size_t)src] >= 0) {
                    ++dropped;
                }
            }
            if (!k8_release_pool_chunk(il, g)) {
                stopped = true;
                break;
            }
        }
        if (stopped) {
            break;
        }
        if (chunk_pool_ledger.free.empty() || chunk_pool_ledger.free.back() != v.idx) {
            moe_log("chunk-pool: reclaim_growth_pages expected freed backing idx=%d (free=%zu), stopping trim",
                    v.idx, chunk_pool_ledger.free.size());
            break;
        }
        const size_t n = trim_chunk_pool_one(v.idx);
        if (!n) {
            break;
        }
        freed += n;
    }
    if (dropped > 0 || freed > 0) {
        mark_all_stage2_tables_dirty();
    }
    chunk_pool_target = chunk_pool_alive;
    sync_pool_group_targets_to_alive();
    sync_pool_pager_budget();
    moe_log("chunk-pool: reclaim_growth_pages before=%d after=%d bytes=%zu dropped=%d",
            before, chunk_pool_alive, freed, dropped);
    return (int64_t) freed;
}



size_t llama_moe_slot_runtime::impl::current_pressure_target() const {
    if (!chunk_paging) return window_bytes;
    const int32_t target_budget = chunk_paging_full_budget_chunks > 0
            ? chunk_paging_full_budget_chunks : chunk_paging_budget_chunks;
    return llama_moe::pool_pressure_full_bytes(chunk_paging_pool_chunks_eff,
            pager->n_layers() * pager->base_chunks(), chunk_pool_target,
            chunk_paging_chunk_bytes, chunk_paging_full_bytes, target_budget);
}



/// Restore the per-layer window metadata that drop_decode_window_locked()
/// zeroed while the shared bank was active.  The pager addresses slots by the
/// restored layer width, so both slot arrays must cover the whole window; a
/// zero window_width also makes prefill_warm_rows() compute a negative cache
/// capacity and silently disables prompt-tail warming.
void llama_moe_slot_runtime::impl::restore_layer_window_layout() {
    invalidate_all_dsp_fastpath();
    for (size_t il = 0; il < layers.size(); ++il) {
        auto & st = layers[il];
        if (!st.enabled || il >= layer_width.size()) {
            continue;
        }
        const int32_t w = layer_width[il];
        if (w <= 0) {
            continue;
        }
        std::lock_guard<std::mutex> lk(st.mutex);
        st.window_start = 0;
        st.window_width = w;
        const size_t capacity = (size_t) std::max(n_slots, w);
        st.slot_to_expert.assign(capacity, kSlotFree);
        st.slot_age.assign(capacity, 0);
    }
}



void llama_moe_slot_runtime::impl::init_global_slot_pool() {
    if (!shared_bank || first_moe_layer < 0 || matmul_split || has_k8_split() ||
            env.chunk_paging_enabled() || model.moe_shared_decode()) {
        throw std::runtime_error("baseless pool requires the shared bank and exclusive ownership of decode caching");
    }
    packed_stride = layers[first_moe_layer].tiled.stride;
    for (const auto & layer : layers) {
        if (layer.enabled && (!packed_stride || layer.tiled.stride != packed_stride))
            throw std::runtime_error("baseless pool requires equal packed expert strides");
    }
    const uint32_t width = env.chunk_slots(true);
    if (packed_stride > SIZE_MAX / width) throw std::runtime_error("expert chunk size overflow");
    packed_chunk_bytes = packed_stride * width;
    if (env.baseless_reserve) packed_reserve_slots = width;
    packed_limit = env.chunk_pool_chunks(true);
    const int budget_mb = env.chunk_budget_mb();
    if (budget_mb) packed_limit = std::min(packed_limit, (size_t(budget_mb) << 20) / packed_chunk_bytes);
    packed_target = packed_auto_target = packed_limit;
    packed_high_mb = env.chunk_grow_high_mb();
    packed_low_mb = env.chunk_shrink_low_mb();
    if (packed_low_mb >= packed_high_mb) throw std::runtime_error("baseless pool needs distinct low and high memory watermarks");
    global_slots = std::make_unique<llama_moe::global_slot_pool>(width);
    if (env.baseless_direct) init_direct_chunks();
    direct_prefetch = direct_buft && lookahead.enabled && env.baseless_prefetch;
    if (!direct_prefetch) lookahead.stop();
    lookahead.window_mode = direct_prefetch;
    prefetch_slots = decode_window = 0;
    window_max_rows = 1;
    moe_log("baseless-pool: bank=%d slots/chunk=%u bytes/chunk=%zu limit=%zu", n_slots, width, packed_chunk_bytes, packed_limit);
}



void llama_moe_slot_runtime::impl::init_direct_chunks() {
    if (!model.acquire_moe_shared_bank()) throw std::runtime_error("expert bank already in use");
    shared_decode_owner.reset(&model);
    for (auto & layer : layers) {
        if (layer.enabled) for (auto & b : layer.bindings) route_tables.emplace(b.tensor, nullptr);
    }
    direct_buft = ggml_backend_buffer_get_type(layers[first_moe_layer].bindings.front().tensor->buffer);
    auto reg = ggml_backend_dev_backend_reg(ggml_backend_buft_get_device(direct_buft));
    auto bind = (bool (*)(ggml_tensor *, ggml_tensor *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_chunk_routes_bind");
    chunk_fd = (int (*)(ggml_backend_buffer_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_chunk_fd");
    if (!bind || !chunk_fd) throw std::runtime_error("Hexagon chunk route backend required");
    route_ctx.reset(ggml_init({ggml_tensor_overhead() * (1 + route_tables.size()), nullptr, true}));
    if (!route_ctx) throw std::bad_alloc();
    for (auto & kv : route_tables) {
        kv.second = ggml_new_tensor_2d(route_ctx.get(), GGML_TYPE_I32, 2, std::min<int64_t>(kv.first->ne[2], 256));
    }
    route_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(route_ctx.get(), direct_buft));
    if (!route_buf) throw std::bad_alloc();
    for (auto & kv : route_tables) {
        memset(kv.second->data, 0xff, ggml_nbytes(kv.second));
        if (!bind(kv.first, kv.second)) throw std::runtime_error("expert bank route binding failed");
    }
    for (auto & layer : layers) {
        if (!layer.enabled) continue;
        for (auto & b : layer.bindings) b.chunk_routes = route_tables.at(b.tensor);
    }
}



namespace {
thread_local const void * g_tls_direct_eval_owner = nullptr;
}

const llama_moe_slot_runtime::impl * llama_moe_slot_runtime::impl::set_direct_eval_thread(
        const impl * owner) noexcept {
    const impl * prev = static_cast<const impl *>(g_tls_direct_eval_owner);
    g_tls_direct_eval_owner = owner;
    return prev;
}

bool llama_moe_slot_runtime::impl::is_direct_eval_thread() const noexcept {
    return g_tls_direct_eval_owner == static_cast<const void *>(this);
}

void llama_moe_slot_runtime::impl::release_graph_pins_locked() {
    for (auto loc : graph_pins) global_slots->unpin(loc);
    graph_pins.clear();
}



void llama_moe_slot_runtime::impl::begin_direct_layer(const layer_state & state, int rows, int experts_per_row) {
    std::lock_guard<std::mutex> lock(packed_mutex);
    release_graph_pins_locked();
    const int route_slots = std::min<int>(256, n_slots);
    direct_small = rows > 0 && rows <= 8 && (n_slots <= route_slots || experts_per_row <= route_slots / rows);
    if (direct_small) {
        // Top up one chunk at a layer boundary on the main graph-eval thread,
        // before I/O workers reserve slots.
        if (global_slots->available() < packed_reserve_slots) grow_packed_chunk(now_ns(), /*can_sync_dsp=*/true);
        for (auto & b : state.bindings) {
            auto * table = b.chunk_routes;
            memset(table->data, 0xff, ggml_nbytes(table));
        }
    }
}



// Fill a directory node that the caller reserved *before* creating any DSP
// mapping. A failed map rollback only marks the node in place; the caller
// erases it when ext_unmap confirms the mapping is gone, and keeps it
// quarantined otherwise so packed_pressure() can retry.
//
// Invariant (Hexagon DSP quiesce):
//   - Only the main graph-eval thread (`can_sync_dsp == true`) may synchronize
//     the target buffer's DSP session (`procs.buffer_sync`) before calling
//     `procs.ext_prepare()`.
//   - Worker/background threads (`io_pool`, `lookahead`, `prewarm`) pass
//     `can_sync_dsp == false` and fail closed here without invoking
//     `ext_prepare()` mid-graph.
bool llama_moe_slot_runtime::impl::allocate_packed_chunk(packed_chunk & chunk, bool can_sync_dsp) {
    const auto action = llama_moe::decide_direct_chunk_prepare(
            direct_buft != nullptr, direct_growth_failed, can_sync_dsp);
    if (action == llama_moe::direct_chunk_prepare_action::cpu_alloc) {
        chunk.data.reset(new (std::nothrow) uint8_t[packed_chunk_bytes]);
        return bool(chunk.data);
    }
    if (action != llama_moe::direct_chunk_prepare_action::sync_then_ext_prepare) {
        return false;
    }
    chunk.buffer.reset(ggml_backend_buft_alloc_buffer(direct_buft, packed_chunk_bytes));
    if (!chunk.buffer) {
        ++packed_backing_failures;
        return false;
    }
    ggml_backend_buffer_set_usage(chunk.buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const auto procs = lookup_fixedva_procs(chunk.buffer.get());
    if (procs.buffer_sync && !procs.buffer_sync(chunk.buffer.get())) {
        ++packed_mapping_failures;
        chunk.buffer.reset();
        return false;
    }
    if (procs.ext_prepare && procs.ext_prepare(chunk.buffer.get())) {
        chunk.fd = chunk_fd(chunk.buffer.get());
        if (chunk.fd >= 0) return true;
        ++packed_fd_failures;
    } else {
        ++packed_mapping_failures;
    }
    if (!procs.ext_unmap || !procs.ext_unmap(chunk.buffer.get())) {
        chunk.quarantined = true;
        direct_growth_failed = true;
        moe_log("baseless-direct: quarantined backing after unconfirmed map rollback");
    }
    return false;
}



// attach() publishes the slot directory only after all of its allocations
// succeeded, so a failure leaves an unattached backing here. Confirm that
// the DSP mapping is gone before freeing it; otherwise retain the allocation
// as quarantined so packed_pressure() can retry the unmap.
void llama_moe_slot_runtime::impl::discard_unattached_packed_chunk(std::unordered_map<uint32_t, packed_chunk>::iterator it) {
    packed_chunk & chunk = it->second;
    if (chunk.buffer) {
        const auto procs = lookup_fixedva_procs(chunk.buffer.get());
        if (!procs.ext_unmap || !procs.ext_unmap(chunk.buffer.get())) {
            chunk.quarantined = true;
            direct_growth_failed = true;
            moe_log("baseless-direct: quarantined unattached chunk %u after pool attach failure", it->first);
            return;
        }
    }
    packed_chunks.erase(it);
}



void llama_moe_slot_runtime::impl::grow_packed_chunk(int64_t locked, bool can_sync_dsp) {
    // Worker/background threads must never issue DSP ext_prepare mid-graph or
    // pollute the main thread's growth backoff timer.
    if (direct_buft && !can_sync_dsp) {
        return;
    }
    if (packed_chunks.size() < std::min(packed_target, packed_auto_target) && locked >= packed_growth_retry_ns) {
        const int64_t required_kib = int64_t(packed_high_mb) * 1024 +
                                     int64_t((packed_chunk_bytes + 1023) / 1024);
        const bool enough_memory = pressure_read_avail_kb() >= required_kib;
        if (!enough_memory) {
            ++packed_growth_low_memory;
            // A persistent mapping limit can outlast many expert misses.
            // Keep polling low-memory rejection at the normal 100 ms cadence.
            packed_growth_retry_ns = now_ns() + 100000000LL;
            return;
        }
        const int64_t start_us = ggml_time_us();
        // Reserve the hash node before any DSP mapping. If this allocation
        // fails there is no mapped backing to unwind: fall back to the bank
        // and retry later, exactly like a normal allocation failure.
        auto inserted = packed_chunks.end();
        if (!llama_moe::reserve_packed_directory_node(packed_chunks, packed_next_id, inserted)) {
            packed_growth_alloc_us += ggml_time_us() - start_us;
            ++packed_growth_alloc_failures;
            const unsigned shift = packed_allocation_backoff;
            packed_growth_retry_ns = now_ns() + (100000000LL << shift);
            packed_allocation_backoff = std::min(shift + 1, 3u);
            return;
        }
        const uint32_t id = inserted->first;
        bool allocated = false;
        try {
            allocated = allocate_packed_chunk(inserted->second, can_sync_dsp);
        } catch (...) {
            // allocate_packed_chunk only throws on unexpected backend
            // failures; quarantine any mapping it may have already created.
            packed_growth_alloc_us += ggml_time_us() - start_us;
            discard_unattached_packed_chunk(inserted);
            throw;
        }
        packed_growth_alloc_us += ggml_time_us() - start_us;
        if (allocated) {
            packed_allocation_backoff = 0;
            ++packed_next_id;
            try {
                global_slots->attach(id);
            } catch (const std::bad_alloc &) {
                // The backing is valid but the pool could not publish it.
                // Roll the directory entry back; a failed DSP unmap keeps it
                // quarantined instead of freeing mapped memory.
                ++packed_growth_alloc_failures;
                discard_unattached_packed_chunk(inserted);
                packed_growth_retry_ns = now_ns() + 100000000LL;
                packed_allocation_backoff = 1;
            } catch (...) {
                discard_unattached_packed_chunk(inserted);
                throw;
            }
        } else {
            ++packed_growth_alloc_failures;
            if (inserted->second.quarantined) {
                // Keep the published node and its mapped bytes so
                // packed_pressure() can retry the unmap. Consume the id like
                // the old in-place quarantine path did.
                ++packed_next_id;
            } else {
                packed_chunks.erase(inserted);
            }
            const unsigned shift = packed_allocation_backoff;
            packed_growth_retry_ns = now_ns() + (100000000LL << shift);
            packed_allocation_backoff = std::min(shift + 1, 3u);
        }
    }
}



bool llama_moe_slot_runtime::impl::acquire_packed_slot(
        llama_moe::global_slot_pool::location & loc, int64_t locked, bool can_sync_dsp) {
    if (!global_slots->available()) grow_packed_chunk(locked, can_sync_dsp);
    return global_slots->acquire(loc);
}



bool llama_moe_slot_runtime::impl::reserve_direct_read(direct_read & read, struct iovec * iov, size_t count, bool allow_growth) {
    size_t bytes = 0;
    for (size_t i = 0; i < count; ++i) {
        if (iov[i].iov_len > packed_stride - bytes) return false;
        bytes += iov[i].iov_len;
    }
    std::lock_guard<std::mutex> lock(packed_mutex);
    // Only main-thread demand callbacks may synchronize DSP and prepare a new
    // mapping. Prefetch and I/O worker threads use existing chunks only.
    if (allow_growth) {
        if (!acquire_packed_slot(read.loc, now_ns(), is_direct_eval_thread())) return false;
    } else if (!global_slots->acquire(read.loc)) {
        return false;
    }
    read.pending = true;
    auto & chunk = packed_chunks.at(read.loc.chunk);
    auto * ptr = (uint8_t *) ggml_backend_buffer_get_base(chunk.buffer.get()) + packed_stride * read.loc.offset;
    for (size_t i = 0; i < count; ++i) {
        iov[i].iov_base = ptr;
        ptr += iov[i].iov_len;
    }
    return true;
}



lookahead_expert_prefetch::read_result llama_moe_slot_runtime::impl::prefetch_direct_expert(int layer, int expert) {
    using result = lookahead_expert_prefetch::read_result;
    auto & state = layers.at(layer);
    const auto & tiled = state.tiled;
    if (expert < 0 || expert >= n_expert || (size_t) expert >= state.expert_to_pos.size() || !tiled.stride) {
        return result::skipped;
    }
    const int32_t expert_pos = state.expert_to_pos[(size_t) expert];
    if (expert_pos < 0 || expert_pos >= n_expert ||
            (tiled.index && !tiled.index->materialized.empty() &&
             !tiled.index->materialized.at((size_t) expert_pos))) {
        return result::skipped;
    }
    {
        std::lock_guard<std::mutex> lock(packed_mutex);
        if (global_slots->contains(layer, expert)) return result::skipped;
    }
    struct iovec spans[8];
    const size_t count = state.pack_order.size();
    if (!count || count > 8) return result::skipped;
    for (size_t i = 0; i < count; ++i) spans[i] = {nullptr, state.bindings[state.pack_order[i]].tiled_bytes};
    direct_read incoming{*this};
    if (!reserve_direct_read(incoming, spans, count, false)) return result::skipped;
    const size_t offset = (size_t) expert_pos * tiled.stride;
    readv_span(tiled.path, offset, spans, (int) count);
    if (tiled.index && verify_crc_enabled()) {
        if (need_crc_verify(layer, expert)) {
            const int64_t crc0 = now_ns();
            uint32_t crc = 0;
            for (size_t i = 0; i < count; ++i) crc = llama_moe_expert_crc32(crc, spans[i].iov_base, spans[i].iov_len);
            stats.crc_ns.fetch_add(now_ns() - crc0, std::memory_order_relaxed);
            stats.crc_reads.fetch_add(1, std::memory_order_relaxed);
            if (crc != tiled.index->checksums.at((size_t) expert_pos)) return result::discarded;
            note_crc_verified(layer, expert);
        } else {
            stats.crc_skipped.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (verify_slot_enabled() && !verify_slot_bytes(tiled.path, offset, spans, (int) count)) return result::discarded;
    std::lock_guard<std::mutex> lock(packed_mutex);
    if (global_slots->contains(layer, expert)) return result::discarded;
    global_slots->publish(incoming.loc, layer, expert);
    packed_chunks.at(incoming.loc.chunk).last_use = ++packed_clock;
    incoming.pending = false;
    ++packed_prefetched;
    return result::published;
}



void llama_moe_slot_runtime::impl::publish_direct_route(int layer, int slot, uint32_t offset, const packed_chunk & chunk) {
    auto & state = layers[layer];
    for (size_t family : state.pack_order) {
        const auto & binding = state.bindings[family];
        auto * table = binding.chunk_routes;
        if (slot < 0 || slot >= table->ne[1]) throw std::runtime_error("direct expert route out of bounds");
        auto * pair = (int32_t *) table->data + 2 * slot;
        pair[0] = chunk.fd;
        pair[1] = (int32_t) offset;
        offset += binding.tiled_bytes;
    }
}



void llama_moe_slot_runtime::impl::route_resident_experts(int layer, std::vector<pending_install> & pending) {
    const auto & state = layers[layer];
    if (verify_slot_enabled() || (state.tiled.index && verify_crc_enabled())) return;
    std::lock_guard<std::mutex> lock(packed_mutex);
    graph_pins.reserve(graph_pins.size() + pending.size());
    pending.erase(std::remove_if(pending.begin(), pending.end(), [&](const pending_install & request) {
        llama_moe::global_slot_pool::location loc;
        if (!global_slots->find(layer, request.expert, loc)) return false;
        auto & chunk = packed_chunks.at(loc.chunk);
        global_slots->pin(loc);
        graph_pins.push_back(loc);
        chunk.last_use = ++packed_clock;
        publish_direct_route(layer, request.slot, packed_stride * loc.offset, chunk);
        ++direct_hits;
        ++packed_hits;
        return true;
    }), pending.end());
}



void llama_moe_slot_runtime::impl::finish_direct_read(direct_read & read, int layer, int expert, int slot) {
    std::lock_guard<std::mutex> lock(packed_mutex);
    llama_moe::global_slot_pool::location resident;
    if (direct_prefetch && global_slots->find(layer, expert, resident)) {
        global_slots->cancel(read.loc);
        read.loc = resident;
    } else {
        global_slots->publish(read.loc, layer, expert);
    }
    read.pending = false;
    graph_pins.push_back(read.loc);
    global_slots->pin(read.loc);
    auto & chunk = packed_chunks.at(read.loc.chunk);
    chunk.last_use = ++packed_clock;
    publish_direct_route(layer, slot, packed_stride * read.loc.offset, chunk);
}



// Each slot stores all families in the tiled-file order. Miss I/O takes place
// outside the directory lock, and publication follows CRC verification.
bool llama_moe_slot_runtime::impl::packed_slot_copy(int layer, int expert, int bank_slot, struct iovec * iov, size_t count, bool store) {
    const int64_t entered = now_ns();
    std::unique_lock<std::mutex> lock(packed_mutex);
    const int64_t locked = now_ns();
    packed_wait_ns += locked - entered;
    llama_moe::global_slot_pool::location loc;
    bool hit = global_slots->find(layer, expert, loc);
    if (!store) {
        if (!hit) { ++packed_misses; return false; }
        ++packed_hits;
    } else {
        if (hit) return true;
        if (!acquire_packed_slot(loc, locked, is_direct_eval_thread())) return false;
    }
    auto & chunk = packed_chunks.at(loc.chunk);
    auto * base = chunk.buffer ? (uint8_t *) ggml_backend_buffer_get_base(chunk.buffer.get()) : chunk.data.get();
    auto * dest = base + packed_stride * loc.offset;
    size_t total = 0;
    for (size_t i = 0; i < count; ++i) {
        if (iov[i].iov_len > packed_stride - total) {
            if (store) global_slots->cancel(loc);
            throw std::runtime_error("packed expert exceeds physical slot stride");
        }
        total += iov[i].iov_len;
    }
    if (!store) global_slots->pin(loc);
    chunk.last_use = ++packed_clock;
    if (!store && direct_buft && direct_small) {
        graph_pins.push_back(loc);
        publish_direct_route(layer, bank_slot, packed_stride * loc.offset, chunk);
        for (size_t i = 0; i < count; ++i) {
            iov[i].iov_base = dest;
            dest += iov[i].iov_len;
        }
        ++direct_hits;
        return true;
    }
    lock.unlock();
    const int64_t copy_start = now_ns();
    for (size_t i = 0; i < count; ++i) {
        if (store) memcpy(dest, iov[i].iov_base, iov[i].iov_len);
        else memcpy(iov[i].iov_base, dest, iov[i].iov_len);
        dest += iov[i].iov_len;
    }
    const int64_t copy_end = now_ns();
    lock.lock();
    packed_wait_ns += now_ns() - copy_end;
    (store ? packed_store_ns : packed_restore_ns) += copy_end - copy_start;
    if (store) {
        llama_moe::global_slot_pool::location other;
        if (global_slots->find(layer, expert, other)) global_slots->cancel(loc);
        else global_slots->publish(loc, layer, expert);
    } else {
        global_slots->unpin(loc);
    }
    return true;
}



int64_t llama_moe_slot_runtime::impl::packed_pressure(long avail_kb, int32_t low_mb, int64_t high_mb, size_t & target, bool synchronized) {
    std::lock_guard<std::mutex> lock(packed_mutex);
    if (synchronized) release_graph_pins_locked();
    size_t released = 0;
    bool dsp_synced = false;
    auto ensure_dsp_synced = [&](ggml_backend_buffer_t buf, const fixedva_procs & procs) -> bool {
        if (dsp_synced || !procs.buffer_sync) return true;
        if (!procs.buffer_sync(buf)) return false;
        dsp_synced = true;
        return true;
    };
    if (direct_growth_failed && synchronized) {
        direct_growth_failed = false;
        for (auto it = packed_chunks.begin(); it != packed_chunks.end();) {
            if (!it->second.quarantined) { ++it; continue; }
            const auto buf = it->second.buffer.get();
            const auto procs = lookup_fixedva_procs(buf);
            if (ensure_dsp_synced(buf, procs) && procs.ext_unmap && procs.ext_unmap(buf)) {
                it = packed_chunks.erase(it);
                released += packed_chunk_bytes;
            } else {
                direct_growth_failed = true;
                ++it;
            }
        }
    }
    if (avail_kb >= high_mb * 1024) target = packed_limit;
    if (avail_kb >= int64_t(low_mb) * 1024) return released;
    const size_t deficit = size_t(int64_t(low_mb) * 1024 - avail_kb) * 1024;
    while (!packed_chunks.empty() && released < deficit) {
        auto it = packed_chunks.end();
        for (auto candidate = packed_chunks.begin(); candidate != packed_chunks.end(); ++candidate) {
            if ((it == packed_chunks.end() || candidate->second.last_use < it->second.last_use) &&
                    global_slots->can_detach(candidate->first)) it = candidate;
        }
        if (it == packed_chunks.end()) break;
        if (it->second.buffer) {
            auto buf = it->second.buffer.get();
            const auto procs = lookup_fixedva_procs(buf);
            if (!ensure_dsp_synced(buf, procs) || !procs.ext_unmap || !procs.ext_unmap(buf)) {
                // Keep the allocation alive and invalidate every cache key
                // before returning. A partial unmap cannot serve any hits.
                direct_growth_failed = true;
                it->second.quarantined = true;
                global_slots->detach(it->first);
                moe_log("baseless-direct: quarantined chunk %u after unconfirmed unmap", it->first);
                continue;
            }
        }
        global_slots->detach(it->first);
        packed_chunks.erase(it);
        released += packed_chunk_bytes;
    }
    if (released) {
        packed_allocation_backoff = 0;
        packed_growth_retry_ns = 0;
    }
    if (released) moe_log("baseless-pool: reclaimed_bytes=%zu remaining_chunks=%zu available_kib=%ld",
                          released, packed_chunks.size(), avail_kb);
    target = packed_chunks.size();
    return released;
}



void llama_moe_slot_runtime::impl::sample_packed_pressure() {
    const int64_t now = now_ns();
    if (now < packed_next_sample_ns) return;
    packed_next_sample_ns = now + 100000000;
    const long avail = pressure_read_avail_kb();
    if (avail >= 0) packed_pressure(avail, packed_low_mb, packed_high_mb, packed_auto_target);
}



int64_t llama_moe_slot_runtime::impl::pressure_step(int32_t low_mb, int32_t high_mb, int32_t need_mb, int32_t cooldown_ms) {
    if (low_mb <= 0 || high_mb <= low_mb) {
        return 0;
    }
    const long avail_kb = pressure_read_avail_kb();
    if (avail_kb < 0) {
        return 0;
    }
    if (global_slots) {
        return packed_pressure(avail_kb, low_mb, int64_t(high_mb) + std::max(need_mb, 0), packed_target, true);
    }
    const int64_t now = pressure_now_us();
    if (!suspended_layer_width.empty()) {
        return restore_suspended_pressure(*this, avail_kb, high_mb, need_mb, cooldown_ms, now);
    }
    if (chunk_pool_share_slots && !was_window) return 0;
    if (pressure_full_bytes == 0) pressure_full_bytes = current_pressure_target();
    const long avail_mb = avail_kb / 1024;
    const int64_t cooldown_us = (int64_t) std::max(0, cooldown_ms) * 1000;
    // Quiesce in-flight lookahead, prefill workers, and async delta prealloc
    // before pressure/restore inspects chunk_pool_ledger; under low memory,
    // also reclaim any preallocated delta ION chunks immediately.
    if (avail_mb < low_mb) {
        lookahead.drain();
        drain_prefill_workers(true);
        release_pf_delta_pool();
    } else if (pf_delta_prealloc_active.load(std::memory_order_acquire)) {
        join_pf_delta_prealloc(/*cancel=*/true);
    }
    if (global_pressure) {
        // A quarantined backing remains mapped. Do not discard further
        // residents in this context after the backend has refused an unmap.
        if (!was_window || !chunk_pool_ledger.quarantined.empty() ||
                decode_active.load(std::memory_order_relaxed)) return 0;
        if (avail_mb < low_mb) {
            return execute_global_pressure_low(*this, avail_kb, low_mb, now, cooldown_us);
        }
        return execute_global_pressure_high(*this, avail_mb, high_mb, need_mb, now, cooldown_us);
    }
    // paging：window_bytes 是配置全窗口径（不随 chunk 增删变），恢复判据要用电
    // 当前实际映射字节，否则释放后永远看不到"低于满额"。
    const size_t current_bytes = chunk_paging ? chunk_paging_mapped_bytes : window_bytes;
    // 压力接近但还没到 low：若池深度不足，先在余量还在时预扩，保证真正
    // release 时零新分配（否则第一次会退化成分配 small window）。
    if (try_pregrow_fallback_pool(*this, avail_mb, low_mb, now, cooldown_us)) return 0;
    if (chunk_paging && pager) {
        paging_pressure_input in;
        in.avail_kb = avail_kb;
        in.low_mb = low_mb;
        in.high_mb = high_mb;
        in.need_mb = need_mb;
        in.current_bytes = current_bytes;
        in.pressure_full_bytes = pressure_full_bytes;
        in.pool_mode = chunk_paging_pool_chunks_eff > 0;
        in.full_budget = chunk_paging_full_budget_chunks > 0
                ? chunk_paging_full_budget_chunks : pager->budget();
        in.pager_budget = pager->budget();
        in.resident = pager->resident_chunks();
        in.base_total = pager->n_layers() * pager->base_chunks();
        in.shortage_sum = 0;
        for (int32_t pl = 0; pl < pager->n_layers(); ++pl) {
            in.shortage_sum += pager->pending_shortage(pl);
        }
        in.can_grow = pager->has_absent_any() && !chunk_paging_alloc_blocked;
        in.last_dir = chunk_paging_last_dir;
        in.shrink_low_explicit = chunk_paging_shrink_low_explicit;
        in.grow_high_explicit  = chunk_paging_grow_high_explicit;
        in.prealloc = chunk_paging_prealloc;
        in.chunk_bytes = chunk_paging_chunk_bytes;
        in.configured_watermarks = chunk_paging_watermarks;
        in.pool_state.alive = chunk_pool_alive;
        in.pool_state.target = chunk_pool_target;
        in.pool_state.floor = chunk_pool_floor;
        in.pool_state.free_entries = chunk_pool_ledger.free.size();
        in.pool_state.trim_enabled = chunk_paging_pool_trim;
        in.pool_state.decode_active = decode_active.load(std::memory_order_relaxed) != 0;
        in.pool_state.alloc_blocked = chunk_paging_alloc_blocked;
        const paging_pressure_plan plan = decide_paging_pressure(in);
        record_paging_pressure_plan(*this, plan, avail_kb, low_mb);
        llama_moe::pressure_gate_state gate_state;
        gate_state.next_release_us = pressure_next_release_us;
        gate_state.next_restore_us = pressure_next_restore_us;
        const auto gate = llama_moe::pressure_time_gate(now, gate_state,
                paging_motion_releases(plan.motion), paging_motion_restores(plan.motion));
        if (gate == llama_moe::pressure_gate::release) {
            return execute_paging_release(*this, plan, plan.motion, now, cooldown_us, avail_kb, gate_state);
        }
        if (gate == llama_moe::pressure_gate::hold) {
            // 判据要求变更但仍在冷却：本轮**不做任何映射变更**（既不释放也不
            // 增长）。只保留函数尾部的空闲池 trim（不动 chunk 常驻数）。
            pressure_high_since_us = 0;
        }
        if (gate == llama_moe::pressure_gate::restore) {
            return execute_paging_restore(*this, plan, high_mb, need_mb, avail_kb, now,
                    cooldown_ms, gate_state);
        }
        // d.v == hold：不改变 chunk 常驻数，继续走到池预扩/trim（只动空闲池）。
        if (current_bytes >= pressure_full_bytes) {
            return 0;
        }
    } else {
        // 非 paging 路径：统一走 llama_moe::decide_non_paging_pressure +
        // note_non_paging_{release,restore}_result，保持与 paging 同源的双向冷却语义。
        const int64_t rc = execute_non_paging_pressure(*this, avail_mb, low_mb, high_mb,
                need_mb, cooldown_ms, current_bytes, now, cooldown_us);
        if (rc != 0) return rc;
    }
    // 压力回落且无 active fallback：把预扩出来的多余池缓存缩回基线深度，
    // 降低下次无压时的常驻内存；下次接近压力仍可再 pre-grow。
    // 池缓存是未被任何层引用的空闲窗口，压力回落后即使窗口还没全部恢复也可以 trim。
    trim_idle_fallback_pool(*this, avail_mb, low_mb, now, cooldown_us);
    return 0;
}



/// P2（粗粒度 slab）：整组释放，只 free 不分配；至少保留一组以维持 window_mode。
/// **实验性、默认关闭**：释放后的层没有有效 decode 路径（bank 张量不是按 expert id
/// 直接索引的），见 exps/.../p2-feasibility.md；正确实现需要层内 slab（P2 正式版）。
size_t llama_moe_slot_runtime::impl::release_window_slabs(size_t target_bytes) {
    if (decode_active.load(std::memory_order_relaxed) != 0) {
        return 0;
    }
    if (chunk_pool_share_slots && !was_window) return 0;
    abort_all_decode_split();
    invalidate_all_dsp_fastpath();
    if (chunk_paging) {
        lookahead.drain();
        drain_prefill_workers(true);
        release_pf_delta_pool();
        size_t released = 0;
        for (;;) {
            size_t one = 0;
            if (chunk_paging_pool_chunks_eff > 0) {
                // 池模式：unassign 不还内存；公共 release 也只报物理 trim 字节。
                // dormant 模式不 unassign，只回收 free-list 空闲项。
                if (!chunk_paging_pool_dormant) {
                    (void) chunk_paging_free_next();
                }
                one = trim_chunk_pool_one();
            } else {
                one = chunk_paging_free_next();
            }
            if (one == 0) break;
            released += one;
            if (target_bytes == 0 || released >= target_bytes) break;
        }
        return released;
    }
    if (!k8_reclaim_layers.empty()) return k8_release_one();
    if (has_k8_split()) return 0;
    if (!slab_experiment_enabled() || !dynamic_window || decode_window <= 0) {
        return 0;
    }
    if (slab_widths.empty()) {
        slab_widths = layer_width;
    }
    if (fallback_width_env() > 0) {
        return release_with_fallback(target_bytes);
    }
    lookahead.drain();
    drain_prefill_workers(true);
    release_pf_delta_pool();
    std::vector<int32_t> cand;
    for (int32_t g = 0; g < (int32_t) window_arenas.size(); ++g) {
        if (window_arenas[(size_t) g]) {
            cand.push_back(g);
        }
    }
    if (cand.size() <= 1) {
        return 0;
    }
    sort_cold_windows(cand, true);
    size_t released = 0;
    int32_t n_groups = 0;
    for (int32_t g : cand) {
        if (target_bytes == 0) {
            if (n_groups >= 1) {
                break;           // target=0 = 只释放一个回收单位（组）
            }
        } else if (released >= target_bytes) {
            break;
        }
        if ((size_t) n_groups + 1 >= cand.size()) {
            break;               // 至少留一组
        }
        // task-44：fixed 组必须在 free arena 之前撤销 DSP 固定 VA 映射
        // （保留 reservation），否则 restore 用新 fd remap 同一 VA 会
        // fastrpc_mmap err 0x1a。unmap 失败时保留该组（不释放），避免
        // stale mapping；下一个安全点重试。
        if (!fixedva_unmap_group(g)) {
            moe_log("fixedva/release: group=%d unmap failed; keeping arena (no release)", (int) g);
            continue;
        }
        // task-48：非 fixed extended 组也显式 unmap（旧 backend 时 no-op）。
        extended_unmap_group(g);
        for (size_t il = group_begin(g); il < group_end(g); ++il) {
            if (!layers[il].enabled) {
                continue;
            }
            drop_layer_state_locked(il);
            clear_layer_dec_pointers(il);
            layer_width[il] = 0;
            layers[il].window_width = 0;
            layers[il].window_start = 0;
            layer_arena[il] = -1;
            layers[il].slab_released = true;
            if (il < layer_generation.size()) {
                ++layer_generation[il];
            }
        }
        // R1 严格顺序：lookahead.drain() 已在上方完成 → 不再有 load/prefetch；
        // 这些层已标 slab_released + dec 指针清空 + width=0（loads 跳过）后才做
        // 物理 unmap/free；free 失败不可回滚，必须保持 slab_released 并走 bank/
        // 错误路径，绝不把任何 slot 重新绑到已释放的 backing。
        for (size_t il = group_begin(g); il < group_end(g); ++il) {
            if (layers[il].enabled && !layers[il].slab_released) {
                moe_log("fixedva/R1: group=%d layer=%zu released without slab_released marker",
                        (int) g, il);
            }
        }
        if (fixedva_res.count(g)) {
            moe_log("fixedva[release]: group=%d va=0x%llx reservation kept (arena freed; restore remaps same VA)",
                    (int) g, (unsigned long long) fixedva_res[g].va);
        }
        released += window_arenas[(size_t) g]->bytes;
        window_arenas[(size_t) g].reset();
        ++n_groups;
    }
    if (n_groups == 0) {
        return 0;
    }
    finalize_window_resize(*this);
    moe_log("decode-cache: slab-release %d group(s), %.2f MiB freed, window %.2f MiB left, generation %llu",
            (int) n_groups, released / 1024.0 / 1024.0, window_bytes / 1024.0 / 1024.0,
            (unsigned long long) window_generation);
    if (moe_resize_profile()) {
        moe_profile_log("{\"ev\":\"slab-release\",\"groups\":%d,\"bytes_freed\":%zu,"
                        "\"window_bytes\":%zu,\"arena_buft\":\"%s\",\"generation\":%llu}",
                        (int) n_groups, released, window_bytes, first_arena_buft_name(),
                        (unsigned long long) window_generation);
    }
    return released;
}



/// P2（粗粒度 slab）：只创建缺失组；已有组原样保留（缓存/映射不动）。
size_t llama_moe_slot_runtime::impl::restore_window_slabs(size_t target_bytes) {
    if (decode_active.load(std::memory_order_relaxed) != 0) {
        return 0;
    }
    if (chunk_pool_share_slots && !was_window) return 0;
    abort_all_decode_split();
    if (chunk_paging) {
        // Quiesce in-flight lookahead and prefill workers before mutating the
        // chunk pool (matches chunk_paging_alloc_next() and non-paging restore).
        lookahead.drain();
        drain_prefill_workers(true);
        release_pf_delta_pool();
        size_t allocated = 0;
        const bool non_pool = (chunk_paging_pool_chunks_eff == 0 && pager != nullptr);
        const int32_t prev_budget = non_pool ? pager->budget() : 0;
        const int32_t full_budget = non_pool
                ? (chunk_paging_full_budget_chunks > 0
                        ? chunk_paging_full_budget_chunks
                        : pager->n_layers() * pager->chunks_per_layer())
                : 0;
        const int64_t repay_reserve_kb = non_pool
                ? std::max<int64_t>(
                        chunk_paging_grow_floor_kb,
                        llama_moe::chunk_pager::resolve_repay_reserve_kib(
                                chunk_paging_grow_high_explicit, chunk_paging_watermarks.grow_high_kb,
                                chunk_paging_shrink_low_explicit, chunk_paging_watermarks.shrink_low_kb))
                : 0;
        const int64_t chunk_kb = (int64_t) ((chunk_paging_chunk_bytes + 1023) / 1024);
        if (non_pool && target_bytes > 0) {
            const int32_t repay_budget = llama_moe::chunk_pager::resolve_repay_budget(
                    prev_budget, full_budget, pager->resident_chunks(),
                    target_bytes, chunk_paging_chunk_bytes);
            if (repay_budget > prev_budget) {
                pager->set_budget(repay_budget);
            }
        }
        for (;;) {
            size_t one = 0;
            if (chunk_paging_pool_chunks_eff > 0) {
                // 池模式：恢复的物理内存 = 重新 map 的池 chunk 字节。
                one = restore_chunk_pool_one();
            } else {
                if (repay_reserve_kb > 0) {
                    const long avail_kb = pressure_read_avail_kb();
                    if (avail_kb >= 0 && avail_kb - chunk_kb < repay_reserve_kb) {
                        break;
                    }
                }
                one = chunk_paging_alloc_next();
            }
            if (one == 0) break;
            allocated += one;
            if (target_bytes == 0 || allocated >= target_bytes) break;
        }
        if (non_pool && prev_budget > 0) {
            const int32_t final_budget = std::max<int32_t>(
                    prev_budget, std::min<int32_t>(full_budget, pager->resident_chunks()));
            chunk_paging_budget_chunks = final_budget;
            pager->set_budget(final_budget);
        }
        if (allocated > 0 && !full_resident_identity_active.load(std::memory_order_acquire)) {
            try_reenter_full_resident_identity();
        }
        return allocated;
    }
    if (!k8_reclaim_layers.empty()) return k8_restore_one();
    if (has_k8_split()) return 0;
    if (!slab_experiment_enabled() || !dynamic_window || decode_window <= 0 || slab_widths.empty()) {
        return 0;
    }
    if (fallback_width_env() > 0) {
        return restore_from_fallback(target_bytes);
    }
    lookahead.drain();
    drain_prefill_workers(true);
    release_pf_delta_pool();
    arena_set created;
    staged_layers staged;
    size_t allocated = 0;
    auto widths = layer_width;
    try {
        for (int32_t g = 0; g < (int32_t) window_arenas.size(); ++g) {
            if (target_bytes > 0 && allocated >= target_bytes) break;
            if (window_arenas[(size_t) g]) continue;
            bool missing = false;
            for (size_t il = group_begin(g); il < group_end(g); ++il) {
                if (!layers[il].enabled) continue;
                if (!layers[il].slab_released) {
                    moe_log("fixedva/R2: restore group=%d layer=%zu while slab not released", (int) g, il);
                    throw std::runtime_error("restore requires released backing");
                }
                widths[il] = slab_widths[il];
                missing = true;
            }
            if (!missing) continue;
            auto & arena = created[g];
            arena = moe_window_arena::create(model, env, widths, prefetch_slots,
                                             group_begin(g), group_end(g), false, /*is_resize=*/true);
            if (!arena) {
                throw std::runtime_error("empty restore arena");
            }
            allocated += arena->bytes;
        }
        if (created.empty()) {
            return 0;
        }
        staged = stage_window_layers(created, widths, prefetch_slots);
        for (auto & kv : created) {
            fixedva_apply_group(*kv.second, kv.first, "restore");
        }
    } catch (const std::exception & e) {
        moe_log("decode-cache: slab-restore failed: %s; keeping other groups", e.what());
        return 0;
    }
    publish_pressure_layers(staged, created, widths, false);
    finalize_window_resize(*this);
    moe_log("decode-cache: slab-restore %d group(s), %.2f MiB allocated, window %.2f MiB, generation %llu",
            (int) created.size(), allocated / 1024.0 / 1024.0, window_bytes / 1024.0 / 1024.0,
            (unsigned long long) window_generation);
    if (moe_resize_profile()) {
        moe_profile_log("{\"ev\":\"slab-restore\",\"groups\":%d,\"bytes_alloc\":%zu,"
                        "\"window_bytes\":%zu,\"arena_buft\":\"%s\",\"generation\":%llu}",
                        (int) created.size(), allocated, window_bytes, first_arena_buft_name(),
                        (unsigned long long) window_generation);
    }
    return allocated;
}

