// MoE slot runtime: runtime chunk allocation/release/stealing, global_pool
// spare borrowing, boundary chunk_paging_tick, and progressive boot.

#include "llama-moe-slot-impl.h"

using namespace llama_moe_detail;

/// 分配一个 absent chunk（**一个操作只处理一个 chunk**）：
/// staging part（3 family）→ buffer → sparse bind 加 peer（其它段保持）
/// → ext_prepare（显式 host+DSP map）→ 发布。失败逆序回滚，pager 不 apply。
// ── 半全局池的 alloc/free：只做 slab bind/unbind，不做 HAP map/free ──────
void llama_moe_slot_runtime::impl::pool_clear_chunk_slots(layer_state & st, size_t il, int32_t chunk) {
    const int32_t per = st.k8_group_width;
    const int32_t win = st.window_width > 0 ? st.window_width : (pager ? pager->slots_per_layer() : 0);
    const int32_t hi = std::min<int32_t>(win, (chunk + 1) * per);
    for (int32_t s = chunk * per; s < hi; ++s) {
        const int32_t e = st.slot_to_expert[(size_t) s];
        if (e >= 0 && e < (int32_t) st.expert_to_slot.size()) {
            st.expert_to_slot[(size_t) e] = kSlotFree;
        }
        if (e >= 0 && e < (int32_t) st.protected_experts.size()) {
            st.protected_experts[(size_t) e] = 0;
        }
        clear_legacy_pf_fresh(st, s, e >= 0);
        st.slot_to_expert[(size_t) s] = kSlotFree;
        st.slot_age[(size_t) s] = 0;
    }
    prewarm_placed.erase(std::remove_if(prewarm_placed.begin(), prewarm_placed.end(),
            [&](const prewarm_place & v) {
                return v.layer == (int32_t) il && v.slot / per == chunk;
            }), prewarm_placed.end());
}



/// v1 全局池：free list 空时，从其它层挑一个可回收 chunk re-own。
/// 只做 slab unbind/bind + pager apply_free，不做 HAP remap（B 形态优点）。
/// 返回 true 表示 victim 已释放并进入 free list；false 表示没有安全 victim。
bool llama_moe_slot_runtime::impl::k8_steal_global_pool_chunk(size_t target_il) {
    if (!chunk_paging_global_pool) return false;
    const int32_t target_gid = pool_group_of(target_il);
    int32_t best_il = -1, best_chunk = -1;
    bool best_empty = false;
    int64_t best_age = 0;
    for (size_t il2 = 0; il2 < layers.size(); ++il2) {
        if (il2 == target_il || il2 >= window_arenas.size() || !window_arenas[il2]) continue;
        if (target_gid >= 0 && pool_group_of(il2) != target_gid) continue;
        const int32_t vpl = chunk_paging_pl(il2);
        if (vpl < 0) continue;
        int32_t owned = 0;
        for (int32_t c = 1; c < pager->chunks_per_layer(); ++c) {
            if (chunk_pool_ledger.owner[il2][(size_t) c] >= 0) ++owned;
        }
        if (owned <= chunk_paging_global_floor) continue;
        for (int32_t c = 1; c < pager->chunks_per_layer(); ++c) {
            if (chunk_pool_ledger.owner[il2][(size_t) c] < 0) continue;
            if (!pager->can_free(vpl, c, chunk_paging_age)) continue;
            const auto info = pager->info(vpl, c, chunk_paging_age);
            if (info.protected_) continue;
            // empty 优先；non-empty warm 也可被 re-own（旧的")
            // 内容会失效，但这是全局池的定义，不是只 steal 空页。
            const bool empty = info.live_slots == 0;
            if (best_il < 0 || (empty && !best_empty) ||
                (empty == best_empty && info.last_age < best_age) ||
                (empty == best_empty && info.last_age == best_age &&
                 (il2 < (size_t) best_il || (il2 == (size_t) best_il && c < best_chunk)))) {
                best_il = (int32_t) il2;
                best_chunk = c;
                best_empty = empty;
                best_age = info.last_age;
            }
        }
    }
    if (best_il < 0) return false;
    auto & vst = layers[(size_t) best_il];
    std::unique_lock<std::mutex> vlock(vst.mutex, std::defer_lock);
    if (!vlock.try_lock()) return false;
    const size_t freed = k8_release_pool_chunk((size_t) best_il, best_chunk);
    if (freed == 0) {
        if (chunk_paging_trace) {
            moe_profile_log("{\"ev\":\"global-pool-steal-fail\",\"from_layer\":%d,"
                    "\"from_chunk\":%d,\"to_layer\":%zu,\"age\":%lld}",
                    best_il, best_chunk, target_il, (long long) chunk_paging_age);
        }
        return false;
    }
    ++chunk_paging_global_steals;
    if (chunk_paging_trace) {
        moe_profile_log("{\"ev\":\"global-pool-steal\",\"from_layer\":%d,"
                "\"from_chunk\":%d,\"to_layer\":%zu,\"age\":%lld}",
                best_il, best_chunk, target_il, (long long) chunk_paging_age);
    }
    return true;
}



size_t llama_moe_slot_runtime::impl::k8_alloc_pool_chunk(size_t il, int32_t pl, int32_t chunk) {
    std::lock_guard<std::recursive_mutex> pool_lock(chunk_pool_mutex);
    auto & st = layers[il];
    auto & arena = *window_arenas[il];
    std::unique_lock<std::mutex> lock(st.mutex, std::defer_lock);
    if (!lock.try_lock()) return 0;   // 竞争时不做任何 mutation；下个边界重试
    if (!pager->can_alloc(pl, chunk)) return 0;
    if (chunk_pool_ledger.owner[il][(size_t) chunk] >= 0) return 0;
    const int32_t gid = pool_group_of(il);
    if (gid < 0 || (size_t) gid >= chunk_pool_groups.size()) return 0;
    const auto & grp = chunk_pool_groups[(size_t) gid];
    int32_t idx = -1, reservation = 0;
    int32_t free_pos = -1;
    const int32_t binding_id = st.shared_binding_base + chunk;
    if (chunk_pool_share_slots) {
        for (size_t i = 0; i < chunk_pool.size(); ++i) {
            if (chunk_pool[i].group != gid) continue;
            const auto & slots = chunk_pool[i].slots;
            if (!slots || slots->bindings == 0 || slots->bindings >= st.k8_group_width) continue;
            if (slots->loan_budget && (slots->loan_budget == &st.spare_base_slots ||
                slots->loan_budget->load() <= 0)) continue;
            if (std::none_of(slots->owners.begin(), slots->owners.end(),
                             [](const std::atomic<int32_t> & owner) { return owner.load() != 0; })) continue;
            for (size_t offset = 0; offset < slots->owners.size(); ++offset) {
                if (slots->claim(offset, binding_id)) {
                    reservation = (int32_t) offset + 1;
                    idx = (int32_t) i;
                    break;
                }
            }
            if (idx >= 0) break;
        }
    }
    if (global_spare_target && idx < 0 && !has_free_for_group(gid) &&
            grp.alive >= grp.target && in_shared_tick) {
        int off = 0;
        if (borrow_cold_slot(il, chunk, idx, off)) reservation = off + 1;
        else idx = -1;
    }
    const bool reuse = idx >= 0;
    if (!reuse) {
        free_pos = find_free_pos_for_group(gid);
        if (chunk_pool_share_slots && free_pos < 0 && grp.alive < grp.target) {
            if (!restore_chunk_pool_one(0, gid)) return 0;
            free_pos = find_free_pos_for_group(gid);
        }
        if (free_pos < 0 && !k8_steal_global_pool_chunk(il)) return 0;
        if (free_pos < 0) free_pos = find_free_pos_for_group(gid);
        if (free_pos < 0) return 0;
        idx = chunk_pool_ledger.free[(size_t) free_pos];
    }
    auto & pc = chunk_pool[(size_t) idx];
    if (chunk_pool_share_slots && !pc.slots)
        pc.slots.reset(new llama_moe::shared_chunk_slots(st.k8_group_width));
    if (!k8_change_peers(arena, (size_t) chunk, pc.tensors)) {
        if (reservation) pc.slots->release((size_t) reservation - 1, binding_id);
        return 0;
    }
    st.shared_reservation[(size_t) chunk] = reservation;
    if (!reuse) chunk_pool_ledger.free.erase(chunk_pool_ledger.free.begin() + free_pos);
    if (pc.slots) {
        if (chunk_paging_trace) moe_log("chunk-slot-bind layer=%zu chunk=%d physical=%d bindings=%d",
                                        il, chunk, idx, pc.slots->bindings + 1);
        ++pc.slots->bindings;
        st.shared_chunks[(size_t) chunk] = pc.slots.get();
    }
    pool_clear_chunk_slots(st, il, chunk);
    const bool stage2_floor_before = layer_stage2_window_meets_floor(st, /*check_backed=*/true);
    st.k8_missing &= (uint8_t) ~(1u << chunk);
    if (!stage2_floor_before && layer_stage2_window_meets_floor(st, /*check_backed=*/true) &&
        env.dsp_slot_map_stage2 && st.stage2_slot_table != nullptr &&
        (env.dsp_slot_map_stage2_streak == 0 ||
         env.decode_split_overlap != llama_moe::decode_split::mode::off)) {
        dsp_fastpath_gen.fetch_add(1, std::memory_order_release);
    }
    chunk_pool_ledger.owner[il][(size_t) chunk] = idx;
    pager->apply_alloc(pl, chunk, chunk_paging_age);
    chunk_paging_alloc_failures = 0;
    recompute_window_bytes();
    pool_check_invariants("alloc");
    return pc.bytes > 0 ? pc.bytes : (grp.chunk_bytes > 0 ? grp.chunk_bytes : chunk_paging_chunk_bytes);
}



// Called only after DSP synchronization and prefetch drain. Per-base-layer
// lending limits apply across all of its chunks, not once per descriptor.
size_t llama_moe_slot_runtime::impl::global_spare_slots() const {
    size_t spare = chunk_pool_ledger.free.size() * (size_t) chunk_slots;
    size_t base_holes = 0;
    const std::atomic<int32_t> * budget = nullptr;
    for (const auto & pc : chunk_pool) {
        if (!pc.slots || !pc.slots->bindings) continue;
        const auto & slots = *pc.slots;
        const size_t holes = std::count_if(slots.owners.begin(), slots.owners.end(),
                [](const auto & owner) { return owner.load() == 0; });
        if (slots.loan_budget != budget) {
            if (budget) spare += std::min(base_holes, (size_t) budget->load());
            base_holes = 0;
            budget = slots.loan_budget;
        }
        if (budget) base_holes += holes;
        else spare += holes;
    }
    if (budget) spare += std::min(base_holes, (size_t) budget->load());
    return spare;
}



// Transfer a single cold expert's physical offset at a quiescent boundary.
// An existing DSP peer can address only offsets in its own backing.
// The recipient claims the offset before the old cache entry is invalidated.
bool llama_moe_slot_runtime::impl::borrow_cold_slot(size_t il, int group, int & index, int & offset) {
    auto & target = layers[il];
    const int32_t target_gid = pool_group_of(il);
    const int bound = chunk_pool_ledger.owner_at(il, group);
    const int width = target.k8_group_width;
    uint64_t oldest = UINT64_MAX;
    int donor = -1, victim = -1;
    for (int other : chunk_paging_layers) {
        if ((size_t) other == il) continue;
        if (target_gid >= 0 && pool_group_of((size_t) other) != target_gid) continue;
        auto & st = layers[(size_t) other];
        for (int g = 0; g < pager->chunks_per_layer(); ++g) {
            const int idx = chunk_pool_ledger.owner_at(other, g);
            if (idx < 0 || (bound >= 0 && idx != bound)) continue;
            if (target_gid >= 0 && chunk_pool[(size_t) idx].group != target_gid) continue;
            auto * shared = st.shared_chunks[(size_t) g];
            if (!shared || (shared->loan_budget && shared->loan_budget == &target.spare_base_slots)) continue;
            for (int off = 0; off < width; ++off) {
                const int slot = g * width + off;
                const int e = st.slot_to_expert[(size_t) slot];
                if (e < 0 || st.expert_to_slot[(size_t) e] != slot ||
                    st.pinned_experts[(size_t) e] || st.protected_experts[(size_t) e] ||
                    st.shared_reservation[(size_t) g] == off + 1 ||
                    shared->owners[(size_t) off].load() != st.shared_binding_base + g ||
                    (shared->primary == st.shared_binding_base + g && shared->loan_budget->load() <= 0) ||
                    st.slot_age[(size_t) slot] >= oldest) continue;
                oldest = st.slot_age[(size_t) slot];
                donor = other;
                victim = slot;
                index = idx;
                offset = off;
            }
        }
    }
    if (donor < 0) return false;
    auto & st = layers[(size_t) donor];
    const int g = victim / width;
    auto & shared = *st.shared_chunks[(size_t) g];
    const int owner = st.shared_binding_base + g;
    if (!shared.transfer(offset, owner, target.shared_binding_base + group)) return false;
    const int expert = st.slot_to_expert[(size_t) victim];
    clear_legacy_pf_fresh(st, victim, expert >= 0);
    st.expert_to_slot[(size_t) expert] = kSlotFree;
    st.slot_to_expert[(size_t) victim] = kSlotFree;
    st.slot_age[(size_t) victim] = 0;
    if (st.dsp_fastpath_ready.load(std::memory_order_acquire)) {
        invalidate_dsp_fastpath_layer(st);
    }
    mark_stage2_table_dirty(st);
    if (stage2_step_active.load(std::memory_order_acquire) && st.stage2_slot_table) {
        sync_stage2_slot_table_locked(st);
    }
    prewarm_placed.erase(std::remove_if(prewarm_placed.begin(), prewarm_placed.end(),
            [&](const prewarm_place & v) { return v.layer == donor && v.slot == victim; }), prewarm_placed.end());
    if (chunk_paging_trace) moe_log("chunk-slot-steal from=%d to=%zu expert=%d physical=%d offset=%d",
                                    donor, il, expert, index, offset);
    return true;
}



// Publish offers only after all work using these bytes has completed.
// Age and both slot maps are checked again under the donor lock at use.
void llama_moe_slot_runtime::impl::publish_cold_offers() {
    for (int il : chunk_paging_layers) {
        auto & target = layers[(size_t) il];
        auto & offers = target.cold_offers;
        offers.clear();
        for (int g = 0; g < pager->chunks_per_layer(); ++g) {
            auto * shared = target.shared_chunks[(size_t) g];
            if (!shared || shared->bindings < 2) continue;
            for (int off = 0; off < target.k8_group_width; ++off) {
                const int id = shared->owners[(size_t) off].load();
                if (!id || (id - 1) / 8 == il) continue;
                const auto & donor = layers[(size_t) ((id - 1) / 8)];
                const int group = (id - 1) % 8;
                const int slot = group * donor.k8_group_width + off;
                const int e = donor.slot_to_expert[(size_t) slot];
                if (e < 0 || donor.shared_reservation[(size_t) group] == off + 1 ||
                    donor.protected_experts[(size_t) e] || donor.pinned_experts[(size_t) e]) continue;
                offers.push_back({g, off, id, e, donor.slot_age[(size_t) slot]});
            }
        }
        std::sort(offers.begin(), offers.end(), [](const auto & a, const auto & b) { return a.age > b.age; });
    }
}



int llama_moe_slot_runtime::impl::take_cold_offer(int il, int lo, int hi, uint64_t local_age) {
    auto & target = layers[(size_t) il];
    auto & offers = target.cold_offers;
    while (!offers.empty()) {
        const auto offer = offers.back();
        if (offer.age >= local_age) break;
        offers.pop_back();
        const int slot = offer.group * target.k8_group_width + offer.offset;
        if (slot < lo || slot >= hi || target.slot_to_expert[(size_t) slot] != kSlotFree) continue;
        auto * shared = target.shared_chunks[(size_t) offer.group];
        const int from = (offer.owner - 1) / 8;
        const int g = (offer.owner - 1) % 8;
        auto & donor = layers[(size_t) from];
        std::unique_lock<std::mutex> guard(donor.mutex, std::try_to_lock);
        if (!guard || !shared || donor.shared_chunks[(size_t) g] != shared ||
            donor.shared_reservation[(size_t) g] == offer.offset + 1) continue;
        const int ds = g * donor.k8_group_width + offer.offset;
        const int e = offer.expert;
        if (donor.slot_to_expert[(size_t) ds] != e || donor.expert_to_slot[(size_t) e] != ds ||
            donor.slot_age[(size_t) ds] != offer.age || donor.protected_experts[(size_t) e] ||
            donor.pinned_experts[(size_t) e] ||
            !shared->transfer(offer.offset, offer.owner, target.shared_binding_base + offer.group)) continue;
        clear_legacy_pf_fresh(donor, ds, e >= 0);
        donor.expert_to_slot[(size_t) e] = kSlotFree;
        donor.slot_to_expert[(size_t) ds] = kSlotFree;
        donor.slot_age[(size_t) ds] = 0;
        if (donor.dsp_fastpath_ready.load(std::memory_order_acquire)) {
            invalidate_dsp_fastpath_layer(donor);
        }
        mark_stage2_table_dirty(donor);
        if (stage2_step_active.load(std::memory_order_acquire) && donor.stage2_slot_table) {
            sync_stage2_slot_table_locked(donor);
        }
        prewarm_placed.erase(std::remove_if(prewarm_placed.begin(), prewarm_placed.end(),
                [&](const prewarm_place & v) { return v.layer == from && v.slot == ds; }), prewarm_placed.end());
        if (chunk_paging_trace) moe_log("chunk-slot-demand-steal from=%d to=%d expert=%d slot=%d", from, il, e, slot);
        return slot;
    }
    return -1;
}



// Reserve one directly addressable offset for a recently pressured layer.
// The borrower can consume it on the next callback without locking the donor.
bool llama_moe_slot_runtime::impl::prepare_spare(int il) {
    auto & target = layers[(size_t) il];
    if (!target.needs_spare || target.cold_offers.empty()) return false;
    target.needs_spare = false;
    uint64_t oldest = UINT64_MAX;
    for (int slot = 0; slot < target.window_width; ++slot) {
        if (!target.window_slot_backed(slot)) continue;
        const int g = slot / target.k8_group_width;
        const int off = slot % target.k8_group_width;
        auto * shared = target.shared_chunks[(size_t) g];
        if (!shared) continue;
        const int e = target.slot_to_expert[(size_t) slot];
        if (e >= 0 && !target.protected_experts[(size_t)e] && !target.pinned_experts[(size_t)e])
            oldest = std::min(oldest, target.slot_age[(size_t) slot]);
        if (e != kSlotFree) continue;
        const int owner = shared->owners[(size_t) off].load();
        const int id = target.shared_binding_base + g;
        if (owner == id || (!owner && (id == shared->primary || !shared->loan_budget ||
                                        shared->loan_budget->load() > 0))) return false;
    }
    const int slot = take_cold_offer(il, 0, target.window_width, oldest);
    if (slot < 0) return false;
    target.shared_reservation[(size_t)(slot / target.k8_group_width)] = slot % target.k8_group_width + 1;
    if (audit_spare) moe_log("advance-reserved layer=%d slot=%d", il, slot);
    return true;
}



// At a synchronized decode boundary, a layer with all peer entries
// bound can still be short of physical slots. Move its live rows together
// to a free backing. Keep the old binding until all copies are ready.
bool llama_moe_slot_runtime::impl::expand_shared_binding(size_t il) {
    auto & st = layers[il];
    if (st.shared_shortages < 4) return false;
    std::lock_guard<std::recursive_mutex> pool_lock(chunk_pool_mutex);
    std::unique_lock<std::mutex> lock(st.mutex, std::try_to_lock);
    if (!lock.owns_lock()) return false;
    st.shared_shortages = 0;
    for (int g = pager->base_chunks(); g < pager->chunks_per_layer(); ++g) {
        auto * old = st.shared_chunks[(size_t) g];
        if (!old || old->bindings < 2) continue;
        const int32_t id = st.shared_binding_base + g;
        int mine = 0, vacant = 0;
        for (const auto & offset : old->owners) {
            const int32_t owner = offset.load();
            mine += owner == id;
            vacant += owner == 0;
        }
        if (old->loan_budget) vacant = std::min(vacant, old->loan_budget->load());
        if (mine + vacant >= st.k8_group_width / 2) continue;
        const int32_t gid = pool_group_of(il);
        if (gid < 0 || (size_t) gid >= chunk_pool_groups.size()) return false;
        const auto & grp = chunk_pool_groups[(size_t) gid];
        if (global_spare_target && !vacant && grp.alive >= grp.target &&
                !has_free_for_group(gid)) {
            int idx = -1, off = -1;
            if (!borrow_cold_slot(il, g, idx, off)) continue;
            st.shared_reservation[(size_t) g] = off + 1;
            return true;
        }
        int32_t free_pos = find_free_pos_for_group(gid);
        if (free_pos < 0) {
            if (grp.alive >= grp.target || !restore_chunk_pool_one(0, gid)) return false;
            free_pos = find_free_pos_for_group(gid);
            if (free_pos < 0) return false;
        }
        const int32_t next = chunk_pool_ledger.free[(size_t) free_pos];
        auto & pc = chunk_pool[(size_t) next];
        if (!pc.slots) pc.slots.reset(new llama_moe::shared_chunk_slots(st.k8_group_width));
        auto & arena = *window_arenas[il];
        int moved = 0;
        const int64_t copy_start = chunk_paging_trace ? now_ns() : 0;
        for (int offset = 0; offset < st.k8_group_width; ++offset) {
            const int expert = st.slot_to_expert[(size_t) (g * st.k8_group_width + offset)];
            if (expert == kSlotPending) return false;
            if (expert < 0) continue;
            ++moved;
            GGML_ASSERT(old->owners[(size_t) offset].load() == id);
            for (size_t f = 0; f < pc.tensors.size(); ++f) {
                auto * dst = pc.tensors[f];
                auto * src = arena.k8_entries[f].peers[(size_t) g];
                const size_t stride = grp.slot_bytes[f];
                std::memcpy((char *) dst->data + offset * stride, (char *) src->data + offset * stride, stride);
            }
            if (verify_slot_enabled()) {
                struct iovec weights[3];
                size_t packed_stride = 0;
                GGML_ASSERT(st.dec_pack_order.size() == 3);
                for (size_t i = 0; i < 3; ++i) {
                    const size_t f = st.shared_pack_order[i];
                    const size_t bytes = grp.slot_bytes[f];
                    weights[i] = {(char *) pc.tensors[f]->data + offset * bytes, bytes};
                    packed_stride += bytes;
                }
                const std::string path = env.htp_packed_dir + "/" +
                        st.dec_pack_path.substr(st.dec_pack_path.find_last_of('/') + 1);
                if (!verify_slot_bytes(path, (size_t) expert * packed_stride, weights, 3))
                    throw std::runtime_error("chunk-pool: migrated expert weight verification failed");
            }
        }
        const int64_t copied = chunk_paging_trace ? now_ns() : 0;
        if (!k8_change_peers(arena, (size_t) g, pc.tensors)) return false;
        for (int offset = 0; offset < st.k8_group_width; ++offset) {
            if (st.slot_to_expert[(size_t) (g * st.k8_group_width + offset)] >= 0)
                pc.slots->owners[(size_t) offset].store(id);
            old->release((size_t) offset, id);
        }
        --old->bindings;
        pc.slots->bindings = 1;
        chunk_pool_ledger.free.erase(chunk_pool_ledger.free.begin() + free_pos);
        chunk_pool_ledger.owner[il][(size_t) g] = next;
        st.shared_chunks[(size_t) g] = pc.slots.get();
        st.shared_reservation[(size_t) g] = 0;
        if (chunk_paging_trace) moe_log("chunk-slot-expand layer=%zu chunk=%d physical=%d moved=%d copy_us=%.2f publish_us=%.2f",
                il, g, next, moved, (copied - copy_start) / 1000.0, (now_ns() - copied) / 1000.0);
        return true;
    }
    return false;
}



/// 调用方必须已持有 layers[il].mutex（k8_release_chunk 的外层 lock_guard）。
/// 之前这里再 try_lock 同一把非递归 mutex，会“自锁”失败并被误判成 worker 竞争。
size_t llama_moe_slot_runtime::impl::k8_release_pool_chunk(size_t il, int32_t chunk) {
    std::lock_guard<std::recursive_mutex> pool_lock(chunk_pool_mutex);
    auto & st = layers[il];
    auto & arena = *window_arenas[il];
    const int32_t pl = chunk_paging_pl(il);
    if (pl < 0) return 0;
    if (chunk_paging_pool_debug) {
        moe_log("POOLDBG release locked layer=%zu chunk=%d can_free=%d owner=%d age=%lld",
                il, (int) chunk, (int) pager->can_free(pl, chunk, chunk_paging_age),
                (int) chunk_pool_ledger.owner[il][(size_t) chunk], (long long) chunk_paging_age);
    }
    if (!pager->can_free(pl, chunk, chunk_paging_age)) return 0;
    const int32_t idx = chunk_pool_ledger.owner[il][(size_t) chunk];
    if (idx < 0) return 0;
    // 防御：chunk 里还有 pending/pinned 就绝不回收（与文件路径一致）。
    const int32_t per = st.k8_group_width;
    const int32_t win = st.window_width > 0 ? st.window_width : pager->slots_per_layer();
    const int32_t hi = std::min<int32_t>(win, (chunk + 1) * per);
    for (int32_t s = chunk * per; s < hi; ++s) {
        const int32_t e = st.slot_to_expert[(size_t) s];
        if (e == kSlotPending || (e >= 0 && st.pinned_experts[(size_t) e])) {
            return 0;
        }
    }
    if (!k8_change_peers(arena, (size_t) chunk, {})) {
        return 0;
    }
    const bool stage2_floor_before = layer_stage2_window_meets_floor(st, /*check_backed=*/true);
    st.k8_missing |= (uint8_t) (1u << chunk);
    st.dec_warmed_wide.store(false, std::memory_order_release);
    invalidate_dsp_stage1_preserve_stage2_layer(st, stage2_floor_before);
    pool_clear_chunk_slots(st, il, chunk);
    mark_stage2_table_dirty(st);
    if (stage2_step_active.load(std::memory_order_acquire) && st.stage2_slot_table) {
        sync_stage2_slot_table_locked(st);
    }
    chunk_pool_ledger.owner[il][(size_t) chunk] = -1;
    auto * shared = st.shared_chunks[(size_t) chunk];
    if (shared) {
        const int32_t id = st.shared_binding_base + chunk;
        for (size_t offset = 0; offset < shared->owners.size(); ++offset) shared->release(offset, id);
        --shared->bindings;
        st.shared_reservation[(size_t) chunk] = 0;
        st.shared_chunks[(size_t) chunk] = nullptr;
    }
    if (!shared || !shared->bindings) chunk_pool_ledger.free.push_back(idx);
    if (chunk_paging_global_pool) {
        moe_log("GLOBALDBG free victim_layer=%zu chunk=%d pool=%d free=%zu resident=%d",
                il, (int) chunk, idx, chunk_pool_ledger.free.size(), pager->resident_chunks());
    }
    const int32_t rel_gid = pool_group_of(il);
    const size_t rel_bytes = (rel_gid >= 0 && (size_t) rel_gid < chunk_pool_groups.size() &&
                              chunk_pool_groups[(size_t) rel_gid].chunk_bytes > 0)
            ? chunk_pool_groups[(size_t) rel_gid].chunk_bytes : chunk_paging_chunk_bytes;
    pager->apply_free(pl, chunk, chunk_paging_age);
    recompute_window_bytes();
    chunk_paging_trace_line("free", il, chunk, rel_bytes, "warm");
    pool_check_invariants("free");
    return rel_bytes;
}



size_t llama_moe_slot_runtime::impl::k8_alloc_chunk(size_t il, int32_t chunk, const char * reason) {
    if (!chunk_paging_trace) return k8_alloc_chunk_impl(il, chunk);
    const int64_t start = now_ns();
    const size_t bytes = k8_alloc_chunk_impl(il, chunk);
    if (bytes) {
        chunk_paging_trace_line("alloc", il, chunk, bytes, "warm", -1, -1,
                                reason, (now_ns() - start) / 1000);
    }
    return bytes;
}



size_t llama_moe_slot_runtime::impl::k8_alloc_chunk_impl(size_t il, int32_t chunk) {
    if (!chunk_paging || !pager || chunk_paging_alloc_blocked) {
        return 0;
    }
    const int32_t pl = chunk_paging_pl(il);
    if (pl < 0 || chunk <= 0) {
        return 0;
    }
    auto & st = layers[il];
    if (il >= window_arenas.size() || !window_arenas[il]) {
        return 0;
    }
    auto & arena = *window_arenas[il];
    if (chunk >= pager->chunks_per_layer()) {
        return 0;
    }
    // 事务前置断言（pager 决策与 runtime 页表必须一致）。
    if (!pager->can_alloc(pl, chunk)) {
        return 0;
    }
    if (arena.k8_entries.size() != 3) {
        return 0;
    }
    if (chunk_paging_pool_chunks_eff > 0) {
        return k8_alloc_pool_chunk(il, pl, chunk);
    }
    std::lock_guard<std::mutex> lock(st.mutex);
    auto p = std::find_if(arena.parts.begin(), arena.parts.end(),
            [](const moe_window_arena::part & part) { return !part.ctx && !part.buf; });
    if (p == arena.parts.end()) {
        arena.parts.push_back({});   // 防御：占位缺失时补一个空 part
        p = arena.parts.end() - 1;
    }
    moe_window_arena staging;
    staging.parts.resize(1);
    auto & part = staging.parts[0];
    part.buft = ggml_backend_buffer_get_type(arena.k8_entries[0].view->buffer);
    ggml_init_params params = { 3 * ggml_tensor_overhead(), nullptr, true };
    part.ctx = ggml_init(params);
    if (!part.ctx) {
        ++chunk_paging_alloc_failures;
        return 0;
    }
    std::array<ggml_tensor *, 3> peers{};
    for (size_t i = 0; i < peers.size(); ++i) {
        const ggml_tensor * src = arena.k8_entries[i].view;
        peers[i] = ggml_new_tensor_3d(part.ctx, src->type, src->ne[0], src->ne[1], src->ne[2]);
        ggml_set_name(peers[i], src->name);
        if (!moe_mark_compact_if_needed(part.buft, peers[i], arena.k8_entries[i].compact_q3k)) {
            moe_unmark_compact_all(part.buft, part.tensors);
            ++chunk_paging_alloc_failures;
            return 0;
        }
        part.tensors.push_back(peers[i]);
        part.bytes += ggml_nbytes(peers[i]);
    }
    const bool reused = return_frame && return_frame->buf && !return_frame->live() &&
            ggml_backend_alloc_ctx_tensors_from_buft_size(part.ctx, part.buft) == return_frame->capacity &&
            llama_physical::handoff(return_frame->buf, part.buft);
    if (return_frame && !reused) {
        moe_unmark_compact_all(part.buft, part.tensors);
        return 0;
    }
    llama_physical::staged_return loan(return_frame, part.buf);
    if (reused) {
        part.buf = return_frame->buf;
        part.premap_backing = true;
        if (!llama_physical::bind(part.ctx, part.buf, 0, return_frame->capacity)) {
            moe_unmark_compact_all(part.buft, part.tensors);
            ++chunk_paging_alloc_failures;
            return 0;
        }
    } else {
        // Public restores and normal pager ticks must price this layer's
        // actual three tensors. A returned frame keeps its existing mapping.
        if (physical_mode &&
            !can_grow_window(ggml_backend_alloc_ctx_tensors_from_buft_size(part.ctx, part.buft))) {
            moe_unmark_compact_all(part.buft, part.tensors);
            return 0;
        }
        part.buf = ggml_backend_alloc_ctx_tensors_from_buft(part.ctx, part.buft);
    }
    if (!part.buf || part_is_multi(part)) {
        if (!part.buf) {
            moe_unmark_compact_all(part.buft, part.tensors);
        }
        ++chunk_paging_alloc_failures;
        return 0;
    }
    ggml_backend_buffer_set_usage(part.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const size_t bytes = ggml_backend_buffer_get_size(part.buf);
    if (physical_mode && !reused && !can_grow_window(bytes)) return 0;
    const auto procs = lookup_fixedva_procs(part.buf);
    if (!procs.ext_prepare || !procs.ext_unmap) {
        ++chunk_paging_alloc_failures;
        return 0;   // staging 析构释放 buffer/ctx（尚未映射，安全）
    }
    // 先发布 peer（bump slab binding gen，cached op node 自动失效），再显式映射。
    // 顺序与 k8_restore_layer 一致；失败时逆序回滚。
    if (!k8_change_peers(arena, (size_t) chunk, peers)) {
        ++chunk_paging_alloc_failures;
        return 0;
    }
    loan.publish(); // prep rollback below now owns the checked unmap
    bool inject = false;
    if (llama_moe::env::live_test_fail_chunk_map() && !chunk_paging_fail_map_marker_logged) {
        chunk_paging_fail_map_marker_logged = true;
        inject = true;
        k8_premap_log("CHUNK-PAGING fault_injection=chunk_map layer=%zu chunk=%d", il, chunk);
    }
    const bool prep_ok = !inject && (reused || procs.ext_prepare(part.buf));
    if (!prep_ok) {
        // 逆序回滚：先恢复 peer 表，再尝试确认 unmap。pager 状态不变（不 apply）。
        // peer 回滚失败说明页表已不可恢复（arena 的 peer 仍指向 staging 张量，
        // 释放 ctx/buffer 会 UAF）—— 与 k8_restore_layer 一样 fail-stop 中止。
        const bool unbound = k8_change_peers(arena, (size_t) chunk, {});
        GGML_ASSERT(unbound && "chunk-paging: peer rollback after failed map");
        const bool unmapped = procs.ext_unmap(part.buf);
        if (!unmapped) {
            // fail-stop：DSP unmap 结果不确定 → 不释放这个 buffer（quarantine /
            // 进程级泄漏，无 UAF）。staging 的 part 置空后与 arena 无关。
            // 先把实际 backend buffer 字节计入隔离账本，再丢掉指针；否则公开
            // mapped-bytes 会少报这块仍可能映射着的内存。
            paging_quarantined_bytes += bytes;
            part.buf = nullptr;
            chunk_paging_alloc_blocked = true;
            k8_premap_log("CHUNK-PAGING alloc rollback uncertain layer=%zu chunk=%d "
                    "unmapped=%d; quarantine (intentional leak, no UAF)",
                    il, chunk, (int) unmapped);
        }
        ++chunk_paging_alloc_failures;
        if (chunk_paging_alloc_failures >= 3 && !chunk_paging_alloc_blocked) {
            chunk_paging_alloc_blocked = true;
            moe_log("chunk-paging: %d consecutive chunk map failures; pausing growth",
                    (int) chunk_paging_alloc_failures);
        }
        // 冻结契约：成功回滚 = uncertain 0 / unmapped 1；unmap 结果不确定 =
        // uncertain 1 / unmapped 0（此时 buffer quarantine，进程级泄漏，无 UAF）。
        chunk_paging_trace_line("alloc-rollback", il, chunk, bytes, "cold",
                unmapped ? 0 : 1, unmapped ? 1 : 0);
        return 0;
    }
    if (reused) moe_log("physical return layer=%zu chunk=%d buf=%p", il, chunk, (void *) part.buf);
    part.premap_backing = true;   // 与 K8-PREMAP 同一条 fail-closed teardown 规则
    *p = std::move(part);
    part.buf = nullptr;
    part.ctx = nullptr;
    arena.bytes += bytes;
    const bool stage2_floor_before = layer_stage2_window_meets_floor(st, /*check_backed=*/true);
    st.k8_missing &= (uint8_t) ~(1u << chunk);
    if (!stage2_floor_before && layer_stage2_window_meets_floor(st, /*check_backed=*/true) &&
        env.dsp_slot_map_stage2 && st.stage2_slot_table != nullptr &&
        (env.dsp_slot_map_stage2_streak == 0 ||
         env.decode_split_overlap != llama_moe::decode_split::mode::off)) {
        dsp_fastpath_gen.fetch_add(1, std::memory_order_release);
    }
    if (st.manager && st.k8_group_width > 0) {
        const int32_t per = st.k8_group_width;
        const int32_t win = st.window_width > 0 ? st.window_width : pager->slots_per_layer();
        st.manager->set_slot_backed_range(chunk * per, std::min<int32_t>(win, (chunk + 1) * per), true);
    }
    pager->apply_alloc(pl, chunk, chunk_paging_age);
    chunk_paging_alloc_failures = 0;
    recompute_window_bytes();
    return bytes;
}



void llama_moe_slot_runtime::impl::release_or_quiesce_pf_delta_for_paging_op() {
    // Physical transfers require empty ledgers before rebinding a donor.
    // Native duplex sessions can still retain their delta buffers.
    if (physical_mode) {
        release_pf_delta_pool();
        return;
    }
    bool has_pf_borrowed = false;
    if (!chunk_pool.empty()) {
        std::lock_guard<std::recursive_mutex> plock(chunk_pool_mutex);
        has_pf_borrowed = !chunk_pool_ledger.pf_borrowed.empty();
    }
    const int64_t avail_kb = env.pf_delta_retain ? (int64_t) pressure_read_avail_kb() : 0;
    const int64_t soft_floor_kb = env.pf_delta_retain
        ? llama_moe::pf_delta_prealloc_safety_floor_kb(
              chunk_paging_grow_floor_kb, effective_pf_delta_shrink_low_kb())
        : 0;
    if (llama_moe::pf_delta_should_release_for_chunk_paging_op(
            env.pf_delta_retain, has_pf_borrowed, avail_kb, soft_floor_kb)) {
        release_pf_delta_pool();
    } else {
        join_pf_delta_prealloc(/*cancel=*/true);
    }
}



/// 回收一个 chunk（**一个操作只处理一个 chunk**）：
/// sparse bind 置 nullptr → ext_unmap → buffer free → 发布。
/// 失败按现有 fail-stop 语义回滚（重新 bind 回旧 peer，不 free），不 apply。
size_t llama_moe_slot_runtime::impl::k8_release_chunk(size_t il, int32_t chunk) {
    if (!chunk_paging || !pager || chunk <= 0) {
        return 0;
    }
    const int32_t pl = chunk_paging_pl(il);
    if (pl < 0 || il >= window_arenas.size() || !window_arenas[il]) {
        return 0;
    }
    auto & st = layers[il];
    auto & arena = *window_arenas[il];
    if (chunk >= pager->chunks_per_layer()) {
        return 0;
    }
    lookahead.drain();
    drain_prefill_workers(true);
    release_or_quiesce_pf_delta_for_paging_op();
    if (physical_mode && paging_quarantined_bytes) return 0;
    std::lock_guard<std::mutex> lock(st.mutex);
    // floor/protected/hot 检查都在 pager；这里再做一次防御，避免页表与账本漂移。
    if (!pager->can_free(pl, chunk, chunk_paging_age)) {
        return 0;
    }
    if (arena.k8_entries.size() != 3) {
        return 0;
    }
    if (chunk_paging_pool_chunks_eff > 0) {
        return k8_release_pool_chunk(il, chunk);
    }
    const int32_t per = st.k8_group_width;
    std::array<ggml_tensor *, 3> old{};
    for (size_t i = 0; i < old.size(); ++i) {
        old[i] = arena.k8_entries[i].peers[(size_t) chunk];
    }
    if (!old[0] || !old[1] || !old[2]) {
        return 0;
    }
    // 防御：chunk 里还有 pinned/pending 就绝不回收（pager 的 protected 本应挡住）。
    const int32_t win = st.window_width > 0 ? st.window_width : pager->slots_per_layer();
    const int32_t hi = std::min<int32_t>(win, (chunk + 1) * per);
    if (st.manager) {
        if (!st.manager->range_releasable(chunk * per, hi)) {
            return 0;
        }
    } else {
        for (int32_t s = chunk * per; s < hi; ++s) {
            const int32_t e = st.slot_to_expert[(size_t) s];
            if (e == kSlotPending || (e >= 0 && st.pinned_experts[(size_t) e])) {
                return 0;
            }
        }
    }
    auto p = std::find_if(arena.parts.begin(), arena.parts.end(),
            [&](const moe_window_arena::part & part) { return part.buf == old[0]->buffer; });
    if (p == arena.parts.end()) {
        return 0;
    }
    const auto retained = k8_snapshot(st, arena, (size_t) chunk);
    if (!k8_change_peers(arena, (size_t) chunk, {})) {
        return 0;
    }
    const size_t bytes = ggml_backend_buffer_get_size(p->buf);
    const auto procs = lookup_fixedva_procs(p->buf);
    const bool transfer = capture_frame && !capture_frame->buf && bytes == window_unit &&
            llama_physical::handoff(p->buf, capture_frame->requested_type);
    if (capture_frame && !transfer) {
        // A rejected no-remap handoff has not mutated the buffer. Restore
        // the exact peer table instead of losing an expert on fallback.
        const bool restored = k8_change_peers(arena, (size_t) chunk, old);
        GGML_ASSERT(restored && "chunk-paging: peer rollback after refused transfer");
        return 0;
    }
    const bool unmap_confirmed = transfer || (procs.ext_unmap && procs.ext_unmap(p->buf));
    if (!unmap_confirmed) {
        // The RPC result is ambiguous: the DSP may already have dropped the
        // mapping. Re-publishing the old peers would make the next decode
        // touch a mapping the host can no longer prove valid. Keep the peers
        // absent (they were cleared above), quarantine the backing and make
        // the pager forget this resident chunk.
        paging_quarantined_bytes += bytes;
        p->buf = nullptr;             // intentionally leaked; no UAF
        p->premap_backing = false;    // teardown must not touch it again
        arena.bytes -= bytes;
        chunk_paging_alloc_blocked = true;
        moe_log("chunk-paging: free layer=%zu chunk=%d unmap unconfirmed; keeping peers "
                "absent and quarantining %zu bytes", il, chunk, bytes);
    } else {
        if (transfer) {
            if (st.manager) st.manager->mark_loan(chunk * per, hi);
            capture_frame->home_layer = pl;
            capture_frame->home_chunk = chunk;
            capture_frame->buf = p->buf;
            capture_frame->capacity = bytes;
            moe_log("physical detach layer=%zu chunk=%d buf=%p bytes=%zu", il, chunk, (void *)p->buf, bytes);
        } else {
            ggml_backend_buffer_free(p->buf);
        }
        ggml_free(p->ctx);
        *p = {};   // 值初始化同时清掉 part::premap_backing
        arena.bytes -= bytes;
    }
    const bool stage2_floor_before = layer_stage2_window_meets_floor(st, /*check_backed=*/true);
    st.k8_missing |= (uint8_t) (1u << chunk);
    st.dec_warmed_wide.store(false, std::memory_order_release);
    invalidate_dsp_stage1_preserve_stage2_layer(st, stage2_floor_before);
    if (st.manager) {
        st.manager->set_slot_backed_range(chunk * per, hi, false);
    }
    for (int32_t s = chunk * per; s < hi; ++s) {
        const int32_t e = st.slot_to_expert[(size_t) s];
        if (e >= 0) {
            st.expert_to_slot[(size_t) e] = kSlotFree;
            st.protected_experts[(size_t) e] = 0;
        }
        clear_legacy_pf_fresh(st, s, e >= 0);
        st.slot_to_expert[(size_t) s] = kSlotFree;
        st.slot_age[(size_t) s] = 0;
    }
    mark_stage2_table_dirty(st);
    if (stage2_step_active.load(std::memory_order_acquire) && st.stage2_slot_table) {
        sync_stage2_slot_table_locked(st);
    }
    prewarm_placed.erase(std::remove_if(prewarm_placed.begin(), prewarm_placed.end(),
            [&](const prewarm_place & v) { return v.layer == (int32_t) il && v.slot / per == chunk; }),
            prewarm_placed.end());
    const auto cls_before = pager->class_of(pl, chunk, chunk_paging_age);
    pager->apply_free(pl, chunk, chunk_paging_age);
    recompute_window_bytes();
    k8_check_retained(st, arena, (size_t) chunk, retained,
            unmap_confirmed ? "chunk-paging-free" : "chunk-paging-free-quarantine");
    chunk_paging_trace_line(unmap_confirmed ? "free" : "free-quarantine", il, chunk, bytes,
            cls_before == llama_moe::chunk_pager::cls::hot ? "hot" :
            cls_before == llama_moe::chunk_pager::cls::warm ? "warm" : "cold");
    return unmap_confirmed ? bytes : 0;
}



/// 选一个可回收 chunk 并 free（压力/释放路径）。一次一个。
size_t llama_moe_slot_runtime::impl::chunk_paging_free_next() {
    if (!chunk_paging || !pager) {
        return 0;
    }
    if (pager->resident_chunks() <= pager->n_layers() * pager->base_chunks()) {
        return 0;   // 只剩 base chunk（rows>1 时每层多个）：不可回收
    }
    ++chunk_paging_age;
    chunk_paging_refresh();
    // 压力路径用"临时收紧预算一格"让 pager 按 cold/warm 选一个可回收 chunk；
    // 决策仍只由 pager 做，runtime 只执行一个事务。
    const int32_t orig_budget = pager->budget();
    pager->set_budget(pager->resident_chunks() - 1);
    auto a = pager->next(chunk_paging_age);
    if (physical_mode && a.k == llama_moe::chunk_pager::kind::free) {
        // The least-backed layer sets the shared prefill bank size.
        // Avoid growing the bank to pay for returning one Decode chunk.
        // Let the native pager rank eligible donors and retain its fallback.
        int32_t min_count = pager->chunks_per_layer();
        for (int32_t i = 0; i < pager->n_layers(); ++i) {
            min_count = std::min(min_count, pager->resident_chunks_in_layer(i));
        }
        if (pager->resident_chunks_in_layer(a.layer) == min_count) {
            std::vector<int32_t> skip;
            for (int32_t i = 0; i < pager->n_layers(); ++i) {
                if (pager->resident_chunks_in_layer(i) == min_count) skip.push_back(i);
            }
            const auto alternative = pager->next(chunk_paging_age, skip);
            if (alternative.k == llama_moe::chunk_pager::kind::free) {
                moe_log("physical donor layer=%d->%d minimum=%d", a.layer, alternative.layer, min_count);
                a = alternative;
            }
        }
        // Use native priority for ties. Never change the pressure-only path.
        if (capture_frame && pager->resident_chunks_in_layer(a.layer) > min_count) {
            const auto preferred = a;
            uint64_t best = UINT64_MAX;
            for (int i = 0; i < pager->n_layers(); ++i) {
                if (pager->resident_chunks_in_layer(i) <= min_count) continue;
                auto & st = layers[chunk_paging_layers[i]];
                std::lock_guard<std::mutex> lock(st.mutex);
                if (!st.manager || st.k8_group_width <= 0) continue;
                for (int g = pager->chunks_per_layer() - 1; g >= pager->base_chunks(); --g) {
                    if (!pager->can_free(i, g, chunk_paging_age)) continue;
                    const int first = g * st.k8_group_width;
                    const int last = std::min(first + st.k8_group_width, st.window_width);
                    if (first >= last || !st.manager->range_releasable(first, last)) continue;
                    const auto cost = st.manager->loan_cost(first, last);
                    if (cost < best || (cost == best && i == preferred.layer && g == preferred.chunk)) {
                        best = cost;
                        a.layer = i;
                        a.chunk = g;
                    }
                }
            }
        }
    }
    pager->set_budget(orig_budget);
    if (a.k != llama_moe::chunk_pager::kind::free) {
        return 0;
    }
    return k8_release_chunk((size_t) chunk_paging_layers[(size_t) a.layer], a.chunk);
}



/// 轮转分配一个 absent chunk（压力回落/restore_window_slabs 用）。一次一个。
size_t llama_moe_slot_runtime::impl::chunk_paging_alloc_next() {
    if (!chunk_paging || !pager || chunk_paging_alloc_blocked) {
        return 0;
    }
    // 与 tick/free 一致：映射前先收工预读 worker（幂等；压力 restore 也在
    // 队列静默时调用，这里只是不再依赖调用方）。
    lookahead.drain();
    drain_prefill_workers(true);
    release_or_quiesce_pf_delta_for_paging_op();
    if (physical_mode && paging_quarantined_bytes) return 0;
    const int32_t n = pager->n_layers();
    const int32_t chunks = pager->chunks_per_layer();
    if (n <= 0) {
        return 0;
    }
    if (pager->budget() != 0 && pager->resident_chunks() >= pager->budget()) {
        return 0;   // 预算已满：增长只由 shortage/tick 决定
    }
    // Return capacity to the original layer when possible. No cached
    // contents survive: k8_alloc_chunk installs empty, newly backed slots.
    if (physical_mode && return_frame && return_frame->home_layer >= 0) {
        const int32_t pl = return_frame->home_layer;
        const int32_t g = return_frame->home_chunk;
        if (pager->can_alloc(pl, g)) {
            return k8_alloc_chunk((size_t) chunk_paging_layers[pl], g, "restore");
        }
    }
    for (int32_t k = 0; k < n; ++k) {
        const int32_t pl = (int32_t) ((chunk_paging_restore_cursor + (size_t) k) % (size_t) n);
        for (int32_t g = 1; g < chunks; ++g) {
            if (pager->resident(pl, g)) {
                continue;
            }
            const size_t bytes = k8_alloc_chunk((size_t) chunk_paging_layers[(size_t) pl], g, "restore");
            chunk_paging_restore_cursor = (size_t) (pl + 1) % (size_t) n;
            if (bytes) {
                return bytes;
            }
        }
    }
    return 0;
}



bool llama_moe_slot_runtime::impl::chunk_paging_needs_tick() const {
    if (!chunk_paging || !pager) {
        return false;
    }
    if (chunk_paging_trace || chunk_pool_share_slots || global_spare_target > 0 ||
        chunk_paging_test_force_shortage) {
        return true;
    }
    if (pager->budget() != 0 && pager->resident_chunks() > pager->budget()) {
        return true;
    }
    if (llama_moe::chunk_paging_frid_can_skip_tick(
            full_resident_identity_active.load(std::memory_order_acquire),
            chunk_paging_trace, chunk_pool_share_slots, global_spare_target,
            chunk_paging_test_force_shortage, pager->budget(), pager->resident_chunks())) {
        return false;
    }
    if (!chunk_paging_alloc_blocked && !chunk_paging_test_no_tick_grow) {
        const bool budget_full = pager->budget() != 0 &&
            pager->resident_chunks() >= pager->budget();
        if (pager->online_rebalance_enabled()) {
            if (pager->has_rebalance_candidate(chunk_paging_age + 1)) {
                return true;
            }
            if (!budget_full && pager->has_alloc_target()) {
                return true;
            }
        } else {
            const bool budget_full_locked = budget_full && pager->has_evict_priority();
            if (!budget_full_locked && pager->has_alloc_target()) {
                return true;
            }
        }
        if (chunk_paging_grow_headroom && pager->has_absent_any() && !budget_full) {
            return true;
        }
    }
    return false;
}



/// decode 边界 tick：队列已静默（调用方 synchronize()）、lookahead 已 drain。
/// 每个 op 只处理一个 chunk，但一个边界允许串行多个 op（ops/time env 有上限）。
/// 返回净字节 (>0 分配 / <0 释放 / 0 无动作)。
int64_t llama_moe_slot_runtime::impl::chunk_paging_tick(int64_t sync_us) {
    if (!chunk_paging || !pager) {
        return 0;
    }
    // 单调 decode 边界序号（trace 契约字段 `tick`）。即使本次无动作也递增。
    ++chunk_paging_tick_seq;
    // In bank mode slot_to_expert describes the prefill bank. Shared-pool
    // decisions and ownership checks require decode-window mappings.
    if (decode_active.load(std::memory_order_relaxed) != 0 || (chunk_pool_share_slots && !was_window)) {
        return 0;
    }
    // A speculative verification boundary may run the optional rebalance
    // before the Prefill -> Decode barrier. Draining its ledgers here would
    // free borrowed mappings before the barrier can restore their owners.
    // Explicit pressure release and a reduced pager budget still take priority.
    if (physical_mode && pf_delta_in_use.load(std::memory_order_acquire) &&
        (pager->budget() == 0 || pager->resident_chunks() <= pager->budget())) {
        std::lock_guard<std::mutex> lock(pf_delta_mutex);
        for (const auto & dc : pf_delta_owned) {
            if (dc.home_layer >= 0 && dc.buf && !dc.quarantined) {
                moe_log("physical defer rebalance for outstanding bank loans");
                return 0;
            }
        }
    }
    lookahead.drain();
    drain_prefill_workers(true);
    release_or_quiesce_pf_delta_for_paging_op();
    struct tick_scope {
        bool & active;
        ~tick_scope() { active = false; }
    } scope{in_shared_tick};
    in_shared_tick = true;
    const int64_t t_begin = now_ns();
    const int64_t deadline = chunk_paging_tick_ms > 0
            ? t_begin + (int64_t) chunk_paging_tick_ms * 1000000
            : 0;
    int64_t total = 0;
    int32_t ops = 0;
    if (chunk_paging_pool_debug) {
        for (size_t pl = 0; pl < chunk_paging_layers.size(); ++pl) {
            const size_t il = (size_t) chunk_paging_layers[pl];
            auto & st = layers[il];
            if (!st.mutex.try_lock()) {
                moe_log("POOLDBG tick=%lld layer=%zu mutex held after refresh (same thread)",
                        (long long) chunk_paging_tick_seq, il);
            } else {
                st.mutex.unlock();
            }
        }
    }
    size_t alloc_bytes = 0;
    size_t free_bytes = 0;
    // P2：本边界开始时的可用内存。只在门限开启时才读 /proc（默认路径零开销），
    // 每 tick 读一次，每个 op 用同一份快照做门限判断（不额外增加 /proc 抖动）。
    chunk_paging_memavail_kb = chunk_paging_grow_floor_kb > 0
            ? moe_read_proc_value("/proc/meminfo", "MemAvailable")
            : -1;
    pager->set_memavail_kb(chunk_paging_memavail_kb);
    pager->set_grow_floor_kb(chunk_paging_grow_floor_kb);
    // headroom 增长：pager 只在"无 shortage + 内存富余"时走 headroom 分支。
    // 关闭时把门限留在 pager 里（供 shortage 分支做内存门限），但没有 shortage
    // 就不会有任何动作 —— 与旧实现一致。
    int32_t alloc_shortage = 0;
    int32_t alloc_headroom = 0;
    // 同一个边界内所有 op 共享一个 age：pager 会拒绝回收"同 age 刚 alloc"的
    // chunk，这正是防抖语义（pager 契约）。
    ++chunk_paging_age;
    std::vector<int32_t> skip_free_layers;
    skip_free_layers.reserve(8);
    int32_t skip_attempts = 0;
    while (ops < chunk_paging_ops_max) {
        if (deadline != 0 && now_ns() >= deadline) {
            break;
        }
        // No readers or prefetch workers run between operations in this
        // boundary. apply_alloc/apply_free update the only changed groups.
        if (!chunk_pool_share_slots || (ops == 0 && skip_attempts == 0)) chunk_paging_refresh();
        if (chunk_paging_test_force_shortage) {
            for (int32_t pl2 = 0; pl2 < pager->n_layers(); ++pl2) pager->note_shortage(pl2);
        }
        if (chunk_paging_pool_debug) {
            for (size_t pl = 0; pl < chunk_paging_layers.size(); ++pl) {
                const size_t il = (size_t) chunk_paging_layers[pl];
                auto & st = layers[il];
                if (!st.mutex.try_lock()) {
                    moe_log("POOLDBG tick=%lld layer=%zu held after refresh-in-loop mutex=%p",
                            (long long) chunk_paging_tick_seq, il, (void *) &st.mutex);
                } else {
                    st.mutex.unlock();
                    if (il == 0 || il == 26) {
                        moe_log("POOLDBG tick=%lld layer=%zu probe free mutex=%p tid=%lu",
                                (long long) chunk_paging_tick_seq, il, (void *) &st.mutex,
                                (unsigned long) std::hash<std::thread::id>{}(std::this_thread::get_id()));
                    }
                }
            }
        }
        const auto a = pager->next(chunk_paging_age, skip_free_layers);
        if (a.none()) {
            break;
        }
        if (a.k == llama_moe::chunk_pager::kind::alloc) {
            if (chunk_paging_alloc_blocked) {
                break;
            }
            if (chunk_paging_test_no_tick_grow) {
                break;   // test-only：冻结 tick 增长（pressure restore 仍可 alloc）
            }
            // headroom 增长总开关（P2）：关闭时只接受 shortage 驱动的 alloc。
            if (a.why == llama_moe::chunk_pager::reason::headroom &&
                !chunk_paging_grow_headroom) {
                break;
            }
            // 内存门限的**精确**复核：pager 用的是 tick 开始时的快照，这里扣掉
            // 本 tick 已经分配掉的字节和这一个 chunk 的字节。快照之后别的进程
            // 也可能吃掉内存 —— 那个延迟由"下个 tick 重新读"兜住。
            const bool is_rebalance = a.why == llama_moe::chunk_pager::reason::rebalance_alloc;
            if (chunk_paging_grow_floor_kb > 0 && chunk_paging_memavail_kb >= 0 &&
                !(is_rebalance && free_bytes >= chunk_paging_chunk_bytes)) {
                const int64_t need_kb = (int64_t) (chunk_paging_chunk_bytes / 1024);
                const int64_t net_alloc_kb = alloc_bytes > free_bytes
                        ? (int64_t) ((alloc_bytes - free_bytes) / 1024) : 0;
                if (!pager->memavail_allows(need_kb + net_alloc_kb)) {
                    if (chunk_paging_trace) {
                        moe_profile_log("{\"ev\":\"chunk-paging-gate\",\"tick\":%lld,"
                                "\"reason\":\"memavail\",\"memavail_kb\":%lld,\"need_kb\":%lld,"
                                "\"floor_kb\":%lld,\"ops\":%d}",
                                (long long) chunk_paging_tick_seq,
                                (long long) chunk_paging_memavail_kb, (long long) need_kb,
                                (long long) chunk_paging_grow_floor_kb, (int) ops);
                    }
                    break;
                }
            }
            const bool headroom = a.why == llama_moe::chunk_pager::reason::headroom;
            const char * alloc_reason = is_rebalance ? "rebalance" : (headroom ? "headroom" : "shortage");
            const size_t previous_pool_bytes = chunk_pool_bytes;
            const size_t bytes = k8_alloc_chunk(
                    (size_t) chunk_paging_layers[(size_t) a.layer], a.chunk, alloc_reason);
            if (bytes == 0) {
                break;   // 事务失败：不 apply，下个边界重试同一动作
            }
            if (is_rebalance) {
                const uint64_t moves = pager->counters().rebalance_moves;
                if (chunk_paging_trace || moves <= 24 || (moves % 8) == 0) {
                    moe_log("chunk-paging: rebalance move#%llu recv=L%d chunk=%d res=%d/%d "
                            "miss_ema=%.2f hit_rate=%.1f%% resident=%d/%d",
                            (unsigned long long) moves,
                            (int) chunk_paging_layers[(size_t) a.layer], (int) a.chunk,
                            (int) pager->resident_chunks_in_layer(a.layer),
                            (int) pager->chunks_per_layer(),
                            pager->layer_miss_ema(a.layer),
                            pager->layer_hit_rate(a.layer) * 100.0,
                            (int) pager->resident_chunks(), (int) pager->budget());
                }
            } else if (headroom) {
                ++alloc_headroom;
            } else {
                ++alloc_shortage;
            }
            const size_t allocated = chunk_pool_share_slots ? chunk_pool_bytes - previous_pool_bytes : bytes;
            alloc_bytes += allocated;
            total += (int64_t) allocated;
        } else {
            // free：超预算时无条件执行；"腾位置"分支只在确实有层需要增长
            // （shortage + absent，或在线重平衡 rebalance_free）时执行，避免陈旧 shortage 造成 free/alloc 抖动。
            // 内存紧张时也不腾位置：腾出来紧接着要 alloc，而 alloc 已被内存门限
            // 挡住 → 白丢一个 chunk 的专家（pager 侧同样不会再给这种动作）。
            const bool over = pager->budget() != 0 &&
                    pager->resident_chunks() > pager->budget();
            const bool is_rebalance = a.why == llama_moe::chunk_pager::reason::rebalance_free;
            if (!over && ((!is_rebalance && !chunk_paging_shortage_allocatable()) ||
                          (is_rebalance && (chunk_paging_alloc_blocked || chunk_paging_test_no_tick_grow)) ||
                          !pager->memavail_allows(0))) {
                break;
            }
            const size_t bytes = k8_release_chunk(
                    (size_t) chunk_paging_layers[(size_t) a.layer], a.chunk);
            if (bytes == 0) {
                // 池 churn 或在线重平衡：该层无法释放时换一个可回收层再试（有界次数）。
                if ((chunk_paging_pool_chunks_eff > 0 || is_rebalance) && skip_attempts < 8) {
                    skip_free_layers.push_back(a.layer);
                    ++skip_attempts;
                    continue;
                }
                break;
            }
            if (is_rebalance) {
                pager->note_rebalance_free(a.layer, chunk_paging_age);
            }
            // Detaching a layer keeps a pool backing mapped for reuse.
            if (!chunk_pool_share_slots) {
                free_bytes += bytes;
                total -= (int64_t) bytes;
            }
        }
        ++ops;
    }
    if (chunk_pool_share_slots) {
        for (int32_t il : chunk_paging_layers) {
            if (ops >= chunk_paging_ops_max || (deadline && now_ns() >= deadline) ||
                !pager->memavail_allows((chunk_paging_chunk_bytes + alloc_bytes) / 1024)) break;
            const size_t before = chunk_pool_bytes;
            if (expand_shared_binding((size_t) il)) ++ops;
            alloc_bytes += chunk_pool_bytes - before;
            total += (int64_t) (chunk_pool_bytes - before);
        }
    }
    if (global_spare_target && !chunk_paging_alloc_blocked && !chunk_paging_test_no_tick_grow) {
        publish_cold_offers();
        if (advance_spare && chunk_pool_alive >= chunk_pool_target) {
            for (int il : chunk_paging_layers) {
                if (ops >= chunk_paging_ops_max || (deadline && now_ns() >= deadline)) break;
                if (prepare_spare(il)) ++ops;
            }
        }
        // Count physical holes only when the pool can actually grow.
        size_t spare = chunk_pool_alive < chunk_pool_target ? global_spare_slots() : global_spare_target;
        while (spare < (size_t) global_spare_target && ops < chunk_paging_ops_max &&
               (!deadline || now_ns() < deadline) && chunk_pool_alive < chunk_pool_target &&
               pager->memavail_allows((alloc_bytes + chunk_paging_chunk_bytes) / 1024)) {
            const size_t bytes = restore_chunk_pool_one();
            if (!bytes) break;
            alloc_bytes += bytes;
            total += bytes;
            ++ops;
            spare += chunk_slots;
            if (chunk_paging_trace) moe_log("chunk-slot-refill tick=%lld spare=%zu target=%d",
                    (long long) chunk_paging_tick_seq, spare, global_spare_target);
        }
    }
    if (progressive_boot.pending() && !chunk_paging_alloc_blocked && !chunk_paging_test_no_tick_grow &&
        ops < chunk_paging_ops_max && (!deadline || now_ns() < deadline)) {
        if (pf_delta_in_use.load(std::memory_order_acquire) ||
            pf_delta_prealloc_active.load(std::memory_order_acquire)) {
            release_pf_delta_pool();
        }
        const int32_t tick_boot_cap = std::min<int32_t>(2, std::max<int32_t>(1, chunk_paging_ops_max - ops));
        const int32_t rem_ms = deadline > 0
                ? (int32_t) std::max<int64_t>(1, (deadline - now_ns()) / 1000000LL)
                : 0;
        const int64_t boot_bytes = progressive_boot_step(tick_boot_cap, rem_ms);
        if (boot_bytes > 0) {
            alloc_bytes += (size_t) boot_bytes;
            total += boot_bytes;
            ++ops;
        }
    }
    if (ops > 0) {
        mark_all_stage2_tables_dirty();
    }
    if (alloc_bytes > 0 && !full_resident_identity_active.load(std::memory_order_acquire)) {
        try_reenter_full_resident_identity();
    }
    const int64_t elapsed_us = (now_ns() - t_begin) / 1000;
    // 慢 tick 看门狗：单个边界远超时间预算时明确报出来（设备卡死排查用）。
    if (ops > 0 && chunk_paging_tick_ms > 0 &&
        elapsed_us > (int64_t) chunk_paging_tick_ms * 4000) {
        static int64_t last_warn_tick = -1000;
        if (chunk_paging_tick_seq - last_warn_tick >= 32) {
            last_warn_tick = chunk_paging_tick_seq;
            moe_log("chunk-paging: slow tick=%lld elapsed_us=%lld ops=%d resident=%d mapped=%zu",
                    (long long) chunk_paging_tick_seq, (long long) elapsed_us, (int) ops,
                    (int) pager->resident_chunks(), chunk_paging_mapped_bytes);
        }
    }
    if (chunk_paging_trace) {
        moe_profile_log("{\"ev\":\"chunk-paging-tick\",\"tick\":%lld,\"sync_ms\":%.3f,"
                "\"ops\":%d,\"alloc_bytes\":%zu,\"free_bytes\":%zu,\"mapped_bytes\":%zu,"
                "\"full_bytes\":%zu,\"resident\":%d,\"budget\":%d,\"age\":%lld,"
                "\"elapsed_us\":%lld,\"window_bytes\":%zu,\"generation\":%llu,"
                "\"alloc_shortage\":%d,\"alloc_headroom\":%d,\"memavail_kb\":%lld,"
                "\"grow_floor_kb\":%lld}",
                (long long) chunk_paging_tick_seq, sync_us / 1000.0, (int) ops,
                alloc_bytes, free_bytes, chunk_paging_mapped_bytes, chunk_paging_full_bytes,
                (int) pager->resident_chunks(), (int) pager->budget(),
                (long long) chunk_paging_age, (long long) elapsed_us,
                window_bytes, (unsigned long long) window_generation,
                (int) alloc_shortage, (int) alloc_headroom,
                (long long) chunk_paging_memavail_kb, (long long) chunk_paging_grow_floor_kb);
        if (chunk_pool_share_slots) {
            int live = 0, mixed = 0, mixed_base = 0;
            std::vector<int32_t> first(chunk_pool.size(), -1);
            for (size_t il = 0; il < chunk_pool_ledger.owner.size(); ++il) {
                auto & st = layers[il];
                std::unique_lock<std::mutex> lock(st.mutex, std::try_to_lock);
                if (!lock.owns_lock()) continue;
                for (size_t g = 0; g < st.shared_chunks.size(); ++g) {
                    const auto * shared = st.shared_chunks[g];
                    if (!shared) continue;
                    const int32_t idx = chunk_pool_ledger.owner[il][g];
                    GGML_ASSERT(idx >= 0 && (size_t) idx < first.size());
                    for (size_t offset = 0; offset < shared->owners.size(); ++offset) {
                        const size_t slot = g * st.k8_group_width + offset;
                        if (st.slot_to_expert[slot] < 0) continue;
                        GGML_ASSERT(shared->owners[offset].load() == st.shared_binding_base + (int32_t) g);
                        ++live;
                        if (first[idx] == -1) first[idx] = (int32_t) il;
                        else if (first[idx] >= 0 && first[idx] != (int32_t) il) {
                            first[idx] = -2;
                            ++mixed;
                            if (shared->primary) ++mixed_base;
                        }
                    }
                }
            }
            moe_log("chunk-slot-live tick=%lld slots=%d mixed_backings=%d mixed_base=%d",
                    (long long) chunk_paging_tick_seq, live, mixed, mixed_base);
        }
        // 冻结算账行：P0-RUN checker / 设备 runner 用它做账本闭合（累计值）。
        const auto & cs = pager->counters();
        moe_profile_log("{\"ev\":\"chunk-paging-done\",\"tick\":%lld,\"allocs\":%llu,"
                "\"frees\":%llu,\"rebalance_moves\":%llu,\"resident\":%d,\"resident_chunks\":%d,"
                "\"mapped_bytes\":%zu,\"full_bytes\":%zu,\"window_bytes\":%zu,"
                "\"pool_free\":%d,\"pool_bytes\":%zu,\"pool_maps\":%d,"
                "\"pool_payload_bytes\":%zu,\"pool_host_retained_bytes\":%zu,"
                "\"generation\":%llu}",
                (long long) chunk_paging_tick_seq,
                (unsigned long long) cs.allocs, (unsigned long long) cs.frees,
                (unsigned long long) cs.rebalance_moves,
                (int) pager->resident_chunks(), (int) pager->resident_chunks(),
                chunk_paging_mapped_bytes, chunk_paging_full_bytes, window_bytes,
                (int) chunk_pool_ledger.free.size(), chunk_pool_bytes,
                (int) (chunk_pool_alive - (int32_t) chunk_pool_ledger.unmapped.size()),
                chunk_pool_bytes, chunk_pool_host_retained_bytes,
                (unsigned long long) window_generation);
    }
    return total;
}



bool llama_moe_slot_runtime::impl::progressive_boot_pending() const {
    return progressive_boot.pending();
}



int64_t llama_moe_slot_runtime::impl::progressive_boot_step(int32_t max_chunks, int32_t max_ms) {
    if (!chunk_paging || !pager || !progressive_boot.pending() ||
        chunk_paging_alloc_blocked || decode_active.load(std::memory_order_relaxed) != 0) {
        return 0;
    }
    if (!in_shared_tick) {
        lookahead.drain();
        drain_prefill_workers(true);
        bool has_pf_borrowed = false;
        {
            std::lock_guard<std::recursive_mutex> plock(chunk_pool_mutex);
            has_pf_borrowed = !chunk_pool_ledger.pf_borrowed.empty();
        }
        if (llama_moe::pf_delta_should_release_for_progressive_boot(
                in_shared_tick,
                pf_delta_in_use.load(std::memory_order_acquire),
                pf_delta_prealloc_active.load(std::memory_order_acquire),
                has_pf_borrowed)) {
            release_pf_delta_pool();
        } else {
            join_pf_delta_prealloc(/*cancel=*/true);
        }
    }
    const int32_t limit = max_chunks > 0 ? max_chunks : chunk_paging_boot_step_chunks;
    const int64_t chunk_kb = (int64_t) ((chunk_paging_chunk_bytes + 1023) / 1024);
    const int64_t boot_reserve_kb = llama_moe::chunk_pager::resolve_prealloc_reserve_kib(
            chunk_paging_grow_high_explicit, chunk_paging_watermarks.grow_high_kb,
            chunk_paging_shrink_low_explicit, chunk_paging_watermarks.shrink_low_kb);
    int32_t target_cap = progressive_boot.target_chunks();
    const int32_t live_budget = pager->budget();
    if (live_budget > 0) {
        target_cap = target_cap > 0 ? std::min(target_cap, live_budget) : live_budget;
    }
    if (target_cap > 0 && pager->resident_chunks() >= target_cap) {
        progressive_boot.cancel();
        return 0;
    }

    const auto res = progressive_boot.run_step(
            limit, max_ms,
            [&](int32_t pl, int32_t g) {
                return pager->resident(pl, g);
            },
            [&]() {
                if (chunk_paging_alloc_blocked) {
                    return false;
                }
                if (target_cap > 0 && pager->resident_chunks() >= target_cap) {
                    return false;
                }
                const long avail_kb = pressure_read_avail_kb();
                if (avail_kb >= 0 && avail_kb - chunk_kb < boot_reserve_kb) {
                    return false;
                }
                return true;
            },
            [&](int32_t pl, int32_t g) -> size_t {
                if (pl < 0 || (size_t) pl >= chunk_paging_layers.size()) {
                    return 0;
                }
                return k8_alloc_chunk((size_t) chunk_paging_layers[(size_t) pl], g, "progressive-boot");
            },
            []() { return now_ns(); });

    if (res.ram_stopped && pager->resident_chunks() < chunk_paging_full_budget_chunks) {
        chunk_paging_budget_chunks = pager->resident_chunks();
        pager->set_budget(chunk_paging_budget_chunks);
    }
    if (res.allocated_chunks > 0) {
        mark_all_stage2_tables_dirty();
    }
    if (res.completed_now) {
        const double total_ms = progressive_boot.start_ns() > 0
                ? (now_ns() - progressive_boot.start_ns()) / 1e6
                : 0.0;
        moe_log("chunk-paging: progressive-boot complete: expanded %d chunk(s) (%.2f MiB) in %.1f ms -> resident=%d/%d (mapped=%.2f MiB, ram_stopped=%d)",
                (int) progressive_boot.total_allocated_chunks(),
                progressive_boot.total_allocated_bytes() / 1024.0 / 1024.0,
                total_ms,
                (int) pager->resident_chunks(), (int) chunk_paging_full_budget_chunks,
                chunk_paging_mapped_bytes / 1024.0 / 1024.0,
                res.ram_stopped ? 1 : 0);
        if (llama_moe::should_try_frid_reentry_after_progressive_boot(
                res.completed_now, res.ram_stopped, in_shared_tick,
                full_resident_identity_active.load(std::memory_order_acquire))) {
            try_reenter_full_resident_identity();
        }
        if (env.prewarm_fill_empty && !model.moe_phase_reuse() && !in_shared_tick &&
            !full_resident_identity_active.load(std::memory_order_acquire)) {
            prewarm_fill_empty_slots(-1);
        } else if (prewarm_enabled && !prewarm_ready && !model.moe_phase_reuse() && !in_shared_tick) {
            prewarm_windows(-1);
        }
    }
    return (int64_t) res.allocated_bytes;
}
