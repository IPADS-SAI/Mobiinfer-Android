// MoE slot runtime: prefetch batch projection/install, slot-ID tensor I/O,
// pending install, packed wave installation, and managed wait.

#include "llama-moe-slot-impl.h"

using namespace llama_moe_detail;

// ── R4a：预读 batch 的认领 / 排序 / 合并 / 发布 ─────────────────────────
void llama_moe_slot_runtime::impl::record_prefetch_projection(const llama_moe::prefetch_merge::stats & p) {
    if (p.experts <= 0) return;
    pf_proj_runs.fetch_add((uint64_t) p.runs, std::memory_order_relaxed);
    pf_proj_syscalls.fetch_add((uint64_t) p.syscalls, std::memory_order_relaxed);
    pf_proj_experts.fetch_add((uint64_t) p.experts, std::memory_order_relaxed);
    pf_proj_zerocopy.fetch_add((uint64_t) p.zerocopy_runs, std::memory_order_relaxed);
    pf_proj_scatter.fetch_add((uint64_t) p.scatter_runs, std::memory_order_relaxed);
}



void llama_moe_slot_runtime::impl::project_prefetch_tasks(const std::vector<lookahead_expert_prefetch::task> & tasks) {
    // 是否投影已由调用方的 decide().project_prefetch 决定；这里只防空批/单专家。
    if (tasks.size() < 2) return;
    const auto & st = layers[(size_t) tasks.front().layer];
    std::vector<llama_moe::prefetch_merge::item> items;
    items.reserve(tasks.size());
    for (const auto & t : tasks) {
        llama_moe::prefetch_merge::item it;
        it.layer  = t.layer;
        it.expert = t.expert;
        it.slot   = t.to_window ? t.request.slot : t.slot;
        it.pos    = (t.expert >= 0 && (size_t) t.expert < st.expert_to_pos.size())
            ? st.expert_to_pos[(size_t) t.expert] : -1;
        items.push_back(it);
    }
    const auto plan = llama_moe::prefetch_merge::plan_batch(
        items, 1, merge_max_experts(), false);
    record_prefetch_projection(plan.projection);
}



/// 单专家读：与 lookahead.init 里的 read_fn 完全同构（mode=0 / 回退 / mode=1
/// 都走它）。
lookahead_expert_prefetch::read_result llama_moe_slot_runtime::impl::read_prefetch_one(const lookahead_expert_prefetch::task & t) {
    if (direct_prefetch) {
        return prefetch_direct_expert(t.layer, t.expert);
    }
    auto & st = layers[(size_t) t.layer];
    if (t.to_window && st.manager) {
        return install_managed_prefetch(t.layer, t.expert, t.request);
    }
    if (t.to_window) {
        return install_prefetch_into_window(t.layer, t.expert);
    }
    read_expert_directv(st, t.expert, t.slot);
    return lookahead_expert_prefetch::read_result::published;
}



/// 同一层同一 epoch 的一批预读 task。
///
/// mode=0 / 单专家 / io_budget / dummy-skip：逐专家走旧路径（mode=1 先算投影）。
/// mode=2：先按 expert_to_pos 排序再认领 slot（让相邻专家更容易落到相邻 slot），
/// 连续 position 切 run，一次 preadv 落各 slot；成功后逐个 finish/publish。
/// 任何 run 失败都重读**整个 run**（见 execute_plan）。
std::vector<lookahead_expert_prefetch::read_result> llama_moe_slot_runtime::impl::install_prefetch_batch(
    const std::vector<lookahead_expert_prefetch::task> & tasks) {
    using pf_result = lookahead_expert_prefetch::read_result;
    std::vector<pf_result> results(tasks.size(), pf_result::skipped);
    const int n = (int) tasks.size();
    if (n <= 0) return results;
    if (direct_prefetch) {
        for (int i = 0; i < n; ++i) results[(size_t) i] = prefetch_direct_expert(tasks[(size_t) i].layer, tasks[(size_t) i].expert);
        return results;
    }

    // 预读合并的门控统一由纯函数给出：mode=0 / 单专家 / io_budget /
    // dummy-skip 都只走逐专家路径；mode=1 与「运行期被禁用」仍保留投影。
    const llama_moe::merge_gate::decision gate = llama_moe::merge_gate::decide({
        merge_reads_mode(), merge_prefetch_mode(), io_budget ? 1 : 0, read_mode(),
        n, false, true});
    record_merge_gate_prefetch(gate, n);
    if (!gate.project_prefetch) {
        // mode=0，或 n==1（改动前的单专家早退：连投影都不算）。
        for (int i = 0; i < n; ++i) results[(size_t) i] = read_prefetch_one(tasks[(size_t) i]);
        return results;
    }
    // 只统计 / 运行期禁用合并：投影先算，实际仍逐专家。
    if (!gate.merge_prefetch) {
        project_prefetch_tasks(tasks);
        for (int i = 0; i < n; ++i) results[(size_t) i] = read_prefetch_one(tasks[(size_t) i]);
        return results;
    }

    const int32_t layer = tasks.front().layer;
    if (layer < 0 || (size_t) layer >= layers.size()) {
        for (int i = 0; i < n; ++i) results[(size_t) i] = read_prefetch_one(tasks[(size_t) i]);
        return results;
    }
    auto & st = layers[(size_t) layer];
    if (st.slab_released ||
        layer_stage2_bypasses_lookahead(st, active_step_n_rows.load(std::memory_order_acquire))) {
        return results;
    }
    const bool window_mode = tasks.front().to_window;

    struct claim_state {
        bool active = false;
        bool finished = false;
        llama_moe::slot_manager::ticket request;
        int32_t slot = -1;
    };
    std::vector<claim_state> claims((size_t) n);

    // 先按物理 position 排序再认领：不改数据落点语义，只让 slot 分配更连续。
    std::vector<int> sorted((size_t) n);
    std::iota(sorted.begin(), sorted.end(), 0);
    std::stable_sort(sorted.begin(), sorted.end(), [&](int a, int b) {
        const int32_t ea = tasks[(size_t) a].expert;
        const int32_t eb = tasks[(size_t) b].expert;
        const int32_t pa = (ea >= 0 && (size_t) ea < st.expert_to_pos.size()) ? st.expert_to_pos[(size_t) ea] : INT32_MAX;
        const int32_t pb = (eb >= 0 && (size_t) eb < st.expert_to_pos.size()) ? st.expert_to_pos[(size_t) eb] : INT32_MAX;
        if (pa != pb) return pa < pb;
        return a < b;
    });

    for (int i : sorted) {
        const auto & t = tasks[(size_t) i];
        if (t.expert < 0 || (size_t) t.expert >= st.expert_to_pos.size() ||
            st.expert_to_pos[(size_t) t.expert] < 0) {
            continue;
        }
        if (t.to_window && st.manager) {
            auto context = handoff_request({t.job, t.epoch, t.layer, t.rows, "prefetch", 0, "window"}, t.request);
            handoff_trace.emit("PF_CLAIM_WAIT", context, t.expert);
            llama_moe::slot_manager::result r;
            {
                std::lock_guard<std::mutex> lock(st.mutex);
                handoff_trace.emit("PF_CLAIM_LOCKED", context, t.expert);
                r = st.manager->start_queued(t.request);
                context = handoff_request(context, r.request ? r.request : t.request);
                handoff_trace.emit("PF_CLAIM_RESULT", context, t.expert, r.request.slot, (int32_t) r.action);
                if (r.owner) trace_managed_claim(st, r, context);
            }
            if (!r.owner) {
                if (r.action == llama_moe::slot_manager::outcome::stale) {
                    ++manager_stale; handoff_trace.emit("CANCELLED_STALE_TASK", context, t.expert);
                } else {
                    moe_handoff_detail detail;
                    const bool quota = r.action == llama_moe::slot_manager::outcome::writer_limit;
                    detail.reason = quota ? "writer_limit" : "capacity";
                    if (quota) ++manager_quota_skipped; else ++manager_capacity_skipped;
                    handoff_trace.emit("REQUEST_CANCELLED", context, t.expert, -1, (int32_t) r.action, 0, {}, detail);
                }
                continue;
            }
            claims[(size_t) i].active = true;
            claims[(size_t) i].request = r.request;
            claims[(size_t) i].slot = r.request.slot;
        } else if (t.to_window) {
            auto context = handoff_thread.context; context.io_id = handoff_trace.new_io_id();
            handoff_trace.emit("PF_CLAIM_WAIT", context, t.expert);
            int32_t slot = -1;
            {
                std::lock_guard<std::mutex> lock(st.mutex);
                handoff_trace.emit("PF_CLAIM_LOCKED", context, t.expert);
                slot = claim_slot_in_window(st, t.expert, false, handoff_trace.enabled() ? &context : nullptr);
                handoff_trace.emit("PF_CLAIM_RESULT", context, t.expert, slot, slot >= 0 ? 1 : 0);
                if (slot >= 0) handoff_trace.emit("LEGACY_SLOT_CLAIM", context, t.expert, slot);
            }
            if (slot < 0) {
                continue;
            }
            claims[(size_t) i].active = true;
            claims[(size_t) i].slot = slot;
        } else {
            // 乒乓区：slot 在 arm() 时已固化，且 cap=1，不存在并发重复。
            if (t.slot < 0) continue;
            claims[(size_t) i].active = true;
            claims[(size_t) i].slot = t.slot;
        }
    }

    std::vector<pfmerge::item> items;
    std::vector<int> src;
    items.reserve((size_t) n);
    src.reserve((size_t) n);
    for (int i = 0; i < n; ++i) {
        if (!claims[(size_t) i].active) continue;
        pfmerge::item it;
        it.layer  = layer;
        it.expert = tasks[(size_t) i].expert;
        it.slot   = claims[(size_t) i].slot;
        it.pos    = st.expert_to_pos[(size_t) it.expert];
        items.push_back(it);
        src.push_back(i);
    }
    if (items.empty()) {
        return results;
    }

    const auto plan = pfmerge::plan_batch(items, 2, merge_max_experts(), true);
    record_prefetch_projection(plan.projection);

    auto finish_item = [&](int idx, bool data_ready) {
        const int ti = src[(size_t) idx];
        const auto & t = tasks[(size_t) ti];
        auto & c = claims[(size_t) ti];
        auto context = handoff_request({t.job, t.epoch, t.layer, t.rows, "prefetch", 0,
            t.to_window ? "window" : "bank"}, c.request);
        if (t.to_window && st.manager) {
            moe_handoff_scope scope(handoff_trace.enabled() ? &handoff_trace : nullptr, context,
                                    t.expert, c.slot);
            handoff_trace.emit("PF_READ_SUBMIT", context, t.expert, c.slot);
            (void) read_managed_expert(st, c.request, llama_moe::io_admission::origin::prefetch,
                                       false, data_ready);
            handoff_trace.emit("PF_PUBLISH_WAIT", context, t.expert, c.slot);
            std::lock_guard<std::mutex> lock(st.mutex);
            handoff_trace.emit("PF_PUBLISH_LOCKED", context, t.expert, c.slot);
            const bool accepted = finish_managed(st, c.request, context, true);
            if (accepted) {
                ++st.n_prefetch_published;
                mark_stage2_table_dirty(st);
            }
            results[(size_t) ti] = accepted ? pf_result::published : pf_result::discarded;
        } else {
            if (!data_ready) {
                moe_handoff_scope scope(handoff_trace.enabled() ? &handoff_trace : nullptr, context,
                                        t.expert, c.slot);
                handoff_trace.emit("IO_OWNER", context, t.expert, c.slot,
                    (int32_t) llama_moe::slot_manager::origin::prefetch);
                read_expert_directv(st, t.expert, c.slot, window_mode);
            }
            if (t.to_window) {
                std::lock_guard<std::mutex> lock(st.mutex);
                const bool published = publish_slot_in_window(st, t.expert, c.slot);
                results[(size_t) ti] = published ? pf_result::published : pf_result::discarded;
            } else {
                results[(size_t) ti] = pf_result::published;
            }
        }
        c.finished = true;
    };

    pfmerge::exec_stats exec;
    try {
        exec = pfmerge::execute_plan(plan,
            [&](const std::vector<int> & order, const pfmerge::unit & u) {
                run_io_outcome out;
                return read_prefetch_run_directv(st, items, order, u, window_mode, out);
            },
            [&](int idx) { finish_item(idx, false); },
            [&](const std::vector<int> & order, const pfmerge::unit & u) {
                for (int j = 0; j < u.count; ++j) {
                    finish_item(order[(size_t) (u.first + j)], true);
                }
            },
            [&](const pfmerge::unit & u, const char * reason) {
                moe_log("prefetch-merge: merged run (count=%d) threw (%s); falling back to per-expert reads",
                        u.count, reason ? reason : "unknown");
            });
    } catch (...) {
        const auto error = std::current_exception();
        for (int i = 0; i < n; ++i) {
            auto & c = claims[(size_t) i];
            if (!c.active || c.finished) continue;
            const auto & t = tasks[(size_t) i];
            auto context = handoff_request({t.job, t.epoch, t.layer, t.rows, "prefetch", 0,
                t.to_window ? "window" : "bank"}, c.request);
            if (t.to_window && st.manager) {
                std::lock_guard<std::mutex> lock(st.mutex);
                finish_managed(st, c.request, context, false, error);
            } else if (t.to_window) {
                std::lock_guard<std::mutex> lock(st.mutex);
                if ((size_t) c.slot < st.slot_to_expert.size() &&
                    st.slot_to_expert[(size_t) c.slot] == kSlotPending) {
                    clear_legacy_pf_fresh(st, c.slot, false);
                    st.slot_to_expert[(size_t) c.slot] = kSlotFree;
                }
            }
            c.finished = true;
        }
        throw;
    }

    pf_exec_runs.fetch_add((uint64_t) exec.merged_runs, std::memory_order_relaxed);
    pf_exec_experts.fetch_add((uint64_t) exec.experts, std::memory_order_relaxed);
    pf_exec_zerocopy.fetch_add((uint64_t) exec.zerocopy_runs, std::memory_order_relaxed);
    pf_exec_scatter.fetch_add((uint64_t) exec.scatter_runs, std::memory_order_relaxed);
    pf_exec_fallback.fetch_add((uint64_t) exec.fallback_runs, std::memory_order_relaxed);
    pf_exec_saved.fetch_add((uint64_t) exec.syscalls_saved(), std::memory_order_relaxed);
    return results;
}



void llama_moe_slot_runtime::impl::read_i32_ids(const ggml_tensor * tensor, std::vector<int32_t> & ids) const {
    const int64_t n_ids = tensor->ne[0];
    const int64_t n_tokens = tensor->ne[1];
    const size_t row_bytes = (size_t) n_ids * sizeof(int32_t);
    const size_t total_bytes = (size_t) n_tokens * row_bytes;
    ids.resize((size_t) (n_ids * n_tokens));
    const bool contiguous = tensor->nb[0] == sizeof(int32_t) &&
                            (n_tokens <= 1 || tensor->nb[1] == row_bytes);
    if (const uint8_t * src = host_data(tensor)) {
        if (contiguous) {
            memcpy(ids.data(), src, total_bytes);
            return;
        }
        for (int64_t token = 0; token < n_tokens; ++token) {
            memcpy(ids.data() + token * n_ids, src + (size_t) token * tensor->nb[1], row_bytes);
        }
        return;
    }
    if (contiguous) {
        ggml_backend_tensor_get(tensor, ids.data(), 0, total_bytes);
        return;
    }
    for (int64_t token = 0; token < n_tokens; ++token) {
        ggml_backend_tensor_get(
            tensor,
            ids.data() + token * n_ids,
            (size_t) token * tensor->nb[1],
            row_bytes);
    }
}



void llama_moe_slot_runtime::impl::write_slab_ids(ggml_tensor * tensor, const std::vector<int32_t> & slots, int32_t half) const {
    const int64_t n_ids = tensor->ne[0];
    const int64_t n_tokens = tensor->ne[1];
    if (tensor->ne[2] != 2) throw std::runtime_error("slab ids tensor must have 2 planes");
    if (slots.size() != (size_t) (n_ids * n_tokens)) throw std::runtime_error("slab id count mismatch");
    std::vector<int32_t> ids0((size_t) (n_ids * n_tokens)), ids1((size_t) (n_ids * n_tokens));
    for (size_t i = 0; i < slots.size(); ++i) {
        const int32_t s = slots[i];
        ids0[i] = s < half ? s : half;
        ids1[i] = s >= half ? s - half : half;
    }
    if (uint8_t * dst = host_data(tensor)) {
        const size_t row = (size_t) n_ids * sizeof(int32_t);
        for (int64_t t = 0; t < n_tokens; ++t) {
            memcpy(dst + (size_t) t * tensor->nb[1], ids0.data() + t * n_ids, row);
            memcpy(dst + (size_t) t * tensor->nb[1] + tensor->nb[2], ids1.data() + t * n_ids, row);
        }
        return;
    }
    for (int64_t t = 0; t < n_tokens; ++t) {
        const size_t row = (size_t) n_ids * sizeof(int32_t);
        ggml_backend_tensor_set(tensor, ids0.data() + t * n_ids, (size_t) t * tensor->nb[1], row);
        ggml_backend_tensor_set(tensor, ids1.data() + t * n_ids, (size_t) t * tensor->nb[1] + tensor->nb[2], row);
    }
}



void llama_moe_slot_runtime::impl::write_i32_ids(ggml_tensor * tensor, const std::vector<int32_t> & ids) const {
    const int64_t n_ids = tensor->ne[0];
    const int64_t n_tokens = tensor->ne[1];
    const size_t row_bytes = (size_t) n_ids * sizeof(int32_t);
    const size_t total_bytes = (size_t) n_tokens * row_bytes;
    if (ids.size() != (size_t) (n_ids * n_tokens)) {
        throw std::runtime_error("MoE slot id count does not match tensor shape");
    }
    const bool contiguous = tensor->nb[0] == sizeof(int32_t) &&
                            (n_tokens <= 1 || tensor->nb[1] == row_bytes);
    if (uint8_t * dst = host_data(tensor)) {
        if (contiguous) {
            memcpy(dst, ids.data(), total_bytes);
            return;
        }
        for (int64_t token = 0; token < n_tokens; ++token) {
            memcpy(dst + (size_t) token * tensor->nb[1], ids.data() + token * n_ids, row_bytes);
        }
        return;
    }
    if (contiguous) {
        ggml_backend_tensor_set(tensor, ids.data(), 0, total_bytes);
        return;
    }
    for (int64_t token = 0; token < n_tokens; ++token) {
        ggml_backend_tensor_set(
            tensor,
            ids.data() + token * n_ids,
            (size_t) token * tensor->nb[1],
            row_bytes);
    }
}



void llama_moe_slot_runtime::impl::fill_i32_ids_noexcept(ggml_tensor * tensor, int32_t value) const noexcept {
    if (!tensor || !tensor->data || tensor->type != GGML_TYPE_I32 ||
        tensor->ne[0] <= 0 || tensor->ne[1] <= 0) {
        return;
    }
    const int64_t n_ids = tensor->ne[0];
    const int64_t n_tokens = tensor->ne[1];
    const size_t row_bytes = (size_t) n_ids * sizeof(int32_t);
    const bool contiguous = tensor->nb[0] == sizeof(int32_t) &&
                            (n_tokens <= 1 || tensor->nb[1] == row_bytes);

    int32_t chunk[256];
    for (int32_t & slot : chunk) {
        slot = value;
    }

    if (uint8_t * dst = host_data(tensor)) {
        if (contiguous && (value == 0 || value == -1)) {
            memset(dst, value == -1 ? 0xFF : 0x00, (size_t) n_tokens * row_bytes);
            return;
        }
        for (int64_t token = 0; token < n_tokens; ++token) {
            uint8_t * row_dst = dst + (size_t) token * tensor->nb[1];
            if (tensor->nb[0] == sizeof(int32_t) && (value == 0 || value == -1)) {
                memset(row_dst, value == -1 ? 0xFF : 0x00, row_bytes);
            } else {
                for (int64_t i = 0; i < n_ids; ++i) {
                    memcpy(row_dst + (size_t) i * tensor->nb[0], &value, sizeof(int32_t));
                }
            }
        }
        return;
    }

    try {
        if (contiguous) {
            size_t remaining = (size_t) n_ids * (size_t) n_tokens;
            size_t byte_off = 0;
            while (remaining > 0) {
                const size_t take = std::min(remaining, sizeof(chunk) / sizeof(chunk[0]));
                const size_t bytes = take * sizeof(int32_t);
                ggml_backend_tensor_set(tensor, chunk, byte_off, bytes);
                byte_off += bytes;
                remaining -= take;
            }
            return;
        }
        for (int64_t token = 0; token < n_tokens; ++token) {
            const size_t row_off = (size_t) token * tensor->nb[1];
            if (tensor->nb[0] == sizeof(int32_t)) {
                size_t remaining = (size_t) n_ids;
                size_t col_off = 0;
                while (remaining > 0) {
                    const size_t take = std::min(remaining, sizeof(chunk) / sizeof(chunk[0]));
                    const size_t bytes = take * sizeof(int32_t);
                    ggml_backend_tensor_set(tensor, chunk, row_off + col_off, bytes);
                    col_off += bytes;
                    remaining -= take;
                }
            } else {
                for (int64_t i = 0; i < n_ids; ++i) {
                    ggml_backend_tensor_set(tensor, &value, row_off + (size_t) i * tensor->nb[0], sizeof(int32_t));
                }
            }
        }
    } catch (...) {
    }
}

void llama_moe_slot_runtime::impl::write_safe_slot_ids(ggml_tensor * tensor) {
    fill_i32_ids_noexcept(tensor, 0);
}



// 统计 pending 的「物理连续段」结构，回答「合并相邻专家的读能省多少 syscall」。
//
// 判据必须是**文件里的物理位置**：manifest 带 `expert_order` 时文件位置 =
// `expert_to_pos[逻辑 id]`，逻辑 id 连号不再等于文件地址连号；而 decode 的 pending
// 是 router rank 顺序。所以先按 expert_to_pos 升序排，再数 `pos[j] == pos[j-1]+1`
// 的连续段 —— 修正前按 rank 顺序数出来的段数不能当判据（见任务单 §0）。
//
// 两类：
//   1. 段内目标 slot 也连号 → 一组 iovec 可直接覆盖（统计口径的 zero-copy）
//   2. slot 不连号 → 需要 scratch 中转再散写（scatter）
// `syscalls` 是「按 MERGE_MAX_EXPERTS 切段后一次 preadv 覆盖一段」的投影，
// 即 MERGE=2 下每步的读 syscall 数；MERGE=0/1 的实际 syscall 数仍等于专家数。
llama_moe_slot_runtime::impl::run_stats llama_moe_slot_runtime::impl::accumulate_runs(const std::vector<pending_install> & pending,
                                 const std::vector<int32_t> & expert_to_pos,
                                 int max_experts) {
    run_stats st;
    const size_t n = pending.size();
    if (n == 0) {
        return st;
    }
    struct item_pos {
        int32_t pos  = -1;
        int32_t slot = -1;
    };
    std::vector<item_pos> items(n);
    for (size_t i = 0; i < n; ++i) {
        const int32_t e = pending[i].expert;
        items[i].pos  = (e >= 0 && (size_t) e < expert_to_pos.size()) ? expert_to_pos[(size_t) e] : -1;
        items[i].slot = pending[i].slot;
    }
    std::sort(items.begin(), items.end(), [](const item_pos & a, const item_pos & b) {
        return a.pos < b.pos;
    });
    const int chunk = std::max(1, max_experts);
    size_t i = 0;
    while (i < n) {
        size_t j = i + 1;
        while (j < n && items[j].pos == items[j - 1].pos + 1) {
            ++j;
        }
        const int run_len = (int) (j - i);
        bool slots_consecutive = items[i].slot >= 0;
        for (size_t k = i + 1; k < j && slots_consecutive; ++k) {
            slots_consecutive = items[k].slot == items[k - 1].slot + 1;
        }
        st.n++;
        st.experts += run_len;
        st.max = std::max(st.max, run_len);
        st.syscalls += (run_len + chunk - 1) / chunk;
        if (slots_consecutive) {
            st.ok_n++;
            st.ok_ex += run_len;
        } else {
            st.scatter_n++;
            st.scatter_ex += run_len;
        }
        i = j;
    }
    return st;
}



void llama_moe_slot_runtime::impl::add_runs(run_stats & dst, const run_stats & src) {
    dst.n          += src.n;
    dst.syscalls   += src.syscalls;
    dst.experts    += src.experts;
    dst.max         = std::max(dst.max, src.max);
    dst.ok_n       += src.ok_n;
    dst.ok_ex      += src.ok_ex;
    dst.scatter_n  += src.scatter_n;
    dst.scatter_ex += src.scatter_ex;
}



llama_moe_slot_runtime::impl::install_timing llama_moe_slot_runtime::impl::install_pending(layer_state & state, const std::vector<pending_install> & pending,
                               bool window_mode, bank_pf_state * pf_ready_dst,
                               const std::vector<uint32_t> * expert_priority,
                               bool allow_dsp_sync) {
    install_timing total;
    const int n = (int) pending.size();
    if (n <= 0) {
        return total;
    }

    if (!window_mode && pf_shared_routes_active) {
        return install_pending_shared_pf(state, pending, pf_ready_dst, expert_priority, allow_dsp_sync);
    }

    // Prefill RAM-hit path: when decode windows are physically separate (!phase_reuse),
    // any expert already resident in state.dec_bindings can be copied RAM->Bank at ~25-30 GB/s
    // across io_threads instead of hitting SSD!
    const std::vector<pending_install> * ssd_list = &pending;
    std::vector<pending_install> ssd_misses;
    struct ram_hit {
        int32_t src_slot;
        int32_t dst_slot;
    };
    struct fam_pair {
        const uint8_t * src_base;
        uint8_t * dst_base;
        size_t bytes;
        const std::vector<ggml_tensor *> * groups = nullptr;
        int32_t per = 0;
    };
    std::vector<ram_hit> hits;
    std::vector<fam_pair> fams;
    std::atomic<size_t> ram_hit_next{0};
    std::atomic<size_t> ram_hit_copied{0};
    std::mutex ram_hit_err_mtx;
    std::exception_ptr ram_hit_err;
    bool ram_hit_overlapped = false;
    int64_t ram_hit_t0 = 0;
    size_t ram_hit_per_exp_bytes = 0;
    struct ram_hit_join_guard {
        moe_io_pool & pool;
        bool & active;
        ~ram_hit_join_guard() {
            if (active) {
                pool.wait();
                active = false;
            }
        }
    } ram_hit_guard{ ram_hit_pool, ram_hit_overlapped };

    const auto ram_hit_ctx = make_prefill_dec_ram_hit_ctx(state, window_mode);
    if (llama_moe::prefill_dec_ram_hit_eligible(ram_hit_ctx)) {
        hits.reserve((size_t) n);
        ssd_misses.reserve((size_t) n);
        {
            std::unique_lock<std::mutex> lk(state.mutex, std::defer_lock);
            if (pf_ready_dst != nullptr) {
                lk.lock();
            }
            for (const auto & item : pending) {
                const bool excl_ok = !state.prefill_hybrid_reuse ||
                    (item.slot == item.expert && item.expert >= 0 && item.expert < 512 &&
                     state.pf_exclusive_resident[(size_t) item.expert].load(std::memory_order_acquire) != 0);
                const int32_t src_slot = excl_ok
                    ? llama_moe::resolve_prefill_dec_ram_hit_slot(
                          ram_hit_ctx, item.expert, [&](int32_t slot) { return state.window_slot_backed(slot); })
                    : -1;
                if (src_slot >= 0) {
                    hits.push_back({ src_slot, item.slot });
                } else {
                    ssd_misses.push_back(item);
                }
            }
        }
        if (!hits.empty()) {
            fams.reserve(state.bindings.size());
            bool ok = true;
            const size_t il_idx = (size_t) (&state - layers.data());
            const bool paging_layer = chunk_paging && pager && chunk_paging_pl(il_idx) >= 0;
            for (size_t bi = 0; bi < state.bindings.size(); ++bi) {
                if (state.prefill_hybrid_reuse &&
                    bi < state.binding_pf_bank_exclusive.size() &&
                    state.binding_pf_bank_exclusive[bi] &&
                    !(bi < state.binding_dec_disjoint.size() && state.binding_dec_disjoint[bi])) {
                    // Exclusive prefill-bank family is already resident in-place at dst_slot == expert.
                    continue;
                }
                const auto & dst = state.bindings[bi];
                auto src = std::find_if(state.dec_bindings.begin(), state.dec_bindings.end(),
                    [&](const binding & b) { return b.entry == dst.entry; });
                if (src == state.dec_bindings.end() || !dst.entry || !src->tensor || !dst.tensor ||
                    !src->tensor->data || !dst.tensor->data || !src->tensor->buffer || !dst.tensor->buffer ||
                    !ggml_backend_buffer_is_host_addressable(src->tensor->buffer) ||
                    !ggml_backend_buffer_is_host_addressable(dst.tensor->buffer) ||
                    src->tiled_bytes != dst.tiled_bytes) {
                    ok = false;
                    break;
                }
                // Use tiled_bytes for HTP tiled expert buffers; using raw bytes_per_expert
                // misaligns slot offsets and truncates the tail of every tiled expert!
                const size_t copy_bytes = dst.tiled_bytes ? dst.tiled_bytes : dst.entry->bytes_per_expert;
                const std::vector<ggml_tensor *> * groups = nullptr;
                int32_t per = 0;
                if (chunk_paging && !state.dec_bind_fams.empty()) {
                    const int fam_idx = std::min<int>((int) std::distance(state.dec_bindings.begin(), src),
                                                      (int) state.dec_bind_fams.size() - 1);
                    const int fam_id = fam_idx >= 0 ? state.dec_bind_fams[(size_t) fam_idx] : -1;
                    if (il_idx < window_arenas.size() && window_arenas[il_idx]) {
                        for (auto & ke : window_arenas[il_idx]->k8_entries) {
                            if (ke.il == il_idx && ke.fam == fam_id &&
                                ke.peers.size() == (size_t) k8_backings && ke.peers[0]) {
                                groups = &ke.peers;
                                per = (int32_t) ke.peers[0]->ne[2];
                                break;
                            }
                        }
                    }
                }
                if (paging_layer && (!groups || per <= 0)) {
                    ok = false;
                    break;
                }
                for (const auto & h : hits) {
                    if (h.dst_slot < 0 || h.dst_slot >= dst.tensor->ne[2]) {
                        ok = false;
                        break;
                    }
                    if (groups && per > 0) {
                        const int32_t g = h.src_slot / per;
                        if (h.src_slot < 0 || g < 0 || (size_t) g >= groups->size() ||
                            !state.window_slot_backed(h.src_slot) ||
                            !(*groups)[(size_t) g] || !(*groups)[(size_t) g]->data ||
                            !(*groups)[(size_t) g]->buffer ||
                            !ggml_backend_buffer_is_host_addressable((*groups)[(size_t) g]->buffer)) {
                            ok = false;
                            break;
                        }
                    } else if (h.src_slot < 0 || h.src_slot >= src->tensor->ne[2]) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) {
                    break;
                }
                fams.push_back({ (const uint8_t *) src->tensor->data,
                                 (uint8_t *) dst.tensor->data,
                                 copy_bytes,
                                 groups,
                                 per });
            }
            if (ok && (!fams.empty() || state.prefill_hybrid_reuse)) {
                ram_hit_t0 = now_ns();
                const size_t nh = hits.size();
                for (const auto & fp : fams) ram_hit_per_exp_bytes += fp.bytes;
                // Capture `nh` and `pf_ready_dst` by value; every reference capture is
                // declared before `ram_hit_guard` so overlapped `ram_hit_pool` workers
                // are joined before any referenced stack object leaves scope.
                auto work = [this, nh, pf_ready_dst, &hits, &fams, &ram_hit_next, &ram_hit_copied,
                             &ram_hit_err_mtx, &ram_hit_err]() {
                    try {
                        for (;;) {
                            const size_t idx = ram_hit_next.fetch_add(1, std::memory_order_relaxed);
                            if (idx >= nh) break;
                            const auto h = hits[idx];
                            if (pf_ready_dst && pf_ready_dst->demand_known.load(std::memory_order_acquire) &&
                                h.dst_slot >= 0 && h.dst_slot < 512 &&
                                !pf_ready_dst->demand[(size_t) h.dst_slot].load(std::memory_order_relaxed)) {
                                continue;
                            }
                            for (const auto & fp : fams) {
                                const uint8_t * src_ptr = fp.groups && fp.per > 0
                                        ? (const uint8_t *) (*fp.groups)[(size_t) (h.src_slot / fp.per)]->data +
                                          (size_t) (h.src_slot % fp.per) * fp.bytes
                                        : fp.src_base + (size_t) h.src_slot * fp.bytes;
                                std::memcpy(fp.dst_base + (size_t) h.dst_slot * fp.bytes,
                                            src_ptr,
                                            fp.bytes);
                            }
                            ram_hit_copied.fetch_add(1, std::memory_order_relaxed);
                            if (pf_ready_dst && h.dst_slot >= 0 && h.dst_slot < 512) {
                                pf_ready_dst->ready[(size_t) h.dst_slot].store(1, std::memory_order_release);
                                const int c = pf_ready_dst->ready_cnt.fetch_add(1, std::memory_order_release) + 1;
                                if ((c & 15) == 0) {
                                    std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                                    prefill_pf_cv.notify_all();
                                }
                            }
                        }
                    } catch (...) {
                        try {
                            std::lock_guard<std::mutex> elk(ram_hit_err_mtx);
                            if (!ram_hit_err) {
                                ram_hit_err = std::current_exception();
                            }
                        } catch (...) {
                        }
                    }
                };
                // Overlap RAM->Bank memcpy with UFS O_DIRECT SSD reads whenever both are non-empty!
                if (!ssd_misses.empty() && ram_hit_pool.start((int) std::min<size_t>(4u, nh), work)) {
                    ram_hit_overlapped = true;
                } else {
                    const int nth = (int) std::min<size_t>((size_t) std::max(1, env.io_threads), nh);
                    if (nth > 1) {
                        if (!io_pool.run(nth, work)) {
                            std::vector<std::thread> workers;
                            workers.reserve((size_t) nth);
                            try {
                                for (int ti = 0; ti < nth; ++ti) {
                                    workers.emplace_back(work);
                                }
                            } catch (...) {
                                for (auto & w : workers) w.join();
                                throw;
                            }
                            for (auto & w : workers) w.join();
                        }
                    } else {
                        work();
                    }
                    if (ram_hit_err) {
                        std::rethrow_exception(ram_hit_err);
                    }
                    const int64_t dt = now_ns() - ram_hit_t0;
                    const size_t copied_hits = ram_hit_copied.load(std::memory_order_relaxed);
                    const size_t copied_bytes = copied_hits * ram_hit_per_exp_bytes;
                    total.wall_ns += dt;
                    total.n += (int) copied_hits;
                    total.bytes += copied_bytes;
                    total.copy_bytes += copied_bytes;
                    prefill_ram_hits.fetch_add((uint64_t) copied_hits, std::memory_order_relaxed);
                    prefill_ram_bytes.fetch_add((uint64_t) copied_bytes, std::memory_order_relaxed);
                }
                ssd_list = &ssd_misses;
            }
        }
    }

    const int n_ssd = (int) ssd_list->size();
    int n_ssd_actual = 0;
    int64_t ssd_wall_ns = 0;
    for (int offset = 0; offset < n_ssd; offset += kMoeSsdIoChunk) {
        const int n_wave = std::min(kMoeSsdIoChunk, n_ssd - offset);
        std::vector<pending_install> wave(
            ssd_list->begin() + offset, ssd_list->begin() + offset + n_wave);
        const install_timing t = install_packed_wave(state, wave, window_mode, pf_ready_dst);
        ssd_wall_ns += t.wall_ns;
        n_ssd_actual += t.n;
        total.n += t.n;
        total.n_th = std::max(total.n_th, t.n_th);
        total.pack = true;
        total.wall_ns += t.wall_ns;
        total.pread_sum_ns += t.pread_sum_ns;
        total.pread_max_ns = std::max(total.pread_max_ns, t.pread_max_ns);
        total.bytes += t.bytes;
        total.unit_total_sum_ns += t.unit_total_sum_ns;
        total.unit_total_max_ns = std::max(total.unit_total_max_ns, t.unit_total_max_ns);
        total.pread_seg_sum_ns += t.pread_seg_sum_ns;
        total.pread_seg_max_ns = std::max(total.pread_seg_max_ns, t.pread_seg_max_ns);
        total.copy_seg_sum_ns += t.copy_seg_sum_ns;
        total.copy_seg_max_ns = std::max(total.copy_seg_max_ns, t.copy_seg_max_ns);
        total.upload_seg_sum_ns += t.upload_seg_sum_ns;
        total.pread_calls += t.pread_calls;
        total.pread_bytes += t.pread_bytes;
        total.copy_bytes += t.copy_bytes;
        total.direct_ok += t.direct_ok;
        total.direct_fallback += t.direct_fallback;
        total.units += t.units;
    }
    if (!window_mode && pf_ready_dst != nullptr && n_ssd_actual >= 8 && ssd_wall_ns > 0) {
        const int64_t cur_npe = ssd_wall_ns / n_ssd_actual;
        const int64_t prev = pf_ema_ns_per_exp.load(std::memory_order_relaxed);
        const int64_t next = (prev <= 0) ? cur_npe : (int64_t) (0.65 * (double) prev + 0.35 * (double) cur_npe);
        pf_ema_ns_per_exp.store(next, std::memory_order_relaxed);
    }
    if (ram_hit_overlapped) {
        ram_hit_pool.wait();
        ram_hit_overlapped = false;
        if (ram_hit_err) {
            std::rethrow_exception(ram_hit_err);
        }
        const int64_t dt_all = now_ns() - ram_hit_t0;
        const size_t copied_hits = ram_hit_copied.load(std::memory_order_relaxed);
        const size_t copied_bytes = copied_hits * ram_hit_per_exp_bytes;
        if (dt_all > total.wall_ns) total.wall_ns = dt_all;
        total.n += (int) copied_hits;
        total.bytes += copied_bytes;
        total.copy_bytes += copied_bytes;
        prefill_ram_hits.fetch_add((uint64_t) copied_hits, std::memory_order_relaxed);
        prefill_ram_bytes.fetch_add((uint64_t) copied_bytes, std::memory_order_relaxed);
    }
    return total;
}



llama_moe_slot_runtime::impl::install_timing llama_moe_slot_runtime::impl::install_packed_wave(layer_state & state, std::vector<pending_install> & pending,
                                   bool window_mode, bank_pf_state * pf_ready_dst) {
    install_timing t;
    const int n = (int) pending.size();
    if (n <= 0) {
        return t;
    }

    t.n = n;
    t.pack = true;
    t.bytes = (size_t) n * state.pack_bytes;

    // ── R3：按物理位置排序 + 合并相邻读 ─────────────────────────────────
    // 文件里专家的顺序由 pack 决定（manifest expert_order → expert_to_pos）。
    // 每个 wave 内按 position 升序排 pending，连续 position 切成 run；run 长 1 走
    // 原单专家路径，run 长 k>1 走一次 preadv（见 read_run_directv）。
    //
    // MERGE=1 只统计、MERGE=0 完全不变：两者都不改读取顺序，A/B 的变量只有合并。
    // managed（slot_manager）路径的 request 要逐个 finish，故不参与合并。
    const int merge_max  = merge_max_experts();
    bool any_managed = false;
    bool all_managed = true;
    for (const auto & item : pending) {
        any_managed = any_managed || (bool) item.request;
        all_managed = all_managed && (bool) item.request;
    }
    // 门控只在这里算一次：sort_demand 决定是否排序/切 run，merge_demand 决定
    // read_run_directv 是否真的发 preadv。两者都来自纯函数，日志与测试共用同一套语义。
    // During prefill with LLAMA_MOE_PREFILL_SORT_READS=1 (and no explicit
    // LLAMA_MOE_MERGE_READS override), coalesce contiguous LBA runs on the static
    // prefill bank just like the shared-pool prefill installer does.
    const int eff_merge_reads = (!window_mode && env.prefill_sort_reads && !env.merge_reads_present)
        ? 2 : merge_reads_mode();
    const llama_moe::merge_gate::decision gate = llama_moe::merge_gate::decide({
        eff_merge_reads, merge_prefetch_mode(), io_budget ? 1 : 0, read_mode(),
        n, any_managed, all_managed});
    record_merge_gate_demand(gate, n, any_managed, all_managed);
    // managed（slot_manager / READY=1）路径也合并：读完后逐个补 finish_managed。
    // 但 io_budget 打开时不合并 —— 它按 per-expert permit 限流，一次拿 k 个 permit
    // 会改变等待/优先级语义（limit 小于 k 时还会死锁）。
    const bool merge_active = gate.sort_demand;
    if (merge_active && n > 1) {
        std::stable_sort(pending.begin(), pending.end(),
            [&](const pending_install & a, const pending_install & b) {
                return state.expert_to_pos[(size_t) a.expert] <
                       state.expert_to_pos[(size_t) b.expert];
            });
    }

    std::vector<int> unit_first;
    std::vector<int> unit_count;
    unit_first.reserve((size_t) n);
    unit_count.reserve((size_t) n);
    const int eff_merge_max = merge_active
        ? llama_moe_effective_merge_cap(merge_max, n, env.io_threads)
        : 1;
    for (int i = 0; i < n; ) {
        int len = 1;
        if (merge_active) {
            const int32_t p0 = state.expert_to_pos[(size_t) pending[(size_t) i].expert];
            while (i + len < n && len < eff_merge_max &&
                   state.expert_to_pos[(size_t) pending[(size_t) (i + len)].expert] == p0 + len) {
                ++len;
            }
        }
        unit_first.push_back(i);
        unit_count.push_back(len);
        i += len;
    }
    const size_t n_units = unit_first.size();
    std::vector<size_t> unit_order;
    if (merge_active && n_units > 1) {
        llama_moe_lpt_order(unit_count.data(), n_units, unit_order);
    }

    std::vector<std::exception_ptr> errs(n_units);
    std::vector<int64_t> dts(n_units, 0);
    std::vector<uint8_t> merged(n_units, 0);
    std::vector<uint8_t> scattered(n_units, 0);
    std::vector<llama_moe_io_span_timing> unit_io(n_units);
    std::atomic<int> skipped_experts{0};
    // Snapshot on the submitting thread, before the pool starts. Readers
    // must never load the caller's mutable graph_epoch themselves.
    const moe_handoff_context trace_context = {0, graph_epoch, (int32_t) (&state - layers.data()),
        handoff_thread.trace == &handoff_trace ? handoff_thread.context.rows : 0, "demand", 0, window_mode ? "window" : "bank"};
    auto read_unit = [&](size_t u) {
        const int first = unit_first[u];
        const int count = unit_count[u];
        const auto & head = pending[(size_t) first];
        auto request_context = handoff_request(trace_context, head.request);
        request_context.io_id = head.io_id;
        moe_handoff_scope trace_scope(handoff_trace.enabled() ? &handoff_trace : nullptr, request_context);
        // 本 unit 是否含 managed（READY=1 / slot_manager）request。合并失败时
        // managed 保持 fail-all（ownership 语义）；非 managed 才逐专家重读。
        bool unit_managed = false;
        for (int j = 0; j < count; ++j) {
            unit_managed = unit_managed || (bool) pending[(size_t) (first + j)].request;
        }

        // Demand-aware early skip for background prefill prefetch: once the layer's
        // router finishes and publishes `demand[]`, skip queued false-positive
        // speculative experts immediately instead of wasting UFS I/O on them.
        bool partial_demand_skip = false;
        if (!window_mode && pf_ready_dst && !unit_managed &&
            pf_ready_dst->demand_known.load(std::memory_order_acquire)) {
            int n_needed = 0;
            for (int j = 0; j < count; ++j) {
                const int32_t s = pending[(size_t) (first + j)].slot;
                if (s < 0 || s >= 512 || pf_ready_dst->demand[(size_t) s].load(std::memory_order_relaxed)) {
                    ++n_needed;
                }
            }
            if (n_needed == 0) {
                skipped_experts.fetch_add(count, std::memory_order_relaxed);
                return;
            }
            if (count > 1 && n_needed < count) {
                partial_demand_skip = true;
            }
        }

        for (int j = 0; j < count; ++j) {
            const auto & item = pending[(size_t) (first + j)];
            auto c = handoff_request(trace_context, item.request);
            c.io_id = item.io_id;
            handoff_trace.emit("IO_OWNER", c, item.expert, item.slot,
                (int32_t) llama_moe::slot_manager::origin::demand);
        }

        // 逐专家读 + 发布。read_demand_unit() 在合并失败时会对本 unit 的每个
        // 专家调用且只调用一次（RK-2：不能只读第一个，也不能跳过）。
        auto read_one = [&](int j) {
            const auto & item = pending[(size_t) (first + j)];
            auto c = handoff_request(trace_context, item.request);
            c.io_id = item.io_id;
            llama_moe_io_span_timing io;
            dts[u] += item.request ? read_managed_expert(state, item.request,
                llama_moe::io_admission::origin::demand, item.retry, false, &io) :
                read_expert_directv(state, item.expert, item.slot, window_mode, &io);
            unit_io[u].add(io);
            if (item.request) {
                std::lock_guard<std::mutex> lock(state.mutex);
                if (!finish_managed(state, item.request, c, true)) {
                    throw std::runtime_error("demand expert request lost its slot ownership");
                }
            }
            if (!window_mode && state.prefill_hybrid_reuse &&
                item.slot == item.expert && item.expert >= 0 && item.expert < 512) {
                state.pf_exclusive_resident[(size_t) item.expert].store(1, std::memory_order_release);
            }
            handoff_trace.emit("DEMAND_READY", c, item.expert, item.slot);
            if (pf_ready_dst && item.slot >= 0 && item.slot < 512) {
                pf_ready_dst->ready[(size_t) item.slot].store(1, std::memory_order_release);
                const int rc = pf_ready_dst->ready_cnt.fetch_add(1, std::memory_order_release) + 1;
                if ((rc & 15) == 0) {
                    std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                    prefill_pf_cv.notify_all();
                }
            }
        };

        auto on_merged = [&]() {
            for (int j = 0; j < count; ++j) {
                const auto & item = pending[(size_t) (first + j)];
                auto c = handoff_request(trace_context, item.request);
                c.io_id = item.io_id;
                if (item.request) {
                    // 数据已在 read_run_directv 里落进 slot：只补记账，
                    // 然后按原语义发布（失败要回滚这次 lease）。
                    (void) read_managed_expert(state, item.request,
                        llama_moe::io_admission::origin::demand, item.retry, true);
                    std::lock_guard<std::mutex> lock(state.mutex);
                    if (!finish_managed(state, item.request, c, true)) {
                        throw std::runtime_error("demand expert request lost its slot ownership");
                    }
                }
                if (!window_mode && state.prefill_hybrid_reuse &&
                    item.slot == item.expert && item.expert >= 0 && item.expert < 512) {
                    state.pf_exclusive_resident[(size_t) item.expert].store(1, std::memory_order_release);
                }
                handoff_trace.emit("DEMAND_READY", c, item.expert, item.slot);
                if (pf_ready_dst && item.slot >= 0 && item.slot < 512) {
                    pf_ready_dst->ready[(size_t) item.slot].store(1, std::memory_order_release);
                    const int rc = pf_ready_dst->ready_cnt.fetch_add(1, std::memory_order_release) + 1;
                    if ((rc & 15) == 0) {
                        std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                        prefill_pf_cv.notify_all();
                    }
                }
            }
        };

        try {
            if (partial_demand_skip) {
                for (int j = 0; j < count; ++j) {
                    const int32_t s = pending[(size_t) (first + j)].slot;
                    if (s < 0 || s >= 512 || pf_ready_dst->demand[(size_t) s].load(std::memory_order_relaxed)) {
                        read_one(j);
                    } else {
                        skipped_experts.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            } else {
                (void) llama_moe::merge_read_hardening::read_demand_unit(
                    count, unit_managed,
                    [&]() -> bool {
                        if (count <= 1) {
                            return false;
                        }
                        run_io_outcome out;
                        if (!read_run_directv(state, pending.data() + first, count, window_mode,
                                              gate.merge_demand, out)) {
                            return false;
                        }
                        dts[u] = out.ns;
                        unit_io[u].add(out.io);
                        merged[u] = 1;
                        scattered[u] = out.scatter ? 1 : 0;
                        return true;
                    },
                    read_one,
                    on_merged,
                    [&](const char * reason) {
                        // 非 managed：整 run 回退、逐专家重读（与 prefetch 的
                        // pfmerge::execute_plan 同语义）。每个专家只在 read_one 里读一次。
                        n_merge_fallback_runs.fetch_add(1, std::memory_order_relaxed);
                        moe_log("merge-demand-fallback: unmanaged run read failed (%s); "
                                "re-reading %d experts one by one", reason, count);
                    },
                    [&](const char *) {
                        // 原因由下面的 catch 统一打印（此时 unit 范围已知）。
                    });
            }
        } catch (...) {
            errs[u] = std::current_exception();
            if (unit_managed) {
                std::string reason = "unknown";
                try {
                    std::rethrow_exception(errs[u]);
                } catch (const std::exception & e) {
                    reason = e.what();
                } catch (...) {
                }
                // managed ownership：不允许逐专家重读；明确说明 fail-all 的范围与原因，
                // 并把本 unit 的每个 managed request 标失败（下面循环），不留 loading。
                moe_log("merge-demand-fallback: managed fail-all unit_first=%d experts=%d: %s",
                        first, count, reason.c_str());
            }
            for (int j = 0; j < count; ++j) {
                const auto & item = pending[(size_t) (first + j)];
                if (item.request) {
                    std::lock_guard<std::mutex> lock(state.mutex);
                    finish_managed(state, item.request,
                        handoff_request(trace_context, item.request), false, errs[u]);
                }
            }
        }
    };

    const bool demand_pauses_prefetch =
        window_mode && adaptive_lookahead.demand_gate().inflight() > 0;
    const bool bg_prefetch_active = llama_moe_bg_prefetch_active(
        window_mode, lookahead.enabled, demand_pauses_prefetch, env.prefill_prefetch);

    t.n_th = std::max(1, std::min(env.io_threads, (int) n_units));
    const int64_t wall0 = now_ns();
    handoff_trace.emit("DEMAND_WAVE_SUBMIT", trace_context, -1, -1, n, t.bytes);

    bool chunk_steal_done = false;
#ifndef _WIN32
    const bool chunk_steal_policy =
        env.io_chunk_steal > 0 &&
        window_mode &&
        !merge_active &&
        env.io_threads >= 2 &&
        io_pool.pool_enabled() &&
        moe_o_direct() &&
        read_mode() == 0 &&
        read_delay_us() == 0 &&
        !(direct_buft && direct_small) &&
        (!io_budget || n_units == 1) &&
        (env.io_chunk_steal >= 2 || !bg_prefetch_active);

    if (chunk_steal_policy) {
        const auto layout = select_io_layout(state, window_mode);
        const std::vector<binding> & bindings = *layout.bindings;
        const std::vector<size_t>  & order    = *layout.order;
        const tiled_span           & tiled    = *layout.tiled;
        const int32_t state_idx = (int32_t) (&state - layers.data());
        const int n_fam = (int) order.size();
        const int zc_state = env.io_zerocopy_direct
            ? g_o_direct_target_state.load(std::memory_order_relaxed) : 2;
        const int target_splits =
            (tiled.stride > 0 && n_fam > 0 && n_fam <= 8 &&
             !k8_view_live((size_t) state_idx) && zc_state != 1)
                ? llama_moe_compute_chunk_steal_splits(env.io_threads, n_units, tiled.stride)
                : 1;

        bool layout_ok = (target_splits >= 2);
        if (layout_ok) {
            size_t packed_stride = 0;
            for (int f = 0; f < n_fam; ++f) {
                const binding & b = bindings[order[(size_t) f]];
                if (!b.tiled_bytes) {
                    layout_ok = false;
                    break;
                }
                packed_stride += b.tiled_bytes;
            }
            if (packed_stride != tiled.stride) {
                layout_ok = false;
            }
        }
        const bool shared = window_mode && state.shared_binding_base != 0;
        if (layout_ok && shared) {
            if (state.k8_group_width <= 0 ||
                (size_t) state_idx >= window_arenas.size() || !window_arenas[(size_t) state_idx] ||
                state.shared_pack_order.size() < (size_t) n_fam) {
                layout_ok = false;
            }
        }

        struct steal_unit_ctx {
            size_t       wave_unit   = 0;
            int32_t      expert      = -1;
            int32_t      expert_pos  = -1;
            int32_t      slot        = -1;
            size_t       file_offset = 0;
            struct iovec iov[8]      = {};
            bool         has_permit  = false;
            int64_t      done_ns     = 0;
        };

        std::vector<steal_unit_ctx> planned;
        if (layout_ok) {
            // Order experts by ascending file position for flash spatial locality.
            std::vector<size_t> steal_order(n_units);
            std::iota(steal_order.begin(), steal_order.end(), (size_t) 0);
            if (n_units > 1) {
                std::stable_sort(steal_order.begin(), steal_order.end(),
                    [&](size_t a, size_t b) {
                        const int32_t ea = pending[(size_t) unit_first[a]].expert;
                        const int32_t eb = pending[(size_t) unit_first[b]].expert;
                        const int32_t pa = (ea >= 0 && (size_t) ea < state.expert_to_pos.size())
                            ? state.expert_to_pos[(size_t) ea] : -1;
                        const int32_t pb = (eb >= 0 && (size_t) eb < state.expert_to_pos.size())
                            ? state.expert_to_pos[(size_t) eb] : -1;
                        return pa < pb;
                    });
            }

            planned.reserve(n_units);
            for (size_t idx = 0; idx < n_units && layout_ok; ++idx) {
                const size_t u = steal_order[idx];
                if (unit_count[u] != 1) {
                    layout_ok = false;
                    break;
                }
                const auto & item = pending[(size_t) unit_first[u]];
                if (item.expert < 0 || (size_t) item.expert >= state.expert_to_pos.size() || item.slot < 0) {
                    layout_ok = false;
                    break;
                }
                const int32_t expert_pos = state.expert_to_pos[(size_t) item.expert];
                if (expert_pos < 0 ||
                    (tiled.index && verify_crc_enabled() &&
                     (size_t) expert_pos >= tiled.index->checksums.size())) {
                    layout_ok = false;
                    break;
                }
                const size_t packed_offset = (size_t) expert_pos * tiled.stride;
                if ((packed_offset & 4095u) != 0) {
                    layout_ok = false;
                    break;
                }

                steal_unit_ctx ctx;
                ctx.wave_unit   = u;
                ctx.expert      = item.expert;
                ctx.expert_pos  = expert_pos;
                ctx.slot        = item.slot;
                ctx.file_offset = packed_offset;

                for (int f = 0; f < n_fam; ++f) {
                    const binding & b = bindings[order[(size_t) f]];
                    ggml_tensor * target = b.tensor;
                    int32_t local_slot = item.slot;
                    int fam0 = (order[(size_t) f] < state.dec_bind_fams.size())
                        ? state.dec_bind_fams[order[(size_t) f]] : (int) order[(size_t) f];
                    int k8_g = 0, k8_per = 0;
                    bool is_k8_peer = false;
                    if (shared) {
                        const size_t entry_idx = state.shared_pack_order[(size_t) f];
                        const auto & k8_entries = window_arenas[(size_t) state_idx]->k8_entries;
                        const int32_t group = item.slot / state.k8_group_width;
                        if (entry_idx >= k8_entries.size() ||
                            group < 0 || (size_t) group >= k8_entries[entry_idx].peers.size()) {
                            layout_ok = false;
                            break;
                        }
                        target = k8_entries[entry_idx].peers[(size_t) group];
                        local_slot = item.slot % state.k8_group_width;
                    } else {
                        auto * vp = (fam0 >= 0 && fam0 < 4) ? k8_peers_live((size_t) state_idx, fam0) : nullptr;
                        if (vp && vp->size() == (size_t) this->k8_backings && (*vp)[0] && (*vp)[0]->ne[2] > 0) {
                            k8_per = (int) (*vp)[0]->ne[2];
                            k8_g   = item.slot / k8_per;
                            if (k8_g < 0 || k8_g >= this->k8_backings ||
                                !(*vp)[(size_t) k8_g] || !(*vp)[(size_t) k8_g]->buffer) {
                                layout_ok = false;
                                break;
                            }
                            target     = (*vp)[(size_t) k8_g];
                            local_slot = item.slot % k8_per;
                            is_k8_peer = true;
                        } else {
                            auto kit = k8_base.find(target);
                            if (kit != k8_base.end()) {
                                target = kit->second;
                            }
                        }
                    }
                    if (!target || !target->data || local_slot < 0 || local_slot >= target->ne[2]) {
                        layout_ok = false;
                        break;
                    }
                    uint8_t * ptr = (uint8_t *) target->data + (size_t) local_slot * b.tiled_bytes;
                    if (is_k8_peer && target->buffer && ggml_backend_buffer_is_host_addressable(target->buffer)) {
                        const uintptr_t buf_base = (uintptr_t) ggml_backend_buffer_get_base(target->buffer);
                        const size_t sz = ggml_backend_buffer_get_size(target->buffer);
                        const uintptr_t a = (uintptr_t) ptr;
                        if (a < buf_base || a + b.tiled_bytes > buf_base + sz) {
                            layout_ok = false;
                            break;
                        }
                    }
                    ctx.iov[f] = { ptr, b.tiled_bytes };
#if defined(__linux__)
                    if (is_k8_peer && !shared && !state.dec_bind_fams.empty() && k8_backtrace_enabled()) {
                        k8_io_note((int) state_idx, item.expert, item.slot, item.slot,
                                   fam0, k8_g, local_slot, k8_per, ptr, b.tiled_bytes, target);
                    }
#endif
                }
                if (layout_ok) {
                    planned.push_back(ctx);
                }
            }
            // If zero-copy O_DIRECT has not yet been probed on this process and the
            // first unit is 4 KiB-aligned, let one wave run through readv_span_direct
            // so g_o_direct_target_state latches (1=RAM zerocopy, 2=ION bounce).
            if (layout_ok && zc_state == 0 && !planned.empty() &&
                llama_moe_iov_direct_aligned(planned[0].iov, n_fam, 4096u)) {
                layout_ok = false;
            }
        }

        if (layout_ok && !planned.empty()) {
            std::vector<uint8_t> managed_done(n_units, 0);
            std::vector<steal_unit_ctx> active;
            active.reserve(planned.size());
            std::vector<llama_moe_chunk_unit_desc> active_descs;
            active_descs.reserve(planned.size());
            llama_moe::io_admission::permit single_permit;

            try {
                const int packed_fd = tiled_fd_for(*this, layout);
                for (auto & ctx : planned) {
                    const size_t u = ctx.wave_unit;
                    const auto & item = pending[(size_t) unit_first[u]];
                    auto c = handoff_request(trace_context, item.request);
                    c.io_id = item.io_id;
                    handoff_trace.emit("IO_OWNER", c, item.expert, item.slot,
                        (int32_t) llama_moe::slot_manager::origin::demand);
                    if (item.request) {
                        ++manager_reads;
                        ++manager_demand_reads;
                        if (item.retry) ++manager_retry_reads;
                        if (io_budget && n_units == 1) {
                            const io_trace_payload payload{c, item.slot, 0};
                            single_permit = io_budget->acquire(
                                {state_idx, item.request.expert, item.request.binding, item.request.generation},
                                llama_moe::io_admission::origin::demand, &payload);
                            ctx.has_permit = true;
                        }
                    }

                    const int64_t check_start = now_ns();
                    const bool cached = global_slots &&
                        packed_slot_copy(state_idx, item.expert, item.slot, ctx.iov, (size_t) n_fam, false);
                    if (cached) {
                        const int64_t elapsed = now_ns() - check_start;
                        stats.pread_ns.fetch_add(elapsed, std::memory_order_relaxed);
                        dts[u] = elapsed;
                        unit_io[u].unit_total_ns = elapsed;
                        if (ctx.has_permit) {
                            single_permit.reset();
                            ctx.has_permit = false;
                        }
                        if (item.request) {
                            std::lock_guard<std::mutex> lock(state.mutex);
                            if (!finish_managed(state, item.request, c, true)) {
                                throw std::runtime_error("demand expert request lost its slot ownership");
                            }
                            managed_done[u] = 1;
                        }
                        handoff_trace.emit("DEMAND_READY", c, item.expert, item.slot);
                        if (pf_ready_dst && item.slot >= 0 && item.slot < 512) {
                            pf_ready_dst->ready[(size_t) item.slot].store(1, std::memory_order_release);
                            const int rc = pf_ready_dst->ready_cnt.fetch_add(1, std::memory_order_release) + 1;
                            if ((rc & 15) == 0) {
                                std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                                prefill_pf_cv.notify_all();
                            }
                        }
                        continue;
                    }

                    io_bytes_all.fetch_add(tiled.stride, std::memory_order_relaxed);
                    io_calls_all.fetch_add(1, std::memory_order_relaxed);
                    active.push_back(ctx);
                }

                if (active.empty()) {
                    chunk_steal_done = true;
                } else {
                    for (const auto & act : active) {
                        active_descs.push_back({
                            packed_fd, act.file_offset, tiled.stride, act.iov, n_fam
                        });
                    }
                    std::vector<llama_moe_chunk_task> chunk_tasks;
                    std::vector<int> unit_chunks;
                    const size_t total_chunks = llama_moe_build_chunk_tasks(
                        active_descs.data(), active_descs.size(), target_splits, chunk_tasks, unit_chunks);

                    if (total_chunks > 0) {
                        std::vector<llama_moe_io_span_timing> chunk_io;
                        std::vector<std::exception_ptr> active_errs;

                        auto launch_workers = [&](int n_workers, const auto & worker_fn) -> bool {
                            const bool ran = io_pool.run(n_workers, [&]() {
                                try {
                                    worker_fn();
                                } catch (...) {
                                }
                            });
                            if (ran) {
                                return true;
                            }
                            std::vector<std::thread> threads;
                            threads.reserve((size_t) n_workers);
                            try {
                                for (int th = 0; th < n_workers; ++th) {
                                    threads.emplace_back([&]() {
                                        try {
                                            worker_fn();
                                        } catch (...) {
                                        }
                                    });
                                }
                            } catch (...) {
                                for (auto & th : threads) th.join();
                                worker_fn();
                                return true;
                            }
                            for (auto & th : threads) th.join();
                            return true;
                        };

                        auto on_pread_err = [&](size_t at, ssize_t result, int err) {
                            throw std::runtime_error(format(
                                "failed to read MoE experts (O_DIRECT) at offset %zu: %s",
                                at, result < 0 ? std::strerror(err) : "short read"));
                        };

                        auto on_unit_complete = [&](size_t a) {
                            auto & act = active[a];
                            const size_t u = act.wave_unit;
                            const auto & item = pending[(size_t) unit_first[u]];
                            auto c = handoff_request(trace_context, item.request);
                            c.io_id = item.io_id;

                            if (tiled.index && verify_crc_enabled()) {
                                if (need_crc_verify(state_idx, act.expert)) {
                                    const int64_t crc_start = now_ns();
                                    uint32_t checksum = 0;
                                    for (int f = 0; f < n_fam; ++f) {
                                        checksum = llama_moe_expert_crc32(
                                            checksum, act.iov[f].iov_base, act.iov[f].iov_len);
                                    }
                                    stats.crc_ns.fetch_add(now_ns() - crc_start, std::memory_order_relaxed);
                                    stats.crc_reads.fetch_add(1, std::memory_order_relaxed);
                                    if (checksum != tiled.index->checksums.at((size_t) act.expert_pos)) {
                                        throw std::runtime_error(format(
                                            "MoE expert CRC mismatch: %s, expert %d",
                                            tiled.path.c_str(), act.expert));
                                    }
                                    note_crc_verified(state_idx, act.expert);
                                } else {
                                    stats.crc_skipped.fetch_add(1, std::memory_order_relaxed);
                                }
                            }
                            if (verify_slot_enabled() &&
                                !verify_slot_bytes(tiled.path, act.file_offset, act.iov, n_fam)) {
                                throw std::runtime_error("offline tiled expert slot verification failed");
                            }
#if defined(__linux__)
                            if (packed_fd >= 0 && window_mode && env.drop_cached_expert_pages) {
                                const int advice_error = posix_fadvise(
                                    packed_fd, act.file_offset, tiled.stride, POSIX_FADV_DONTNEED);
                                if (advice_error) {
                                    moe_log("expert page-cache advice failed: %s", std::strerror(advice_error));
                                }
                            }
#endif
                            if (global_slots) {
                                packed_slot_copy(state_idx, act.expert, act.slot, act.iov, (size_t) n_fam, true);
                            }
                            stats.n_bytes.fetch_add(tiled.stride, std::memory_order_relaxed);
                            stats.n_miss.fetch_add(1, std::memory_order_relaxed);
                            if (act.has_permit) {
                                single_permit.reset();
                                act.has_permit = false;
                            }
                            if (item.request) {
                                std::lock_guard<std::mutex> lock(state.mutex);
                                if (!finish_managed(state, item.request, c, true)) {
                                    throw std::runtime_error("demand expert request lost its slot ownership");
                                }
                                managed_done[u] = 1;
                            }
                            handoff_trace.emit("DEMAND_READY", c, act.expert, act.slot);
                            if (pf_ready_dst && act.slot >= 0 && act.slot < 512) {
                                pf_ready_dst->ready[(size_t) act.slot].store(1, std::memory_order_release);
                                const int rc = pf_ready_dst->ready_cnt.fetch_add(1, std::memory_order_release) + 1;
                                if ((rc & 15) == 0) {
                                    std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                                    prefill_pf_cv.notify_all();
                                }
                            }
                            act.done_ns = now_ns();
                        };

                        auto on_unit_error = [&](size_t a, std::exception_ptr eptr) {
                            auto & act = active[a];
                            const size_t u = act.wave_unit;
                            const auto & item = pending[(size_t) unit_first[u]];
                            if (act.has_permit) {
                                single_permit.reset();
                                act.has_permit = false;
                            }
                            if (item.request && !managed_done[u]) {
                                std::lock_guard<std::mutex> lock(state.mutex);
                                finish_managed(state, item.request,
                                    handoff_request(trace_context, item.request), false, eptr);
                                managed_done[u] = 1;
                            }
                        };

                        const bool ran_steal = llama_moe_run_chunk_steal(
                            active_descs.data(), active_descs.size(),
                            chunk_tasks, unit_chunks, env.io_threads,
                            launch_workers, on_pread_err, on_unit_complete, on_unit_error,
                            chunk_io, active_errs);

                        if (ran_steal) {
                            for (size_t c = 0; c < total_chunks; ++c) {
                                const size_t u = active[chunk_tasks[c].unit_idx].wave_unit;
                                unit_io[u].pread_ns    += chunk_io[c].pread_ns;
                                unit_io[u].copy_ns     += chunk_io[c].copy_ns;
                                unit_io[u].pread_calls += chunk_io[c].pread_calls;
                                unit_io[u].pread_bytes += chunk_io[c].pread_bytes;
                                unit_io[u].copy_bytes  += chunk_io[c].copy_bytes;
                            }
                            for (size_t a = 0; a < active.size(); ++a) {
                                const size_t u = active[a].wave_unit;
                                if (active_errs[a]) {
                                    errs[u] = active_errs[a];
                                } else {
                                    unit_io[u].direct_ok = 1;
                                    const int64_t thread_read_ns = unit_io[u].pread_ns + unit_io[u].copy_ns;
                                    unit_io[u].unit_total_ns = std::max<int64_t>(0, active[a].done_ns - wall0);
                                    dts[u] = thread_read_ns;
                                    stats.pread_ns.fetch_add(thread_read_ns, std::memory_order_relaxed);
                                    if (env.q4_io_timing) {
                                        io_direct.pread_calls.fetch_add(unit_io[u].pread_calls, std::memory_order_relaxed);
                                        io_direct.pread_bytes.fetch_add(unit_io[u].pread_bytes, std::memory_order_relaxed);
                                        io_direct.copy_bytes.fetch_add(unit_io[u].copy_bytes, std::memory_order_relaxed);
                                        io_direct.direct_ok.fetch_add(1, std::memory_order_relaxed);
                                        io_direct.pread_ns.fetch_add(unit_io[u].pread_ns, std::memory_order_relaxed);
                                        io_direct.copy_ns.fetch_add(unit_io[u].copy_ns, std::memory_order_relaxed);
                                    }
                                }
                            }
                            t.n_th = std::max(1, std::min(env.io_threads, (int) total_chunks));
                            chunk_steal_done = true;
                        }
                    }
                }
            } catch (...) {
                const std::exception_ptr eptr = std::current_exception();
                single_permit.reset();
                for (size_t u = 0; u < n_units; ++u) {
                    const auto & item = pending[(size_t) unit_first[u]];
                    if (item.request && !managed_done[u]) {
                        std::lock_guard<std::mutex> lock(state.mutex);
                        finish_managed(state, item.request,
                            handoff_request(trace_context, item.request), false, eptr);
                        managed_done[u] = 1;
                    }
                }
                errs[0] = eptr;
                chunk_steal_done = true;
            }
        }
    }
#endif // !defined(_WIN32)

    if (chunk_steal_done) {
        // Handled by flat 256-512 KiB sub-expert chunk work-stealing above.
    } else if (t.n_th == 1) {
        scoped_wave_units wave_hint((int) n_units);
        const bool allow_split = env.io_threads >= 2 &&
            (env.io_subexpert_split >= 2 || (env.io_subexpert_split == 1 && !bg_prefetch_active));
        scoped_pool_split pool_split(allow_split);
        for (size_t idx = 0; idx < n_units; ++idx) {
            const size_t u = unit_order.empty() ? idx : unit_order[idx];
            read_unit(u);
        }
    } else {
        std::atomic<size_t> next{0};
        auto work = [&]() {
            scoped_wave_units wave_hint((int) n_units);
            for (;;) {
                const size_t idx = next.fetch_add(1, std::memory_order_relaxed);
                if (idx >= n_units) break;
                const size_t u = unit_order.empty() ? idx : unit_order[idx];
                try {
                    read_unit(u);
                } catch (...) {
                    if (!errs[u]) {
                        errs[u] = std::current_exception();
                    }
                }
            }
        };
        if (!io_pool.run(t.n_th, work)) {
            std::vector<std::thread> threads;
            threads.reserve((size_t) t.n_th);
            try {
                for (int th = 0; th < t.n_th; ++th) threads.emplace_back(work);
            } catch (...) {
                for (auto & th : threads) th.join();
                throw;
            }
            for (auto & th : threads) th.join();
        }
    }
    t.wall_ns = now_ns() - wall0;
    t.units = (uint64_t) n_units;
    for (size_t u = 0; u < n_units; ++u) {
        if (errs[u]) std::rethrow_exception(errs[u]);
        t.pread_sum_ns += dts[u];
        t.pread_max_ns = std::max(t.pread_max_ns, dts[u]);
        const llama_moe_io_span_timing & io = unit_io[u];
        t.unit_total_sum_ns += io.unit_total_ns;
        t.unit_total_max_ns  = std::max(t.unit_total_max_ns, io.unit_total_ns);
        t.pread_seg_sum_ns  += io.pread_ns;
        t.pread_seg_max_ns   = std::max(t.pread_seg_max_ns, io.pread_ns);
        t.copy_seg_sum_ns   += io.copy_ns;
        t.copy_seg_max_ns    = std::max(t.copy_seg_max_ns, io.copy_ns);
        t.upload_seg_sum_ns += io.upload_ns;
        t.pread_calls       += io.pread_calls;
        t.pread_bytes       += io.pread_bytes;
        t.copy_bytes        += io.copy_bytes;
        t.direct_ok         += io.direct_ok;
        t.direct_fallback   += io.direct_fallback;
        if (merged[u]) {
            n_merge_runs.fetch_add(1, std::memory_order_relaxed);
            n_merge_experts.fetch_add((uint64_t) unit_count[u], std::memory_order_relaxed);
            if (scattered[u]) {
                n_merge_scatter.fetch_add(1, std::memory_order_relaxed);
            } else {
                n_merge_zerocopy.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
    const int n_skipped = skipped_experts.load(std::memory_order_relaxed);
    if (n_skipped > 0) {
        t.n = std::max(0, t.n - n_skipped);
        t.bytes = (size_t) t.n * state.pack_bytes;
    }

    // 每层一行，字段固定且带 schema/apk_sha。只统计本层 demand 读；
    // pread/copy/bytes 都是“实读”口径，requested_bytes 才是 n*pack_bytes。
    if (env.q4_io_timing) {
        char experts[384];
        size_t used = 0;
        const int id_limit = std::min(n, 40);
        for (int i = 0; i < id_limit && used + 16 < sizeof(experts); ++i) {
            const int w = std::snprintf(experts + used, sizeof(experts) - used,
                                        i ? ",%d" : "%d", pending[(size_t) i].expert);
            if (w < 0) break;
            used += (size_t) w;
        }
        if (n > id_limit && used + 8 < sizeof(experts)) {
            std::snprintf(experts + used, sizeof(experts) - used, ",...");
        }
        const int layer = (int) (&state - layers.data());
        const uint64_t ubatch = cur.n_tokens > 0
            ? (cur.n_tokens <= 1 ? n_decode_step : n_prefill_ubatch)
            : n_decode_step;
        const char * flags = t.direct_fallback > 0 ? "pack,fallback"
            : (t.direct_ok > 0 ? "pack,direct" : "pack,buffered");
        moe_log("q4io-layer schema=1 apk_sha=%s layer=%d ubatch=%llu wall_ns=%lld "
                "unit_total_sum_ns=%lld unit_total_max_ns=%lld pread_sum_ns=%lld pread_max_ns=%lld "
                "copy_sum_ns=%lld copy_max_ns=%lld upload_sum_ns=%lld pread_calls=%llu "
                "pread_bytes=%llu copy_bytes=%llu bytes=%llu requested_bytes=%llu units=%llu "
                "direct_ok=%llu direct_fallback=%llu flags=%s experts=%s",
            env.q4_io_apk_sha.c_str(), layer, (unsigned long long) ubatch,
            (long long) t.wall_ns,
            (long long) t.unit_total_sum_ns, (long long) t.unit_total_max_ns,
            (long long) t.pread_seg_sum_ns, (long long) t.pread_seg_max_ns,
            (long long) t.copy_seg_sum_ns, (long long) t.copy_seg_max_ns,
            (long long) t.upload_seg_sum_ns,
            (unsigned long long) t.pread_calls,
            (unsigned long long) t.pread_bytes, (unsigned long long) t.copy_bytes,
            (unsigned long long) t.pread_bytes, (unsigned long long) t.bytes,
            (unsigned long long) t.units,
            (unsigned long long) t.direct_ok, (unsigned long long) t.direct_fallback,
            flags, experts);
    }
    return t;
}



llama_moe::slot_manager::ticket llama_moe_slot_runtime::impl::wait_managed(layer_state & st, llama_moe::slot_manager::ticket request,
                                            moe_handoff_context context, install_timing & total) {
    {
        moe_handoff_span waiting(handoff_trace, "JOIN_BEGIN", "JOIN_DONE", handoff_request(context, request), request.expert, request.slot);
        try {
            std::unique_lock<std::mutex> lock(st.mutex);
            st.manager->wait(request, lock);
            waiting.complete(); return request;
        } catch (const llama_moe::io_admission_cancelled &) { throw; }
        catch (...) { /* A speculative failure gets one demand retry. */ }
    }
    std::vector<pending_install> retry(1); // allocate before acquiring ownership
    llama_moe::slot_manager::result r;
    {
        std::lock_guard<std::mutex> lock(st.mutex);
        r = st.manager->acquire(request.expert, {context.epoch, 0});
        if (!r.request) throw std::runtime_error("no MoE slot for failed speculative read retry");
        trace_managed_claim(st, r, context);
    }
    if (!r.owner) {
        std::unique_lock<std::mutex> lock(st.mutex); st.manager->wait(r.request, lock); return r.request;
    }
    context = handoff_request(context, r.request);
    context.io_id = handoff_trace.new_io_id();
    handoff_trace.emit("DEMAND_READ_SUBMIT", context, r.request.expert, r.request.slot);
    retry[0] = {r.request.expert, r.request.slot, r.request, context.io_id, true};
    try {
        const auto timing = install_pending(st, retry, true);
        total.n += timing.n; total.n_th = std::max(total.n_th, timing.n_th);
        total.pread_sum_ns += timing.pread_sum_ns; total.pread_max_ns = std::max(total.pread_max_ns, timing.pread_max_ns);
        total.bytes += timing.bytes;
    } catch (...) {
        std::lock_guard<std::mutex> lock(st.mutex); finish_managed(st, r.request, context, false, std::current_exception()); throw;
    }
    return r.request;
}

