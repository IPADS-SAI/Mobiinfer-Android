// MoE slot runtime: slot_manager & live_union admission, window cache
// claim/publish, warm_from_prefill, prewarm, and sweep logging.

#include "llama-moe-slot-impl.h"

using namespace llama_moe_detail;

static evict_override effective_global_evict(
        const llama_moe_env_config & cfg,
        int32_t window_width,
        int32_t prefetch_slots,
        int32_t n_expert) {
    if (!cfg.evict_raw.empty()) {
        return evict_policy_from_cfg(cfg);
    }
    if (llama_moe::config::should_auto_enable_lrfu(window_width, prefetch_slots, n_expert)) {
        return {llama_moe::slot_manager::evict_policy::lrfu, llama_moe::slot_manager::kDefaultLrfuHalfLife};
    }
    return {llama_moe::slot_manager::evict_policy::lru, 0};
}

static bool effective_pf_probation_for_policy(
        const llama_moe_env_config & cfg,
        llama_moe::slot_manager::evict_policy policy) {
    const bool has_explicit = !cfg.pf_probation_raw.empty();
    return llama_moe::config::effective_pf_probation(
        has_explicit,
        has_explicit ? cfg.pf_probation() : false,
        policy != llama_moe::slot_manager::evict_policy::lru);
}

/// P1b：构造 slot_manager（含 pin/最坏选中预算校验），供 resize 预创建。
std::unique_ptr<llama_moe::slot_manager> llama_moe_slot_runtime::impl::make_slot_manager(size_t il, int32_t window_width,
        int32_t prefetch, int32_t rows, std::string & why) const {
    const auto & st = layers[il];
    const int32_t persistent = (int32_t) std::count(st.pinned_experts.begin(), st.pinned_experts.end(), (uint8_t) 1);
    const int32_t cache = window_width - prefetch;
    const int32_t worst_selected = std::min(n_expert - persistent,
            rows * (int32_t) model.hparams.n_expert_used);
    // live-union 例外（与 init_slot_managers 的闸门一致）：批宽已按「最坏并集 +
    // pins <= 物理宽度」夹过，且运行期会先淘汰 LRU、再让预读让位，所以 demand
    // 合法地可以使用预读暂存区那 K 格 —— 闸门用 demand_capacity 而不是 cache。
    // During staging st.window_width is still the OLD width; evaluate the
    // staged width. Unified LRU uses the whole window (c+K), split uses c.
    const int32_t cap = live_union_active && prefetch_unified ? window_width : cache;
    if (persistent + worst_selected > cap) {
        why = format("slot-manager: permanent pin budget %d plus worst selected %d exceeds %s %d",
                     persistent, worst_selected,
                     live_union_active && prefetch_unified ? "live-union capacity" : "cache", cap);
        return nullptr;
    }
    const auto evict = effective_global_evict(env, window_width, prefetch, n_expert);
    const auto evict_layers = evict_layers_from_cfg(env);
    const auto override_it = evict_layers.find((int32_t) il);
    const auto evict_here = override_it != evict_layers.end() ? override_it->second : evict;
    const bool layer_pf_probation = effective_pf_probation_for_policy(env, evict_here.first);
    std::unique_ptr<llama_moe::slot_manager> m(new llama_moe::slot_manager(
            const_cast<std::mutex &>(st.mutex), n_expert, window_width, cache,
            prefetch_unified, prefetch, layer_pf_probation, evict_here.first, evict_here.second));
    for (int32_t e = 0; e < n_expert; ++e) {
        m->set_persistent(e, st.pinned_experts[(size_t) e] != 0);
    }
    return m;
}



void llama_moe_slot_runtime::impl::init_slot_managers(const std::vector<char> * only) {
    if (!env.pf_probation_raw.empty()) {
        pf_probation = env.pf_probation();
        if (pf_probation && (!slot_manager_enabled() || decode_window <= 0 || matmul_split > 0 || first_moe_layer < 0)) {
            throw std::runtime_error("LLAMA_MOE_PF_PROBATION requires LLAMA_MOE_EXPERT_READY=1, decode window and matmul_split=0");
        }
    } else if (slot_manager_enabled() && decode_window > 0 && matmul_split == 0 && first_moe_layer >= 0) {
        const int32_t ref_w = decode_window + prefetch_slots;
        const auto evict = effective_global_evict(env, ref_w, prefetch_slots, n_expert);
        pf_probation = effective_pf_probation_for_policy(env, evict.first);
    } else {
        pf_probation = false;
    }
    if (!slot_manager_enabled()) {
        if (decode_window > 0) {
            const int32_t ref_w = decode_window + prefetch_slots;
            const auto evict = effective_global_evict(env, ref_w, prefetch_slots, n_expert);
            const auto evict_layers = evict_layers_from_cfg(env);
            if (evict.first != llama_moe::slot_manager::evict_policy::lru || !evict_layers.empty()) {
                if (!evict_logged) {
                    evict_logged = true;
                    auto name = [](std::pair<llama_moe::slot_manager::evict_policy, uint32_t> p) {
                        if (p.first == llama_moe::slot_manager::evict_policy::lrfu) {
                            return format("lrfu<%u>", p.second ? p.second : llama_moe::slot_manager::kDefaultLrfuHalfLife);
                        }
                        return p.first == llama_moe::slot_manager::evict_policy::lfu
                            ? (p.second ? format("lfu<%u>", p.second) : std::string("lfu")) : std::string("lru");
                    };
                    moe_log("evict-policy (unmanaged): global %s%s (layer_overrides=%zu)",
                            name(evict).c_str(),
                            (env.evict_raw.empty() && evict.first == llama_moe::slot_manager::evict_policy::lrfu) ? " [auto W<=128]" : "",
                            evict_layers.size());
                }
                for (size_t il = 0; il < layers.size(); ++il) {
                    auto & st = layers[il];
                    if (!st.enabled) continue;
                    if (only && !(*only)[il]) continue;
                    const auto it = evict_layers.find((int32_t) il);
                    const auto here = it != evict_layers.end() ? it->second : evict;
                    st.unmanaged_evict_policy = here.first;
                    if (here.first == llama_moe::slot_manager::evict_policy::lrfu) {
                        st.unmanaged_lrfu.init(n_expert, here.second);
                    }
                }
            }
        }
        return;
    }
    if (decode_window <= 0 || matmul_split > 0) return;
    for (size_t il = 0; il < layers.size(); ++il) {
        auto & st = layers[il];
        if (!st.enabled) continue;
        if (only && !(*only)[il]) continue;
        if (st.window_start != 0) throw std::runtime_error("managed MoE requires layer-local window indices");
        const int32_t persistent = (int32_t) std::count(st.pinned_experts.begin(), st.pinned_experts.end(), (uint8_t) 1);
        const int32_t cache = st.window_width - prefetch_slots;
        const int32_t worst_selected = std::min(n_expert - persistent,
            window_max_rows * (int32_t) model.hparams.n_expert_used);
        // Keep the existing K writer reserve even for a unified window.
        // Strict permanent pins cannot consume the demand safety margin.
        //
        // **live-union 例外**：它已经把批宽夹到「最坏并集 + pins <= 物理宽度」，
        // 并且在运行期会先淘汰 LRU、再让预读让位；此时 demand 合法地可以使用
        // 预读暂存区那 K 格（统一 LRU），所以闸门要用 demand_capacity 而不是 c。
        // 闸门本身保留 —— 它防的是 pin 预算把 demand 挤死（那是真会抛的）。
        const int32_t cap = live_union_active && prefetch_unified ? demand_capacity(st) : cache;
        if (persistent + worst_selected > cap) {
            throw std::runtime_error(format("slot-manager: permanent pin budget %d plus worst selected %d exceeds %s %d; reduce prewarm pins",
                persistent, worst_selected, live_union_active && prefetch_unified ? "live-union capacity" : "cache", cap));
        }
        const auto evict = effective_global_evict(env, st.window_width, prefetch_slots, n_expert);
        const auto evict_layers = evict_layers_from_cfg(env);
        if (!evict_logged) {
            evict_logged = true;
            auto name = [](std::pair<llama_moe::slot_manager::evict_policy, uint32_t> p) {
                if (p.first == llama_moe::slot_manager::evict_policy::lrfu) {
                    return format("lrfu<%u>", p.second ? p.second : llama_moe::slot_manager::kDefaultLrfuHalfLife);
                }
                return p.first == llama_moe::slot_manager::evict_policy::lfu
                    ? (p.second ? format("lfu<%u>", p.second) : std::string("lfu")) : std::string("lru");
            };
            std::string layers_dist;
            if (!evict_layers.empty()) {
                size_t n_lfu = 0, n_lrfu = 0;
                for (const auto & kv : evict_layers) {
                    if (kv.second.first == llama_moe::slot_manager::evict_policy::lfu) ++n_lfu;
                    if (kv.second.first == llama_moe::slot_manager::evict_policy::lrfu) ++n_lrfu;
                }
                layers_dist = format("，按层覆盖 %zu 层（其中 %zu 层 lfu，%zu 层 lrfu）",
                                     evict_layers.size(), n_lfu, n_lrfu);
            }
            moe_log("evict-policy: 全局 %s%s%s", name(evict).c_str(),
                    (env.evict_raw.empty() && evict.first == llama_moe::slot_manager::evict_policy::lrfu) ? " [auto W<=128]" : "",
                    layers_dist.c_str());
        }
        const size_t layer_ix = (size_t) (&st - layers.data());
        const auto override_it = evict_layers.find((int32_t) layer_ix);
        const auto evict_here = override_it != evict_layers.end() ? override_it->second : evict;
        const bool layer_pf_probation = effective_pf_probation_for_policy(env, evict_here.first);
        if (layer_pf_probation) {
            pf_probation = true;
        }
        st.manager.reset(new llama_moe::slot_manager(st.mutex, n_expert, st.window_width,
            st.window_width - prefetch_slots, prefetch_unified, prefetch_slots, layer_pf_probation,
            evict_here.first, evict_here.second));
        st.requests.resize((size_t) n_expert);
        for (int32_t e = 0; e < n_expert; ++e) st.manager->set_persistent(e, st.pinned_experts[(size_t) e] != 0);
        if (chunk_paging && pager && chunk_paging_pl(il) >= 0 && st.k8_group_width > 0) {
            const int32_t per = st.k8_group_width;
            const int32_t win = st.window_width > 0 ? st.window_width : pager->slots_per_layer();
            for (int32_t g = 0; g < pager->chunks_per_layer(); ++g) {
                if (st.k8_missing & (1u << g)) {
                    st.manager->set_slot_backed_range(g * per, std::min<int32_t>(win, (g + 1) * per), false);
                }
            }
        }
    }
    lookahead.layer_mutex_fn = [this](int layer) -> std::mutex * {
        return &layers[(size_t) layer].mutex;
    };
    lookahead.enqueue_unlocked_fn = [this](int layer, int expert, uint64_t epoch, uint64_t job, int rows) {
        auto & st = layers[(size_t) layer];
        // P2 slab：被释放层没有 manager（bank 回退），预读不能入队。
        // 调用方已持有 st.mutex（见 lookahead.enqueue_fn 与 lookahead worker）。
        if (!st.manager) {
            return llama_moe::slot_manager::result{};
        }
        const auto r = st.manager->enqueue(expert, {epoch, job});
        const auto context = handoff_request({job, epoch, layer, rows, "prefetch", 0, "window"}, r.request);
        handoff_trace.emit(r.action == llama_moe::slot_manager::outcome::created ? "REQUEST_ENQUEUED" :
                           r.action == llama_moe::slot_manager::outcome::coalesced ? "ENQUEUE_COALESCE" : "ENQUEUE_SELECTED_SKIP",
                           context, expert, r.request.slot, (int32_t) r.action);
        if (r.action == llama_moe::slot_manager::outcome::coalesced) ++manager_coalesced;
        return r;
    };
    lookahead.enqueue_fn = [this](int layer, int expert, uint64_t epoch, uint64_t job, int rows) {
        auto & st = layers[(size_t) layer];
        std::lock_guard<std::mutex> lock(st.mutex);
        return lookahead.enqueue_unlocked_fn(layer, expert, epoch, job, rows);
    };
    lookahead.cancel_fn = [this](int layer, llama_moe::slot_manager::ticket request) {
        auto & st = layers[(size_t) layer];
        std::lock_guard<std::mutex> lock(st.mutex);
        if (!st.manager) {
            return false;
        }
        const bool cancelled = st.manager->cancel_queued(request);
        if (cancelled) handoff_trace.emit("REQUEST_CANCELLED",
            handoff_request({0, 0, layer, 0, "control", 0, "window"}, request), request.expert, request.slot);
        return cancelled;
    };
}



void llama_moe_slot_runtime::impl::observe_io_admission(void * data, const llama_moe::io_admission::observation & event) noexcept {
    auto & owner = *static_cast<impl *>(data);
    const auto & payload = *static_cast<const io_trace_payload *>(event.payload);
    auto context = payload.context;
    if (event.request.expert >= 0) {
        context.layer = event.request.layer; context.binding = event.request.binding; context.generation = event.request.generation;
    }
    using action = llama_moe::io_admission::action;
    const char * name = event.event == action::wait ? "IO_ADMIT_WAIT" : event.event == action::grant ? "IO_ADMIT_GRANT" :
        event.event == action::release ? "IO_ADMIT_RELEASE" : event.event == action::cancel ? "IO_ADMIT_CANCEL" :
        event.event == action::boost ? "IO_ADMIT_BOOST" : event.event == action::needed_begin ? "IO_NEEDED_SCOPE_BEGIN" : "IO_NEEDED_SCOPE_END";
    moe_handoff_detail detail;
    detail.admit_seq = event.sequence;
    detail.admit_class = event.category == llama_moe::io_admission::priority::background ? "background" :
        event.category == llama_moe::io_admission::priority::needed_prefetch ? "needed_prefetch" : "demand";
    detail.admit_active = event.active; detail.admit_waiters = event.waiting; detail.admit_capacity = event.capacity;
    owner.handoff_trace.emit(name, context, event.request.expert, payload.slot, payload.needed_count, 0, {}, detail);
}



void llama_moe_slot_runtime::impl::init_io_admission() {
    const uint32_t limit = env.expert_io_budget();
    if (!limit) return;
    if (!managers_active() || matmul_split > 0) {
        throw std::runtime_error("LLAMA_MOE_EXPERT_IO_BUDGET requires LLAMA_MOE_EXPERT_READY=1, decode window and matmul_split=0");
    }
    io_needed_snapshot.resize((size_t) n_expert);
    io_budget.reset(new llama_moe::io_admission(limit, (size_t) n_expert,
        handoff_trace.enabled() ? observe_io_admission : nullptr, this));
    moe_log("io-budget: enabled=1 limit=%u scope=ready-window", limit);
}



void llama_moe_slot_runtime::impl::init_h1_front() {
    h1_front = env.prefetch_h1_front();
    if (!h1_front) return;
    if (!managers_active() || matmul_split > 0 || !lookahead.enabled || !lookahead.window_mode || lookahead.read_n <= 0 || io_budget) {
        throw std::runtime_error("LLAMA_MOE_PREFETCH_H1_FRONT requires Ready window, split=0, active prefetch/read>0 and IO budget=0");
    }
    moe_log("h1-front: enabled=1 first_moe_layer=%d (adds H1 only when actual horizon>1)", first_moe_layer);
}



void llama_moe_slot_runtime::impl::init_prefetch_refresh() {
    if (!lookahead.refresh) return;
    // 判据在 llama-moe-config.h（纯函数）：每个前置条件一位，逐条 host 单测。
    const unsigned missing = llama_moe::config::prefetch_refresh_missing({
        managers_active(), lookahead.window_mode, matmul_split > 0, lookahead.enabled,
        lookahead.read_n, env.lookahead_horizon, io_budget != nullptr, h1_front });
    if (missing) {
        throw std::runtime_error(format(
            "LLAMA_MOE_PREFETCH_REFRESH requires Ready window, split=0, horizon>1, prefetch/read>0 and IO budget/H1 front=0 (missing: %s)",
            llama_moe::config::refresh_missing_text(missing).c_str()));
    }
    moe_log("prefetch-refresh: enabled=1 reserve=%d read=%d deadline=epoch-layer", std::min(2, lookahead.read_n), lookahead.read_n);
}



int32_t llama_moe_slot_runtime::impl::cached_slot(layer_state & st, int32_t expert, bool window) {
    return window && st.manager ? st.manager->resident_slot(expert) : st.expert_to_slot[(size_t) expert];
}



/// 必须在持有该层 mutex 时调用（manager 的计数只能锁内读）。
llama_moe_slot_runtime::impl::admission_view llama_moe_slot_runtime::impl::live_union_view(const layer_state & st, const std::vector<uint8_t> & requested) const {
    admission_view v;
    v.capacity = demand_capacity(st);
    if (st.manager) {
        const auto o = env.live_union_indexed
            ? st.manager->occupancy_of(st.scratch_union_ids.data(), st.scratch_union_ids.size())
            : st.manager->occupancy_of(requested.data());
        if (chunk_paging) {
            if (prefetch_unified) {
                v.capacity = st.manager->backed_slots();
            } else {
                const int32_t w = st.window_width > 0 ? st.window_width : decode_window + prefetch_slots;
                const int32_t cap = std::max<int32_t>(0, w - prefetch_slots);
                int32_t backed = 0;
                for (int32_t k = 0; k < cap; ++k) {
                    if (st.manager->is_backed(k) && st.window_slot_backed(k)) ++backed;
                }
                v.capacity = backed;
            }
        }
        v.inflight  = o.loading;
        v.hold      = o.pinned;
        // 常驻但既不受保护、也不属于本批的，就是可淘汰池。manager 里 loading 的
        // 槽 owner 仍存在但状态不是 resident，已被 occupancy_of 排除。
        v.evictable = o.evictable;
        return v;
    }
    const int32_t w = st.window_width > 0 ? st.window_width : decode_window + prefetch_slots;
    const int32_t full_cap = prefetch_unified ? w : std::max<int32_t>(0, w - prefetch_slots);
    const int32_t hi = std::min<int32_t>(st.window_start + full_cap, (int32_t) st.slot_to_expert.size());
    v.capacity = 0;
    const auto count_slot = [&](int32_t k) {
        ++v.capacity;
        const int32_t e = st.slot_to_expert[(size_t) k];
        if (e == kSlotPending) {
            ++v.inflight;
        } else if (e >= 0 && e < n_expert && !requested[(size_t) e]) {
            if (st.pinned_experts[(size_t) e] || st.protected_experts[(size_t) e]) ++v.hold;
            else ++v.evictable;
        }
    };
    if (env.live_union_indexed && st.k8_missing) {
        llama_moe::visit_backed_window_slots(st.window_start, hi, st.k8_group_width,
                                            st.k8_backings, st.k8_missing, count_slot);
    } else {
        for (int32_t k = st.window_start; k < hi; ++k) {
            if (st.window_slot_backed(k)) {
                count_slot(k);
            }
        }
    }
    return v;
}



/// 让**投机**的预读先让位：它可丢，demand 不可丢。
/// 必须在层锁**外**等 —— worker 发布时会取目标层 mutex，持锁等待就是锁序反转。
void llama_moe_slot_runtime::impl::yield_prefetch(moe_handoff_lock_scope & scope) {
    scope.release();
    lookahead.reset();
    lookahead.drain();
    scope.acquire();
}



/// 返回最终判定，并按需打一行 `live-union: ...`。不改任何槽状态。
llama_moe::admission_decision llama_moe_slot_runtime::impl::live_union_admit(const layer_state & st, int layer, int32_t n_rows,
                                               int32_t union_size, const std::vector<uint8_t> & requested,
                                               moe_handoff_lock_scope & scope) {
    using decision = llama_moe::admission_decision;
    admission_view v = live_union_view(st, requested);
    decision d = llama_moe::decide_admission(union_size, v.avail(), v.evictable);
    int32_t yielded = -1;
    if (d.v == decision::verdict::bank) {
        // 装不下：先让在途预读收工（in_flight -> 0），再判一次。
        // 这条路径只在「并集贴边 + 预读还在飞」时才会走到，属于合理的让位。
        yielded = v.inflight;
        yield_prefetch(scope);
        v = live_union_view(st, requested);
        d = llama_moe::decide_admission(union_size, v.avail(), v.evictable);
    }
    lu_decisions.fetch_add(1, std::memory_order_relaxed);
    if (yielded >= 0) lu_yield.fetch_add(1, std::memory_order_relaxed);
    if (d.v == decision::verdict::window) lu_window.fetch_add(1, std::memory_order_relaxed);
    else if (d.v == decision::verdict::evict) lu_evict.fetch_add(1, std::memory_order_relaxed);
    else lu_bank.fetch_add(1, std::memory_order_relaxed);
    // 日志：默认（未开 env）一行都不打。开了以后前 8 条全打，之后只打非常规
    // 判定（evict/bank）且最多到 64 条，避免 4 行 verify 每步 40 层刷屏。
    static std::atomic<int> logged{0};
    const int idx = logged.fetch_add(1, std::memory_order_relaxed);
    const bool unusual = d.v != decision::verdict::window || yielded >= 0;
    if (idx < 8 || (unusual && idx < 64)) {
        const std::string verdict = d.v == decision::verdict::window ? "window" :
            d.v == decision::verdict::evict ? format("evict=%d", (int) d.evict) : "bank";
        moe_log("live-union: layer=%d rows=%d union=%d avail=%d -> %s%s",
                layer, (int) n_rows, (int) union_size, (int) v.avail(), verdict.c_str(),
                idx == 63 ? "（后续同类日志已节流）" : "");
        if (yielded > 0) {
            moe_log("live-union: layer=%d 预读让位 in_flight=%d -> %d", layer, (int) yielded, (int) v.inflight);
        }
    }
    return d;
}



void llama_moe_slot_runtime::impl::trace_managed_claim(layer_state & st, const llama_moe::slot_manager::result & r, moe_handoff_context context) {
    if (r.victim) {
        ++manager_evicted;
        handoff_trace.emit("SLOT_EVICT", handoff_request(context, r.victim), r.victim.expert, r.victim.slot);
        if (r.probation_victim) {
            moe_handoff_detail detail; detail.reason = "unused_prefetch";
            handoff_trace.emit("PF_PROBATION_VICTIM", handoff_request(context, r.victim), r.victim.expert, r.victim.slot, 0, 0, {}, detail);
        }
    }
    if (r.action == llama_moe::slot_manager::outcome::promoted) {
        ++manager_promoted;
        moe_handoff_detail detail; detail.related_generation = r.previous.generation;
        handoff_trace.emit("QUEUED_PROMOTION", handoff_request(context, r.request), r.request.expert, r.request.slot, 0, 0, {}, detail);
    }
    if (r.owner) {
        handoff_trace.emit("SLOT_CLAIM", handoff_request(context, r.request), r.request.expert, r.request.slot);
    }
    GGML_UNUSED(st);
}



bool llama_moe_slot_runtime::impl::finish_managed(layer_state & st, llama_moe::slot_manager::ticket request,
                    moe_handoff_context context, bool success, std::exception_ptr error) {
    const bool accepted = success ? st.manager->complete(request) : st.manager->fail(request, error);
    handoff_trace.emit(success ? "SLOT_READY" : "SLOT_FAILED", handoff_request(context, request),
                       request.expert, request.slot, accepted ? 0 : -1);
    if (!success && accepted) ++manager_failed;
    if (success && !accepted) ++n_slot_collision;
    return accepted;
}



/// 预读专用：把一个 expert 读进**目标层自己的窗口**（按窗口 LRU 挑 slot）。
///
/// 与 process() 的安装路径共用同一套 slot 选择规则，所以预读的成果对那层来说
/// 就是一次普通的缓存命中 —— 不需要乒乓区、也不需要事后搬运。
///
/// 调用时机保证安全：预读在层 L-1 的 process() 里 arm、在层 L 的 process()
/// 开头 take() 处等它结束，所以 worker 动层 L 的窗口时，层 L 没有在跑。
/// 清空一层缓存的映射表。
///
/// 保留 `kSlotPending`：那是预读 worker 已认领、正在写的 slot。正常路径上
/// 清空只发生在 prefill→decode 边界（那时没有 worker 在飞），但保留判断更安全
/// —— 否则会把 worker 的位置标成空闲，主路径分配过去就撞车了。
void llama_moe_slot_runtime::impl::clear_layer_cache(layer_state & st) {
    for (auto & e : st.slot_to_expert) {
        if (e != kSlotPending) {
            e = kSlotFree;
        }
    }
    // expert_to_slot 不能整体清：pending 的专家此时还没登记，所以直接全清是安全的。
    std::fill(st.expert_to_slot.begin(), st.expert_to_slot.end(), kSlotFree);
    std::fill(st.slot_pf_fresh.begin(), st.slot_pf_fresh.end(), (uint8_t) 0);
    invalidate_dsp_fastpath_layer(st);
}



/// 预读：把一个预测专家读进**目标层自己的窗口**，与缓存共用同一片 slot 池。
///
/// 关键设计：**锁内只做「认领 slot」，读盘在锁外，读完再锁内「发布」**。
///
/// 为什么必须这样：以前这个函数从头到尾持着 `st.mutex` 读盘（每次读 ~1ms），
/// 而主线程的 `process()` 要拿同一把锁 —— 于是主线程被 worker 的读盘挡住，
/// 实测每 token 白等 43ms。**这才是「缓存与预读互斥」的真正原因**，
/// 不是两者本质上冲突。
///
/// 认领期间该 slot 标成 `kSlotPending`：主路径分配/淘汰都会跳过它，
/// 所以主线程既不会覆盖它、也不会误用未写完的内容。
/// 认领一个槽位并标 `kSlotPending`（内容尚未写入）。**调用方必须已持 st.mutex**。
///
/// `cache_only` 决定从哪一段挑：
///   true  → 只在**缓存区** [window_start, window_start + c_il) 里挑（预热用；
///           预热的是「会跨 token 复用」的专家，本就该进缓存区）
///   false → 在**预读区**里挑（预读用；统一模式下就是整层窗口）
///
/// 返回 -1 = 该专家已在窗口里，或无处可放。
int32_t llama_moe_slot_runtime::impl::claim_slot_in_window(layer_state & st, int32_t expert, bool cache_only,
                             const moe_handoff_context * trace_context) {
    // P2 slab：被释放层没有窗口，任何 claim 都是错误的（调用方应先检查）。
    if (st.slab_released) {
        return -1;
    }
    if (decode_window <= 0 || expert < 0 || expert >= n_expert) {
        return -1;
    }
    if (st.expert_to_slot[(size_t) expert] >= 0) {
        return -1;   // 已经在（缓存区或预读区）—— 白读，跳过
    }
    const int32_t w_il = st.window_width > 0 ? st.window_width : (decode_window + prefetch_slots);
    const int32_t c_il = std::max<int32_t>(1, w_il - prefetch_slots);
    const int32_t lo = st.window_start;
    const int32_t hi = cache_only ? st.window_start + c_il
                                  : st.window_start + w_il;
    const int32_t from = cache_only ? lo
                                    : (prefetch_unified ? lo : st.window_start + c_il);

    int32_t slot = st.first_free_slot(from, hi, true, expert);
    if (slot < 0) {
        for (int32_t cand = from; cand < hi; ++cand) {
            if (!st.window_slot_backed(cand) || st.slot_to_expert[(size_t) cand] < 0) {
                continue;
            }
            const int32_t resident = st.slot_to_expert[(size_t) cand];
            if (resident >= 0 && (st.protected_experts[(size_t) resident] ||
                                  st.pinned_experts[(size_t) resident])) continue;
            const bool c_fresh = (size_t) cand < st.slot_pf_fresh.size() && st.slot_pf_fresh[(size_t) cand];
            const bool s_fresh = slot >= 0 && (size_t) slot < st.slot_pf_fresh.size() && st.slot_pf_fresh[(size_t) slot];
            if (slot < 0 || (st.preferred_slot(cand, expert) != st.preferred_slot(slot, expert)
                    ? st.preferred_slot(cand, expert)
                    : (c_fresh != s_fresh ? !c_fresh : st.unmanaged_evict_better(cand, slot)))) {
                slot = cand;
            }
        }
    }
    if (slot < 0) {
        return -1;
    }
    const int32_t evicted = st.slot_to_expert[(size_t) slot];
    if (trace_context && evicted >= 0) handoff_trace.emit("LEGACY_SLOT_EVICT", *trace_context, evicted, slot);
    if (evicted >= 0) {
        clear_legacy_pf_fresh(st, slot, true);
        st.expert_to_slot[(size_t) evicted] = kSlotFree;
        mark_stage2_table_dirty(st);
    } else {
        clear_legacy_pf_fresh(st, slot, false);
    }
    st.slot_to_expert[(size_t) slot] = kSlotPending;   // 认领，内容尚未写入
    return slot;
}



/// 读完后登记为有效缓存条目。**调用方必须已持 st.mutex**。
/// 返回是否真的登记（专家在读盘期间被主路径抢先装好时不登记，丢弃这份）。
bool llama_moe_slot_runtime::impl::publish_slot_in_window(layer_state & st, int32_t expert, int32_t slot, bool mark_pf_fresh) {
    // 读盘期间主路径可能已经把同一个专家装好了（它自己读的），那就丢弃这份。
    if (st.expert_to_slot[(size_t) expert] >= 0) {
        clear_legacy_pf_fresh(st, slot, false);
        st.slot_to_expert[(size_t) slot] = kSlotFree;
        return false;
    }
    // 不变量：publish 的这个 slot 必须仍是**本专家**认领的 kSlotPending。
    // 如果它变成了别的专家的有效条目（slot 空间混用 / 认领被抢），
    // 这里强行写就会覆盖别人的数据 —— 计一次碰撞并放弃，宁可不缓存。
    // 这条检查是评审指出的「乒乓格号被当成窗口偏移」那一类错误的运行时探针。
    if (st.slot_to_expert[(size_t) slot] != kSlotPending) {
        n_slot_collision++;
        return false;
    }
    st.slot_to_expert[(size_t) slot] = expert;
    st.expert_to_slot[(size_t) expert] = slot;
    st.slot_age[(size_t) slot] = st.touch_age();
    if (mark_pf_fresh) {
        if (st.slot_pf_fresh.size() < st.slot_to_expert.size()) {
            st.slot_pf_fresh.resize(st.slot_to_expert.size(), 0);
        }
        st.slot_pf_fresh[(size_t) slot] = 1;
    } else {
        clear_legacy_pf_fresh(st, slot, false);
    }
    mark_stage2_table_dirty(st);
    if (audit_spare && st.shared_binding_base) moe_log("spare-load layer=%d expert=%d", (st.shared_binding_base-1)/8, expert);
    st.n_prefetch_published++;
    return true;
}



// Preserve recently used prefill experts in the physically separate decode
// window. The existing prewarm placement path republishes their mappings
// when decode begins; no extra file reads or expert allocations are needed.
// Called with the layer mutex held, after all shared-bank reads completed.
void llama_moe_slot_runtime::impl::warm_from_prefill(layer_state & st, int layer, const std::vector<int32_t> & experts,
                       const std::vector<int32_t> & slots, int n_rows, bool is_tail_warm) {
    // Under shared zero-copy prefill routes, Decode hits are read in-place (not copied
    // into the prefill bank) and cold Decode slots are already filled directly from SSD.
    if (pf_shared_routes_active) return;
    const bool paging_layer = chunk_paging && pager && layer >= 0 && chunk_paging_pl((size_t) layer) >= 0;
    if (st.k8_missing && !paging_layer) return;
    // Copying into overlapping decode views would corrupt live prefill weights.
    // Hybrid-reusable layers warm ONLY their physically disjoint decode families
    // (skipping exclusive prefill-bank families), and are reset before Decode.
    if (st.dec_overlaps_prefill && !st.prefill_hybrid_reuse) return;
    if (st.prefill_hybrid_reuse && verify_slot_enabled()) return;
    const int rows = std::min(prefill_warm_rows(), n_rows);
    if (rows <= 0 || !shared_bank || decode_window <= 0 || st.dec_bindings.empty()) return;
    // Warm up to all currently backed cache slots on this layer (full window
    // when pre-allocated, or all resident chunks after a shrink).
    const int cache_capacity = st.window_width - prefetch_slots;
    int capacity = cache_capacity;
    if (paging_layer) {
        int backed_cache = 0;
        for (int s = 0; s < cache_capacity; ++s) {
            if (st.window_slot_backed(s)) ++backed_cache;
        }
        capacity = backed_cache;
    }
    const size_t ranks = experts.size() / n_rows;
    if (capacity <= 0 || ranks == 0 || experts.size() != slots.size()) return;
    if (st.manager && (st.manager->writers() || st.manager->pins())) return;

    using pack_fn = size_t (*)(void *, const void *, int, int64_t, int64_t);
    struct family_copy { const binding * src; const binding * dst; size_t bytes; const std::vector<ggml_tensor *> * groups; };
    std::vector<family_copy> families;
    for (size_t bi = 0; bi < st.bindings.size(); ++bi) {
        if (st.prefill_hybrid_reuse &&
            (bi >= st.binding_dec_disjoint.size() || !st.binding_dec_disjoint[bi])) {
            continue;
        }
        const auto & src = st.bindings[bi];
        auto dst = std::find_if(st.dec_bindings.begin(), st.dec_bindings.end(),
            [&](const binding & b) { return b.entry == src.entry; });
        if (dst == st.dec_bindings.end()) throw std::runtime_error("prefill warm family missing");
        auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(src.tensor->buffer));
        auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        auto pack = reg ? (pack_fn) ggml_backend_reg_get_proc_address(reg, src.entry->compact_q3k ?
            "ggml_backend_pack_moe_expert_compact" : "ggml_backend_pack_moe_expert") : nullptr;
        // This path is specific to the verified Hexagon tiled layout.
        if (!pack) return;
        if (src.tensor->type != dst->tensor->type || src.tensor->ne[0] != dst->tensor->ne[0] ||
            src.tensor->ne[1] != dst->tensor->ne[1] ||
            !ggml_backend_buffer_is_host_addressable(src.tensor->buffer) ||
            !ggml_backend_buffer_is_host_addressable(dst->tensor->buffer)) {
            throw std::runtime_error("prefill warm incompatible family");
        }
        const size_t bytes = pack(nullptr, nullptr, src.tensor->type, src.tensor->ne[0], src.tensor->ne[1]);
        if (!bytes) throw std::runtime_error("prefill warm unsupported type");
        const uintptr_t src_begin = (uintptr_t) src.tensor->data;
        const uintptr_t dst_begin = (uintptr_t) dst->tensor->data;
        if (src_begin < dst_begin + bytes * dst->tensor->ne[2] &&
            dst_begin < src_begin + bytes * src.tensor->ne[2]) {
            throw std::runtime_error("prefill and decode warm buffers overlap");
        }
        const int fam = std::min<int>((int) std::distance(st.dec_bindings.begin(), dst),
                                      (int) st.dec_bind_fams.size() - 1);
        const int fam_id = fam >= 0 ? st.dec_bind_fams[(size_t) fam] : -1;
        const std::vector<ggml_tensor *> * groups = nullptr;
        for (auto & a : window_arenas) {
            if (!a) continue;
            for (auto & ke : a->k8_entries) if (ke.il == (size_t) layer && ke.fam == fam_id) groups = &ke.peers;
        }
        families.push_back({ &src, &*dst, bytes, groups });
    }
    if (families.empty()) return;

    const int64_t start = now_ns();
    std::vector<prewarm_place> placed;
    size_t copied = 0, verified = 0;
    const bool verify = verify_slot_enabled();
    const bool rank_first = env.prefill_warm_rank_first;
    struct warm_cand {
        int32_t expert;
        int32_t src_slot;
        uint32_t freq;
        uint32_t rank_score;
        int32_t last_row;
    };
    std::vector<warm_cand> cands;
    cands.reserve((size_t) std::min(n_expert, std::max(capacity, 1)));
    if (n_rows >= 256) {
        // Wide prefill chunk: rank experts by frequency across all `rows`
        // (breaking ties by higher-rank weight, then recency) so subsequent
        // chunks maximize RAM hits and steady-state decode starts hot.
        std::vector<warm_cand> stats_by_exp((size_t) n_expert, { -1, -1, 0, 0, -1 });
        const int row_begin = n_rows - rows;
        const uint32_t row_denom = (uint32_t) std::max(1, rows - 1);
        for (int row = row_begin; row < n_rows; ++row) {
            // Linear 1x..4x recency ramp so tail tokens (question / assistant turn)
            // outweigh earlier paragraphs when a topic shift occurs inside the chunk.
            const uint32_t row_w = 1u + (uint32_t) ((3ULL * (uint64_t) (row - row_begin)) / row_denom);
            const size_t row_base = (size_t) row * ranks;
            for (size_t rank = 0; rank < ranks; ++rank) {
                const size_t index = row_base + rank;
                const int32_t expert = experts[index];
                if (expert < 0 || expert >= n_expert) continue;
                auto & st_e = stats_by_exp[(size_t) expert];
                st_e.expert = expert;
                st_e.src_slot = slots[index];
                st_e.freq += row_w;
                st_e.rank_score += row_w * (uint32_t) (ranks - rank);
                st_e.last_row = row;
            }
        }
        for (const auto & st_e : stats_by_exp) {
            if (st_e.freq > 0) {
                cands.push_back(st_e);
            }
        }
        std::sort(cands.begin(), cands.end(), [](const warm_cand & a, const warm_cand & b) {
            if (a.freq != b.freq) return a.freq > b.freq;
            if (a.rank_score != b.rank_score) return a.rank_score > b.rank_score;
            if (a.last_row != b.last_row) return a.last_row > b.last_row;
            return a.expert < b.expert;
        });
    } else {
        // Slot selection only: required experts and routing weights are unchanged.
        // Default traversal preserves the previous reverse-row order exactly.
        std::vector<uint8_t> seen((size_t) n_expert, 0);
        for (size_t candidate = 0; candidate < (size_t) rows * ranks; ++candidate) {
            const int row = n_rows - 1 - (int) (rank_first ? candidate % rows : candidate / ranks);
            const size_t rank = rank_first ? candidate / rows : candidate % ranks;
            const size_t index = (size_t) row * ranks + rank;
            const int32_t expert = experts[index];
            if (expert < 0 || expert >= n_expert || seen[(size_t) expert]) continue;
            seen[(size_t) expert] = 1;
            cands.push_back({ expert, slots[index], 1, 0, row });
        }
    }
    struct warm_job {
        int expert;
        int src_slot;
        int dst_slot;
        llama_moe::slot_manager::result managed;
        moe_handoff_context ctx;
    };
    std::vector<warm_job> jobs;
    jobs.reserve((size_t) capacity);
    int32_t next_warm_slot = 0;

    // On an already-warmed layer (dec_warmed_once == true):
    //   - Short follow-up prompt (prefill_turn_tokens <= warm_rows): zero-evict
    //     (preserve hot prior-turn decode residents, fill only free backed slots).
    //   - Long multi-chunk prompt tail (is_tail_warm && prefill_turn_tokens > warm_rows):
    //     evict stale cold slots from Chunk 0 / prior prompts while promoting and
    //     temporarily pinning all already-resident top-`capacity` tail experts so
    //     tail experts never evict one another.
    const bool was_warmed = st.dec_warmed_once.load(std::memory_order_acquire);
    const bool allow_evict = llama_moe::config::should_prefill_warm_allow_evict(
        was_warmed, is_tail_warm,
        prefill_turn_tokens.load(std::memory_order_acquire),
        prefill_warm_rows());
    const size_t top_n = std::min<size_t>(cands.size(), (size_t) capacity);

    struct tail_pin_guard {
        llama_moe::slot_manager * mgr = nullptr;
        std::vector<int32_t> pinned;
        ~tail_pin_guard() {
            if (!mgr) return;
            for (int32_t e : pinned) {
                mgr->unpin(e);
            }
        }
    } pin_guard;

    if (st.manager && allow_evict && top_n > 0) {
        pin_guard.mgr = st.manager.get();
        pin_guard.pinned.reserve(top_n);
        // Pin already-resident top-`capacity` tail experts across acquire() so
        // tail experts never evict one another; final MRU ordering (including
        // touching resident hits) is applied in unified reverse order below.
        for (size_t ci = 0; ci < top_n; ++ci) {
            const int32_t e = cands[ci].expert;
            if (st.manager->resident_slot(e) >= 0) {
                st.manager->pin(e);
                pin_guard.pinned.push_back(e);
            }
        }
    }

    std::vector<int32_t> cand_job(top_n, -1);
    for (size_t ci = 0; ci < top_n; ++ci) {
            const auto & cand = cands[ci];
            if ((int) placed.size() >= capacity) break;
            const int expert = cand.expert;
            const int src_slot = cand.src_slot;
            int dst_slot = (int) placed.size();
            if (st.shared_binding_base) {
                while (next_warm_slot < capacity && !st.claim_physical_slot(next_warm_slot)) ++next_warm_slot;
                if (next_warm_slot >= capacity) break;
                dst_slot = next_warm_slot++;
            } else if (paging_layer && !st.manager) {
                while (next_warm_slot < cache_capacity && !st.window_slot_backed(next_warm_slot)) ++next_warm_slot;
                if (next_warm_slot >= cache_capacity) break;
                dst_slot = next_warm_slot++;
            }
            llama_moe::slot_manager::result managed;
            auto warm_context = handoff_thread.context; warm_context.source = "prewarm"; warm_context.domain = "window";
            if (st.manager) {
                managed = allow_evict
                    ? st.manager->acquire(expert, {graph_epoch, 0}, llama_moe::slot_manager::origin::prewarm, true)
                    : st.manager->acquire_free_no_evict(expert, {graph_epoch, 0}, llama_moe::slot_manager::origin::prewarm, true);
                if (!managed.request) continue;
                dst_slot = managed.request.slot;
                if (!managed.owner) { placed.push_back({layer, expert, dst_slot}); continue; }
                trace_managed_claim(st, managed, warm_context);
            }
            for (const auto & family : families) {
                if (src_slot < 0 || src_slot >= family.src->tensor->ne[2]) {
                    if (st.manager && managed.owner) finish_managed(st, managed.request, warm_context, false);
                    throw std::runtime_error("prefill warm slot out of range");
                }
                if (family.groups && family.groups->size() == (size_t) k8_backings) {
                    const int per = (int) (*family.groups)[0]->ne[2];
                    if (per <= 0 || dst_slot < 0 || (size_t) (dst_slot / per) >= family.groups->size()) {
                        if (st.manager && managed.owner) finish_managed(st, managed.request, warm_context, false);
                        throw std::runtime_error("prefill warm slot out of range");
                    }
                } else if (dst_slot < 0 || dst_slot >= family.dst->tensor->ne[2]) {
                    if (st.manager && managed.owner) finish_managed(st, managed.request, warm_context, false);
                    throw std::runtime_error("prefill warm slot out of range");
                }
            }
            cand_job[ci] = (int32_t) jobs.size();
            jobs.push_back({ expert, src_slot, dst_slot, managed, warm_context });
            placed.push_back({ layer, expert, dst_slot });
    }

    // Release temporary tail pins before copying / completing jobs so writers() / pins() stay clean.
    for (int32_t e : pin_guard.pinned) {
        if (pin_guard.mgr) pin_guard.mgr->unpin(e);
    }
    pin_guard.pinned.clear();

    auto dst_ptr_for = [&](const family_copy & family, int slot_idx) -> uint8_t * {
        if (family.groups && family.groups->size() == (size_t) k8_backings) {
            const int per = (int) (*family.groups)[0]->ne[2];
            return (uint8_t *) (*family.groups)[(size_t) (slot_idx / per)]->data +
                   (size_t) (slot_idx % per) * family.bytes;
        }
        return (uint8_t *) family.dst->tensor->data + (size_t) slot_idx * family.bytes;
    };

    const size_t n_jobs = jobs.size();
    const int req_warm_th = env.prefill_warm_threads;
    const int n_th = llama_moe::config::resolve_prefill_warm_threads(req_warm_th, env.io_threads, n_jobs);
    const int warm_pace_us = env.prefill_warm_pace_us;
    if (n_th > 1 && !verify) {
        std::atomic<size_t> next_job{0};
        auto work = [&]() {
            for (;;) {
                const size_t ji = next_job.fetch_add(1, std::memory_order_relaxed);
                if (ji >= n_jobs) break;
                const auto & job = jobs[ji];
                for (const auto & family : families) {
                    std::memcpy(dst_ptr_for(family, job.dst_slot),
                                (uint8_t *) family.src->tensor->data + (size_t) job.src_slot * family.bytes,
                                family.bytes);
                }
                if (warm_pace_us > 0 && n_rows >= 256 && ((ji + 1) & 3u) == 0) {
                    std::this_thread::sleep_for(std::chrono::microseconds(warm_pace_us));
                }
            }
        };
        if (!warm_pool.run(n_th, work)) {
            std::vector<std::thread> workers;
            workers.reserve((size_t) n_th);
            for (int ti = 0; ti < n_th; ++ti) {
                workers.emplace_back(work);
            }
            for (auto & w : workers) w.join();
        }
        for (const auto & family : families) copied += n_jobs * family.bytes;
        if (st.manager) {
            // Complete newly-installed jobs and touch already-resident hits in ONE
            // unified reverse priority order so cands[0] always lands at MRU head
            // regardless of whether it was already resident or newly copied.
            for (size_t ri = top_n; ri > 0; --ri) {
                const size_t ci = ri - 1;
                const int32_t ji = cand_job[ci];
                if (ji >= 0) {
                    auto & job = jobs[(size_t) ji];
                    finish_managed(st, job.managed.request, job.ctx, true);
                } else if (was_warmed || allow_evict) {
                    const int32_t e = cands[ci].expert;
                    if (st.manager->resident_slot(e) >= 0) {
                        st.manager->touch(e);
                    }
                }
            }
        }
    } else {
        size_t job_idx = 0;
        for (size_t ri = top_n; ri > 0; --ri) {
            const size_t ci = ri - 1;
            const int32_t ji = cand_job[ci];
            if (ji < 0) {
                if (st.manager && (was_warmed || allow_evict)) {
                    const int32_t e = cands[ci].expert;
                    if (st.manager->resident_slot(e) >= 0) {
                        st.manager->touch(e);
                    }
                }
                continue;
            }
            auto & job = jobs[(size_t) ji];
            try {
            for (const auto & family : families) {
                std::memcpy(dst_ptr_for(family, job.dst_slot),
                            (uint8_t *) family.src->tensor->data + (size_t) job.src_slot * family.bytes,
                            family.bytes);
                copied += family.bytes;
            }
            if (verify) {
                if (env.htp_packed_dir.empty() || !st.dec_pack_ok || st.dec_pack_path.empty() ||
                    st.dec_pack_order.empty() || st.dec_pack_order.size() > 8 ||
                    st.dec_pack_order.size() != families.size()) {
                    throw std::runtime_error("prefill warm verification requires offline tiled experts");
                }
                struct iovec iov[8];
                size_t stride = 0;
                for (size_t i = 0; i < st.dec_pack_order.size(); ++i) {
                    const auto & dst = st.dec_bindings.at(st.dec_pack_order[i]);
                    const auto family = std::find_if(families.begin(), families.end(),
                        [&](const family_copy & f) { return f.dst == &dst; });
                    if (family == families.end()) throw std::runtime_error("prefill warm verification family missing");
                    iov[i] = { dst_ptr_for(*family, job.dst_slot), family->bytes };
                    stride += family->bytes;
                }
                const size_t slash = st.dec_pack_path.find_last_of("/");
                const std::string path = env.htp_packed_dir + "/" +
                    st.dec_pack_path.substr(slash == std::string::npos ? 0 : slash + 1);
                if (!verify_slot_bytes(path, (size_t) st.expert_to_pos.at((size_t) job.expert) * stride,
                                       iov, (int) st.dec_pack_order.size())) {
                    throw std::runtime_error("prefill warm destination verification failed");
                }
                verified += stride;
            }
            if (st.manager) finish_managed(st, job.managed.request, job.ctx, true);
            ++job_idx;
            if (warm_pace_us > 0 && !verify && n_rows >= 256 && (job_idx & 3u) == 0 && job_idx < n_jobs) {
                std::this_thread::sleep_for(std::chrono::microseconds(warm_pace_us));
            }
            } catch (...) {
                if (verify) moe_log("prefill-warm-verify: layer=%d copied=%zu verified=%zu bad=%zu",
                        layer, copied, verified, copied - verified);
                if (st.manager && job.managed.owner) finish_managed(st, job.managed.request, job.ctx, false, std::current_exception());
                throw;
            }
        }
    }
    if (!jobs.empty() || (!st.manager && !placed.empty())) {
        mark_stage2_table_dirty(st);
    }
    if (!st.dec_overlaps_prefill) {
        if (!st.manager && !placed.empty()) {
            std::vector<uint8_t> written_slots(st.slot_to_expert.size(), 0);
            std::vector<uint8_t> written_experts((size_t) std::max<int32_t>(1, n_expert), 0);
            for (const auto & p : placed) {
                if (p.slot >= 0 && (size_t) p.slot < written_slots.size()) {
                    written_slots[(size_t) p.slot] = 1;
                }
                if (p.expert >= 0 && p.expert < n_expert) {
                    written_experts[(size_t) p.expert] = 1;
                }
            }
            prewarm_placed.erase(std::remove_if(prewarm_placed.begin(), prewarm_placed.end(),
                [&](const prewarm_place & p) {
                    if (p.layer != layer) return false;
                    if (p.slot >= 0 && (size_t) p.slot < written_slots.size() && written_slots[(size_t) p.slot]) return true;
                    if (p.expert >= 0 && p.expert < n_expert && written_experts[(size_t) p.expert]) return true;
                    return false;
                }), prewarm_placed.end());
            prewarm_placed.insert(prewarm_placed.end(), placed.begin(), placed.end());
        } else {
            prewarm_placed.erase(std::remove_if(prewarm_placed.begin(), prewarm_placed.end(),
                [&](const prewarm_place & p) { return p.layer == layer; }), prewarm_placed.end());
            prewarm_placed.insert(prewarm_placed.end(), placed.begin(), placed.end());
        }
        prewarm_ready = !prewarm_placed.empty();
    }
    moe_log("prefill-warm: layer=%d rows=%d rank_first=%d nth=%d experts=%zu copied=%.1fMiB wall=%.3fms",
            layer, rows, (int) rank_first, n_th, placed.size(), mib_of(copied), ms_of(now_ns() - start));
    if (verify) moe_log("prefill-warm-verify: layer=%d copied=%zu verified=%zu bad=%zu",
            layer, copied, verified, copied - verified);
}



/// ── 缓存预热（LLAMA_MOE_PREWARM）───────────────────────────────────
///
/// 每轮生成开始时各层窗口都是空的（进窗口模式时整表清空 / park 后又清）。
/// 预热把一张**静态表**（每层若干专家 id）读进各层 decode 窗口，让第一步不再是
/// 「全 miss」。
///
/// 关键：decode 窗口与 prefill 段**物理分离**（见 qwen35moe.cpp 的 base 布局），
/// 所以只要在 prefill 之前把数据读进去，prefill 不会覆盖它，阶段切换时只需
/// **重新发布映射**（`publish_prewarm_placed`，纯整数操作），不必重读盘。
/// 这就是 App 侧「mmproj 卸载后、prefill 之前」调用 `prewarm_experts()` 的意义：
/// 那笔读完全离开首 token 的关键路径。
///
/// 三段式（与 install_prefetch_into_window 同构，但批量做）：
///   1. 认领：逐层持锁，给每个专家在**缓存区**找空位 / 淘汰最老的；
///   2. 读盘：不持任何层锁，用 io_threads 个线程并行读；
///   3. 发布：逐层持锁，并记下落位（层,专家,slot）供阶段切换重挂。
///
/// `cur_layer` 的锁**已被调用方（process）持有**时传该层号；从公开 API 调用
/// （此时不持任何层锁）传 -1。`std::mutex` 不可重入，再锁会自死锁。
void llama_moe_slot_runtime::impl::prewarm_managed(int cur_layer) {
    if (!prewarm_enabled) return;
    struct item { int32_t layer; llama_moe::slot_manager::ticket request; std::exception_ptr error; };
    size_t count = 0;
    for (const auto & ids : prewarm_table) count += ids.size();
    std::vector<item> pending; pending.reserve(count);
    const uint64_t epoch = graph_epoch;
    for (size_t layer = 0; layer < layers.size() && layer < prewarm_table.size(); ++layer) {
        auto & st = layers[layer]; if (!st.manager) continue;
        auto claim = [&]() {
            for (int32_t expert : prewarm_table[layer]) {
                const auto r = st.manager->acquire(expert, {epoch, 0}, llama_moe::slot_manager::origin::prewarm, true);
                if (!r.owner) continue;
                trace_managed_claim(st, r, {0, epoch, (int32_t) layer, 0, "prewarm", 0, "window"});
                pending.push_back({(int32_t) layer, r.request, {}});
            }
        };
        if ((int) layer == cur_layer) claim();
        else { std::lock_guard<std::mutex> lock(st.mutex); claim(); }
    }
    std::atomic<size_t> next{0};
    auto read = [&]() {
        for (;;) {
            const size_t i = next.fetch_add(1, std::memory_order_relaxed); if (i >= pending.size()) return;
            auto & item = pending[i]; auto & st = layers[(size_t) item.layer];
            const auto context = handoff_request({0, epoch, item.layer, 0, "prewarm", 0, "window"}, item.request);
            moe_handoff_scope scope(handoff_trace.enabled() ? &handoff_trace : nullptr, context, item.request.expert, item.request.slot);
            handoff_trace.emit("IO_OWNER", context, item.request.expert, item.request.slot, (int32_t) llama_moe::slot_manager::origin::prewarm);
            try { ++manager_reads; ++manager_prewarm_reads; read_expert_directv(st, item.request.expert, item.request.slot, true); }
            catch (...) { item.error = std::current_exception(); }
        }
    };
    const int threads = std::max(1, std::min(env.io_threads, (int) pending.size()));
    if (threads == 1) read();
    else {
        bool pooled = false;
        try { pooled = io_pool.run(threads, read); }
        catch (...) { /* Submission did not start; retain synchronous fallback. */ }
        if (!pooled) {
        std::vector<std::thread> helpers;
        try { helpers.reserve((size_t) threads); for (int i = 0; i < threads; ++i) helpers.emplace_back(read); }
        catch (...) { read(); }
        for (auto & helper : helpers) helper.join();
        }
    }
    size_t completed = 0;
    for (auto & item : pending) {
        auto & st = layers[(size_t) item.layer];
        auto finish = [&]() {
            const auto context = handoff_request({0, epoch, item.layer, 0, "prewarm", 0, "window"}, item.request);
            if (finish_managed(st, item.request, context, !item.error, item.error) && !item.error) {
                ++completed;
                mark_stage2_table_dirty(st);
            }
        };
        if (item.layer == cur_layer) finish(); else { std::lock_guard<std::mutex> lock(st.mutex); finish(); }
    }
    prewarm_ready = true;
    moe_log("managed-prewarm: requested=%zu own=%zu completed=%zu", count, pending.size(), completed);
}



void llama_moe_slot_runtime::impl::prewarm_fill_empty_slots(int cur_layer) {
    if (!env.prewarm_fill_empty || decode_window <= 0) {
        return;
    }
    if (full_resident_identity_active.load(std::memory_order_acquire)) {
        return;
    }
    if (chunk_paging && chunk_paging_alloc_blocked) {
        moe_log("prewarm-fill: skipped (chunk_paging_alloc_blocked=1)");
        return;
    }
    {
        const long avail_kb = pressure_read_avail_kb();
        if (avail_kb >= 0 && chunk_paging_watermarks.shrink_low_kb > 0 &&
            avail_kb < chunk_paging_watermarks.shrink_low_kb) {
            moe_log("prewarm-fill: skipped due to low MemAvailable=%ld KiB < %lld KiB",
                    avail_kb, (long long) chunk_paging_watermarks.shrink_low_kb);
            return;
        }
    }

    const int64_t t0 = now_ns();
    const uint64_t epoch = graph_epoch;
    const bool managed_mode = managers_active();

    struct fill_job {
        int32_t                            layer = -1;
        int32_t                            expert = -1;
        int32_t                            slot = -1;
        int32_t                            priority_rank = 0; // 0 = hottest, higher = colder
        llama_moe::prewarm_fill_source     source = llama_moe::prewarm_fill_source::none;
        llama_moe::slot_manager::ticket    request{};
        std::exception_ptr                 error;
    };

    // Pre-reserve jobs and read_order before claiming any slots so OOM cannot
    // leave phase::loading tickets or kSlotPending entries orphaned.
    size_t max_possible_jobs = 0;
    for (const auto & st : layers) {
        if (!st.enabled || st.slab_released || st.dec_bindings.empty()) {
            continue;
        }
        const int32_t w_il = st.window_width > 0 ? st.window_width : (decode_window + prefetch_slots);
        if (w_il > 0 && n_expert > 0) {
            max_possible_jobs += (size_t) std::min<int32_t>(w_il, n_expert);
        }
    }
    std::vector<fill_job> jobs;
    jobs.reserve(max_possible_jobs);
    std::vector<size_t> read_order;
    read_order.reserve(max_possible_jobs);
    std::vector<std::vector<size_t>> layer_job_indices(layers.size());
    size_t total_empty_slots = 0;
    std::vector<uint8_t> already_resident((size_t) std::max<int32_t>(1, n_expert), 0);
    const std::vector<int32_t> empty_ids;

    for (size_t il = 0; il < layers.size(); ++il) {
        auto & st = layers[il];
        if (!st.enabled || st.slab_released || st.dec_bindings.empty()) {
            continue;
        }
        if (cur_layer < 0 && st.dec_overlaps_prefill) {
            continue;
        }
        if (st.full_resident_identity_ready.load(std::memory_order_acquire) ||
            st.dsp_fastpath_ready.load(std::memory_order_acquire)) {
            continue;
        }

        auto claim_layer = [&]() {
            const int32_t w_il = st.window_width > 0 ? st.window_width : (decode_window + prefetch_slots);
            const int32_t c_il = std::max<int32_t>(0, w_il - prefetch_slots);
            const bool cache_only = !prefetch_unified;
            const int32_t span_w = cache_only ? c_il : w_il;
            if (span_w <= 0) {
                return;
            }

            std::fill(already_resident.begin(), already_resident.end(), 0);
            int32_t empty_backed = 0;
            if (st.manager) {
                const int32_t hi = std::min<int32_t>(span_w, st.window_width);
                for (int32_t s = 0; s < hi; ++s) {
                    if (!st.manager->is_backed(s) || !st.window_slot_backed(s)) {
                        continue;
                    }
                    const auto obs = st.manager->slot_owner(s);
                    if (!obs.request) {
                        ++empty_backed;
                    }
                }
                for (int32_t e = 0; e < n_expert; ++e) {
                    const auto st_e = st.manager->lookup(e).state;
                    if (st_e == llama_moe::slot_manager::phase::resident ||
                        st_e == llama_moe::slot_manager::phase::loading ||
                        st_e == llama_moe::slot_manager::phase::queued) {
                        already_resident[(size_t) e] = 1;
                    }
                }
            } else {
                const int32_t lo = st.window_start;
                const int32_t hi = std::min<int32_t>(st.window_start + span_w, (int32_t) st.slot_to_expert.size());
                for (int32_t s = lo; s < hi; ++s) {
                    if (st.window_slot_backed(s) && st.slot_to_expert[(size_t) s] == kSlotFree) {
                        ++empty_backed;
                    }
                }
                for (int32_t e = 0; e < n_expert; ++e) {
                    if ((size_t) e < st.expert_to_slot.size() && st.expert_to_slot[(size_t) e] >= 0) {
                        already_resident[(size_t) e] = 1;
                    }
                }
            }
            if (empty_backed <= 0) {
                return;
            }
            total_empty_slots += (size_t) empty_backed;

            const auto & static_ids = il < prewarm_table.size() ? prewarm_table[il] : empty_ids;
            const auto & history_ids = il < hot_cache_loaded.size() ? hot_cache_loaded[il] : empty_ids;
            const auto plan = llama_moe::build_layer_prewarm_fill_plan(
                    n_expert, empty_backed, static_ids, history_ids, already_resident, /*fill_empty=*/true);
            if (plan.items.empty()) {
                return;
            }

            const int32_t lo = st.window_start;
            const int32_t hi = std::min<int32_t>(st.window_start + span_w, (int32_t) st.slot_to_expert.size());
            layer_job_indices[il].reserve(plan.items.size());
            int32_t rank = 0;
            for (const auto & item : plan.items) {
                if (st.manager) {
                    const auto r = st.manager->acquire_free_no_evict(
                            item.expert, {epoch, 0}, llama_moe::slot_manager::origin::prewarm, cache_only);
                    if (!r.owner) {
                        if (r.action == llama_moe::slot_manager::outcome::capacity) {
                            break;
                        }
                        continue;
                    }
                    trace_managed_claim(st, r, {0, epoch, (int32_t) il, 0, "prewarm", 0, "window"});
                    const size_t idx = jobs.size();
                    jobs.push_back({ (int32_t) il, item.expert, r.request.slot, rank++, item.source, r.request, {} });
                    layer_job_indices[il].push_back(idx);
                } else {
                    const int32_t slot = st.first_free_slot(lo, hi, /*window_mode=*/true, item.expert);
                    if (slot < 0) {
                        break;
                    }
                    clear_legacy_pf_fresh(st, slot, false);
                    st.slot_to_expert[(size_t) slot] = kSlotPending;
                    const size_t idx = jobs.size();
                    jobs.push_back({ (int32_t) il, item.expert, slot, rank++, item.source, {}, {} });
                    layer_job_indices[il].push_back(idx);
                }
            }
        };

        if ((int) il == cur_layer) {
            claim_layer();
        } else {
            std::lock_guard<std::mutex> lk(st.mutex);
            claim_layer();
        }
    }

    if (jobs.empty()) {
        return;
    }

    // Sort I/O read order by (layer, file_pos) to maximize sequential UFS 4.0 throughput
    // while keeping per-layer priority_rank intact for reverse-order LRU publishing.
    read_order.clear();
    for (size_t i = 0; i < jobs.size(); ++i) {
        read_order.push_back(i);
    }
    std::sort(read_order.begin(), read_order.end(), [&](size_t a, size_t b) {
        const auto & ja = jobs[a];
        const auto & jb = jobs[b];
        if (ja.layer != jb.layer) {
            return ja.layer < jb.layer;
        }
        const auto & st = layers[(size_t) ja.layer];
        const int32_t pa = (size_t) ja.expert < st.expert_to_pos.size() ? st.expert_to_pos[(size_t) ja.expert] : ja.expert;
        const int32_t pb = (size_t) jb.expert < st.expert_to_pos.size() ? st.expert_to_pos[(size_t) jb.expert] : jb.expert;
        return pa < pb;
    });

    std::atomic<size_t> next{0};
    std::atomic<size_t> total_bytes_read{0};
    auto read_worker = [&]() {
        try {
            for (;;) {
                const size_t ord = next.fetch_add(1, std::memory_order_relaxed);
                if (ord >= read_order.size()) {
                    return;
                }
                auto & job = jobs[read_order[ord]];
                auto & st = layers[(size_t) job.layer];
                try {
                    if (st.manager) {
                        const auto context = handoff_request({0, epoch, job.layer, 0, "prewarm", 0, "window"}, job.request);
                        moe_handoff_scope scope(handoff_trace.enabled() ? &handoff_trace : nullptr, context, job.request.expert, job.request.slot);
                        handoff_trace.emit("IO_OWNER", context, job.request.expert, job.request.slot, (int32_t) llama_moe::slot_manager::origin::prewarm);
                        ++manager_reads;
                        ++manager_prewarm_reads;
                        read_expert_directv(st, job.expert, job.slot, /*window_mode=*/true);
                    } else {
                        read_expert_directv(st, job.expert, job.slot, /*window_mode=*/true);
                    }
                    total_bytes_read.fetch_add(layer_expert_bytes(st), std::memory_order_relaxed);
                } catch (...) {
                    job.error = std::current_exception();
                }
            }
        } catch (...) {
            // Rule 6u: never allow exceptions to escape io_pool.run() workers.
        }
    };

    const int n_threads = std::max(1, std::min(env.io_threads, (int) jobs.size()));
    if (n_threads == 1) {
        read_worker();
    } else {
        bool pooled = false;
        try {
            pooled = io_pool.run(n_threads, read_worker);
        } catch (...) {
            pooled = false;
        }
        if (!pooled) {
            std::vector<std::thread> helpers;
            try {
                helpers.reserve((size_t) n_threads);
                for (int t = 0; t < n_threads; ++t) {
                    helpers.emplace_back(read_worker);
                }
            } catch (...) {
                read_worker();
            }
            for (auto & h : helpers) {
                if (h.joinable()) {
                    h.join();
                }
            }
        }
    }

    // Publish in REVERSE priority_rank order per layer (coldest sequential fill first ->
    // hottest static/history last) so hottest experts land at the MRU head and sequential
    // fillers sit at the LRU tail ready for immediate eviction when uncached experts arrive.
    size_t n_filled = 0;
    size_t n_layers_filled = 0;
    size_t n_from_static = 0;
    size_t n_from_history = 0;
    size_t n_from_seq = 0;
    std::vector<prewarm_place> new_placed;
    if (!managed_mode && cur_layer < 0) {
        new_placed.reserve(jobs.size());
    }

    for (size_t il = 0; il < layers.size(); ++il) {
        const auto & idxs = layer_job_indices[il];
        if (idxs.empty()) {
            continue;
        }
        auto & st = layers[il];
        size_t layer_ok = 0;
        size_t layer_hot_ok = 0;
        auto publish_layer = [&]() {
            for (size_t ri = idxs.size(); ri > 0; --ri) {
                auto & job = jobs[idxs[ri - 1]];
                bool ok = false;
                if (st.manager) {
                    const auto context = handoff_request({0, epoch, job.layer, 0, "prewarm", 0, "window"}, job.request);
                    ok = finish_managed(st, job.request, context, !job.error, job.error) && !job.error;
                    if (ok) {
                        mark_stage2_table_dirty(st);
                    }
                } else {
                    if (!job.error) {
                        ok = publish_slot_in_window(st, job.expert, job.slot, /*mark_pf_fresh=*/false);
                        if (ok && cur_layer < 0) {
                            new_placed.push_back({ (int32_t) il, job.expert, job.slot });
                        }
                    } else if (job.slot >= 0 && (size_t) job.slot < st.slot_to_expert.size() &&
                               st.slot_to_expert[(size_t) job.slot] == kSlotPending) {
                        clear_legacy_pf_fresh(st, job.slot, false);
                        st.slot_to_expert[(size_t) job.slot] = kSlotFree;
                    }
                }
                if (ok) {
                    ++layer_ok;
                    ++n_filled;
                    if (job.source == llama_moe::prewarm_fill_source::static_table) {
                        ++n_from_static;
                        ++layer_hot_ok;
                    } else if (job.source == llama_moe::prewarm_fill_source::history) {
                        ++n_from_history;
                        ++layer_hot_ok;
                    } else if (job.source == llama_moe::prewarm_fill_source::sequential) {
                        ++n_from_seq;
                    }
                }
            }
            // Only mark dec_warmed_once when static/history hot experts were installed;
            // pure cold sequential placeholders remain eligible for free RAM->RAM
            // prompt warming during the very first prefill while keeping remaining slots full.
            if (layer_hot_ok > 0) {
                st.dec_warmed_once.store(true, std::memory_order_release);
            }
        };

        if ((int) il == cur_layer) {
            publish_layer();
        } else {
            std::lock_guard<std::mutex> lk(st.mutex);
            publish_layer();
        }
        if (layer_ok > 0) {
            ++n_layers_filled;
        }
    }

    if (cur_layer < 0 && n_filled > 0) {
        if (!managed_mode && !new_placed.empty()) {
            prewarm_placed.insert(prewarm_placed.end(), new_placed.begin(), new_placed.end());
        }
        prewarm_ready = true;
    }

    const double elapsed_ms = ms_of(now_ns() - t0);
    const double mb = (double) total_bytes_read.load(std::memory_order_relaxed) / (1024.0 * 1024.0);
    const double mb_s = elapsed_ms > 0.0 ? mb / (elapsed_ms / 1000.0) : 0.0;
    fprintf(stderr, "[moe-prewarm] filled %zu/%zu slots across %zu layers "
                    "(from_static=%zu, from_history=%zu, from_seq=%zu) in %.1f ms (%.1f MB/s)\n",
            n_filled, total_empty_slots, n_layers_filled,
            n_from_static, n_from_history, n_from_seq,
            elapsed_ms, mb_s);
    fflush(stderr);
    LLAMA_LOG_INFO("[moe-prewarm] filled %zu/%zu slots across %zu layers "
                   "(from_static=%zu, from_history=%zu, from_seq=%zu) in %.1f ms (%.1f MB/s)\n",
                   n_filled, total_empty_slots, n_layers_filled,
                   n_from_static, n_from_history, n_from_seq,
                   elapsed_ms, mb_s);
}



void llama_moe_slot_runtime::impl::prewarm_windows(int cur_layer) {
    if (env.prewarm_fill_empty) {
        prewarm_fill_empty_slots(cur_layer);
        return;
    }
    if (managers_active()) { prewarm_managed(cur_layer); return; }
    if (!prewarm_enabled || decode_window <= 0) {
        return;
    }
    const int64_t t0 = now_ns();
    struct flat { int layer; int32_t expert; int32_t slot; };

    std::vector<std::vector<std::pair<int32_t, int32_t>>> tasks(layers.size());
    size_t n_req = 0;
    for (size_t il = 0; il < layers.size(); ++il) {
        if (il >= prewarm_table.size() || prewarm_table[il].empty()) {
            continue;
        }
        auto & st = layers[il];
        // PR: 已被整组释放的层（slab 实验）不再预热，否则会往已回收的窗口里写。
        if (!st.enabled || st.slab_released) {
            continue;
        }
        n_req += prewarm_table[il].size();
        auto claim_all = [&]() {
            for (int32_t e : prewarm_table[il]) {
                const int32_t s = claim_slot_in_window(st, e, /*cache_only=*/true);
                if (s >= 0) {
                    tasks[il].push_back({ e, s });
                }
            }
        };
        if ((int) il == cur_layer) {
            claim_all();
        } else {
            std::lock_guard<std::mutex> lk(st.mutex);
            claim_all();
        }
    }

    std::vector<flat> q;
    for (size_t il = 0; il < tasks.size(); ++il) {
        for (const auto & t : tasks[il]) {
            q.push_back({ (int) il, t.first, t.second });
        }
    }
    const int n = (int) q.size();
    const int n_th = std::max(1, std::min(env.io_threads, n));
    std::atomic<int> next{0};
    std::atomic<int> n_read{0};
    std::atomic<int64_t> n_bytes{0};
    auto read_one = [&]() {
        for (;;) {
            const int i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= n) {
                break;
            }
            auto & st = layers[(size_t) q[i].layer];
            try {
                read_expert_directv(st, q[i].expert, q[i].slot, true);
                n_read.fetch_add(1, std::memory_order_relaxed);
                n_bytes.fetch_add((int64_t) st.pack_bytes, std::memory_order_relaxed);
            } catch (...) {
                q[i].slot = -1;
            }
        }
    };
    if (n > 0) {
        if (n_th == 1) {
            read_one();
        } else {
            std::vector<std::thread> th;
            th.reserve((size_t) n_th);
            for (int t = 0; t < n_th; ++t) {
                th.emplace_back(read_one);
            }
            for (auto & h : th) {
                h.join();
            }
        }
    }

    size_t n_pub = 0;
    std::vector<prewarm_place> placed;
    placed.reserve((size_t) n);
    for (size_t il = 0; il < tasks.size(); ++il) {
        if (tasks[il].empty()) {
            continue;
        }
        auto & st = layers[il];
        auto pub_all = [&]() {
            for (const auto & t : tasks[il]) {
                if (t.second >= 0 && publish_slot_in_window(st, t.first, t.second, /*mark_pf_fresh=*/false)) {
                    placed.push_back({ (int32_t) il, t.first, t.second });
                    n_pub++;
                }
            }
        };
        if ((int) il == cur_layer) {
            pub_all();
        } else {
            std::lock_guard<std::mutex> lk(st.mutex);
            pub_all();
        }
    }
    // 记下落位：阶段切换（prefill → decode）时用它们「重新发布」映射，不必重读盘。
    prewarm_placed = std::move(placed);
    prewarm_ready = !prewarm_placed.empty();

    moe_log("prewarm: 表 %zu 专家 -> 认领 %d / 读入 %d / 发布 %zu，%.1f MiB，wall=%.1f ms "
            "(%d 线程，缓存区)",
            n_req, n, (int) n_read.load(), n_pub,
            (double) n_bytes.load() / (1024.0 * 1024.0), ms_of(now_ns() - t0), n_th);
}



/// 阶段切换（prefill → decode）时用预热落位记录**重新发布**映射。
///
/// 数据本身还在（decode 段与 prefill 段物理分离），只是切换时映射表被清了 ——
/// 所以这里纯整数操作、不读盘。`cur_layer` 的锁已由调用方持有（同 prewarm_windows）。
void llama_moe_slot_runtime::impl::publish_prewarm_placed(int cur_layer) {
    if (managers_active()) return; // trusted physical Residents already belong to the authority
    for (const auto & p : prewarm_placed) {
        if (p.layer < 0 || p.layer >= (int) layers.size()) {
            continue;
        }
        auto & st = layers[(size_t) p.layer];
        if (!st.enabled) {
            continue;
        }
        if (p.expert < 0 || p.expert >= n_expert ||
            p.slot < 0 || p.slot >= (int32_t) st.slot_to_expert.size()) {
            continue;
        }
        auto do_pub = [&]() {
            if (st.shared_binding_base) {
                const int32_t group = p.slot / st.k8_group_width;
                const auto * physical = st.shared_chunks.at((size_t) group);
                if (!physical || physical->owners[(size_t) (p.slot % st.k8_group_width)].load() !=
                                 st.shared_binding_base + group) return;
            }
            // 刚清过映射（全部 kSlotFree），这里直接登记。
            // 若该 slot/专家已被占用（理论上不会），跳过以免制造冲突。
            if (st.slot_to_expert[(size_t) p.slot] == kSlotFree &&
                st.expert_to_slot[(size_t) p.expert] < 0) {
                st.slot_to_expert[(size_t) p.slot] = p.expert;
                st.expert_to_slot[(size_t) p.expert] = p.slot;
                st.slot_age[(size_t) p.slot] = st.touch_age();
                mark_stage2_table_dirty(st);
            }
        };
        if ((int) p.layer == cur_layer) {
            do_pub();
        } else {
            std::lock_guard<std::mutex> lk(st.mutex);
            do_pub();
        }
    }
}



/// 公开入口（`llama_moe_prewarm_experts`）：把静态表读进各层 decode 窗口并登记映射。
/// 在 prefill 之前、空闲期调用（App：mmproj 卸载后）。调用期间不得有 decode 在飞。
void llama_moe_slot_runtime::impl::prewarm_experts() {
    if (full_resident_identity_active.load(std::memory_order_acquire)) {
        return;
    }
    // Prefill will overwrite the overlapped storage. Static warming, if
    // requested, is deferred until window entry after prefill has completed.
    if (model.moe_phase_reuse()) return;
    if (!prewarm_enabled) {
        return;
    }
    // Under progressive cold boot, defer heavy synchronous static prewarm
    // until deferred chunks finish expanding so cold-start stays <1s.
    if (progressive_boot.pending()) {
        moe_log("prewarm: deferred until progressive boot expansion completes (%zu chunks pending)",
                progressive_boot.remaining());
        return;
    }
    if (managers_active()) lookahead.drain();
    drain_prefill_workers(true);
    prewarm_windows(-1);   // -1 = 不持任何层锁，全部自取
}



llama_moe::prefill_dec_ram_hit_context llama_moe_slot_runtime::impl::make_prefill_dec_ram_hit_ctx(
        const layer_state & st, bool window_mode) const {
    llama_moe::prefill_dec_ram_hit_context ctx;
    ctx.enabled              = st.enabled;
    ctx.window_mode          = window_mode;
    ctx.dec_overlaps_prefill = st.dec_overlaps_prefill;
    ctx.hybrid_prefill_reuse = st.prefill_hybrid_reuse && !pf_shared_routes_active;
    ctx.slab_released        = st.slab_released;
    ctx.has_dec_bindings     = !st.dec_bindings.empty();
    ctx.bindings_match       = st.bindings.size() == st.dec_bindings.size();
    ctx.shared_binding_base  = st.shared_binding_base != 0;
    ctx.has_k8_split         = has_k8_split();
    ctx.feature_enabled      = prefill_dec_ram_hit_enabled();
    ctx.manager              = st.manager.get();
    return ctx;
}



bool llama_moe_slot_runtime::impl::prefill_dec_ram_hit_eligible(const layer_state & st, bool window_mode) const {
    return llama_moe::prefill_dec_ram_hit_eligible(make_prefill_dec_ram_hit_ctx(st, window_mode));
}



bool llama_moe_slot_runtime::impl::prefill_pf_active() const {
    if (!shared_bank || model.moe_prefill_banks() < 2 || n_slots != n_expert) {
        return false;
    }
    return env.prefill_prefetch;
}



bool llama_moe_slot_runtime::impl::prefill_split_active() const {
    if (!prefill_pf_active() || n_expert > 512) {
        return false;
    }
    return env.prefill_split;
}


void llama_moe_slot_runtime::impl::prewarm_init() {
    int total = 0;
    if (!env.prewarm_path.empty()) {
        const char * path = env.prewarm_path.c_str();
        FILE * fp = std::fopen(path, "r");
        if (!fp) {
            moe_log("prewarm: 打不开表文件 %s", path);
        } else {
            prewarm_table.assign(layers.size(), {});
            char buf[16384];
            int li = 0;
            while (li < (int) layers.size() && std::fgets(buf, sizeof(buf), fp)) {
                const char * p = buf;
                while (*p == ' ' || *p == '\t') {
                    ++p;
                }
                if (*p == '#' || *p == '\n' || *p == '\r' || *p == '\0') {
                    continue;   // 注释 / 空行不占层号
                }
                std::vector<int32_t> ids;
                while (*p) {
                    while (*p == ' ' || *p == '\t' || *p == ',') {
                        ++p;
                    }
                    if (!*p || *p == '\n' || *p == '\r' || *p == '#') {
                        break;
                    }
                    char * end = nullptr;
                    const long v = std::strtol(p, &end, 10);
                    if (end == p) {
                        ++p;
                        continue;
                    }
                    if (v >= 0 && v < n_expert) {
                        ids.push_back((int32_t) v);
                    }
                    p = end;
                }
                prewarm_table[(size_t) li] = std::move(ids);
                total += (int) prewarm_table[(size_t) li].size();
                li++;
            }
            std::fclose(fp);
            moe_log("prewarm: 表 %s -> %d 层 / %d 个专家, decode_window=%d",
                    path, li, total, (int) decode_window);
        }
    }

    // Load optional persisted per-layer hot-expert history (never throws/crashes
    // on missing, truncated, malformed, or dimension-mismatched files).
    hot_cache_loaded.clear();
    hot_cache_active = false;
    if (!env.hot_cache_path.empty() && !llama_moe::is_hot_cache_disabled_token(env.hot_cache_path)) {
        hot_cache_active = true;
        for (auto & st : layers) {
            if (st.enabled) {
                st.hot_expert_hits.assign((size_t) std::max<int32_t>(0, n_expert), 0);
            }
        }
        std::string load_err;
        if (llama_moe::load_hot_cache_file(
                env.hot_cache_path, (int32_t) layers.size(), n_expert, hot_cache_loaded, load_err)) {
            size_t n_nonempty = 0;
            size_t n_ids = 0;
            for (const auto & ids : hot_cache_loaded) {
                if (!ids.empty()) {
                    ++n_nonempty;
                    n_ids += ids.size();
                }
            }
            moe_log("hot-cache: loaded %zu/%zu layers (%zu experts) from %s",
                    n_nonempty, layers.size(), n_ids, env.hot_cache_path.c_str());
        } else {
            hot_cache_loaded.clear();
            moe_log("hot-cache: starting fresh (%s: %s)",
                    env.hot_cache_path.c_str(), load_err.c_str());
        }
    }

    prewarm_enabled = (total > 0 || env.prewarm_fill_empty) && decode_window > 0;
    if ((total > 0 || env.prewarm_fill_empty) && decode_window <= 0) {
        moe_log("prewarm: 窗口未开（LLAMA_MOE_DECODE_WINDOW=0），预热不会生效");
    }
    // 持久 pin：仅针对显式静态 LLAMA_MOE_PREWARM 表（`LLAMA_MOE_PREWARM_PIN=0` 可关）。
    // LLAMA_MOE_PREWARM_FILL_EMPTY 填充的 history/sequential 槽位始终保持 PIN=0，
    // 保证跨领域/语言切换时可被正常 LRU/LRFU 淘汰。
    if (total > 0 && decode_window > 0) {
        const bool pin = env.prewarm_pin;
        int n_pin_layers = 0, n_pin_total = 0;
        for (size_t il = 0; il < prewarm_table.size() && il < layers.size(); ++il) {
            auto & st = layers[il];
            std::fill(st.pinned_experts.begin(), st.pinned_experts.end(), 0);
            if (!pin) {
                continue;
            }
            int n_pin = 0;
            for (int32_t e : prewarm_table[il]) {
                if (e >= 0 && e < (int32_t) st.pinned_experts.size() && !st.pinned_experts[(size_t) e]) {
                    st.pinned_experts[(size_t) e] = 1;
                    ++n_pin;
                }
            }
            const int32_t cap = st.window_width > 0 ? st.window_width - prefetch_slots : 0;
            if (cap > 0 && n_pin > cap) {
                moe_log("prewarm: layer %zu 的 pin %d 超过容量 %d，本层不 pin", il, n_pin, (int) cap);
                std::fill(st.pinned_experts.begin(), st.pinned_experts.end(), 0);
                n_pin = 0;
            }
            if (n_pin > 0) {
                ++n_pin_layers;
                n_pin_total += n_pin;
            }
        }
        moe_log("prewarm: pin %s（%d 层 / %d 个专家常驻，LRU 不淘汰）",
                pin ? "on" : "off", n_pin_layers, n_pin_total);
    }
}



void llama_moe_slot_runtime::impl::record_hot_expert_hits_locked(
        layer_state & st, const int32_t * ids, size_t count, uint32_t weight) {
    if (!hot_cache_active || !ids || count == 0 || weight == 0 || st.hot_expert_hits.empty()) {
        return;
    }
    const size_t n = st.hot_expert_hits.size();
    for (size_t i = 0; i < count; ++i) {
        const int32_t e = ids[i];
        if (e >= 0 && (size_t) e < n) {
            uint32_t & c = st.hot_expert_hits[(size_t) e];
            c = (UINT32_MAX - c < weight) ? UINT32_MAX : (c + weight);
        }
    }
}



bool llama_moe_slot_runtime::impl::maybe_save_hot_cache(bool force) noexcept {
    try {
        if (!hot_cache_active || env.hot_cache_path.empty()) {
            return false;
        }
        const uint64_t toks = hot_cache_tokens.load(std::memory_order_relaxed);
        if (toks < llama_moe::kHotCacheMinTokens) {
            return false;
        }
        const int64_t now = now_ns();
        std::lock_guard<std::mutex> save_lk(hot_cache_save_mtx);
        if (toks == hot_cache_last_saved_tokens) {
            return false;
        }
        if (!force && hot_cache_last_save_ns > 0 && (now - hot_cache_last_save_ns) < llama_moe::kHotCacheThrottleNs) {
            return false;
        }

        const size_t n_layer = layers.size();
        std::vector<std::vector<int32_t>> merged(n_layer);
        const std::vector<int32_t> empty_prev;
        std::vector<uint32_t> hits_copy;
        for (size_t il = 0; il < n_layer; ++il) {
            auto & st = layers[il];
            if (!st.enabled) {
                continue;
            }
            {
                std::lock_guard<std::mutex> lk(st.mutex);
                hits_copy = st.hot_expert_hits;
            }
            const auto & prev = il < hot_cache_loaded.size() ? hot_cache_loaded[il] : empty_prev;
            merged[il] = llama_moe::blend_hot_expert_order(prev, hits_copy, n_expert);
        }

        size_t saved_bytes = 0;
        std::string save_err;
        if (!llama_moe::save_hot_cache_file(
                env.hot_cache_path, (int32_t) n_layer, n_expert, merged, &saved_bytes, &save_err)) {
            if (!force) {
                // Apply the normal 30s throttle backoff after a failed non-forced save
                // so read-only/unwritable paths do not retry lock+sort+open on every token.
                hot_cache_last_save_ns = now;
            }
            moe_log("hot-cache: save failed for %s (%s)", env.hot_cache_path.c_str(), save_err.c_str());
            return false;
        }
        hot_cache_last_save_ns = now;
        hot_cache_last_saved_tokens = toks;
        moe_log("hot-cache: saved %zu layers (%zu B, tokens=%llu, force=%d) to %s",
                n_layer, saved_bytes, (unsigned long long) toks, force ? 1 : 0, env.hot_cache_path.c_str());
        return true;
    } catch (...) {
        return false;
    }
}



void llama_moe_slot_runtime::impl::sweep_init() {
    if (env.sweep_path.empty()) {
        return;
    }
    const char * path = env.sweep_path.c_str();
    sweep_fp = fopen(path, "w");
    if (!sweep_fp) {
        moe_log("sweep: 无法打开 %s", path);
        return;
    }
    sweep_pred.assign(layers.size(), {});
    fprintf(sweep_fp, "# layer real_experts | predicted_experts(desc)\n");
    moe_log("sweep: 记录到 %s（每 decode 步每层一行）", path);
}



void llama_moe_slot_runtime::impl::sweep_write(int layer, const std::vector<int32_t> & used, const std::vector<int32_t> & pred) {
    if (!sweep_fp) {
        return;
    }
    fprintf(sweep_fp, "L%d E:", layer);
    for (size_t i = 0; i < used.size(); ++i) {
        fprintf(sweep_fp, "%s%d", i ? "," : "", used[i]);
    }
    fprintf(sweep_fp, " P:");
    for (size_t i = 0; i < pred.size(); ++i) {
        fprintf(sweep_fp, "%s%d", i ? "," : "", pred[i]);
    }
    fprintf(sweep_fp, "\n");
}



/// prefill 时记录**最后一个 token** 用的专家（`P<layer> E:...`）。
///
/// 用途：验证「prefill 能否给 decode 留一份初始缓存」。
/// prefill 每层要用 100+ 个专家，装不进按层窗口（c=24），所以 prefill 必须用
/// 整块 bank、逐层清空 —— 结束时 bank 里只剩最后一层的数据。但**最后一个 token
/// 用的 8 个专家是 decode 第一步最可能的邻居**，可以单独留下来当种子。
void llama_moe_slot_runtime::impl::sweep_write_prefill(int layer, const int32_t * ids, int n_ids, int n_tokens) {
    if (!sweep_fp || n_tokens <= 0) {
        return;
    }
    const int32_t * last = ids + (size_t) (n_tokens - 1) * n_ids;
    fprintf(sweep_fp, "P%d E:", layer);
    for (int i = 0; i < n_ids; ++i) {
        fprintf(sweep_fp, "%s%d", i ? "," : "", last[i]);
    }
    fprintf(sweep_fp, "\n");
}

