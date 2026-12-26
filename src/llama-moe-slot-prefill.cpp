// MoE slot runtime: slot_manager & live_union admission, prefill routing,
// install_pending_shared_pf, warm_from_prefill, prefill background workers, and prewarm.

#include "llama-moe-slot-impl.h"
#include "llama-moe-prefill-io.h"
#include "llama-moe-prefill-error.h"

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
        const auto o = st.manager->occupancy_of(requested.data());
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
    for (int32_t k = st.window_start; k < hi; ++k) {
        if (!st.window_slot_backed(k)) { continue; }
        ++v.capacity;
        const int32_t e = st.slot_to_expert[(size_t) k];
        if (e == kSlotPending) { ++v.inflight; continue; }   // 预读 worker 已认领、内容未写完
        if (e == kSlotFree)   { continue; }
        if (e < 0 || e >= n_expert) { continue; }
        if (requested[(size_t) e]) { continue; }             // 本批要用：计入 avail
        if (st.pinned_experts[(size_t) e] || st.protected_experts[(size_t) e]) ++v.hold;
        else ++v.evictable;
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

    if (st.manager && was_warmed && allow_evict && top_n > 0) {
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
                } else if (was_warmed) {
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
                if (st.manager && was_warmed) {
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
        prewarm_placed.erase(std::remove_if(prewarm_placed.begin(), prewarm_placed.end(),
            [&](const prewarm_place & p) { return p.layer == layer; }), prewarm_placed.end());
        prewarm_placed.insert(prewarm_placed.end(), placed.begin(), placed.end());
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



void llama_moe_slot_runtime::impl::prewarm_windows(int cur_layer) {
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



// Zero-copy shared Prefill/Decode install path (Design A+):
//   1. Decode-resident experts -> routed in-place via chunk_routes (0 SSD, 0 memcpy, 0 eviction)
//   2. Missing experts fitting empty Decode cache slots -> read SSD directly into Decode (0 warm memcpy)
//   3. Remaining missing experts -> streamed into reclaimable delta chunks (or static bank if non-stub)
namespace {

// Sync callers already hold state.mutex; async callers (pf_ready_dst != nullptr)
// take it only around short state/manager snapshots and publication.
struct shared_pf_state_lock {
    std::unique_lock<std::mutex> lock;
    shared_pf_state_lock(std::mutex & mutex, bool acquire) : lock(mutex, std::defer_lock) {
        if (acquire) {
            lock.lock();
        }
    }
};

struct pf_delta_needs_main_sync : public std::exception {
    const char * what() const noexcept override {
        return "shared-pf-pool: delta ext_prepare deferred to main thread";
    }
};

template <typename Runtime, typename State, typename BankPfState>
struct shared_pf_installer {
    using timing = typename Runtime::install_timing;
    using pending_install = typename Runtime::pending_install;
    using placement = llama_moe::shared_pf_placement;
    using managed_result = llama_moe::slot_manager::result;
    using handoff_ctx = typename Runtime::moe_handoff_context;

    struct cold_job {
        int32_t expert       = -1;
        int32_t logical_slot = -1;
        int32_t dec_slot     = -1;
        int32_t pos          = -1;
        managed_result managed;
        handoff_ctx ctx{};
        struct iovec iov[4]{};
    };

    struct delta_job {
        int32_t expert       = -1;
        int32_t logical_slot = -1;
        int32_t pos          = -1;
        size_t  n_fam        = 0;
        struct iovec  iov[4]{};
        int32_t       fds[4]{};
        int32_t       offs[4]{};
        ggml_tensor * routes[4]{};
    };

    struct ram_copy_job {
        int32_t       logical_slot = -1;
        size_t        n_fam        = 0;
        const uint8_t * src_ptr[4]{};
        struct iovec  dst_iov[4]{};
        int32_t       fds[4]{};
        int32_t       offs[4]{};
        ggml_tensor * routes[4]{};
    };

    Runtime & rt;
    State & state;
    const size_t il;
    const int bank_id;
    const int32_t dgid;
    BankPfState * const pf_ready_dst;
    const bool async_locking;
    const bool allow_dsp_sync;

    bool allow_cold_fill = false;
    bool legacy_bank_fallback = false;
    int packed_fd = -1;
    size_t expert_bytes = 0;
    size_t n_fam = 0;
    size_t cold_n_fam = 0;
    size_t dm_n_fam = 0;
    std::vector<int32_t> dec_resident;
    std::vector<int32_t> free_dec_slots;
    llama_moe::shared_pf_route_plan plan;
    std::vector<placement> demoted_hits;
    std::vector<placement> fallback_to_delta;
    std::vector<placement> cf_publish_fallback;
    std::vector<cold_job> cold_jobs;
    std::vector<uint8_t> cf_ok;
    std::vector<delta_job> dm_jobs;
    std::vector<ram_copy_job> ram_copy_jobs;
    size_t kept_demoted_hits = 0;
    llama_moe::prefill_io::coalesce_plan io_plan;
    timing total;

    std::atomic<bool>    cf_committed{false};
    std::atomic<size_t>  next_run{0};
    std::atomic<size_t>  runs_remaining{0};
    std::atomic<int64_t> io_start_ns{0};
    std::atomic<int64_t> io_end_ns{0};
    std::atomic<int>     thread_count{0};
    int64_t              thread_ns[64]{};
    int64_t              prep_ns = 0;
    int64_t              commit_ns = 0;
    std::atomic<int64_t> sum_pread_ns{0};
    std::atomic<int64_t> sum_copy_ns{0};
    std::atomic<int64_t> sum_crc_ns{0};
    std::atomic<uint64_t> sum_pread_bytes{0};
    std::mutex           err_mtx;
    std::exception_ptr   err;

    shared_pf_installer(Runtime & runtime, State & st, size_t layer_il,
                        int bank, int32_t group, BankPfState * ready_dst,
                        bool may_sync_dsp = false)
        : rt(runtime), state(st), il(layer_il), bank_id(bank), dgid(group),
          pf_ready_dst(ready_dst), async_locking(ready_dst != nullptr),
          allow_dsp_sync(may_sync_dsp) {}

    ~shared_pf_installer() {
        if (!cold_jobs.empty() && !cf_committed.exchange(true, std::memory_order_acq_rel)) {
            rollback_cold_jobs();
        }
    }

    // 阶段 1：进入本层/本代时失效旧路由并取得 delta 游标。
    bool is_first_wave = false;
    int32_t begin_layer(uint64_t cur_gen) {
        std::lock_guard<std::mutex> dlock(rt.pf_delta_mutex);
        if (dgid < 0 || (size_t) dgid >= rt.pf_delta_groups.size()) {
            throw std::runtime_error(format("shared-pf-pool: missing delta group for layer %zu", il));
        }
        auto & ledger = rt.pf_delta_groups[(size_t) dgid].ledgers[(size_t) bank_id];
        is_first_wave = ledger.begin_layer((int32_t) il, cur_gen);
        if (is_first_wave) {
            for (auto & b : state.bindings) {
                if (b.chunk_routes && b.chunk_routes->data) {
                    llama_moe::reset_pf_route_pairs(
                        (int32_t *) b.chunk_routes->data,
                        (size_t) b.chunk_routes->ne[1],
                        rt.pf_delta_pool_active);
                }
            }
        }
        return ledger.cursor;
    }

    // 阶段 2：快照权威 Decode 常驻/空闲 backed slot。未受管层由既有
    // prefill_dec_ram_hit_eligible() 守卫直接得到全 -1/空，不触碰 Decode slot map。
    int32_t dec_cache_cap    = 0;
    int32_t backed_dec_cache = 0;
    bool    has_pins         = false;
    bool    tail_refresh     = false;
    void snapshot_decode_state() {
        auto dec_reuse_ctx = rt.make_prefill_dec_ram_hit_ctx(state, /*window_mode=*/false);
        dec_reuse_ctx.hybrid_prefill_reuse = false;
        dec_reuse_ctx.feature_enabled = true;
        const bool dec_reuse_eligible = llama_moe::prefill_dec_ram_hit_eligible(dec_reuse_ctx);
        allow_cold_fill = dec_reuse_eligible &&
                          state.tiled.stride > 0 &&
                          !rt.verify_slot_enabled();
        dec_cache_cap = std::max<int32_t>(0, state.window_width - rt.prefetch_slots);
        shared_pf_state_lock lock(state.mutex, async_locking);
        backed_dec_cache = 0;
        for (int32_t s = 0; s < dec_cache_cap; ++s) {
            if (state.window_slot_backed(s)) ++backed_dec_cache;
        }
        has_pins = (state.manager != nullptr && state.manager->pins() > 0);
        llama_moe::snapshot_shared_pf_decode_state(
            dec_reuse_ctx, rt.n_expert, dec_cache_cap, allow_cold_fill,
            [&](int32_t slot) { return state.window_slot_backed(slot); },
            dec_resident, free_dec_slots);
    }

    // 阶段 3：复用既有规划器划三类去向，并计算本层每个专家的计账字节。
    void plan_layer(const std::vector<pending_install> & pending, int32_t delta_cursor_start,
                    const std::vector<uint32_t> * expert_priority = nullptr) {
        // On Wave 1 (strictly once per (layer, chunk_gen) via is_first_wave) of a
        // long prompt's tail chunk, allow promoting top-frequency tail misses directly
        // into evicted cold Decode slots while pinning all in-place hits.
        int64_t turn_tokens = rt.prefill_turn_tokens.load(std::memory_order_acquire);
        if ((int) il == rt.first_moe_layer) {
            turn_tokens = std::max(turn_tokens, rt.prefill_pf_l0_turn_tokens_hint.load(std::memory_order_acquire));
        }
        // Only run evicting tail_refresh on exact main-thread demand (`!async_locking`).
        // Background speculative lookahead (`async_locking == true`, e.g. widened pf_k=16
        // in dual-bank prefill) has ~40-50% false-positive predictions; letting it evict
        // warm Decode LRU residents pollutes Decode Step 1 (+50% misses, -8.8% d4096 tok/s).
        const bool warm_policy_allows = llama_moe::config::should_prefill_warm_allow_evict(
            state.dec_warmed_once.load(std::memory_order_acquire),
            rt.prefill_warm_enabled.load(std::memory_order_acquire),
            turn_tokens,
            rt.prefill_warm_rows());
        tail_refresh = llama_moe::pf_shared_allow_tail_refresh(
            async_locking, is_first_wave, delta_cursor_start, allow_cold_fill,
            state.manager != nullptr, has_pins, rt.verify_slot_enabled(),
            warm_policy_allows);
        std::vector<std::pair<int32_t, int32_t>> pending_pairs;
        pending_pairs.reserve(pending.size());
        for (const auto & item : pending) {
            pending_pairs.emplace_back(item.expert, item.slot);
        }
        plan = llama_moe::plan_shared_prefill_layer(
            pending_pairs, dec_resident, free_dec_slots, delta_cursor_start, allow_cold_fill,
            expert_priority, /*rank_all_misses=*/tail_refresh);
        demoted_hits.clear();
        if (tail_refresh && expert_priority != nullptr && !plan.in_place_hits.empty()) {
            // Rank in_place_hits by descending priority and pop cold Chunk-0 residents
            // strictly outranked by top tail misses into `demoted_hits` BEFORE
            // execute_in_place_hits() publishes Decode routes.
            llama_moe::apply_shared_pf_tail_demotion(
                plan, backed_dec_cache, expert_priority, demoted_hits);
        }
        for (const auto & b : state.bindings) {
            expert_bytes += b.tiled_bytes ? b.tiled_bytes : (b.entry ? b.entry->bytes_per_expert : 0);
        }
    }

    // 唯一 ready 发布点：真实数据/路由已安装后才调用。
    void notify_ready(int32_t slot) {
        if (pf_ready_dst && slot >= 0 && slot < 512) {
            pf_ready_dst->ready[(size_t) slot].store(1, std::memory_order_release);
            const int c = pf_ready_dst->ready_cnt.fetch_add(1, std::memory_order_release) + 1;
            if ((c & 15) == 0) {
                std::lock_guard<std::mutex> lk(rt.prefill_pf_mtx);
                rt.prefill_pf_cv.notify_all();
            }
        }
    }

    // 唯一 fallback 决策点：按原顺序追加并占用 next_delta_cursor。
    void defer_to_delta(int32_t expert, int32_t logical_slot) {
        fallback_to_delta.push_back({ expert, logical_slot, plan.next_delta_cursor++ });
    }

    // 唯一 Decode 路由发布/回落决策点：成功先写 route 再通知 ready；失败回落 delta。
    bool publish_decode_route(int32_t expert, int32_t logical_slot, int32_t dec_slot) {
        if (rt.publish_pf_route_to_decode(state, il, logical_slot, dec_slot)) {
            notify_ready(logical_slot);
            return true;
        }
        defer_to_delta(expert, logical_slot);
        return false;
    }

    void execute_in_place_hits() {
        const int64_t t_hit0 = now_ns();
        size_t zc_ok = 0;
        for (const auto & h : plan.in_place_hits) {
            if (publish_decode_route(h.expert, h.logical_slot, h.target_slot)) {
                ++zc_ok;
            }
        }
        if (zc_ok > 0) {
            if (tail_refresh && state.manager) {
                shared_pf_state_lock lock(state.mutex, async_locking);
                for (size_t ri = plan.in_place_hits.size(); ri > 0; --ri) {
                    state.manager->touch(plan.in_place_hits[ri - 1].expert);
                }
            }
            state.dec_warmed_once.store(true, std::memory_order_release);
            const size_t zc_bytes = zc_ok * expert_bytes;
            total.n += (int) zc_ok;
            total.bytes += zc_bytes;
            total.wall_ns += now_ns() - t_hit0;
            rt.pf_zero_copy_hits.fetch_add((uint64_t) zc_ok, std::memory_order_relaxed);
            rt.pf_zero_copy_bytes.fetch_add((uint64_t) zc_bytes, std::memory_order_relaxed);
            rt.prefill_ram_hits.fetch_add((uint64_t) zc_ok, std::memory_order_relaxed);
            rt.prefill_ram_bytes.fetch_add((uint64_t) zc_bytes, std::memory_order_relaxed);
        }
    }

    void rollback_cold_job_locked(const cold_job & job) {
        if (state.manager) {
            rt.finish_managed(state, job.managed.request, job.ctx, false);
        }
    }

    // 单一回收出口：未提交批次在异常展开时按需持锁，回滚所有尚未提交的 cold job。
    void rollback_cold_jobs() {
        if (cold_jobs.empty()) {
            return;
        }
        shared_pf_state_lock lock(state.mutex, async_locking);
        for (const auto & job : cold_jobs) {
            rollback_cold_job_locked(job);
        }
    }

    // Reserve Bucket 2 (cold direct-to-Decode fills) and pre-resolve peer iovecs
    // + Bucket 3 (reclaimable delta misses) BEFORE launching io_pool so both buckets
    // execute from ONE physical-position-sorted, coalesced LPT work queue (zero barrier).
    void prepare_fused_io() {
        // ── Bucket 2: Claim & pre-resolve Direct-to-Decode cold fills ──
        // Also promote top-frequency tail delta misses directly into evicted cold
        // Decode slots on long-prompt tail chunks (`tail_refresh`), while pinning all
        // surviving in-place hits. Any demoted resident actually evicted by tail
        // promotion is copied RAM->RAM from its still-intact Decode slot into a delta
        // slot BEFORE UFS reads overwrite Decode RAM -> 0 extra UFS reads!
        size_t cold_fam_sum = 0;
        const bool want_tail_promote = tail_refresh && !plan.delta_misses.empty();
        const std::vector<ggml_tensor *> * fam_peers[4] = {};
        int32_t fam_per[4] = {};
        size_t fam_bytes[4] = {};
        bool peers_ok = false;
        std::vector<placement> evicted_demoted;
        if (!plan.cold_dec_fills.empty() || want_tail_promote || !demoted_hits.empty()) {
            cold_n_fam = state.dec_pack_order.size();
            peers_ok = (cold_n_fam > 0 && cold_n_fam <= 4 &&
                        il < rt.window_arenas.size() && rt.window_arenas[il] != nullptr);
            if (peers_ok) {
                auto & arena = *rt.window_arenas[il];
                for (size_t i = 0; i < cold_n_fam; ++i) {
                    const size_t bi = state.dec_pack_order[i];
                    if (bi >= state.dec_bindings.size() || bi >= state.dec_bind_fams.size()) {
                        peers_ok = false;
                        break;
                    }
                    const auto & b = state.dec_bindings[bi];
                    const int fam_id = state.dec_bind_fams[bi];
                    if (!b.tiled_bytes) {
                        peers_ok = false;
                        break;
                    }
                    fam_bytes[i] = b.tiled_bytes;
                    cold_fam_sum += b.tiled_bytes;
                    for (const auto & ke : arena.k8_entries) {
                        if (ke.il == il && ke.fam == fam_id &&
                            ke.peers.size() == (size_t) rt.k8_backings && ke.peers[0]) {
                            fam_peers[i] = &ke.peers;
                            fam_per[i] = (int32_t) ke.peers[0]->ne[2];
                            break;
                        }
                    }
                    if (!fam_peers[i] || fam_per[i] <= 0) {
                        peers_ok = false;
                        break;
                    }
                }
            }
            cold_jobs.reserve(plan.cold_dec_fills.size() + (want_tail_promote ? (size_t) std::max<int32_t>(0, dec_cache_cap) : 0u));
            shared_pf_state_lock lock(state.mutex, async_locking);
            for (const auto & cf : plan.cold_dec_fills) {
                if (!state.manager || !peers_ok ||
                    cf.expert < 0 || (size_t) cf.expert >= state.expert_to_pos.size() ||
                    state.expert_to_pos[(size_t) cf.expert] < 0) {
                    defer_to_delta(cf.expert, cf.logical_slot);
                    continue;
                }
                auto ctx = handoff_thread.context;
                ctx.source = "prewarm";
                ctx.domain = "window";
                auto res = state.manager->acquire_free_no_evict(
                    cf.expert, { rt.graph_epoch, 0 }, llama_moe::slot_manager::origin::prewarm, true);
                if (res.owner && res.request.slot >= 0) {
                    cold_job job;
                    job.expert       = cf.expert;
                    job.logical_slot = cf.logical_slot;
                    job.dec_slot     = res.request.slot;
                    job.pos          = state.expert_to_pos[(size_t) cf.expert];
                    job.managed      = res;
                    job.ctx          = ctx;
                    bool iov_ok = true;
                    for (size_t i = 0; i < cold_n_fam; ++i) {
                        const int32_t per = fam_per[i];
                        const int32_t g = job.dec_slot / per;
                        const int32_t local = job.dec_slot % per;
                        ggml_tensor * peer = (g >= 0 && (size_t) g < fam_peers[i]->size())
                            ? (*fam_peers[i])[(size_t) g] : nullptr;
                        if (!peer || !peer->data || local < 0 || local >= peer->ne[2]) {
                            iov_ok = false;
                            break;
                        }
                        job.iov[i] = { (uint8_t *) peer->data + (size_t) local * fam_bytes[i], fam_bytes[i] };
                    }
                    if (iov_ok) {
                        cold_jobs.push_back(job);
                    } else {
                        rt.finish_managed(state, res.request, ctx, false);
                        defer_to_delta(cf.expert, cf.logical_slot);
                    }
                } else if (res.request.slot >= 0 &&
                           res.action == llama_moe::slot_manager::outcome::reused &&
                           state.manager->is_backed(res.request.slot) &&
                           state.window_slot_backed(res.request.slot)) {
                    (void) publish_decode_route(cf.expert, cf.logical_slot, res.request.slot);
                } else {
                    defer_to_delta(cf.expert, cf.logical_slot);
                }
            }
            if (want_tail_promote && peers_ok && state.manager && !state.manager->pins()) {
                const int32_t max_tail = std::max<int32_t>(
                    0, backed_dec_cache - (int32_t) plan.in_place_hits.size() - (int32_t) cold_jobs.size());
                if (max_tail > 0) {
                    struct spf_pin_guard {
                        llama_moe::slot_manager * mgr = nullptr;
                        std::vector<int32_t> pinned;
                        ~spf_pin_guard() {
                            if (!mgr) return;
                            for (int32_t e : pinned) {
                                mgr->unpin(e);
                            }
                        }
                    } hit_pins;
                    hit_pins.mgr = state.manager.get();
                    hit_pins.pinned.reserve(plan.in_place_hits.size() + 8u);
                    for (const auto & h : plan.in_place_hits) {
                        if (state.manager->resident_slot(h.expert) >= 0) {
                            state.manager->pin(h.expert);
                            hit_pins.pinned.push_back(h.expert);
                        }
                    }
                    decltype(plan.delta_misses) remaining_dm;
                    remaining_dm.reserve(plan.delta_misses.size());
                    int32_t promoted = 0;
                    for (const auto & dm : plan.delta_misses) {
                        if (promoted >= max_tail ||
                            dm.expert < 0 || (size_t) dm.expert >= state.expert_to_pos.size() ||
                            state.expert_to_pos[(size_t) dm.expert] < 0) {
                            remaining_dm.push_back(dm);
                            continue;
                        }
                        auto ctx = handoff_thread.context;
                        ctx.source = "prewarm";
                        ctx.domain = "window";
                        auto res = state.manager->acquire(
                            dm.expert, { rt.graph_epoch, 0 }, llama_moe::slot_manager::origin::prewarm, true);
                        if (res.owner && res.request.slot >= 0) {
                            cold_job job;
                            job.expert       = dm.expert;
                            job.logical_slot = dm.logical_slot;
                            job.dec_slot     = res.request.slot;
                            job.pos          = state.expert_to_pos[(size_t) dm.expert];
                            job.managed      = res;
                            job.ctx          = ctx;
                            bool iov_ok = true;
                            for (size_t i = 0; i < cold_n_fam; ++i) {
                                const int32_t per = fam_per[i];
                                const int32_t g = job.dec_slot / per;
                                const int32_t local = job.dec_slot % per;
                                ggml_tensor * peer = (g >= 0 && (size_t) g < fam_peers[i]->size())
                                    ? (*fam_peers[i])[(size_t) g] : nullptr;
                                if (!peer || !peer->data || local < 0 || local >= peer->ne[2]) {
                                    iov_ok = false;
                                    break;
                                }
                                job.iov[i] = { (uint8_t *) peer->data + (size_t) local * fam_bytes[i], fam_bytes[i] };
                            }
                            if (iov_ok) {
                                cold_jobs.push_back(job);
                                ++promoted;
                                continue;
                            }
                            rt.finish_managed(state, res.request, ctx, false);
                        } else if (res.request.slot >= 0 &&
                                   res.action == llama_moe::slot_manager::outcome::reused &&
                                   state.manager->is_backed(res.request.slot) &&
                                   state.window_slot_backed(res.request.slot)) {
                            // Pin before publishing route so subsequent promotions in this loop
                            // cannot evict this expert after its Decode route is published.
                            state.manager->pin(dm.expert);
                            hit_pins.pinned.push_back(dm.expert);
                            (void) publish_decode_route(dm.expert, dm.logical_slot, res.request.slot);
                            continue;
                        }
                        remaining_dm.push_back(dm);
                    }
                    if (remaining_dm.size() != plan.delta_misses.size()) {
                        for (size_t i = 0; i < remaining_dm.size(); ++i) {
                            remaining_dm[i].target_slot = (int32_t) i;
                        }
                        plan.delta_misses = std::move(remaining_dm);
                        int32_t cursor = (int32_t) plan.delta_misses.size();
                        for (auto & fb : fallback_to_delta) {
                            fb.target_slot = cursor++;
                        }
                        plan.next_delta_cursor = cursor;
                    }
                }
            }
            if (!demoted_hits.empty()) {
                evicted_demoted.reserve(demoted_hits.size());
                size_t kept_ok = 0;
                for (const auto & dh : demoted_hits) {
                    const bool still_resident =
                        state.manager != nullptr &&
                        dh.target_slot >= 0 &&
                        state.manager->resident_slot(dh.expert) == dh.target_slot &&
                        state.manager->is_backed(dh.target_slot) &&
                        state.window_slot_backed(dh.target_slot);
                    if (still_resident) {
                        if (publish_decode_route(dh.expert, dh.logical_slot, dh.target_slot)) {
                            ++kept_ok;
                        }
                    } else if (rt.pf_delta_pool_active && peers_ok && dh.target_slot >= 0) {
                        evicted_demoted.push_back(dh);
                    } else {
                        defer_to_delta(dh.expert, dh.logical_slot);
                    }
                }
                if (kept_ok > 0) {
                    kept_demoted_hits += kept_ok;
                    state.dec_warmed_once.store(true, std::memory_order_release);
                    const size_t kd_bytes = kept_ok * expert_bytes;
                    total.n += (int) kept_ok;
                    total.bytes += kd_bytes;
                    rt.pf_zero_copy_hits.fetch_add((uint64_t) kept_ok, std::memory_order_relaxed);
                    rt.pf_zero_copy_bytes.fetch_add((uint64_t) kd_bytes, std::memory_order_relaxed);
                    rt.prefill_ram_hits.fetch_add((uint64_t) kept_ok, std::memory_order_relaxed);
                    rt.prefill_ram_bytes.fetch_add((uint64_t) kd_bytes, std::memory_order_relaxed);
                }
            }
        }
        cf_ok.assign(cold_jobs.size(), 0);
        if (cold_jobs.empty()) {
            cf_committed.store(true, std::memory_order_release);
        }

        // ── Bucket 3: Snapshot delta misses before launching io_pool ──
        merge_fallbacks();
        const int32_t total_delta_slots = plan.next_delta_cursor + (int32_t) evicted_demoted.size();
        size_t dm_fam_sum = 0;
        if (!plan.delta_misses.empty() || !evicted_demoted.empty()) {
            if (!rt.pf_delta_pool_active) {
                for (const auto & dh : evicted_demoted) {
                    plan.delta_misses.push_back({ dh.expert, dh.logical_slot, plan.next_delta_cursor++ });
                }
                evicted_demoted.clear();
                legacy_bank_fallback = true;
            } else {
                bool refused_in_flight = false;
                llama_moe_prefill_error memory{};
                if (!rt.ensure_pf_delta_chunks(dgid, bank_id, total_delta_slots,
                                               allow_dsp_sync, &refused_in_flight, memory)) {
                    if (refused_in_flight) {
                        throw pf_delta_needs_main_sync();
                    }
                    throw llama_moe_prefill_allocation_failure(il, dgid, total_delta_slots, memory);
                }
                dm_n_fam = state.pack_order.size();
                if (dm_n_fam == 0 || dm_n_fam > 4) {
                    throw std::runtime_error("shared-pf-pool: invalid pack_order family count");
                }
                for (size_t i = 0; i < dm_n_fam; ++i) {
                    dm_fam_sum += state.bindings[state.pack_order[i]].tiled_bytes;
                }
                dm_jobs.reserve(plan.delta_misses.size() + evicted_demoted.size());
                ram_copy_jobs.reserve(evicted_demoted.size());
                // Match each prefill pack_order family to its corresponding Decode dec_pack_order
                // family by binding entry, tiled_bytes, and tensor type for RAM->RAM copy.
                int dec_fam_map[4] = { -1, -1, -1, -1 };
                bool dec_to_delta_copy_ok = peers_ok && (cold_n_fam == dm_n_fam);
                if (dec_to_delta_copy_ok) {
                    for (size_t i = 0; i < dm_n_fam; ++i) {
                        const auto & pb = state.bindings[state.pack_order[i]];
                        int matched = -1;
                        for (size_t j = 0; j < cold_n_fam; ++j) {
                            const auto & db = state.dec_bindings[state.dec_pack_order[j]];
                            if (db.entry == pb.entry &&
                                db.tiled_bytes == pb.tiled_bytes &&
                                db.tensor && pb.tensor &&
                                db.tensor->type == pb.tensor->type) {
                                matched = (int) j;
                                break;
                            }
                        }
                        if (matched < 0) {
                            dec_to_delta_copy_ok = false;
                            break;
                        }
                        dec_fam_map[i] = matched;
                    }
                }
                {
                    std::lock_guard<std::mutex> dlock(rt.pf_delta_mutex);
                    std::lock_guard<std::recursive_mutex> plock(rt.chunk_pool_mutex);
                    rt.pf_delta_groups[(size_t) dgid].ledgers[(size_t) bank_id].cursor = total_delta_slots;
                    for (const auto & dm : plan.delta_misses) {
                        if (dm.expert < 0 || (size_t) dm.expert >= state.expert_to_pos.size() ||
                            state.expert_to_pos[(size_t) dm.expert] < 0) {
                            throw std::runtime_error("shared-pf-pool: delta miss expert out of range");
                        }
                        delta_job dj{};
                        dj.expert       = dm.expert;
                        dj.logical_slot = dm.logical_slot;
                        dj.pos          = state.expert_to_pos[(size_t) dm.expert];
                        dj.n_fam        = dm_n_fam;
                        if (!rt.resolve_pf_delta_slot_locked(state, il, dgid, bank_id, dm.target_slot,
                                                             dj.iov, dj.fds, dj.offs, dj.routes)) {
                            throw std::runtime_error("shared-pf-pool: failed to resolve delta slot");
                        }
                        dm_jobs.push_back(dj);
                    }
                    int32_t rc_delta_slot = plan.next_delta_cursor;
                    for (const auto & dh : evicted_demoted) {
                        delta_job dj{};
                        dj.expert       = dh.expert;
                        dj.logical_slot = dh.logical_slot;
                        dj.pos          = (dh.expert >= 0 && (size_t) dh.expert < state.expert_to_pos.size())
                            ? state.expert_to_pos[(size_t) dh.expert] : -1;
                        dj.n_fam        = dm_n_fam;
                        if (!rt.resolve_pf_delta_slot_locked(state, il, dgid, bank_id, rc_delta_slot++,
                                                             dj.iov, dj.fds, dj.offs, dj.routes)) {
                            throw std::runtime_error("shared-pf-pool: failed to resolve demoted delta slot");
                        }
                        bool can_ram_copy = dec_to_delta_copy_ok && dh.target_slot >= 0;
                        ram_copy_job rc{};
                        rc.logical_slot = dj.logical_slot;
                        rc.n_fam        = dm_n_fam;
                        if (can_ram_copy) {
                            for (size_t i = 0; i < dm_n_fam; ++i) {
                                const int j = dec_fam_map[i];
                                const int32_t per = fam_per[j];
                                const int32_t g = dh.target_slot / per;
                                const int32_t local = dh.target_slot % per;
                                ggml_tensor * peer = (g >= 0 && (size_t) g < fam_peers[j]->size())
                                    ? (*fam_peers[j])[(size_t) g] : nullptr;
                                if (!peer || !peer->data || local < 0 || local >= peer->ne[2] ||
                                    dj.iov[i].iov_len != fam_bytes[j]) {
                                    can_ram_copy = false;
                                    break;
                                }
                                const uint8_t * src = (const uint8_t *) peer->data + (size_t) local * fam_bytes[j];
                                const uintptr_t s0 = (uintptr_t) src;
                                const uintptr_t d0 = (uintptr_t) dj.iov[i].iov_base;
                                const size_t len = dj.iov[i].iov_len;
                                if (s0 < d0 + len && d0 < s0 + len) {
                                    can_ram_copy = false;
                                    break;
                                }
                                rc.src_ptr[i] = src;
                                rc.dst_iov[i] = dj.iov[i];
                                rc.fds[i]     = dj.fds[i];
                                rc.offs[i]    = dj.offs[i];
                                rc.routes[i]  = dj.routes[i];
                            }
                        }
                        if (can_ram_copy) {
                            ram_copy_jobs.push_back(rc);
                        } else {
                            if (dj.pos < 0) {
                                throw std::runtime_error("shared-pf-pool: demoted expert out of range");
                            }
                            dm_jobs.push_back(dj);
                        }
                    }
                    plan.next_delta_cursor = total_delta_slots;
                }
                // Copy evicted demoted hits from their still-intact Decode slots into
                // delta slots BEFORE io_pool launches UFS reads into Decode slots!
                if (!ram_copy_jobs.empty()) {
                    const size_t n_rc = ram_copy_jobs.size();
                    const int n_th = (n_rc >= 4) ? std::min<int>(4, (int) n_rc) : 1;
                    std::atomic<size_t> next_rc{0};
                    auto copy_work = [&]() {
                        for (;;) {
                            const size_t idx = next_rc.fetch_add(1, std::memory_order_relaxed);
                            if (idx >= n_rc) break;
                            const auto & rc = ram_copy_jobs[idx];
                            for (size_t f = 0; f < rc.n_fam; ++f) {
                                std::memcpy(rc.dst_iov[f].iov_base, rc.src_ptr[f], rc.dst_iov[f].iov_len);
                                auto * pair = (int32_t *) rc.routes[f]->data + 2 * rc.logical_slot;
                                pair[0] = rc.fds[f];
                                pair[1] = rc.offs[f];
                            }
                            notify_ready(rc.logical_slot);
                        }
                    };
                    if (n_th <= 1 || !rt.warm_pool.run(n_th, copy_work)) {
                        copy_work();
                    }
                    const size_t rc_bytes = n_rc * expert_bytes;
                    total.n += (int) n_rc;
                    total.bytes += rc_bytes;
                    total.copy_bytes += rc_bytes;
                    rt.pf_delta_streamed.fetch_add((uint64_t) n_rc, std::memory_order_relaxed);
                }
            }
        }

        // ── Fuse Bucket 2 + Bucket 3 into ONE sorted, coalesced LPT work queue ──
        const size_t total_jobs = cold_jobs.size() + dm_jobs.size();
        if (total_jobs == 0) {
            return;
        }
        packed_fd = state.tiled_fd.load(std::memory_order_acquire);
        if (packed_fd < 0) {
            packed_fd = rt.fd_for(state.tiled.path);
            state.tiled_fd.store(packed_fd, std::memory_order_release);
        }

        std::vector<llama_moe::prefill_io::read_item> items;
        items.reserve(total_jobs);
        for (size_t i = 0; i < cold_jobs.size(); ++i) {
            items.push_back({ (uint32_t) i, cold_jobs[i].expert, cold_jobs[i].pos, true });
        }
        for (size_t i = 0; i < dm_jobs.size(); ++i) {
            items.push_back({ (uint32_t) i, dm_jobs[i].expert, dm_jobs[i].pos, false });
        }

        const bool has_cold = !cold_jobs.empty();
        const bool has_dm   = !dm_jobs.empty();
        size_t unified_fam_sum = 0;
        bool fam_layout_match = true;
        if (has_cold && has_dm) {
            fam_layout_match = (cold_n_fam == dm_n_fam && cold_fam_sum == dm_fam_sum);
            n_fam = dm_n_fam;
            unified_fam_sum = fam_layout_match ? dm_fam_sum : 0;
        } else if (has_cold) {
            n_fam = cold_n_fam;
            unified_fam_sum = cold_fam_sum;
        } else {
            n_fam = dm_n_fam;
            unified_fam_sum = dm_fam_sum;
        }

        llama_moe::prefill_io::coalesce_config cfg;
        cfg.max_run_experts  = rt.env.prefill_max_run_experts;
        cfg.max_run_bytes    = (size_t) rt.env.prefill_max_run_mb * 1024u * 1024u;
        cfg.tail_cap_experts = 1;
        cfg.n_threads        = std::max(1, rt.env.io_threads);
        cfg.stride           = state.tiled.stride;
        cfg.fam_bytes_sum    = unified_fam_sum;
        cfg.n_fam            = n_fam;
        cfg.o_direct         = rt.moe_o_direct();
        cfg.allow_coalesce   = fam_layout_match && state.tiled.stride > 0;

        io_plan = llama_moe::prefill_io::plan_coalesced_runs(std::move(items), cfg);
        runs_remaining.store(io_plan.runs.size(), std::memory_order_release);
    }

    void execute_run(size_t run_idx) {
        const auto & run = io_plan.runs[run_idx];
        const uint32_t k = run.count;
        const size_t stride = state.tiled.stride;

        struct iovec stack_iov[64];
        std::vector<struct iovec> heap_iov;
        struct iovec * run_iov = stack_iov;
        size_t total_iov = 0;

        if (k == 1u) {
            const auto & it = io_plan.sorted_items[run.first];
            if (it.is_cold) {
                total_iov = cold_n_fam;
                for (size_t f = 0; f < total_iov; ++f) {
                    run_iov[f] = cold_jobs[it.job_index].iov[f];
                }
            } else {
                const auto & dj = dm_jobs[it.job_index];
                total_iov = dj.n_fam;
                for (size_t f = 0; f < total_iov; ++f) {
                    run_iov[f] = dj.iov[f];
                }
            }
        } else {
            total_iov = (size_t) k * n_fam;
            if (total_iov > 64u) {
                heap_iov.resize(total_iov);
                run_iov = heap_iov.data();
            }
            size_t out_i = 0;
            for (uint32_t j = 0; j < k; ++j) {
                const auto & it = io_plan.sorted_items[run.first + j];
                if (it.is_cold) {
                    const auto & cj = cold_jobs[it.job_index];
                    for (size_t f = 0; f < n_fam; ++f) {
                        run_iov[out_i++] = cj.iov[f];
                    }
                } else {
                    const auto & dj = dm_jobs[it.job_index];
                    for (size_t f = 0; f < n_fam; ++f) {
                        run_iov[out_i++] = dj.iov[f];
                    }
                }
            }
        }

        const size_t run_off = (size_t) run.pos0 * stride;
        llama_moe_io_span_timing run_io;
        rt.readv_span(packed_fd, run_off, run_iov, (int) total_iov, rt.env.prefill_profile ? &run_io : nullptr);
        if (rt.env.prefill_profile) {
            sum_pread_ns.fetch_add(run_io.pread_ns, std::memory_order_relaxed);
            sum_copy_ns.fetch_add(run_io.copy_ns, std::memory_order_relaxed);
            sum_pread_bytes.fetch_add(run_io.pread_bytes ? run_io.pread_bytes : ((uint64_t) k * stride), std::memory_order_relaxed);
        }

        if (state.tiled.index && rt.verify_crc_enabled()) {
            const int32_t layer_idx = (int32_t) (&state - rt.layers.data());
            const size_t per_exp_iov = (k == 1u) ? total_iov : n_fam;
            uint64_t verified = 0;
            uint64_t skipped  = 0;
            int64_t  crc_ns_local = 0;
            for (uint32_t j = 0; j < k; ++j) {
                const auto & it = io_plan.sorted_items[run.first + j];
                if (!rt.need_crc_verify(layer_idx, it.expert)) {
                    ++skipped;
                    continue;
                }
                const int64_t crc0 = now_ns();
                uint32_t checksum = 0;
                for (size_t f = 0; f < per_exp_iov; ++f) {
                    const auto & v = run_iov[(size_t) j * per_exp_iov + f];
                    checksum = llama_moe_expert_crc32(checksum, v.iov_base, v.iov_len);
                }
                crc_ns_local += now_ns() - crc0;
                if (checksum != state.tiled.index->checksums.at((size_t) it.pos)) {
                    rt.stats.crc_ns.fetch_add(crc_ns_local, std::memory_order_relaxed);
                    rt.stats.crc_reads.fetch_add(verified + 1, std::memory_order_relaxed);
                    if (skipped) rt.stats.crc_skipped.fetch_add(skipped, std::memory_order_relaxed);
                    throw std::runtime_error(format(
                        "MoE expert CRC mismatch: %s, expert %d",
                        state.tiled.path.c_str(), it.expert));
                }
                rt.note_crc_verified(layer_idx, it.expert);
                ++verified;
            }
            if (verified) {
                rt.stats.crc_ns.fetch_add(crc_ns_local, std::memory_order_relaxed);
                rt.stats.crc_reads.fetch_add(verified, std::memory_order_relaxed);
                if (rt.env.prefill_profile) {
                    sum_crc_ns.fetch_add(crc_ns_local, std::memory_order_relaxed);
                }
            }
            if (skipped) {
                rt.stats.crc_skipped.fetch_add(skipped, std::memory_order_relaxed);
            }
        }

        if (rt.verify_slot_enabled() &&
            !rt.verify_slot_bytes(state.tiled.path, run_off, run_iov, (int) total_iov)) {
            throw std::runtime_error("shared-pf-pool: coalesced expert slot verification failed");
        }

        for (uint32_t j = 0; j < k; ++j) {
            const auto & it = io_plan.sorted_items[run.first + j];
            if (it.is_cold) {
                cf_ok[it.job_index] = 1;
            } else {
                const auto & dj = dm_jobs[it.job_index];
                for (size_t f = 0; f < dj.n_fam; ++f) {
                    auto * pair = (int32_t *) dj.routes[f]->data + 2 * dj.logical_slot;
                    pair[0] = dj.fds[f];
                    pair[1] = dj.offs[f];
                }
                notify_ready(dj.logical_slot);
            }
        }
    }

    void commit_cold_jobs_once() {
        if (cold_jobs.empty()) {
            return;
        }
        if (cf_committed.exchange(true, std::memory_order_acq_rel)) {
            return;
        }
        const int64_t tc0 = rt.env.prefill_profile ? now_ns() : 0;
        shared_pf_state_lock lock(state.mutex, async_locking);
        size_t filled = 0;
        // Complete in reverse priority order so cold_jobs[0] (hottest promoted
        // tail expert) receives the newest LRU/LRFU timestamp and is evicted last.
        for (size_t ri = cold_jobs.size(); ri > 0; --ri) {
            const size_t idx = ri - 1;
            auto & job = cold_jobs[idx];
            if (cf_ok[idx] && state.manager) {
                rt.finish_managed(state, job.managed.request, job.ctx, true);
                if (rt.publish_pf_route_to_decode(state, il, job.logical_slot, job.dec_slot)) {
                    notify_ready(job.logical_slot);
                    ++filled;
                } else {
                    cf_publish_fallback.push_back({ job.expert, job.logical_slot, plan.next_delta_cursor++ });
                }
            } else {
                rollback_cold_job_locked(job);
                cf_publish_fallback.push_back({ job.expert, job.logical_slot, plan.next_delta_cursor++ });
            }
        }
        if (filled > 0) {
            rt.mark_stage2_table_dirty(state);
            state.dec_warmed_once.store(true, std::memory_order_release);
            rt.pf_direct_cold_fills.fetch_add((uint64_t) filled, std::memory_order_relaxed);
            total.n += (int) filled;
            total.bytes += filled * expert_bytes;
            total.pread_bytes += filled * expert_bytes;
        }
        if (rt.env.prefill_profile && tc0 > 0) {
            commit_ns += now_ns() - tc0;
        }
    }

    void merge_fallbacks() {
        if (!fallback_to_delta.empty()) {
            plan.delta_misses.insert(plan.delta_misses.end(),
                                     fallback_to_delta.begin(), fallback_to_delta.end());
            fallback_to_delta.clear();
        }
    }

    void execute_static_bank() {
        // Non-stubbed full 256-slot bank with zero-copy Decode routes:
        // read only delta misses into static prefill bank (routes stay (-1, -1)).
        std::vector<pending_install> bank_misses;
        bank_misses.reserve(plan.delta_misses.size());
        for (const auto & dm : plan.delta_misses) {
            bank_misses.push_back({ dm.expert, dm.logical_slot, {}, 0 });
        }
        const int n_ssd = (int) bank_misses.size();
        for (int offset = 0; offset < n_ssd; offset += kMoeSsdIoChunk) {
            const int n_wave = std::min(kMoeSsdIoChunk, n_ssd - offset);
            std::vector<pending_install> wave(
                bank_misses.begin() + offset, bank_misses.begin() + offset + n_wave);
            const timing t = rt.install_packed_wave(state, wave, /*window_mode=*/false, pf_ready_dst);
            total.n += t.n;
            total.wall_ns += t.wall_ns;
            total.bytes += t.bytes;
            total.pread_bytes += t.pread_bytes;
            total.copy_bytes += t.copy_bytes;
        }
    }

    void finalize_fused_io() {
        commit_cold_jobs_once();
        if (err) {
            std::rethrow_exception(err);
        }

        const size_t n_dm = dm_jobs.size();
        const size_t n_io_exp = cold_jobs.size() + n_dm;
        const int64_t t0 = io_start_ns.load(std::memory_order_acquire);
        const int64_t t1 = io_end_ns.load(std::memory_order_acquire);
        const int64_t io_wall = (t0 > 0 && t1 > t0) ? (t1 - t0) : 0;

        if (n_io_exp > 0) {
            total.wall_ns += io_wall;
            rt.pf_io_telemetry.record_batch(io_plan.runs.size(), n_io_exp,
                                            thread_ns, thread_count.load(std::memory_order_acquire));
        }
        if (rt.env.prefill_profile) {
            const int th = std::max(1, thread_count.load(std::memory_order_acquire));
            const uint64_t bytes = sum_pread_bytes.load(std::memory_order_relaxed);
            const int64_t pr_ns = sum_pread_ns.load(std::memory_order_relaxed);
            const int64_t cp_ns = sum_copy_ns.load(std::memory_order_relaxed);
            const int64_t cr_ns = sum_crc_ns.load(std::memory_order_relaxed);
            rt.pf_prof.io_wall_ns_sum.fetch_add(io_wall, std::memory_order_relaxed);
            rt.pf_prof.prep_ns_sum.fetch_add(prep_ns, std::memory_order_relaxed);
            rt.pf_prof.commit_ns_sum.fetch_add(commit_ns, std::memory_order_relaxed);
            rt.pf_prof.pread_ns_sum.fetch_add(pr_ns / th, std::memory_order_relaxed);
            rt.pf_prof.copy_ns_sum.fetch_add(cp_ns / th, std::memory_order_relaxed);
            rt.pf_prof.crc_ns_sum.fetch_add(cr_ns / th, std::memory_order_relaxed);
            rt.pf_prof.ufs_bytes_sum.fetch_add(bytes, std::memory_order_relaxed);
            rt.pf_prof.ram_hits_sum.fetch_add((uint64_t) (plan.in_place_hits.size() + kept_demoted_hits), std::memory_order_relaxed);
            rt.pf_prof.cold_fills_sum.fetch_add((uint64_t) cold_jobs.size(), std::memory_order_relaxed);
            rt.pf_prof.delta_misses_sum.fetch_add((uint64_t) (n_dm + ram_copy_jobs.size()), std::memory_order_relaxed);
            rt.pf_prof.io_runs_sum.fetch_add((uint64_t) io_plan.runs.size(), std::memory_order_relaxed);
            rt.pf_prof.io_th_sum.fetch_add((uint64_t) th, std::memory_order_relaxed);
            const double gbs = (io_wall > 0) ? ((double) bytes / (double) io_wall) : 0.0;
            moe_log("prefill-prof-io: L=%zu hits=%zu cold=%zu dm=%zu runs=%zu maxk=%zu bytes=%.2fMiB wall=%.2fms gbs=%.2f prep=%.2fms commit=%.2fms pread_t=%.2fms copy_t=%.2fms crc_t=%.2fms th=%d",
                       il, plan.in_place_hits.size() + kept_demoted_hits, cold_jobs.size(), n_dm + ram_copy_jobs.size(),
                       io_plan.runs.size(), io_plan.max_run_len,
                       (double) bytes / (1024.0 * 1024.0),
                       (double) io_wall / 1e6, gbs,
                       (double) prep_ns / 1e6, (double) commit_ns / 1e6,
                       (double) pr_ns / (double) th / 1e6,
                       (double) cp_ns / (double) th / 1e6,
                       (double) cr_ns / (double) th / 1e6, th);
        }
        if (n_dm > 0) {
            total.n += (int) n_dm;
            total.bytes += n_dm * expert_bytes;
            total.pread_bytes += n_dm * expert_bytes;
            rt.pf_delta_streamed.fetch_add((uint64_t) n_dm, std::memory_order_relaxed);
        }
        if (pf_ready_dst != nullptr && n_io_exp >= 8 && io_wall > 0) {
            const int64_t cur_npe = io_wall / (int64_t) n_io_exp;
            const int64_t prev = rt.pf_ema_ns_per_exp.load(std::memory_order_relaxed);
            const int64_t next = (prev <= 0) ? cur_npe : (int64_t) (0.65 * (double) prev + 0.35 * (double) cur_npe);
            rt.pf_ema_ns_per_exp.store(next, std::memory_order_relaxed);
        }

        // Rare fallback: a cold fill read succeeded on disk but failed publish_pf_route_to_decode.
        if (!cf_publish_fallback.empty()) {
            if (!rt.pf_delta_pool_active) {
                plan.delta_misses.insert(plan.delta_misses.end(),
                                         cf_publish_fallback.begin(), cf_publish_fallback.end());
                legacy_bank_fallback = true;
            } else {
                bool refused_in_flight = false;
                llama_moe_prefill_error memory{};
                if (!rt.ensure_pf_delta_chunks(dgid, bank_id, plan.next_delta_cursor,
                                               allow_dsp_sync, &refused_in_flight, memory)) {
                    if (refused_in_flight) {
                        throw pf_delta_needs_main_sync();
                    }
                    throw llama_moe_prefill_allocation_failure(il, dgid, plan.next_delta_cursor, memory);
                }
                const size_t fb_n_fam = state.pack_order.size();
                if (fb_n_fam == 0 || fb_n_fam > 4) {
                    throw std::runtime_error("shared-pf-pool: invalid fallback pack_order family count");
                }
                std::vector<delta_job> fb_jobs;
                fb_jobs.reserve(cf_publish_fallback.size());
                {
                    std::lock_guard<std::mutex> dlock(rt.pf_delta_mutex);
                    std::lock_guard<std::recursive_mutex> plock(rt.chunk_pool_mutex);
                    rt.pf_delta_groups[(size_t) dgid].ledgers[(size_t) bank_id].cursor = plan.next_delta_cursor;
                    for (const auto & dm : cf_publish_fallback) {
                        delta_job dj{};
                        dj.expert       = dm.expert;
                        dj.logical_slot = dm.logical_slot;
                        dj.pos          = state.expert_to_pos[(size_t) dm.expert];
                        dj.n_fam        = fb_n_fam;
                        if (!rt.resolve_pf_delta_slot_locked(state, il, dgid, bank_id, dm.target_slot,
                                                             dj.iov, dj.fds, dj.offs, dj.routes)) {
                            throw std::runtime_error("shared-pf-pool: failed to resolve fallback delta slot");
                        }
                        fb_jobs.push_back(dj);
                    }
                }
                int fd = state.tiled_fd.load(std::memory_order_acquire);
                if (fd < 0) {
                    fd = rt.fd_for(state.tiled.path);
                    state.tiled_fd.store(fd, std::memory_order_release);
                }
                for (auto & dj : fb_jobs) {
                    const size_t off = (size_t) dj.pos * state.tiled.stride;
                    rt.readv_span(fd, off, dj.iov, (int) dj.n_fam);
                    if (state.tiled.index && rt.verify_crc_enabled()) {
                        const int32_t layer_idx = (int32_t) (&state - rt.layers.data());
                        if (rt.need_crc_verify(layer_idx, dj.expert)) {
                            const int64_t crc0 = now_ns();
                            uint32_t checksum = 0;
                            for (size_t f = 0; f < dj.n_fam; ++f) {
                                checksum = llama_moe_expert_crc32(checksum, dj.iov[f].iov_base, dj.iov[f].iov_len);
                            }
                            rt.stats.crc_ns.fetch_add(now_ns() - crc0, std::memory_order_relaxed);
                            rt.stats.crc_reads.fetch_add(1, std::memory_order_relaxed);
                            if (checksum != state.tiled.index->checksums.at((size_t) dj.pos)) {
                                throw std::runtime_error(format(
                                    "MoE expert CRC mismatch: %s, expert %d",
                                    state.tiled.path.c_str(), dj.expert));
                            }
                            rt.note_crc_verified(layer_idx, dj.expert);
                        } else {
                            rt.stats.crc_skipped.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    if (rt.verify_slot_enabled() &&
                        !rt.verify_slot_bytes(state.tiled.path, off, dj.iov, (int) dj.n_fam)) {
                        throw std::runtime_error("shared-pf-pool: fallback expert slot verification failed");
                    }
                    for (size_t f = 0; f < dj.n_fam; ++f) {
                        auto * pair = (int32_t *) dj.routes[f]->data + 2 * dj.logical_slot;
                        pair[0] = dj.fds[f];
                        pair[1] = dj.offs[f];
                    }
                    notify_ready(dj.logical_slot);
                }
                const size_t n_fb = fb_jobs.size();
                total.n += (int) n_fb;
                total.bytes += n_fb * expert_bytes;
                total.pread_bytes += n_fb * expert_bytes;
                rt.pf_delta_streamed.fetch_add((uint64_t) n_fb, std::memory_order_relaxed);
            }
        }

        if (legacy_bank_fallback && !plan.delta_misses.empty()) {
            execute_static_bank();
        }
    }
};

template <typename Runtime, typename BankPfState>
void mark_layer_complete_locked(Runtime & rt, int target, BankPfState & bp) {
    bp.complete = true;
    rt.prefill_pf_done_layer = target;
    rt.prefill_pf_done_mask.assign((size_t) rt.n_expert, 0);
    const int lim = std::min(rt.n_expert, 512);
    for (int e = 0; e < lim; ++e) {
        if (bp.ready[(size_t) e].load(std::memory_order_relaxed)) {
            rt.prefill_pf_done_mask[(size_t) e] = 1;
        }
    }
}

template <typename Runtime, typename State, typename BankPfState>
void run_shared_pf_with_steal(
        Runtime & rt,
        int target,
        shared_pf_installer<Runtime, State, BankPfState> & cur,
        bool allow_steal,
        int & stolen_target_out,
        std::unique_ptr<shared_pf_installer<Runtime, State, BankPfState>> & stolen_out,
        bool & cur_completed_early_out) {
    stolen_target_out = -1;
    stolen_out.reset();
    cur_completed_early_out = false;

    const size_t n_runs = cur.io_plan.runs.size();
    if (n_runs == 0) {
        return;
    }

    const int max_th = std::max(1, rt.env.io_threads);
    const int nth = (int) std::min<size_t>((size_t) max_th, n_runs);
    const bool can_steal = allow_steal && nth >= max_th &&
                           rt.pf_shared_routes_active && rt.pf_delta_pool_active;

    std::atomic<int> steal_state{ can_steal ? 0 : 3 }; // 0=idle, 1=preparing, 2=ready, 3=none
    std::atomic<bool> cur_completed_early{false};
    auto & cur_bp = rt.bank_pf[target & 1];

    cur.io_start_ns.store(now_ns(), std::memory_order_release);

    auto work = [&]() {
        const int slot_tid = cur.thread_count.fetch_add(1, std::memory_order_relaxed);
        const int64_t t_th0 = now_ns();
        int64_t t_th_end = t_th0;
        for (;;) {
            const size_t ridx = cur.next_run.fetch_add(1, std::memory_order_relaxed);
            if (ridx >= n_runs) break;
            try {
                cur.execute_run(ridx);
            } catch (...) {
                std::lock_guard<std::mutex> elk(cur.err_mtx);
                if (!cur.err) cur.err = std::current_exception();
            }
            t_th_end = now_ns();
            if (cur.runs_remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                cur.io_end_ns.store(t_th_end, std::memory_order_release);
                if (can_steal) {
                    bool had_err = false;
                    {
                        std::lock_guard<std::mutex> elk(cur.err_mtx);
                        had_err = (bool) cur.err;
                    }
                    if (!had_err) {
                        try {
                            cur.commit_cold_jobs_once();
                            if (cur.cf_publish_fallback.empty()) {
                                std::lock_guard<std::mutex> lk(rt.prefill_pf_mtx);
                                if (!rt.prefill_pf_stop_flag &&
                                    (rt.prefill_pf_extra_layer != target || rt.prefill_pf_extra.empty())) {
                                    mark_layer_complete_locked(rt, target, cur_bp);
                                    cur_completed_early.store(true, std::memory_order_release);
                                    rt.prefill_pf_cv.notify_all();
                                }
                            }
                        } catch (...) {
                            std::lock_guard<std::mutex> elk(cur.err_mtx);
                            if (!cur.err) cur.err = std::current_exception();
                        }
                    }
                }
            }
        }
        if (slot_tid >= 0 && slot_tid < 64) {
            cur.thread_ns[slot_tid] = t_th_end - t_th0;
        }

        if (!can_steal) {
            return;
        }

        // Cross-layer work-stealing: early-finishing threads immediately pop and execute
        // Layer L+1 (`prefill_pf_next_target`, opposite bank) while Layer L's straggler finishes.
        if (steal_state.load(std::memory_order_acquire) == 0) {
            int expected = 0;
            if (steal_state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
                bool ready_to_steal = false;
                struct steal_state_guard {
                    std::atomic<int> & state;
                    bool & ready;
                    ~steal_state_guard() {
                        state.store(ready ? 2 : 3, std::memory_order_release);
                    }
                } guard{ steal_state, ready_to_steal };
                try {
                    bool had_err = false;
                    {
                        std::lock_guard<std::mutex> elk(cur.err_mtx);
                        had_err = (bool) cur.err;
                    }
                    int next_t = -1;
                    std::vector<int32_t> next_req;
                    std::vector<uint32_t> next_prio;
                    if (!had_err) {
                        std::lock_guard<std::mutex> lk(rt.prefill_pf_mtx);
                        const bool no_extra_for_cur =
                            (rt.prefill_pf_extra_layer != target || rt.prefill_pf_extra.empty());
                        if (!rt.prefill_pf_stop_flag && no_extra_for_cur &&
                            rt.prefill_pf_next_target >= 0 &&
                            rt.prefill_pf_next_target < (int) rt.layers.size() &&
                            (rt.prefill_pf_next_target & 1) != (target & 1) &&
                            rt.layers[(size_t) rt.prefill_pf_next_target].enabled &&
                            !rt.prefill_pf_next_req.empty()) {
                            next_t = rt.prefill_pf_next_target;
                            next_req = std::move(rt.prefill_pf_next_req);
                            rt.prefill_pf_next_req.clear();
                            next_prio = std::move(rt.prefill_pf_next_prio);
                            rt.prefill_pf_next_prio.clear();
                            rt.prefill_pf_next_target = -1;
                            auto & bp_next = rt.bank_pf[next_t & 1];
                            bp_next.reset_for_layer(next_t, rt.n_expert);
                            for (int32_t e : next_req) {
                                if (e >= 0 && e < rt.n_expert) {
                                    bp_next.planned[(size_t) e] = 1;
                                }
                            }
                            rt.prefill_pf_cv.notify_all();
                        }
                    }
                    if (next_t >= 0) {
                        stolen_target_out = next_t;
                        const size_t next_il = (size_t) next_t;
                        const int next_bank = rt.effective_pf_delta_bank(next_il);
                        const int32_t next_dgid = (next_il < rt.pf_delta_layer_group.size())
                            ? rt.pf_delta_layer_group[next_il] : -1;
                        auto & bp_next = rt.bank_pf[next_t & 1];
                        auto nb = std::make_unique<shared_pf_installer<Runtime, State, BankPfState>>(
                            rt, rt.layers[next_il], next_il, next_bank, next_dgid, &bp_next,
                            /*may_sync_dsp=*/false);
                        try {
                            std::vector<typename Runtime::pending_install> next_pending;
                            next_pending.reserve(next_req.size());
                            for (int32_t e : next_req) {
                                if (e >= 0 && e < rt.n_expert &&
                                    !bp_next.ready[(size_t) e].load(std::memory_order_relaxed)) {
                                    next_pending.push_back({ e, e, {}, 0 });
                                }
                            }
                            if (!next_pending.empty()) {
                                const int64_t tp0 = rt.env.prefill_profile ? now_ns() : 0;
                                const uint64_t gen = rt.pf_chunk_gen.load(std::memory_order_acquire);
                                const int32_t cur_slot = nb->begin_layer(gen);
                                nb->snapshot_decode_state();
                                nb->plan_layer(next_pending, cur_slot, next_prio.empty() ? nullptr : &next_prio);
                                nb->execute_in_place_hits();
                                nb->prepare_fused_io();
                                if (rt.env.prefill_profile && tp0 > 0) {
                                    nb->prep_ns = now_ns() - tp0;
                                }
                                if (!nb->io_plan.runs.empty() && !nb->legacy_bank_fallback) {
                                    nb->io_start_ns.store(now_ns(), std::memory_order_release);
                                    ready_to_steal = true;
                                    rt.pf_io_telemetry.record_steal();
                                }
                            }
                        } catch (...) {
                            std::lock_guard<std::mutex> elk(nb->err_mtx);
                            nb->err = std::current_exception();
                        }
                        stolen_out = std::move(nb);
                    }
                } catch (...) {
                    ready_to_steal = false;
                    std::lock_guard<std::mutex> elk(cur.err_mtx);
                    if (!cur.err) cur.err = std::current_exception();
                }
            }
        }
        while (steal_state.load(std::memory_order_acquire) == 1) {
            std::this_thread::yield();
        }
        if (steal_state.load(std::memory_order_acquire) == 2 && stolen_out) {
            auto & nb = *stolen_out;
            const size_t n_next_runs = nb.io_plan.runs.size();
            const int n_tid = nb.thread_count.fetch_add(1, std::memory_order_relaxed);
            const int64_t tn0 = now_ns();
            int64_t tn_end = tn0;
            for (;;) {
                const size_t ridx = nb.next_run.fetch_add(1, std::memory_order_relaxed);
                if (ridx >= n_next_runs) break;
                try {
                    nb.execute_run(ridx);
                } catch (...) {
                    std::lock_guard<std::mutex> elk(nb.err_mtx);
                    if (!nb.err) nb.err = std::current_exception();
                }
                tn_end = now_ns();
                if (nb.runs_remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    nb.io_end_ns.store(tn_end, std::memory_order_release);
                    bool nb_err = false;
                    {
                        std::lock_guard<std::mutex> elk(nb.err_mtx);
                        nb_err = (bool) nb.err;
                    }
                    if (!nb_err && stolen_target_out >= 0) {
                        try {
                            nb.commit_cold_jobs_once();
                            if (nb.cf_publish_fallback.empty()) {
                                std::lock_guard<std::mutex> lk(rt.prefill_pf_mtx);
                                if (!rt.prefill_pf_stop_flag &&
                                    (rt.prefill_pf_extra_layer != stolen_target_out || rt.prefill_pf_extra.empty())) {
                                    mark_layer_complete_locked(rt, stolen_target_out, rt.bank_pf[stolen_target_out & 1]);
                                    rt.prefill_pf_cv.notify_all();
                                }
                            }
                        } catch (...) {
                            std::lock_guard<std::mutex> elk(nb.err_mtx);
                            if (!nb.err) nb.err = std::current_exception();
                        }
                    }
                }
            }
            if (n_tid >= 0 && n_tid < 64) {
                nb.thread_ns[n_tid] = tn_end - tn0;
            }
        }
    };

    if (nth > 1 && rt.io_pool.run(nth, work)) {
        // ran on io_pool
    } else {
        work();
    }
    if (cur.io_end_ns.load(std::memory_order_acquire) == 0) {
        cur.io_end_ns.store(now_ns(), std::memory_order_release);
    }
    if (stolen_out && stolen_out->io_start_ns.load(std::memory_order_acquire) > 0 &&
        stolen_out->io_end_ns.load(std::memory_order_acquire) == 0) {
        stolen_out->io_end_ns.store(now_ns(), std::memory_order_release);
    }
    cur_completed_early_out = cur_completed_early.load(std::memory_order_acquire);
}

} // namespace

llama_moe_slot_runtime::impl::install_timing llama_moe_slot_runtime::impl::install_pending_shared_pf(
        layer_state & state, const std::vector<pending_install> & pending,
        bank_pf_state * pf_ready_dst,
        const std::vector<uint32_t> * expert_priority,
        bool allow_dsp_sync) {
    const size_t il = (size_t) (&state - layers.data());
    const int bank_id = effective_pf_delta_bank(il);
    const int32_t dgid = (il < pf_delta_layer_group.size()) ? pf_delta_layer_group[il] : -1;
    const uint64_t cur_gen = pf_chunk_gen.load(std::memory_order_acquire);

    shared_pf_installer<impl, layer_state, bank_pf_state> inst(
        *this, state, il, bank_id, dgid, pf_ready_dst, allow_dsp_sync);
    const int32_t delta_cursor_start = inst.begin_layer(cur_gen);
    inst.snapshot_decode_state();
    inst.plan_layer(pending, delta_cursor_start, expert_priority);
    inst.execute_in_place_hits();
    inst.prepare_fused_io();
    if (!inst.io_plan.runs.empty()) {
        int ignored_stolen = -1;
        std::unique_ptr<shared_pf_installer<impl, layer_state, bank_pf_state>> ignored_next;
        bool ignored_early = false;
        run_shared_pf_with_steal(
            *this, (int) il, inst, /*allow_steal=*/false,
            ignored_stolen, ignored_next, ignored_early);
    }
    inst.finalize_fused_io();
    return inst.total;
}


void llama_moe_slot_runtime::impl::drain_prefill_workers(bool invalidate_pf) {
    prefill_warm_drain();
    prefill_pf_drain(invalidate_pf);
}



std::vector<int32_t> llama_moe_slot_runtime::impl::build_prefill_pf_request(
        int target,
        const ggml_tensor * lookahead_pred,
        int n_used_row,
        int n_rows,
        size_t pack_bytes,
        bool sort_by_hotness,
        std::vector<uint32_t> * priority_out) {
    std::vector<int32_t> req;
    if (priority_out) {
        priority_out->clear();
    }
    if (lookahead_pred) {
        std::vector<int32_t> pf_ids;
        read_i32_ids(lookahead_pred, pf_ids);
        const int pf_k = std::max(1, (int) lookahead_pred->ne[0]);
        const int pf_rows = std::max(1, (int) lookahead_pred->ne[1]);
        std::vector<uint32_t> pf_score((size_t) n_expert, 0);
        for (int r = 0; r < pf_rows; ++r) {
            const size_t base = (size_t) r * (size_t) pf_k;
            for (int k = 0; k < pf_k && base + (size_t) k < pf_ids.size(); ++k) {
                const int32_t e = pf_ids[base + (size_t) k];
                if (e >= 0 && e < n_expert) {
                    const uint32_t w = (k < n_used_row) ? (uint32_t) (n_used_row - k) : 1u;
                    pf_score[(size_t) e] += w;
                }
            }
        }

        // Keep pure current-chunk lookahead scores for `high_conf` overflow
        // gating BEFORE merging prior-chunk heavy-hitter frequencies, so
        // historical experts fill available HTP-shadow budget without ever
        // overflowing `raw_cap` onto the exposed critical path.
        const std::vector<uint32_t> lookahead_only_score = pf_score;
        if (n_rows >= 256 && target >= 0 && target < (int) layers.size() &&
            !layers[(size_t) target].pf_prev_chunk_freq.empty()) {
            llama_moe::prefill_io::merge_prev_chunk_hot_scores(
                pf_score, layers[(size_t) target].pf_prev_chunk_freq, n_rows);
        }
        if (priority_out) {
            *priority_out = pf_score;
        }

        // Separate predicted experts already resident in target's decode window
        // (RAM hits copied at ~25 GB/s in parallel with UFS via ram_hit_pool, costing
        // zero UFS bandwidth) from true UFS-miss candidates. Exempting RAM hits from
        // the UFS shadow budget keeps UFS 100% utilized on warm multi-chunk prefills!
        std::vector<int32_t> ram_hits;
        std::vector<int32_t> ufs_cands;
        ufs_cands.reserve((size_t) n_expert);
        bool check_ram_hit = false;
        if (target >= 0 && target < (int) layers.size()) {
            const auto & tgt = layers[(size_t) target];
            auto probe_ctx = make_prefill_dec_ram_hit_ctx(tgt, /*window_mode=*/false);
            if (pf_shared_routes_active) {
                probe_ctx.hybrid_prefill_reuse = false;
                probe_ctx.feature_enabled      = true;
            }
            const bool eligible = llama_moe::prefill_dec_ram_hit_eligible(probe_ctx);
            const bool disjoint_managed = (tgt.manager != nullptr) && !tgt.dec_overlaps_prefill;
            check_ram_hit = llama_moe::prefill_io::should_exempt_dec_ram_hits_from_pf_cap(
                eligible,
                tgt.dec_warmed_once.load(std::memory_order_acquire),
                pf_shared_routes_active,
                disjoint_managed);
        }
        if (check_ram_hit) {
            auto & tgt = layers[(size_t) target];
            std::lock_guard<std::mutex> lk(tgt.mutex);
            auto ram_hit_ctx = make_prefill_dec_ram_hit_ctx(tgt, /*window_mode=*/false);
            if (pf_shared_routes_active) {
                ram_hit_ctx.hybrid_prefill_reuse = false;
                ram_hit_ctx.feature_enabled      = true;
            }
            ram_hits.reserve((size_t) n_expert);
            for (int32_t e = 0; e < n_expert; ++e) {
                if (pf_score[(size_t) e] == 0) continue;
                const bool excl_ok = !ram_hit_ctx.hybrid_prefill_reuse ||
                    (e < 512 && tgt.pf_exclusive_resident[(size_t) e].load(std::memory_order_acquire) != 0);
                const bool is_hit = excl_ok && llama_moe::resolve_prefill_dec_ram_hit_slot(
                    ram_hit_ctx, e, [&](int32_t slot) { return tgt.window_slot_backed(slot); }) >= 0;
                if (is_hit) {
                    ram_hits.push_back(e);
                } else {
                    ufs_cands.push_back(e);
                }
            }
        } else {
            for (int32_t e = 0; e < n_expert; ++e) {
                if (pf_score[(size_t) e] > 0) {
                    ufs_cands.push_back(e);
                }
            }
        }

        const double mult = env.prefill_pf_budget_mult;
        int pf_cap = (int) ufs_cands.size();
        if (mult > 0.0) {
            // Estimate how many UFS experts can load in the shadow of target's HTP
            // compute (using per-layer-class GDN/Full-Attn + L=1 shadow EMA).
            // Capping UFS candidates to the highest-confidence experts covering
            // that shadow keeps HTP 100% overlapped while slashing false-positive UFS reads.
            const bool tgt_rec = target >= 0 && (uint32_t) target < model.hparams.n_layer &&
                                 model.hparams.is_recurrent((uint32_t) target);
            const double htp_ns = pf_htp_shadow.query(
                target, first_moe_layer, tgt_rec, (double) n_rows * 40000.0);
            const int64_t npe_raw = pf_ema_ns_per_exp.load(std::memory_order_relaxed);
            const double npe_ns = (npe_raw > 0)
                ? (double) npe_raw
                : std::max(50000.0, (double) (pack_bytes ? pack_bytes : 1048576u) / 3.5);
            const double max_cap = (double) std::max<size_t>(16, ufs_cands.size());
            const double raw_cap = (htp_ns / std::max(npe_ns, 10000.0)) * mult;
            const double clamped_cap = std::clamp(raw_cap, 16.0, max_cap);
            pf_cap = (int) std::ceil(clamped_cap);
            if (n_rows < 128) {
                pf_cap = std::min(pf_cap, 32);
            } else {
                // For medium/large prefill chunks (>=128 tokens), keep genuinely
                // high-confidence current-chunk UFS predictions even beyond the
                // HTP-shadow `raw_cap` while preventing widened-topK padding
                // false positives and historical fallbacks from overflowing `raw_cap`.
                int high_conf = 0;
                const uint32_t min_score =
                    llama_moe::prefill_io::compute_prefill_high_conf_min_score(n_rows, pf_k, n_used_row);
                for (int32_t e : ufs_cands) {
                    if (lookahead_only_score[(size_t) e] >= min_score) {
                        ++high_conf;
                    }
                }
                pf_cap = std::max(pf_cap, high_conf);
            }
        } else if (n_rows < 128) {
            pf_cap = std::min(pf_cap, 32);
        }
        // Always rank UFS candidates by descending frequency/lookahead score (deterministic
        // ascending expert_id tie-break) even when `ufs_cands.size() <= pf_cap`, so
        // `plan_shared_prefill_layer()` admits the hottest heavy hitters into empty Decode
        // cache slots first (downstream UFS I/O still sorts all jobs by physical offset).
        auto score_cmp = [&](int32_t a, int32_t b) {
            if (pf_score[(size_t) a] != pf_score[(size_t) b]) {
                return pf_score[(size_t) a] > pf_score[(size_t) b];
            }
            return a < b;
        };
        if ((int) ufs_cands.size() > pf_cap) {
            std::partial_sort(ufs_cands.begin(), ufs_cands.begin() + pf_cap, ufs_cands.end(), score_cmp);
            ufs_cands.resize((size_t) pf_cap);
        } else if (ufs_cands.size() > 1) {
            std::sort(ufs_cands.begin(), ufs_cands.end(), score_cmp);
        }
        req.reserve(ram_hits.size() + ufs_cands.size());
        req.insert(req.end(), ram_hits.begin(), ram_hits.end());
        req.insert(req.end(), ufs_cands.begin(), ufs_cands.end());
        if (sort_by_hotness) {
            std::sort(req.begin(), req.end(), [&](int32_t a, int32_t b) {
                if (pf_score[(size_t) a] != pf_score[(size_t) b]) {
                    return pf_score[(size_t) a] > pf_score[(size_t) b];
                }
                return a < b;
            });
        }
    } else {
        const int pf_all_rows = prefill_prefetch_all_rows_effective();
        if (llama_moe_slot_runtime::should_prefill_prefetch_all(n_rows, pf_all_rows)) {
            req.resize((size_t) n_expert);
            for (int32_t e = 0; e < n_expert; ++e) {
                req[(size_t) e] = e;
            }
            if (priority_out && target >= 0 && target < (int) layers.size()) {
                *priority_out = llama_moe::snapshot_prev_chunk_priority(
                    layers[(size_t) target].pf_prev_chunk_freq, n_expert);
            }
        }
    }
    return req;
}



void llama_moe_slot_runtime::impl::prefill_pf_ensure_started() {
    if (prefill_pf_worker.joinable()) {
        return;
    }
    prefill_pf_stop_flag = false;
    prefill_pf_worker = std::thread([this]() {
        moe_configure_io_worker_thread("moe-pf-pf", env.pin_non_prime, env.io_nice);
        for (;;) {
            int target = -1;
            std::vector<int32_t> req;
            std::vector<uint32_t> req_prio;
            bool is_extra = false;
            {
                std::unique_lock<std::mutex> lk(prefill_pf_mtx);
                prefill_pf_cv.wait(lk, [&]() {
                    return prefill_pf_stop_flag ||
                           prefill_pf_target >= 0 ||
                           (prefill_pf_extra_layer >= 0 && !prefill_pf_extra.empty()) ||
                           (prefill_pf_next_target >= 0 && !prefill_pf_next_req.empty());
                });
                if (prefill_pf_stop_flag) {
                    return;
                }
                prefill_pf_busy = true;
                if (prefill_pf_target >= 0) {
                    target = prefill_pf_target;
                    req = std::move(prefill_pf_req);
                    prefill_pf_req.clear();
                    req_prio = std::move(prefill_pf_req_prio);
                    prefill_pf_req_prio.clear();
                    prefill_pf_target = -1;
                } else if (prefill_pf_extra_layer >= 0 && !prefill_pf_extra.empty()) {
                    target = prefill_pf_extra_layer;
                    req = std::move(prefill_pf_extra);
                    prefill_pf_extra.clear();
                    req_prio = std::move(prefill_pf_extra_prio);
                    prefill_pf_extra_prio.clear();
                    prefill_pf_extra_layer = -1;
                    is_extra = true;
                } else if (prefill_pf_next_target >= 0 && !prefill_pf_next_req.empty()) {
                    target = prefill_pf_next_target;
                    req = std::move(prefill_pf_next_req);
                    prefill_pf_next_req.clear();
                    req_prio = std::move(prefill_pf_next_prio);
                    prefill_pf_next_prio.clear();
                    prefill_pf_next_target = -1;
                    auto & bp = bank_pf[target & 1];
                    bp.reset_for_layer(target, n_expert);
                    for (int32_t e : req) {
                        if (e >= 0 && e < n_expert) {
                            bp.planned[(size_t) e] = 1;
                        }
                    }
                    prefill_pf_cv.notify_all();
                }
            }
            if (target >= 0 && target < (int) layers.size() && layers[(size_t) target].enabled && !req.empty()) {
                const bool use_steal_shared_pf =
                    pf_shared_routes_active && pf_delta_pool_active && !prefill_split_active();
                if (use_steal_shared_pf) {
                    using installer_t = shared_pf_installer<impl, layer_state, bank_pf_state>;
                    std::unique_ptr<installer_t> pre_stolen;
                    auto run_shared_list = [&](int tgt, const std::vector<int32_t> & ids,
                                               const std::vector<uint32_t> * prio,
                                               int & stolen_t, std::unique_ptr<installer_t> & stolen_inst,
                                               bool & early_done) {
                        auto & tgt_bp = bank_pf[tgt & 1];
                        std::vector<pending_install> plist;
                        plist.reserve(ids.size());
                        for (int32_t e : ids) {
                            if (e >= 0 && e < n_expert &&
                                !tgt_bp.ready[(size_t) e].load(std::memory_order_relaxed)) {
                                plist.push_back({ e, e, {}, 0 });
                            }
                        }
                        if (plist.empty()) {
                            return;
                        }
                        const size_t il = (size_t) tgt;
                        const int bank_id = effective_pf_delta_bank(il);
                        const int32_t dgid = (il < pf_delta_layer_group.size()) ? pf_delta_layer_group[il] : -1;
                        installer_t inst(*this, layers[il], il, bank_id, dgid, &tgt_bp,
                                         /*may_sync_dsp=*/false);
                        const int64_t tp0 = env.prefill_profile ? now_ns() : 0;
                        const uint64_t cur_gen = pf_chunk_gen.load(std::memory_order_acquire);
                        const int32_t cursor0 = inst.begin_layer(cur_gen);
                        inst.snapshot_decode_state();
                        inst.plan_layer(plist, cursor0, prio);
                        inst.execute_in_place_hits();
                        inst.prepare_fused_io();
                        if (env.prefill_profile && tp0 > 0) {
                            inst.prep_ns = now_ns() - tp0;
                        }
                        const bool allow_steal = !pf_delta_single_bank_requested.load(std::memory_order_acquire);
                        run_shared_pf_with_steal(*this, tgt, inst, allow_steal,
                                                 stolen_t, stolen_inst, early_done);
                        inst.finalize_fused_io();
                    };

                    auto record_bp_error = [&](int tgt, bank_pf_state & err_bp, const char * tag, const char * what) {
                        moe_log("%s: target=%d what=%s", tag, tgt, what);
                        std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                        err_bp.failed = true;
                        err_bp.error_msg = what;
                        // Abort any queued L+1 prefetch so the worker stops hammering a
                        // failing delta pool or dead DSP session.
                        prefill_pf_next_target = -1;
                        prefill_pf_next_req.clear();
                        prefill_pf_next_prio.clear();
                    };

                    auto record_bp_needs_main_sync = [&](int tgt, bank_pf_state & sync_bp, const char * tag) {
                        moe_log("%s: target=%d deferring delta ext_prepare to main thread", tag, tgt);
                        std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                        sync_bp.needs_main_sync = true;
                        prefill_pf_next_target = -1;
                        prefill_pf_next_req.clear();
                        prefill_pf_next_prio.clear();
                    };

                    while (target >= 0) {
                        auto & bp = bank_pf[target & 1];
                        int stolen_target = -1;
                        std::unique_ptr<installer_t> next_stolen;
                        bool completed_early = false;

                        if (pre_stolen) {
                            try {
                                pre_stolen->finalize_fused_io();
                            } catch (const pf_delta_needs_main_sync &) {
                                record_bp_needs_main_sync(target, bp, "prefill-pf-steal-defer");
                            } catch (const std::exception & ex) {
                                record_bp_error(target, bp, "prefill-pf-steal-error", ex.what());
                            } catch (...) {
                                record_bp_error(target, bp, "prefill-pf-steal-error", "unknown exception");
                            }
                            pre_stolen.reset();
                        } else if (!req.empty()) {
                            try {
                                run_shared_list(target, req, req_prio.empty() ? nullptr : &req_prio,
                                                stolen_target, next_stolen, completed_early);
                            } catch (const pf_delta_needs_main_sync &) {
                                record_bp_needs_main_sync(target, bp, "prefill-pf-defer");
                            } catch (const std::exception & ex) {
                                record_bp_error(target, bp, "prefill-pf-error", ex.what());
                            } catch (...) {
                                record_bp_error(target, bp, "prefill-pf-error", "unknown exception");
                            }
                            req.clear();
                            req_prio.clear();
                        }

                        if (stolen_target >= 0 && !bp.failed && !bp.needs_main_sync) {
                            if (!completed_early) {
                                std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                                mark_layer_complete_locked(*this, target, bp);
                                prefill_pf_cv.notify_all();
                            }
                            target = stolen_target;
                            pre_stolen = std::move(next_stolen);
                            continue;
                        }

                        bool advanced_to_stolen = false;
                        for (;;) {
                            std::vector<int32_t> more;
                            std::vector<uint32_t> more_prio;
                            {
                                std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                                if (!bp.failed && !bp.needs_main_sync &&
                                    prefill_pf_extra_layer == target && !prefill_pf_extra.empty()) {
                                    more = std::move(prefill_pf_extra);
                                    prefill_pf_extra.clear();
                                    more_prio = std::move(prefill_pf_extra_prio);
                                    prefill_pf_extra_prio.clear();
                                    prefill_pf_extra_layer = -1;
                                } else {
                                    if ((bp.failed || bp.needs_main_sync) && prefill_pf_extra_layer == target) {
                                        prefill_pf_extra.clear();
                                        prefill_pf_extra_prio.clear();
                                        prefill_pf_extra_layer = -1;
                                    }
                                    mark_layer_complete_locked(*this, target, bp);
                                    if (prefill_pf_target < 0 &&
                                        (prefill_pf_extra_layer < 0 || prefill_pf_extra.empty()) &&
                                        (prefill_pf_next_target < 0 || prefill_pf_next_req.empty())) {
                                        prefill_pf_busy = false;
                                    }
                                    break;
                                }
                            }
                            if (!more.empty()) {
                                int extra_stolen = -1;
                                std::unique_ptr<installer_t> extra_stolen_inst;
                                bool extra_completed_early = false;
                                try {
                                    run_shared_list(target, more, more_prio.empty() ? nullptr : &more_prio,
                                                    extra_stolen, extra_stolen_inst, extra_completed_early);
                                } catch (const pf_delta_needs_main_sync &) {
                                    record_bp_needs_main_sync(target, bp, "prefill-pf-extra-defer");
                                } catch (const std::exception & ex) {
                                    record_bp_error(target, bp, "prefill-pf-extra-error", ex.what());
                                } catch (...) {
                                    record_bp_error(target, bp, "prefill-pf-extra-error", "unknown exception");
                                }
                                if (extra_stolen >= 0 && !bp.failed && !bp.needs_main_sync) {
                                    if (!extra_completed_early) {
                                        std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                                        mark_layer_complete_locked(*this, target, bp);
                                        prefill_pf_cv.notify_all();
                                    }
                                    target = extra_stolen;
                                    pre_stolen = std::move(extra_stolen_inst);
                                    advanced_to_stolen = true;
                                    break;
                                }
                            }
                        }
                        if (advanced_to_stolen) {
                            continue;
                        }
                        prefill_pf_cv.notify_all();
                        target = -1;
                    }
                    continue;
                }
                auto & bp = bank_pf[target & 1];
                const std::vector<uint32_t> * req_prio_ptr = req_prio.empty() ? nullptr : &req_prio;
                try {
                    std::vector<pending_install> pf_pending;
                    pf_pending.reserve(req.size());
                    for (int32_t e : req) {
                        if (e >= 0 && e < n_expert &&
                            !bp.ready[(size_t) e].load(std::memory_order_relaxed)) {
                            pf_pending.push_back({ e, e, {}, 0 });
                        }
                    }
                    if (!pf_pending.empty()) {
                        auto & tgt_state = layers[(size_t) target];
                        if (!is_extra && prefill_split_active() && pf_pending.size() > 64) {
                            const size_t mid = pf_pending.size() / 2;
                            std::vector<pending_install> w1(pf_pending.begin(), pf_pending.begin() + (ptrdiff_t) mid);
                            std::vector<pending_install> w2(pf_pending.begin() + (ptrdiff_t) mid, pf_pending.end());
                            install_pending(tgt_state, w1, /*window_mode=*/false, &bp, req_prio_ptr, /*allow_dsp_sync=*/false);
                            {
                                std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                                prefill_pf_cv.notify_all();
                            }
                            install_pending(tgt_state, w2, /*window_mode=*/false, &bp, req_prio_ptr, /*allow_dsp_sync=*/false);
                        } else {
                            if (pf_pending.size() > 1) {
                                std::sort(pf_pending.begin(), pf_pending.end(),
                                    [&](const pending_install & a, const pending_install & b) {
                                        return tgt_state.expert_to_pos[(size_t) a.expert] <
                                               tgt_state.expert_to_pos[(size_t) b.expert];
                                    });
                            }
                            install_pending(tgt_state, pf_pending, /*window_mode=*/false, &bp, req_prio_ptr, /*allow_dsp_sync=*/false);
                        }
                    }
                } catch (const pf_delta_needs_main_sync &) {
                    moe_log("prefill-pf-defer: target=%d deferring delta ext_prepare to main thread", target);
                    std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                    bp.needs_main_sync = true;
                    prefill_pf_next_target = -1;
                    prefill_pf_next_req.clear();
                    prefill_pf_next_prio.clear();
                } catch (const std::exception & ex) {
                    moe_log("prefill-pf-error: target=%d what=%s", target, ex.what());
                    std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                    bp.failed = true;
                    bp.error_msg = ex.what();
                    prefill_pf_next_target = -1;
                    prefill_pf_next_req.clear();
                    prefill_pf_next_prio.clear();
                } catch (...) {
                    moe_log("prefill-pf-error: target=%d unknown exception", target);
                    std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                    bp.failed = true;
                    bp.error_msg = "unknown exception";
                    prefill_pf_next_target = -1;
                    prefill_pf_next_req.clear();
                    prefill_pf_next_prio.clear();
                }
                // Drain any extra misses appended for `target` while Wave 1/2 ran before marking complete.
                for (;;) {
                    std::vector<int32_t> more;
                    std::vector<uint32_t> more_prio;
                    {
                        std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                        if (!bp.failed && !bp.needs_main_sync &&
                            prefill_pf_extra_layer == target && !prefill_pf_extra.empty()) {
                            more = std::move(prefill_pf_extra);
                            prefill_pf_extra.clear();
                            more_prio = std::move(prefill_pf_extra_prio);
                            prefill_pf_extra_prio.clear();
                            prefill_pf_extra_layer = -1;
                        } else {
                            if ((bp.failed || bp.needs_main_sync) && prefill_pf_extra_layer == target) {
                                prefill_pf_extra.clear();
                                prefill_pf_extra_prio.clear();
                                prefill_pf_extra_layer = -1;
                            }
                            bp.complete = true;
                            prefill_pf_done_layer = target;
                            prefill_pf_done_mask.assign((size_t) n_expert, 0);
                            const int lim = std::min(n_expert, 512);
                            for (int e = 0; e < lim; ++e) {
                                if (bp.ready[(size_t) e].load(std::memory_order_relaxed)) {
                                    prefill_pf_done_mask[(size_t) e] = 1;
                                }
                            }
                            if (prefill_pf_target < 0 &&
                                (prefill_pf_extra_layer < 0 || prefill_pf_extra.empty()) &&
                                (prefill_pf_next_target < 0 || prefill_pf_next_req.empty())) {
                                prefill_pf_busy = false;
                            }
                            break;
                        }
                    }
                    if (!more.empty()) {
                        try {
                            std::vector<pending_install> ep;
                            ep.reserve(more.size());
                            for (int32_t e : more) {
                                if (e >= 0 && e < n_expert &&
                                    !bp.ready[(size_t) e].load(std::memory_order_relaxed)) {
                                    ep.push_back({ e, e, {}, 0 });
                                }
                            }
                            if (!ep.empty()) {
                                auto & tgt_state = layers[(size_t) target];
                                if (ep.size() > 1) {
                                    std::sort(ep.begin(), ep.end(),
                                        [&](const pending_install & a, const pending_install & b) {
                                            return tgt_state.expert_to_pos[(size_t) a.expert] <
                                                   tgt_state.expert_to_pos[(size_t) b.expert];
                                        });
                                }
                                install_pending(tgt_state, ep, /*window_mode=*/false, &bp,
                                                more_prio.empty() ? nullptr : &more_prio, /*allow_dsp_sync=*/false);
                            }
                        } catch (const pf_delta_needs_main_sync &) {
                            moe_log("prefill-pf-extra-defer: target=%d deferring delta ext_prepare to main thread", target);
                            std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                            bp.needs_main_sync = true;
                            prefill_pf_next_target = -1;
                            prefill_pf_next_req.clear();
                            prefill_pf_next_prio.clear();
                        } catch (const std::exception & ex) {
                            moe_log("prefill-pf-extra-error: target=%d what=%s", target, ex.what());
                            std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                            bp.failed = true;
                            bp.error_msg = ex.what();
                            prefill_pf_next_target = -1;
                            prefill_pf_next_req.clear();
                            prefill_pf_next_prio.clear();
                        } catch (...) {
                            moe_log("prefill-pf-extra-error: target=%d unknown exception", target);
                            std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                            bp.failed = true;
                            bp.error_msg = "unknown exception";
                            prefill_pf_next_target = -1;
                            prefill_pf_next_req.clear();
                            prefill_pf_next_prio.clear();
                        }
                    }
                }
                prefill_pf_cv.notify_all();
            } else {
                std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                if (prefill_pf_target < 0 &&
                    (prefill_pf_extra_layer < 0 || prefill_pf_extra.empty()) &&
                    (prefill_pf_next_target < 0 || prefill_pf_next_req.empty())) {
                    prefill_pf_busy = false;
                }
                prefill_pf_cv.notify_all();
            }
        }
    });
}



void llama_moe_slot_runtime::impl::prefill_pf_drain(bool invalidate_done) {
    if (!prefill_pf_has_state.load(std::memory_order_acquire)) {
        if (invalidate_done) {
            prefill_pf_first_layer_primed = false;
            prefill_pf_l0_turn_tokens_hint.store(0, std::memory_order_release);
            reset_pf_delta_cursors();
        }
        return;
    }
    std::unique_lock<std::mutex> lk(prefill_pf_mtx);
    prefill_pf_cv.wait(lk, [&]() {
        return prefill_pf_stop_flag ||
               (!prefill_pf_busy &&
                prefill_pf_target < 0 &&
                (prefill_pf_extra_layer < 0 || prefill_pf_extra.empty()) &&
                (prefill_pf_next_target < 0 || prefill_pf_next_req.empty()));
    });
    if (invalidate_done) {
        prefill_pf_next_target = -1;
        prefill_pf_next_req.clear();
        prefill_pf_next_prio.clear();
        prefill_pf_req_prio.clear();
        prefill_pf_extra_prio.clear();
        prefill_pf_done_layer = -1;
        bank_pf[0].layer = -1;
        bank_pf[0].complete = false;
        bank_pf[0].failed = false;
        bank_pf[0].needs_main_sync = false;
        bank_pf[0].error_msg.clear();
        bank_pf[1].layer = -1;
        bank_pf[1].complete = false;
        bank_pf[1].failed = false;
        bank_pf[1].needs_main_sync = false;
        bank_pf[1].error_msg.clear();
        prefill_pf_first_layer_primed = false;
        prefill_pf_l0_turn_tokens_hint.store(0, std::memory_order_release);
        prefill_pf_has_state.store(false, std::memory_order_release);
        reset_pf_delta_cursors();
    }
}



void llama_moe_slot_runtime::impl::prefill_pf_submit(int target, std::vector<int32_t> && experts,
                                                     std::vector<uint32_t> && priority) {
    if (experts.empty() || target < 0 || target >= (int) layers.size() || !layers[(size_t) target].enabled) {
        return;
    }
    prefill_pf_ensure_started();
    const size_t n_sub = experts.size();
    {
        std::unique_lock<std::mutex> lk(prefill_pf_mtx);
        prefill_pf_cv.wait(lk, [&]() {
            return prefill_pf_stop_flag ||
                   (!prefill_pf_busy &&
                    prefill_pf_target < 0 &&
                    (prefill_pf_extra_layer < 0 || prefill_pf_extra.empty()) &&
                    (prefill_pf_next_target < 0 || prefill_pf_next_req.empty()));
        });
        if (prefill_pf_stop_flag) {
            return;
        }
        auto & bp = bank_pf[target & 1];
        bp.reset_for_layer(target, n_expert);
        for (int32_t e : experts) {
            if (e >= 0 && e < n_expert) {
                bp.planned[(size_t) e] = 1;
            }
        }
        prefill_pf_target = target;
        prefill_pf_req = std::move(experts);
        prefill_pf_req_prio = std::move(priority);
        prefill_pf_done_layer = -1;
        prefill_pf_busy = true;
        prefill_pf_has_state.store(true, std::memory_order_release);
    }
    prefill_pf_submitted.fetch_add((uint64_t) n_sub, std::memory_order_relaxed);
    prefill_pf_cv.notify_one();
}



void llama_moe_slot_runtime::impl::prefill_pf_stop() {
    {
        std::lock_guard<std::mutex> lk(prefill_pf_mtx);
        prefill_pf_stop_flag = true;
    }
    prefill_pf_cv.notify_all();
    if (prefill_pf_worker.joinable()) {
        prefill_pf_worker.join();
    }
}



void llama_moe_slot_runtime::impl::prefill_warm_ensure_started() {
    if (prefill_warm_worker.joinable()) {
        return;
    }
    prefill_warm_stop_flag = false;
    prefill_warm_worker = std::thread([this]() {
        moe_configure_io_worker_thread("moe-pf-warm", env.pin_non_prime, env.io_nice);
        for (;;) {
            int target = -1;
            std::vector<int32_t> exps;
            std::vector<int32_t> slts;
            int nrows = 0;
            bool is_tail = false;
            {
                std::unique_lock<std::mutex> lk(prefill_warm_mtx);
                prefill_warm_cv.wait(lk, [&]() { return prefill_warm_stop_flag || prefill_warm_busy; });
                if (prefill_warm_stop_flag) {
                    return;
                }
                target = prefill_warm_layer;
                exps = std::move(prefill_warm_experts);
                slts = std::move(prefill_warm_slots);
                nrows = prefill_warm_n_rows;
                is_tail = prefill_warm_is_tail;
                prefill_warm_experts.clear();
                prefill_warm_slots.clear();
            }
            if (target >= 0 && target < (int) layers.size()) {
                try {
                    warm_from_prefill(layers[(size_t) target], target, exps, slts, nrows, is_tail);
                    layers[(size_t) target].dec_warmed_once.store(true, std::memory_order_release);
                    if (nrows >= 256) {
                        layers[(size_t) target].dec_warmed_wide.store(true, std::memory_order_release);
                    }
                } catch (...) {
                }
            }
            {
                std::lock_guard<std::mutex> lk(prefill_warm_mtx);
                prefill_warm_busy = false;
                prefill_warm_active.store(false, std::memory_order_release);
            }
            prefill_warm_cv.notify_all();
        }
    });
}



void llama_moe_slot_runtime::impl::prefill_warm_drain() {
    if (!prefill_warm_active.load(std::memory_order_acquire)) {
        return;
    }
    std::unique_lock<std::mutex> lk(prefill_warm_mtx);
    prefill_warm_cv.wait(lk, [&]() { return !prefill_warm_busy; });
}



void llama_moe_slot_runtime::impl::prefill_warm_submit(int target, std::vector<int32_t> && exps, std::vector<int32_t> && slts, int nrows, bool is_tail_warm) {
    prefill_warm_ensure_started();
    {
        std::unique_lock<std::mutex> lk(prefill_warm_mtx);
        prefill_warm_cv.wait(lk, [&]() { return !prefill_warm_busy; });
        prefill_warm_layer = target;
        prefill_warm_experts = std::move(exps);
        prefill_warm_slots = std::move(slts);
        prefill_warm_n_rows = nrows;
        prefill_warm_is_tail = is_tail_warm;
        prefill_warm_busy = true;
        prefill_warm_active.store(true, std::memory_order_release);
    }
    prefill_warm_cv.notify_one();
}



void llama_moe_slot_runtime::impl::prefill_warm_stop() {
    {
        std::lock_guard<std::mutex> lk(prefill_warm_mtx);
        prefill_warm_stop_flag = true;
    }
    prefill_warm_cv.notify_all();
    if (prefill_warm_worker.joinable()) {
        prefill_warm_worker.join();
    }
}



void llama_moe_slot_runtime::impl::prewarm_init() {
    if (env.prewarm_path.empty()) {
        return;
    }
    const char * path = env.prewarm_path.c_str();
    FILE * fp = std::fopen(path, "r");
    if (!fp) {
        moe_log("prewarm: 打不开表文件 %s", path);
        return;
    }
    prewarm_table.assign(layers.size(), {});
    char buf[16384];
    int li = 0;
    int total = 0;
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
    prewarm_enabled = total > 0 && decode_window > 0;
    moe_log("prewarm: 表 %s -> %d 层 / %d 个专家, decode_window=%d, enabled=%s",
            path, li, total, (int) decode_window, prewarm_enabled ? "on" : "off");
    if (decode_window <= 0) {
        moe_log("prewarm: 窗口未开（LLAMA_MOE_DECODE_WINDOW=0），预热不会生效");
    }
    // 持久 pin：把热表钉进窗口，LRU 永不淘汰（`LLAMA_MOE_PREWARM_PIN=0` 可关）。
    // 与每步清的 protected_experts 不同，这份是常驻的。
    if (prewarm_enabled) {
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

