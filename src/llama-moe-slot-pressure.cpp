// MoE slot runtime: memory pressure controller (pressure_step), release/restore,
// slab fallback pool, and baseless global slot pool.

#include "llama-moe-slot-impl.h"

using namespace llama_moe_detail;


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
    if (ownership_group != 1) {
        return false;
    }
    return env.slab_pool && fallback_width_env() > 0;
}



void llama_moe_slot_runtime::impl::arena_family_tensors(const moe_window_arena & a, ggml_tensor * ts[4]) {
    for (int k = 0; k < 4; ++k) {
        ts[k] = nullptr;
    }
    for (const auto & e : a.entries) {
        if (e.fam >= 0 && e.fam < 4) {
            ts[e.fam] = e.t;
        }
    }
}



void llama_moe_slot_runtime::impl::set_layer_dec_pointers(size_t il, const moe_window_arena & a) {
    ggml_tensor * ts[4];
    arena_family_tensors(a, ts);
    auto & L = const_cast<llama_layer &>(model.layers[il]);
    L.ffn_gate_up_exps_dec = ts[0];
    L.ffn_gate_exps_dec    = ts[1];
    L.ffn_up_exps_dec      = ts[2];
    L.ffn_down_exps_dec    = ts[3];
}



/// 通用池 arena 复用到另一层时，张量名必须改成目标层的 prefill 名 ——
/// bind() 用 `moe_experts_entry(ggml_get_name(tensor))` 查每层专家文件，
/// 名字不对会读错的专家（这也是之前跨层池 hash 不一致的根因）。
void llama_moe_slot_runtime::impl::rename_arena_for_layer(moe_window_arena & a, size_t il) {
    const auto & L = model.layers[il];
    const ggml_tensor * pf[4] = { L.ffn_gate_up_exps, L.ffn_gate_exps,
                                  L.ffn_up_exps, L.ffn_down_exps };
    for (auto & e : a.entries) {
        if (e.fam < 0 || e.fam >= 4 || !pf[e.fam] || !e.t) continue;
        const std::string name = std::string(ggml_get_name(pf[e.fam])) + ".dec";
        ggml_set_name(e.t, name.c_str());
    }
}



size_t llama_moe_slot_runtime::impl::release_pool(size_t target_bytes) {
    const int32_t fbw = fallback_width_env();
    if (fbw <= 0 || !dynamic_window || decode_window <= 0) {
        return 0;
    }
    lookahead.drain();
    drain_prefill_workers(true);
    release_pf_delta_pool();
    const int32_t full = decode_window + prefetch_slots;
    std::vector<int32_t> cand;
    for (size_t il = 0; il < layers.size(); ++il) {
        if (!layers[il].enabled || !window_arenas[il] || fallback_active[il] ||
            layer_width[il] < full) {
            continue;
        }
        cand.push_back((int32_t) il);
    }
    if (cand.empty()) {
        return 0;
    }
    auto occ_of = [&](int32_t il) {
        int32_t n = 0;
        for (int32_t slot : layers[(size_t) il].expert_to_slot) {
            if (slot != kSlotFree) {
                ++n;
            }
        }
        return n;
    };
    // 池是通用 free list（张量名在绑定前按目标层重命名），按冷度选层。
    std::stable_sort(cand.begin(), cand.end(), [&](int32_t a, int32_t b) {
        const int32_t oa = occ_of(a), ob = occ_of(b);
        return oa != ob ? oa < ob : a > b;
    });
    struct staged {
        std::unique_ptr<moe_window_arena> active;
        std::vector<binding> bindings;
        std::vector<size_t> pack_order;
        bool pack_ok = false;
        size_t pack_base = 0, pack_stride = 0;
        std::string pack_path;
        std::unique_ptr<llama_moe::slot_manager> manager;
        std::vector<int32_t> slot_to_expert;
        std::vector<uint64_t> slot_age;
        std::vector<llama_moe::slot_manager::result> requests;
    };
    struct saved {
        std::vector<binding> bindings;
        std::vector<size_t> pack_order;
        bool pack_ok = false;
        size_t pack_base = 0, pack_stride = 0;
        std::string pack_path;
        std::vector<int> dec_bind_fams;
    };
    std::map<size_t, staged> st;
    std::map<size_t, saved> old;
    size_t net_est = 0;
    int warm_reused = 0;
    try {
        const int32_t rows_new = compute_window_max_rows_for(
                std::vector<int32_t>(layers.size(), fbw), prefetch_slots);
        for (int32_t il : cand) {
            if (net_est >= target_bytes && target_bytes > 0) break;
            if (target_bytes == 0 && !st.empty()) break;
            std::unique_ptr<moe_window_arena> a;
            if (!fallback_pool.empty()) {
                ++warm_reused;
                a = std::move(fallback_pool.back());
                fallback_pool.pop_back();
            } else {
                std::vector<int32_t> w(layers.size(), 0);
                w[(size_t) il] = fbw;
                a = moe_window_arena::create(model, env, w, prefetch_slots,
                                             (size_t) il, (size_t) il + 1, false, true);
            }
            if (!a) throw std::runtime_error("empty fallback arena");
            rename_arena_for_layer(*a, (size_t) il);
            ggml_tensor * ts[4];
            arena_family_tensors(*a, ts);
            auto & state = layers[(size_t) il];
            old[(size_t) il] = saved{ state.dec_bindings, state.dec_pack_order, state.dec_pack_ok,
                                      state.dec_pack_base, state.dec_pack_stride, state.dec_pack_path , state.dec_bind_fams};
            std::string why;
            if (!bind_decode_layer_from((size_t) il, ts, fbw, why)) {
                throw std::runtime_error(why);
            }
            auto & sc = st[(size_t) il];
            sc.active = std::move(a);
            sc.bindings = state.dec_bindings;
            sc.pack_order = state.dec_pack_order;
            sc.pack_ok = state.dec_pack_ok;
            sc.pack_base = state.dec_pack_base;
            sc.pack_stride = state.dec_pack_stride;
            sc.pack_path = state.dec_pack_path;
            const size_t capacity = (size_t) std::max(n_slots, fbw);
            sc.slot_to_expert.assign(capacity, kSlotFree);
            sc.slot_age.assign(capacity, 0);
            state.requests.resize((size_t) n_expert);
            sc.requests = state.requests;
            if (slot_manager_enabled() && decode_window > 0 && matmul_split == 0) {
                auto m = make_slot_manager((size_t) il, fbw, prefetch_slots, rows_new, why);
                if (!m) throw std::runtime_error(why);
                sc.manager = std::move(m);
            }
            net_est += window_arenas[(size_t) il]->bytes;
        }
    } catch (const std::exception & e) {
        moe_log("decode-cache: slab pool release failed: %s; keeping old window", e.what());
        for (auto & kv : old) {
            auto & state = layers[kv.first];
            state.dec_bindings = std::move(kv.second.bindings);
            state.dec_bind_fams = std::move(kv.second.dec_bind_fams);
            state.dec_pack_order = std::move(kv.second.pack_order);
            state.dec_pack_ok = kv.second.pack_ok;
            state.dec_pack_base = kv.second.pack_base;
            state.dec_pack_stride = kv.second.pack_stride;
            state.dec_pack_path = std::move(kv.second.pack_path);
        }
        for (auto & kv : st) {
            if (kv.second.active) {
                fallback_pool.push_back(std::move(kv.second.active));
            }
        }
        return 0;
    }
    if (st.empty()) {
        return 0;
    }
    const size_t before = window_bytes;
    size_t freed = 0;
    for (auto & kv : st) {
        const size_t il = kv.first;
        auto & sc = kv.second;
        set_layer_dec_pointers(il, *sc.active);
        drop_layer_state_locked(il);
        auto & state = layers[il];
        state.dec_bindings = std::move(sc.bindings);
        state.dec_pack_order = std::move(sc.pack_order);
        state.dec_pack_ok = sc.pack_ok;
        state.dec_pack_base = sc.pack_base;
        state.dec_pack_stride = sc.pack_stride;
        state.dec_pack_path = std::move(sc.pack_path);
        state.slot_to_expert = std::move(sc.slot_to_expert);
        state.slot_age = std::move(sc.slot_age);
        state.requests = std::move(sc.requests);
        if (sc.manager) state.manager = std::move(sc.manager);
        layer_width[il] = fbw;
        state.window_width = fbw;
        state.window_start = 0;
        layer_arena[il] = -2;
        freed += window_arenas[il] ? window_arenas[il]->bytes : 0;
        window_arenas[il].reset();
        fallback_active[il] = std::move(sc.active);
        if (il < layer_generation.size()) ++layer_generation[il];
    }
    recompute_window_bytes();
    ++window_generation;
    compute_window_max_rows();
    resolve_live_union_rows();   // 释放/恢复不改物理宽度：live-union 行数需按当前容量重算
    lookahead.window_mode = prefetch_slots > 0;
    moe_log("decode-cache: slab-pool release %d layer(s) (warm_reused=%d) to %d slots, %.2f MiB freed",
            (int) st.size(), warm_reused, (int) fbw,
            (before > window_bytes ? before - window_bytes : 0) / 1024.0 / 1024.0);
    return before > window_bytes ? before - window_bytes : 0;
}



size_t llama_moe_slot_runtime::impl::restore_pool(size_t target_bytes) {
    const int32_t full = decode_window + prefetch_slots;
    // 单层完整窗口字节数（用于 target_bytes 的“逐步恢复”切片）。
    size_t unit = 0;
    for (size_t il = 0; il < layers.size(); ++il) {
        if (window_arenas[il]) { unit = window_arenas[il]->bytes; break; }
    }
    std::vector<size_t> todo;
    size_t acc = 0;
    for (size_t il = 0; il < layers.size(); ++il) {
        if (!fallback_active[il]) continue;
        if (target_bytes > 0 && !todo.empty() && acc >= target_bytes) break;
        todo.push_back(il);
        acc += unit;
    }
    if (todo.empty()) {
        return 0;
    }
    struct staged {
        std::unique_ptr<moe_window_arena> full;
        std::vector<binding> bindings;
        std::vector<size_t> pack_order;
        bool pack_ok = false;
        size_t pack_base = 0, pack_stride = 0;
        std::string pack_path;
        std::unique_ptr<llama_moe::slot_manager> manager;
        std::vector<int32_t> slot_to_expert;
        std::vector<uint64_t> slot_age;
        std::vector<llama_moe::slot_manager::result> requests;
    };
    struct saved_l {
        std::vector<binding> bindings;
        std::vector<size_t> pack_order;
        bool pack_ok = false;
        size_t pack_base = 0, pack_stride = 0;
        std::string pack_path;
        std::vector<int> dec_bind_fams;
    };
    std::map<size_t, staged> st;
    std::map<size_t, saved_l> old;
    try {
        const int32_t rows_new = compute_window_max_rows_for(
                std::vector<int32_t>(layers.size(), decode_window), prefetch_slots);
        for (size_t il : todo) {
            std::vector<int32_t> w(layers.size(), 0);
            w[il] = full;
            auto a = moe_window_arena::create(model, env, w, prefetch_slots, il, il + 1, false, true);
            if (!a) throw std::runtime_error("empty restore arena");
            ggml_tensor * ts[4];
            arena_family_tensors(*a, ts);
            auto & state = layers[il];
            old[il] = saved_l{ state.dec_bindings, state.dec_pack_order, state.dec_pack_ok,
                               state.dec_pack_base, state.dec_pack_stride, state.dec_pack_path , state.dec_bind_fams};
            std::string why;
            if (!bind_decode_layer_from(il, ts, full, why)) throw std::runtime_error(why);
            auto & sc = st[il];
            sc.full = std::move(a);
            sc.bindings = state.dec_bindings;
            sc.pack_order = state.dec_pack_order;
            sc.pack_ok = state.dec_pack_ok;
            sc.pack_base = state.dec_pack_base;
            sc.pack_stride = state.dec_pack_stride;
            sc.pack_path = state.dec_pack_path;
            const size_t capacity = (size_t) std::max(n_slots, full);
            sc.slot_to_expert.assign(capacity, kSlotFree);
            sc.slot_age.assign(capacity, 0);
            state.requests.resize((size_t) n_expert);
            sc.requests = state.requests;
            if (slot_manager_enabled() && decode_window > 0 && matmul_split == 0) {
                auto m = make_slot_manager(il, full, prefetch_slots, rows_new, why);
                if (!m) throw std::runtime_error(why);
                sc.manager = std::move(m);
            }
        }
    } catch (const std::exception & e) {
        moe_log("decode-cache: slab pool restore failed: %s; keeping fallback windows", e.what());
        for (auto & kv : old) {
            auto & state = layers[kv.first];
            state.dec_bindings = std::move(kv.second.bindings);
            state.dec_bind_fams = std::move(kv.second.dec_bind_fams);
            state.dec_pack_order = std::move(kv.second.pack_order);
            state.dec_pack_ok = kv.second.pack_ok;
            state.dec_pack_base = kv.second.pack_base;
            state.dec_pack_stride = kv.second.pack_stride;
            state.dec_pack_path = std::move(kv.second.pack_path);
        }
        return 0;
    }
    const size_t before = window_bytes;
    for (auto & kv : st) {
        const size_t il = kv.first;
        auto & sc = kv.second;
        set_layer_dec_pointers(il, *sc.full);
        drop_layer_state_locked(il);
        auto & state = layers[il];
        state.dec_bindings = std::move(sc.bindings);
        state.dec_pack_order = std::move(sc.pack_order);
        state.dec_pack_ok = sc.pack_ok;
        state.dec_pack_base = sc.pack_base;
        state.dec_pack_stride = sc.pack_stride;
        state.dec_pack_path = std::move(sc.pack_path);
        state.slot_to_expert = std::move(sc.slot_to_expert);
        state.slot_age = std::move(sc.slot_age);
        state.requests = std::move(sc.requests);
        if (sc.manager) state.manager = std::move(sc.manager);
        layer_width[il] = full;
        state.window_width = full;
        state.window_start = 0;
        layer_arena[il] = (int32_t) il;
        window_arenas[il] = std::move(sc.full);
        fallback_pool.push_back(std::move(fallback_active[il]));
        if (il < layer_generation.size()) ++layer_generation[il];
    }
    // 安全阀：pool 缓存总大小上限（默认 512 MiB），超了就把最久未用的缓存放掉。
    size_t pool_bytes_total = 0;
    for (auto & a : fallback_pool) if (a) pool_bytes_total += a->bytes;
    const size_t pool_cap = (size_t) 512 << 20;
    while (pool_bytes_total > pool_cap && !fallback_pool.empty()) {
        pool_bytes_total -= fallback_pool.back()->bytes;
        fallback_pool.pop_back();
    }
    // 池深度上限：避免多轮释放不同层时池无限增长（fds/mmaps）。
    if (pool_target_depth > 0) {
        while ((int32_t) fallback_pool.size() > pool_target_depth) {
            fallback_pool.pop_back();
        }
    }
    recompute_window_bytes();
    ++window_generation;
    compute_window_max_rows();
    resolve_live_union_rows();   // 释放/恢复不改物理宽度：live-union 行数需按当前容量重算
    lookahead.window_mode = prefetch_slots > 0;
    moe_log("decode-cache: slab-pool restore %d layer(s), %.2f MiB active",
            (int) st.size(), window_bytes / 1024.0 / 1024.0);
    return before < window_bytes ? window_bytes - before : 0;
}



/// 运行期把池扩到 target 深度（用于压力接近前的预扩，避免首次 release 新分配）。
size_t llama_moe_slot_runtime::impl::grow_pool_to(int32_t target) {
    if (!pool_enabled() || target <= (int32_t) fallback_pool.size()) return 0;
    const int32_t fbw = fallback_width_env();
    if (fbw <= 0) return 0;
    int ref = -1;
    for (size_t il = 0; il < layers.size(); ++il) {
        if (layers[il].enabled) { ref = (int) il; break; }
    }
    if (ref < 0) return 0;
    std::vector<int32_t> w(layers.size(), 0);
    w[(size_t) ref] = fbw;
    size_t added = 0;
    while ((int32_t) fallback_pool.size() < target) {
        try {
            auto a = moe_window_arena::create(model, env, w, prefetch_slots,
                                              (size_t) ref, (size_t) ref + 1, false, true);
            if (!a) break;
            added += a->bytes;
            fallback_pool.push_back(std::move(a));
        } catch (...) { break; }
    }
    if (added) recompute_window_bytes();
    return added;
}



/// 按预算（MB）自动计算池深度：先建 1 个测大小，再按 budget 建满。
void llama_moe_slot_runtime::impl::prealloc_pool_budget(int32_t budget_mb) {
    if (budget_mb <= 0 || !pool_enabled()) return;
    const int32_t fbw = fallback_width_env();
    if (fbw <= 0) return;
    int ref = -1;
    for (size_t il = 0; il < layers.size(); ++il) {
        if (layers[il].enabled) { ref = (int) il; break; }
    }
    if (ref < 0) return;
    std::vector<int32_t> w(layers.size(), 0);
    w[(size_t) ref] = fbw;
    size_t one = 0;
    try {
        auto a = moe_window_arena::create(model, env, w, prefetch_slots,
                                          (size_t) ref, (size_t) ref + 1, false, true);
        if (!a) return;
        one = a->bytes;
        fallback_pool.push_back(std::move(a));
    } catch (const std::exception & e) {
        moe_log("decode-cache: pool budget prealloc failed: %s", e.what());
        return;
    }
    const size_t budget = (size_t) budget_mb << 20;
    int32_t count = (int32_t) std::min<size_t>(64, std::max<size_t>(1, budget / std::max<size_t>(1, one)));
    for (int32_t i = 1; i < count; ++i) {
        try {
            auto a = moe_window_arena::create(model, env, w, prefetch_slots,
                                              (size_t) ref, (size_t) ref + 1, false, true);
            if (!a) break;
            fallback_pool.push_back(std::move(a));
        } catch (...) { break; }
    }
    recompute_window_bytes();
    size_t pool_bytes = 0;
    for (auto & a : fallback_pool) if (a) pool_bytes += a->bytes;
    moe_log("decode-cache: slab pool budget %d MB -> %zu x %d slots, %.2f MiB",
            (int) budget_mb, fallback_pool.size(), (int) fbw, pool_bytes / 1024.0 / 1024.0);
}



/// P2 pool 预分配（通用 free list）：初始化建 N 个 24-slot 通用 window；
/// 使用时按目标层重命名张量，bind() 就能查到正确的每层专家文件。
void llama_moe_slot_runtime::impl::prealloc_pool_generic(int32_t count) {
    if (count <= 0 || !pool_enabled()) return;
    const int32_t fbw = fallback_width_env();
    if (fbw <= 0) return;
    int ref = -1;
    for (size_t il = 0; il < layers.size(); ++il) {
        if (layers[il].enabled) { ref = (int) il; break; }
    }
    if (ref < 0) return;
    auto fam_ptr = [&](size_t il, int k) -> const ggml_tensor * {
        const auto & L = model.layers[il];
        switch (k) {
            case 0: return L.ffn_gate_up_exps;
            case 1: return L.ffn_gate_exps;
            case 2: return L.ffn_up_exps;
            default: return L.ffn_down_exps;
        }
    };
    for (size_t il = 0; il < layers.size(); ++il) {
        if (!layers[il].enabled) continue;
        for (int k = 0; k < 4; ++k) {
            const ggml_tensor * a = fam_ptr((size_t) ref, k);
            const ggml_tensor * b = fam_ptr(il, k);
            if ((a == nullptr) != (b == nullptr)) {
                moe_log("decode-cache: pool disabled: layer %zu family %d presence differs", il, k);
                return;
            }
            if (!a) continue;
            if (a->type != b->type || a->ne[0] != b->ne[0] || a->ne[1] != b->ne[1]) {
                moe_log("decode-cache: pool disabled: layer %zu family %d shape differs", il, k);
                return;
            }
        }
    }
    std::vector<int32_t> w(layers.size(), 0);
    w[(size_t) ref] = fbw;
    try {
        for (int32_t i = 0; i < count; ++i) {
            auto a = moe_window_arena::create(model, env, w, prefetch_slots,
                                              (size_t) ref, (size_t) ref + 1, false, true);
            if (!a) break;
            fallback_pool.push_back(std::move(a));
        }
    } catch (const std::exception & e) {
        moe_log("decode-cache: pool prealloc failed: %s", e.what());
    }
    recompute_window_bytes();
    size_t pool_bytes = 0;
    for (auto & a : fallback_pool) if (a) pool_bytes += a->bytes;
    moe_log("decode-cache: slab pool prealloc %zu x %d slots, %.2f MiB",
            fallback_pool.size(), (int) fbw, pool_bytes / 1024.0 / 1024.0);
}



size_t llama_moe_slot_runtime::impl::release_with_fallback(size_t target_bytes) {
    if (pool_enabled()) {
        return release_pool(target_bytes);
    }
    const int32_t fbw = fallback_width_env();
    if (fbw <= 0 || !dynamic_window || decode_window <= 0) {
        return 0;
    }
    lookahead.drain();
    drain_prefill_workers(true);
    release_pf_delta_pool();
    const int32_t full = decode_window + prefetch_slots;
    std::vector<int32_t> cand;
    for (int32_t g = 0; g < (int32_t) window_arenas.size(); ++g) {
        if (!window_arenas[(size_t) g]) {
            continue;
        }
        bool any_fb = false;
        for (size_t il = group_begin(g); il < group_end(g); ++il) {
            if (layers[il].enabled && layer_width[il] >= full) {
                any_fb = true;
                break;
            }
        }
        if (any_fb) {
            cand.push_back(g);
        }
    }
    if (cand.empty()) {
        return 0;
    }
    auto occ_of = [&](int32_t g) {
        int32_t n = 0;
        for (size_t il = group_begin(g); il < group_end(g); ++il) {
            if (!layers[il].enabled) {
                continue;
            }
            for (int32_t slot : layers[il].expert_to_slot) {
                if (slot != kSlotFree) {
                    ++n;
                }
            }
        }
        return n;
    };
    std::stable_sort(cand.begin(), cand.end(), [&](int32_t a, int32_t b) {
        const int32_t oa = occ_of(a), ob = occ_of(b);
        if (oa != ob) {
            return oa < ob;
        }
        return a > b;
    });
    std::vector<char> chosen(layers.size(), 0);
    size_t net_est = 0;
    int32_t n_groups = 0;
    for (int32_t g : cand) {
        if ((size_t) n_groups + 1 >= cand.size()) {
            break;                       // 至少留一组满窗
        }
        if (target_bytes > 0 && net_est >= target_bytes) {
            break;
        }
        if (target_bytes == 0 && n_groups >= 1) {
            break;
        }
        const size_t ob = window_arenas[(size_t) g]->bytes;
        size_t nb = 0;
        for (size_t il = group_begin(g); il < group_end(g); ++il) {
            if (!layers[il].enabled) {
                continue;
            }
            const double cur = std::max(1, layer_width[il]);
            nb += (size_t) (ob * (double) std::min<int32_t>(fbw, (int32_t) cur) / cur);
        }
        net_est += ob > nb ? ob - nb : 0;
        for (size_t il = group_begin(g); il < group_end(g); ++il) {
            if (layers[il].enabled) {
                chosen[il] = 1;
            }
        }
        ++n_groups;
    }
    if (n_groups == 0) {
        return 0;
    }
    std::vector<int32_t> widths(layers.size(), 0);
    for (size_t il = 0; il < layers.size(); ++il) {
        if (!layers[il].enabled) {
            continue;
        }
        widths[il] = chosen[il] ? std::max(1, fbw - prefetch_slots)
                                : std::max(1, layer_width[il] - prefetch_slots);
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
    if (!dynamic_window || decode_window <= 0) {
        return 0;
    }
    const int32_t full = decode_window + prefetch_slots;
    std::vector<int32_t> widths(layers.size(), 0);
    bool any = false;
    for (size_t il = 0; il < layers.size(); ++il) {
        if (!layers[il].enabled) {
            continue;
        }
        widths[il] = decode_window;
        if (layer_width[il] < full) {
            any = true;
        }
    }
    if (!any) {
        return 0;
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
// Test-only: identical physical reduction at a synchronized pressure callback.
int64_t llama_moe_slot_runtime::impl::reclaim_growth_pages(int count, bool experimental) {
    lookahead.drain();
    drain_prefill_workers(true);
    release_pf_delta_pool();
    chunk_paging_refresh();
    const int before = chunk_pool_alive;
    if (experimental && before != 24) throw std::runtime_error("expected 24 growth backings before pressure");
    struct page {
        int idx, hot = 0, warm = 0, live = 0;
        uint64_t age = 0;
        bool eligible = true;
        std::vector<std::pair<int,int>> bindings;
    };
    std::vector<page> pages;
    for (size_t i = 0; i < chunk_pool.size(); ++i) {
        auto & pc = chunk_pool[i];
        if (!pc.buf || !pc.slots || !pc.slots->bindings) continue;
        page v{(int)i, 0, 0, 0, 0, true, {}};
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
                    const int c = reclaim_classes.empty() ? 0 : reclaim_classes[(size_t)il*n_expert+e];
                    ++v.live; v.hot += c == 2; v.warm += c == 1; v.age += st.slot_age[(size_t)slot];
                }
            }
        }
        if (v.eligible && !v.bindings.empty()) pages.push_back(std::move(v));
    }
    std::sort(pages.begin(),pages.end(),[](const page & a,const page & b) {
        return std::tie(a.hot,a.warm,a.live,a.age,a.idx)<std::tie(b.hot,b.warm,b.live,b.age,b.idx);
    });
    if (experimental && pages.size() < (size_t)count) throw std::runtime_error("too few eligible physical growth backings");
    int moved=0, dropped=0, hot=0, warm=0;
    size_t freed=0;
    for (int i=0;i<count && (size_t)i<pages.size();++i) {
        auto & v=pages[(size_t)i];
        hot+=v.hot; warm+=v.warm;
        for (auto binding : v.bindings) {
            int il=binding.first, g=binding.second;
            auto & st=layers[(size_t)il];
            std::lock_guard<std::mutex> lock(st.mutex);
            for (int off=0;off<st.k8_group_width;++off) {
                int src=g*st.k8_group_width+off, e=st.slot_to_expert[(size_t)src];
                if (e<0) continue;
                if (reclaim_experiment!="mixed-keep" || !reclaim_classes[(size_t)il*n_expert+e]) {++dropped; continue;}
                // Use only base peers, so subsequent victim releases cannot undo the move.
                int dst=-1;
                for (int s=0;s<pager->base_slots();++s) {
                    const int r=st.slot_to_expert[(size_t)s];
                    if (r==kSlotFree && st.claim_physical_slot(s)) {dst=s; break;}
                    if (r>=0 && !st.pinned_experts[(size_t)r] && !st.protected_experts[(size_t)r] &&
                        !reclaim_classes[(size_t)il*n_expert+r] &&
                        (dst<0 || st.slot_age[(size_t)s]<st.slot_age[(size_t)dst])) dst=s;
                }
                if (dst<0) {++dropped; continue;}
                int old=st.slot_to_expert[(size_t)dst];
                clear_legacy_pf_fresh(st, dst, old >= 0);
                if (old>=0) {st.expert_to_slot[(size_t)old]=kSlotFree; ++dropped;}
                auto & ents=window_arenas[(size_t)il]->k8_entries;
                const auto & rgrp = chunk_pool_groups[(size_t) pool_group_of((size_t) il)];
                for (size_t f=0;f<ents.size();++f) {
                    const auto stride=rgrp.slot_bytes[f];
                    memcpy((char*)ents[f].peers[(size_t)(dst/st.k8_group_width)]->data+(dst%st.k8_group_width)*stride,
                           (char*)ents[f].peers[(size_t)g]->data+off*stride,stride);
                }
                prewarm_placed.erase(std::remove_if(prewarm_placed.begin(),prewarm_placed.end(),
                    [&](const prewarm_place & p){return p.layer==il && p.slot==dst;}),prewarm_placed.end());
                const bool src_fresh = (size_t) src < st.slot_pf_fresh.size() && st.slot_pf_fresh[(size_t) src] != 0;
                clear_legacy_pf_fresh(st, src, false);
                if (src_fresh) {
                    if (st.slot_pf_fresh.size() < st.slot_to_expert.size()) {
                        st.slot_pf_fresh.resize(st.slot_to_expert.size(), 0);
                    }
                    st.slot_pf_fresh[(size_t) dst] = 1;
                }
                st.slot_to_expert[(size_t)dst]=e; st.expert_to_slot[(size_t)e]=dst;
                st.slot_age[(size_t)dst]=st.slot_age[(size_t)src]; st.slot_to_expert[(size_t)src]=kSlotFree;
                ++moved;
            }
            if (!k8_release_pool_chunk(il,g)) {
                if (experimental) throw std::runtime_error("experimental unbind failed");
                return freed;
            }
        }
        if (chunk_pool_ledger.free.empty() || chunk_pool_ledger.free.back()!=v.idx)
            throw std::runtime_error("wrong free backing");
        const size_t n=trim_chunk_pool_one(v.idx);
        if (!n) {
            if (experimental) throw std::runtime_error("experimental physical trim failed");
            return freed;
        }
        freed+=n;
    }
    if (moved > 0 || dropped > 0 || freed > 0) {
        mark_all_stage2_tables_dirty();
    }
    chunk_pool_target=chunk_pool_alive;
    sync_pool_group_targets_to_alive();
    sync_pool_pager_budget();
    reclaim_finished=experimental;
    moe_log("reclaim-experiment mode=%s before=%d after=%d bytes=%zu moved=%d dropped=%d hot=%d warm=%d",
            reclaim_experiment.c_str(),before,chunk_pool_alive,freed,moved,dropped,hot,warm);
    return (int64_t)freed;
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
        // Top up one chunk at a layer boundary, before I/O workers reserve slots.
        if (global_slots->available() < packed_reserve_slots) grow_packed_chunk(now_ns());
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
bool llama_moe_slot_runtime::impl::allocate_packed_chunk(packed_chunk & chunk) {
    if (!direct_buft) {
        chunk.data.reset(new (std::nothrow) uint8_t[packed_chunk_bytes]);
        return bool(chunk.data);
    }
    if (direct_growth_failed) return false;
    chunk.buffer.reset(ggml_backend_buft_alloc_buffer(direct_buft, packed_chunk_bytes));
    if (!chunk.buffer) {
        ++packed_backing_failures;
        return false;
    }
    ggml_backend_buffer_set_usage(chunk.buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const auto procs = lookup_fixedva_procs(chunk.buffer.get());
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



void llama_moe_slot_runtime::impl::grow_packed_chunk(int64_t locked) {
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
            allocated = allocate_packed_chunk(inserted->second);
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



bool llama_moe_slot_runtime::impl::acquire_packed_slot(llama_moe::global_slot_pool::location & loc, int64_t locked) {
    if (!global_slots->available()) grow_packed_chunk(locked);
    return global_slots->acquire(loc);
}



bool llama_moe_slot_runtime::impl::reserve_direct_read(direct_read & read, struct iovec * iov, size_t count, bool allow_growth) {
    size_t bytes = 0;
    for (size_t i = 0; i < count; ++i) {
        if (iov[i].iov_len > packed_stride - bytes) return false;
        bytes += iov[i].iov_len;
    }
    std::lock_guard<std::mutex> lock(packed_mutex);
    // Only demand callbacks may prepare a new DSP mapping. Prefetch can
    // run concurrently with DSP execution and uses existing chunks.
    if (allow_growth) {
        if (!acquire_packed_slot(read.loc, now_ns())) return false;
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
        uint32_t crc = 0;
        for (size_t i = 0; i < count; ++i) crc = llama_moe_expert_crc32(crc, spans[i].iov_base, spans[i].iov_len);
        if (crc != tiled.index->checksums.at((size_t) expert_pos)) return result::discarded;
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
        if (!acquire_packed_slot(loc, locked)) return false;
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
    if (direct_growth_failed && synchronized) {
        direct_growth_failed = false;
        for (auto it = packed_chunks.begin(); it != packed_chunks.end();) {
            if (!it->second.quarantined) { ++it; continue; }
            const auto buf = it->second.buffer.get();
            const auto procs = lookup_fixedva_procs(buf);
            if (procs.ext_unmap && procs.ext_unmap(buf)) {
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
            if (!procs.ext_unmap || !procs.ext_unmap(buf)) {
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
        if (paging_quarantined_bytes) return 0;
        const int64_t reserve_kb = std::max<int64_t>((int64_t) high_mb + std::max(0, need_mb),
                env.chunk_grow_high_mb()) * 1024;
        if (avail_kb < std::max(reserve_kb, chunk_paging_grow_floor_kb) +
                (int64_t) ((suspended_base_bytes + 1023) / 1024)) {
            pressure_high_since_us = 0;
            return 0;
        }
        if (!pressure_high_since_us) pressure_high_since_us = now;
        if (now - pressure_high_since_us < (int64_t) std::max(0, cooldown_ms) * 1000) return 0;
        lookahead.drain();
        drain_prefill_workers(true);
        layer_width = suspended_layer_width;
        decode_window = suspended_decode_window;
        prefetch_slots = suspended_prefetch;
        window_max_rows = suspended_rows;
        chunk_paging = true;
        try {
            restore_layer_window_layout();
            build_arenas();
            std::string why;
            if (!bind_decode_tensors(why)) throw std::runtime_error(why);
            init_chunk_paging(true);
            init_chunk_pool(reserve_kb);
        } catch (const std::exception & e) {
            drop_decode_window_locked();
            pager.reset();
            chunk_paging = false;
            pressure_high_since_us = 0;
            moe_log("chunk-paging: bank retained after restore failure: %s", e.what());
            return 0;
        }
        lookahead.enabled = suspended_prefetch > 0;
        lookahead.window_mode = true;
        if (lookahead.enabled) {
            lookahead.read_n = lookahead_configured_read_n;
        }
        configure_adaptive_lookahead(lookahead.enabled ? lookahead.depth : 0);
        suspended_layer_width.clear();
        pressure_full_bytes = current_pressure_target();
        pressure_restore_chunks = 0;
        pressure_high_since_us = 0;
        ++window_generation;
        moe_log("chunk-paging: restored from shared bank, mapped=%zu", chunk_paging_mapped_bytes);
        return -(int64_t) chunk_paging_mapped_bytes;
    }
    if (chunk_pool_share_slots && !was_window) return 0;
    if (pressure_full_bytes == 0) pressure_full_bytes = current_pressure_target();
    const long avail_mb = avail_kb / 1024;
    if (!reclaim_experiment.empty()) {
        if (reclaim_finished || avail_mb >= low_mb) return 0;
        if (was_window) release_pf_delta_pool();
        return was_window ? reclaim_growth_pages(4, true) : 0;
    }
    const int64_t cooldown_us = (int64_t) std::max(0, cooldown_ms) * 1000;
    if (global_pressure) {
        // A quarantined backing remains mapped. Do not discard further
        // residents in this context after the backend has refused an unmap.
        if (!was_window || !chunk_pool_ledger.quarantined.empty() ||
                decode_active.load(std::memory_order_relaxed)) return 0;
        if (avail_mb < low_mb) {
            release_pf_delta_pool();
            pressure_high_since_us = 0;
            const int64_t deficit_kb = (int64_t) low_mb * 1024 - avail_kb;
            size_t reclaimable = 0;
            if (!chunk_pool_groups.empty()) {
                for (const auto & grp : chunk_pool_groups) {
                    const size_t cb = grp.chunk_bytes > 0 ? grp.chunk_bytes : chunk_paging_chunk_bytes;
                    reclaimable += (size_t) std::max(0, grp.alive - grp.floor) * cb;
                }
            } else {
                reclaimable = (size_t) std::max(0, chunk_pool_alive - chunk_pool_floor) * chunk_paging_chunk_bytes;
            }
            if (default_global && shared_bank && !pf_delta_pool_active && deficit_kb > (int64_t) (reclaimable / 1024)) {
                const size_t mapped = chunk_paging_mapped_bytes;
                suspended_base_bytes = mapped - chunk_pool_bytes;
                suspended_layer_width = layer_width;
                suspended_decode_window = decode_window;
                suspended_prefetch = prefetch_slots;
                suspended_rows = window_max_rows;
                drop_decode_window_locked();
                lookahead.enabled = false;
                pager.reset();
                chunk_paging = false;
                was_window = false;
                chunk_paging_mapped_bytes = 0;
                moe_log("chunk-paging: switched to shared bank, prior mapped=%zu", mapped);
                return (int64_t) (mapped - std::min(mapped, paging_quarantined_bytes));
            }
            chunk_pool_target = chunk_pool_alive;
            sync_pool_group_targets_to_alive();
            sync_pool_pager_budget();
            if (now < pressure_next_release_us || chunk_pool_alive <= chunk_pool_floor) return 0;
            pressure_next_release_us = now + cooldown_us;
            const auto freed = chunk_pool_ledger.free.empty() ? reclaim_growth_pages(1, false) : trim_chunk_pool_one();
            chunk_pool_target = chunk_pool_alive;
            sync_pool_group_targets_to_alive();
            sync_pool_pager_budget();
            if (freed) ++pressure_restore_chunks;
            return freed;
        }
        if (avail_mb < (int64_t)high_mb + std::max(0, need_mb)) {
            pressure_high_since_us = 0;
            return 0;
        }
        if (chunk_pool_target >= chunk_paging_pool_chunks_eff) return 0;
        if (!pressure_high_since_us) pressure_high_since_us = now;
        if (now - pressure_high_since_us < cooldown_us || now < pressure_next_restore_us) return 0;
        if (!pressure_restore_chunks) {
            // Restore the ordinary demand-growth allowance without mapping
            // spare pages that were never resident before pressure.
            chunk_pool_target = chunk_paging_pool_chunks_eff;
            restore_pool_group_targets_full();
            sync_pool_pager_budget();
            return 0;
        }
        const int32_t grow_gid = select_group_for_target_grow();
        if (grow_gid < 0) return 0;
        ++chunk_pool_target;
        ++chunk_pool_groups[(size_t) grow_gid].target;
        const auto added = restore_chunk_pool_one(((int64_t) high_mb + std::max(0, need_mb)) * 1024, grow_gid);
        if (!added) {
            --chunk_pool_target;
            --chunk_pool_groups[(size_t) grow_gid].target;
        } else {
            --pressure_restore_chunks;
        }
        sync_pool_pager_budget();
        pressure_next_restore_us = now + cooldown_us;
        return -(int64_t)added;
    }
    // paging：window_bytes 是配置全窗口径（不随 chunk 增删变），恢复判据要用电
    // 当前实际映射字节，否则释放后永远看不到"低于满额"。
    const size_t current_bytes = chunk_paging ? chunk_paging_mapped_bytes : window_bytes;
    // 压力接近但还没到 low：若池深度不足，先在余量还在时预扩，保证真正
    // release 时零新分配（否则第一次会退化成分配 small window）。
    const long prelow = low_mb + pool_prelow_mb;
    if (avail_mb >= low_mb && avail_mb < prelow && pool_target_depth > (int32_t) fallback_pool.size() &&
        now >= pressure_next_pregrow_us) {
        const size_t added = grow_pool_to(pool_target_depth);
        if (added > 0) {
            pressure_next_pregrow_us = now + cooldown_us;
            if (moe_resize_profile()) {
                moe_profile_log("{\"ev\":\"slab-pool-pregrow\",\"bytes_alloc\":%zu,"
                                "\"pool\":%zu,\"window_bytes\":%zu,\"generation\":%llu}",
                                added, fallback_pool.size(), window_bytes,
                                (unsigned long long) window_generation);
            }
            return 0;
        }
    }
    // ── P2 统一水位判定 ────────────────────────────────────────────────
    // chunk paging 开时，**释放与增长共用 chunk_pager::decide()**（纯函数），
    // 而不是这里各写一套阈值。这样：
    //   - 不会"一边释放一边增长"（decide 里释放判定先于增长判定）；
    //   - 外部 low_mb 保留为**覆盖口子**：它只抬高释放下限，不影响增长阈值；
    //   - 内存紧张时即使有 shortage 也不增长（增长同样受 decide 管）。
    // 非 paging 路径完全不变（还是走下面的 low_mb/high_mb）。
    if (chunk_paging && pager) {
        const bool pool_mode = chunk_paging_pool_chunks_eff > 0;
        const int32_t full_budget = chunk_paging_full_budget_chunks > 0
                ? chunk_paging_full_budget_chunks : pager->budget();
        int32_t shortage_sum = 0;
        for (int32_t pl = 0; pl < pager->n_layers(); ++pl) {
            shortage_sum += pager->pending_shortage(pl);
        }
        llama_moe::chunk_pager::decide_input di;
        di.memavail_kb  = avail_kb;
        di.shortage_sum = shortage_sum;
        di.resident     = pager->resident_chunks();
        di.budget       = pool_mode ? pager->budget() : full_budget;
        di.base_total   = pager->n_layers() * pager->base_chunks();
        di.can_grow     = pager->has_absent_any() && !chunk_paging_alloc_blocked;
        di.override_low_kb = (int64_t) low_mb * 1024;   // 外部覆盖
        di.last_dir     = chunk_paging_last_dir;
        llama_moe::chunk_pager::watermarks wm = chunk_paging_watermarks;
        if (!chunk_paging_watermarks_explicit && !pool_mode) {
            // 未显式配置 SHRINK_LOW_MB / GROW_HIGH_MB 时直接遵从调用方水位，
            // 避免 16 GB 大模型默认 1536/3072 MiB 把正常低余量误判为持续受压。
            wm.shrink_low_kb = (int64_t) low_mb * 1024;
            wm.grow_high_kb  = (int64_t) high_mb * 1024;
            if (chunk_paging_prealloc) {
                wm.grow_needs_shortage = false;
            }
        }
        if (!wm.valid()) {
            wm = llama_moe::chunk_pager::watermarks{};
        }
        const auto d = llama_moe::chunk_pager::decide(di, wm);
        const int64_t low_eff_kb = std::max(wm.shrink_low_kb, di.override_low_kb);
        // P1：恢复必须同时满足内部增长水位和调用方保留量（high_mb + need_mb），
        // 并给下一个 chunk 留出映射空间；全部用 64 位 KiB 计算。
        const bool restore_watermark_ok = llama_moe::pressure_restore_watermark_ok(
                avail_kb, wm.grow_high_kb, high_mb, need_mb,
                (int64_t) ((chunk_paging_chunk_bytes + 1023) / 1024));
        // P1：显式池的物理映射量与 pager 的逻辑常驻量不是一回事。初始池所有
        // growth backing 都在 free 栈上时 resident == base_total，不能因此拒绝
        // trim；反过来 trim 后逻辑预算缩到 base，也不能阻止物理池恢复。
        llama_moe::pool_pressure_action pool_action = llama_moe::pool_pressure_action::hold;
        if (pool_mode) {
            llama_moe::pool_pressure_state ps;
            ps.alive          = chunk_pool_alive;
            ps.target         = chunk_pool_target;
            ps.floor          = chunk_pool_floor;
            ps.free_entries   = chunk_pool_ledger.free.size();
            ps.trim_enabled   = chunk_paging_pool_trim;
            ps.decode_active  = decode_active.load(std::memory_order_relaxed) != 0;
            ps.alloc_blocked  = chunk_paging_alloc_blocked;
            pool_action = llama_moe::decide_pool_pressure(avail_kb < low_eff_kb,
                    restore_watermark_ok, ps);
        }
        // 可观测性：统一判据生效后，实际释放下限 = max(shrink_low, 调用方 low_mb)。
        // 若两者不一致，说明**实际行为与调用方期望不同**（例如调用方传 800 MB
        // 但 SHRINK_LOW_MB 是 1536 → 会在 1536 就释放，比调用方想的更早）。
        // 这行只做解释，不改逻辑；每次 pressure_step 最多打一次，避免刷屏。
        {
            if (!chunk_paging_low_override_logged && low_eff_kb != di.override_low_kb) {
                chunk_paging_low_override_logged = true;
                moe_log("chunk-paging: release threshold uses max(SHRINK_LOW_MB=%lld, "
                        "caller low_mb=%lld) = %lld MB; caller asked for %d MB but the "
                        "unified watermark is stricter (set LLAMA_MOE_CHUNK_SHRINK_LOW_MB=%d "
                        "to match the caller)",
                        (long long) (wm.shrink_low_kb / 1024),
                        (long long) (di.override_low_kb / 1024), (long long) (low_eff_kb / 1024),
                        (int) low_mb, (int) low_mb);
            }
        }
        if (chunk_paging_trace && d.v != llama_moe::chunk_pager::verdict::hold) {
            moe_profile_log("{\"ev\":\"chunk-paging-watermark\",\"decision\":\"%s\","
                    "\"memavail_kb\":%lld,\"shortage\":%d,\"resident\":%d,\"budget\":%d,"
                    "\"base_total\":%d,\"grow_high_kb\":%lld,\"shrink_low_kb\":%lld,"
                    "\"override_low_kb\":%lld}",
                    d.name(), (long long) avail_kb, (int) shortage_sum, (int) di.resident,
                    (int) di.budget, (int) di.base_total, (long long) wm.grow_high_kb,
                    (long long) wm.shrink_low_kb, (long long) di.override_low_kb);
        }
        chunk_paging_last_dir = d.dir;
        // 释放与恢复各自按自己的截止时间放行（llama_moe::pressure_time_gate）：
        // 旧代码用 release 时钟放行释放、成功后却只推 restore 时钟 → 连续
        // 低水位回调会在同一 cooldown 内反复释放；增长分支读的又是 release
        // 时钟 → 刚收缩完就能绕过刚设置的恢复等待期。hold / 冷却中直接返回。
        bool want_release = d.v == llama_moe::chunk_pager::verdict::free_one;
        bool want_restore = d.v == llama_moe::chunk_pager::verdict::grow_one &&
                current_bytes < pressure_full_bytes && restore_watermark_ok;
        if (pool_mode) {
            // 物理池动作优先：free 栈还有空闲 backing 时只 trim，不需要解除
            // 逻辑绑定；只有 free 栈耗尽才让 pager 选一个可回收的常驻 chunk。
            if (pool_action == llama_moe::pool_pressure_action::trim_one) {
                want_release = true;
                want_restore = false;
            } else if (pool_action == llama_moe::pool_pressure_action::restore_one) {
                want_release = false;
                want_restore = true;
            } else if (pool_action == llama_moe::pool_pressure_action::unbind_logical) {
                want_release = d.v == llama_moe::chunk_pager::verdict::free_one;
                want_restore = false;
            } else {
                want_release = false;
                want_restore = false;
            }
        }
        llama_moe::pressure_gate_state gate_state;
        gate_state.next_release_us = pressure_next_release_us;
        gate_state.next_restore_us = pressure_next_restore_us;
        const auto gate = llama_moe::pressure_time_gate(now, gate_state,
                want_release, want_restore);
        if (gate == llama_moe::pressure_gate::release) {
            pressure_high_since_us = 0;
            size_t freed = 0;
            if (pool_mode) {
                if (pool_action == llama_moe::pool_pressure_action::trim_one) {
                    // target 保持不变：压力回落后 restore 分支要把这些 backing
                    // 重新映射回来。trim_chunk_pool_one 自己会 sync 逻辑预算。
                    freed = trim_chunk_pool_one();
                } else {
                    if (!chunk_paging_pool_dormant) {
                        (void) chunk_paging_free_next();
                    }
                    freed = trim_chunk_pool_one();
                }
            } else {
                const int64_t t_rel = now_ns();
                const size_t deficit_bytes = low_eff_kb > avail_kb
                        ? (size_t) (low_eff_kb - avail_kb) * 1024 : 0;
                int32_t n_freed = 0;
                for (;;) {
                    const size_t one = chunk_paging_free_next();
                    if (one == 0) break;
                    freed += one;
                    ++n_freed;
                    if (deficit_bytes == 0 || freed >= deficit_bytes) break;
                }
                if (n_freed > 0) {
                    // Cancel any pending progressive boot and tighten both pager and
                    // runtime budgets to current resident count so neither progressive
                    // boot nor subsequent decode ticks re-allocate freed chunks (thrash).
                    if (progressive_boot.pending()) {
                        progressive_boot.cancel();
                    }
                    chunk_paging_budget_chunks = pager->resident_chunks();
                    pager->set_budget(chunk_paging_budget_chunks);
                    const double rel_ms = (now_ns() - t_rel) / 1e6;
                    moe_log("chunk-paging: pressure-shrink %d chunk(s), %.2f MiB freed in %.1f ms (%.2f ms/chunk), resident=%d/%d",
                            (int) n_freed, freed / 1024.0 / 1024.0, rel_ms, rel_ms / n_freed,
                            (int) pager->resident_chunks(), (int) full_budget);
                }
            }
            if (freed > 0) {
                if (progressive_boot.pending()) {
                    progressive_boot.cancel();
                }
                // 成功收缩：下一次释放要等 cooldown；恢复从"现在"起算等待期，
                // 不允许紧接着的增长绕过去。
                llama_moe::pressure_note_release(gate_state, now, cooldown_us);
                llama_moe::pressure_note_restore(gate_state, now, cooldown_us);
                pressure_next_release_us = gate_state.next_release_us;
                pressure_next_restore_us = gate_state.next_restore_us;
                if (moe_resize_profile()) {
                    moe_profile_log("{\"ev\":\"chunk-paging-shrink\",\"reason\":\"shrink_lowmem\","
                            "\"memavail_kb\":%lld,\"freed\":%zu,\"resident\":%d}",
                            (long long) avail_kb, freed, (int) pager->resident_chunks());
                }
                return (int64_t) freed;
            }
            // 没有可释放的 chunk：释放尝试也算一次映射决策，按 cooldown 节流，
            // 避免每个回调都去扫一遍页表；不动 restore 时钟。
            llama_moe::pressure_note_release(gate_state, now, cooldown_us);
            pressure_next_release_us = gate_state.next_release_us;
            return 0;
        }
        if (gate == llama_moe::pressure_gate::hold) {
            // 判据要求变更但仍在冷却：本轮**不做任何映射变更**（既不释放也不
            // 增长）。只保留函数尾部的空闲池 trim（不动 chunk 常驻数）。
            pressure_high_since_us = 0;
        }
        if (gate == llama_moe::pressure_gate::restore) {
            // 恢复一个 chunk：只认 restore 时钟（上面的 gate 已校验）。
            const size_t target = restore_step_mb > 0 ? ((size_t) restore_step_mb << 20) : 0;
            size_t alloc = 0;
            if (pool_mode) {
                // restore_watermark_ok 已同时核对内部水位和调用方 high+need；
                // 池恢复不再经过 pager 预算（trim 后预算可能已缩到 base）。
                alloc = restore_chunk_pool_one(
                        ((int64_t) high_mb + std::max(0, need_mb)) * 1024);
            } else {
                const int64_t t_grow = now_ns();
                const int64_t floor_kb = std::max(wm.grow_high_kb,
                        ((int64_t) high_mb + std::max(0, need_mb)) * 1024);
                const int64_t chunk_kb = (int64_t) ((chunk_paging_chunk_bytes + 1023) / 1024);
                const int32_t prev_budget = pager->budget();
                pager->set_budget(full_budget);
                int32_t n_alloc = 0;
                for (;;) {
                    if (n_alloc > 0) {
                        if (target > 0 && alloc >= target) break;
                        const long cur_avail = pressure_read_avail_kb();
                        if (cur_avail < 0 || cur_avail - chunk_kb < floor_kb) break;
                    }
                    const size_t one = chunk_paging_alloc_next();
                    if (one == 0) break;
                    alloc += one;
                    ++n_alloc;
                }
                if (n_alloc > 0) {
                    if (pager->resident_chunks() < full_budget) {
                        pager->set_budget(pager->resident_chunks());
                    }
                    const double grow_ms = (now_ns() - t_grow) / 1e6;
                    moe_log("chunk-paging: pressure-grow %d chunk(s), %.2f MiB allocated in %.1f ms (%.2f ms/chunk), resident=%d/%d",
                            (int) n_alloc, alloc / 1024.0 / 1024.0, grow_ms, grow_ms / n_alloc,
                            (int) pager->resident_chunks(), (int) full_budget);
                } else {
                    pager->set_budget(prev_budget);
                }
            }
            if (alloc > 0) {
                pressure_high_since_us = 0;
                const int64_t gap_us = (target > 0 ? (int64_t) restore_gap_ms : (int64_t) cooldown_ms) * 1000;
                // 刚恢复完：既不允许立刻再恢复，也不允许下一次低水位回调在
                // restore_gap 内把刚恢复的 chunk 又释放掉（旧实现会丢掉
                // next_release_us 的保护，导致反复 alloc/free）。
                llama_moe::pressure_note_restore(gate_state, now, gap_us);
                llama_moe::pressure_note_release(gate_state, now, gap_us);
                pressure_next_restore_us = gate_state.next_restore_us;
                pressure_next_release_us = gate_state.next_release_us;
                if (moe_resize_profile()) {
                    moe_profile_log("{\"ev\":\"chunk-paging-grow\",\"reason\":\"%s\","
                            "\"memavail_kb\":%lld,\"alloc\":%zu,\"resident\":%d}",
                            d.name(), (long long) avail_kb, alloc,
                            (int) pager->resident_chunks());
                }
                return -(int64_t) alloc;
            }
            return 0;
        }
        // d.v == hold：不改变 chunk 常驻数，继续走到池预扩/trim（只动空闲池）。
        if (current_bytes >= pressure_full_bytes) {
            return 0;
        }
    } else {
        // 非 paging 路径：统一走 llama_moe::decide_non_paging_pressure +
        // note_non_paging_{release,restore}_result，保持与 paging 同源的双向冷却语义。
        llama_moe::non_paging_pressure_input in;
        in.now_us           = now;
        in.avail_mb         = avail_mb;
        in.low_mb           = low_mb;
        in.high_mb          = high_mb;
        in.need_mb          = need_mb;
        in.restore_delay_ms = restore_delay_ms;
        in.restore_step_mb  = restore_step_mb;
        in.current_bytes    = current_bytes;
        in.full_bytes       = pressure_full_bytes;

        llama_moe::non_paging_pressure_state pst;
        pst.gate.next_release_us = pressure_next_release_us;
        pst.gate.next_restore_us = pressure_next_restore_us;
        pst.high_since_us        = pressure_high_since_us;

        const auto dec = llama_moe::decide_non_paging_pressure(in, pst);
        pressure_high_since_us = pst.high_since_us;
        if (dec.action == llama_moe::non_paging_action::release) {
            const size_t freed = !k8_reclaim_layers.empty()
                    ? k8_release_one() : release_window_slabs(dec.target_bytes);
            llama_moe::note_non_paging_release_result(pst, now, cooldown_us, freed);
            pressure_next_release_us = pst.gate.next_release_us;
            pressure_next_restore_us = pst.gate.next_restore_us;
            if (freed > 0) {
                return (int64_t) freed;
            }
        } else if (dec.action == llama_moe::non_paging_action::restore) {
            const size_t alloc = !k8_reclaim_layers.empty()
                    ? k8_restore_one() : restore_window_slabs(dec.target_bytes);
            if (alloc > 0) {
                llama_moe::note_non_paging_restore_result(
                        pst, now, dec.target_bytes, restore_gap_ms, cooldown_ms, alloc);
                pressure_high_since_us   = pst.high_since_us;
                pressure_next_restore_us = pst.gate.next_restore_us;
                pressure_next_release_us = pst.gate.next_release_us;
                return -(int64_t) alloc;
            }
        }
        // hold（冷却中/迟滞等待）：不动映射，继续走到下面的池 trim（只动空闲池）。
    }  // !(chunk_paging && pager)：分页 hold 不再落入旧的非分页压力控制器
    // 压力回落且无 active fallback：把预扩出来的多余池缓存缩回基线深度，
    // 降低下次无压时的常驻内存；下次接近压力仍可再 pre-grow。
    // 池缓存是未被任何层引用的空闲窗口，压力回落后即使窗口还没全部恢复也可以 trim。
    if (llama_moe::should_trim_idle_fallback_pool(
            pool_base_depth, fallback_pool.size(), avail_mb, low_mb,
            pool_trim_mb, now, pressure_next_trim_us)) {
        size_t trimmed = 0;
        while ((int32_t) fallback_pool.size() > pool_base_depth) {
            trimmed += fallback_pool.back()->bytes;
            fallback_pool.pop_back();
        }
        if (trimmed > 0) {
            recompute_window_bytes();
            pressure_next_trim_us = now + cooldown_us;
            if (moe_resize_profile()) {
                moe_profile_log("{\"ev\":\"slab-pool-trim\",\"bytes_freed\":%zu,"
                                "\"pool\":%zu,\"window_bytes\":%zu,\"generation\":%llu}",
                                trimmed, fallback_pool.size(), window_bytes,
                                (unsigned long long) window_generation);
            }
            return 0;
        }
    }
    return 0;
}



/// P2（粗粒度 slab）：整组释放，只 free 不分配；至少保留一组以维持 window_mode。
/// **实验性、默认关闭**：释放后的层没有有效 decode 路径（bank 张量不是按 expert id
/// 直接索引的），见 exps/.../p2-feasibility.md；正确实现需要层内 slab（P2 正式版）。
size_t llama_moe_slot_runtime::impl::release_window_slabs(size_t target_bytes) {
    if (chunk_pool_share_slots && !was_window) return 0;
    invalidate_all_dsp_fastpath();
    if (chunk_paging) {
        if (decode_active.load(std::memory_order_relaxed) != 0) {
            return 0;
        }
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
    if (!slab_experiment_enabled()) {
        return 0;
    }
    if (fallback_width_env() > 0) {
        return release_with_fallback(target_bytes);
    }
    if (!dynamic_window || decode_window <= 0) {
        return 0;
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
    auto occ_of = [&](int32_t g) {
        int32_t n = 0;
        for (size_t il = group_begin(g); il < group_end(g); ++il) {
            if (!layers[il].enabled) {
                continue;
            }
            for (int32_t slot : layers[il].expert_to_slot) {
                if (slot != kSlotFree) {
                    ++n;
                }
            }
        }
        return n;
    };
    std::stable_sort(cand.begin(), cand.end(), [&](int32_t a, int32_t b) {
        const int32_t oa = occ_of(a), ob = occ_of(b);
        if (oa != ob) {
            return oa < ob;      // 先释放最冷的组
        }
        return a > b;            // 同冷度优先释放后面的组
    });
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
    recompute_window_bytes();
    ++window_generation;
    compute_window_max_rows();
    resolve_live_union_rows();   // 释放/恢复不改物理宽度：live-union 行数需按当前容量重算
    lookahead.window_mode = prefetch_slots > 0;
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
    if (chunk_pool_share_slots && !was_window) return 0;
    if (chunk_paging) {
        if (decode_active.load(std::memory_order_relaxed) != 0) {
            return 0;
        }
        size_t allocated = 0;
        for (;;) {
            size_t one = 0;
            if (chunk_paging_pool_chunks_eff > 0) {
                // 池模式：恢复的物理内存 = 重新 map 的池 chunk 字节。
                one = restore_chunk_pool_one();
            } else {
                one = chunk_paging_alloc_next();
            }
            if (one == 0) break;
            allocated += one;
            if (target_bytes == 0 || allocated >= target_bytes) break;
        }
        return allocated;
    }
    if (!k8_reclaim_layers.empty()) return k8_restore_one();
    if (has_k8_split()) return 0;
    if (!slab_experiment_enabled()) {
        return 0;
    }
    if (fallback_width_env() > 0) {
        return restore_from_fallback(target_bytes);
    }
    if (!dynamic_window || decode_window <= 0) {
        return 0;
    }
    lookahead.drain();
    drain_prefill_workers(true);
    release_pf_delta_pool();
    std::vector<char> missing(layers.size(), 0);
    bool any = false;
    for (size_t il = 0; il < layers.size(); ++il) {
        if (layers[il].enabled && layer_width[il] <= 0) {
            missing[il] = 1;
            any = true;
        }
    }
    if (!any) {
        return 0;
    }
    const int32_t target = decode_window + prefetch_slots;
    std::vector<int32_t> neww = layer_width;
    for (size_t il = 0; il < layers.size(); ++il) {
        if (missing[il]) {
            neww[il] = target;
        }
    }
    std::set<int32_t> groups;
    for (size_t il = 0; il < layers.size(); ++il) {
        if (missing[il]) {
            groups.insert((int32_t) (il / (size_t) std::max(1, (int) ownership_group)));
        }
    }
    std::map<int32_t, std::unique_ptr<moe_window_arena>> created;
    size_t allocated = 0;
    try {
        for (int32_t g : groups) {
            if (target_bytes > 0 && allocated >= target_bytes) {
                break;
            }
            if ((size_t) g < window_arenas.size() && window_arenas[(size_t) g]) {
                continue;
            }
            bool any_w = false;
            for (size_t il = group_begin(g); il < group_end(g); ++il) {
                if (layers[il].enabled && neww[il] > 0) { any_w = true; break; }
            }
            if (!any_w) {
                continue;
            }
            created[g] = moe_window_arena::create(model, env, neww, prefetch_slots,
                    group_begin(g), group_end(g), false, /*is_resize=*/true);
            if (!created[g]) {
                throw std::runtime_error("empty restore arena");
            }
            // R2：restore 前该组所有层必须已经处于 slab_released（backing 已释放、
            // 没有 slot 仍绑定旧 backing）；否则不允许静默覆盖绑定，直接失败。
            for (size_t il = group_begin(g); il < group_end(g); ++il) {
                if (layers[il].enabled && missing[il] && !layers[il].slab_released) {
                    moe_log("fixedva/R2: restore group=%d layer=%zu while slab not released", (int) g, il);
                    throw std::runtime_error("restore requires released backing");
                }
            }
            // B fixed-VA：先固定 VA，再在下面 publish_dec_pointers() 之前完成；
            // 任何失败都留在 bank-only（created 释放），绝不把 slot 绑到未发布的arena。
            fixedva_apply_group(*created[g], g, "restore");
            allocated += created[g]->bytes;
        }
    } catch (const std::exception & e) {
        moe_log("decode-cache: slab-restore allocation failed: %s; staying bank-only for missing groups",
                e.what());
        return 0;
    }
    if (created.empty()) {
        return 0;
    }
    std::vector<char> restored(layers.size(), 0);
    for (auto & kv : created) {
        kv.second->publish_dec_pointers(model);
        const int32_t g = kv.first;
        if ((size_t) g >= window_arenas.size()) {
            window_arenas.resize((size_t) n_arena_groups);
        }
        window_arenas[(size_t) g] = std::move(kv.second);
        for (size_t il = group_begin(g); il < group_end(g); ++il) {
            if (!layers[il].enabled || !missing[il]) {
                continue;
            }
            layer_width[il] = target;
            layers[il].window_width = target;
            layers[il].window_start = 0;
            layer_arena[il] = g;
            layers[il].slab_released = false;
            restored[il] = 1;
            if (il < layer_generation.size()) {
                ++layer_generation[il];
            }
        }
    }
    // 恢复前把这些层的 slot/映射/pending 清干净（释放期间预读可能遗留 pending，
    // 旧实现不清理会把 88 个槽占满，导致 restore 后第一次 window claim 失败）。
    for (size_t il = 0; il < layers.size(); ++il) {
        if (!layers[il].enabled || !restored[il]) {
            continue;
        }
        std::lock_guard<std::mutex> lk(layers[il].mutex);
        layers[il].slot_to_expert.assign((size_t) std::max(n_slots, target), kSlotFree);
        layers[il].slot_age.assign((size_t) std::max(n_slots, target), 0);
        layers[il].expert_to_slot.assign(n_expert, kSlotFree);
        layers[il].protected_experts.assign(n_expert, 0);
        layers[il].requests.clear();
    }
    std::string fail;
    if (!bind_decode_tensors(fail, &restored)) {
        moe_log("decode-cache: slab-restore bind failed: %s; dropping window to bank-only", fail.c_str());
        drop_decode_window_locked();
        return 0;
    }
    try {
        init_slot_managers(&restored);
    } catch (const std::exception & e) {
        moe_log("decode-cache: slab-restore manager failed: %s; dropping window to bank-only", e.what());
        drop_decode_window_locked();
        return 0;
    }
    recompute_window_bytes();
    ++window_generation;
    compute_window_max_rows();
    resolve_live_union_rows();   // 释放/恢复不改物理宽度：live-union 行数需按当前容量重算
    lookahead.window_mode = prefetch_slots > 0;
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

