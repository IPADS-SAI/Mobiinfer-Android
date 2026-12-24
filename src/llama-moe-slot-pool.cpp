// MoE slot runtime: chunk_paging, chunk_pool_groups, global_pool slot sharing,
// and shared zero-evict Prefill/Decode routes + pf_delta_pool.

#include "llama-moe-slot-impl.h"

using namespace llama_moe_detail;

namespace {

// 配置阶段收集的启用层摘要：避免 auto 与显式校验各扫一遍 layer_state。
struct paging_layer_input {
    size_t  il = 0;
    int32_t width = 0;
    bool    has_tiled_path = false;
};

struct paging_base_plan {
    int32_t rows = 1;
    int32_t n_expert_used = 0;
    int32_t prefetch_slots = 0;
    bool    live_union = false;
    int64_t required_slots = 0;
    int32_t base_chunks = 1;
};

struct paging_layout_plan {
    int32_t width = 0;
    int32_t chunks_per_layer = 0;
};

struct paging_mode_constraints {
    bool     dynamic_window = false;
    int32_t  decode_window = 0;
    int32_t  ownership_group = 0;
    bool     has_fixedva_layers = false;
    int32_t  matmul_split = 0;
    bool     has_k8_split = false;
    llm_arch arch = LLM_ARCH_UNKNOWN;
};

struct paging_arena_layer_plan {
    uint8_t k8_missing = 0;
};

struct paging_pager_request {
    int32_t n_layers = 0;
    int32_t width = 0;
    int32_t slots_per_chunk = 0;
    int32_t chunks_per_layer = 0;
    int32_t base_chunks = 1;
    int32_t rows = 1;
    int32_t n_expert_used = 0;
    int32_t n_expert = 0;
    int32_t prefetch_slots = 0;
    bool    live_union = false;
    int64_t hot_age = 0;
    int32_t grow_burst = 1;
    int64_t grow_floor_kb = 0;
    int32_t budget_mb = 0;
    int32_t budget_chunks_cfg = 0;
    int32_t max_maps = 0;
    int32_t map_reserve = 0;
    int32_t pool_chunks = 0;
    bool    pool_churn = false;
    bool    global_pool = false;
    bool    share_slots = false;
    size_t  base_bytes = 0;
};

struct paging_pager_plan {
    llama_moe::chunk_pager::config cfg;
    int32_t pool_chunks_eff = 0;
    bool    sets_pool_chunks_eff = false;
    int32_t pool_budget_cap = 0;
    bool    sets_pool_budget_cap = false;
    size_t  chunk_bytes = 0;
    size_t  full_bytes = 0;
    size_t  mapped_bytes = 0;
    bool    global_pool_empty_error = false;
};

[[noreturn]] void reject_chunk_paging(const std::string & why) {
    throw std::runtime_error("LLAMA_MOE_CHUNK_PAGING=1 rejected: " + why);
}

paging_base_plan make_paging_base_plan(int32_t rows, int32_t n_expert_used,
        int32_t n_expert, int32_t prefetch_slots, int32_t slots_per_chunk,
        bool live_union = false) {
    paging_base_plan plan;
    plan.rows = std::max<int32_t>(1, rows);
    plan.n_expert_used = n_expert_used;
    plan.prefetch_slots = prefetch_slots;
    plan.live_union = live_union;
    plan.required_slots = llama_moe::chunk_required_base_slots(
            plan.rows, n_expert_used, n_expert, prefetch_slots, live_union);
    plan.base_chunks = llama_moe::chunk_base_chunks_for(
            slots_per_chunk, plan.rows, n_expert_used, n_expert, prefetch_slots, live_union);
    return plan;
}

bool auto_paging_layers_supported(const std::vector<paging_layer_input> & enabled_layers,
        int32_t auto_slots, int32_t auto_k8, int32_t auto_rows, int32_t auto_top,
        int32_t n_expert, int32_t prefetch_slots, bool live_union = false) {
    for (const auto & layer : enabled_layers) {
        if (layer.width != 88 || !layer.has_tiled_path ||
                !llama_moe::chunk_geometry_has_growth_page(layer.width, auto_slots,
                        auto_k8, auto_rows, auto_top, n_expert, prefetch_slots, live_union)) {
            return false;
        }
    }
    return true;
}

void validate_paging_mode(const paging_mode_constraints & c, const llama_moe_env_config & env) {
    if (!c.dynamic_window) {
        reject_chunk_paging("requires a dynamic per-layer decode window (LLAMA_MOE_DECODE_WINDOW + dynamic arena)");
    }
    if (c.decode_window <= 0) {
        reject_chunk_paging("requires an active decode window");
    }
    if (c.ownership_group != 1) {
        reject_chunk_paging("requires LLAMA_MOE_OWNERSHIP_GROUP=1 (one arena per layer)");
    }
    if (c.has_fixedva_layers) {
        reject_chunk_paging("incompatible with LLAMA_MOE_FIXEDVA_LAYERS");
    }
    if (c.matmul_split > 0) {
        reject_chunk_paging("incompatible with LLAMA_MOE_MATMUL_SPLIT");
    }
    if (c.has_k8_split) {
        reject_chunk_paging("incompatible with LLAMA_MOE_K8_SPLIT_LAYERS / LLAMA_MOE_K8_LAYER");
    }
    if (env.k8_reclaim) {
        reject_chunk_paging("incompatible with LLAMA_MOE_K8_RECLAIM (legacy per-chunk reclaim)");
    }
    if (env.k8_view) {
        reject_chunk_paging("incompatible with LLAMA_MOE_K8_VIEW");
    }
    if (const char * bad_slab = env.first_incompatible_slab_env()) {
        reject_chunk_paging(std::string("incompatible with ") + bad_slab);
    }
    if (const char * arch_err = llama_moe::moe_chunk_paging_arch_rejection(c.arch)) {
        reject_chunk_paging(arch_err);
    }
}

paging_layout_plan plan_paging_layout(const std::vector<paging_layer_input> & enabled_layers,
        int32_t chunk_slots, int32_t k8_backings, std::vector<int32_t> & out_layers) {
    paging_layout_plan plan;
    out_layers.clear();
    for (const auto & layer : enabled_layers) {
        const int32_t w = layer.width;
        if (w <= 0) {
            reject_chunk_paging(format("enabled MoE layer %zu has no decode window", layer.il));
        }
        if (plan.width == 0) {
            plan.width = w;
        } else if (w != plan.width) {
            reject_chunk_paging("per-layer window widths (LLAMA_MOE_LAYER_WINDOWS) are not supported");
        }
        if (w % chunk_slots != 0) {
            reject_chunk_paging(format("window width %d must be a multiple of LLAMA_MOE_CHUNK_SLOTS=%d",
                    (int) w, (int) chunk_slots));
        }
        const int32_t chunks = w / chunk_slots;
        if (chunks < 2) {
            reject_chunk_paging(format("window width %d / chunk slots %d = %d chunk(s): chunk paging needs >= 2",
                    (int) w, (int) chunk_slots, (int) chunks));
        }
        if (chunks > 8) {
            reject_chunk_paging(format("window width %d / chunk slots %d = %d chunks exceeds the "
                    "HTP_OP_MAX_INPUTS-2 limit (8)", (int) w, (int) chunk_slots, (int) chunks));
        }
        if (chunks != k8_backings) {
            reject_chunk_paging(format("window width %d / chunk slots %d = %d chunks, but "
                    "LLAMA_MOE_K8_BACKINGS=%d; chunk paging requires them equal "
                    "(set LLAMA_MOE_K8_BACKINGS=%d to match)",
                    (int) w, (int) chunk_slots, (int) chunks, (int) k8_backings, (int) chunks));
        }
        out_layers.push_back((int32_t) layer.il);
    }
    if (out_layers.empty()) {
        reject_chunk_paging("no enabled MoE layer with a decode window");
    }
    plan.chunks_per_layer = plan.width / chunk_slots;
    return plan;
}

void validate_paging_base_capacity(const paging_layout_plan & layout,
        const paging_base_plan & base, int32_t chunk_slots,
        int32_t & out_base_chunks) {
    out_base_chunks = base.base_chunks;
    const int32_t pf_reserve = base.live_union ? 0 : base.prefetch_slots;
    const int64_t need = base.required_slots - (int64_t) pf_reserve;
    if (base.base_chunks > layout.chunks_per_layer - 1) {
        reject_chunk_paging(format("rows=%d × n_expert_used=%d needs %lld slots/layer "
                "(worst-case union %lld + prefetch reserve %d), but the window only has "
                "%d chunks × %d slots = %d slots; a base of %d chunk(s) would leave "
                "nothing to page. Increase LLAMA_MOE_DECODE_WINDOW or lower "
                "LLAMA_MOE_WINDOW_MAX_ROWS / LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH",
                (int) base.rows, (int) base.n_expert_used,
                (long long) base.required_slots, (long long) need,
                (int) pf_reserve, (int) layout.chunks_per_layer,
                (int) chunk_slots, (int) (layout.chunks_per_layer * chunk_slots),
                (int) base.base_chunks));
    }
    const int64_t base_slots = (int64_t) base.base_chunks * chunk_slots;
    if (base.required_slots > base_slots) {
        reject_chunk_paging(format("rows=%d × n_expert_used=%d needs %lld slots/layer "
                "(worst-case union %lld + prefetch reserve %d), base chunks give only "
                "%lld; chunk paging cannot cover this batch width",
                (int) base.rows, (int) base.n_expert_used,
                (long long) base.required_slots, (long long) need,
                (int) pf_reserve, (long long) base_slots));
    }
}

paging_arena_layer_plan validate_paging_arena_layer(size_t il,
        const moe_window_arena & arena, int32_t chunks, int32_t per, int32_t K,
        int32_t base_chunks, ggml_backend_buffer_type_t & family_buft) {
    if (arena.k8_view) {
        throw std::runtime_error("chunk-paging: K8 view layout is not supported");
    }
    if (arena.k8_entries.size() != 3 || arena.parts.size() != (size_t) chunks) {
        throw std::runtime_error(format(
            "chunk-paging: layer %zu requires the 3-family split layout with one part "
            "per chunk (entries=%zu parts=%zu chunks=%d)",
            il, arena.k8_entries.size(), arena.parts.size(), (int) chunks));
    }
    bool fam_seen[4] = { false, false, false, false };
    for (const auto & ke : arena.k8_entries) {
        if (ke.fam <= 0 || ke.fam >= 4 || fam_seen[ke.fam]) {
            throw std::runtime_error(format(
                "chunk-paging: layer %zu requires exactly families gate/up/down (fam=%d)",
                il, ke.fam));
        }
        fam_seen[ke.fam] = true;
        if (!ke.view || !ke.view->buffer || ke.view->ne[2] != per) {
            throw std::runtime_error(format(
                "chunk-paging: layer %zu family %d base chunk is not a %d-slot backing",
                il, ke.fam, (int) per));
        }
        if (ke.peers.size() != (size_t) K || ke.peers[0] != ke.view) {
            throw std::runtime_error(format(
                "chunk-paging: layer %zu family %d peer table must have K=%d entries",
                il, ke.fam, (int) K));
        }
        for (int32_t b = 0; b < base_chunks; ++b) {
            if (b >= (int32_t) ke.peers.size() || !ke.peers[(size_t) b] ||
                    !ke.peers[(size_t) b]->buffer) {
                throw std::runtime_error(format(
                    "chunk-paging: layer %zu family %d base chunk %d is not backed "
                    "(base chunks=%d, K=%d)",
                    il, ke.fam, (int) b, (int) base_chunks, (int) K));
            }
        }
        if (!moe_slab_bind_sparse_proc(ke.view)) {
            throw std::runtime_error(
                "chunk-paging: backend has no ggml_backend_slab_bind_sparse");
        }
        auto buft = ggml_backend_buffer_get_type(ke.view->buffer);
        if (!family_buft) {
            family_buft = buft;
        } else if (family_buft != buft) {
            throw std::runtime_error(
                "chunk-paging: the 3 families must share one buffer type "
                "(a chunk is a single backing)");
        }
    }
    if (arena.parts[0].tensors.size() != (size_t) (3 * base_chunks)) {
        throw std::runtime_error(format(
            "chunk-paging: layer %zu base part must hold exactly 3×%d tensors (got %zu)",
            il, (int) base_chunks, arena.parts[0].tensors.size()));
    }
    const auto procs = lookup_fixedva_procs(arena.parts[0].buf);
    if (!procs.ext_prepare || !procs.ext_unmap) {
        throw std::runtime_error(
            "chunk-paging: requires ggml_backend_extended_prepare_buffer and "
            "ggml_backend_extended_unmap_buffer");
    }
    const uint32_t base_mask = (1u << std::max(1, std::min(base_chunks, K))) - 1u;
    paging_arena_layer_plan plan;
    plan.k8_missing = (uint8_t) (((1u << K) - 1u) & ~base_mask);
    return plan;
}

paging_pager_plan build_paging_pager_plan(const paging_pager_request & in) {
    paging_pager_plan out;
    auto & cfg = out.cfg;
    cfg.n_layers = in.n_layers;
    cfg.slots_per_layer = in.width;
    cfg.slots_per_chunk = in.slots_per_chunk;
    cfg.max_resident_chunks = 0;
    cfg.hot_age = in.hot_age;
    // P1: pass the validated runtime base chunk count so chunk_pager matches
    // chunk_paging_base_chunks (including MAX_MAPS resident-capacity preservation
    // under live_union). 0 falls back to chunk_pager auto-derivation.
    cfg.base_chunks = in.base_chunks;
    cfg.rows = in.rows;
    cfg.n_expert_used = in.n_expert_used;
    cfg.n_expert = in.n_expert;
    cfg.prefetch_slots = in.prefetch_slots;
    cfg.live_union = in.live_union;
    cfg.grow_burst = in.grow_burst;
    cfg.grow_floor_kb = in.grow_floor_kb;

    const int32_t base_n = std::max(1, in.base_chunks);
    // 单 chunk 字节必须按 n_pl 和 base_n 均分，物理 arena 总和与 auto gate 同源。
    out.chunk_bytes = llama_moe::pool_chunk_bytes_from_base(
            in.base_bytes, in.n_layers, base_n);
    out.full_bytes = in.base_bytes * (size_t) in.chunks_per_layer / (size_t) base_n;
    out.mapped_bytes = in.base_bytes;
    if (in.budget_mb > 0) {
        const int64_t chunk_bytes = (int64_t) std::max<size_t>(1, out.chunk_bytes);
        int64_t want = ((int64_t) in.budget_mb * 1024 * 1024) / chunk_bytes;
        want = std::max<int64_t>((int64_t) in.n_layers * (int64_t) base_n, want);
        want = std::min<int64_t>((int64_t) in.n_layers * in.chunks_per_layer, want);
        cfg.max_resident_chunks = (int32_t) want;
    }
    if (in.budget_chunks_cfg > 0) {
        int64_t want = (int64_t) in.budget_chunks_cfg;
        want = std::max<int64_t>((int64_t) in.n_layers * (int64_t) base_n, want);
        want = std::min<int64_t>((int64_t) in.n_layers * in.chunks_per_layer, want);
        if (cfg.max_resident_chunks == 0 || want < cfg.max_resident_chunks) {
            cfg.max_resident_chunks = (int32_t) want;
        }
        if (cfg.max_resident_chunks > 0) {
            out.full_bytes = out.chunk_bytes * (size_t) cfg.max_resident_chunks;
        }
    }
    if (in.max_maps > 0) {
        const int64_t base_total = (int64_t) in.n_layers * base_n;
        const int64_t map_budget = (int64_t) in.max_maps - in.map_reserve;
        const int64_t growth_maps = std::max<int64_t>(0, map_budget - in.n_layers);
        const int64_t total = (int64_t) in.n_layers * in.chunks_per_layer;
        const int64_t eff = std::min(total, base_total + growth_maps);
        if (in.n_layers > map_budget) {
            moe_log("chunk-paging: %d permanent mappings exceed MAX_MAPS(%d)-reserve(%d); growth disabled",
                    (int) in.n_layers, (int) in.max_maps, (int) in.map_reserve);
        }
        if (eff < total && (cfg.max_resident_chunks == 0 || eff < cfg.max_resident_chunks)) {
            cfg.max_resident_chunks = (int32_t) eff;
            moe_log("chunk-paging: resident maps capped at %d chunks (full window %d); "
                    "set LLAMA_MOE_CHUNK_MAX_MAPS=0 to disable", (int) eff, (int) total);
        }
    }
    if (in.pool_chunks > 0) {
        const int64_t max_extra = (int64_t) in.n_layers * (int64_t) (in.chunks_per_layer - base_n);
        const int64_t chunk_bytes = (int64_t) std::max<size_t>(1, out.chunk_bytes);
        const auto plan = llama_moe::plan_chunk_pool(
                in.pool_chunks, in.n_layers, in.chunks_per_layer, in.budget_mb,
                (size_t) chunk_bytes, in.max_maps, in.map_reserve,
                in.pool_churn, base_n);
        const int64_t eff = plan.pool_chunks;
        out.pool_chunks_eff = (int32_t) eff;
        out.sets_pool_chunks_eff = true;
        if (eff < in.pool_chunks) {
            moe_log("chunk-paging: pool chunks clamped %d -> %d (window extra=%d, "
                    "max_maps=%d reserve=%d budget_mb=%d)",
                    (int) in.pool_chunks, (int) eff, (int) max_extra,
                    (int) in.max_maps, (int) in.map_reserve, (int) in.budget_mb);
        }
        if (eff <= 0) {
            if (in.global_pool) {
                out.global_pool_empty_error = true;
            } else {
                moe_log("chunk-paging: pool disabled by clamps (request=%d)",
                        (int) in.pool_chunks);
            }
        } else if (in.share_slots) {
            out.sets_pool_budget_cap = true;
            out.pool_budget_cap = cfg.max_resident_chunks;
            moe_log("chunk-paging: shared pool physical limit=%d base chunks=%d",
                    (int) eff, in.n_layers * base_n);
        } else if (in.pool_churn) {
            cfg.max_resident_chunks = plan.resident_budget;
            out.sets_pool_budget_cap = true;
            out.pool_budget_cap = cfg.max_resident_chunks;
            moe_log("chunk-paging: pool enabled chunks=%d budget_chunks=%d (churn ON; pager prefers empty, lock-fail empty-only)",
                    (int) eff, (int) cfg.max_resident_chunks);
        } else {
            cfg.max_resident_chunks = 0;
            moe_log("chunk-paging: pool enabled chunks=%d budget_chunks=unlimited "
                    "(pool-exhausted => growth stops, no churn)", (int) eff);
        }
    }
    return out;
}

} // namespace


// ── LLAMA_MOE_CHUNK_PAGING：init / 状态刷新 / 边界事务 ────────────────────
//
// 设计：exps/chunk-paging-20261119/DESIGN.md §3；pager 契约见
// src/llama-moe-chunk-pager.h 顶部。要点：
//   - init 只建/映射每层 chunk 0（base），chunk 1..K-1 peer=nullptr（inactive）；
//   - alloc/free 只能在 decode 边界（队列静默）做，一次一个 chunk；
//   - 批内（process）绝不映射：只用 window_slot_backed 的 slot，容量不足记
//     shortage，留给下一个边界 tick；
//   - 事务失败回滚且不 apply_*（pager next() 幂等，下次边界重试同一动作）。

/// 解析 env + 在 build_arenas() 之前拒绝不兼容配置。
void llama_moe_slot_runtime::impl::chunk_paging_init_config() {
    // Select the qualified W80 + eight lookahead slots layout. Explicit
    // paging and legacy experiments keep their own configuration semantics.
    default_global = env.chunk_paging_raw.empty() && dynamic_window &&
            (model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP) && !env.htp_packed_dir.empty() &&
            decode_window == 80 && prefetch_slots == 8 && window_max_rows <= 8 &&
            model.hparams.n_expert_used <= 8 && ownership_group == 1 &&
            !has_k8_split() && fixedva_layers.empty() && !slot_manager_enabled() &&
            matmul_split == 0;
    const bool explicit_paging = env.chunk_paging_enabled();
    if (!default_global && !explicit_paging) {
        chunk_paging = false;
        return;
    }

    std::vector<paging_layer_input> enabled_layers;
    enabled_layers.reserve(layers.size());
    for (size_t il = 0; il < layers.size(); ++il) {
        if (!layers[il].enabled) {
            continue;
        }
        enabled_layers.push_back(paging_layer_input{
            il,
            il < layer_width.size() ? layer_width[il] : 0,
            !layers[il].tiled.path.empty() });
    }

    const bool paging_live_union = env.live_union && prefetch_unified && matmul_split == 0;
    if (default_global) {
        const int32_t auto_slots = env.chunk_slots(true);
        const int32_t auto_k8 = k8_backings;
        const int32_t auto_rows = std::max<int32_t>(1, window_max_rows);
        const int32_t auto_top = (int32_t) model.hparams.n_expert_used;
        default_global = auto_paging_layers_supported(enabled_layers, auto_slots,
                auto_k8, auto_rows, auto_top, n_expert, prefetch_slots, paging_live_union);
        if (env.has_legacy_paging_blocker()) {
            default_global = false;
        }
        if (default_global && !env.global_pool) {
            const int32_t auto_layers = (int32_t) enabled_layers.size();
            const int32_t auto_max_maps = env.chunk_max_maps();
            const int32_t auto_map_reserve = env.chunk_map_reserve();
            const int32_t auto_pool_chunks = env.chunk_pool_chunks(true);
            const auto auto_base = make_paging_base_plan(
                    auto_rows, auto_top, n_expert, prefetch_slots, auto_slots, paging_live_union);
            if (auto_layers > 0 &&
                    llama_moe::auto_paging_byte_gate_applies(
                            default_global, env.global_pool) &&
                    !llama_moe::pool_auto_growth_capacity(auto_pool_chunks, auto_layers,
                            auto_slots > 0 ? 88 / auto_slots : 0, /*budget_mb=*/0,
                            /*chunk_bytes=*/1, auto_max_maps, auto_map_reserve,
                            auto_base.base_chunks)) {
                default_global = false;
                moe_log("chunk-paging: auto selection disabled: MAX_MAPS=%d reserve=%d "
                        "leave no growth map; keeping the per-layer window",
                        (int) auto_max_maps, (int) auto_map_reserve);
            }
        }
    }
    chunk_paging = default_global || explicit_paging;
    if (!chunk_paging) {
        return;
    }
    env.check_chunk_inline_map();
    chunk_slots = env.chunk_slots(default_global);
    chunk_paging_budget_mb = env.chunk_budget_mb();
    chunk_paging_budget_chunks_cfg = env.chunk_budget_chunks();
    chunk_paging_hot_age = env.chunk_hot_age();
    chunk_paging_trace = env.chunk_trace;
    moe_log("chunk-paging: init check window_mode=%d enabled=%d chunk_paging=%d",
            (int) lookahead.window_mode, (int) lookahead.enabled, (int) chunk_paging);

    paging_mode_constraints mode;
    mode.dynamic_window = dynamic_window;
    mode.decode_window = decode_window;
    mode.ownership_group = ownership_group;
    mode.has_fixedva_layers = !fixedva_layers.empty();
    mode.matmul_split = matmul_split;
    mode.has_k8_split = has_k8_split();
    mode.arch = model.arch;
    validate_paging_mode(mode, env);

    // 批宽（P1）：paging v1 只服务单 token decode —— 因为每层**只有 chunk 0 常驻**，
    // 而 base 只有 chunk_slots 个 slot，装不下 rows>1 时最坏 rows × top_k 的专家并集。
    //
    // P1 把"单 base chunk"推广为"base 容量 ≥ rows × n_expert_used"：
    //   每层 base chunk 数 = ceil(min(rows × top_k, n_expert) / chunk_slots)，
    //   于是 rows=1 → 1 个（与旧行为完全一致），rows=4 / top_k=8 / slots=10 → 4 个
    //   （= 40 slot/层，见下面 chunk_paging_base_chunks 的赋值与日志）。
    //
    // 为什么选"多 base chunk"而不是把 chunk_slots 提到 32：
    //   (a) chunk_slots 同时是 K = W / chunk_slots（每层 peer 数，须 ==
    //       LLAMA_MOE_K8_BACKINGS，上限 8）；32 会让 W80 变成 K=2，几何被绑死；
    //   (b) 粒度变粗 → 全窗 chunk 数从 320 掉到 100，LRU 分辨率下降；
    //   (c) rows=1 时还得把 chunk_slots 降回去，等于两套几何。
    //   多 base chunk 只动"哪些 chunk 常驻"，不动页表几何，rows=1 零变化。
    const int32_t n_used = (int32_t) model.hparams.n_expert_used;
    if (chunk_slots < n_used) {
        reject_chunk_paging(format("LLAMA_MOE_CHUNK_SLOTS=%d must be >= n_expert_used=%d "
                      "(one decode row must fit in one chunk)", (int) chunk_slots, (int) n_used));
    }
    // 每个 chunk 一个 peer 段（slab_bind_sparse 的 n_weights）= W / chunk_slots，
    // 必须与 LLAMA_MOE_K8_BACKINGS 一致（read/upload 路径按 moe_k8_backings()
    // 校验 peer 表长度）。env 未设时默认 8 → W80/10 正好 8。
    const int32_t K = k8_backings;
    const auto layout = plan_paging_layout(
            enabled_layers, chunk_slots, K, chunk_paging_layers);
    // P1：每层 base 容量必须装得下"本批最坏并集" min(rows × top_k, n_expert)。
    // rows == 1 也按同一公式（单行 = top_k 个 slot，不是 0），与
    // chunk_pager::required_base_slots() 逐项一致 —— 两边曾经分叉：这里把
    // rows==1 的 need 置 0，pager 也把 rows<=1 当"不需要容量"，于是 W80/11、
    // top-8、rows=1 只保留 1 个 base chunk（11 slot）：同窗 8 个 pending 预读 +
    // 本行 8 个互异专家 = 16 slot，首次增长前 demand 就抛容量不足。
    //
    // ★ 还必须为运行期保留位留余量（2026-12-02 真机崩溃后补）：
    //   paging 下分配/淘汰只在 `window_slot_backed()` 为真的 slot 内挑，
    //   而 paging 只把 **base chunk** 的 slot 标成 backed。所以"真正可用的 slot
    //   数" == base_slots，不是整窗宽度。此时若 base 只按最坏并集算，
    //   一旦有 slot 被 `kSlotPending`（预读 worker 认领中）占住 —— 主路径分配和
    //   淘汰都会跳过它 —— 可用 slot 立刻不够，运行期抛
    //   "layer N requires more than M unique experts in one graph"。
    //   DEPTH>0 时预读在写，pending 必然出现；DEPTH=0 时不会，所以旧配置侥幸能跑。
    //
    //   这与 decode-cache 路径的既有 floor 公式一致（k8_pick_victim）：
    //     floor = prefetch_slots + pins + min(rows*top_k, n_expert)
    //   paging 下 pins 恒为 0（managed 被 reject），故保留位 = prefetch_slots。
    // When live_union is active with unified LRU under chunk_paging, runtime
    // live_union_admit yields in-flight prefetch whenever |U| > avail + evictable.
    // Omit static +prefetch_slots from the required base floor and bound
    // window_max_rows to the maximum guaranteed base capacity (chunks - 1) * chunk_slots.
    if (paging_live_union) {
        live_union_active = true;
        const int32_t max_base_slots = std::max<int32_t>(1, layout.chunks_per_layer - 1) * chunk_slots;
        const int32_t rows_want = std::max(1, env.window_max_rows);
        const int32_t lu_rows = llama_moe::live_union_max_rows(rows_want, n_used, n_expert, max_base_slots);
        if (lu_rows != window_max_rows) {
            moe_log("chunk-paging: live-union resolved window_max_rows %d -> %d (max_base=%d slots, chunks=%d×%d)",
                    (int) window_max_rows, (int) lu_rows, (int) max_base_slots,
                    (int) layout.chunks_per_layer, (int) chunk_slots);
            window_max_rows = lu_rows;
        }
    }
    chunk_paging_max_maps = env.chunk_max_maps();
    chunk_paging_map_reserve = env.chunk_map_reserve();
    chunk_paging_pool_chunks = env.chunk_pool_chunks(default_global);
    auto base = make_paging_base_plan(
            window_max_rows, n_used, n_expert, prefetch_slots, chunk_slots, paging_live_union);
    if (paging_live_union) {
        const auto pf_base = make_paging_base_plan(
                window_max_rows, n_used, n_expert, prefetch_slots, chunk_slots, false);
        const int32_t n_pl = (int32_t) chunk_paging_layers.size();
        if (llama_moe::chunk_live_union_should_keep_pf_base(
                n_pl, layout.chunks_per_layer, base.base_chunks, pf_base.base_chunks,
                chunk_paging_max_maps, chunk_paging_map_reserve, chunk_paging_pool_chunks,
                chunk_paging_budget_mb, chunk_paging_budget_chunks_cfg)) {
            const int64_t growth_maps = std::max<int64_t>(0,
                    (int64_t) chunk_paging_max_maps - chunk_paging_map_reserve - n_pl);
            const int64_t total = (int64_t) n_pl * layout.chunks_per_layer;
            const int64_t lu_eff = std::min(total, (int64_t) n_pl * base.base_chunks + growth_maps);
            const int64_t pf_eff = std::min(total, (int64_t) n_pl * pf_base.base_chunks + growth_maps);
            moe_log("chunk-paging: live-union keeping base_chunks=%d (instead of %d) under MAX_MAPS=%d "
                    "to preserve resident cap %lld -> %lld chunks",
                    (int) pf_base.base_chunks, (int) base.base_chunks, (int) chunk_paging_max_maps,
                    (long long) lu_eff, (long long) pf_eff);
            base = pf_base;
        }
    }
    validate_paging_base_capacity(layout, base, chunk_slots, chunk_paging_base_chunks);
    chunk_paging_ops_max = env.chunk_ops_max(default_global);
    chunk_paging_grow_burst = env.chunk_grow_burst(default_global);
    chunk_paging_test_no_tick_grow = llama_moe::env::live_test_no_tick_grow();
    chunk_paging_test_force_shortage = llama_moe::env::live_test_force_chunk_shortage();
    chunk_paging_test_fail_pool_publish = env.test_fail_pool_publish;
    chunk_paging_pool_churn = env.chunk_pool_churn;
    chunk_paging_global_pool = default_global && !env.global_pool_present ? chunk_paging_pool_chunks > 0 : env.global_pool;
    chunk_pool_share_slots = env.chunk_pool_share_slots_present ? env.chunk_pool_share_slots : (default_global && chunk_paging_global_pool);
    if (default_global && chunk_pool_share_slots) global_spare_target = chunk_slots;
    if (env.global_spare_slots_present) {
        const char * value = env.global_spare_slots_raw.c_str();
        char * end = nullptr;
        long slots = std::strtol(value, &end, 10);
        if (end == value || *end || slots < 0 || slots > INT32_MAX || (slots && !chunk_pool_share_slots))
            throw std::runtime_error("invalid LLAMA_MOE_GLOBAL_SPARE_SLOTS (requires shared slots)");
        global_spare_target = (int32_t) slots;
    }
    advance_spare = global_spare_target && env.advance_spare;
    audit_spare = global_spare_target && env.audit_spare;
    if (chunk_pool_share_slots && (!chunk_paging_global_pool || chunk_paging_pool_chunks <= 0))
        throw std::runtime_error("chunk-pool: shared slots require a global pool with positive capacity");
    if (slot_manager_enabled() && (chunk_paging_pool_chunks > 0 || chunk_pool_share_slots)) {
        reject_chunk_paging("managed slots (LLAMA_MOE_EXPERT_READY=1) are incompatible with chunk pool / shared slots");
    }
    chunk_paging_global_floor = env.global_floor();
    if (chunk_paging_global_pool && chunk_paging_pool_chunks <= 0) {
        reject_chunk_paging("LLAMA_MOE_GLOBAL_POOL=1 requires LLAMA_MOE_CHUNK_POOL_CHUNKS>0");
    }
    chunk_paging_pool_debug = env.chunk_pool_debug;
    chunk_paging_pool_trim = env.chunk_pool_trim ||
            (default_global && chunk_pool_share_slots && !env.chunk_pool_trim_present);
    chunk_paging_pool_unmap_only = env.chunk_pool_unmap_only;
    chunk_paging_pool_dormant = env.chunk_pool_dormant_trim();
    chunk_pool_floor = env.chunk_pool_floor();
    chunk_paging_tick_ms = env.chunk_tick_ms(default_global);
    chunk_paging_grow_floor_kb = (int64_t) env.chunk_grow_floor_mb() * 1024;
    chunk_paging_grow_headroom = env.chunk_grow_headroom;
    if (chunk_paging_grow_headroom && chunk_paging_grow_floor_kb <= 0) {
        reject_chunk_paging("LLAMA_MOE_CHUNK_GROW_HEADROOM=1 requires LLAMA_MOE_CHUNK_GROW_FLOOR_MB>0 "
               "(headroom growth must know how much memory it may use)");
    }
    {
        chunk_paging_shrink_low_explicit = !env.chunk_shrink_low_mb_raw.empty();
        chunk_paging_grow_high_explicit  = !env.chunk_grow_high_mb_raw.empty();
        chunk_paging_prealloc = env.chunk_prealloc;
        chunk_paging_progressive_boot = env.chunk_progressive_boot;
        chunk_paging_boot_window = env.chunk_boot_window();
        chunk_paging_boot_step_chunks = env.chunk_boot_step_chunks();
        const int32_t hi = env.chunk_grow_high_mb();
        const int32_t lo = env.chunk_shrink_low_mb();
        if (lo >= hi) {
            reject_chunk_paging(format("LLAMA_MOE_CHUNK_SHRINK_LOW_MB=%d must be < "
                          "LLAMA_MOE_CHUNK_GROW_HIGH_MB=%d (hysteresis band would be empty)",
                          (int) lo, (int) hi));
        }
        chunk_paging_watermarks.grow_high_kb  = (int64_t) hi * 1024;
        chunk_paging_watermarks.shrink_low_kb = (int64_t) lo * 1024;
        chunk_paging_watermarks.grow_needs_shortage = !chunk_paging_grow_headroom;
    }
}



int32_t llama_moe_slot_runtime::impl::pool_group_of(size_t il) const {
    return il < chunk_pool_layer_group.size() ? chunk_pool_layer_group[il] : -1;
}



int32_t llama_moe_slot_runtime::impl::find_free_pos_for_group(int32_t gid) const {
    if (gid < 0) return -1;
    for (int32_t pos = (int32_t) chunk_pool_ledger.free.size() - 1; pos >= 0; --pos) {
        const int32_t idx = chunk_pool_ledger.free[(size_t) pos];
        if (idx >= 0 && (size_t) idx < chunk_pool.size() && chunk_pool[(size_t) idx].group == gid) {
            return pos;
        }
    }
    return -1;
}



bool llama_moe_slot_runtime::impl::has_free_for_group(int32_t gid) const {
    return find_free_pos_for_group(gid) >= 0;
}



int32_t llama_moe_slot_runtime::impl::select_group_for_restore(int32_t preferred_gid) const {
    if (chunk_pool_groups.empty()) return -1;
    if (preferred_gid >= 0) {
        if ((size_t) preferred_gid >= chunk_pool_groups.size()) return -1;
        const auto & grp = chunk_pool_groups[(size_t) preferred_gid];
        return grp.alive < grp.target ? preferred_gid : -1;
    }
    std::vector<int32_t> alive(chunk_pool_groups.size());
    std::vector<int32_t> target(chunk_pool_groups.size());
    for (size_t g = 0; g < chunk_pool_groups.size(); ++g) {
        alive[g]  = chunk_pool_groups[g].alive;
        target[g] = chunk_pool_groups[g].target;
    }
    return llama_moe::select_pool_group_for_restore(alive, target);
}



int32_t llama_moe_slot_runtime::impl::select_group_for_target_grow() const {
    if (chunk_pool_groups.empty()) return -1;
    std::vector<int32_t> cur(chunk_pool_groups.size());
    std::vector<int32_t> cap(chunk_pool_groups.size());
    for (size_t g = 0; g < chunk_pool_groups.size(); ++g) {
        cur[g] = chunk_pool_groups[g].target;
        cap[g] = chunk_pool_groups[g].init_target;
    }
    return llama_moe::select_pool_group_for_restore(cur, cap);
}



void llama_moe_slot_runtime::impl::sync_pool_group_targets_to_alive() {
    for (auto & grp : chunk_pool_groups) {
        grp.target = grp.alive;
    }
}



void llama_moe_slot_runtime::impl::restore_pool_group_targets_full() {
    for (auto & grp : chunk_pool_groups) {
        grp.target = grp.init_target;
    }
}



/// 半全局池：init 时创建 N 个 chunk（3 family），每个 buffer 只 map 一次；
/// 之后 alloc/free 只做 slab bind/unbind，不再做 HAP map/free。
bool llama_moe_slot_runtime::impl::make_pool_entry(chunk_pool_entry & pc, int32_t gid) {
    if (gid < 0 || (size_t) gid >= chunk_pool_groups.size()) return false;
    const auto & grp = chunk_pool_groups[(size_t) gid];
    pc.group = gid;
    ggml_init_params ip = { 3 * ggml_tensor_overhead(), nullptr, true };
    pc.ctx = ggml_init(ip);
    if (!pc.ctx) return false;
    for (size_t fi = 0; fi < pc.tensors.size(); ++fi) {
        const ggml_tensor * src = grp.src[fi];
        ggml_tensor * t = ggml_new_tensor_3d(pc.ctx, src->type,
                src->ne[0], src->ne[1], chunk_slots);
        if (!t || !moe_mark_compact_if_needed(grp.buft, t, grp.compact[fi])) {
            for (size_t fj = 0; fj < fi; ++fj) {
                moe_unmark_compact(grp.buft, pc.tensors[fj]);
            }
            ggml_free(pc.ctx);
            pc.ctx = nullptr;
            return false;
        }
        ggml_set_name(t, (std::string(ggml_get_name(src)) + ".pool").c_str());
        pc.tensors[fi] = t;
    }
    pc.buf = ggml_backend_alloc_ctx_tensors_from_buft(pc.ctx, grp.buft);
    if (!pc.buf || std::any_of(pc.tensors.begin(), pc.tensors.end(),
            [&](const ggml_tensor * t) { return !t || t->buffer != pc.buf; })) {
        for (ggml_tensor * pt : pc.tensors) {
            moe_unmark_compact(grp.buft, pt);
        }
        if (pc.buf) ggml_backend_buffer_free(pc.buf);
        pc.buf = nullptr;
        ggml_free(pc.ctx);
        pc.ctx = nullptr;
        return false;
    }
    ggml_backend_buffer_set_usage(pc.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    pc.bytes = ggml_backend_buffer_get_size(pc.buf);
    const auto procs = lookup_fixedva_procs(pc.buf);
    if (!procs.ext_prepare || !procs.ext_prepare(pc.buf)) {
        // 与 k8_alloc_chunk 的 fail-closed 回滚一致：只有确认 DSP unmap 成功才释放；
        // 否则 quarantine（进程级泄漏，无 UAF）。
        const bool unmapped = procs.ext_unmap && procs.ext_unmap(pc.buf);
        const auto act = llama_moe::classify_prepare(false, unmapped);
        if (act == llama_moe::prepare_action::free_buffer) {
            ggml_backend_buffer_free(pc.buf);
            ggml_free(pc.ctx);
            pc.buf = nullptr;
            pc.ctx = nullptr;
        } else {
            moe_log("chunk-pool: ext_prepare failed and unmap unconfirmed; quarantine buffer (intentional leak)");
            chunk_paging_alloc_blocked = true;
            pc.unmap_failed = true;
            // The backing stays mapped on the DSP; record it exactly once before
            // dropping the staging pointers so mapped-bytes / bank-fallback
            // guards see the quarantined bytes.
            paging_quarantined_bytes += pc.bytes;
            pc.buf = nullptr;   // 不释放，交给 quarantine
            pc.ctx = nullptr;
        }
        return false;
    }
    return true;
}



/// 压力 release：把一个**空闲**池 chunk unmap+free，真正把内存还回 OS。
/// 只处理 owner==-1（已在 free 栈里）的 chunk；floor 以下不动。
size_t llama_moe_slot_runtime::impl::trim_chunk_pool_one(int32_t preferred_idx) {
    if (!chunk_paging_pool_trim) return 0;
    if (decode_active.load(std::memory_order_relaxed) != 0) return 0;
    lookahead.drain();
    drain_prefill_workers(true);
    release_pf_delta_pool();
    if (chunk_pool_ledger.free.empty()) return 0;
    if (chunk_pool_alive <= chunk_pool_floor) return 0;
    int32_t free_pos = -1;
    if (preferred_idx >= 0) {
        for (int32_t pos = (int32_t) chunk_pool_ledger.free.size() - 1; pos >= 0; --pos) {
            if (chunk_pool_ledger.free[(size_t) pos] == preferred_idx) {
                free_pos = pos;
                break;
            }
        }
        if (free_pos < 0) return 0;
    } else if (chunk_pool_groups.size() <= 1) {
        free_pos = (int32_t) chunk_pool_ledger.free.size() - 1;
    } else {
        int32_t best_surplus = 0;
        for (int32_t pos = (int32_t) chunk_pool_ledger.free.size() - 1; pos >= 0; --pos) {
            const int32_t cand_idx = chunk_pool_ledger.free[(size_t) pos];
            if (cand_idx < 0 || (size_t) cand_idx >= chunk_pool.size()) continue;
            const int32_t gid = chunk_pool[(size_t) cand_idx].group;
            if (gid < 0 || (size_t) gid >= chunk_pool_groups.size()) continue;
            const int32_t surplus = chunk_pool_groups[(size_t) gid].alive - chunk_pool_groups[(size_t) gid].floor;
            if (surplus > best_surplus) {
                best_surplus = surplus;
                free_pos = pos;
            }
        }
        if (free_pos < 0) {
            free_pos = (int32_t) chunk_pool_ledger.free.size() - 1;
        }
    }
    const int32_t idx = chunk_pool_ledger.free[(size_t) free_pos];
    auto & pc = chunk_pool[(size_t) idx];
    if (!pc.buf || !pc.ctx) return 0;
    if (pc.unmap_failed) return 0;
    // The destination stack is only known after ext_unmap(). Reserve all
    // three before taking the free index: a bad_alloc here leaves the free
    // stack and the DSP mapping untouched, and the post-unmap commit below
    // cannot allocate. Otherwise an unmapped/freed chunk could escape the
    // ledger (and mapped-bytes recompute) under low memory.
    if (!llama_moe::reserve_pool_trim_slots(chunk_pool_ledger.vacant,
                chunk_pool_ledger.quarantined, chunk_pool_ledger.unmapped)) {
        moe_log("chunk-pool: trim ledger reserve failed pool=%d; keep free entry (no unmap)",
                (int) idx);
        return 0;
    }
    chunk_pool_ledger.free.erase(chunk_pool_ledger.free.begin() + free_pos);
    const size_t bytes = pc.bytes;
    const int32_t pc_gid = pc.group;
    const auto procs = lookup_fixedva_procs(pc.buf);
    const bool inject_fail = llama_moe::env::live_test_fail_pool_unmap();
    const bool unmapped = !inject_fail && procs.ext_unmap && procs.ext_unmap(pc.buf);
    if (inject_fail) {
        moe_log("chunk-pool: TEST fault_injection pool unmap fail pool=%d", (int) idx);
    }
    const auto action = llama_moe::classify_trim(true, true, false, unmapped,
            chunk_paging_pool_unmap_only);
    if (action == llama_moe::trim_action::quarantine) {
        // DSP unmap 未确认：不能 free（否则 UAF/设备 reboot 风险）。
        // 从 free 栈摘掉并标 quarantine；mapped 账本保持不变。
        pc.unmap_failed = true;
        chunk_pool_ledger.push_quarantined(idx);
        sync_pool_pager_budget();
        moe_log("chunk-pool: trim unmap NOT confirmed pool=%d; quarantine (intentional leak, no UAF)", (int) idx);
        return 0;
    }
    if (action == llama_moe::trim_action::unmap_only) {
        // 诊断臂：只确认 DSP unmap，不 free host buffer/ctx；不可复用、不报 reclaim 字节。
        pc.unmapped_only = true;
        chunk_pool_ledger.push_unmapped(idx);
        const bool accounted = llama_moe::release_pool_mapped_bytes(
                chunk_pool_bytes, chunk_pool_host_retained_bytes, bytes, true);
        if (!accounted) {
            moe_log("chunk-pool: unmap-only mapped ledger underflow pool=%d bytes=%zu "
                    "mapped=%zu; clamped", (int) idx, bytes, chunk_pool_bytes);
        }
        sync_pool_pager_budget();
        recompute_window_bytes();
        pool_check_invariants("unmap-only");
        moe_log("chunk-pool: unmap-only pool=%d mapped=%.2f MiB host_retained=%.2f MiB "
                "(DSP unmapped, host buffer retained; diagnostic)",
                (int) idx, chunk_pool_bytes / 1024.0 / 1024.0,
                chunk_pool_host_retained_bytes / 1024.0 / 1024.0);
        if (chunk_paging_trace) {
            moe_profile_log("{\"ev\":\"chunk-pool-unmap-only\",\"pool\":%d,"
                    "\"bytes\":%zu,\"alive\":%d,\"mapped_bytes\":%zu,"
                    "\"host_retained_bytes\":%zu}",
                    (int) idx, bytes, (int) chunk_pool_alive, chunk_paging_mapped_bytes,
                    chunk_pool_host_retained_bytes);
        }
        return 0;
    }
    ggml_backend_buffer_free(pc.buf);
    ggml_free(pc.ctx);
    pc.buf = nullptr;
    pc.ctx = nullptr;
    pc.tensors = {};
    pc.bytes = 0;
    if (!llama_moe::release_pool_mapped_bytes(
            chunk_pool_bytes, chunk_pool_host_retained_bytes, bytes, false)) {
        moe_log("chunk-pool: trim mapped ledger underflow pool=%d bytes=%zu mapped=%zu; "
                "clamped", (int) idx, bytes, chunk_pool_bytes);
    }
    --chunk_pool_alive;
    if (pc_gid >= 0 && (size_t) pc_gid < chunk_pool_groups.size() &&
        chunk_pool_groups[(size_t) pc_gid].alive > 0) {
        --chunk_pool_groups[(size_t) pc_gid].alive;
    }
    chunk_pool_ledger.vacant.push_back(idx);
    pool_check_invariants("trim");
    sync_pool_pager_budget();
    recompute_window_bytes();
    if (chunk_paging_trace) {
        moe_profile_log("{\"ev\":\"chunk-pool-trim\",\"pool\":%d,\"group\":%d,\"alive\":%d,"
                "\"bytes_freed\":%zu,\"mapped_bytes\":%zu,\"generation\":%llu}",
                (int) idx, (int) pc_gid, (int) chunk_pool_alive, bytes, chunk_paging_mapped_bytes,
                (unsigned long long) window_generation);
    }
    return bytes;
}



/// 压力 restore：把 trim 掉的池 chunk 重新创建并 map 一次（只补到 target）。
size_t llama_moe_slot_runtime::impl::restore_chunk_pool_one(int64_t pressure_reserve_kib, int32_t preferred_gid) {
    if (chunk_paging_alloc_blocked || chunk_pool_alive >= chunk_pool_target) return 0;
    const int32_t gid = select_group_for_restore(preferred_gid);
    if (gid < 0) return 0;
    auto & grp = chunk_pool_groups[(size_t) gid];
    const size_t need_bytes = grp.chunk_bytes > 0 ? grp.chunk_bytes : chunk_paging_chunk_bytes;
    if (default_global && chunk_pool_share_slots) {
        const int64_t reserve_kib = std::max({pressure_reserve_kib, chunk_paging_grow_floor_kb,
                (int64_t) env.chunk_grow_high_mb() * 1024});
        if (pressure_read_avail_kb() < reserve_kib + (int64_t) ((need_bytes + 1023) / 1024))
            return 0;
    }
    int32_t idx = -1;
    const bool reuse = !chunk_pool_ledger.vacant.empty();
    if (reuse) idx = chunk_pool_ledger.vacant.back();
    else idx = (int32_t) chunk_pool.size();
    // Reserve the directory entry and the free-stack slot *before* creating
    // the DSP mapping. Publishing must not allocate: otherwise a bad_alloc
    // after make_pool_entry() would leave a mapped buffer outside the
    // directory (no teardown, no quarantine accounting) under low memory.
    // A failure here changes nothing: the vacant index is still on the stack
    // and no mapping exists.
    bool reserved = true;
    if (chunk_paging_test_fail_pool_publish > 0) {
        --chunk_paging_test_fail_pool_publish;
        moe_log("chunk-pool: TEST fault_injection pool publish reserve fail (remaining %d) "
                "alive=%d entries=%zu free=%zu vacant=%zu mapped=%zu",
                (int) chunk_paging_test_fail_pool_publish, (int) chunk_pool_alive,
                chunk_pool.size(), chunk_pool_ledger.free.size(),
                chunk_pool_ledger.vacant.size(), chunk_paging_mapped_bytes);
        reserved = false;
    } else {
        reserved = llama_moe::reserve_pool_publish_slot(
                chunk_pool, chunk_pool_ledger.free, !reuse);
    }
    if (!reserved) {
        pool_check_invariants("pool-publish-fail");
        return 0;
    }
    if (reuse) chunk_pool_ledger.vacant.pop_back();
    chunk_pool_entry pc;
    if (!make_pool_entry(pc, gid)) {
        if (reuse) chunk_pool_ledger.vacant.push_back(idx);
        return 0;
    }
    // From here on the entry vector and free stack have capacity, and both
    // chunk_pool_entry and int32_t are nothrow-movable/copyable. No
    // allocation can escape between the mapping and its directory publish.
    static_assert(std::is_nothrow_move_constructible<chunk_pool_entry>::value &&
                  std::is_nothrow_move_assignable<chunk_pool_entry>::value,
                  "chunk_pool_entry must stay nothrow-movable for atomic publish");
    if (reuse) {
        chunk_pool[(size_t) idx] = std::move(pc);
    } else {
        chunk_pool.push_back(std::move(pc));
    }
    chunk_pool_ledger.free.push_back(idx);
    chunk_pool_bytes += chunk_pool[(size_t) idx].bytes;
    ++chunk_pool_alive;
    ++grp.alive;
    pool_check_invariants("restore");
    sync_pool_pager_budget();
    recompute_window_bytes();
    if (chunk_paging_trace) {
        moe_profile_log("{\"ev\":\"chunk-pool-restore\",\"pool\":%d,\"group\":%d,\"alive\":%d,"
                "\"bytes\":%zu,\"mapped_bytes\":%zu,\"generation\":%llu}",
                (int) idx, (int) gid, (int) chunk_pool_alive, chunk_pool[(size_t) idx].bytes,
                chunk_paging_mapped_bytes, (unsigned long long) window_generation);
    }
    return chunk_pool[(size_t) idx].bytes;
}



/// debug-only：检查 owner / free-list / vacant 的唯一性与索引范围。
void llama_moe_slot_runtime::impl::pool_check_invariants(const char * where) {
    if (!chunk_paging_pool_debug) return;
    if (!chunk_pool_ledger.check(nullptr, chunk_pool_share_slots)) {
        moe_log("POOLDBG %s: ledger check failed", where);
    }
    std::vector<int32_t> mark(chunk_pool.size(), 0);
    for (int32_t idx : chunk_pool_ledger.free) {
        if (idx < 0 || (size_t) idx >= chunk_pool.size()) {
            moe_log("POOLDBG %s: free idx out of range %d", where, (int) idx);
            continue;
        }
        if (mark[(size_t) idx]++ != 0) {
            moe_log("POOLDBG %s: duplicate free idx %d", where, (int) idx);
        }
    }
    for (size_t il = 0; il < chunk_pool_ledger.owner.size(); ++il) {
        const int32_t expect_gid = pool_group_of(il);
        for (size_t g = 0; g < chunk_pool_ledger.owner[il].size(); ++g) {
            const int32_t idx = chunk_pool_ledger.owner[il][(size_t) g];
            if (idx < 0) continue;
            if ((size_t) idx >= chunk_pool.size()) {
                moe_log("POOLDBG %s: owner out of range layer=%zu g=%zu idx=%d", where, il, g, (int) idx);
                continue;
            }
            if (expect_gid >= 0 && chunk_pool[(size_t) idx].group != expect_gid) {
                moe_log("POOLDBG %s: owner group mismatch layer=%zu g=%zu idx=%d expect=%d got=%d",
                        where, il, g, (int) idx, (int) expect_gid, (int) chunk_pool[(size_t) idx].group);
            }
            if (mark[(size_t) idx]++ != 0 && !chunk_pool_share_slots) {
                moe_log("POOLDBG %s: owner duplicates free/vacant/owner idx=%d layer=%zu g=%zu",
                        where, (int) idx, il, g);
            }
            if (!chunk_pool[(size_t) idx].buf && !chunk_pool[(size_t) idx].slots) {
                moe_log("POOLDBG %s: owner points to empty entry idx=%d layer=%zu g=%zu",
                        where, (int) idx, il, g);
            }
        }
    }
    for (int32_t idx : chunk_pool_ledger.vacant) {
        if (idx < 0 || (size_t) idx >= chunk_pool.size()) {
            moe_log("POOLDBG %s: vacant idx out of range %d", where, (int) idx);
        } else if (mark[(size_t) idx]++ != 0) {
            moe_log("POOLDBG %s: vacant duplicates free/owner idx=%d", where, (int) idx);
        }
    }
    for (int32_t idx : chunk_pool_ledger.pf_borrowed) {
        if (idx < 0 || (size_t) idx >= chunk_pool.size()) {
            moe_log("POOLDBG %s: pf_borrowed idx out of range %d", where, (int) idx);
        } else if (mark[(size_t) idx]++ != 0) {
            moe_log("POOLDBG %s: pf_borrowed duplicates free/owner/vacant idx=%d", where, (int) idx);
        }
    }
    int32_t sum_alive = 0, sum_target = 0;
    for (const auto & grp : chunk_pool_groups) {
        sum_alive  += grp.alive;
        sum_target += grp.target;
    }
    if (sum_alive != chunk_pool_alive) {
        moe_log("POOLDBG %s: group alive sum %d != chunk_pool_alive %d", where, (int) sum_alive, (int) chunk_pool_alive);
    }
    if (sum_target != chunk_pool_target) {
        moe_log("POOLDBG %s: group target sum %d != chunk_pool_target %d", where, (int) sum_target, (int) chunk_pool_target);
    }
}



/// trim/restore 后让 pager 的逻辑 cap 跟随“可用池条目”，避免继续 offer 不可能的 alloc。
/// 不可用 = 已 trim 掉（vacant）或 unmap 未确认 quarantine 的条目。
void llama_moe_slot_runtime::impl::sync_pool_pager_budget() {
    if (!pager || chunk_paging_pool_chunks_eff <= 0 || !chunk_paging_pool_churn) return;
    // Shared backings grow on demand; physical entries and logical bindings
    // have different budgets. Allocation enforces the physical pool limit.
    if (chunk_pool_share_slots) return;
    const int32_t base = pager->n_layers() * pager->base_chunks();
    const int32_t cap = chunk_pool_budget_cap > 0 ? chunk_pool_budget_cap
                                                  : base + chunk_pool_target;
    const int32_t usable = std::max(0, chunk_pool_alive
            - (int32_t) chunk_pool_ledger.quarantined.size()
            - (int32_t) chunk_pool_ledger.unmapped.size());
    int32_t want = std::min(cap, base + usable);
    want = std::max(want, base);
    pager->set_budget(want);
    chunk_paging_budget_chunks = want;
}



void llama_moe_slot_runtime::impl::init_chunk_pool(int64_t pressure_reserve_kib) {
    if (!chunk_paging || chunk_paging_pool_chunks_eff <= 0) {
        return;
    }
    if (chunk_paging_layers.empty()) {
        return;
    }
    const size_t il0 = (size_t) chunk_paging_layers[0];
    if (il0 >= window_arenas.size() || !window_arenas[il0]) {
        throw std::runtime_error("chunk-pool: first paging layer has no arena");
    }
    auto & arena0 = *window_arenas[il0];
    if (arena0.k8_entries.size() != 3) {
        throw std::runtime_error("chunk-pool: requires the 3-family split layout");
    }
    // Partition participating layers into layout-compatible pool groups by
    // (fam, compact_q3k, type, shape, stride, buffer_type). Homogeneous
    // models produce a single group; mixed-precision MoE bundles (e.g.
    // Q3_K compact + Q2_K) get one partition per layout signature so layers
    // never share incompatible physical backings.
    chunk_pool_groups.clear();
    chunk_pool_layer_group.assign(layers.size(), -1);
    std::vector<int32_t> group_rep_layer;
    const size_t base_n = (size_t) std::max(1, pager->base_chunks());
    for (int32_t il : chunk_paging_layers) {
        const auto & arena = window_arenas.at((size_t) il);
        if (!arena || arena->k8_entries.size() != arena0.k8_entries.size()) {
            throw std::runtime_error(format("chunk-pool: incompatible family count at layer %d", il));
        }
        for (size_t i = 0; i < arena->k8_entries.size(); ++i) {
            const auto & e = arena->k8_entries[i];
            if (!e.view || !e.view->buffer) {
                throw std::runtime_error(format("chunk-pool: missing weight tensor at layer %d family %zu", il, i));
            }
        }
        int32_t matched_gid = -1;
        for (size_t g = 0; g < chunk_pool_groups.size(); ++g) {
            const auto & rep = *window_arenas.at((size_t) group_rep_layer[g]);
            bool same = true;
            for (size_t i = 0; i < rep.k8_entries.size(); ++i) {
                const auto & a = rep.k8_entries[i];
                const auto & b = arena->k8_entries[i];
                if (a.fam != b.fam || a.compact_q3k != b.compact_q3k ||
                    a.view->type != b.view->type ||
                    !ggml_are_same_shape(a.view, b.view) || !ggml_are_same_stride(a.view, b.view) ||
                    ggml_backend_buffer_get_type(a.view->buffer) != ggml_backend_buffer_get_type(b.view->buffer)) {
                    same = false;
                    break;
                }
            }
            if (same) {
                matched_gid = (int32_t) g;
                break;
            }
        }
        if (matched_gid < 0) {
            matched_gid = (int32_t) chunk_pool_groups.size();
            chunk_pool_group grp;
            grp.buft = ggml_backend_buffer_get_type(arena->k8_entries[0].view->buffer);
            grp.chunk_bytes = arena->bytes / base_n;
            for (size_t fi = 0; fi < grp.src.size(); ++fi) {
                grp.src[fi]     = arena->k8_entries[fi].view;
                grp.compact[fi] = arena->k8_entries[fi].compact_q3k;
                if (chunk_pool_share_slots) {
                    if (env.htp_packed_dir.empty())
                        throw std::runtime_error("chunk-pool: shared slots require offline tiled weights");
                    grp.slot_bytes[fi] = moe_packed_slot_bytes(grp.buft, grp.src[fi], grp.compact[fi]);
                    if (!grp.slot_bytes[fi]) throw std::runtime_error("chunk-pool: unsupported shared weight layout");
                }
            }
            chunk_pool_groups.push_back(grp);
            group_rep_layer.push_back(il);
        }
        chunk_pool_groups[(size_t) matched_gid].n_layers++;
        chunk_pool_layer_group[(size_t) il] = matched_gid;
    }
    if (pager) {
        std::vector<int32_t> pager_groups((size_t) pager->n_layers(), 0);
        for (int32_t pl = 0; pl < pager->n_layers(); ++pl) {
            const size_t il = (size_t) chunk_paging_layers[(size_t) pl];
            if (il < chunk_pool_layer_group.size() && chunk_pool_layer_group[il] >= 0) {
                pager_groups[(size_t) pl] = chunk_pool_layer_group[il];
            }
        }
        pager->set_layer_groups(std::move(pager_groups));
    }
    const int32_t n = chunk_paging_pool_chunks_eff;
    const int32_t extra_per_layer = std::max<int32_t>(0, pager->chunks_per_layer() - pager->base_chunks());
    std::vector<int32_t> group_layers(chunk_pool_groups.size(), 0);
    std::vector<int32_t> group_caps(chunk_pool_groups.size(), 0);
    for (size_t g = 0; g < chunk_pool_groups.size(); ++g) {
        group_layers[g] = chunk_pool_groups[g].n_layers;
        group_caps[g]   = chunk_pool_groups[g].n_layers * extra_per_layer;
    }
    const auto part_targets = llama_moe::partition_chunk_pool_targets(n, group_layers, group_caps);
    const auto part_floors  = llama_moe::partition_chunk_pool_targets(
            std::min(chunk_pool_floor, n), group_layers, part_targets);
    int32_t total_target = 0;
    for (size_t g = 0; g < chunk_pool_groups.size(); ++g) {
        chunk_pool_groups[g].init_target = part_targets[g];
        chunk_pool_groups[g].target      = part_targets[g];
        chunk_pool_groups[g].alive       = 0;
        chunk_pool_groups[g].floor       = part_floors[g];
        total_target += part_targets[g];
    }
    // owner 的列数必须是 pager 的 chunks_per_layer()，不能假设等于 chunk_slots：
    // W/chunk_slots 可以大于 chunk_slots（小 top-k 时 K 也可能大于它）。
    chunk_pool_ledger.init(layers.size(), (size_t) pager->chunks_per_layer());
    chunk_pool.clear();
    chunk_pool_ledger.free.clear();
    chunk_pool_ledger.vacant.clear();
    // Shared mode first appends one descriptor per layer/base chunk, then
    // growth chunks on demand. Reserve both groups up front: a later
    // reallocation inside restore_chunk_pool_one() would otherwise be the
    // only allocation between a DSP mapping and its directory entry.
    const size_t base_entries = chunk_pool_share_slots
            ? chunk_paging_layers.size() * (size_t) pager->base_chunks()
            : 0;
    chunk_pool.reserve(base_entries + (size_t) total_target);
    chunk_pool_ledger.free.reserve((size_t) total_target);
    global_pressure = chunk_pool_share_slots && chunk_paging_pool_trim &&
                      (env.global_pressure_present ? env.global_pressure : default_global);
    if (chunk_pool_share_slots) {
        for (int32_t il : chunk_paging_layers) {
            auto & st = layers[(size_t) il];
            auto & arena = *window_arenas[(size_t) il];
            const int32_t gid = chunk_pool_layer_group[(size_t) il];
            if (st.dec_pack_order.size() != st.shared_pack_order.size())
                throw std::runtime_error("chunk-pool: missing packed family order");
            for (size_t i = 0; i < st.shared_pack_order.size(); ++i) {
                const int fam = st.dec_bind_fams.at(st.dec_pack_order[i]);
                const auto & entries = arena.k8_entries;
                const auto entry = std::find_if(entries.begin(), entries.end(),
                        [&](const auto & e) { return e.fam == fam; });
                if (entry == entries.end()) throw std::runtime_error("chunk-pool: missing packed family");
                st.shared_pack_order[i] = (size_t) (entry - entries.begin());
            }
            // Preserve the worst simultaneous decode union (plus pending
            // prefetch capacity when live_union is inactive) while lending holes from any base group.
            const int64_t floor = llama_moe::chunk_required_base_slots(
                    window_max_rows, (int32_t) model.hparams.n_expert_used, n_expert,
                    prefetch_slots, live_union_active && prefetch_unified);
            st.spare_base_slots.store((int32_t) std::max<int64_t>(0, pager->base_slots() - floor));
            for (int32_t g = 0; g < pager->base_chunks(); ++g) {
                chunk_pool_entry pc;
                pc.group = gid;
                for (size_t f = 0; f < pc.tensors.size(); ++f)
                    pc.tensors[f] = arena.k8_entries[f].peers[(size_t) g];
                pc.slots.reset(new llama_moe::shared_chunk_slots(st.k8_group_width));
                pc.slots->primary = st.shared_binding_base + g;
                pc.slots->loan_budget = &st.spare_base_slots;
                pc.slots->bindings = 1;
                st.shared_chunks[(size_t) g] = pc.slots.get();
                chunk_pool_ledger.owner[(size_t) il][(size_t) g] = (int32_t) chunk_pool.size();
                // Arena owns the tensors and backing. Pool descriptor owns only slot metadata.
                chunk_pool.push_back(std::move(pc));
            }
        }
    }
    chunk_pool_target = total_target;
    chunk_pool_alive = 0;
    size_t total_bytes = 0;
    if (!chunk_pool_share_slots) {
        for (size_t gid = 0; gid < chunk_pool_groups.size(); ++gid) {
            auto & grp = chunk_pool_groups[gid];
            for (int32_t i = 0; i < grp.init_target; ++i) {
                chunk_pool_entry pc;
                if (!make_pool_entry(pc, (int32_t) gid)) {
                    throw std::runtime_error("chunk-pool: entry creation failed");
                }
                total_bytes += pc.bytes;
                const int32_t idx = (int32_t) chunk_pool.size();
                chunk_pool_ledger.free.push_back(idx);
                chunk_pool.push_back(std::move(pc));
                ++grp.alive;
                ++chunk_pool_alive;
            }
        }
    }
    chunk_pool_bytes = total_bytes;
    if (default_global && chunk_pool_share_slots) {
        while (chunk_pool_alive < chunk_pool_target && restore_chunk_pool_one(pressure_reserve_kib) > 0) {
            // Each allocation rechecks available memory before mapping the next chunk.
        }
    }
    recompute_window_bytes();
    if (chunk_pool_groups.size() > 1) {
        for (size_t g = 0; g < chunk_pool_groups.size(); ++g) {
            const auto & grp = chunk_pool_groups[g];
            moe_log("chunk-paging: pool group[%zu] layers=%d target=%d alive=%d floor=%d "
                    "type=%s compact_q3k=%d chunk_bytes=%.2f MiB",
                    g, (int) grp.n_layers, (int) grp.target, (int) grp.alive, (int) grp.floor,
                    ggml_type_name(grp.src[0]->type), (int) grp.compact[0],
                    (double) grp.chunk_bytes / 1024.0 / 1024.0);
        }
    }
    moe_log("chunk-paging: pool chunks=%d groups=%zu bytes=%.2f MiB mapped=%.2f MiB host_retained=%.2f MiB "
            "(base %d + pool %d maps)",
            total_target, chunk_pool_groups.size(), (double) chunk_pool_bytes / 1024.0 / 1024.0,
            (double) chunk_paging_mapped_bytes / 1024.0 / 1024.0,
            (double) chunk_pool_host_retained_bytes / 1024.0 / 1024.0,
            (int) chunk_paging_layers.size(), chunk_pool_alive);
    if (chunk_paging_trace) {
        moe_profile_log("{\"ev\":\"chunk-paging-pool\",\"chunks\":%d,\"groups\":%zu,\"bytes\":%zu,"
                "\"mapped_bytes\":%zu,\"host_retained_bytes\":%zu,\"free\":%d,"
                "\"generation\":%llu}",
                total_target, chunk_pool_groups.size(), chunk_pool_bytes, chunk_paging_mapped_bytes,
                chunk_pool_host_retained_bytes,
                (int) chunk_pool_ledger.free.size(),
                (unsigned long long) window_generation);
    }
}



void llama_moe_slot_runtime::impl::free_chunk_pool() {
    release_pf_delta_pool();
    for (auto & pc : chunk_pool) {
        if (pc.unmap_failed) {
            paging_quarantined_bytes += pc.bytes;
            continue;   // quarantine：不释放（进程退出时泄漏，但无 UAF）
        }
        if (pc.buf) {
            if (!pc.unmapped_only) {
                const auto procs = lookup_fixedva_procs(pc.buf);
                const bool unmapped = procs.ext_unmap && procs.ext_unmap(pc.buf);
                if (!unmapped) {
                    paging_quarantined_bytes += pc.bytes;
                    continue;   // fail-closed
                }
            }
            ggml_backend_buffer_free(pc.buf);
        }
        if (pc.ctx) ggml_free(pc.ctx);
    }
    chunk_pool.clear();
    chunk_pool_groups.clear();
    chunk_pool_layer_group.clear();
    chunk_pool_ledger.clear();
    chunk_pool_bytes = 0;
    chunk_pool_host_retained_bytes = 0;
    chunk_pool_target = 0;
    chunk_pool_alive = 0;
    chunk_pool_budget_cap = 0;
}



/// 清掉所有与「哪些层参与分页」相关的运行期状态（不碰 pager / 池本身）。
/// 只用于 init 早期：pager 还没建出来的时候。
void llama_moe_slot_runtime::impl::clear_chunk_paging_state() {
    chunk_paging_layers.clear();
    chunk_paging_layer_slot.clear();
    chunk_paging_base_chunks = 0;
    progressive_boot.reset();
}



/// decode 窗口丢了（arena 构建失败 / dec 绑定失败）之后的 paging 决策：
/// 分页依赖「每层一个活 arena + dec 绑定」，窗口一关就不能继续分页。
///   - 显式 `LLAMA_MOE_CHUNK_PAGING=1`：用户要求的路径不可用 → 明确报错；
///   - auto（default_global）：同步关掉 paging 并清空参与层列表，让
///     init_chunk_paging()/init_chunk_pool() 直接返回，继续跑共享 bank。
/// 曾经的 bug：只 free_arenas() + decode_window=0，chunk_paging 仍为真、
/// chunk_paging_layers 非空，init_chunk_paging() 在空 window_arenas 上越界。
void llama_moe_slot_runtime::impl::disable_chunk_paging_after_window_loss(const std::string & why, const char * stage) {
    if (!chunk_paging) {
        return;
    }
    if (!default_global) {
        throw std::runtime_error("LLAMA_MOE_CHUNK_PAGING=1: " + why +
                " (the chunk pager needs one live arena per layer)");
    }
    chunk_paging = false;
    clear_chunk_paging_state();
    moe_log("chunk-paging: auto-selected paging disabled after %s; "
            "continuing on the shared bank (window closed)", stage);
}



/// Sum of the real base arenas used by both init_chunk_paging() and the
/// auto byte gate. Returns 0 if any paging layer has no arena; callers let
/// the normal init path report the missing arena instead of silently
/// switching layouts.
size_t llama_moe_slot_runtime::impl::chunk_paging_base_bytes_from_arenas() const {
    size_t base_bytes = 0;
    for (const int32_t il : chunk_paging_layers) {
        if (il < 0 || (size_t) il >= window_arenas.size() ||
                !window_arenas[(size_t) il]) {
            return 0;
        }
        base_bytes += window_arenas[(size_t) il]->bytes;
    }
    return base_bytes;
}



/// P1: after build_arenas() the paging layout is physically known. Auto
/// selection must use the same per-chunk bytes as init_chunk_paging()
/// (base_bytes / n_pl / base_n over the real arena get_size values) before
/// it commits to the global pool. If MAX_MAPS/reserve and the byte budget
/// leave no growth chunk, the caller must rebuild the ordinary per-layer
/// window (construction) or stay on the shared bank (recovery) instead of
/// letting init_chunk_paging() throw on a zero-sized pool. Explicit
/// LLAMA_MOE_GLOBAL_POOL=1 is left alone so its original hard error stays.
/// Returns false when auto paging has no growth chunk.
bool llama_moe_slot_runtime::impl::chunk_paging_auto_byte_gate() {
    if (!chunk_paging ||
            !llama_moe::auto_paging_byte_gate_applies(
                    default_global, env.global_pool)) {
        return true;
    }
    if (ownership_group != 1) {
        return true;
    }
    const int32_t n_pl = (int32_t) chunk_paging_layers.size();
    if (n_pl <= 0 || chunk_slots <= 0 || window_arenas.empty()) {
        return true;
    }
    const size_t il0 = (size_t) chunk_paging_layers[0];
    if (il0 >= layer_width.size() || layer_width[il0] <= 0) {
        return true;
    }
    // All auto layers have the same 88-slot width and the same chunk_slots;
    // init_chunk_paging() likewise derives chunks from the first layer.
    const int32_t chunks = layer_width[il0] / chunk_slots;
    const int32_t base_n = std::max(1, chunk_paging_base_chunks);
    const size_t base_bytes = chunk_paging_base_bytes_from_arenas();
    if (base_bytes == 0) {
        // Let init_chunk_paging() report the missing arena; do not silently
        // rebuild a different layout here.
        return true;
    }
    if (llama_moe::pool_auto_growth_capacity_from_base(
            chunk_paging_pool_chunks, n_pl, chunks, chunk_paging_budget_mb,
            base_bytes, chunk_paging_max_maps, chunk_paging_map_reserve, base_n)) {
        return true;
    }
    moe_log("chunk-paging: auto selection disabled after arena build: "
            "base_bytes=%zu chunk_bytes=%zu budget_mb=%d max_maps=%d reserve=%d "
            "leave no growth chunk",
            base_bytes,
            llama_moe::pool_chunk_bytes_from_base(base_bytes, n_pl, base_n),
            (int) chunk_paging_budget_mb, (int) chunk_paging_max_maps,
            (int) chunk_paging_map_reserve);
    return false;
}



/// arena / dec binding 就绪后：校验 chunk 拓扑、建 pager、只映射 base chunk。
void llama_moe_slot_runtime::impl::init_chunk_paging(bool restoring_at_boundary) {
    if (!chunk_paging) {
        return;
    }
    const int32_t K = (int32_t) k8_backings;
    const int32_t n_pl = (int32_t) chunk_paging_layers.size();
    // 先校验再索引：配置阶段只覆盖「有 decode 窗口的启用层」，而 arena 只在
    // decode_window>0 且绑定成功时才存在。任何一个分页层没有 arena（例如
    // build_arenas() 失败后走了 free_arenas()）都在这里明确拒绝，不能先读
    // chunk_paging_layers[0] / window_arenas[il]。
    if (n_pl <= 0) {
        throw std::runtime_error("chunk-paging: no layer is eligible for paging");
    }
    if (window_arenas.empty() || (size_t) chunk_paging_layers[0] >= layer_width.size()) {
        throw std::runtime_error(
            "chunk-paging: no decode-window arena (build_arenas() failed or the window was "
            "closed); refusing to start the pager without per-layer arenas");
    }
    const int32_t width = layer_width[(size_t) chunk_paging_layers[0]];
    // per = 每个 chunk 的 slot 数（= chunk_slots），不是 chunk 数。
    // 2026-11-19 真机 D2 首次运行暴露：写成 width/chunk_slots 会把 8（chunk 数）
    // 当成 slot 数去比对 base tensor 的 ne[2]（=10），init 直接拒绝。
    const int32_t per = chunk_slots;
    const int32_t chunks = width / chunk_slots;
    const int32_t base_n = std::max(1, chunk_paging_base_chunks);

    chunk_paging_layer_slot.assign(layers.size(), -1);
    for (int32_t pl = 0; pl < n_pl; ++pl) {
        chunk_paging_layer_slot[(size_t) chunk_paging_layers[(size_t) pl]] = pl;
    }

    // 每层布局核实：只验证 arena 拓扑并返回本层页表掩码，随后再发布到 layer 状态。
    ggml_backend_buffer_type_t family_buft = nullptr;
    for (int32_t pl = 0; pl < n_pl; ++pl) {
        const size_t il = (size_t) chunk_paging_layers[(size_t) pl];
        if (il >= window_arenas.size()) {
            throw std::runtime_error(format("chunk-paging: layer %zu has no arena slot "
                    "(arenas=%zu)", il, window_arenas.size()));
        }
        auto & arena = window_arenas[il];   // ownership_group==1 → arena index == layer
        if (!arena) {
            throw std::runtime_error(format("chunk-paging: layer %zu has no arena", il));
        }
        const auto layer_plan = validate_paging_arena_layer(
                il, *arena, chunks, per, K, base_n, family_buft);
        auto & st = layers[il];
        st.k8_group_width = per;
        st.k8_backings = K;
        if (global_spare_target) st.global_clock = &global_access_age;
        if (chunk_pool_share_slots) st.shared_binding_base = 1 + (int32_t) il * 8;
        // 只常驻 base chunk（chunk 0..base-1）；其余 chunk 的 slot 在页表里标记为
        // absent（inactive）。base 数见配置阶段的 P1 公式（rows==1 时也要
        // 覆盖 top_k + 预读保留位，不再恒为 1）。
        st.k8_missing = layer_plan.k8_missing;
    }

    // P1：base_bytes 含 base_chunks 个 chunk，单 chunk 字节按 n_pl 和 base_n
    // 均分；与 chunk_paging_auto_byte_gate() 使用同一个 helper/口径。
    const size_t base_bytes = chunk_paging_base_bytes_from_arenas();
    paging_pager_request request;
    request.n_layers = n_pl;
    request.width = width;
    request.slots_per_chunk = chunk_slots;
    request.chunks_per_layer = chunks;
    request.base_chunks = base_n;
    request.rows = std::max<int32_t>(1, window_max_rows);
    request.n_expert_used = (int32_t) model.hparams.n_expert_used;
    request.n_expert = (int32_t) n_expert;
    request.prefetch_slots = (int32_t) prefetch_slots;
    request.live_union = live_union_active && prefetch_unified;
    request.hot_age = chunk_paging_hot_age;
    request.grow_burst = chunk_paging_grow_burst;
    request.grow_floor_kb = chunk_paging_grow_floor_kb;
    request.budget_mb = chunk_paging_budget_mb;
    request.budget_chunks_cfg = chunk_paging_budget_chunks_cfg;
    request.max_maps = chunk_paging_max_maps;
    request.map_reserve = chunk_paging_map_reserve;
    request.pool_chunks = chunk_paging_pool_chunks;
    request.pool_churn = chunk_paging_pool_churn;
    request.global_pool = chunk_paging_global_pool;
    request.share_slots = chunk_pool_share_slots;
    request.base_bytes = base_bytes;
    const auto pager_plan = build_paging_pager_plan(request);
    const auto & cfg = pager_plan.cfg;
    const size_t chunk_bytes_one = pager_plan.chunk_bytes;

    // 账本口径（ROADMAP §4.3 / moe-window-resize / check-w80-pressure 依赖）：
    // window_bytes 保持"配置全窗字节"不变；paging 自己的"当前映射字节"另记。
    chunk_paging_full_bytes = pager_plan.full_bytes;
    chunk_paging_mapped_bytes = pager_plan.mapped_bytes;
    chunk_paging_chunk_bytes = pager_plan.chunk_bytes;
    window_bytes = pager_plan.full_bytes;
    if (pager_plan.sets_pool_chunks_eff) {
        chunk_paging_pool_chunks_eff = pager_plan.pool_chunks_eff;
    }
    if (pager_plan.sets_pool_budget_cap) {
        chunk_pool_budget_cap = pager_plan.pool_budget_cap;
    }
    if (pager_plan.global_pool_empty_error) {
        throw std::runtime_error("LLAMA_MOE_GLOBAL_POOL=1 but pool chunks clamp to 0; "
                                 "increase LLAMA_MOE_CHUNK_POOL_CHUNKS / MAX_MAPS");
    }
    pager.reset(new llama_moe::chunk_pager(cfg));
    if (pager->base_chunks() != chunk_paging_base_chunks) {
        throw std::runtime_error(format("chunk-paging: pager base_chunks=%d disagrees with "
                "runtime base_chunks=%d", (int) pager->base_chunks(),
                (int) chunk_paging_base_chunks));
    }
    chunk_paging_budget_chunks = cfg.max_resident_chunks;

    // Optional entropy-aware layer eviction weights ("layer:target_width,..."):
    // layers with smaller target width (more concentrated expert routing) receive
    // higher eviction priority so memory-pressure shrink sheds them before dispersed
    // early/mid layers, and prealloc fills dispersed layers first.
    std::vector<int32_t> prealloc_order((size_t) n_pl);
    std::vector<int32_t> evict_prio((size_t) n_pl, 0);
    std::vector<int32_t> target_wt((size_t) n_pl, 0);
    bool any_evict_weight = false;
    for (int32_t pl = 0; pl < n_pl; ++pl) prealloc_order[(size_t) pl] = pl;
    if (!env.chunk_evict_weights.empty()) {
        const char * p_str = env.chunk_evict_weights.c_str();
        while (*p_str) {
            while (*p_str == ',' || *p_str == ' ' || *p_str == '\t') ++p_str;
            if (!*p_str) break;
            char * end1 = nullptr;
            const long il = std::strtol(p_str, &end1, 10);
            if (end1 == p_str || *end1 != ':') break;
            char * end2 = nullptr;
            const long wt = std::strtol(end1 + 1, &end2, 10);
            if (end2 == end1 + 1) break;
            const int32_t pl = (il >= 0 && (size_t) il < layers.size()) ? chunk_paging_pl((size_t) il) : -1;
            if (pl >= 0 && pl < n_pl && wt > 0) {
                evict_prio[(size_t) pl] = 1000 - (int32_t) wt;
                target_wt[(size_t) pl] = (int32_t) wt;
                any_evict_weight = true;
            }
            p_str = end2;
        }
        if (any_evict_weight) {
            double sum_wt_init = 0.0;
            int32_t n_wt_init = 0;
            for (int32_t pl = 0; pl < n_pl; ++pl) {
                if (target_wt[(size_t) pl] > 0) {
                    sum_wt_init += (double) target_wt[(size_t) pl];
                    ++n_wt_init;
                }
            }
            const int32_t default_prio = 1000 - (int32_t) std::lround(n_wt_init > 0 ? sum_wt_init / (double) n_wt_init : 100.0);
            for (int32_t pl = 0; pl < n_pl; ++pl) {
                if (target_wt[(size_t) pl] == 0) {
                    evict_prio[(size_t) pl] = default_prio;
                }
            }
            pager->set_evict_priority(evict_prio);
            std::stable_sort(prealloc_order.begin(), prealloc_order.end(), [&](int32_t a, int32_t b) {
                return evict_prio[(size_t) a] < evict_prio[(size_t) b];
            });
            moe_log("chunk-paging: entropy-aware eviction priority enabled (first_evict=L%d, last_evict=L%d)",
                    (int) chunk_paging_layers[(size_t) prealloc_order.back()],
                    (int) chunk_paging_layers[(size_t) prealloc_order.front()]);
        }
    }

    // Partition paging layers into layout-compatible quant groups (matching init_chunk_pool)
    // so online rebalancing only migrates chunks between layers with identical chunk layout/bytes.
    std::vector<int32_t> pager_layer_groups((size_t) n_pl, 0);
    std::vector<int32_t> pager_group_reps;
    for (int32_t pl = 0; pl < n_pl; ++pl) {
        const auto & arena = *window_arenas[(size_t) chunk_paging_layers[(size_t) pl]];
        int32_t matched_gid = -1;
        for (size_t g = 0; g < pager_group_reps.size(); ++g) {
            const auto & rep = *window_arenas[(size_t) chunk_paging_layers[(size_t) pager_group_reps[g]]];
            if (rep.k8_entries.size() != arena.k8_entries.size()) continue;
            bool same = true;
            for (size_t i = 0; i < rep.k8_entries.size(); ++i) {
                const auto & a = rep.k8_entries[i];
                const auto & b = arena.k8_entries[i];
                if (a.fam != b.fam || a.compact_q3k != b.compact_q3k ||
                    a.view->type != b.view->type ||
                    !ggml_are_same_shape(a.view, b.view) || !ggml_are_same_stride(a.view, b.view) ||
                    ggml_backend_buffer_get_type(a.view->buffer) != ggml_backend_buffer_get_type(b.view->buffer)) {
                    same = false;
                    break;
                }
            }
            if (same) {
                matched_gid = (int32_t) g;
                break;
            }
        }
        if (matched_gid < 0) {
            matched_gid = (int32_t) pager_group_reps.size();
            pager_group_reps.push_back(pl);
        }
        pager_layer_groups[(size_t) pl] = matched_gid;
    }
    pager->set_layer_groups(std::move(pager_layer_groups));

    {
        llama_moe::chunk_pager::rebalance_config rb_cfg;
        rb_cfg.enabled = !chunk_pool_share_slots && env.chunk_online_rebalance;
        pager->set_rebalance_config(rb_cfg);
    }

    // 只映射 base chunk（显式 host+DSP map），绝不在 init 映射其余 chunk。
    premap_chunk_paging_base(restoring_at_boundary);

    // 物理内存安全上限（仅限制本次 init prealloc 的初始分配量，不永久砍低 full_budget，
    // 这样与原神等大内存应用同时冷启动时，加载途中见 1.5 GiB 安全线即停手防 OOM/卡顿，
    // 事后原神退出、内存充裕时仍可自动 regrow 回满窗满速）。
    const int32_t max_total_chunks = n_pl * chunks;
    chunk_paging_full_budget_chunks = pager->budget() > 0 ? pager->budget() : max_total_chunks;
    int32_t prealloc_cap_chunks = chunk_paging_full_budget_chunks;
    const int64_t prealloc_reserve_kb = llama_moe::chunk_pager::resolve_prealloc_reserve_kib(
            chunk_paging_grow_high_explicit, chunk_paging_watermarks.grow_high_kb,
            chunk_paging_shrink_low_explicit, chunk_paging_watermarks.shrink_low_kb);
    if (chunk_paging_budget_mb == 0 && chunk_paging_pool_chunks_eff == 0 && !restoring_at_boundary) {
        const long avail_kb = pressure_read_avail_kb();
        if (avail_kb >= 0) {
            const int64_t base_total = (int64_t) n_pl * (int64_t) base_n;
            const int64_t total = (int64_t) max_total_chunks;
            const int64_t usable_bytes = std::max<int64_t>(0, (avail_kb - prealloc_reserve_kb) * 1024);
            const int64_t chunk_bytes = (int64_t) std::max<size_t>(1, chunk_bytes_one);
            int64_t ram_cap = base_total + usable_bytes / chunk_bytes;
            ram_cap = std::max<int64_t>(base_total, std::min<int64_t>(total, ram_cap));
            if (ram_cap < prealloc_cap_chunks) {
                prealloc_cap_chunks = (int32_t) ram_cap;
                pager->set_budget(prealloc_cap_chunks);
                chunk_paging_budget_chunks = prealloc_cap_chunks;
                moe_log("chunk-paging: physical RAM init cap %d chunks (full %d, avail=%.1f MiB, reserve=%.0f MiB)",
                        (int) prealloc_cap_chunks, (int) chunk_paging_full_budget_chunks,
                        avail_kb / 1024.0, prealloc_reserve_kb / 1024.0);
            }
        }
    }

    // 可选 init 预分配（LLAMA_MOE_CHUNK_PREALLOC=1）：把预算内的 growth chunk 在 load 阶段
    // 跨层 round-robin 均匀分配映射，消除 Turn 1 冷启动 miss 与逐 token alloc 抖动；
    // 当开启渐进式冷启动（LLAMA_MOE_PROGRESSIVE_BOOT=1）时，仅在 load 阶段同步分配到
    // W_boot（默认 64 slot）以实现 <1s 就绪，剩余 growth chunk 按完全相同的熵权顺序
    // 存入 progressive_boot 队列，随后在空闲/安全边界平滑扩至满额 W=176。
    progressive_boot.reset();
    if (chunk_paging_prealloc && !restoring_at_boundary &&
        chunk_paging_pool_chunks_eff == 0 && !chunk_paging_alloc_blocked) {
        const int64_t t_pre_start = now_ns();
        int32_t pre_count = 0;
        size_t pre_bytes = 0;
        const int64_t chunk_kb = (int64_t) ((chunk_bytes_one + 1023) / 1024);
        bool ram_stopped = false;
        auto try_prealloc_one = [&](int32_t pl, int32_t g) -> bool {
            if (pager->resident_chunks() >= prealloc_cap_chunks) {
                ram_stopped = true;
                return false;
            }
            const long avail_kb = pressure_read_avail_kb();
            if (avail_kb >= 0 && avail_kb - chunk_kb < prealloc_reserve_kb) {
                ram_stopped = true;
                return false;
            }
            const size_t b = k8_alloc_chunk((size_t) chunk_paging_layers[(size_t) pl], g, "prealloc");
            if (b == 0) {
                ram_stopped = true;
                return false;
            }
            ++pre_count;
            pre_bytes += b;
            return true;
        };

        llama_moe::progressive_boot_config pb_cfg{};
        pb_cfg.enabled           = chunk_paging_progressive_boot;
        pb_cfg.boot_window_slots = chunk_paging_boot_window;
        pb_cfg.step_chunks       = chunk_paging_boot_step_chunks;
        const auto plan = llama_moe::plan_progressive_boot(
                n_pl, (int32_t) base_n, (int32_t) chunks, (int32_t) chunk_slots,
                prealloc_cap_chunks, prealloc_order, target_wt, evict_prio,
                any_evict_weight, pb_cfg);

        for (const auto & op : plan.sync_ops) {
            if (chunk_paging_alloc_blocked || ram_stopped) break;
            if (!try_prealloc_one(op.pl, op.chunk)) break;
        }
        if (ram_stopped && pager->resident_chunks() < chunk_paging_full_budget_chunks) {
            chunk_paging_budget_chunks = pager->resident_chunks();
            pager->set_budget(chunk_paging_budget_chunks);
        } else if (pb_cfg.enabled && !plan.deferred_ops.empty() && !chunk_paging_alloc_blocked) {
            progressive_boot.arm(plan.deferred_ops, plan.target_chunks, t_pre_start);
        }
        moe_log("chunk-paging: prealloc %d growth chunk(s) (%.2f MiB) in %.1f ms -> resident=%d/%d (mapped=%.2f MiB, ram_stopped=%d, progressive_deferred=%zu, boot_w=%d)",
                (int) pre_count, pre_bytes / 1024.0 / 1024.0,
                (now_ns() - t_pre_start) / 1e6,
                (int) pager->resident_chunks(), (int) chunk_paging_full_budget_chunks,
                chunk_paging_mapped_bytes / 1024.0 / 1024.0,
                ram_stopped ? 1 : 0,
                progressive_boot.remaining(),
                pb_cfg.enabled ? (int) (plan.boot_chunks_per_layer * chunk_slots) : (int) width);
    }

    moe_log("chunk-paging: on layers=%d width=%d slots/chunk=%d chunks/layer=%d "
            "base_chunks/layer=%d (total %.2f MiB = %.2f MiB/layer) full=%.2f MiB budget_chunks=%d max_maps=%d "
            "hot_age=%lld grow_burst=%d no_tick_grow=%d grow_floor_kb=%lld headroom=%d "
            "online_rebalance=%d rebalance_groups=%zu rows=%d trace=%s",
            n_pl, (int) width, (int) chunk_slots, (int) chunks,
            (int) pager->base_chunks(), base_bytes / 1024.0 / 1024.0,
            base_bytes / 1024.0 / 1024.0 / (double) std::max(1, n_pl),
            chunk_paging_full_bytes / 1024.0 / 1024.0,
            (int) chunk_paging_budget_chunks, (int) chunk_paging_max_maps,
            (long long) chunk_paging_hot_age, (int) chunk_paging_grow_burst,
            chunk_paging_test_no_tick_grow ? 1 : 0,
            (long long) chunk_paging_grow_floor_kb,
            chunk_paging_grow_headroom ? 1 : 0,
            pager->online_rebalance_enabled() ? 1 : 0,
            pager_group_reps.size(),
            (int) cfg.rows,
            chunk_paging_trace ? "on" : "off");
    if (chunk_paging_trace) {
        moe_profile_log("{\"ev\":\"chunk-paging-init\",\"layers\":%d,\"width\":%d,"
                "\"slots_per_chunk\":%d,\"grow_burst\":%d,\"max_maps\":%d,\"chunks_per_layer\":%d,\"base_bytes\":%zu,"
                "\"full_bytes\":%zu,\"budget_chunks\":%d,\"hot_age\":%lld,"
                "\"config_window_bytes\":%zu,\"mapped_bytes\":%zu,\"generation\":%llu,"
                "\"base_chunks\":%d,\"base_slots\":%d,\"rows\":%d,"
                "\"grow_floor_kb\":%lld,\"headroom\":%d}",
                (int) n_pl, (int) width, (int) chunk_slots, (int) chunk_paging_grow_burst,
                (int) chunk_paging_max_maps, (int) chunks, base_bytes, chunk_paging_full_bytes,
                (int) chunk_paging_budget_chunks,
                (long long) chunk_paging_hot_age, window_bytes, chunk_paging_mapped_bytes,
                (unsigned long long) window_generation,
                (int) pager->base_chunks(), (int) pager->base_slots(), (int) cfg.rows,
                (long long) chunk_paging_grow_floor_kb, chunk_paging_grow_headroom ? 1 : 0);
    }
}



/// 显式映射每层的 base chunk（chunk 0）。与 K8-PREMAP 同一条 fail-closed 规则：
/// 失败抛异常（init 失败），成功后在 part 上留 premap_backing 标记。
void llama_moe_slot_runtime::impl::premap_chunk_paging_base(bool restoring_at_boundary) {
    // Restore is called from a synchronized pressure boundary with lookahead drained.
    if (restoring_at_boundary && (decode_active.load() || suspended_layer_width.empty())) {
        throw std::runtime_error("chunk-paging restore requires a quiescent bank-only context");
    }
    if (!restoring_at_boundary &&
            (graph_epoch != 0 || n_decode_step != 0 || n_prefill_ubatch != 0 || cur.n_layers != 0)) {
        throw std::runtime_error("chunk-paging base premap requires ctor-time ownership (init only)");
    }
    size_t maps = 0;
    uint64_t bytes = 0;
    // P1：base 可能是多个 chunk（rows>1）——它们各自是一个独立 backing，但都在
    // **同一批 parts 的 buffer 里**（同一个 buft 共享一个 part）。所以按 part 做
    // 一次 ext_prepare 就覆盖了该层所有 base chunk；这里只校验"该 part 确实是
    // base backing"，不重复映射。
    const size_t n_base = (size_t) std::max(1, chunk_paging_base_chunks);
    for (int32_t pl = 0; pl < (int32_t) chunk_paging_layers.size(); ++pl) {
        const size_t il = (size_t) chunk_paging_layers[(size_t) pl];
        auto & arena = *window_arenas[il];
        for (auto & part : arena.parts) {
            if (!part.buf) {
                continue;
            }
            bool is_base = false;
            int32_t base_chunk = -1;
            for (const auto & ke : arena.k8_entries) {
                for (size_t b = 0; b < n_base && b < ke.peers.size(); ++b) {
                    if (ke.peers[b] && ke.peers[b]->buffer == part.buf) {
                        is_base = true;
                        base_chunk = (int32_t) b;
                    }
                }
            }
            if (!is_base) {
                continue;   // 只映射 base chunk 的 backing
            }
            const auto procs = lookup_fixedva_procs(part.buf);
            if (!procs.ext_prepare) {
                throw std::runtime_error("chunk-paging: backend has no extended_prepare proc");
            }
            part.premap_backing = true;   // prepare 开始后 unmap 状态不再确定
            const size_t size = ggml_backend_buffer_get_size(part.buf);
            const bool ok = procs.ext_prepare(part.buf);
            if (!ok) {
                throw std::runtime_error(format(
                    "chunk-paging: base chunk premap failed at layer=%zu (size=%zu); "
                    "no other chunk was mapped", il, size));
            }
            ++maps;
            bytes += (uint64_t) size;
            if (chunk_paging_trace) {
                moe_profile_log("{\"ev\":\"chunk-paging\",\"tick\":0,\"op\":\"premap-base\","
                        "\"layer\":%zu,\"chunk\":%d,\"bytes\":%zu,\"class\":\"warm\",\"age\":0,"
                        "\"mapped_bytes\":%zu,\"full_bytes\":%zu,\"window_bytes\":%zu,"
                        "\"generation\":%llu,\"base_chunks\":%d}",
                        il, base_chunk, size, chunk_paging_mapped_bytes, chunk_paging_full_bytes,
                        window_bytes, (unsigned long long) window_generation,
                        (int) n_base);
            }
        }
    }
    if (maps != chunk_paging_layers.size()) {
        throw std::runtime_error(format(
            "chunk-paging: expected %zu base chunk mappings, got %zu",
            chunk_paging_layers.size(), maps));
    }
    k8_premap_log("CHUNK-PAGING premap maps=%zu bytes=%llu (base chunks only)",
            maps, (unsigned long long) bytes);
}



/// pager layer 下标（-1 = 该层不参与分页）。
int32_t llama_moe_slot_runtime::impl::chunk_paging_pl(size_t il) const {
    return il < chunk_paging_layer_slot.size() ? chunk_paging_layer_slot[il] : -1;
}



/// 一行 chunk 事件（LLAMA_MOE_CHUNK_TRACE=1；runner 按 JSONL 解析）。
// 冻结的 chunk 事件契约（P0-RUN / 设备验收解析；改动需同步 VERIFY/P0-RUN）：
//   {"ev":"chunk-paging","tick":N,"op":"alloc|free|alloc-rollback|premap-base",...}
//   alloc-rollback 额外带 uncertain/unmapped（成功回滚 = uncertain 0 / unmapped 1）。
// 字节口径一律是 **payload**（backend buffer 字节，不含 HAP size-class 放大/guard）；
// HAP 映射量由设备侧 `ggml-hex: extended_prepare ... bytes=` 行单独统计。
void llama_moe_slot_runtime::impl::chunk_paging_trace_line(const char * op, size_t il, int32_t chunk, size_t bytes,
                             const char * cls, int uncertain, int unmapped,
                             const char * reason, int64_t elapsed_us) {
    if (!chunk_paging_trace || !pager) {
        return;
    }
    const int32_t pl = chunk_paging_pl(il);
    if (pl < 0 || chunk < 0 || chunk >= pager->chunks_per_layer()) {
        return;
    }
    const auto inf = pager->info(pl, chunk, chunk_paging_age);
    if (uncertain >= 0 || unmapped >= 0) {
        moe_profile_log("{\"ev\":\"chunk-paging\",\"tick\":%lld,\"op\":\"%s\","
                "\"layer\":%zu,\"chunk\":%d,\"bytes\":%zu,\"class\":\"%s\","
                "\"age\":%lld,\"last_age\":%lld,\"live\":%d,\"resident\":%d,"
                "\"absent\":%d,\"pending\":%d,\"uncertain\":%d,\"unmapped\":%d,"
                "\"mapped_bytes\":%zu,\"full_bytes\":%zu,\"window_bytes\":%zu,"
                "\"generation\":%llu}",
                (long long) chunk_paging_tick_seq, op, il, chunk, bytes, cls,
                (long long) chunk_paging_age, (long long) inf.last_age, (int) inf.live_slots,
                (int) pager->resident_chunks_in_layer(pl),
                (int) pager->absent_chunks_in_layer(pl),
                (int) pager->pending_shortage(pl), uncertain, unmapped,
                chunk_paging_mapped_bytes, chunk_paging_full_bytes, window_bytes,
                (unsigned long long) window_generation);
        return;
    }
    moe_profile_log("{\"ev\":\"chunk-paging\",\"tick\":%lld,\"op\":\"%s\","
            "\"layer\":%zu,\"chunk\":%d,\"bytes\":%zu,\"class\":\"%s\","
            "\"age\":%lld,\"last_age\":%lld,\"live\":%d,\"resident\":%d,"
            "\"absent\":%d,\"pending\":%d,\"mapped_bytes\":%zu,\"full_bytes\":%zu,"
            "\"window_bytes\":%zu,\"generation\":%llu,\"reason\":\"%s\","
            "\"memavail_kb\":%lld,\"elapsed_us\":%lld}",
            (long long) chunk_paging_tick_seq, op, il, chunk, bytes, cls,
            (long long) chunk_paging_age, (long long) inf.last_age, (int) inf.live_slots,
            (int) pager->resident_chunks_in_layer(pl),
            (int) pager->absent_chunks_in_layer(pl),
            (int) pager->pending_shortage(pl),
            chunk_paging_mapped_bytes, chunk_paging_full_bytes, window_bytes,
            (unsigned long long) window_generation, reason,
            (long long) chunk_paging_memavail_kb, (long long) elapsed_us);
}



/// 回放 slot 状态到 pager：live_slots / protected。decode 边界调用（可加锁）。
void llama_moe_slot_runtime::impl::chunk_paging_refresh() {
    if (!chunk_paging || !pager) {
        return;
    }
    const int32_t per = pager->slots_per_chunk();
    for (size_t pl = 0; pl < chunk_paging_layers.size(); ++pl) {
        const size_t il = (size_t) chunk_paging_layers[pl];
        auto & st = layers[il];
        std::lock_guard<std::mutex> lock(st.mutex);
        const int32_t win = st.window_width > 0 ? st.window_width : pager->slots_per_layer();
        const int32_t hi = std::min<int32_t>(win, pager->slots_per_layer());
        for (int32_t g = 0; g < pager->chunks_per_layer(); ++g) {
            if (!pager->resident((int32_t) pl, g)) {
                continue;
            }
            int32_t live = 0;
            bool prot = false;
            const int32_t s_hi = std::min<int32_t>(hi, (g + 1) * per);
            if (st.manager) {
                for (int32_t s = g * per; s < s_hi; ++s) {
                    const auto o = st.manager->slot_owner(s);
                    if (o.state == llama_moe::slot_manager::phase::resident) {
                        ++live;
                        if (st.manager->is_pinned(o.request.expert)) {
                            prot = true;
                        }
                    } else if (o.state == llama_moe::slot_manager::phase::loading) {
                        prot = true;
                    }
                }
            } else {
                for (int32_t s = g * per; s < s_hi; ++s) {
                    const int32_t e = st.slot_to_expert[(size_t) s];
                    if (e >= 0) {
                        ++live;
                        if (st.pinned_experts[(size_t) e]) {
                            prot = true;
                        }
                    } else if (e == kSlotPending) {
                        prot = true;
                    } else if (e == kSlotFree && st.shared_chunks[(size_t) g] &&
                               st.shared_reservation[(size_t) g] != s % per + 1) {
                        // An aborted load or a cache reset can leave a claimed
                        // offset empty. Return just this layer's claim.
                        st.shared_chunks[(size_t) g]->release((size_t) (s % per), st.shared_binding_base + g);
                    }
                }
            }
            pager->set_live_slots((int32_t) pl, g, live);
            pager->set_protected((int32_t) pl, g, prot);
        }
    }
}



void llama_moe_slot_runtime::impl::chunk_paging_touch(int32_t layer, int32_t slot) {
    if (!chunk_paging || !pager || layer < 0) {
        return;
    }
    const int32_t pl = chunk_paging_pl((size_t) layer);
    if (pl < 0) {
        return;
    }
    pager->touch(pl, slot, chunk_paging_age);
}


void llama_moe_slot_runtime::impl::chunk_paging_note_shortage(int32_t layer) {
    if (!chunk_paging || !pager || chunk_paging_alloc_blocked || layer < 0) {
        return;
    }
    const int32_t pl = chunk_paging_pl((size_t) layer);
    if (pl < 0) return;
    if (pager->absent_chunks_in_layer(pl) <= 0) {
        if (chunk_pool_share_slots && layers[(size_t) layer].shared_shortages < 4)
            ++layers[(size_t) layer].shared_shortages;
        return;
    }
    pager->note_shortage(pl);
    ++chunk_paging_shortage_notes;
    if (chunk_paging_shortage_notes <= 8) {
        moe_log("chunk-paging: shortage note layer=%d pl=%d count=%llu",
                (int) layer, pl, (unsigned long long) chunk_paging_shortage_notes);
    }
}



/// 是否存在"有 shortage 且还有 absent chunk"的层：只有这种情况才值得先 free
/// 腾一个位置再 alloc（否则 next() 的 free-腾位置分支只会白降常驻量）。
bool llama_moe_slot_runtime::impl::chunk_paging_shortage_allocatable() const {
    if (!pager) {
        return false;
    }
    for (int32_t pl = 0; pl < pager->n_layers(); ++pl) {
        if (pager->pending_shortage(pl) > 0 && pager->absent_chunks_in_layer(pl) > 0) {
            return true;
        }
    }
    return false;
}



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
    st.k8_missing &= (uint8_t) ~(1u << chunk);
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
        if (stage2_step_active && donor.stage2_slot_table) {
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
    st.k8_missing |= (uint8_t) (1u << chunk);
    st.dec_warmed_wide.store(false, std::memory_order_release);
    invalidate_dsp_fastpath_layer(st);
    pool_clear_chunk_slots(st, il, chunk);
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
    part.buf = ggml_backend_alloc_ctx_tensors_from_buft(part.ctx, part.buft);
    if (!part.buf || part_is_multi(part)) {
        if (!part.buf) {
            moe_unmark_compact_all(part.buft, part.tensors);
        }
        ++chunk_paging_alloc_failures;
        return 0;
    }
    ggml_backend_buffer_set_usage(part.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const size_t bytes = ggml_backend_buffer_get_size(part.buf);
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
    bool inject = false;
    if (llama_moe::env::live_test_fail_chunk_map() && !chunk_paging_fail_map_marker_logged) {
        chunk_paging_fail_map_marker_logged = true;
        inject = true;
        k8_premap_log("CHUNK-PAGING fault_injection=chunk_map layer=%zu chunk=%d", il, chunk);
    }
    const bool prep_ok = !inject && procs.ext_prepare(part.buf);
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
    part.premap_backing = true;   // 与 K8-PREMAP 同一条 fail-closed teardown 规则
    *p = std::move(part);
    part.buf = nullptr;
    part.ctx = nullptr;
    arena.bytes += bytes;
    st.k8_missing &= (uint8_t) ~(1u << chunk);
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
    release_pf_delta_pool();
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
    const bool unmap_confirmed = procs.ext_unmap && procs.ext_unmap(p->buf);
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
        ggml_backend_buffer_free(p->buf);
        ggml_free(p->ctx);
        *p = {};   // 值初始化同时清掉 part::premap_backing
        arena.bytes -= bytes;
    }
    st.k8_missing |= (uint8_t) (1u << chunk);
    st.dec_warmed_wide.store(false, std::memory_order_release);
    invalidate_dsp_fastpath_layer(st);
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
    const auto a = pager->next(chunk_paging_age);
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
    release_pf_delta_pool();
    const int32_t n = pager->n_layers();
    const int32_t chunks = pager->chunks_per_layer();
    if (n <= 0) {
        return 0;
    }
    if (pager->budget() != 0 && pager->resident_chunks() >= pager->budget()) {
        return 0;   // 预算已满：增长只由 shortage/tick 决定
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
    lookahead.drain();
    drain_prefill_workers(true);
    release_pf_delta_pool();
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
        join_pf_delta_prealloc(/*cancel=*/true);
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
        if (prewarm_enabled && !prewarm_ready && !model.moe_phase_reuse() && !in_shared_tick) {
            prewarm_windows(-1);
        }
    }
    return (int64_t) res.allocated_bytes;
}



void llama_moe_slot_runtime::impl::sync_pf_dsp() {
    if (!pf_buffer_sync) return;
    std::vector<ggml_backend_buffer_t> candidates;
    candidates.reserve(1 + layers.size() * 4);
    if (pf_route_buf) {
        candidates.push_back(pf_route_buf.get());
    }
    for (const auto & st : layers) {
        if (!st.enabled) continue;
        for (const auto & b : st.bindings) {
            if (b.tensor && b.tensor->buffer) {
                candidates.push_back(b.tensor->buffer);
            }
        }
        for (const auto & b : st.dec_bindings) {
            if (b.tensor && b.tensor->buffer) {
                candidates.push_back(b.tensor->buffer);
            }
        }
    }
    llama_moe::sync_distinct_device_buffers(
        candidates,
        [](ggml_backend_buffer_t buf) { return ggml_backend_buffer_get_type(buf); },
        [&](ggml_backend_buffer_t buf) { pf_buffer_sync(buf); });
}



void llama_moe_slot_runtime::impl::reset_pf_delta_cursors() {
    if (!pf_shared_routes_active) return;
    std::lock_guard<std::mutex> dlock(pf_delta_mutex);
    for (auto & dg : pf_delta_groups) {
        for (auto & ledger : dg.ledgers) {
            ledger.reset_cursor();
        }
    }
}



void llama_moe_slot_runtime::impl::init_shared_pf_routes() {
    const bool stub_bank = shared_bank && model.moe_prefill_bank_slots() < n_slots;
    const bool want_zc = stub_bank || model.moe_shared_pf_dec_pool() || env.prefill_zero_copy;
    if (!want_zc || !shared_bank || direct_buft || first_moe_layer < 0) {
        return;
    }
    if (!chunk_paging || decode_window <= 0) {
        if (stub_bank) {
            throw std::runtime_error(
                "LLAMA_MOE_SHARED_PF_DEC_POOL=1 stub prefill bank requires active chunk_paging decode arenas");
        }
        return;
    }
    auto & first_st = layers[(size_t) first_moe_layer];
    if (first_st.bindings.empty() || !first_st.bindings.front().tensor ||
        !first_st.bindings.front().tensor->buffer) {
        if (stub_bank) {
            throw std::runtime_error("shared-pf-pool: first MoE layer has no prefill buffer");
        }
        return;
    }
    ggml_backend_buffer_type_t buft =
        ggml_backend_buffer_get_type(first_st.bindings.front().tensor->buffer);
    auto dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
    auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    using wide_ok_fn     = bool (*)(ggml_backend_buffer_type_t);
    using bind_wide_fn   = bool (*)(ggml_tensor *, ggml_tensor *);
    using unbind_fn      = bool (*)(ggml_tensor *);
    using chunk_fd_fn    = int  (*)(ggml_backend_buffer_t);
    using buffer_sync_fn = bool (*)(ggml_backend_buffer_t);
    auto wide_ok   = reg ? (wide_ok_fn)     ggml_backend_reg_get_proc_address(reg, "ggml_backend_chunk_routes_wide_supported") : nullptr;
    auto bind_wide = reg ? (bind_wide_fn)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_chunk_routes_bind_wide") : nullptr;
    auto unbind    = reg ? (unbind_fn)      ggml_backend_reg_get_proc_address(reg, "ggml_backend_chunk_routes_unbind") : nullptr;
    auto cfd       = reg ? (chunk_fd_fn)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_chunk_fd") : nullptr;
    auto bsync     = reg ? (buffer_sync_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_buffer_sync") : nullptr;
    if (!wide_ok || !wide_ok(buft) || !bind_wide || !unbind || !cfd || !bsync) {
        if (stub_bank) {
            throw std::runtime_error(
                "shared-pf-pool: stub prefill bank requires Hexagon wide chunk-route and buffer-sync backend procs");
        }
        return;
    }
    if (n_slots <= 0 || n_slots > 256 || n_slots < n_expert) {
        if (stub_bank) {
            throw std::runtime_error("shared-pf-pool: logical slot bank must cover all experts in 1..256");
        }
        return;
    }

    // Partition delta groups by buffer type (`buft`) so all layers on the same
    // device share ONE 2-bank owned raw-byte delta pool sized by `max(expert_stride)`.
    // On mixed-precision models (e.g. mixed Q2_0/Q2_K/Q3_K/Q5_K layers), keeping
    // separate owned delta pools per quant group multiplies peak temporary ION RAM
    // by the number of distinct layer quant tuples (~9x), causing LMK kills on 16 GB
    // devices even though only 1 layer per bank_id is ever active at once.
    // Typed Decode chunk_pool borrowing (`pool_gid >= 0`) remains strictly gated to
    // uniform groups where every layer shares identical quant geometry (PR #63).
    pf_delta_groups.clear();
    pf_delta_layer_group.assign(layers.size(), -1);
    for (size_t il = 0; il < layers.size(); ++il) {
        const auto & st = layers[il];
        if (!st.enabled) continue;
        if (st.bindings.size() != st.dec_bindings.size() || st.dec_overlaps_prefill ||
            st.bindings.empty() || !st.bindings.front().tensor || !st.bindings.front().tensor->buffer) {
            if (stub_bank) {
                throw std::runtime_error("shared-pf-pool: requires disjoint decode bindings for all MoE layers");
            }
            pf_delta_groups.clear();
            pf_delta_layer_group.clear();
            return;
        }
        ggml_backend_buffer_type_t lbuft = ggml_backend_buffer_get_type(st.bindings.front().tensor->buffer);
        if (!lbuft || !wide_ok(lbuft)) {
            if (stub_bank) {
                throw std::runtime_error("shared-pf-pool: layer buffer type does not support wide chunk routes");
            }
            pf_delta_groups.clear();
            pf_delta_layer_group.clear();
            return;
        }
        if (stub_bank && (!st.tiled.stride || st.pack_order.empty() || st.pack_order.size() > 4)) {
            throw std::runtime_error("shared-pf-pool: stub delta pool requires offline tiled weights for all MoE layers");
        }
        const int32_t pgid = pool_group_of(il);
        std::array<ggml_type, 4> ftypes{};
        std::array<size_t, 4>    fbytes{};
        const size_t n_fam = std::min<size_t>(st.pack_order.size(), 4);
        for (size_t i = 0; i < n_fam; ++i) {
            const auto & b = st.bindings[st.pack_order[i]];
            ftypes[i] = b.tensor ? b.tensor->type : GGML_TYPE_COUNT;
            fbytes[i] = b.tiled_bytes;
        }
        int32_t dgid = -1;
        for (size_t g = 0; g < pf_delta_groups.size(); ++g) {
            if (pf_delta_groups[g].buft == lbuft) {
                dgid = (int32_t) g;
                break;
            }
        }
        if (dgid < 0) {
            dgid = (int32_t) pf_delta_groups.size();
            pf_delta_group dg;
            dg.pool_gid      = pgid;
            dg.buft          = lbuft;
            dg.expert_stride = st.tiled.stride;
            dg.fam_types     = ftypes;
            dg.fam_bytes     = fbytes;
            dg.n_fam         = n_fam;
            pf_delta_groups.push_back(std::move(dg));
        } else {
            auto & dg = pf_delta_groups[(size_t) dgid];
            llama_moe::pf_delta_group_merge_layer(
                dg.pool_gid, dg.expert_stride, dg.n_fam,
                dg.fam_types.data(), dg.fam_bytes.data(),
                pgid, st.tiled.stride, n_fam,
                ftypes.data(), fbytes.data());
        }
        pf_delta_layer_group[il] = dgid;
    }

    pf_route_tables.clear();
    for (auto & st : layers) {
        if (!st.enabled) continue;
        for (auto & b : st.bindings) {
            if (b.tensor) {
                pf_route_tables.emplace(b.tensor, nullptr);
            }
        }
    }
    pf_route_ctx.reset(ggml_init({ ggml_tensor_overhead() * (1 + pf_route_tables.size()), nullptr, true }));
    if (!pf_route_ctx) throw std::bad_alloc();
    for (auto & kv : pf_route_tables) {
        kv.second = ggml_new_tensor_2d(pf_route_ctx.get(), GGML_TYPE_I32, 2, n_slots);
    }
    pf_route_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(pf_route_ctx.get(), buft));
    if (!pf_route_buf) throw std::bad_alloc();
    // Explicitly pin non-extended usage contract so routes remain regular 32-bit DSP buffers.
    ggml_backend_buffer_set_usage(pf_route_buf.get(), GGML_BACKEND_BUFFER_USAGE_ANY);
    for (auto & kv : pf_route_tables) {
        llama_moe::reset_pf_route_pairs((int32_t *) kv.second->data, (size_t) n_slots, stub_bank);
        if (!bind_wide(kv.first, kv.second)) {
            for (auto & done : pf_route_tables) {
                unbind(done.first);
            }
            pf_route_buf.reset();
            pf_route_ctx.reset();
            pf_route_tables.clear();
            pf_delta_groups.clear();
            pf_delta_layer_group.clear();
            if (stub_bank) {
                throw std::runtime_error("shared-pf-pool: failed to bind wide chunk routes");
            }
            return;
        }
    }
    for (auto & st : layers) {
        if (!st.enabled) continue;
        for (auto & b : st.bindings) {
            auto it = pf_route_tables.find(b.tensor);
            if (it != pf_route_tables.end()) {
                b.chunk_routes = it->second;
            }
        }
    }

    pf_chunk_fd             = cfd;
    pf_routes_unbind        = unbind;
    pf_buffer_sync          = bsync;
    pf_shared_routes_active = true;
    pf_delta_pool_active    = stub_bank;
    pf_delta_in_use.store(false, std::memory_order_release);
    pf_delta_chunk_slots    = std::max<int32_t>(1, chunk_slots > 0 ? chunk_slots : 32);
    const size_t max_delta_stride = pf_delta_groups.empty() ? 0 : pf_delta_groups.front().expert_stride;
    const bool   uniform_delta_pool = !pf_delta_groups.empty() && pf_delta_groups.front().pool_gid >= 0;
    moe_log("shared-pf-pool: active routes=%zu (%.1f KiB) delta_pool=%d groups=%zu uniform=%d max_stride=%zu chunk_slots=%d banks=%d bank_slots=%d",
            pf_route_tables.size(), (double) ggml_backend_buffer_get_size(pf_route_buf.get()) / 1024.0,
            (int) pf_delta_pool_active, pf_delta_groups.size(), (int) uniform_delta_pool, max_delta_stride,
            (int) pf_delta_chunk_slots,
            (int) model.moe_prefill_banks(), (int) model.moe_prefill_bank_slots());
}



void llama_moe_slot_runtime::impl::release_pf_delta_pool() {
    // Signal async prealloc cancel first, drain any in-flight prefill workers
    // that may be writing into delta chunks, then join the prealloc thread
    // BEFORE checking pf_delta_in_use so neither worker can race teardown or
    // leak chunks into Decode after an early return.
    pf_delta_prealloc_cancel.store(true, std::memory_order_release);
    drain_prefill_workers(true);
    join_pf_delta_prealloc(/*cancel=*/true);
    if (!pf_delta_pool_active) {
        return;
    }
    if (!pf_delta_in_use.load(std::memory_order_acquire)) {
        return;
    }
    // Synchronize DSP BEFORE returning borrowed chunks or unmapping/freeing owned
    // delta buffers so no in-flight HTP op can read an unmapped/reused buffer.
    sync_pf_dsp();

    std::lock_guard<std::mutex> dlock(pf_delta_mutex);
    size_t borrowed_returned = 0;
    {
        std::lock_guard<std::recursive_mutex> plock(chunk_pool_mutex);
        for (auto & dg : pf_delta_groups) {
            for (auto & ledger : dg.ledgers) {
                for (const auto & ref : ledger.chunks) {
                    if (ref.borrowed && ref.pool_idx >= 0 && (size_t) ref.pool_idx < chunk_pool.size()) {
                        (void) chunk_pool_ledger.remove_pf_borrowed(ref.pool_idx);
                        chunk_pool_ledger.free.push_back(ref.pool_idx);
                        ++borrowed_returned;
                    }
                }
                ledger.reset_all();
            }
        }
        if (borrowed_returned > 0) {
            pool_check_invariants("pf-delta-release");
        }
    }
    size_t freed_chunks = 0;
    size_t freed_bytes  = 0;
    size_t quarantined  = 0;
    std::vector<pf_delta_chunk> keep_quarantined;
    for (auto & dc : pf_delta_owned) {
        if (!dc.buf) continue;
        if (dc.quarantined) {
            keep_quarantined.push_back(dc);
            ++quarantined;
            continue;
        }
        const auto procs = lookup_fixedva_procs(dc.buf);
        if (procs.ext_unmap && procs.ext_unmap(dc.buf)) {
            freed_bytes += dc.bytes;
            ++freed_chunks;
            ggml_backend_buffer_free(dc.buf);
            dc.buf = nullptr;
        } else {
            dc.quarantined = true;
            keep_quarantined.push_back(dc);
            ++quarantined;
        }
    }
    pf_delta_owned = std::move(keep_quarantined);
    pf_delta_in_use.store(false, std::memory_order_release);
    pf_delta_single_bank_requested.store(false, std::memory_order_release);
    pf_delta_single_bank_active.store(false, std::memory_order_release);
    if (freed_chunks > 0 || borrowed_returned > 0 || quarantined > 0) {
        moe_log("shared-pf-pool: released delta_chunks=%zu (%.1f MiB) borrowed_returned=%zu quarantined=%zu "
                "zero_copy_hits=%llu (%.1f MiB) cold_fills=%llu delta_streamed=%llu",
                freed_chunks, (double) freed_bytes / (1024.0 * 1024.0),
                borrowed_returned, quarantined,
                (unsigned long long) pf_zero_copy_hits.load(std::memory_order_relaxed),
                (double) pf_zero_copy_bytes.load(std::memory_order_relaxed) / (1024.0 * 1024.0),
                (unsigned long long) pf_direct_cold_fills.load(std::memory_order_relaxed),
                (unsigned long long) pf_delta_streamed.load(std::memory_order_relaxed));
    }
}



void llama_moe_slot_runtime::impl::teardown_shared_pf_routes() {
    if (pf_shared_routes_active) {
        sync_pf_dsp();
    }
    release_pf_delta_pool();
    if (pf_routes_unbind) {
        for (const auto & kv : pf_route_tables) {
            pf_routes_unbind(kv.first);
        }
    }
    for (auto & st : layers) {
        for (auto & b : st.bindings) {
            b.chunk_routes = nullptr;
        }
    }
    pf_route_tables.clear();
    pf_delta_groups.clear();
    pf_delta_layer_group.clear();
    pf_route_buf.reset();
    pf_route_ctx.reset();
    pf_shared_routes_active = false;
    pf_delta_pool_active    = false;
    pf_delta_in_use.store(false, std::memory_order_release);
    pf_delta_single_bank_requested.store(false, std::memory_order_release);
    pf_delta_single_bank_active.store(false, std::memory_order_release);
}



// Resolve a Decode chunk slot into per-family (fd, byte_offset) route entries
// for zero-copy in-place prefill execution. Returns false if any family peer
// is unbacked or unmapped (caller falls back cleanly).
bool llama_moe_slot_runtime::impl::publish_pf_route_to_decode(layer_state & st, size_t il, int32_t logical_slot, int32_t dec_slot) {
    if (!pf_shared_routes_active || !pf_chunk_fd || il >= window_arenas.size() || !window_arenas[il]) {
        return false;
    }
    auto & arena = *window_arenas[il];
    struct route_pair {
        ggml_tensor * table;
        int32_t fd;
        int32_t off;
    };
    route_pair out[4];
    size_t n_out = 0;
    for (const auto & dst : st.bindings) {
        if (!dst.chunk_routes || !dst.entry || !dst.tiled_bytes ||
            logical_slot < 0 || logical_slot >= dst.chunk_routes->ne[1]) {
            return false;
        }
        auto src = std::find_if(st.dec_bindings.begin(), st.dec_bindings.end(),
            [&](const binding & b) { return b.entry == dst.entry; });
        if (src == st.dec_bindings.end() || src->tiled_bytes != dst.tiled_bytes) {
            return false;
        }
        const int fam_idx = (int) std::distance(st.dec_bindings.begin(), src);
        if (fam_idx < 0 || (size_t) fam_idx >= st.dec_bind_fams.size()) {
            return false;
        }
        const int fam_id = st.dec_bind_fams[(size_t) fam_idx];
        const std::vector<ggml_tensor *> * peers = nullptr;
        for (const auto & ke : arena.k8_entries) {
            if (ke.il == il && ke.fam == fam_id && ke.peers.size() == (size_t) k8_backings && ke.peers[0]) {
                peers = &ke.peers;
                break;
            }
        }
        if (!peers) return false;
        const int32_t per = (int32_t) (*peers)[0]->ne[2];
        if (per <= 0 || dec_slot < 0) return false;
        const int32_t g = dec_slot / per;
        const int32_t local = dec_slot % per;
        if (g < 0 || (size_t) g >= peers->size()) return false;
        ggml_tensor * peer = (*peers)[(size_t) g];
        if (!peer || !peer->buffer || !peer->data) return false;
        const int fd = pf_chunk_fd(peer->buffer);
        if (fd < 0) return false;
        const uintptr_t buf_base = (uintptr_t) ggml_backend_buffer_get_base(peer->buffer);
        const size_t buf_size = ggml_backend_buffer_get_size(peer->buffer);
        const size_t byte_off = (size_t) ((uintptr_t) peer->data - buf_base) +
                                (size_t) local * dst.tiled_bytes;
        if (byte_off + dst.tiled_bytes > buf_size || byte_off > (size_t) INT32_MAX) {
            return false;
        }
        if (n_out >= 4) return false;
        out[n_out++] = { dst.chunk_routes, fd, (int32_t) byte_off };
    }
    for (size_t i = 0; i < n_out; ++i) {
        auto * pair = (int32_t *) out[i].table->data + 2 * logical_slot;
        pair[0] = out[i].fd;
        pair[1] = out[i].off;
    }
    return true;
}



// Ensure `(dgid, bank_id)` grows by at most one delta chunk toward `target_chunks`.
// Lock hierarchy: pf_delta_alloc_mtx -> pf_delta_mutex -> chunk_pool_mutex.
// `ggml_backend_buft_alloc_buffer` + `ext_prepare` run under `pf_delta_alloc_mtx`
// WITHOUT holding `pf_delta_mutex`, so concurrent `resolve_pf_delta_slot_locked()`
// and fast-path `ensure_pf_delta_chunks()` on the other bank never block on ION map.
bool llama_moe_slot_runtime::impl::ensure_pf_delta_one_chunk(
        int32_t dgid, int bank_id, int32_t target_chunks,
        int64_t safety_floor_kb, bool allow_borrow,
        const std::atomic<bool> * cancel_flag,
        bool * allocated_new, bool * mem_stopped,
        bool caller_may_sync_dsp,
        bool * refused_in_flight, int64_t * stopped_avail_kb) {
    if (allocated_new)     *allocated_new     = false;
    if (mem_stopped)       *mem_stopped       = false;
    if (refused_in_flight) *refused_in_flight = false;
    if (dgid < 0 || (size_t) dgid >= pf_delta_groups.size() ||
        bank_id < 0 || bank_id >= 2 || pf_delta_chunk_slots <= 0 || target_chunks <= 0) {
        return false;
    }

    std::lock_guard<std::mutex> alock(pf_delta_alloc_mtx);
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
        return false;
    }
    ggml_backend_buffer_type_t buft = nullptr;
    size_t bytes = 0;
    {
        std::lock_guard<std::mutex> dlock(pf_delta_mutex);
        auto & dg = pf_delta_groups[(size_t) dgid];
        auto & ledger = dg.ledgers[(size_t) bank_id];
        if ((int32_t) ledger.chunks.size() >= target_chunks) {
            return true;
        }
        if (!dg.buft || dg.expert_stride == 0) {
            return false;
        }
        // 1. Prefer borrowing an idle, unbound, group-matched Decode chunk_pool entry (0 alloc, 0 mmap).
        if (allow_borrow && dg.pool_gid >= 0 && !chunk_pool.empty()) {
            std::lock_guard<std::recursive_mutex> plock(chunk_pool_mutex);
            for (size_t fi = chunk_pool_ledger.free.size(); fi > 0; --fi) {
                const int32_t idx = chunk_pool_ledger.free[fi - 1];
                if (idx < 0 || (size_t) idx >= chunk_pool.size()) continue;
                const auto & pc = chunk_pool[(size_t) idx];
                if (pc.group == dg.pool_gid &&
                    pc.buf && !pc.unmapped_only && !pc.unmap_failed &&
                    (!pc.slots || pc.slots->bindings == 0) &&
                    pc.tensors[0] && pc.tensors[0]->ne[2] >= pf_delta_chunk_slots &&
                    pf_chunk_fd && pf_chunk_fd(pc.buf) >= 0) {
                    chunk_pool_ledger.free.erase(chunk_pool_ledger.free.begin() + (ptrdiff_t) (fi - 1));
                    chunk_pool_ledger.push_pf_borrowed(idx);
                    pool_check_invariants("pf-delta-borrow");
                    ledger.chunks.push_back({ /*borrowed=*/true, idx, dg.pool_gid });
                    pf_delta_in_use.store(true, std::memory_order_release);
                    return true;
                }
            }
        }
        buft  = dg.buft;
        bytes = (size_t) pf_delta_chunk_slots * dg.expert_stride;
    }

    if (bytes == 0) {
        return false;
    }
    // Enforce htp_iface.idl's quiesced-queue contract before allocating and
    // calling ext_prepare() (synchronous FastRPC htp_iface_mmap_extended).
    // Note: Step 1 above (borrowing an already-mapped Decode chunk) performs
    // zero FastRPC/mmap and stays safe regardless of graph state.
    const auto ext_action = llama_moe::decide_pf_delta_ext_map_action(
        pf_delta_graph_in_flight, caller_may_sync_dsp);
    if (ext_action == llama_moe::pf_delta_ext_map_action::refuse) {
        if (refused_in_flight) *refused_in_flight = true;
        moe_log("shared-pf-pool: deferred async ext_prepare while HTP graph in flight "
                "(dgid=%d bank=%d target_chunks=%d); handing off to main thread",
                (int) dgid, bank_id, (int) target_chunks);
        return false;
    }
    if (safety_floor_kb > 0) {
        const int64_t chunk_kb = (int64_t) ((bytes + 1023) / 1024);
        const int64_t avail_kb = pressure_read_avail_kb();
        if (!llama_moe::pf_delta_prealloc_mem_allows(avail_kb, safety_floor_kb, chunk_kb)) {
            if (mem_stopped) *mem_stopped = true;
            if (stopped_avail_kb) *stopped_avail_kb = avail_kb;
            return false;
        }
    }
    if (ext_action == llama_moe::pf_delta_ext_map_action::sync_then_map) {
        sync_pf_dsp();
    }

    // 2. Allocate + ext_prepare one temporary delta chunk outside pf_delta_mutex (freed on Decode).
    pf_delta_chunk dc;
    dc.group_id = dgid;
    dc.buf = ggml_backend_buft_alloc_buffer(buft, bytes);
    if (!dc.buf) {
        return false;
    }
    ggml_backend_buffer_set_usage(dc.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const auto procs = lookup_fixedva_procs(dc.buf);
    if (!procs.ext_prepare || !procs.ext_prepare(dc.buf)) {
        if (!procs.ext_unmap || !procs.ext_unmap(dc.buf)) {
            dc.quarantined = true;
            std::lock_guard<std::mutex> dlock(pf_delta_mutex);
            pf_delta_owned.push_back(dc);
            pf_delta_in_use.store(true, std::memory_order_release);
        } else {
            ggml_backend_buffer_free(dc.buf);
        }
        return false;
    }
    dc.fd = pf_chunk_fd ? pf_chunk_fd(dc.buf) : -1;
    if (dc.fd < 0) {
        if (!procs.ext_unmap || !procs.ext_unmap(dc.buf)) {
            dc.quarantined = true;
            std::lock_guard<std::mutex> dlock(pf_delta_mutex);
            pf_delta_owned.push_back(dc);
            pf_delta_in_use.store(true, std::memory_order_release);
        } else {
            ggml_backend_buffer_free(dc.buf);
        }
        return false;
    }
    dc.bytes = ggml_backend_buffer_get_size(dc.buf);
    {
        std::lock_guard<std::mutex> dlock(pf_delta_mutex);
        const int32_t owned_idx = (int32_t) pf_delta_owned.size();
        pf_delta_owned.push_back(dc);
        pf_delta_groups[(size_t) dgid].ledgers[(size_t) bank_id].chunks.push_back(
            { /*borrowed=*/false, owned_idx, dgid });
        pf_delta_in_use.store(true, std::memory_order_release);
    }
    if (allocated_new) *allocated_new = true;
    return true;
}

int llama_moe_slot_runtime::impl::effective_pf_delta_bank(size_t il) const {
    if (pf_delta_single_bank_active.load(std::memory_order_acquire)) {
        return 0;
    }
    const int n_banks = std::max<int>(1, model.moe_prefill_banks());
    return (n_banks > 1) ? ((int) il % n_banks) : 0;
}

void llama_moe_slot_runtime::impl::maybe_activate_pf_delta_single_bank() {
    if (!pf_delta_pool_active ||
        !pf_delta_single_bank_requested.load(std::memory_order_acquire) ||
        pf_delta_single_bank_active.load(std::memory_order_acquire)) {
        return;
    }
    // Cancel and join any background delta prealloc thread BEFORE taking
    // pf_delta_mutex or mutating ledgers, and synchronize DSP so Bank 1's
    // already-allocated chunks are 100% idle before Bank 0 adopts them.
    join_pf_delta_prealloc(/*cancel=*/true);
    sync_pf_dsp();
    size_t adopted_total = 0;
    {
        std::lock_guard<std::mutex> dlock(pf_delta_mutex);
        for (auto & dg : pf_delta_groups) {
            adopted_total += dg.ledgers[0].adopt_chunks_from(dg.ledgers[1]);
            dg.ledgers[0].reset_cursor();
        }
        pf_delta_single_bank_active.store(true, std::memory_order_release);
    }
    moe_log("shared-pf-pool: collapsed to single-bank delta mode under low memory (adopted_bank1_chunks=%zu)",
            adopted_total);
}

// Ensure `(dgid, bank_id)` has enough delta chunks for slots [0, need_slots),
// borrowing idle group-matched chunks from chunk_pool_ledger.free before allocating temp chunks.
bool llama_moe_slot_runtime::impl::ensure_pf_delta_chunks(
        int32_t dgid, int bank_id, int32_t need_slots, bool allow_dsp_sync,
        bool * refused_in_flight, llama_moe_prefill_error & memory) {
    if (refused_in_flight) *refused_in_flight = false;
    if (dgid < 0 || (size_t) dgid >= pf_delta_groups.size() ||
        bank_id < 0 || bank_id >= 2 || pf_delta_chunk_slots <= 0) {
        return false;
    }
    const int32_t need_chunks = (need_slots <= 0)
        ? 0
        : llama_moe::pf_delta_bank_ledger::required_chunks_for_slot(need_slots - 1, pf_delta_chunk_slots);
    if (need_chunks <= 0) {
        return true;
    }
    // Fast path: already backed (e.g. preallocated or steady-state chunk reuse) -> never touches pf_delta_alloc_mtx.
    size_t chunk_bytes = 0;
    {
        std::lock_guard<std::mutex> dlock(pf_delta_mutex);
        const auto & dg = pf_delta_groups[(size_t) dgid];
        if ((int32_t) dg.ledgers[(size_t) bank_id].chunks.size() >= need_chunks) {
            return true;
        }
        chunk_bytes = (size_t) pf_delta_chunk_slots * dg.expert_stride;
    }
    const int64_t soft_floor_kb = llama_moe::pf_delta_prealloc_safety_floor_kb(
        chunk_paging_grow_floor_kb,
        chunk_paging_watermarks.shrink_low_kb);
    const int64_t hard_floor_kb = llama_moe::pf_delta_sync_hard_floor_kb(
        chunk_paging_grow_floor_kb,
        chunk_paging_watermarks.shrink_low_kb);
    const int64_t chunk_kb = (int64_t) ((chunk_bytes + 1023) / 1024);

    for (;;) {
        {
            std::lock_guard<std::mutex> dlock(pf_delta_mutex);
            if ((int32_t) pf_delta_groups[(size_t) dgid].ledgers[(size_t) bank_id].chunks.size() >= need_chunks) {
                return true;
            }
        }
        if (chunk_kb > 0 && !pf_delta_single_bank_requested.load(std::memory_order_acquire)) {
            const int64_t avail_kb = pressure_read_avail_kb();
            if (llama_moe::pf_delta_should_collapse_single_bank(avail_kb, soft_floor_kb, chunk_kb)) {
                pf_delta_single_bank_requested.store(true, std::memory_order_release);
            }
        }
        bool allocated_new     = false;
        bool mem_stopped       = false;
        bool refused_mid_graph = false;
        int64_t avail_kb = -1;
        if (!ensure_pf_delta_one_chunk(dgid, bank_id, need_chunks,
                                       hard_floor_kb, /*allow_borrow=*/true,
                                       nullptr, &allocated_new, &mem_stopped,
                                       allow_dsp_sync, &refused_mid_graph, &avail_kb)) {
            if (refused_mid_graph && refused_in_flight) {
                *refused_in_flight = true;
            }
            if (mem_stopped) {
                pf_delta_single_bank_requested.store(true, std::memory_order_release);
                if (avail_kb > 0) {
                    memory.available_mib = int32_t(avail_kb / 1024);
                    memory.reserve_mib = int32_t(hard_floor_kb / 1024);
                    memory.chunk_mib = int32_t((chunk_kb + 1023) / 1024);
                }
                moe_log("shared-pf-pool: sync delta alloc stopped by low-memory floor "
                        "(dgid=%d bank=%d need_chunks=%d avail=%.1fMiB floor=%.1fMiB chunk=%.1fMiB)",
                        (int) dgid, bank_id, (int) need_chunks,
                        (double) avail_kb / 1024.0, (double) hard_floor_kb / 1024.0,
                        (double) chunk_kb / 1024.0);
            }
            return false;
        }
    }
}

std::vector<int32_t> llama_moe_slot_runtime::impl::compute_pf_delta_target_chunks() const {
    std::vector<int32_t> targets(pf_delta_groups.size(), 0);
    if (!pf_delta_pool_active || pf_delta_groups.empty() || pf_delta_chunk_slots <= 0 || n_expert <= 0) {
        return targets;
    }
    const bool verify_slot = verify_slot_enabled();
    for (size_t il = 0; il < layers.size(); ++il) {
        const auto & st = layers[il];
        if (!st.enabled || il >= pf_delta_layer_group.size()) continue;
        const int32_t dgid = pf_delta_layer_group[il];
        if (dgid < 0 || (size_t) dgid >= pf_delta_groups.size()) continue;
        auto dec_reuse_ctx = make_prefill_dec_ram_hit_ctx(st, /*window_mode=*/false);
        dec_reuse_ctx.hybrid_prefill_reuse = false;
        dec_reuse_ctx.feature_enabled = true;
        const bool allow_cold_fill =
            llama_moe::prefill_dec_ram_hit_eligible(dec_reuse_ctx) &&
            st.tiled.stride > 0 &&
            !verify_slot;
        int32_t backed_dec_cache = 0;
        if (allow_cold_fill) {
            const int32_t dec_cache_cap = std::max<int32_t>(0, st.window_width - prefetch_slots);
            for (int32_t s = 0; s < dec_cache_cap; ++s) {
                if ((!st.manager || st.manager->is_backed(s)) && st.window_slot_backed(s)) {
                    ++backed_dec_cache;
                }
            }
        }
        const int32_t chunks = llama_moe::compute_pf_delta_layer_target_chunks(
            n_expert, backed_dec_cache, allow_cold_fill, pf_delta_chunk_slots);
        if (chunks > targets[(size_t) dgid]) {
            targets[(size_t) dgid] = chunks;
        }
    }
    return targets;
}

void llama_moe_slot_runtime::impl::prepare_pf_delta_for_graph(bool is_prefill) {
    const bool prealloc_running = pf_delta_prealloc_active.load(std::memory_order_acquire);
    const auto plan = llama_moe::decide_pf_delta_graph_entry(
        pf_delta_pool_active, is_prefill, prealloc_running);
    if (plan.join_prealloc) {
        join_pf_delta_prealloc(/*cancel=*/plan.cancel_prealloc);
    }
    if (plan.sync_and_premap) {
        // When workers are idle and single-bank collapse was already requested,
        // adopt Bank 1 chunks into Bank 0 before checking Bank 0 deficit.
        if (!prefill_pf_first_layer_primed &&
            !prefill_pf_has_state.load(std::memory_order_acquire) &&
            pf_delta_single_bank_requested.load(std::memory_order_acquire) &&
            !pf_delta_single_bank_active.load(std::memory_order_acquire)) {
            maybe_activate_pf_delta_single_bank();
        }
        const auto targets = compute_pf_delta_target_chunks();
        const bool single_bank_req = pf_delta_single_bank_requested.load(std::memory_order_acquire);
        const int n_banks = single_bank_req
            ? 1
            : std::min<int>(2, std::max<int>(1, model.moe_prefill_banks()));
        bool any_deficit = false;
        {
            std::lock_guard<std::mutex> dlock(pf_delta_mutex);
            for (int bank_id = 0; bank_id < n_banks && !any_deficit; ++bank_id) {
                for (size_t dgid = 0; dgid < targets.size(); ++dgid) {
                    const int32_t have = (int32_t) pf_delta_groups[dgid].ledgers[(size_t) bank_id].chunks.size();
                    if (llama_moe::pf_delta_prealloc_deficit(have, targets[dgid]) > 0) {
                        any_deficit = true;
                        break;
                    }
                }
            }
        }
        if (any_deficit) {
            // Quiesce HTP dspqueue BEFORE any synchronous FastRPC
            // htp_iface_mmap_extended() call (htp_iface.idl contract).
            sync_pf_dsp();
            {
                std::lock_guard<std::mutex> alock(pf_delta_alloc_mtx);
                pf_delta_graph_in_flight = false;
            }
            const int64_t soft_floor_kb = llama_moe::pf_delta_prealloc_safety_floor_kb(
                chunk_paging_grow_floor_kb,
                chunk_paging_watermarks.shrink_low_kb);
            const int64_t hard_floor_kb = llama_moe::pf_delta_sync_hard_floor_kb(
                chunk_paging_grow_floor_kb,
                chunk_paging_watermarks.shrink_low_kb);
            const int64_t t0 = now_ns();
            int32_t alloc_n = 0;
            size_t  alloc_bytes = 0;
            bool    stopped_mem = false;
            for (int bank_id = 0; bank_id < n_banks; ++bank_id) {
                if (bank_id > 0 && pf_delta_single_bank_requested.load(std::memory_order_acquire)) {
                    break;
                }
                // Bank 0 is mandatory to run prefill -> hard_floor_kb.
                // Bank 1 is optional 2nd ping-pong bank -> soft_floor_kb (collapses cleanly).
                const int64_t floor_kb = (bank_id == 0) ? hard_floor_kb : soft_floor_kb;
                for (size_t dgid = 0; dgid < targets.size(); ++dgid) {
                    const int32_t want = targets[dgid];
                    if (want <= 0) continue;
                    const size_t chunk_bytes =
                        (size_t) pf_delta_chunk_slots * pf_delta_groups[dgid].expert_stride;
                    const int64_t chunk_kb = (int64_t) ((chunk_bytes + 1023) / 1024);
                    for (int32_t iter = 0; iter < want; ++iter) {
                        {
                            std::lock_guard<std::mutex> dlock(pf_delta_mutex);
                            if ((int32_t) pf_delta_groups[dgid].ledgers[(size_t) bank_id].chunks.size() >= want) {
                                break;
                            }
                        }
                        if (bank_id == 0 && chunk_kb > 0 &&
                            !pf_delta_single_bank_requested.load(std::memory_order_acquire)) {
                            const int64_t avail_kb = pressure_read_avail_kb();
                            if (llama_moe::pf_delta_should_collapse_single_bank(
                                    avail_kb, soft_floor_kb, chunk_kb)) {
                                pf_delta_single_bank_requested.store(true, std::memory_order_release);
                            }
                        }
                        bool made_new = false;
                        bool mem_stop = false;
                        if (!ensure_pf_delta_one_chunk(
                                (int32_t) dgid, bank_id, want,
                                floor_kb, /*allow_borrow=*/true,
                                nullptr, &made_new, &mem_stop,
                                /*caller_may_sync_dsp=*/false)) {
                            if (mem_stop) {
                                stopped_mem = true;
                                pf_delta_single_bank_requested.store(true, std::memory_order_release);
                            }
                            break;
                        }
                        if (made_new) {
                            ++alloc_n;
                            alloc_bytes += chunk_bytes;
                        }
                    }
                    if (bank_id > 0 && pf_delta_single_bank_requested.load(std::memory_order_acquire)) {
                        break;
                    }
                }
            }
            if (!prefill_pf_first_layer_primed &&
                !prefill_pf_has_state.load(std::memory_order_acquire) &&
                pf_delta_single_bank_requested.load(std::memory_order_acquire) &&
                !pf_delta_single_bank_active.load(std::memory_order_acquire)) {
                maybe_activate_pf_delta_single_bank();
            }
            if (alloc_n > 0 || stopped_mem) {
                moe_log("shared-pf-pool: quiesced pre-graph delta map chunks=%d (%.1f MiB) in %.1f ms (mem_stopped=%d single_bank=%d)",
                        (int) alloc_n, (double) alloc_bytes / (1024.0 * 1024.0),
                        (double) (now_ns() - t0) / 1e6,
                        (int) stopped_mem,
                        (int) pf_delta_single_bank_requested.load(std::memory_order_acquire));
            }
        }
    }
    if (plan.mark_graph_in_flight) {
        // Barrier under pf_delta_alloc_mtx: ensures any Layer-0 prefill worker
        // already inside ext_prepare() finishes BEFORE graph_compute() submits
        // ops onto HTP dspqueue, and blocks background workers from calling
        // htp_iface_mmap_extended() while the graph is in flight.
        std::lock_guard<std::mutex> alock(pf_delta_alloc_mtx);
        pf_delta_graph_in_flight = true;
    }
}

void llama_moe_slot_runtime::impl::join_pf_delta_prealloc(bool cancel) {
    if (cancel) {
        pf_delta_prealloc_cancel.store(true, std::memory_order_release);
    }
    if (!pf_delta_prealloc_active.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lk(pf_delta_prealloc_mtx);
    if (pf_delta_prealloc_thread.joinable()) {
        pf_delta_prealloc_thread.join();
    }
    pf_delta_prealloc_active.store(false, std::memory_order_release);
}

void llama_moe_slot_runtime::impl::prealloc_pf_delta_pool_async() {
    if (!env.prefill_delta_prealloc || !pf_delta_pool_active ||
        pf_delta_groups.empty() || pf_delta_chunk_slots <= 0 ||
        n_expert <= 0 || !prefill_pf_active()) {
        return;
    }
    std::vector<int32_t> target_chunks_by_group = compute_pf_delta_target_chunks();
    bool any_needed = false;
    for (int32_t chunks : target_chunks_by_group) {
        if (chunks > 0) {
            any_needed = true;
            break;
        }
    }
    if (!any_needed) {
        return;
    }

    const int n_banks = pf_delta_single_bank_requested.load(std::memory_order_acquire)
        ? 1
        : std::min<int>(2, std::max<int>(1, model.moe_prefill_banks()));
    bool any_deficit = false;
    {
        std::lock_guard<std::mutex> dlock(pf_delta_mutex);
        for (int bank_id = 0; bank_id < n_banks && !any_deficit; ++bank_id) {
            for (size_t dgid = 0; dgid < target_chunks_by_group.size(); ++dgid) {
                const int32_t have = (int32_t) pf_delta_groups[dgid].ledgers[(size_t) bank_id].chunks.size();
                if (llama_moe::pf_delta_prealloc_deficit(have, target_chunks_by_group[dgid]) > 0) {
                    any_deficit = true;
                    break;
                }
            }
        }
    }
    if (!any_deficit) {
        return;
    }

    // Temporary prefill delta chunks are freed on Decode Step 1, so guard against
    // LMK pressure using both chunk_paging_grow_floor_kb and the device's shrink_low_kb
    // watermark (e.g. 1200 MiB on 16 GB devices) rather than only a 512 MiB floor.
    const int64_t safety_floor_kb = llama_moe::pf_delta_prealloc_safety_floor_kb(
        chunk_paging_grow_floor_kb,
        chunk_paging_watermarks.shrink_low_kb);

    std::lock_guard<std::mutex> lk(pf_delta_prealloc_mtx);
    if (pf_delta_prealloc_thread.joinable()) {
        pf_delta_prealloc_cancel.store(true, std::memory_order_release);
        pf_delta_prealloc_thread.join();
    }
    pf_delta_prealloc_cancel.store(false, std::memory_order_release);
    pf_delta_prealloc_active.store(true, std::memory_order_release);
    try {
        pf_delta_prealloc_thread = std::thread([this, targets = std::move(target_chunks_by_group), safety_floor_kb]() {
            const int64_t t0 = now_ns();
            int32_t alloc_n = 0;
            size_t  alloc_bytes = 0;
            bool stopped_mem = false;
            // Allocate Bank 0 completely before Bank 1 so Layer 0 starts UFS I/O
            // immediately while Bank 1 finishes in parallel behind Layer 0 I/O.
            const int n_banks = pf_delta_single_bank_requested.load(std::memory_order_acquire)
                ? 1
                : std::min<int>(2, std::max<int>(1, model.moe_prefill_banks()));
            for (int bank_id = 0; bank_id < n_banks && !stopped_mem; ++bank_id) {
                for (size_t dgid = 0; dgid < targets.size() && !stopped_mem; ++dgid) {
                    const int32_t want = targets[dgid];
                    if (want <= 0) continue;
                    const size_t chunk_bytes = (size_t) pf_delta_chunk_slots * pf_delta_groups[dgid].expert_stride;
                    for (int32_t iter = 0; iter < want; ++iter) {
                        if (pf_delta_prealloc_cancel.load(std::memory_order_acquire)) {
                            break;
                        }
                        {
                            std::lock_guard<std::mutex> dlock(pf_delta_mutex);
                            if ((int32_t) pf_delta_groups[dgid].ledgers[(size_t) bank_id].chunks.size() >= want) {
                                break;
                            }
                        }
                        bool made_new = false;
                        bool mem_stop = false;
                        if (!ensure_pf_delta_one_chunk((int32_t) dgid, bank_id, want,
                                                       safety_floor_kb, /*allow_borrow=*/true,
                                                       &pf_delta_prealloc_cancel,
                                                       &made_new, &mem_stop,
                                                       /*caller_may_sync_dsp=*/false)) {
                            if (mem_stop) {
                                stopped_mem = true;
                                pf_delta_single_bank_requested.store(true, std::memory_order_release);
                            }
                            break;
                        }
                        if (made_new) {
                            ++alloc_n;
                            alloc_bytes += chunk_bytes;
                        }
                    }
                    if (pf_delta_prealloc_cancel.load(std::memory_order_acquire)) {
                        break;
                    }
                }
            }
            if (alloc_n > 0 || stopped_mem) {
                moe_log("shared-pf-pool: async delta prealloc chunks=%d (%.1f MiB) in %.1f ms (mem_stopped=%d cancelled=%d)",
                        (int) alloc_n, (double) alloc_bytes / (1024.0 * 1024.0),
                        (double) (now_ns() - t0) / 1e6,
                        (int) stopped_mem,
                        (int) pf_delta_prealloc_cancel.load(std::memory_order_acquire));
            }
        });
    } catch (const std::exception &) {
        pf_delta_prealloc_active.store(false, std::memory_order_release);
    }
}



// Build scatter-gather iovecs and per-family route offsets for a delta slot.
// MUST be called while holding pf_delta_mutex (and chunk_pool_mutex when borrowing),
// snapshotting all pointers/fds/offsets BEFORE launching io_pool worker threads.
bool llama_moe_slot_runtime::impl::resolve_pf_delta_slot_locked(
        const layer_state & st, size_t il, int32_t dgid, int bank_id, int32_t delta_slot,
        struct iovec * iov_out, int32_t * fd_out, int32_t * off_out, ggml_tensor ** routes_out) {
    if (dgid < 0 || (size_t) dgid >= pf_delta_groups.size() ||
        bank_id < 0 || bank_id >= 2 || delta_slot < 0 || pf_delta_chunk_slots <= 0) {
        return false;
    }
    const auto & dg = pf_delta_groups[(size_t) dgid];
    const auto & ledger = dg.ledgers[(size_t) bank_id];
    const int32_t cidx  = delta_slot / pf_delta_chunk_slots;
    const int32_t local = delta_slot % pf_delta_chunk_slots;
    if (cidx < 0 || (size_t) cidx >= ledger.chunks.size()) return false;
    const auto & ref = ledger.chunks[(size_t) cidx];
    const size_t n_fam = st.pack_order.size();
    if (n_fam == 0 || n_fam > 4) return false;

    if (ref.borrowed) {
        if (ref.pool_idx < 0 || (size_t) ref.pool_idx >= chunk_pool.size()) return false;
        const auto & pc = chunk_pool[(size_t) ref.pool_idx];
        if (pc.group != dg.pool_gid || !pc.buf || !pf_chunk_fd) return false;
        const int fd = pf_chunk_fd(pc.buf);
        if (fd < 0) return false;
        const uintptr_t buf_base = (uintptr_t) ggml_backend_buffer_get_base(pc.buf);
        const size_t    buf_size = ggml_backend_buffer_get_size(pc.buf);
        if (il >= window_arenas.size() || !window_arenas[il]) return false;
        const auto & arena = *window_arenas[il];
        for (size_t i = 0; i < n_fam; ++i) {
            const size_t bind_idx = st.pack_order[i];
            const auto & b = st.bindings[bind_idx];
            if (!b.tensor || !b.chunk_routes || !b.tiled_bytes) return false;
            auto dec_it = std::find_if(st.dec_bindings.begin(), st.dec_bindings.end(),
                [&](const binding & db) { return db.entry == b.entry; });
            if (dec_it == st.dec_bindings.end()) return false;
            const int fam_idx = (int) std::distance(st.dec_bindings.begin(), dec_it);
            if (fam_idx < 0 || (size_t) fam_idx >= st.dec_bind_fams.size()) return false;
            const int fam_id = st.dec_bind_fams[(size_t) fam_idx];
            ggml_tensor * t = nullptr;
            for (size_t k = 0; k < pc.tensors.size() && k < arena.k8_entries.size(); ++k) {
                if (pc.tensors[k] && arena.k8_entries[k].fam == fam_id) {
                    t = pc.tensors[k];
                    break;
                }
            }
            if (!t || !t->data || t->type != b.tensor->type || local >= t->ne[2]) return false;
            uint8_t * ptr = (uint8_t *) t->data + (size_t) local * b.tiled_bytes;
            const size_t off = (size_t) ((uintptr_t) ptr - buf_base);
            if ((uintptr_t) ptr < buf_base || off + b.tiled_bytes > buf_size || off > (size_t) INT32_MAX) {
                return false;
            }
            iov_out[i]    = { ptr, b.tiled_bytes };
            fd_out[i]     = fd;
            off_out[i]    = (int32_t) off;
            routes_out[i] = b.chunk_routes;
        }
        return true;
    }

    if (ref.pool_idx < 0 || (size_t) ref.pool_idx >= pf_delta_owned.size()) return false;
    const auto & dc = pf_delta_owned[(size_t) ref.pool_idx];
    if (!dc.buf || dc.fd < 0 || dc.group_id != dgid) return false;
    const size_t layer_stride = st.tiled.stride;
    if (layer_stride == 0 || layer_stride > dg.expert_stride) return false;
    uint8_t * buf_base = (uint8_t *) ggml_backend_buffer_get_base(dc.buf);
    size_t off = (size_t) local * layer_stride;
    size_t fam_sum = 0;
    for (size_t i = 0; i < n_fam; ++i) {
        const auto & b = st.bindings[st.pack_order[i]];
        if (!b.chunk_routes || !b.tiled_bytes || off + b.tiled_bytes > dc.bytes || off > (size_t) INT32_MAX) {
            return false;
        }
        fam_sum += b.tiled_bytes;
        if (fam_sum > layer_stride) {
            return false;
        }
        iov_out[i]    = { buf_base + off, b.tiled_bytes };
        fd_out[i]     = dc.fd;
        off_out[i]    = (int32_t) off;
        routes_out[i] = b.chunk_routes;
        off += b.tiled_bytes;
    }
    return true;
}

