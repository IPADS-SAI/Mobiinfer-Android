// MoE slot runtime: decode window arena lifecycle, decode tensor binding,
// fixed-VA reservations, per-layer window resize, and legacy K8 reclaim/premap.

#include "llama-moe-slot-impl.h"

namespace llama_moe_detail {

// backend proc：sparse slab bind（nullptr peer = 该段 absent / inactive）。
moe_slab_bind_sparse_fn moe_slab_bind_sparse_proc(ggml_tensor * t) {
    if (!t || !t->buffer) return nullptr;
    auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
    auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    return reg ? (moe_slab_bind_sparse_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_slab_bind_sparse")
               : nullptr;
}

bool moe_mark_compact_if_needed(ggml_backend_buffer_type_t buft, ggml_tensor * t, bool compact_q3k) {
    if (!compact_q3k) {
        return true;
    }
    if (!buft || !t) {
        return false;
    }
    auto dev = ggml_backend_buft_get_device(buft);
    auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    using mark_fn = bool (*)(ggml_backend_buffer_type_t, ggml_tensor *);
    auto mark = reg ? (mark_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_mark_moe_expert_compact") : nullptr;
    return mark && mark(buft, t);
}

void moe_unmark_compact(ggml_backend_buffer_type_t buft, ggml_tensor * t) {
    if (!buft || !t) {
        return;
    }
    auto dev = ggml_backend_buft_get_device(buft);
    auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    using unmark_fn = void (*)(ggml_backend_buffer_type_t, ggml_tensor *);
    auto unmark = reg ? (unmark_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_unmark_moe_expert_compact") : nullptr;
    if (unmark) {
        unmark(buft, t);
    }
}

void moe_unmark_compact_all(ggml_backend_buffer_type_t buft, const std::vector<ggml_tensor *> & tensors) {
    for (ggml_tensor * t : tensors) {
        moe_unmark_compact(buft, t);
    }
}

size_t moe_packed_slot_bytes(ggml_backend_buffer_type_t buft, const ggml_tensor * src, bool compact_q3k) {
    if (!buft || !src) {
        return 0;
    }
    auto dev = ggml_backend_buft_get_device(buft);
    auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (!reg) {
        return 0;
    }
    if (src->buffer) {
        using slot_size_fn = size_t (*)(const ggml_tensor *);
        if (auto slot_size = (slot_size_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_moe_expert_slot_size")) {
            return slot_size(src);
        }
    }
    using pack_fn = size_t (*)(void *, const void *, int, int64_t, int64_t);
    auto pack = (pack_fn) ggml_backend_reg_get_proc_address(reg, compact_q3k ?
        "ggml_backend_pack_moe_expert_compact" : "ggml_backend_pack_moe_expert");
    return pack ? pack(nullptr, nullptr, src->type, src->ne[0], src->ne[1]) : 0;
}

metal_buf_fn lookup_metal_buf_fn(ggml_backend_buffer_t buf, const char * name) {
    if (!buf) {
        return nullptr;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
    if (!buft) {
        return nullptr;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (!dev) {
        return nullptr;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (!reg) {
        return nullptr;
    }
    return (metal_buf_fn) ggml_backend_reg_get_proc_address(reg, name);
}

fixedva_procs lookup_fixedva_procs(ggml_backend_buffer_t buf) {
    fixedva_procs p;
    if (!buf) return p;
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
    ggml_backend_dev_t dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (!reg) return p;
    p.reserve   = (fixedva_reserve_fn)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_fixedva_reserve_buffer");
    p.unreserve = (fixedva_unreserve_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fixedva_unreserve_buffer");
    p.set       = (fixedva_set_fn)       ggml_backend_reg_get_proc_address(reg, "ggml_backend_fixedva_set_buffer");
    p.premap    = (fixedva_premap_fn)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_fixedva_premap_buffer");
    p.hapmap    = (fixedva_hapmap_fn)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_fixedva_hap_map_buffer");
    p.map_size  = (fixedva_mapsize_fn)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_fixedva_map_size");
    p.unmap     = (fixedva_unmap_fn)     ggml_backend_reg_get_proc_address(reg, "ggml_backend_fixedva_unmap_buffer");
    p.ext_unmap = (extended_unmap_fn)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_extended_unmap_buffer");
    p.ext_prepare = (fixedva_premap_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_extended_prepare_buffer");
    return p;
}

} // namespace llama_moe_detail

namespace llama_moe_detail {

void moe_window_arena::publish_dec_bindings(llama_moe_detail::moe_dynamic_dec_bindings & bindings) const {
    std::map<size_t, llama_moe_routed_views> by_layer;
    for (const auto & e : entries) {
        if (e.fam >= 0 && (size_t) e.fam < llama_moe::expert_families.size()) {
            llama_moe_detail::expert_view(by_layer[e.il], e.fam) = e.t;
        }
    }
    for (const auto & kv : by_layer) {
        bindings.publish(kv.first, kv.second);
    }
}


void moe_window_arena::destroy() {
    for (auto & p : parts) {
        if (p.buf) {
            ggml_backend_buffer_free(p.buf);
        } else if (p.ctx && p.buft && !p.tensors.empty()) {
            moe_unmark_compact_all(p.buft, p.tensors);
        }
        if (p.ctx) {
            ggml_free(p.ctx);
        }
    }
    parts.clear();
    bytes = 0;
}


std::unique_ptr<moe_window_arena> moe_window_arena::create(
        const llama_model & model, const llama_moe_env_config & env,
        const std::vector<int32_t> & widths, int prefetch,
        size_t il_begin, size_t il_end, bool publish,
        bool is_resize, const std::vector<char> * split_layers,
        bool chunk_paging, int32_t chunk_slots,
        int32_t paging_base_chunks) {
    // Fault injection for the experiment branch（init 与 resize 分开）：
    //   LLAMA_MOE_TEST_FAIL_ARENA         → 初始化分配失败（bank-only 回退路径）
    //   LLAMA_MOE_TEST_FAIL_ARENA_RESIZE  → 局部 resize 分配失败（P1b：旧窗口应保留）
    if (llama_moe::env::live_test_fail_arena(is_resize)) {
        throw std::runtime_error(is_resize ? "LLAMA_MOE_TEST_FAIL_ARENA_RESIZE injected failure"
                                           : "LLAMA_MOE_TEST_FAIL_ARENA injected failure");
    }
    int width_max = 0;
    for (size_t il = il_begin; il < widths.size() && il < il_end; ++il) {
        width_max = std::max(width_max, widths[il]);
    }
    if (width_max <= 0) {
        return nullptr;
    }
    auto arena = std::make_unique<moe_window_arena>();
    arena->width = width_max;
    arena->prefetch = prefetch;

    // One context + one backend buffer per buffer type (one HTP device on
    // vivo; two on the dual-NSP phones).
    std::map<ggml_backend_buffer_type_t, size_t> part_of;
    auto get_part = [&](ggml_backend_buffer_type_t buft) -> part & {
        auto it = part_of.find(buft);
        if (it != part_of.end()) {
            return arena->parts[it->second];
        }
        arena->parts.push_back({});
        auto & p = arena->parts.back();
        p.buft = buft;
        ggml_init_params ip = {
            /*.mem_size   =*/ (size_t) 8 * 1024 * 1024,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        p.ctx = ggml_init(ip);
        if (!p.ctx) {
            throw std::runtime_error("failed to create decode-window ggml context");
        }
        part_of.emplace(buft, arena->parts.size() - 1);
        return p;
    };

    // P1：paging 模式下每层常驻的 base chunk 数（rows==1 → 1，rows=4 → 4）。
    // 由调用方传入（create() 是静态成员函数，拿不到 runtime impl 的成员）；
    // 调用方用 chunk_paging_base_chunks，与 pager 的 base_chunks 同一个值。
    const int n_base = chunk_paging && chunk_slots > 0 ? std::max(1, paging_base_chunks) : 1;
    (void) publish; // Publishing is always performed explicitly into context-owned dec_bindings.
    const auto & fams = llama_moe_detail::expert_members;

    const bool k8_view = env.k8_view;
    std::vector<char> k8_view_layers(model.layers.size(), 0);
    if (k8_view) {
        std::string spec = !env.k8_layers_raw.empty() ? env.k8_layers_raw : "all";
        if (spec == "all") {
            std::fill(k8_view_layers.begin(), k8_view_layers.end(), 1);
        } else {
            size_t pos = 0;
            while (pos < spec.size()) {
                size_t comma = spec.find(',', pos);
                std::string tok = spec.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
                if (!tok.empty()) {
                    size_t dash = tok.find('-');
                    if (dash != std::string::npos) {
                        int a = std::atoi(tok.substr(0, dash).c_str());
                        int b = std::atoi(tok.substr(dash + 1).c_str());
                        for (int i = a; i <= b && i >= 0 && i < (int) model.layers.size(); ++i) k8_view_layers[(size_t) i] = 1;
                    } else {
                        int a = std::atoi(tok.c_str());
                        if (a >= 0 && a < (int) model.layers.size()) k8_view_layers[(size_t) a] = 1;
                    }
                }
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        }
    }
    arena->k8_view = k8_view;
    const bool reclaim_enabled = env.k8_reclaim;

    const int k8_k = env.k8_backings();
    for (size_t il = il_begin; il < model.layers.size() && il < il_end; ++il) {
        const int32_t w_il = il < widths.size() ? widths[il] : 0;
        if (w_il <= 0) {
            continue;
        }
        const auto & L = model.layers[il];
        // task-47 split：目标层每 group 一个独立 part（1 backing = 3 family 张量），
        // 8 group -> 8 mappings/layer。其它层仍是共享 part。
        const bool k8_view_this = k8_view && k8_view_layers[(size_t) il] && (w_il % k8_k) == 0;
        // LLAMA_MOE_CHUNK_PAGING：每层只建 chunk 0（base）。每个 family 一个
        // per-slot 的 backing（= split 布局的单组），peers[0] 指向它，其余 peer
        // 为 nullptr → sparse bind 后 DSP 用 inactive 位图跳过 absent chunk。
        const bool paging_this = chunk_paging && !k8_view_this && chunk_slots > 0 &&
                (w_il % chunk_slots) == 0 && (w_il / chunk_slots) >= 2 && (w_il / chunk_slots) <= 8;
        std::vector<size_t> k8_pidx;
        if (!k8_view_this && !paging_this && split_layers && (*split_layers)[il] && (w_il % k8_k) == 0) {
            ggml_backend_buffer_type_t kbuft = nullptr;
            for (int fk = 0; fk < 4 && !kbuft; ++fk) {
                ggml_tensor * pf = (fk==0?L.ffn_gate_up_exps:(fk==1?L.ffn_gate_exps:(fk==2?L.ffn_up_exps:L.ffn_down_exps)));
                if (pf && pf->buffer) kbuft = ggml_backend_buffer_get_type(pf->buffer);
            }
            if (kbuft) {
                const int extended_groups = k8_k == 8 && !reclaim_enabled ?
                        env.k8_extended_backings() : 0;
                for (int g = 0; g < k8_k; ++g) {
                    arena->parts.push_back({});
                    auto & p = arena->parts.back();
                    p.buft = kbuft;
                    p.evictable_mapping = k8_k == 8 && !reclaim_enabled && g >= extended_groups;
                    ggml_init_params ip = { 4 * ggml_tensor_overhead(), nullptr, true };
                    p.ctx = ggml_init(ip);
                    if (!p.ctx) throw std::runtime_error("K8 part ctx");
                    k8_pidx.push_back(arena->parts.size() - 1);
                }
            }
        }
        for (int fi = 0; fi < 4; ++fi) {
            const auto & fam = fams[(size_t) fi];
            ggml_tensor * prefill = L.*fam.prefill;
            if (!prefill || !prefill->buffer) {
                continue;
            }
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(prefill->buffer);
            const auto * entry = model.moe_experts_entry(ggml_get_name(prefill));
            const bool compact_q3k = entry && entry->compact_q3k;
            const std::string name = std::string(ggml_get_name(prefill)) + ".dec";
            ggml_tensor * dec_t = nullptr;
            if (paging_this) {
                // base chunk：每 family **每个 base chunk** 一个 per-slot 张量，peer 组
                // 填前 n_base 段。peers 长度 = 该层 chunk 数（= W / chunk_slots，≤8）；
                // 其余 nullptr = absent，DSP 侧走 inactive 位图跳过。
                //
                // P1：rows > 1 时 n_base > 1（每层常驻多个 base chunk），这样窗口模式
                // 才装得下"本批最坏并集"；rows == 1 时 n_base == 1，与旧实现完全一致。
                part & p = get_part(buft);
                const int n_chunks = w_il / chunk_slots;
                const int per = w_il / n_chunks;
                k8_entry ke;
                ke.il = il; ke.fam = fi; ke.compact_q3k = compact_q3k;
                ke.peers.assign((size_t) n_chunks, nullptr);
                for (int b = 0; b < n_base; ++b) {
                    const std::string bname = b == 0 ? name : format("%s.%d", name.c_str(), b);
                    ggml_tensor * gt = ggml_new_tensor_3d(p.ctx, prefill->type,
                            prefill->ne[0], prefill->ne[1], per);
                    ggml_set_name(gt, bname.c_str());
                    if (!moe_mark_compact_if_needed(p.buft, gt, compact_q3k)) {
                        throw std::runtime_error(format("backend cannot allocate compact Q3_K expert tensor '%s'", bname.c_str()));
                    }
                    p.tensors.push_back(gt);
                    p.bytes += ggml_nbytes(gt);
                    ke.peers[(size_t) b] = gt;
                }
                // view 仍是 chunk 0（第 0 段即 slot [0, per)），页表 / 寻址不变。
                dec_t = ke.peers[0];
                ke.view = dec_t;
                arena->k8_entries.push_back(std::move(ke));
            } else if (k8_view_this) {
                part & p = get_part(buft);
                const int per = w_il / k8_k;
                ggml_tensor * base_t = ggml_new_tensor_3d(p.ctx, prefill->type,
                        prefill->ne[0], prefill->ne[1], w_il);
                ggml_set_name(base_t, name.c_str());
                if (!moe_mark_compact_if_needed(p.buft, base_t, compact_q3k)) {
                    throw std::runtime_error(format("backend cannot allocate compact Q3_K expert tensor '%s'", name.c_str()));
                }
                const size_t raw_nb1 = base_t->nb[1], raw_nb2 = base_t->nb[2], raw_nb3 = base_t->nb[3];
                // 关键：allocator 按 tensor nb 布局，必须在 alloc 前把 Q3_K base
                // 改成 tiled nb，否则 3 个 family 各按 raw 39.6MB 排布而实际需 46.1MB。
                {
                    auto dev = ggml_backend_buft_get_device(p.buft);
                    auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                    auto layout = reg ? (bool (*)(ggml_tensor *, uint64_t *, uint64_t *))
                        ggml_backend_reg_get_proc_address(reg, "ggml_backend_tiled_layout") : nullptr;
                    uint64_t tr = 0, ts = 0;
                    if (layout && layout(base_t, &tr, &ts) && tr && ts) {
                        base_t->nb[1] = (size_t) tr;
                        base_t->nb[2] = (size_t) ts;
                        base_t->nb[3] = (size_t) ts * (size_t) base_t->ne[2];
                    }
                }
                p.tensors.push_back(base_t);
                p.bytes += ggml_nbytes(base_t);
                (void) per;
                k8_entry ke;
                ke.il = il; ke.fam = fi; ke.compact_q3k = compact_q3k; ke.base = base_t;
                ke.raw_nb1 = raw_nb1; ke.raw_nb2 = raw_nb2; ke.raw_nb3 = raw_nb3;
                dec_t = base_t;   // 分配后（repack 后）再建 view
                arena->k8_entries.push_back(std::move(ke));
            } else if (!k8_pidx.empty()) {
                const int per = w_il / k8_k;
                k8_entry ke;
                ke.il = il; ke.fam = fi; ke.compact_q3k = compact_q3k;
                for (int g = 0; g < k8_k; ++g) {
                    auto & gp = arena->parts[k8_pidx[(size_t) g]];
                    ggml_tensor * gt = ggml_new_tensor_3d(gp.ctx, prefill->type,
                            prefill->ne[0], prefill->ne[1], per);
                    ggml_set_name(gt, name.c_str());
                    if (!moe_mark_compact_if_needed(gp.buft, gt, compact_q3k)) {
                        throw std::runtime_error(format("backend cannot allocate compact Q3_K expert tensor '%s'", name.c_str()));
                    }
                    gp.tensors.push_back(gt);
                    gp.bytes += ggml_nbytes(gt);
                    ke.peers.push_back(gt);
                }
                ke.view = ke.peers[0];
                arena->k8_entries.push_back(std::move(ke));
                dec_t = arena->k8_entries.back().view;
            } else {
                part & p = get_part(buft);
                ggml_tensor * t = ggml_new_tensor_3d(p.ctx, prefill->type,
                        prefill->ne[0], prefill->ne[1], w_il);
                ggml_set_name(t, name.c_str());
                if (!moe_mark_compact_if_needed(p.buft, t, compact_q3k)) {
                    throw std::runtime_error(format("backend cannot allocate compact Q3_K expert tensor '%s'", name.c_str()));
                }
                p.tensors.push_back(t);
                p.bytes += ggml_nbytes(t);
                dec_t = t;
            }
            arena->entries.push_back({ il, fi, dec_t });
        }
        if (paging_this) {
            // 预建 chunk 槽位：只有 chunk 0 有 buffer，1..n-1 是空 part 占位，
            // alloc 时直接填，指针/布局不随 chunk 增删变化。
            const size_t n_chunks = (size_t) (w_il / chunk_slots);
            while (arena->parts.size() < n_chunks) {
                arena->parts.push_back({});
            }
        }
    }

    size_t part_idx = 0;
    for (auto & p : arena->parts) {
        const size_t cur_idx = part_idx++;
        if (p.tensors.empty()) {
            continue;
        }
        p.buf = ggml_backend_alloc_ctx_tensors_from_buft(p.ctx, p.buft);
        if (!p.buf) {
            arena->destroy();
            throw std::runtime_error("failed to allocate decode-window backend buffer");
        }
        for (auto * tt : p.tensors) {
            if (!tt->buffer) moe_log("K8-DEBUG tensor=%s buffer=null partbuf=%p", ggml_get_name(tt), (void*)p.buf);
        }
        moe_log("K8-DEBUG part#%zu tensors=%zu buf=%p pbytes=%zu get_size=%zu", cur_idx, p.tensors.size(), (void*)p.buf, p.bytes, ggml_backend_buffer_get_size(p.buf));
        ggml_backend_buffer_set_usage(p.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        if (p.evictable_mapping) {
            // Wide eight-way arenas can exhaust CDSP extended mappings.
            // Ordinary mappings can be evicted by the DSP between batches.
            auto dev = ggml_backend_buft_get_device(p.buft);
            auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            auto use_32bit = reg ? (bool (*)(ggml_backend_buffer_t))
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_use_32bit_mapping") : nullptr;
            if (use_32bit && !use_32bit(p.buf)) {
                arena->destroy();
                throw std::runtime_error("failed to select evictable K8 backing mapping");
            }
        }

        // Count the real backend allocation (MBUF alignment/guard pages
        // included), not just the sum of tensor nbytes.  This is the
        // number that should track the DMA-BUF ledger.
        arena->bytes += ggml_backend_buffer_get_size(p.buf);
    }
    if (arena->parts.empty() || arena->bytes == 0) {
        arena->destroy();
        throw std::runtime_error("decode-window arena contains no tensors");
    }
    moe_log("K8-DEBUG create done il=%zu..%zu parts=%zu k8=%zu entries=%zu bytes=%zu",
            il_begin, il_end, arena->parts.size(), arena->k8_entries.size(),
            arena->entries.size(), arena->bytes);
    if (env.debug_parts) {
        for (size_t pi = 0; pi < arena->parts.size(); ++pi) {
            const auto & p = arena->parts[pi];
            std::vector<ggml_backend_buffer_t> distinct;
            for (const auto * t : p.tensors) {
                if (std::find(distinct.begin(), distinct.end(), t->buffer) == distinct.end()) {
                    distinct.push_back(t->buffer);
                }
            }
            std::string bufs;
            for (size_t i = 0; i < distinct.size() && i < 6; ++i) {
                bufs += format(" %p(%s,%zu)", (void *) distinct[i],
                        distinct[i] ? ggml_backend_buft_name(ggml_backend_buffer_get_type(distinct[i])) : "null",
                        distinct[i] ? ggml_backend_buffer_get_size(distinct[i]) : 0);
            }
            moe_log("PART-TRACE create il=%zu..%zu pi=%zu buf=%p(%s,%zu) tensors=%zu distinct=%zu%s",
                    il_begin, il_end, pi, (void *) p.buf,
                    p.buft ? ggml_backend_buft_name(p.buft) : "null",
                    p.buf ? ggml_backend_buffer_get_size(p.buf) : 0,
                    p.tensors.size(), distinct.size(), bufs.c_str());
        }
    }
    // task-47：Q3_K base 在 alloc/repack 后 nb[2] 才变成 tiled slot stride，
    // 必须在分配后创建 view，否则 offset 仍按旧 nb2，view0 与 base 错位。
    if (arena->k8_view) {
        for (auto & ke : arena->k8_entries) {
            if (!ke.base || !ke.base->buffer) continue;
            if (!ke.peers.empty()) continue;
            ggml_context * cctx = nullptr;
            for (auto & p : arena->parts) if (!p.tensors.empty() && p.buf == ke.base->buffer) cctx = p.ctx;
            if (!cctx) throw std::runtime_error("K8 view: base part ctx missing");
            const int per = (int) ke.base->ne[2] / k8_k;
            uint64_t trow = 0, tslot = 0;
            {
                auto buft = ggml_backend_buffer_get_type(ke.base->buffer);
                auto dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
                auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                auto layout = reg ? (bool (*)(ggml_tensor *, uint64_t *, uint64_t *))
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_tiled_layout") : nullptr;
                if (layout) layout(ke.base, &trow, &tslot);
            }
            moe_log("K8-STRIDE il=%zu fam=%d nb1=%zu nb2=%zu buf_size=%zu tiled_row=%llu tiled_slot=%llu per=%d",
                    ke.il, ke.fam, (size_t) ke.base->nb[1], (size_t) ke.base->nb[2],
                    ggml_backend_buffer_get_size(ke.base->buffer),
                    (unsigned long long) trow, (unsigned long long) tslot, per);
            const size_t vslot = tslot ? (size_t) tslot : (size_t) ke.base->nb[2];
            if (ke.raw_nb1) {
                // upload_moe_expert 以 tensor->nb[2] 校验 raw size，内部按 tiled
                // stride 重排；因此分配后 base 描述符恢复 raw，buffer 仍按 tiled 预留。
                ke.base->nb[1] = ke.raw_nb1;
                ke.base->nb[2] = ke.raw_nb2;
                ke.base->nb[3] = ke.raw_nb3;
            }
            for (int g = 0; g < k8_k; ++g) {
                // Keep the logical strides contiguous for backend selection.
                // Hexagon view_init translates the address to tiled storage;
                // the HTP op serializer derives its own physical strides.
                ggml_tensor * v = ggml_new_tensor_3d(cctx, ke.base->type,
                        ke.base->ne[0], ke.base->ne[1], per);
                ggml_set_name(v, ke.base->name);
                const size_t raw_slot = ke.raw_nb2 ? ke.raw_nb2 : (size_t) ke.base->nb[2];
                v->view_src  = ke.base;
                // init_tensor 要求 view_offs 是 raw_stride 的整数倍，然后内部换算到
                // tiled 地址；所以这里用 raw slot stride，而不是 tiled_slot。
                v->view_offs = (size_t) g * per * raw_slot;
                if (ggml_backend_view_init(v) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("K8 view: ggml_backend_view_init failed");
                }
                if (!ggml_is_contiguous(v) || v->buffer != ke.base->buffer ||
                    v->data != (uint8_t *) ke.base->data + (size_t) g * per * vslot) {
                    throw std::runtime_error("K8 view: logical layout or tiled alias mismatch");
                }
                if (g == 0) {
                    moe_log("K8-PEER il=%zu fam=%d data=%p nb1=%zu nb2=%zu raw=%zu tiled=%zu",
                            ke.il, ke.fam, (void*)v->data, (size_t)v->nb[1], (size_t)v->nb[2],
                            (size_t) (ke.raw_nb2 ? ke.raw_nb2 : ke.base->nb[2]), vslot);
                }
                ke.peers.push_back(v);
            }
            ke.view = ke.peers[0];
            for (auto & e : arena->entries) if (e.il == ke.il && e.fam == ke.fam) e.t = ke.view;
            moe_log("K8-VIEW il=%zu fam=%d type=%d ne0=%lld ne1=%lld base_ne2=%lld nb2=%zu per=%d view0=%p data=%p",
                    ke.il, ke.fam, (int) ke.base->type, (long long) ke.base->ne[0], (long long) ke.base->ne[1],
                    (long long) ke.base->ne[2], (size_t) ke.base->nb[2], per,
                    (void*)ke.view, (void*)ke.view->data);
        }
    }
    // task-47：把 8 个 group 张量绑成 SLAB_N 的 peers（test-only backend proc）。
    for (auto & ke : arena->k8_entries) {
        for (size_t gi = 0; gi < ke.peers.size(); ++gi) {
            if (!chunk_paging && (!ke.peers[gi] || !ke.peers[gi]->buffer)) {
                // split/view 模式 null peer 是异常；paging 模式的 peers[1..] 本来就是
                // nullptr（absent chunk），不要刷 K8-DEBUG。
                moe_log("K8-DEBUG group=%zu fam=%d tensor=%zu buffer=null", gi, ke.fam, gi);
            }
        }
        if (!ke.view || !ke.view->buffer) {
            moe_log("K8-DEBUG view buffer=null fam=%d", ke.fam);
        }
        if (chunk_paging) {
            // chunk 分页：peer 数组长度 = K，只有 chunk 0 非空；必须用 sparse bind
            auto bind_sparse = moe_slab_bind_sparse_proc(ke.view);
            if (!bind_sparse) {
                arena->destroy();
                throw std::runtime_error("LLAMA_MOE_CHUNK_PAGING requires ggml_backend_slab_bind_sparse");
            }
            if (!bind_sparse(ke.view, ke.peers.data(), (int32_t) ke.peers.size())) {
                arena->destroy();
                throw std::runtime_error("LLAMA_MOE_CHUNK_PAGING slab_bind_sparse failed");
            }
            continue;
        }
        auto buft = ggml_backend_buffer_get_type(ke.view->buffer);
        auto dev  = buft ? ggml_backend_buft_get_device(buft) : nullptr;
        auto reg  = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        auto bind_n = reg ? (bool (*)(ggml_tensor *, ggml_tensor **, int32_t))
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_slab_bind_n") : nullptr;
        if (!bind_n) {
            arena->destroy();
            throw std::runtime_error("LLAMA_MOE_K8_LAYER requires ggml_backend_slab_bind_n");
        }
        if (!bind_n(ke.view, ke.peers.data(), (int32_t) ke.peers.size())) {
            arena->destroy();
            throw std::runtime_error("LLAMA_MOE_K8_LAYER slab_bind_n failed");
        }
    }
    return arena;
}


} // namespace llama_moe_detail

using namespace llama_moe_detail;


/// Bind the runtime's decode tensors (model-owned in the old layout,
/// arena-owned in dynamic mode).  Must run after resolve_decode_window()
/// sets layer_width, and after a dynamic arena has published its pointers.
/// P1b：对给定 4 个 family 张量做绑定（不读 model->.dec），用于两阶段发布
/// 在释放旧 arena 之前预校验。
void llama_moe_slot_runtime::impl::map_k8_bases(moe_window_arena & arena) {
    for (auto & ke : arena.k8_entries) {
        if (ke.base) k8_base[ke.view] = ke.base;
    }
}



bool llama_moe_slot_runtime::impl::k8_view_live(size_t il) {
    if (chunk_paging && pager && chunk_paging_pl(il) >= 0) {
        return false; // init_chunk_paging requires split peers for every paged layer.
    }
    for (auto & a : window_arenas) {
        if (a && a->k8_view) {
            for (auto & ke : a->k8_entries) if (ke.il == il) return true;
        }
    }
    return false;
}



std::vector<ggml_tensor *> * llama_moe_slot_runtime::impl::k8_peers_live(size_t il, int fam) {
    // Paging requires one arena per layer. Read its current peers on every
    // lookup so growth and reclamation need no separate cache invalidation.
    if (chunk_paging && pager && chunk_paging_pl(il) >= 0) {
        const auto & arena = window_arenas[il];
        if (arena) {
            for (auto & entry : arena->k8_entries) {
                if (entry.fam == fam) return &entry.peers;
            }
        }
        return nullptr;
    }
    for (auto & a : window_arenas) {
        if (!a) continue;
        for (auto & ke : a->k8_entries) {
            if (ke.il == il && ke.fam == fam) return &ke.peers;
        }
    }
    return nullptr;
}



bool llama_moe_slot_runtime::impl::bind_decode_layer_from(size_t il, ggml_tensor * const ts[4], int32_t expect_width,
                            std::string & fail) {
    auto & state = layers[il];
    k8_bind_active = false;
    for (auto & a : window_arenas) if (a) for (auto & ke : a->k8_entries) if (ke.il == il) k8_bind_active = true;
    struct k8_guard { bool & f; ~k8_guard() { f = false; } } k8g{k8_bind_active};
    state.dec_bindings.clear();
    state.dec_pack_order.clear();
    state.dec_bind_fams.clear();
    state.dec_pack_ok = false;
    state.dec_pack_base = 0;
    state.dec_pack_stride = 0;
    state.dec_pack_path.clear();
    static const char * fam_names[4] = { "gate_up", "gate", "up", "down" };
    for (int k = 0; k < 4 && fail.empty(); ++k) {
        if (!ts[k]) {
            continue;
        }
        if (k8_bind_active) {
            if (k == 0 && !k8_view_live(il)) continue;   // split 时 gate_up 无 8 backing；view 可绑定
            auto * vp = k8_peers_live(il, k);
            if (!vp || vp->size() != (size_t) k8_backings) continue;
        }
        try {
            bind(state, ts[k], expect_width, &state.dec_bindings);
            state.dec_bind_fams.push_back(k);
        } catch (const std::exception & e) {
            fail = format("layer %zu family %s: name=%s ne2=%lld nbytes=%zu win=%d :: %s",
                          il, fam_names[k], ggml_get_name(ts[k]),
                          (long long) ts[k]->ne[2], ggml_nbytes(ts[k]),
                          (int) expect_width, e.what());
        }
    }
    if (fail.empty() && state.dec_bindings.empty()) {
        fail = format("layer %zu has no decode tensors", il);
    }
    if (fail.empty()) {
        finalize_pack(state.dec_bindings, state.dec_pack_order, state.dec_pack_ok,
                      state.dec_pack_base, state.dec_pack_stride, state.dec_pack_path);
    }
    return fail.empty();
}



bool llama_moe_slot_runtime::impl::bind_decode_tensors(std::string & fail, const std::vector<char> * only) {
    fail.clear();
    k8_base.clear();
    for (auto & a : window_arenas) {
        if (a) map_k8_bases(*a);
    }
    if (llama_moe::env::live_test_fail_bind()) {
        fail = "LLAMA_MOE_TEST_FAIL_BIND injected failure";
        return false;
    }
    int n_dec = 0;
    for (size_t il = 0; il < model.layers.size() && fail.empty(); ++il) {
        auto & state = layers[il];
        if (!state.enabled) {
            continue;
        }
        if (only && !(*only)[il]) {
            continue;
        }
        state.dec_bindings.clear();
        state.dec_pack_order.clear();
        state.dec_bind_fams.clear();
        state.dec_pack_ok = false;
        state.dec_tiled_fd.store(-1, std::memory_order_release);
        crc_verified.clear_layer((int32_t) il);
        k8_bind_active = false;
        for (auto & a : window_arenas) if (a) for (auto & ke : a->k8_entries) if (ke.il == il) k8_bind_active = true;
        const llama_moe_routed_views views = dec_bindings.get(il)
            ? *dec_bindings.get(il)
            : llama_moe_detail::expert_views(model.layers[il], /*decode=*/true);
        const std::pair<ggml_tensor *, const char *> fam[4] = {
            { views.gate_up, "gate_up" },
            { views.gate,    "gate"    },
            { views.up,      "up"      },
            { views.down,    "down"    },
        };
        for (int k = 0; k < 4 && fail.empty(); ++k) {
            if (!fam[k].first) {
                continue;
            }
            if (k8_bind_active) {
                if (k == 0 && !k8_view_live(il)) continue;   // split 时跳过；view 可绑定
                auto * vp = k8_peers_live(il, k);
                if (!vp || vp->size() != (size_t) k8_backings) continue;
            }
            try {
                const int32_t expect = layer_width[il] > 0 ? layer_width[il]
                                                           : decode_window + prefetch_slots;
                bind(state, fam[k].first, expect, &state.dec_bindings);
                state.dec_bind_fams.push_back(k);
            } catch (const std::exception & e) {
                ggml_tensor * t = fam[k].first;
                fail = format("layer %zu family %s: name=%s ne2=%lld nbytes=%zu "
                              "win=%d :: %s",
                              il, fam[k].second, ggml_get_name(t),
                              (long long) t->ne[2], ggml_nbytes(t),
                              (int) decode_window, e.what());
            }
        }
        if (k8_bind_active) {
            std::string fs;
            for (int f : state.dec_bind_fams) fs += std::to_string(f) + ",";
            moe_log("K8-BINDFAMS il=%zu fams=[%s] nbind=%zu", il, fs.c_str(), state.dec_bindings.size());
        }
        if (fail.empty() && state.dec_bindings.empty()) {
            fail = format("layer %zu has no decode tensors", il);
        }
        if (fail.empty()) {
            finalize_pack(state.dec_bindings, state.dec_pack_order, state.dec_pack_ok,
                          state.dec_pack_base, state.dec_pack_stride, state.dec_pack_path);
            // main 的合并 readv 快路径需要 decode 阶段的 tiled 句柄。
            state.dec_tiled = get_tiled_span(state.dec_bindings, state.dec_pack_order, state.dec_pack_path);
            n_dec++;
        }
        if (k8_bind_active && fail.empty()) {
            std::string fs, ns, os;
            for (size_t fi = 0; fi < state.dec_bind_fams.size(); ++fi) {
                if (!fs.empty()) fs += ",";
                fs += std::to_string(state.dec_bind_fams[fi]);
            }
            for (const auto & b : state.dec_bindings) {
                if (!ns.empty()) ns += ",";
                ns += ggml_get_name(b.tensor);
            }
            for (size_t oi : state.dec_pack_order) {
                if (!os.empty()) os += ",";
                os += std::to_string(oi);
            }
            moe_log("K8-BIND il=%zu fams=[%s] names=[%s] order=[%s]", il, fs.c_str(), ns.c_str(), os.c_str());
        }
    }
    if (fail.empty()) {
        recompute_dec_overlaps_prefill();
    }
    return fail.empty();
}



/// Compute exact per-layer physical overlap between decode windows and
/// prefill bank(s) in the same base buffer. Store per-tensor intervals
/// (never merge across gaps between distinct families or quant groups
/// sharing one ggml_backend_buffer_t). Also classify hybrid-reusable layers
/// whose only overlapping family(ies) live in an exclusive prefill bank.
void llama_moe_slot_runtime::impl::recompute_dec_overlaps_prefill() {
    auto range_of = [](const binding & b) -> llama_moe::binding_buffer_range {
        if (!b.tensor || !b.tensor->buffer || !b.tensor->data) {
            return {};
        }
        const uintptr_t lo = (uintptr_t) b.tensor->data;
        const uintptr_t hi = lo + ggml_nbytes(b.tensor);
        return { b.tensor->buffer, lo, hi };
    };

    const bool identity_bank_slots = (n_slots == n_expert && n_expert > 0 && n_expert <= 512);

    std::vector<std::vector<llama_moe::binding_buffer_range>> per_layer_pf(layers.size());
    for (size_t il = 0; il < layers.size(); ++il) {
        const auto & st = layers[il];
        if (!st.enabled) continue;
        per_layer_pf[il].reserve(st.bindings.size());
        for (const auto & b : st.bindings) {
            per_layer_pf[il].push_back(range_of(b));
        }
    }

    // `last_moe_layer` can run a 1-row window slice (`prefill_tail_output_layer`)
    // mid-prefill without resetting other layers; collect its decode ranges so
    // any earlier layer whose prefill bank overlaps them rejects exclusivity.
    std::vector<llama_moe::binding_buffer_range> last_layer_dec_ranges;
    if (last_moe_layer >= 0 && last_moe_layer > first_moe_layer &&
        (size_t) last_moe_layer < layers.size() && layers[(size_t) last_moe_layer].enabled) {
        const auto & last_st = layers[(size_t) last_moe_layer];
        last_layer_dec_ranges.reserve(last_st.dec_bindings.size());
        for (const auto & db : last_st.dec_bindings) {
            const auto r = range_of(db);
            if (r.valid()) {
                last_layer_dec_ranges.push_back(r);
            }
        }
    }
    const std::vector<llama_moe::binding_buffer_range> empty_ranges;

    int n_dec = 0;
    int n_overlap = 0;
    int n_hybrid = 0;
    for (size_t il = 0; il < layers.size(); ++il) {
        auto & st = layers[il];
        if (!st.enabled) continue;
        if (!st.dec_bindings.empty()) n_dec++;

        std::vector<llama_moe::binding_buffer_range> matched_dec;
        if (st.bindings.size() == st.dec_bindings.size()) {
            matched_dec.reserve(st.bindings.size());
            for (const auto & pf_b : st.bindings) {
                auto it = std::find_if(st.dec_bindings.begin(), st.dec_bindings.end(),
                    [&](const binding & db) { return db.entry == pf_b.entry; });
                matched_dec.push_back(it != st.dec_bindings.end() ? range_of(*it) : llama_moe::binding_buffer_range{});
            }
        } else {
            matched_dec.reserve(st.dec_bindings.size());
            for (const auto & db : st.dec_bindings) {
                matched_dec.push_back(range_of(db));
            }
        }

        std::vector<llama_moe::binding_buffer_range> other_pf;
        for (size_t other = 0; other < layers.size(); ++other) {
            if (other == il || !layers[other].enabled) continue;
            for (const auto & r : per_layer_pf[other]) {
                if (r.valid()) {
                    other_pf.push_back(r);
                }
            }
        }

        const auto & mid_pf_writes = (last_moe_layer >= 0 && il != (size_t) last_moe_layer)
            ? last_layer_dec_ranges : empty_ranges;
        const auto plan = llama_moe::classify_layer_prefill_reuse(
            per_layer_pf[il], matched_dec, other_pf, identity_bank_slots, mid_pf_writes);
        st.dec_overlaps_prefill      = plan.dec_overlaps_prefill;
        st.prefill_hybrid_reuse      = plan.hybrid_prefill_reuse;
        st.binding_dec_disjoint      = plan.binding_dec_disjoint;
        st.binding_pf_bank_exclusive = plan.binding_pf_bank_exclusive;
        st.clear_pf_exclusive_resident();

        if (st.dec_overlaps_prefill) n_overlap++;
        if (st.prefill_hybrid_reuse) n_hybrid++;
    }
    pf_l0_last_mask.clear();
    for (auto & st : layers) {
        st.pf_prev_chunk_freq.clear();
    }
    if (n_overlap > 0) {
        moe_log("decode-cache: phase-reuse overlap=%d/%d layers (%d disjoint + %d hybrid layers keep prefill-warm & RAM-hit)",
                n_overlap, n_dec, n_dec - n_overlap, n_hybrid);
    }
}



void llama_moe_slot_runtime::impl::clear_dec_bindings() {
    dec_bindings.clear_all();
}



int32_t llama_moe_slot_runtime::impl::compute_window_max_rows_for(const std::vector<int32_t> & widths, int32_t prefetch) const {
    int32_t cache_min = 0;
    bool have_capacity = false;
    for (size_t il = 0; il < widths.size() && il < layers.size(); ++il) {
        if (!layers[il].enabled || widths[il] <= 0) {
            continue;
        }
        // Unified live-union budgets rows on the whole window minus permanent
        // pins; split/legacy budgets on the cache region only. Preflight,
        // staging and the resolver must use the same rule. A usable==0 layer
        // (e.g. all experts pinned) still limits the batch to one row.
        const int32_t pins = (live_union_active && prefetch_unified)
                ? (int32_t) std::count(layers[il].pinned_experts.begin(), layers[il].pinned_experts.end(), (uint8_t) 1)
                : 0;
        int32_t usable = (live_union_active && prefetch_unified)
                ? std::max<int32_t>(0, widths[il] - pins)
                : std::max<int32_t>(0, widths[il] - prefetch);
        if (chunk_paging && chunk_paging_base_chunks > 0 && chunk_slots > 0) {
            const int32_t backed = chunk_paging_base_chunks * chunk_slots;
            const int32_t backed_usable = (live_union_active && prefetch_unified)
                    ? std::max<int32_t>(0, backed - pins)
                    : std::max<int32_t>(0, backed - prefetch);
            usable = std::min(usable, backed_usable);
        }
        if (!have_capacity || usable < cache_min) {
            cache_min = usable;
            have_capacity = true;
        }
    }
    if (!have_capacity) {
        cache_min = decode_window;
    }
    const int32_t rows_want = std::min(std::max(1, env.window_max_rows),
                                       llama_moe::kWindowMaxRowsGraphLimit);
    const int32_t n_used = (int32_t) model.hparams.n_expert_used;
    int32_t rows = rows_want;
    while (rows > 1 && cache_min < std::min(rows * n_used, n_expert)) {
        rows--;
    }
    return rows;
}



void llama_moe_slot_runtime::impl::compute_window_max_rows() {
    window_max_rows = compute_window_max_rows_for(layer_width, prefetch_slots);
}



/// 每层窗口当前仍驻留的专家数（expert_to_slot 有效）与窗口宽度。
/// 用来验证“resize 是否保留热缓存”：旧机制是全量重建，期望驻留数归零。
void llama_moe_slot_runtime::impl::cache_snapshot(std::string & occupied, std::string & widths) const {
    occupied.clear();
    widths.clear();
    for (const auto & st : layers) {
        if (!st.enabled) {
            continue;
        }
        int n_occ = 0;
        for (int32_t slot : st.expert_to_slot) {
            if (slot != kSlotFree) {
                ++n_occ;
            }
        }
        if (!occupied.empty()) {
            occupied += ',';
            widths += ',';
        }
        occupied += std::to_string(n_occ);
        widths += std::to_string(st.window_width);
    }
}



/// 一行 JSONL：阶段耗时 + 字节账本 + 缓存驻留 + 系统侧计数。冷路径才调用。
void llama_moe_slot_runtime::impl::log_resize_profile(const char * ev, const char * tag, resize_phase_acc & p) const {
    const int64_t t_prep = now_ns();
    std::string occ, wns;
    cache_snapshot(occ, wns);
    const long rss = moe_read_proc_value("/proc/self/status", "VmRSS");
    const long avail = moe_read_proc_value("/proc/meminfo", "MemAvailable");
    const long read_bytes = moe_read_proc_value("/proc/self/io", "read_bytes");
    const long rchar = moe_read_proc_value("/proc/self/io", "rchar");
    p.observer_ns = now_ns() - t_prep;
    moe_profile_log(
        "{\"ev\":\"%s\",\"tag\":\"%s\",\"gen\":%llu,\"from_w\":%d,\"to_w\":%d,"
        "\"phases_ns\":{\"drain\":%lld,\"drop_state\":%lld,\"free\":%lld,\"state\":%lld,"
        "\"alloc\":%lld,\"bind\":%lld,\"manager\":%lld,\"publish\":%lld,"
        "\"rollback\":%lld,\"observer\":%lld,\"total\":%lld},"
        "\"bytes\":{\"freed\":%zu,\"alloc\":%zu,\"rollback_freed\":%zu,"
        "\"arena\":%zu,\"prefill_bank\":%zu},\"arena_buft\":\"%s\","
        "\"ownership\":{\"group\":%d,\"groups_total\":%d,\"groups_rebuilt\":%d,"
        "\"layers_rebuilt\":%d,\"atomic\":%d},"
        "\"cache\":{\"occupied\":[%s],\"window_width\":[%s]},"
        "\"sys\":{\"rss_kb\":%ld,\"memavail_kb\":%ld,\"read_bytes\":%ld,\"rchar\":%ld,"
        "\"fds\":%d}}",
        ev, tag,
        (unsigned long long) window_generation, (int) p.from_w, (int) p.to_w,
        (long long) p.drain_ns, (long long) p.drop_state_ns, (long long) p.free_ns,
        (long long) p.state_ns, (long long) p.alloc_ns, (long long) p.bind_ns,
        (long long) p.manager_ns, (long long) p.publish_ns,
        (long long) p.rollback_ns, (long long) p.observer_ns, (long long) p.total_ns,
        p.freed_bytes, p.alloc_bytes, p.rollback_freed_bytes,
        window_bytes,
        prefill_bank_bytes,
        first_arena_buft_name(),
        (int) p.ownership_group, (int) p.groups_total,
        (int) p.groups_rebuilt, (int) p.layers_rebuilt, (int) p.atomic,
        occ.c_str(), wns.c_str(), rss, avail, read_bytes, rchar, moe_count_fds());
}



// ── P1b：按层组 ownership 的 arena 管理 ──────────────────────────────
/// LLAMA_MOE_OWNERSHIP_GROUP = 每多少层共用一个 arena（1=逐层，40=整窗）。
/// 默认取层数，保持与 P0/P1a 的「整窗一个 arena」行为兼容。
bool llama_moe_slot_runtime::impl::has_k8_split() const {
    return std::find(k8_split_layers.begin(), k8_split_layers.end(), 1) != k8_split_layers.end();
}



int32_t llama_moe_slot_runtime::impl::resolve_ownership_group() const {
    if (has_k8_split()) return 1;
    // B fixed-VA MVP 按层固定 VA：一个 group 必须正好是一层。
    if (!fixedva_layers.empty()) return 1;
    if (env.k8_view) return 1;   // K8 view: one backing per layer
    const size_t n = model.layers.size();
    int32_t g = env.ownership_group > 0 ? env.ownership_group : (int32_t) n;
    if (g <= 0) g = (int32_t) n;
    if (g > (int32_t) n) g = (int32_t) n;
    return g;
}



size_t llama_moe_slot_runtime::impl::group_begin(int32_t g) const { return (size_t) g * (size_t) ownership_group; }


size_t llama_moe_slot_runtime::impl::group_end(int32_t g) const {
    return std::min(model.layers.size(), group_begin(g) + (size_t) ownership_group);
}


bool llama_moe_slot_runtime::impl::group_has_width(int32_t g) const {
    for (size_t il = group_begin(g); il < group_end(g); ++il) {
        if (layers[il].enabled && il < layer_width.size() && layer_width[il] > 0) {
            return true;
        }
    }
    return false;
}



/// B fixed-VA：给一个 group 的 window arena buffer 设置固定 extended VA。
/// 必须在 buffer 第一次 mmap 之前调用（arena 刚 create、尚未执行 compute）。
/// 失败时返回 false 并按普通（随机 VA）路径继续；reservation 复用见 fixedva_res。
bool llama_moe_slot_runtime::impl::fixedva_apply_group(moe_window_arena & arena, int32_t g, const char * phase) {
    if (fixedva_layers.empty() || arena.parts.empty()) return true;
    bool any = false;
    for (size_t il = group_begin(g); il < group_end(g); ++il) {
        if (layers[il].enabled && fixedva_layers.count((int32_t) il)) {
            any = true;
            break;
        }
    }
    if (!any) return true;
    if (arena.parts.size() != 1) {
        throw std::runtime_error(format("fixedva: group=%d has %zu parts; single-part arena required (fail closed)",
                (int) g, arena.parts.size()));
    }
    moe_window_arena::part & p = arena.parts[0];
    if (part_is_multi(p)) {
        // MBUF 上限把大 part 拆成 multi buffer 时，fixed VA 需要覆盖多个 leaf，
        // 当前实现不支持；fail closed（调用方回退到 bank-only）。
        throw std::runtime_error(format("fixedva: group=%d part is split into multi-buffer leaves; unsupported (fail closed)",
                (int) g));
    }
    const fixedva_procs procs = lookup_fixedva_procs(p.buf);
    if (!procs.reserve || !procs.set) {
        throw std::runtime_error(format("fixedva: group=%d backend has no fixedva procs (fail closed)", (int) g));
    }
    // 必须按 backend 实际 rpcmem 映射大小 reserve：buffer 逻辑大小 132 MiB 会
    // 被对齐成 134 MiB（guard/对齐），reserve 132 而 DSP map 134 会
    // 0x80000583（task-31 根因），随后 op batch map 失败并 reset 0x2e。
    const uint64_t bytes = procs.map_size ? procs.map_size(p.buf)
                                          : (uint64_t) ggml_backend_buffer_get_size(p.buf);
    auto it = fixedva_res.find(g);
    if (it == fixedva_res.end() || it->second.bytes != bytes) {
        if (it != fixedva_res.end()) {
            // 窗口宽度变化：旧 reservation 不再匹配，先释放再重新 reserve。
            procs.unreserve(p.buf, it->second.va, it->second.bytes);
            fixedva_res.erase(it);
        }
        uint64_t va = 0;
        if (!procs.reserve(p.buf, bytes, &va)) {
            throw std::runtime_error(format("fixedva: group=%d reserve failed (%.2f MiB) (fail closed)",
                    (int) g, (double) bytes / 1048576.0));
        }
        it = fixedva_res.emplace(g, fixedva_reservation{va, bytes}).first;
    }
    if (!procs.set(p.buf, it->second.va)) {
        throw std::runtime_error(format("fixedva: group=%d set fixed_va failed (va=0x%llx) (fail closed)",
                (int) g, (unsigned long long) it->second.va));
    }
    // 预先映射：把 fixed buffer 的 fastrpc/DSP mapping 提前到 init，避免第一个
    // op batch 里同时做第二个 fixed map（task-31：2 个 fixed 时 DSP reset 0x2e）。
    if (procs.premap && !procs.premap(p.buf)) {
        moe_log("fixedva[%s]: group=%d premap failed; falling back to lazy map", phase, (int) g);
    }
    // task-44 根因（2026-11-17）：不要在这里直接 HAP map（旧 PREHAP 路径）。
    // `hapmap` 会在 init/restore 时先做一次 direct HAP_MEM_MAP，而首个 op batch 的
    // fixed_va 路径还会再 map 一次；release 时一次 HAP_MEM_UNMAP 只撤掉一份引用，
    // 导致 restore 用新 fd 在同一 VA premap 失败（fastrpc_mmap err 0x1a）。
    // 正确做法：这里只做 host fastrpc 注册（上面的 premap），fixed HAP map 交给
    // 首个使用该 buffer 的 op batch（lazy fixed path）。B8/B24/B8+3GiB n=64 已验证
    // 无 PREHAP 时 release/restore 全 PASS（hash cc9d542bab25b441、KV equal=1）。
    (void) procs.hapmap;   // proc 保留但不再调用（backend 仍可导出给测试/诊断）
    moe_log("fixedva[%s]: group=%d layer(s) %zu..%zu buffer=%.2f MiB va=0x%llx fixed (same VA reused)",
            phase,
            (int) g, group_begin(g), group_end(g) - 1,
            (double) bytes / 1048576.0, (unsigned long long) it->second.va);
    return true;
}



/// task-44：释放 fixed 组前撤销固定 VA 的 DSP 映射（保留 reservation）。
/// 返回 false 表示“现在不能安全释放”（proc 缺失/映射失败），调用方必须保留
/// arena —— 不能 free 出 stale HAP 映射，否则 restore 会在同一 VA 上失败。
bool llama_moe_slot_runtime::impl::fixedva_unmap_group(int32_t g) {
    if (fixedva_layers.empty()) return true;
    if (g < 0 || (size_t) g >= window_arenas.size() || !window_arenas[(size_t) g]) return true;
    auto it = fixedva_res.find(g);
    if (it == fixedva_res.end()) return true;   // 该组不是 fixed 组
    moe_window_arena & arena = *window_arenas[(size_t) g];
    if (arena.parts.size() != 1) {
        moe_log("fixedva[release]: group=%d has %zu parts; cannot unmap fixed VA", (int) g, arena.parts.size());
        return false;
    }
    moe_window_arena::part & p = arena.parts[0];
    if (part_is_multi(p)) {
        moe_log("fixedva[release]: group=%d part is split into multi-buffer leaves; keeping arena mapped",
                (int) g);
        return false;
    }
    const fixedva_procs procs = lookup_fixedva_procs(p.buf);
    if (!procs.unmap) {
        moe_log("fixedva[release]: group=%d backend has no fixedva_unmap proc; keeping arena mapped", (int) g);
        return false;
    }
    if (!procs.unmap(p.buf, it->second.va, it->second.bytes)) {
        moe_log("fixedva[release]: group=%d unmap FAILED va=0x%llx bytes=%.2f MiB; keeping arena mapped",
                (int) g, (unsigned long long) it->second.va, (double) it->second.bytes / 1048576.0);
        return false;
    }
    moe_log("fixedva[release]: group=%d layer(s) %zu..%zu va=0x%llx unmap ok (reservation kept)",
            (int) g, group_begin(g), group_end(g) - 1, (unsigned long long) it->second.va);
    return true;
}



/// 大 part 会被 `ggml_backend_buft_alloc_buffer_n()` 拆成 multi buffer：
/// `part.buf` 是 wrapper（context 是 multi context，不是 shared_buffer），
/// 真正持有 DSP 映射的是张量上的 leaf buffer。这里收集这部分 leaf。
/// 未拆分时返回 {p.buf}。
std::vector<ggml_backend_buffer_t> llama_moe_slot_runtime::impl::part_leaf_buffers(const moe_window_arena::part & p) {
    std::vector<ggml_backend_buffer_t> out;
    for (const auto * t : p.tensors) {
        if (!t || !t->buffer) continue;
        if (std::find(out.begin(), out.end(), t->buffer) == out.end()) out.push_back(t->buffer);
    }
    if (out.empty() && p.buf) out.push_back(p.buf);
    return out;
}



bool llama_moe_slot_runtime::impl::part_is_multi(const moe_window_arena::part & p) {
    if (p.tensors.empty()) return false;
    // 只要任一 tensor 指向 wrapper 之外的 buffer，就是 multi part。
    // 不只看第一个 tensor：空指针/异常布局不能把它误判成单 backing。
    for (const auto * t : p.tensors) {
        if (t && t->buffer && t->buffer != p.buf) return true;
    }
    return false;
}



/// task-44/task-48：释放 **非 fixed** extended 组前显式撤销 DSP HAP 映射
/// （host best-effort，proc 内部会打 heap stats）。旧 backend 无此 proc 时
/// 保持原行为（只靠 sbuf->unmap()）。fixed 组已由 fixedva_unmap_group 处理。
/// @param quarantine_premap  teardown 语义（只有 free_arenas 传 true）：
///        `part::premap_backing` 的 backing 若 DSP unmap 结果不确定，**不 free**，
///        从 part 摘除（intentional process-lifetime leak）。否则随后的 arena
///        析构会 `ggml_backend_buffer_free()`，其 `~shared_buffer → unmap()` 只
///        重试一次并忽略结果就释放 rpcmem —— DSP 会留下指向已释放内存的
///        stale mapping（UAF/ABA）。
/// @param quarantined  可选输出：本次被摘除（未 free）的 premap backing 数量。
bool llama_moe_slot_runtime::impl::extended_unmap_group(int32_t g, bool quarantine_premap, size_t * quarantined) {
    if (g < 0 || (size_t) g >= window_arenas.size() || !window_arenas[(size_t) g]) return true;
    if (fixedva_res.count(g)) return true;   // fixed 组走 fixedva_unmap_group
    moe_window_arena & arena = *window_arenas[(size_t) g];
    bool ok = true;
    for (size_t pi = 0; pi < arena.parts.size(); ++pi) {
        auto & p = arena.parts[pi];
        if (!p.buf) continue;                // 空 part（create() 跳过 tensors.empty()）
        if (p.unmap_done) continue;          // 幂等：同一 part 只撤一次 DSP 映射
        if (env.debug_parts) {
            const ggml_backend_buffer_type_t bt = ggml_backend_buffer_get_type(p.buf);
            moe_log("PART-TRACE unmap g=%d pi=%zu buf=%p tensors=%zu bytes=%zu buft=%s"
                    " first_tensor_buf=%p first_data=%p multi=%d",
                    (int) g, pi, (void *) p.buf, p.tensors.size(), p.bytes,
                    bt ? ggml_backend_buft_name(bt) : "null",
                    p.tensors.empty() ? nullptr : (void *) p.tensors[0]->buffer,
                    p.tensors.empty() ? nullptr : p.tensors[0]->data,
                    (int) part_is_multi(p));
        }
        bool part_ok = true;
        const std::vector<ggml_backend_buffer_t> leaves = part_leaf_buffers(p);
        for (size_t li = 0; li < leaves.size(); ++li) {
            ggml_backend_buffer_t leaf = leaves[li];
            if (p.unmap_leaves.done(leaf)) {
                continue;  // 已在更早的安全点成功撤销
            }
            const bool was_failed = p.unmap_leaves.failed(leaf);
            const int fail_group = llama_moe::env::live_test_unmap_fail_group();
            const bool inject = llama_moe::env::live_test_unmap_fail_enabled() &&
                    (fail_group < 0 || g == fail_group) &&
                    pi == llama_moe::env::live_test_unmap_fail_part() &&
                    li == llama_moe::env::live_test_unmap_fail_leaf() &&
                    (llama_moe::env::live_test_unmap_fail_persist() || !was_failed);
            if (inject) {
                moe_log("extended_unmap: TEST-INJECT group=%d pi=%zu leaf=%zu buf=%p persistent=%d; "
                        "pretending ext_unmap failed",
                        (int) g, pi, li, (void *) leaf, (int) llama_moe::env::live_test_unmap_fail_persist());
                p.unmap_leaves.mark_failed(leaf);
                part_ok = false;
                continue;
            }
            const fixedva_procs procs = lookup_fixedva_procs(leaf);
            if (!procs.ext_unmap) {
                // 旧 backend：保持 sbuf->unmap() 行为，不需要显式动作。
                p.unmap_leaves.mark_done(leaf);
                continue;
            }
            if (procs.ext_unmap(leaf)) {
                p.unmap_leaves.mark_done(leaf);
                if (was_failed) {
                    moe_log("extended_unmap: group=%d pi=%zu leaf=%zu retry ok", (int) g, pi, li);
                }
                continue;
            }
            p.unmap_leaves.mark_failed(leaf);
            moe_log("extended_unmap: group=%d pi=%zu leaf=%zu buf=%p ext_unmap failed (will retry)",
                    (int) g, pi, li, (void *) leaf);
            part_ok = false;
        }
        // 只有全部 leaf 成功才标记 part 完成；失败时保留 failed leaf 身份，
        // 让 drop/free_arenas 的下一次安全点只重试失败的 leaf。
        p.unmap_done = part_ok;
        if (part_ok) continue;
        if (quarantine_premap && p.premap_backing) {
            // Fail closed：DSP 侧是否还映射着这个 backing 无法确认。
            // 单 backing：只摘除这一条（同组其它 part 仍按既有规则释放）。
            // 带 part 索引是给设备 runner 的：它把连续完全相同的 K8-PREMAP 行判成
            // 重复写（bad_runs），同一 group 多条同尺寸 backing 失败时不能撞行。
            if (part_is_multi(p)) {
                // 正常不可达：premap 建立处已拒绝 split backing。若仍发生，
                // 不能只摘一个 leaf（multi wrapper 是唯一 owner），只能整体保留。
                k8_premap_log("K8-PREMAP teardown: group=%d part=%zu size=%zu split part has failed leaf(s); "
                        "keeping whole part mapped (intentional leak, no UAF)", (int) g, pi, p.bytes);
            } else {
                k8_premap_log("K8-PREMAP teardown: group=%d part=%zu size=%zu premapped backing unmap uncertain; "
                        "detaching (intentional leak, no UAF)", (int) g, pi, p.bytes);
            }
            if (chunk_paging) paging_quarantined_bytes += p.bytes;
            p.buf = nullptr;
            p.premap_backing = false;
            if (quarantined) ++*quarantined;
        } else {
            moe_log("extended_unmap: group=%d part=%zu has failed leaf(s); will retry at next safe point, "
                    "otherwise destruction falls back to sbuf->unmap",
                    (int) g, pi);
        }
        ok = false;
    }
    return ok;
}



/// 按当前 layer_width 建全部组 arena；失败时清空并抛出（init 的 bank-only 回退
/// 由调用方处理）。调用前 ownership_group 已确定。
void llama_moe_slot_runtime::impl::build_arenas() {
    window_arenas.clear();
    layer_arena.assign(model.layers.size(), -1);
    window_bytes = 0;
    n_arena_groups = (int32_t) ((model.layers.size() + (size_t) ownership_group - 1) / (size_t) ownership_group);
    window_arenas.clear();
    window_arenas.resize((size_t) n_arena_groups);
    try {
        for (int32_t g = 0; g < n_arena_groups; ++g) {
            if (!group_has_width(g)) {
                continue;
            }
            window_arenas[(size_t) g] = moe_window_arena::create(
                    model, env, layer_width, prefetch_slots, group_begin(g), group_end(g), true, false,
                    &k8_split_layers, chunk_paging, chunk_slots,
                    chunk_paging_base_chunks);
            if (!window_arenas[(size_t) g]) {
                continue;
            }
            fixedva_apply_group(*window_arenas[(size_t) g], g, "init");
            window_arenas[(size_t) g]->publish_dec_bindings(dec_bindings);
            window_bytes += window_arenas[(size_t) g]->bytes;
            for (size_t il = group_begin(g); il < group_end(g); ++il) {
                if (layers[il].enabled && layer_width[il] > 0) {
                    layer_arena[il] = g;
                }
            }
        }
    } catch (...) {
        window_arenas.clear();
        window_bytes = 0;
        layer_arena.assign(model.layers.size(), -1);
        throw;
    }
    // Strict B preflight: a requested fixed layer must have a live arena and a
    // reservation. This turns silent bank fallback into a hard failure for
    // acceptance runs; default remains off.
    if (env.fixedva_strict && !fixedva_layers.empty()) {
        for (int32_t il : fixedva_layers) {
            if (il < 0 || (size_t) il >= layers.size()) {
                throw std::runtime_error(format("fixedva-strict: invalid layer %d", (int) il));
            }
            const int32_t g = layer_arena[(size_t) il];
            if (g < 0 || (size_t) g >= window_arenas.size() || !window_arenas[(size_t) g]) {
                throw std::runtime_error(format("fixedva-strict: layer %d has no arena", (int) il));
            }
            if (fixedva_res.find(g) == fixedva_res.end()) {
                throw std::runtime_error(format("fixedva-strict: group %d has no reservation", (int) g));
            }
        }
    }
}



void llama_moe_slot_runtime::impl::free_arenas() {
    // task-44：fixed 组必须先撤销 DSP HAP 映射（保留 reservation），再 free arena；
    // 否则 reserved VA 上残留旧映射，后续 restore/remap 会失败。teardown 路径
    // （bank-only drop / resize / ctx 销毁）即使 unmap 失败也继续释放，避免泄漏。
    bool quarantined = false;
    if (!fixedva_layers.empty()) {
        for (int32_t g = 0; g < (int32_t) window_arenas.size(); ++g) {
            if (!window_arenas[(size_t) g]) continue;
            if (!fixedva_unmap_group(g)) {
                // Fail closed: do NOT free a buffer whose DSP fixed-VA mapping
                // could not be removed. Destroying it would leave the DSP with a
                // stale mapping and allow UAF/ABA on the next same-VA restore.
                // Quarantine the arena (intentional process-lifetime leak) and
                // preserve the reservation; teardown safety > reclaim here.
                moe_log("fixedva: free_arenas group=%d unmap failed; quarantining arena (leak, no UAF)", (int) g);
                window_arenas[(size_t) g].release();
                quarantined = true;
            }
        }
    }
    if (quarantined) {
        moe_log("fixedva: teardown quarantined arena(s); DSP-backed memory intentionally not freed");
    }
    free_chunk_pool();
    // task-48：teardown 时也显式 unmap 非 fixed extended 组（旧 backend no-op）。
    // K8-PREMAP：opt-in 预映射的 backing 若 unmap 结果不确定，摘除而不 free
    // （fail closed）。构造失败（ctor guard）与正常析构（~impl / drop）都走这里；
    // premap 关闭时没有任何 part 带该标记，行为与 v1 之前完全一致。
    size_t premap_quarantined = 0;
    int unmap_passes = llama_moe::env::live_test_unmap_passes();
    if (unmap_passes > 1) {
        moe_log("extended_unmap: TEST unmap_passes=%d (partial-failure retry check)", unmap_passes);
    }
    for (int pass = 0; pass < unmap_passes; ++pass) {
        for (int32_t g = 0; g < (int32_t) window_arenas.size(); ++g) {
            if (!window_arenas[(size_t) g]) continue;
            extended_unmap_group(g, true, &premap_quarantined);
        }
    }
    if (premap_quarantined) {
        k8_premap_log("K8-PREMAP teardown quarantined=%zu backing(s); DSP-backed memory intentionally not freed",
                premap_quarantined);
    }
    // B fixed-VA：释放 arena 前先归还 VA reservation（有 buffer 才能调 DSP unreserve）。
    if (!fixedva_res.empty()) {
        size_t skipped_unreserve = 0;
        for (auto & kv : fixedva_res) {
            const int32_t g = kv.first;
            if ((size_t) g < window_arenas.size() && window_arenas[(size_t) g] &&
                !window_arenas[(size_t) g]->parts.empty()) {
                auto & p = window_arenas[(size_t) g]->parts[0];
                if (!part_is_multi(p)) {
                    const fixedva_procs procs = lookup_fixedva_procs(p.buf);
                    if (procs.unreserve) {
                        procs.unreserve(p.buf, kv.second.va, kv.second.bytes);
                        continue;
                    }
                }
            }
            // 没有可用的单 backing buffer 可调 unreserve：账本仍必须清掉
            // （arena 即将销毁），但这是进程级 VA reservation 泄漏，明确记录。
            ++skipped_unreserve;
        }
        if (skipped_unreserve) {
            moe_log("fixedva: teardown dropped %zu reservation(s) without unreserve "
                    "(part absent/multi or proc missing); process-level VA reservation may leak",
                    skipped_unreserve);
        }
        fixedva_res.clear();
    }
    window_arenas.clear();
    fallback_active.clear(); fallback_active.resize(layers.size());
    fallback_pool.clear();
    window_bytes = 0;
    if (!layer_arena.empty()) {
        layer_arena.assign(layer_arena.size(), -1);
    }
}



const char * llama_moe_slot_runtime::impl::first_arena_buft_name() const {
    for (const auto & a : window_arenas) {
        if (a && !a->parts.empty() && a->parts[0].buft) {
            return ggml_backend_buft_name(a->parts[0].buft);
        }
    }
    return "none";
}



/// 每层每 slot 的窗口字节（用 prefill tensor 的 nbytes/ne[2] 估算），
/// 只用于「先分配还是先释放」的内存决策，不参与精确账本。
size_t llama_moe_slot_runtime::impl::layer_window_bytes_per_slot(size_t il) const {
    size_t total = 0;
    const auto & L = model.layers[il];
    const ggml_tensor * ts[4] = { L.ffn_gate_up_exps, L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps };
    for (const ggml_tensor * t : ts) {
        if (!t || t->ne[2] <= 0) {
            continue;
        }
        total += ggml_nbytes(t) / (size_t) t->ne[2];
    }
    return total;
}



/// P1b：resize 前预检 slot-manager 预算（persistent pins + 最坏选中 ≤ 新 cache）。
/// 避免「发布新窗口后才在 init_slot_managers 抛异常 → 整窗退 bank-only」的事务漏洞。
bool llama_moe_slot_runtime::impl::manager_budget_ok(const std::vector<char> & affected,
                       const std::vector<int32_t> & target, int32_t staged_prefetch,
                       std::string & why) const {
    why.clear();
    if (!slot_manager_enabled() || matmul_split > 0) {
        return true;
    }
    // W0 -> positive grow: OLD decode_window can be 0 while target widths are
    // valid, so the preflight must validate the target, not the old window.
    // Same capacity rule as the staging/init gates: unified live-union may use
    // the whole staged window (c+K), split/legacy only the cache region.
    auto usable_of = [&](int32_t w) {
        int32_t u = (live_union_active && prefetch_unified) ? w : std::max<int32_t>(0, w - staged_prefetch);
        if (chunk_paging && chunk_paging_base_chunks > 0 && chunk_slots > 0) {
            const int32_t backed = chunk_paging_base_chunks * chunk_slots;
            u = std::min(u, (live_union_active && prefetch_unified)
                    ? backed
                    : std::max<int32_t>(0, backed - staged_prefetch));
        }
        return u;
    };
    int32_t cache_min = 0;
    bool have_capacity = false;
    for (size_t il = 0; il < layers.size(); ++il) {
        if (!layers[il].enabled) {
            continue;
        }
        const int32_t w = affected[il] ? target[il] : (il < layer_width.size() ? layer_width[il] : 0);
        // Pins are permanent only in the unified live-union capacity model;
        // in the legacy split model the per-layer check below rejects the
        // pin+worst budget against the cache region instead.
        const int32_t pins = (live_union_active && prefetch_unified)
                ? (int32_t) std::count(layers[il].pinned_experts.begin(),
                                       layers[il].pinned_experts.end(), (uint8_t) 1)
                : 0;
        const int32_t usable = std::max<int32_t>(0, usable_of(w) - pins);
        if (!have_capacity || usable < cache_min) {
            cache_min = usable;
            have_capacity = true;
        }
    }
    if (!have_capacity) {
        cache_min = decode_window;
    }
    const int32_t rows_want = std::min(std::max(1, env.window_max_rows),
                                       llama_moe::kWindowMaxRowsGraphLimit);
    const int32_t n_used = (int32_t) model.hparams.n_expert_used;
    int32_t rows = rows_want;
    while (rows > 1 && cache_min < std::min(rows * n_used, n_expert)) {
        rows--;
    }
    for (size_t il = 0; il < layers.size(); ++il) {
        if (!layers[il].enabled) {
            continue;
        }
        // The new row limit is global: validate unchanged layers too, using
        // their current width (an unchanged pinned layer can become illegal
        // when another layer's grow lifts the global row limit).
        const int32_t w = affected[il] ? target[il] : (il < layer_width.size() ? layer_width[il] : 0);
        const int32_t persistent = (int32_t) std::count(
                layers[il].pinned_experts.begin(), layers[il].pinned_experts.end(), (uint8_t) 1);
        const int32_t worst_selected = std::min(n_expert - persistent, rows * n_used);
        const int32_t cache = usable_of(w);
        if (persistent + worst_selected > cache) {
            why = format("layer %zu: persistent %d + worst selected %d > cache %d",
                         il, persistent, worst_selected, cache);
            return false;
        }
    }
    return true;
}



/// Free the current decode arena and all runtime state that points into it.
/// The caller must guarantee that no decode is in flight.  This publishes a
/// valid bank-only configuration before returning; it never leaves dangling
/// model->.dec pointers.
/// Drop one layer's runtime state (manager/cache/bindings/dec pointers) without
/// touching other layers or other groups' arenas.  Caller must hold the safety
/// guarantee (drained lookahead, no decode in flight).
void llama_moe_slot_runtime::impl::drop_layer_state_locked(size_t il) {
    auto & st = layers[il];
    if (!st.enabled) {
        return;
    }
    std::lock_guard<std::mutex> lk(st.mutex);
    if (st.manager) {
        st.manager->release_selected();
        st.manager->reset_binding();
        st.manager.reset();
    }
    clear_layer_cache(st);
    st.clear_pf_exclusive_resident();
    st.dec_warmed_once.store(false, std::memory_order_release);
    st.dec_warmed_wide.store(false, std::memory_order_release);
    st.pf_prev_chunk_freq.clear();
    st.dec_bindings.clear();
    st.dec_pack_order.clear();
    st.dec_pack_ok = false;
    st.dec_tiled_fd.store(-1, std::memory_order_release);
    crc_verified.clear_layer((int32_t) (&st - layers.data()));
    st.dec_pack_base = 0;
    st.dec_pack_stride = 0;
    st.dec_pack_path.clear();
    st.window_start = 0;
    st.window_width = 0;
    st.slot_to_expert.assign(n_slots, kSlotFree);
    st.slot_age.assign(n_slots, 0);
    st.expert_to_slot.assign(n_expert, kSlotFree);
    st.protected_experts.assign(n_expert, 0);
    st.requests.clear();
    st.slab_released = false;
    // P1b：arena 换掉后，旧组里被重建层的 prewarm 落位记录必须移除；
    // 否则首次进入窗口时 publish_prewarm_placed() 只重挂整数映射、不重读字节，
    // 会把新 arena 的空槽当成预热点（静默读错权重）。
    if (!prewarm_placed.empty()) {
        prewarm_placed.erase(std::remove_if(prewarm_placed.begin(), prewarm_placed.end(),
            [&](const prewarm_place & p) { return p.layer == (int) il; }), prewarm_placed.end());
        // prewarm_ready=false 可能表示「本轮的 placement 已被消费/清缓存」，
        // 删掉一层后不能把它重新置 true（否则下一次窗口会重挂被淘汰的旧 slot）。
        prewarm_ready = prewarm_ready && !prewarm_placed.empty();
    }
}



void llama_moe_slot_runtime::impl::clear_layer_dec_pointers(size_t il) {
    dec_bindings.clear_layer(il);
}



void llama_moe_slot_runtime::impl::drop_decode_window_locked(resize_phase_acc * prof) {
    int64_t t_phase = prof ? now_ns() : 0;
    // Always drain: lookahead and prefill workers may be touching dec_bindings
    // or the arena even when the managed slot-manager path is disabled.
    // Releasing the backing buffer before they stop is a use-after-free.
    lookahead.drain();
    drain_prefill_workers(true);
    release_pf_delta_pool();
    if (prof) {
        prof->drain_ns = now_ns() - t_phase;
        t_phase = now_ns();
    }
    for (size_t il = 0; il < layers.size(); ++il) {
        drop_layer_state_locked(il);
        // The pool owns shared_chunks. Bank-only execution must not use
        // slot owners or reservations from the window being destroyed.
        auto & st = layers[il];
        st.shared_chunks.fill(nullptr);
        st.shared_reservation.fill(0);
        st.shared_binding_base = 0;
        st.placement_classes = nullptr;
        st.k8_missing = 0;
        st.k8_group_width = 0;
        st.cold_offers.clear();
        st.shared_shortages = 0;
        st.needs_spare = false;
        if (il < layer_generation.size()) {
            ++layer_generation[il];
        }
    }
    clear_dec_bindings();
    if (prof) {
        prof->drop_state_ns = now_ns() - t_phase;
        t_phase = now_ns();
    }
    const size_t freed_bytes = window_bytes;
    for (auto & a : fallback_active) a.reset();
    fallback_pool.clear();
    free_arenas();
    if (prof) {
        prof->free_ns = now_ns() - t_phase;
        prof->freed_bytes = freed_bytes;
        prof->ownership_group = ownership_group;
        prof->groups_total = n_arena_groups;
        prof->groups_rebuilt = n_arena_groups;
        prof->layers_rebuilt = (int32_t) layers.size();
    }
    if (freed_bytes) {
        moe_log("decode-cache: released decode arenas %.2f MiB", freed_bytes / 1024.0 / 1024.0);
    }
    decode_window = 0;
    prefetch_slots = 0;
    window_max_rows = 1;
    layer_width.assign(layers.size(), 0);
    // refresh_far/near in process() does not re-check window_mode and calls
    // arm_refreshed()->enqueue_fn; after the managers are gone that would
    // dereference a null st.manager.  Static W0 is rejected at init for the
    // same reason, so a dynamic shrink must disable refresh permanently
    // (a later grow keeps the simpler non-refresh prefetch path).
    if (lookahead.refresh) {
        lookahead.refresh = false;
        moe_log("decode-cache: prefetch-refresh disabled after window drop");
    }
    lookahead.window_mode = false;
    prewarm_ready = false;
    prewarm_placed.clear();
    // Predictions and deferred installs refer to the old arena/slots.
    // Workers are drained above and no decode is active, so it is safe to
    // drop them before the next resize publishes a new generation.
    {
        std::lock_guard<std::mutex> lk(pred_mtx);
        for (auto & v : predicted) v.clear();
        for (auto & v : pred_hint) v.clear();
        for (auto & v : pred_hist) v.clear();
    }
    for (auto & v : deferred) v.clear();
    ++window_generation;
}



/// Per-layer runtime resize.  `widths` is indexed by model layer and must
/// contain exactly model.layers.size() entries; disabled entries are
/// ignored.  All enabled entries must be positive, or all zero (bank-only).
bool llama_moe_slot_runtime::impl::resize_decode_window_layers(const std::vector<int32_t> & widths) {
    if (pool_enabled() && std::any_of(fallback_active.begin(), fallback_active.end(),
                                      [](const std::unique_ptr<moe_window_arena> & a) { return a != nullptr; })) {
        moe_log("decode-cache: resize rejected while slab fallback pool is active; restore first");
        return false;
    }
    if (!dynamic_window) {
        moe_log("decode-cache: resize rejected (LLAMA_MOE_DYNAMIC_WINDOW is off)");
        return false;
    }
    std::lock_guard<std::mutex> lk(resize_mutex);
    if (cur.n_layers > 0) {
        moe_log("decode-cache: resize rejected (decode state is active)");
        return false;
    }
    std::vector<uint8_t> enabled_layers(layers.size(), 0);
    for (size_t il = 0; il < layers.size(); ++il) {
        enabled_layers[il] = layers[il].enabled ? 1 : 0;
    }
    const int32_t n_used = (int32_t) model.hparams.n_expert_used;
    const auto plan = llama_moe::config::validate_layer_resize_widths(widths, enabled_layers, n_used, 1024);
    switch (plan.status) {
        case llama_moe::config::layer_resize_status::err_size_mismatch:
            moe_log("decode-cache: resize rejected (got %zu widths, expected %zu)",
                    widths.size(), layers.size());
            return false;
        case llama_moe::config::layer_resize_status::err_negative:
            moe_log("decode-cache: resize rejected (negative width %d at layer %zu)",
                    (int) plan.bad_width, plan.bad_layer);
            return false;
        case llama_moe::config::layer_resize_status::err_mixed_zero:
            moe_log("decode-cache: resize rejected (mixed zero/non-zero layer widths)");
            return false;
        case llama_moe::config::layer_resize_status::ok_bank_only: {
            if (decode_window == 0) {
                return true;
            }
            resize_phase_acc prof;
            const bool prof_on = moe_resize_profile();
            if (prof_on) {
                prof.begin_ns = now_ns();
                prof.from_w = decode_window;
            }
            moe_log("decode-cache: resize %d -> 0 (bank-only)", (int) decode_window);
            drop_decode_window_locked(prof_on ? &prof : nullptr);
            init_dsp_slot_tables();
            const int64_t t_pub = prof_on ? now_ns() : 0;
            moe_log("decode-cache: bank-only published (generation %llu)",
                    (unsigned long long) window_generation);
            if (prof_on) {
                prof.publish_ns = now_ns() - t_pub;
                prof.to_w = 0;
                prof.total_ns = now_ns() - prof.begin_ns;
                log_resize_profile("resize", "shrink-bank-only", prof);
            }
            return true;
        }
        case llama_moe::config::layer_resize_status::ok_positive:
            break;
    }

    const std::vector<int32_t> & want = plan.clamped;
    const int32_t max_w = plan.max_w;
    if (configured_prefetch <= 0) {
        configured_prefetch = model.moe_prefetch_slots();
    }
    const int32_t K = std::max(0, configured_prefetch);
    bool changed = (int32_t) decode_window != max_w || prefetch_slots != K;
    for (size_t il = 0; il < layers.size() && !changed; ++il) {
        if (layers[il].enabled && il < layer_width.size() && layer_width[il] != want[il] + K) {
            changed = true;
        }
    }
    if (!changed) {
        return true;
    }

    // ── P1b：按层组增量 resize ────────────────────────────────────────
    // 旧实现靠 drop_decode_window_locked() 里的 lookahead.drain() 保证没有
    // 预读 worker 还在写 arena；P1b 不再整窗 drop，必须在改动任何 arena 前
    // 自己 drain，否则可能在释放/重绑定时与在飞 I/O 竞争（UAF）。
    const int64_t t_drain = now_ns();
    lookahead.drain();
    drain_prefill_workers(true);
    release_pf_delta_pool();
    const int64_t drain_ns = now_ns() - t_drain;

    // target[il] = cache 宽度 + K；只重建受影响层所在的组，未受影响的组
    // 保留自己的 buffer/映射/slot 缓存。
    std::vector<int32_t> target(layers.size(), 0);
    std::vector<char> affected(layers.size(), 0);
    int32_t n_layers_rebuilt = 0;
    for (size_t il = 0; il < layers.size(); ++il) {
        if (!layers[il].enabled) {
            continue;
        }
        const int32_t t = want[il] + K;
        target[il] = t;
        const int32_t cur = (il < layer_width.size()) ? layer_width[il] : 0;
        if (cur != t || (il < layer_arena.size() && layer_arena[il] < 0)) {
            affected[il] = 1;
            ++n_layers_rebuilt;
        }
    }
    std::set<int32_t> rebuild_groups;
    for (size_t il = 0; il < layers.size(); ++il) {
        if (!affected[il]) {
            continue;
        }
        int32_t g = (il < layer_arena.size() && layer_arena[il] >= 0)
                    ? layer_arena[il]
                    : (int32_t) (il / (size_t) std::max(1, (int) ownership_group));
        rebuild_groups.insert(g);
    }
    // arena 是组级替换：组内**所有** enabled 层都必须 drop/rebind，否则未改
    // 宽度的层的 dec_bindings 会指向已释放的旧 arena（UAF）。
    n_layers_rebuilt = 0;
    for (size_t il = 0; il < layers.size(); ++il) {
        if (!layers[il].enabled) {
            continue;
        }
        if (affected[il]) {
            // already
        } else if (il < layer_arena.size() && layer_arena[il] >= 0 &&
                   rebuild_groups.count(layer_arena[il])) {
            affected[il] = 1;
        }
        if (affected[il]) {
            ++n_layers_rebuilt;
        }
    }
    if (n_layers_rebuilt == 0 && (int32_t) decode_window == max_w && prefetch_slots == K) {
        return true;
    }

    resize_phase_acc prof;
    const bool prof_on = moe_resize_profile();
    if (prof_on) {
        prof.begin_ns = now_ns() - drain_ns;
        prof.drain_ns = drain_ns;
        prof.from_w = decode_window;
        prof.ownership_group = ownership_group;
        prof.groups_total = n_arena_groups;
        prof.groups_rebuilt = (int32_t) rebuild_groups.size();
        prof.layers_rebuilt = n_layers_rebuilt;
    }
    moe_log("decode-cache: resize layers max %d -> %d (K=%d), ownership_group=%d, "
            "rebuild %d group(s)/%d layer(s), generation %llu",
            (int) decode_window, (int) max_w, (int) K, (int) ownership_group,
            (int) rebuild_groups.size(), (int) n_layers_rebuilt,
            (unsigned long long) (window_generation + 1));

    // 1) 先分配新组 arena：失败时旧窗口原样保留（P1b 的原子性要求）。
    std::vector<int32_t> new_widths(layers.size(), 0);
    for (size_t il = 0; il < layers.size(); ++il) {
        new_widths[il] = affected[il] ? target[il] : layer_width[il];
    }
    if (prof_on) {
        std::string mgr_why;
        if (!manager_budget_ok(affected, target, K, mgr_why)) {
            moe_log("decode-cache: resize rejected before allocation: %s; keeping old window",
                    mgr_why.c_str());
            prof.to_w = decode_window;
            prof.total_ns = now_ns() - prof.begin_ns;
            log_resize_profile("resize", "manager-rejected-keep-old", prof);
            return false;
        }
    } else {
        std::string mgr_why;
        if (!manager_budget_ok(affected, target, K, mgr_why)) {
            moe_log("decode-cache: resize rejected before allocation: %s; keeping old window",
                    mgr_why.c_str());
            return false;
        }
    }

    // 1) 决定「先分配后释放（局部、原子）」还是「先释放后分配（全窗/内存不足）」：
    //    - 全窗重建（ownership_group=层数，或重建覆盖所有组）沿用旧机制路径，
    //      否则会同时持有 2× 窗口（vivo 15GB 装不下，实测会被 LMKD 杀掉）；
    //    - 局部重建时，若估计新增字节 + 2 GiB 余量超过 MemAvailable，也先释放，
    //      并在 JSONL 里记 atomic=0，避免把非原子路径当原子证据。
    const bool full_rebuild = rebuild_groups.size() == (size_t) n_arena_groups;
    size_t old_rebuild_bytes = 0;
    for (int32_t g : rebuild_groups) {
        if ((size_t) g < window_arenas.size() && window_arenas[(size_t) g]) {
            old_rebuild_bytes += window_arenas[(size_t) g]->bytes;
        }
    }
    size_t new_est_bytes = 0;
    for (int32_t g : rebuild_groups) {
        for (size_t il = group_begin(g); il < group_end(g); ++il) {
            if (layers[il].enabled && new_widths[il] > 0) {
                new_est_bytes += layer_window_bytes_per_slot(il) * (size_t) new_widths[il];
            }
        }
    }
    new_est_bytes += new_est_bytes / 64; // ~2% 对齐/guard 余量
    const long avail_kb = moe_read_proc_value("/proc/meminfo", "MemAvailable");
    // 原子路径要**同时持有旧组 + 新组**，所需额外内存是整份 new_est（不是差值）。
    const double new_est_mb = (double) new_est_bytes / (1024.0 * 1024.0);
    const bool allow_atomic = !full_rebuild &&
            (avail_kb < 0 || new_est_mb + 2048.0 <= (double) (avail_kb / 1024));
    prof.atomic = allow_atomic ? 1 : 0;

    std::map<int32_t, std::unique_ptr<moe_window_arena>> new_arenas;
    size_t freed_bytes = 0;
    int64_t t_phase = prof_on ? now_ns() : 0;

    if (!allow_atomic) {
        // 先释放受影响组/层（旧窗口这一步就没了；失败则退回 bank-only）。
        for (int32_t g : rebuild_groups) {
            for (size_t il = group_begin(g); il < group_end(g); ++il) {
                if (!affected[il]) {
                    continue;
                }
                drop_layer_state_locked(il);
                clear_layer_dec_pointers(il);
            }
            if ((size_t) g < window_arenas.size() && window_arenas[(size_t) g]) {
                freed_bytes += window_arenas[(size_t) g]->bytes;
                window_arenas[(size_t) g].reset();
            }
        }
        window_bytes = 0;
        for (const auto & a : window_arenas) {
            if (a) {
                window_bytes += a->bytes;
            }
        }
        if (prof_on) {
            prof.free_ns = now_ns() - t_phase;
            prof.freed_bytes = freed_bytes;
            t_phase = now_ns();
        }
    }

    const int64_t t_alloc = prof_on ? now_ns() : 0;
    try {
        for (int32_t g : rebuild_groups) {
            bool any = false;
            for (size_t il = group_begin(g); il < group_end(g); ++il) {
                if (layers[il].enabled && new_widths[il] > 0) {
                    any = true;
                    break;
                }
            }
            if (!any) {
                new_arenas[g] = nullptr;
                continue;
            }
            new_arenas[g] = moe_window_arena::create(
                    model, env, new_widths, K, group_begin(g), group_end(g),
                    allow_atomic ? false : true, /*is_resize=*/true);
            if (!new_arenas[g]) {
                throw std::runtime_error("empty group arena");
            }
            fixedva_apply_group(*new_arenas[g], g, "resize");
        }
    } catch (const std::exception & e) {
        const auto recovery = llama_moe::config::classify_resize_failure_recovery(allow_atomic);
        moe_log("decode-cache: resize allocation failed: %s (%s)", e.what(),
                recovery == llama_moe::config::resize_failure_recovery::keep_old_window
                    ? "keeping old window" : "old window already released");
        if (prof_on) {
            prof.alloc_ns = now_ns() - t_alloc;
        }
        if (recovery == llama_moe::config::resize_failure_recovery::keep_old_window) {
            // 两阶段发布：create(publish=false) 没有改 model->.dec / runtime 状态，
            // 旧窗口的指针、映射、缓存全部原样保留。
            if (prof_on) {
                prof.to_w = decode_window;
                prof.total_ns = now_ns() - prof.begin_ns;
                log_resize_profile("resize", "alloc-failed-keep-old", prof);
            }
            return false;
        }
        const int64_t t_rb = prof_on ? now_ns() : 0;
        drop_decode_window_locked();
        if (prof_on) {
            prof.rollback_ns = now_ns() - t_rb;
            prof.to_w = 0;
            prof.total_ns = now_ns() - prof.begin_ns;
            log_resize_profile("resize", "alloc-failed-bank-only", prof);
        }
        return false;
    }
    if (prof_on) {
        prof.alloc_ns = now_ns() - t_alloc;
        for (const auto & kv : new_arenas) {
            if (kv.second) {
                prof.alloc_bytes += kv.second->bytes;
            }
        }
    }

    // 1.5) 局部事务：在释放旧组之前完成「新张量绑定」和「slot_manager 构造」，
    //      任何一步失败都恢复旧绑定字段/指针并保留旧窗口（bind/manager 也不
    //      再是发布后的不可回滚点）。
    struct staged_layer {
        std::vector<binding> bindings;
        std::vector<size_t> pack_order;
        bool pack_ok = false;
        size_t pack_base = 0, pack_stride = 0;
        std::string pack_path;
        std::unique_ptr<llama_moe::slot_manager> manager;
        int32_t width = 0;
        std::vector<int32_t> slot_to_expert;
        std::vector<uint64_t> slot_age;
        std::vector<llama_moe::slot_manager::result> requests;
    };
    struct saved_layer {
        std::vector<binding> bindings;
        std::vector<size_t> pack_order;
        bool pack_ok = false;
        size_t pack_base = 0, pack_stride = 0;
        std::string pack_path;
        std::vector<int> dec_bind_fams;
    };
    std::map<size_t, staged_layer> staged;
    std::map<size_t, saved_layer> saved_old;
    int64_t stage_bind_ns = -1, stage_mgr_ns = -1;
    bool staged_ok = false;
    if (allow_atomic) {
        // 无分配回滚：catch 里必须先恢复旧 binding 字段，再做任何可能抛异常的诊断
        // 字符串/日志（bad_alloc 时恢复本身不能再分配）。
        bool restored = false;
        auto restore_saved = [&]() noexcept {
            if (restored) {
                return;
            }
            restored = true;
            for (auto & kv : saved_old) {
                try {
                    auto & st = layers[kv.first];
                    st.dec_bindings = std::move(kv.second.bindings);
                    st.dec_bind_fams = std::move(kv.second.dec_bind_fams);
                    st.dec_pack_order = std::move(kv.second.pack_order);
                    st.dec_pack_ok = kv.second.pack_ok;
                    st.dec_pack_base = kv.second.pack_base;
                    st.dec_pack_stride = kv.second.pack_stride;
                    st.dec_pack_path = std::move(kv.second.pack_path);
                } catch (...) {
                    // move 到已有对象不应分配；真抛也只能放弃该层恢复。
                }
            }
        };
        std::string why;
        bool ok = true;
        const int64_t t_bind = prof_on ? now_ns() : 0;
        try {
        std::map<size_t, std::array<ggml_tensor *, 4>> new_ts;
        for (const auto & kv : new_arenas) {
            if (!kv.second) {
                continue;
            }
            for (const auto & e : kv.second->entries) {
                new_ts[e.il][(size_t) e.fam] = e.t;
            }
        }
        const int32_t rows_new = compute_window_max_rows_for(new_widths, K);
        for (size_t il = 0; il < layers.size() && ok; ++il) {
            if (!layers[il].enabled || !affected[il]) {
                continue;
            }
            auto & st = layers[il];
            saved_old[il] = saved_layer{ st.dec_bindings, st.dec_pack_order, st.dec_pack_ok,
                                         st.dec_pack_base, st.dec_pack_stride, st.dec_pack_path , st.dec_bind_fams};
            if (!bind_decode_layer_from(il, new_ts[il].data(), target[il], why)) {
                ok = false;
                break;
            }
            auto & sc = staged[il];
            sc.bindings = st.dec_bindings;
            sc.pack_order = st.dec_pack_order;
            sc.pack_ok = st.dec_pack_ok;
            sc.pack_base = st.dec_pack_base;
            sc.pack_stride = st.dec_pack_stride;
            sc.pack_path = st.dec_pack_path;
            sc.width = target[il];
            const size_t capacity = (size_t) std::max(n_slots, target[il]);
            sc.slot_to_expert.assign(capacity, kSlotFree);
            sc.slot_age.assign(capacity, 0);
            st.requests.resize((size_t) n_expert);
            sc.requests = st.requests;
        }
        stage_bind_ns = prof_on ? now_ns() - t_bind : -1;
        const int64_t t_mgr = prof_on ? now_ns() : 0;
        if (ok && slot_manager_enabled() && decode_window > 0 && matmul_split == 0) {
            for (size_t il = 0; il < layers.size() && ok; ++il) {
                if (!layers[il].enabled || !affected[il]) {
                    continue;
                }
                auto m = make_slot_manager(il, target[il], K, rows_new, why);
                if (!m) {
                    ok = false;
                    break;
                }
                staged[il].manager = std::move(m);
            }
        }
        stage_mgr_ns = prof_on ? now_ns() - t_mgr : -1;
        } catch (const std::bad_alloc &) {
            ok = false;
            restore_saved();
            why = "staging bad_alloc";
        } catch (const std::exception & e) {
            ok = false;
            restore_saved();
            try { why = format("staging exception: %s", e.what()); } catch (...) { why = "staging exception"; }
        } catch (...) {
            ok = false;
            restore_saved();
            why = "staging exception (unknown)";
        }
        if (!ok) {
            restore_saved();
            moe_log("decode-cache: staged resize failed: %s; keeping old window", why.c_str());
            if (prof_on) {
                prof.bind_ns = stage_bind_ns;
                prof.manager_ns = stage_mgr_ns;
                prof.to_w = decode_window;
                prof.total_ns = now_ns() - prof.begin_ns;
                log_resize_profile("resize", "staged-failed-keep-old", prof);
            }
            return false;
        }
        staged_ok = true;
    }

    // 2) 发布：统一把新 arena 视图发布到 context 持有的 dec_bindings，再释放旧组；
    //    未受影响的层/组完全不动。
    for (const auto & kv : new_arenas) {
        if (kv.second) {
            kv.second->publish_dec_bindings(dec_bindings);
        }
    }
    decode_window = max_w;
    prefetch_slots = K;
    int64_t t_pub = prof_on ? now_ns() : 0;
    if ((int32_t) window_arenas.size() < n_arena_groups) {
        window_arenas.resize((size_t) n_arena_groups);
    }
    for (int32_t g : rebuild_groups) {
        if (allow_atomic) {
            for (size_t il = group_begin(g); il < group_end(g); ++il) {
                if (!affected[il]) {
                    continue;
                }
                // 只清 runtime 状态；model->.dec 已由新 arena 的 create() 指向新张量。
                drop_layer_state_locked(il);
                auto it = staged.find(il);
                if (it != staged.end()) {
                    auto & sc = it->second;
                    auto & st2 = layers[il];
                    st2.dec_bindings = std::move(sc.bindings);
                    st2.dec_pack_order = std::move(sc.pack_order);
                    st2.dec_pack_ok = sc.pack_ok;
                    st2.dec_pack_base = sc.pack_base;
                    st2.dec_pack_stride = sc.pack_stride;
                    st2.dec_pack_path = std::move(sc.pack_path);
                    // commit 只做 noexcept move：requests/slot 数组已在 staging 预分配。
                    st2.slot_to_expert = std::move(sc.slot_to_expert);
                    st2.slot_age = std::move(sc.slot_age);
                    st2.requests = std::move(sc.requests);
                    if (sc.manager) {
                        st2.manager = std::move(sc.manager);
                    }
                }
            }
            if ((size_t) g < window_arenas.size() && window_arenas[(size_t) g]) {
                freed_bytes += window_arenas[(size_t) g]->bytes;
                window_arenas[(size_t) g].reset();
            }
        }
        window_arenas[(size_t) g] = std::move(new_arenas[g]);
    }
    if (allow_atomic && prof_on) {
        prof.free_ns = now_ns() - t_pub;
        prof.freed_bytes = freed_bytes;
    }
    if (prof_on) {
        t_phase = now_ns();
    }
    for (size_t il = 0; il < layers.size(); ++il) {
        if (!layers[il].enabled || !affected[il]) {
            continue;
        }
        layer_width[il] = target[il];
        layers[il].window_start = 0;
        layers[il].window_width = target[il];
        layers[il].slab_released = false;
        if (!staged_ok) {
            const size_t capacity = (size_t) std::max(n_slots, target[il]);
            layers[il].slot_to_expert.assign(capacity, kSlotFree);
            layers[il].slot_age.assign(capacity, 0);
        }
    }
    for (int32_t g = 0; g < n_arena_groups; ++g) {
        const bool have = (size_t) g < window_arenas.size() && window_arenas[(size_t) g] != nullptr;
        for (size_t il = group_begin(g); il < group_end(g); ++il) {
            if (!layers[il].enabled) {
                continue;
            }
            layer_arena[il] = (have && new_widths[il] > 0) ? g : -1;
        }
    }
    window_bytes = 0;
    for (const auto & a : window_arenas) {
        if (a) {
            window_bytes += a->bytes;
        }
    }
    for (size_t il = 0; il < layers.size(); ++il) {
        if (layers[il].enabled && affected[il] && il < layer_generation.size()) {
            ++layer_generation[il];
        }
    }
    compute_window_max_rows();
    resolve_live_union_rows();   // resize/fallback 收缩+恢复后按当前物理容量重算
    ++window_generation;
    if (prof_on) {
        if (prof.free_ns < 0) {
            // 非原子路径没有单独的 free 窗口时（理论上不会到这里）才兜底。
            prof.free_ns = now_ns() - t_phase;
            prof.freed_bytes = freed_bytes;
        }
        t_phase = now_ns();
    }

    // 3) 只 bind/初始化受影响的层；未受影响的层保留原 binding/manager/cache。
    //    原子路径已在发布前完成绑定/manager（staged_ok），这里只处理非原子路径。
    if (staged_ok) {
        if (prof_on) {
            prof.bind_ns = stage_bind_ns;
            prof.manager_ns = stage_mgr_ns;
            t_phase = now_ns();
        }
        lookahead.window_mode = prefetch_slots > 0;
    } else {
    std::string fail;
    if (!bind_decode_tensors(fail, &affected)) {
        moe_log("decode-cache: partial resize bind failed: %s; dropping to bank-only", fail.c_str());
        if (prof_on) {
            prof.bind_ns = now_ns() - t_phase;
        }
        const int64_t t_rb = prof_on ? now_ns() : 0;
        drop_decode_window_locked();
        init_dsp_slot_tables();
        if (prof_on) {
            prof.rollback_ns = now_ns() - t_rb;
            prof.to_w = 0;
            prof.total_ns = now_ns() - prof.begin_ns;
            log_resize_profile("resize", "bind-failed", prof);
        }
        return false;
    }
    if (prof_on) {
        prof.bind_ns = now_ns() - t_phase;
        t_phase = now_ns();
    }
    lookahead.window_mode = prefetch_slots > 0;
    try {
        init_slot_managers(&affected);
    } catch (const std::exception & e) {
        moe_log("decode-cache: partial resize manager init failed: %s; dropping to bank-only", e.what());
        if (prof_on) {
            prof.manager_ns = now_ns() - t_phase;
        }
        const int64_t t_rb = prof_on ? now_ns() : 0;
        drop_decode_window_locked();
        init_dsp_slot_tables();
        if (prof_on) {
            prof.rollback_ns = now_ns() - t_rb;
            prof.to_w = 0;
            prof.total_ns = now_ns() - prof.begin_ns;
            log_resize_profile("resize", "manager-failed", prof);
        }
        return false;
    }
    if (prof_on) {
        prof.manager_ns = now_ns() - t_phase;
        t_phase = now_ns();
    }
    }
    init_dsp_slot_tables();
    moe_log("decode-cache: window %d (K=%d, rows<=%d) published, %.2f MiB in %d arenas, "
            "rebuilt %d layer(s), generation %llu",
            (int) decode_window, (int) prefetch_slots, (int) window_max_rows,
            window_bytes / 1024.0 / 1024.0, (int) n_arena_groups, (int) n_layers_rebuilt,
            (unsigned long long) window_generation);
    if (prof_on) {
        prof.publish_ns = now_ns() - t_phase;
        prof.to_w = decode_window;
        prof.total_ns = now_ns() - prof.begin_ns;
        log_resize_profile("resize", "published", prof);
    }
    return true;
}



void llama_moe_slot_runtime::impl::recompute_window_bytes() {
    size_t mapped = 0;
    for (const auto & a : window_arenas) {
        if (a) {
            mapped += a->bytes;
        }
    }
    for (const auto & a : fallback_active) {
        if (a) {
            mapped += a->bytes;
        }
    }
    for (const auto & a : fallback_pool) {
        if (a) {
            mapped += a->bytes;
        }
    }
    if (chunk_paging) {
        // ROADMAP §4.3：window_bytes 是"配置全窗字节"（llama_moe_decode_window_bytes /
        // moe-window-resize / check-w80-pressure 依赖它）；paging 的当前映射量单列。
        // 半全局池的 chunk 在 init 就常驻映射，所以恒计入 mapped
        // （v1：free 只 unassign，不 unmap/free；trim 未实现）。
        chunk_paging_mapped_bytes = mapped + chunk_pool_bytes;
        window_bytes = chunk_paging_full_bytes;
        return;
    }
    window_bytes = mapped;
}



llama_moe_slot_runtime::impl::k8_sparse_bind_fn llama_moe_slot_runtime::impl::k8_sparse_bind(ggml_tensor * t) {
    auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
    auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    return reg ? (k8_sparse_bind_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_slab_bind_sparse") : nullptr;
}



void llama_moe_slot_runtime::impl::init_k8_reclaim() {
    if (!env.k8_reclaim) return;
    if (!dynamic_window ||
        decode_window <= 0 || ownership_group != 1 || !fixedva_layers.empty() ||
        matmul_split > 0 || slot_manager_enabled() || !prefetch_unified) {
        throw std::runtime_error("K8 reclaim requires dynamic per-layer ownership and legacy unified slots");
    }
    for (size_t il = 0; il < layers.size(); ++il) {
        if (!k8_split_layers[il]) continue;
        auto & arena = window_arenas[il];
        auto & st = layers[il];
        if (arena) {
            for (const auto & part : arena->parts) {
                if (part_is_multi(part)) {
                    throw std::runtime_error(format("K8 reclaim layer %zu: part is split into multi-buffer leaves; "
                            "single-backing parts required", il));
                }
            }
        }
        if (k8_view_live(il) || !arena || arena->k8_entries.size() != 3 || st.dec_bindings.size() != 3) {
            throw std::runtime_error(format("K8 reclaim layer %zu requires three live split families", il));
        }
        const int32_t per = (int32_t) arena->k8_entries[0].view->ne[2];
        for (const auto & ke : arena->k8_entries) {
            if (ke.peers.size() != (size_t) k8_backings || !k8_sparse_bind(ke.view)) {
                throw std::runtime_error("K8 reclaim requires sparse Hexagon bindings on every family");
            }
        }
        std::vector<ggml_backend_buffer_t> backings((size_t) k8_backings);
        for (size_t g = 0; g < backings.size(); ++g) {
            auto * buf = arena->k8_entries[0].peers[g]->buffer;
            const auto procs = lookup_fixedva_procs(buf);
            if (!buf || !procs.ext_unmap || !procs.ext_prepare ||
                std::find(backings.begin(), backings.begin() + g, buf) != backings.begin() + g) {
                throw std::runtime_error("K8 reclaim requires eight independent DSP backings and explicit unmap");
            }
            backings[g] = buf;
            for (const auto & ke : arena->k8_entries) {
                if (ke.peers[g]->buffer != buf || ke.peers[g]->ne[2] != per) {
                    throw std::runtime_error("K8 reclaim requires one packed backing per group");
                }
            }
        }
        st.k8_group_width = per;
        st.k8_backings = k8_backings;
        k8_reclaim_layers.push_back(il);
        moe_log("K8-RECLAIM init layer=%zu logical=%d group_width=%d", il, st.window_width, per);
    }
    if (k8_reclaim_layers.empty()) {
        throw std::runtime_error("K8 reclaim requires a nonempty split layer selection");
    }
    // 预映射必须排在**全部校验之后**：校验失败时一个 buffer 都还没碰过，
    // 不会留下半映射。默认关闭时这里什么都不做。
    // 解析一次并缓存：restore 路径（B4）读这个成员，避免在压力路径里重复解析
    // env、也避免非法 env 在 restore 中途抛异常。
    premap_watch_enabled = env.k8_premap();
    if (premap_watch_enabled) {
        premap_k8_backings();
    }
}



/// 找到 backing 所属的 part（premap 记账用）。
/// 只按 **part 实例** 记账，不用 buffer 指针的全局集合（见 part::premap_backing）；
/// 这里按指针查找只在"该 backing 仍然存活、尚未被 release/restore 替换"时使用。
moe_window_arena::part * llama_moe_slot_runtime::impl::find_arena_part(ggml_backend_buffer_t buf) {
    if (!buf) return nullptr;
    for (auto & arena : window_arenas) {
        if (!arena) continue;
        for (auto & part : arena->parts) {
            if (part.buf == buf) return &part;
            // multi part 的 k8 peer 指向 leaf，不是 wrapper。
            if (part_is_multi(part)) {
                for (ggml_backend_buffer_t leaf : part_leaf_buffers(part)) {
                    if (leaf == buf) return &part;
                }
            }
        }
    }
    return nullptr;
}



/// 回滚 premap 已尝试的 backing（逆序）。
/// - `ext_unmap` 成功（或 host 本来就未映射）→ state=unmapped：清掉 premap 标记，
///   随后随 arena 正常 free 是安全的；
/// - `ext_unmap` 失败 → DSP unmap 结果不确定 → **保留** premap 标记，让构造 guard
///   的 `free_arenas()` 在 teardown 再尝试一次；仍失败则由
///   `extended_unmap_group(…, quarantine_premap=true)` 摘除（fail closed）。
/// 只回滚**尝试过**的 buffer；未尝试的 backing 仍是干净的未映射状态。
void llama_moe_slot_runtime::impl::k8_premap_rollback(const std::vector<k8_premap_entry> & tried) {
    k8_premap_log("K8-PREMAP rollback begin tried=%zu", tried.size());
    size_t unmapped = 0;
    size_t uncertain = 0;
    for (size_t i = tried.size(); i-- > 0;) {
        const auto & e = tried[i];
        const auto procs = lookup_fixedva_procs(e.buf);
        const bool ok = procs.ext_unmap && procs.ext_unmap(e.buf);
        if (ok) {
            ++unmapped;
            if (auto * p = find_arena_part(e.buf)) p->premap_backing = false;
            k8_premap_log("K8-PREMAP rollback layer=%zu group=%zu state=unmapped", e.layer, e.group);
            continue;
        }
        ++uncertain;
        // 不在这里摘除：teardown 会再试一次 unmap（成功即可安全回收），
        // 仍失败才摘除。避免"一次瞬时失败就把 16 MiB 终生 leak"。
        k8_premap_log("K8-PREMAP rollback layer=%zu group=%zu state=uncertain deferred=teardown",
                e.layer, e.group);
    }
    k8_premap_log("K8-PREMAP rollback done unmapped=%zu uncertain=%zu", unmapped, uncertain);
}



/// LLAMA_MOE_K8_PREMAP=1 的第二遍：host 注册 + DSP HAP map 全部提前到 init。
///
/// 复用 restore 路径验证过的 `procs.ext_prepare(buf)`（与 lazy 路径最终同一个
/// htp_mmap），不改 backend/IDL/skel，也不改 ext_prepare 本身。
/// 失败语义：先回滚已尝试的 backing，再抛异常让 `llama_init_from_model` 在
/// decode 之前干净失败；不静默降级、不做猜测重试。
/// 生命周期：成功的 backing 在各自 part 上留 `premap_backing` 标记，
/// 构造失败与正常析构都由 free_arenas() 的 fail-closed teardown 覆盖
/// （unmap 不确定 → 摘除不 free），见 extended_unmap_group()。
void llama_moe_slot_runtime::impl::premap_k8_backings() {
    // ext_prepare 在 backend session 上做同步 map RPC（in-band 返回 err），不进
    // dspqueue；它要求"此刻没有别人在同一 session 上提交/映射"。
    // 唯一调用点是构造函数里的 init_k8_reclaim()（首次 graph build/submit 之前）：
    // 此时 lookahead/IO worker 尚未启动、graph_epoch==0、dynamic claim 保证同一
    // model 只有一个 live context。
    // **N1 审查边界**：下面这行 if 只是 runtime 自己的计数器，**不是** backend/
    // dspqueue 的同步查询，也不构成"队列已证明空闲"的证据。真正的保证是
    //   (a) ctor 内、首次 submit 前；(b) `moe_claim_dynamic_context()`（per-model
    //   单 live context）；(c) 调用方是**单 CLI session**（一个 model、一个
    //   llama_context、无并发提交者）。
    // 多 context / 多 model / 多线程共享同一 HTP session 时 (a)(c) 不成立；那种
    // 场景必须先加 backend 级同步原语，不能靠这里的断言。
    // 断言保留为防御：未来把调用点挪出 ctor 会立刻失败，而不是在队列非空时映射。
    if (graph_epoch != 0 || n_decode_step != 0 || n_prefill_ubatch != 0 || cur.n_layers != 0) {
        throw std::runtime_error("K8 premap requires ctor-time single-session ownership (init only)");
    }
    const size_t per_layer = (size_t) k8_backings;
    size_t expected_maps = 0;
    uint64_t expected_bytes = 0;
    for (size_t il : k8_reclaim_layers) {
        auto & arena = *window_arenas[il];
        for (size_t g = 0; g < per_layer; ++g) {
            ggml_backend_buffer_t buf = arena.k8_entries[0].peers[g]->buffer;
            if (!buf) {
                throw std::runtime_error(format("K8 premap layer %zu group %zu has no backing", il, g));
            }
            expected_bytes += (uint64_t) ggml_backend_buffer_get_size(buf);
        }
        expected_maps += per_layer;
    }
    // 口径提醒：expected_bytes 是 runtime 的 buffer 账本（ggml_backend_buffer_get_size）；
    // 真正 host/DSP 映射的是 rpcmem 尺寸（含 2 MiB 对齐/guard），逐条见
    // `ggml-hex: extended_prepare fd=… bytes=…`。两者不必逐字节相等。
    // 不再打 `queue=quiescent`：那会把 runtime 计数器说成 backend 队列证据。
    // 这里只声明"计数器口径 + 已验证的 ownership 范围"，不声明 backend 同步。
    k8_premap_log("K8-PREMAP begin layers=%zu per_layer=%zu expected_maps=%zu expected_bytes=%llu "
            "sync=ctor_runtime_counters_only scope=single_cli_session",
            k8_reclaim_layers.size(), per_layer, expected_maps, (unsigned long long) expected_bytes);

    std::vector<k8_premap_entry> tried;
    tried.reserve(expected_maps);
    size_t maps = 0;
    uint64_t bytes = 0;
    bool first_prepare = true;
    for (size_t il : k8_reclaim_layers) {
        auto & arena = *window_arenas[il];
        for (size_t g = 0; g < per_layer; ++g) {
            ggml_backend_buffer_t buf = arena.k8_entries[0].peers[g]->buffer;
            const auto procs = lookup_fixedva_procs(buf);
            if (!procs.ext_prepare) {
                // 第一遍校验已要求该 proc 存在；走到这里说明 backend 代次错配。
                // 本 buffer 没有调用 ext_prepare，所以不需要回滚（仍是干净未映射），
                // 只回滚此前真正尝试过的那些。
                k8_premap_log("K8-PREMAP FAIL layer=%zu group=%zu maps=%zu bytes=%llu reason=no_ext_prepare",
                        il, g, maps, (unsigned long long) bytes);
                k8_premap_rollback(tried);
                throw std::runtime_error("K8 premap requires ggml_backend_extended_prepare_buffer");
            }
            const size_t size = ggml_backend_buffer_get_size(buf);
            // 标记在 ext_prepare 之前置位：一旦开始 prepare，该 backing 的
            // host 注册/DSP 映射状态就"不再确定"，teardown 必须按 premap 规则
            // fail closed；只有 rollback 确认 unmap 成功才清标记。
            auto * part = find_arena_part(buf);
            if (!part) {
                k8_premap_log("K8-PREMAP FAIL layer=%zu group=%zu maps=%zu bytes=%llu reason=no_arena_part",
                        il, g, maps, (unsigned long long) bytes);
                k8_premap_rollback(tried);
                throw std::runtime_error(format(
                        "K8 premap layer %zu group %zu backing has no owning arena part", il, g));
            }
            // premap 的 fail-closed 只支持单 backing：multi part 的 wrapper 是
            // 唯一 owner，teardown 无法只摘除失败的那一个 leaf。
            if (part_is_multi(*part)) {
                k8_premap_log("K8-PREMAP FAIL layer=%zu group=%zu maps=%zu bytes=%llu reason=multi_buffer_backing",
                        il, g, maps, (unsigned long long) bytes);
                k8_premap_rollback(tried);
                throw std::runtime_error(format(
                        "K8 premap layer %zu group %zu backing is split into multi-buffer leaves; "
                        "single backing required", il, g));
            }
            part->premap_backing = true;
            // B3 注入标记：在**第一个 startup ext_prepare 之前**打一次，且只在
            // LLAMA_MOE_TEST_FAIL_K8_MAP 与 backend 同 truthiness 置位时打。
            // 它声明的是"注入环境已武装"，**不**证明这次失败一定来自注入：
            //   - backend 可能在注入分支之前返回 false（!opt_dma64 / host 注册失败），
            //     此时机器上看不到 `extended_prepare` 行，runner 不得据此判 PASS；
            //   - env 未置位时永远不会打这行 → 真实 DSP 失败不会被标成注入。
            // 真正的判据仍是 backend 自己打印的 `extended_prepare … err=0x…`。
            if (first_prepare) {
                first_prepare = false;
                if (llama_moe::env::live_test_fail_k8_map() && !k8_premap_fault_marker_logged) {
                    k8_premap_fault_marker_logged = true;
                    k8_premap_log("K8-PREMAP fault_injection=first_map layer=0 group=0");
                }
            }
            const bool ok = procs.ext_prepare(buf);
            tried.push_back({il, g, buf});
            if (ok) {
                ++maps;
                bytes += (uint64_t) size;
            }
            k8_premap_log("K8-PREMAP layer=%zu group=%zu size=%zu result=%d maps=%zu bytes=%llu",
                    il, g, size, (int) ok, maps, (unsigned long long) bytes);
            if (!ok) {
                // ext_prepare 自己已在紧邻行打印 fd/size/DSP 返回码 err=0x…。
                k8_premap_log("K8-PREMAP FAIL layer=%zu group=%zu maps=%zu bytes=%llu reason=ext_prepare",
                        il, g, maps, (unsigned long long) bytes);
                k8_premap_rollback(tried);
                throw std::runtime_error(format(
                        "K8 premap failed at layer=%zu group=%zu after maps=%zu bytes=%llu",
                        il, g, maps, (unsigned long long) bytes));
            }
        }
    }
    k8_premap_log("K8-PREMAP done maps=%zu bytes=%llu", maps, (unsigned long long) bytes);
}



// The owner has synchronized HTP and drained the writers before calling
// this. All fallible binding changes precede publication to the slot table.
bool llama_moe_slot_runtime::impl::k8_change_peers(moe_window_arena & arena, size_t g,
                            const std::array<ggml_tensor *, 3> & replacement) {
    // Fixed-capacity storage: this runs under memory pressure, so the bind
    // and rollback paths must not allocate (a throw after an earlier family
    // was rebound would leave the arena pointing at a staging backing that
    // the caller then frees).
    static constexpr size_t kMaxBackings = 8;   // moe_k8_backings() range is [2,8]
    auto bind = [&](size_t n, ggml_tensor * t) {
        auto & ke = arena.k8_entries[n];
        const size_t k = ke.peers.size();
        GGML_ASSERT(k <= kMaxBackings);
        std::array<ggml_tensor *, kMaxBackings> peers{};
        std::copy_n(ke.peers.begin(), k, peers.begin());
        peers[g] = t;
        return k8_sparse_bind(ke.view)(ke.view, peers.data(), (int32_t) k);
    };
    for (size_t n = 0; n < replacement.size(); ++n) {
        if (!bind(n, replacement[n])) {
            while (n > 0) {
                --n;
                GGML_ASSERT(bind(n, arena.k8_entries[n].peers[g]));
            }
            return false;
        }
    }
    for (size_t n = 0; n < replacement.size(); ++n) arena.k8_entries[n].peers[g] = replacement[n];
    return true;
}



llama_moe_slot_runtime::impl::k8_retained_snapshot llama_moe_slot_runtime::impl::k8_snapshot(const layer_state & st, const moe_window_arena & arena, size_t skip) const {
    k8_retained_snapshot out;
    if (!env.verify_slab_release) return out;
    for (const auto & ke : arena.k8_entries) {
        auto buft = ggml_backend_buffer_get_type(ke.view->buffer);
        const size_t stride = moe_packed_slot_bytes(buft, ke.view, ke.compact_q3k);
        GGML_ASSERT(stride);
        for (size_t g = 0; g < ke.peers.size(); ++g) {
            if (g == skip || !ke.peers[g]) continue;
            const int per = st.k8_group_width;
            for (int s = 0; s < per; ++s) {
                if (st.slot_to_expert[g * per + s] < 0) continue;
                const auto * data = (const uint8_t *) ke.peers[g]->data + (size_t) s * stride;
                for (size_t b = 0; b < stride; ++b) {
                    out.digest ^= data[b];
                    out.digest *= 1099511628211ull;
                }
                out.bytes += stride;
            }
        }
    }
    return out;
}



void llama_moe_slot_runtime::impl::k8_check_retained(const layer_state & st, const moe_window_arena & arena, size_t skip,
                       k8_retained_snapshot before, const char * action) const {
    if (!before.bytes) return;
    const auto after = k8_snapshot(st, arena, skip);
    const bool equal = before.bytes == after.bytes && before.digest == after.digest;
    moe_log("K8-RETAIN action=%s group=%zu bytes=%zu equal=%d", action, skip, before.bytes, (int) equal);
    GGML_ASSERT(equal);
}



llama_moe_slot_runtime::impl::k8_victim llama_moe_slot_runtime::impl::k8_pick_victim(const layer_state & st) const {
    const int per = st.k8_group_width;
    int live = 0;
    for (int g = 0; g < k8_backings; ++g) live += st.window_slot_backed(g * per);
    const int pins = (int) std::count(st.pinned_experts.begin(), st.pinned_experts.end(), (uint8_t) 1);
    const int pf_reserve = (live_union_active && prefetch_unified) ? 0 : prefetch_slots;
    const int floor = pf_reserve + pins + std::min(n_expert - pins,
            window_max_rows * (int) model.hparams.n_expert_used);
    if ((live - 1) * per < floor) return {};
    int victim = -1;
    uint64_t coldest = UINT64_MAX;
    // P1：跳过**所有** base chunk（rows>1 时不止 chunk 0），它们永不回收。
    const int g_lo = pager ? pager->base_chunks() : 1;
    for (int g = k8_backings - 1; g >= g_lo; --g) {
        if (!st.window_slot_backed(g * per)) continue;
        bool busy = false;
        uint64_t newest = 0;
        for (int s = g * per; s < (g + 1) * per; ++s) {
            const int e = st.slot_to_expert[(size_t) s];
            busy |= e == kSlotPending || (e >= 0 && st.pinned_experts[(size_t) e]);
            if (e >= 0) newest = std::max(newest, st.slot_age[(size_t) s]);
        }
        if (!busy && newest < coldest) { victim = g; coldest = newest; }
    }
    return { victim, live, coldest == 0 ? UINT64_MAX : st.age - std::min(st.age, coldest) };
}



size_t llama_moe_slot_runtime::impl::k8_release_one() {
    const bool timing = env.timing;
    const int64_t t_begin = timing ? now_ns() / 1000 : 0;
    lookahead.drain();
    drain_prefill_workers(true);
    release_pf_delta_pool();
    const int64_t t_drain = timing ? now_ns() / 1000 : 0;
    size_t il = 0;
    k8_victim best;
    for (size_t layer : k8_reclaim_layers) {
        auto & st = layers[layer];
        std::lock_guard<std::mutex> lock(st.mutex);
        const auto candidate = k8_pick_victim(st);
        if (candidate.group >= 0 && (best.group < 0 || candidate.stale > best.stale ||
                (candidate.stale == best.stale && candidate.live > best.live))) {
            best = candidate;
            il = layer;
        }
    }
    if (best.group < 0) return 0;
    const int64_t t_pick = timing ? now_ns() / 1000 : 0;
    auto & st = layers[il];
    auto & arena = *window_arenas[il];
    std::lock_guard<std::mutex> lock(st.mutex);
    const int per = st.k8_group_width;
    const int victim = best.group;
    const size_t g = (size_t) victim;
    std::array<ggml_tensor *, 3> old;
    for (size_t i = 0; i < old.size(); ++i) old[i] = arena.k8_entries[i].peers[g];
    auto p = std::find_if(arena.parts.begin(), arena.parts.end(), [&](const moe_window_arena::part & part) {
        return part.buf == old[0]->buffer;
    });
    GGML_ASSERT(p != arena.parts.end());
    const auto retained = k8_snapshot(st, arena, g);
    const int64_t t_snap = timing ? now_ns() / 1000 : 0;
    if (!k8_change_peers(arena, g, {})) return 0;
    const int64_t t_peers = timing ? now_ns() / 1000 : 0;
    if (!lookup_fixedva_procs(p->buf).ext_unmap(p->buf)) {
        GGML_ASSERT(k8_change_peers(arena, g, old));
        return 0;
    }
    const int64_t t_unmap = timing ? now_ns() / 1000 : 0;
    st.k8_missing |= (uint8_t) (1u << g);
    invalidate_dsp_fastpath_layer(st);
    int evicted = 0;
    for (int s = victim * per; s < (victim + 1) * per; ++s) {
        const int e = st.slot_to_expert[(size_t) s];
        if (e >= 0) {
            st.expert_to_slot[(size_t) e] = kSlotFree;
            st.protected_experts[(size_t) e] = 0;
            ++evicted;
        }
        clear_legacy_pf_fresh(st, s, e >= 0);
        st.slot_to_expert[(size_t) s] = kSlotFree;
        st.slot_age[(size_t) s] = 0;
    }
    prewarm_placed.erase(std::remove_if(prewarm_placed.begin(), prewarm_placed.end(), [&](const prewarm_place & v) {
        return v.layer == (int32_t) il && v.slot / per == victim;
    }), prewarm_placed.end());
    const size_t bytes = ggml_backend_buffer_get_size(p->buf);
    ggml_backend_buffer_free(p->buf);
    ggml_free(p->ctx);
    *p = {};   // 值初始化同时清掉 part::premap_backing（新 backing 不是 premap 实例）
    const int64_t t_free = timing ? now_ns() / 1000 : 0;
    arena.bytes -= bytes;
    recompute_window_bytes();
    k8_check_retained(st, arena, g, retained, "release");
    const int64_t t_retain = timing ? now_ns() / 1000 : 0;
    if (timing) {
        moe_log("K8-TIME release layer=%zu group=%d bytes=%zu total_ms=%lld drain_ms=%lld "
                "pick_ms=%lld snap_ms=%lld peers_ms=%lld unmap_ms=%lld free_ms=%lld retain_ms=%lld",
                il, victim, bytes, (long long) ((t_retain - t_begin) / 1000),
                (long long) ((t_drain - t_begin) / 1000), (long long) ((t_pick - t_drain) / 1000),
                (long long) ((t_snap - t_pick) / 1000), (long long) ((t_peers - t_snap) / 1000),
                (long long) ((t_unmap - t_peers) / 1000), (long long) ((t_free - t_unmap) / 1000),
                (long long) ((t_retain - t_free) / 1000));
    }
    moe_log("K8-RECLAIM release layer=%zu group=%d bytes=%zu evicted=%d live=%d epoch=%llu",
            il, victim, bytes, evicted, best.live - 1, (unsigned long long) window_generation);
    return bytes;
}



size_t llama_moe_slot_runtime::impl::k8_restore_one() {
    if (k8_restore_quarantined) return 0;
    lookahead.drain();
    drain_prefill_workers(true);
    release_pf_delta_pool();
    for (size_t i = 0; i < k8_reclaim_layers.size(); ++i) {
        const size_t index = (k8_restore_cursor + i) % k8_reclaim_layers.size();
        const size_t il = k8_reclaim_layers[index];
        if (!layers[il].k8_missing) continue;
        const size_t bytes = k8_restore_layer(il);
        k8_restore_cursor = (index + 1) % k8_reclaim_layers.size();
        return bytes;
    }
    return 0;
}



size_t llama_moe_slot_runtime::impl::k8_restore_layer(size_t il) {
    const bool timing = env.timing;
    const int64_t t_begin = timing ? now_ns() : 0;
    auto & st = layers[il];
    auto & arena = *window_arenas[il];
    std::lock_guard<std::mutex> lock(st.mutex);
    if (!st.k8_missing) return 0;
    size_t g = 1;
    while (!(st.k8_missing & (1u << g))) ++g;
    auto p = std::find_if(arena.parts.begin(), arena.parts.end(), [](const moe_window_arena::part & part) {
        return !part.ctx && !part.buf;
    });
    GGML_ASSERT(p != arena.parts.end());
    try {
        if (llama_moe::env::live_test_fail_arena(/*is_resize=*/true)) return 0;
        moe_window_arena staging;
        staging.parts.resize(1);
        auto & part = staging.parts[0];
        part.buft = ggml_backend_buffer_get_type(arena.k8_entries[0].view->buffer);
        ggml_init_params params = { 3 * ggml_tensor_overhead(), nullptr, true };
        part.ctx = ggml_init(params);
        if (!part.ctx) return 0;
        std::array<ggml_tensor *, 3> peers;
        for (size_t i = 0; i < peers.size(); ++i) {
            const ggml_tensor * src = arena.k8_entries[i].view;
            peers[i] = ggml_new_tensor_3d(part.ctx, src->type, src->ne[0], src->ne[1], src->ne[2]);
            ggml_set_name(peers[i], src->name);
            if (!moe_mark_compact_if_needed(part.buft, peers[i], arena.k8_entries[i].compact_q3k)) {
                moe_unmark_compact_all(part.buft, part.tensors);
                return 0;
            }
            part.tensors.push_back(peers[i]);
            part.bytes += ggml_nbytes(peers[i]);
        }
        part.buf = ggml_backend_alloc_ctx_tensors_from_buft(part.ctx, part.buft);
        if (!part.buf) {
            moe_unmark_compact_all(part.buft, part.tensors);
            return 0;
        }
        // K8 的 fail-closed 只支持单 backing；restore 若被 MBUF 拆成
        // multi buffer，直接放弃这次 restore 并 free 掉 staging wrapper，
        // 不把它发布进 arena（保持单 backing 不变量）。
        if (part_is_multi(part)) {
            moe_log("K8-RECLAIM restore layer=%zu group=%zu refused: split into multi-buffer leaves", il, g);
            ggml_backend_buffer_free(part.buf);
            part.buf = nullptr;
            return 0;
        }
        ggml_backend_buffer_set_usage(part.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        const size_t bytes = ggml_backend_buffer_get_size(part.buf);
        const int64_t t_alloc = timing ? now_ns() : 0;
        const auto retained = k8_snapshot(st, arena, g);
        if (!k8_change_peers(arena, g, peers)) return 0;
        const int64_t t_peers = timing ? now_ns() : 0;
        const auto procs = lookup_fixedva_procs(part.buf);
        const bool prep_ok = procs.ext_prepare(part.buf);
        const int64_t t_prep = timing ? now_ns() : 0;
        if (!prep_ok) {
            GGML_ASSERT(k8_change_peers(arena, g, {}));
            if (!procs.ext_unmap(part.buf)) {
                // The RPC result is ambiguous: do not free a potentially
                // mapped buffer or keep allocating more failed candidates.
                // 本 part 是 staging 局部对象（不在 window_arenas 里），置空即
                // 进程级泄漏；teardown 不会碰它，所以这里不需要 premap 标记。
                k8_restore_quarantined = true;
                part.buf = nullptr;
                moe_log("K8-RECLAIM quarantine layer=%zu group=%zu after failed map cleanup", il, g);
            }
            k8_check_retained(st, arena, g, retained, "restore-rollback");
            moe_log("K8-RECLAIM restore rollback layer=%zu group=%zu bytes=%zu", il, g, bytes);
            return 0;
        }
        // B4：ext_prepare 成功的 restore backing 与 premap backing **同一条**
        // per-instance fail-closed 规则：标记随 move 进入 arena part，teardown
        // unmap 不确定时摘除而不 free。只在 premap=1 时置位；premap=0 时保持
        // V2 之前的行为（默认路径零变化）。
        // 失败分支仍走上面的既有逻辑（确认 unmap 后由 staging 析构 free；不确定则
        // part.buf=nullptr 泄漏），本标记不改变那里的语义。
        part.premap_backing = premap_watch_enabled;
        *p = std::move(part);
        part.buf = nullptr;
        part.ctx = nullptr;
        arena.bytes += bytes;
        st.k8_missing &= (uint8_t) ~(1u << g);
        recompute_window_bytes();
        k8_check_retained(st, arena, g, retained, "restore");
        if (timing) {
            moe_log("K8-TIME restore layer=%zu group=%zu bytes=%zu total_us=%lld alloc_us=%lld peers_us=%lld prep_us=%lld retain_us=%lld",
                    il, g, bytes, (long long) ((now_ns() - t_begin) / 1000),
                    (long long) ((t_alloc - t_begin) / 1000),
                    (long long) ((t_peers - t_alloc) / 1000),
                    (long long) ((t_prep - t_peers) / 1000),
                    (long long) ((now_ns() - t_prep) / 1000));
        }
        moe_log("K8-RECLAIM restore layer=%zu group=%zu bytes=%zu epoch=%llu",
                il, g, bytes, (unsigned long long) window_generation);
        return bytes;
    } catch (const std::exception & e) {
        moe_log("K8-RECLAIM restore failed: %s", e.what());
        return 0;
    }
}



/// Uniform convenience wrapper.
bool llama_moe_slot_runtime::impl::resize_decode_window(int32_t new_width) {
    std::vector<int32_t> widths(layers.size(), new_width);
    return resize_decode_window_layers(widths);
}

