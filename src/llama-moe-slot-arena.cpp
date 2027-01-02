// MoE slot runtime: decode window arena lifecycle, decode tensor binding,
// fixed-VA reservations, and arena build/free.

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
    p.ext_unmap   = (extended_unmap_fn)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_extended_unmap_buffer");
    p.ext_prepare = (fixedva_premap_fn)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_extended_prepare_buffer");
    p.buffer_sync = (buffer_sync_fn)       ggml_backend_reg_get_proc_address(reg, "ggml_backend_buffer_sync");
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



void llama_moe_slot_runtime::impl::staged_layer::prepare(size_t capacity, size_t experts) {
    staged_slots.assign(capacity, kSlotFree);
    staged_age.assign(capacity, 0);
    requests.resize(experts);
}



void llama_moe_slot_runtime::impl::staged_layer::publish(layer_state & state) noexcept {
    state.dec_bindings    = std::move(bindings);
    state.dec_bind_fams   = std::move(bind_fams);
    state.dec_pack_order  = std::move(pack_order);
    state.dec_pack_ok     = pack_ok;
    state.dec_pack_base   = pack_base;
    state.dec_pack_stride = pack_stride;
    state.dec_pack_path   = std::move(pack_path);
    state.slot_to_expert  = std::move(staged_slots);
    state.slot_age        = std::move(staged_age);
    state.requests        = std::move(requests);
    if (manager) {
        state.manager = std::move(manager);
    }
    state.slab_released = false;
}



llama_moe_slot_runtime::impl::staged_layers llama_moe_slot_runtime::impl::stage_window_layers(
        const arena_set & arenas, const std::vector<int32_t> & widths,
        int32_t prefetch, resize_phase_acc * profile) {
    if (llama_moe::env::live_test_fail_bind()) {
        throw std::runtime_error("LLAMA_MOE_TEST_FAIL_BIND injected failure");
    }
    const int64_t t_bind = profile ? now_ns() : 0;
    staged_layers staged;
    for (const auto & kv : arenas) {
        const int32_t g = kv.first;
        const auto & arena = kv.second;
        if (!arena) continue;
        for (size_t il = group_begin(g); il < group_end(g); ++il) {
            if (layers[il].enabled && widths[il] > 0) {
                staged.try_emplace(il);
            }
        }
        for (const auto & e : arena->entries) {
            if (e.fam < 0 || e.fam >= 4 || !e.t) {
                throw std::runtime_error("invalid staged decode entry");
            }
            auto & slot_view = llama_moe_detail::expert_view(staged.at(e.il).views, e.fam);
            if (slot_view) {
                throw std::runtime_error("duplicate decode family");
            }
            slot_view = e.t;
        }
    }
    static const char * fam_names[4] = { "gate_up", "gate", "up", "down" };
    for (auto & kv : staged) {
        const size_t il = kv.first;
        auto & sc = kv.second;
        auto & state = layers[il];
        k8_bind_active = false;
        for (auto & a : window_arenas) {
            if (a) {
                for (auto & ke : a->k8_entries) {
                    if (ke.il == il) k8_bind_active = true;
                }
            }
        }
        struct k8_guard { bool & f; ~k8_guard() { f = false; } } k8g{k8_bind_active};
        for (int k = 0; k < 4; ++k) {
            ggml_tensor * tensor = llama_moe_detail::expert_view(sc.views, k);
            if (!tensor) continue;
            if (k8_bind_active) {
                if (k == 0 && !k8_view_live(il)) continue;
                auto * vp = k8_peers_live(il, k);
                if (!vp || vp->size() != (size_t) k8_backings) continue;
            }
            try {
                bind(state, tensor, widths[il], &sc.bindings);
                sc.bind_fams.push_back(k);
            } catch (const std::exception & e) {
                if (profile) profile->bind_ns = now_ns() - t_bind;
                throw std::runtime_error(format("layer %zu family %s: name=%s ne2=%lld nbytes=%zu win=%d :: %s",
                        il, fam_names[k], ggml_get_name(tensor),
                        (long long) tensor->ne[2], ggml_nbytes(tensor),
                        (int) widths[il], e.what()));
            }
        }
        if (sc.bindings.empty()) {
            if (profile) profile->bind_ns = now_ns() - t_bind;
            throw std::runtime_error(format("layer %zu has no decode tensors", il));
        }
        finalize_pack(sc.bindings, sc.pack_order, sc.pack_ok, sc.pack_base, sc.pack_stride, sc.pack_path);
        sc.prepare((size_t) std::max(n_slots, widths[il]), (size_t) n_expert);
    }
    const int64_t t_mgr = profile ? now_ns() : 0;
    if (profile) profile->bind_ns = t_mgr - t_bind;
    if (slot_manager_enabled() && decode_window > 0 && matmul_split == 0) {
        const int32_t rows_new = compute_window_max_rows_for(widths, prefetch);
        std::string why;
        for (auto & kv : staged) {
            const size_t il = kv.first;
            auto m = make_slot_manager(il, widths[il], prefetch, rows_new, why);
            if (!m) {
                if (profile) profile->manager_ns = now_ns() - t_mgr;
                throw std::runtime_error(why);
            }
            kv.second.manager = std::move(m);
        }
    }
    if (profile) profile->manager_ns = now_ns() - t_mgr;
    return staged;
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
        // Permanent pins never evict and must always be subtracted from the usable
        // row budget so releasing a narrower layer cannot raise window_max_rows past
        // what a pinned layer can safely accommodate.
        const int32_t pins = (int32_t) std::count(
                layers[il].pinned_experts.begin(), layers[il].pinned_experts.end(), (uint8_t) 1);
        int32_t usable = (live_union_active && prefetch_unified)
                ? std::max<int32_t>(0, widths[il] - pins)
                : std::max<int32_t>(0, widths[il] - prefetch - pins);
        if (chunk_paging && chunk_paging_base_chunks > 0 && chunk_slots > 0) {
            const int32_t backed = chunk_paging_base_chunks * chunk_slots;
            const int32_t backed_usable = (live_union_active && prefetch_unified)
                    ? std::max<int32_t>(0, backed - pins)
                    : std::max<int32_t>(0, backed - prefetch - pins);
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
    bool has_hex_32bit_vmem = false;
    if (!env.ownership_group_present) {
        for (size_t il = 0; il < n; ++il) {
            ggml_backend_dev_t dev = model.dev_layer((int) il);
            if (!dev) continue;
            if (ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev)) {
                using has_dma64_fn = bool (*)(ggml_backend_reg_t);
                auto has_dma64 = (has_dma64_fn) ggml_backend_reg_get_proc_address(
                        reg, "ggml_backend_hexagon_has_dma64");
                if (has_dma64 && !has_dma64(reg)) {
                    has_hex_32bit_vmem = true;
                    break;
                }
            }
        }
    }
    return llama_moe::config::resolve_default_ownership_group(
        env.ownership_group_present, env.ownership_group, (int32_t) n, has_hex_32bit_vmem);
}



int32_t llama_moe_slot_runtime::impl::layer_to_group(size_t il) const {
    return llama_moe::config::layer_to_arena_group(
            il, model.layers.size(), ownership_group, arena_group_ranges);
}


size_t llama_moe_slot_runtime::impl::group_begin(int32_t g) const {
    if (g < 0) {
        return model.layers.size();
    }
    if (!arena_group_ranges.empty()) {
        return (size_t) g < arena_group_ranges.size()
            ? arena_group_ranges[(size_t) g].first
            : model.layers.size();
    }
    return std::min(model.layers.size(), (size_t) g * (size_t) std::max<int32_t>(1, ownership_group));
}


size_t llama_moe_slot_runtime::impl::group_end(int32_t g) const {
    if (g < 0) {
        return model.layers.size();
    }
    if (!arena_group_ranges.empty()) {
        return (size_t) g < arena_group_ranges.size()
            ? arena_group_ranges[(size_t) g].second
            : model.layers.size();
    }
    return std::min(model.layers.size(), group_begin(g) + (size_t) std::max<int32_t>(1, ownership_group));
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



void llama_moe_slot_runtime::impl::plan_arena_groups() {
    arena_group_ranges.clear();
    if (env.ownership_max_mib > 0 && !chunk_paging && fixedva_layers.empty() &&
        !env.k8_view && !env.k8_reclaim && !has_k8_split() && !model.layers.empty()) {
        // Greedy size-capped uniform-slab grouping: pack contiguous layers up to
        // ownership_max_mib (capped by ownership_group if explicitly > 0) so every
        // 32-bit VMEM arena stays below HTP_VMEM_HUGE_BYTES with zero fragmentation.
        const size_t max_bytes = (size_t) env.ownership_max_mib * 1024ULL * 1024ULL;
        const size_t max_layers = (env.ownership_group_present && env.ownership_group > 0)
                                      ? (size_t) env.ownership_group
                                      : model.layers.size();
        std::vector<size_t> layer_bytes(model.layers.size(), 0u);
        for (size_t il = 0; il < model.layers.size(); ++il) {
            const int32_t w = (il < layer_width.size()) ? layer_width[il] : 0;
            layer_bytes[il] = (il < layers.size() && layers[il].enabled && w > 0)
                                  ? ((size_t) w * layer_window_bytes_per_slot(il))
                                  : 0u;
        }
        arena_group_ranges = llama_moe::config::build_arena_group_ranges(layer_bytes, max_bytes, max_layers);
        n_arena_groups = (int32_t) arena_group_ranges.size();
    } else {
        const size_t grp = (size_t) std::max<int32_t>(1, ownership_group);
        n_arena_groups = (int32_t) ((model.layers.size() + grp - 1) / grp);
    }
}



/// 按当前 layer_width 建全部组 arena；失败时清空并抛出（init 的 bank-only 回退
/// 由调用方处理）。调用前 ownership_group 已确定。
void llama_moe_slot_runtime::impl::build_arenas() {
    window_arenas.clear();
    layer_arena.assign(model.layers.size(), -1);
    window_bytes = 0;
    plan_arena_groups();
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
