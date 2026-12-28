// Hexagon backend extension procs (get_proc_address) and multi-HTP collective comm.

#include "ggml-hexagon-internal.h"
#include "htp/htp-slab-table.h"

#include <cstring>
#include <vector>

// ** communication context for tensor-split allreduce

static void * ggml_backend_hexagon_comm_init(ggml_backend_t * backends, size_t n_backends) {
    if (!backends || n_backends < 2 || n_backends > 4) {
        return nullptr;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (!ggml_backend_is_hexagon(backends[i])) {
            return nullptr;
        }
    }

    for (size_t i = 0; i < n_backends; i++) {
        auto sess_i = static_cast<ggml_hexagon_session *>(backends[i]->context);
        for (size_t j = i + 1; j < n_backends; j++) {
            auto sess_j = static_cast<ggml_hexagon_session *>(backends[j]->context);
            if (sess_i->phys_idx == sess_j->phys_idx) {
                return nullptr;
            }
        }
    }

    try {
        std::unique_ptr<ggml_backend_hexagon_comm_context> ctx(new ggml_backend_hexagon_comm_context());
        ctx->backends.assign(backends, backends + n_backends);
        ctx->n_backends = n_backends;

        size_t allocated_fences = 0;
        try {
            for (size_t i = 0; i < n_backends; i++) {
                auto sess_i = static_cast<ggml_hexagon_session *>(backends[i]->context);
                ctx->fence_slots[i]   = (volatile uint32_t *) sess_i->alloc_fence(1);
                allocated_fences      = i + 1;
                ctx->fence_tensors[i] = sess_i->make_fence_tensor(ctx->fence_slots[i]);
            }
        } catch (...) {
            for (size_t i = 0; i < allocated_fences; i++) {
                auto sess_i = static_cast<ggml_hexagon_session *>(backends[i]->context);
                sess_i->free_fence((void *) ctx->fence_slots[i], 1);
            }
            throw;
        }

        return ctx.release();
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: comm_init failed: %s\n", exc.what());
        return nullptr;
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: comm_init failed: unknown exception\n");
        return nullptr;
    }
}

static void ggml_backend_hexagon_comm_free(void * comm_ctx_v) {
    if (!comm_ctx_v) return;
    auto * ctx = static_cast<ggml_backend_hexagon_comm_context *>(comm_ctx_v);
    for (size_t i = 0; i < ctx->n_backends; i++) {
        auto sess_i = static_cast<ggml_hexagon_session *>(ctx->backends[i]->context);
        sess_i->free_fence((void *) ctx->fence_slots[i], 1);
    }
    delete ctx;
}

static bool ggml_backend_hexagon_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (opt_ar_select == 0 || !comm_ctx_v) return false;
    auto * comm_ctx = static_cast<ggml_backend_hexagon_comm_context *>(comm_ctx_v);
    const size_t n_backends = comm_ctx->n_backends;

    if (n_backends < 2 || n_backends > 4) return false;

    for (size_t i = 0; i < n_backends; i++) {
        auto sess_i = static_cast<ggml_hexagon_session *>(comm_ctx->backends[i]->context);
        for (size_t j = i + 1; j < n_backends; j++) {
            auto sess_j = static_cast<ggml_hexagon_session *>(comm_ctx->backends[j]->context);
            if (sess_i->phys_idx == sess_j->phys_idx) {
                return false;
            }
        }
    }

    for (size_t i = 0; i < n_backends; i++) {
        if (!tensors[i] || !tensors[i]->buffer || !ggml_backend_buffer_is_hexagon(tensors[i]->buffer)) {
            return false;
        }
        if (tensors[i]->type != tensors[0]->type) {
            return false;
        }
        if (!ggml_is_contiguous(tensors[i])) {
            return false;
        }
        if (ggml_nelements(tensors[i]) != ggml_nelements(tensors[0])) {
            return false;
        }
    }

    if (tensors[0]->type != GGML_TYPE_F16 && tensors[0]->type != GGML_TYPE_F32) {
        return false;
    }

    for (size_t r = 0; r < n_backends; r++) {
        auto sess = static_cast<ggml_hexagon_session *>(comm_ctx->backends[r]->context);
        if (!htp_kparams_check<htp_kparams_solve_allreduce>(sess, tensors[r], (uint32_t) r, (uint32_t) n_backends, false, false, false)) {
            return false;
        }
    }

    uint32_t max_seq = static_cast<ggml_hexagon_session *>(comm_ctx->backends[0]->context)->fence_seq;
    for (size_t i = 1; i < n_backends; i++) {
        auto sess_i = static_cast<ggml_hexagon_session *>(comm_ctx->backends[i]->context);
        if ((int32_t)(sess_i->fence_seq - max_seq) > 0) {
            max_seq = sess_i->fence_seq;
        }
    }
    if (++max_seq == 0) max_seq = 1;
    uint32_t fence_seq_entry = max_seq;
    if (++max_seq == 0) max_seq = 1;
    uint32_t fence_seq_exit  = max_seq;

    for (size_t i = 0; i < n_backends; i++) {
        auto sess_i = static_cast<ggml_hexagon_session *>(comm_ctx->backends[i]->context);
        sess_i->fence_seq = max_seq;
    }

    try {
        std::vector<const ggml_tensor *> data_tensors(n_backends);
        std::vector<const ggml_tensor *> sync_tensors(n_backends);
        for (size_t i = 0; i < n_backends; i++) {
            data_tensors[i] = tensors[i];
            sync_tensors[i] = &comm_ctx->fence_tensors[i];
        }

        for (size_t r = 0; r < n_backends; r++) {
            auto sess = static_cast<ggml_hexagon_session *>(comm_ctx->backends[r]->context);
            if (sess->has_error()) {
                return false;
            }
            sess->enqueue_allreduce(tensors[r], data_tensors, sync_tensors, (uint32_t) r, (uint32_t) n_backends, fence_seq_entry, fence_seq_exit);
            if (sess->has_error()) {
                return false;
            }
            for (size_t j = 0; j < n_backends; j++) {
                if (r != j) {
                    sess->add_peer(static_cast<ggml_hexagon_session *>(comm_ctx->backends[j]->context));
                }
            }
        }

        return true;
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: comm_allreduce_tensor exception: %s\n", exc.what());
        for (size_t r = 0; r < n_backends; r++) {
            auto sess = static_cast<ggml_hexagon_session *>(comm_ctx->backends[r]->context);
            sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
        }
        return false;
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: comm_allreduce_tensor unknown exception\n");
        for (size_t r = 0; r < n_backends; r++) {
            auto sess = static_cast<ggml_hexagon_session *>(comm_ctx->backends[r]->context);
            sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
        }
        return false;
    }
}

static ggml_backend_buffer_type_t ggml_backend_hexagon_split_buffer_type(int main_device, const float * tensor_split) {
    GGML_UNUSED(tensor_split);
    auto reg = ggml_backend_hexagon_reg();
    if (!reg) return nullptr;
    auto dev = ggml_backend_reg_dev_get(reg, main_device);
    if (!dev) {
        dev = ggml_backend_reg_dev_get(reg, 0);
    }
    if (!dev) return nullptr;
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    return &dev_ctx->buffer_type;
}

static ggml_backend_buffer_type_t ggml_backend_hexagon_buffer_type_alloc_only(size_t device) {
    auto reg = ggml_backend_hexagon_reg();
    if (!reg || device >= ggml_backend_reg_dev_count(reg)) return nullptr;
    auto dev = ggml_backend_reg_dev_get(reg, device);
    if (!dev) return nullptr;
    auto ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    return &ctx->alloc_only_buffer_type;
}

// Offline conversion uses the exact same layout as live expert upload.
static size_t ggml_backend_hexagon_pack_moe_expert(void * dst, const void * src, int type, int64_t ne0, int64_t ne1) {
    if (ne0 <= 0 || ne1 <= 0 || !htp_is_tiled_weight_type((ggml_type) type) ||
            ne0 % ggml_blck_size((ggml_type) type) != 0) return 0;
    const int64_t tile_k = ggml_is_quantized((ggml_type) type) ? (int64_t) htp_tensor_get_tile_k(type) : 32;
    if (ggml_is_quantized((ggml_type) type) && (ne0 % tile_k != 0)) return 0;
    const int64_t ne0_pad = hex_round_up(ne0, tile_k);
    const int64_t ne1_pad = hex_round_up(ne1, 32);
    const size_t bytes = htp_tiled_row_size((ggml_type) type, ne0_pad) * ne1_pad;
    if (dst && src) {
        ggml_tensor tensor = {};
        tensor.type = (ggml_type) type;
        tensor.ne[0] = ne0; tensor.ne[1] = ne1; tensor.ne[2] = tensor.ne[3] = 1;
        tensor.nb[0] = ggml_type_size(tensor.type);
        tensor.nb[1] = ggml_row_size(tensor.type, ne0);
        tensor.nb[2] = tensor.nb[3] = tensor.nb[1] * (size_t) ne1;
        tensor.data = dst;
        htp_repack_tensor_tiled(&tensor, src, tensor.nb[2]);
    }
    return bytes;
}

static size_t ggml_backend_hexagon_pack_moe_expert_compact(void * dst, const void * src, int type, int64_t ne0, int64_t ne1) {
    if (type != GGML_TYPE_Q3_K) {
        return ggml_backend_hexagon_pack_moe_expert(dst, src, type, ne0, ne1);
    }
    if (ne0 <= 0 || ne0 > UINT32_MAX || ne0 % ggml_blck_size(GGML_TYPE_Q3_K) != 0 ||
            ne1 <= 0 || ne1 > UINT32_MAX - 31 || ((dst == nullptr) != (src == nullptr))) {
        return 0;
    }
    const size_t slab_size = htp_q3k_compact_slab_size((uint32_t) ne0);
    const uint64_t slab_count = ((uint64_t) ne1 + 31) / 32;
    if (!slab_size || slab_count > SIZE_MAX / slab_size) {
        return 0;
    }
    if (dst) {
        htp_repack_q3k_compact(dst, src, ne0, ne1);
    }
    return slab_count * slab_size;
}

static bool ggml_backend_hexagon_mark_moe_expert_compact(ggml_backend_buffer_type_t buft, ggml_tensor * tensor) {
    if (!buft || buft->iface.get_alloc_size != ggml_backend_hexagon_buffer_type_get_alloc_size ||
            !tensor || tensor->type != GGML_TYPE_Q3_K || tensor->buffer || tensor->view_src ||
            tensor->ne[2] <= 0 || tensor->ne[3] != 1 || !ggml_is_contiguous(tensor)) {
        return false;
    }
    auto * bt_ctx = static_cast<ggml_backend_hexagon_buffer_type_context *>(buft->context);
    if (!bt_ctx) {
        return false;
    }
    const bool is_alloc_only = buft == &bt_ctx->dev_ctx->alloc_only_buffer_type;
    const bool is_resident   = buft == &bt_ctx->dev_ctx->buffer_type;
    if (!is_alloc_only && !is_resident) {
        return false;
    }
    if (is_resident) {
        // Resident single-file MoE Q3_K tensors rely on lazy runtime repack and
        // pipelined HMX MUL_MAT_ID admission (ne0 <= ROUTED_MAX_K, ne1 % 32 == 0).
        if (opt_rt_repack == 0 || opt_mm_select < 1 ||
                !ggml_hexagon_cfg_resolve_moe_hmx_pipeline(opt_moe_hmx_pipeline) ||
                tensor->ne[0] > (int64_t) HTP_MM_HMX_ROUTED_MAX_K || tensor->ne[1] % 32 != 0) {
            return false;
        }
    }
    const size_t slot_size = ggml_backend_hexagon_pack_moe_expert_compact(
        nullptr, nullptr, tensor->type, tensor->ne[0], tensor->ne[1]);
    if (!slot_size || (uint64_t) tensor->ne[2] > UINT32_MAX / slot_size) {
        return false;
    }
    try {
        auto sess = bt_ctx->dev_ctx->acquire_session_borrow();
        if (!sess->supports_compact_q3k() ||
                std::any_of(sess->mdev.sessions.begin(), sess->mdev.sessions.end(),
                        [](const auto & peer) { return !peer->supports_compact_q3k(); })) {
            if (is_alloc_only) {
                GGML_LOG_ERROR("ggml-hex: compact Q3_K requires a compatible DSP skeleton\n");
            }
            return false;
        }
        ggml_hexagon_tensor_mark_pending_compact(tensor);
        return true;
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s mark_moe_expert_compact failed: %s\n",
                       bt_ctx->dev_ctx->c_name(), exc.what());
        return false;
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: %s mark_moe_expert_compact failed: unknown exception\n",
                       bt_ctx->dev_ctx->c_name());
        return false;
    }
}

static void ggml_backend_hexagon_unmark_moe_expert_compact(ggml_backend_buffer_type_t buft, ggml_tensor * tensor) {
    GGML_UNUSED(buft);
    if (!tensor || !ggml_hexagon_tensor_is_pending_compact(tensor)) {
        return;
    }
    ggml_hexagon_tensor_forget_pending_compact(tensor);
    tensor->extra = nullptr;
}

static size_t ggml_backend_hexagon_moe_expert_slot_size(const ggml_tensor * tensor) {
    if (!tensor || !tensor->buffer || !ggml_backend_buffer_is_hexagon(tensor->buffer) ||
            tensor->ne[2] <= 0 || tensor->ne[3] != 1 || !htp_is_tiled_weight_type(tensor->type)) {
        return 0;
    }
    auto * buft = tensor->buffer->buft;
    auto * bt_ctx = static_cast<ggml_backend_hexagon_buffer_type_context *>(buft->context);
    return buft == &bt_ctx->dev_ctx->alloc_only_buffer_type ? ggml_hexagon_expert_slot_size(tensor) : 0;
}

static bool ggml_backend_hexagon_upload_moe_expert(ggml_tensor * tensor, int32_t slot, const void * data, size_t size) {
    const size_t stride = ggml_backend_hexagon_moe_expert_slot_size(tensor);
    if (!stride || slot < 0 || slot >= tensor->ne[2] || size != (size_t) tensor->nb[2]) {
        return false;
    }
    ggml_tensor slice = *tensor;
    slice.ne[2] = slice.ne[3] = 1;
    slice.data = (uint8_t *) tensor->data + (size_t) slot * stride;
    ggml_hexagon_tensor_set_flags(&slice, HTP_TENSOR_TILED | HTP_TENSOR_WEIGHT);
    if (ggml_hexagon_tensor_is_q3k_compact(tensor)) {
        htp_repack_q3k_compact(slice.data, data, slice.ne[0], slice.ne[1]);
    } else {
        htp_repack_tensor_tiled(&slice, data, size);
    }
    // flags live in `tensor->extra` (an integer now), so mirror them onto the
    // real tensor: a slice copy would not update it and graph repacking would
    // otherwise re-tile already-tiled bytes.
    ggml_hexagon_tensor_set_flags(tensor, HTP_TENSOR_TILED | HTP_TENSOR_WEIGHT);
    return true;
}

// Arch accessor for the Android app: it decides between the full and the
// reduced (low-vmem) MoE layout from the DSP version, so it must be queryable
// without opening a session. Kept as a get_proc_address export because the
// backend is loaded as a shared library.
static int ggml_backend_hexagon_get_arch(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return opt_arch;
}

static bool ggml_backend_hexagon_get_hwinfo(ggml_backend_t backend,
                                            uint32_t * n_hvx,
                                            uint32_t * n_hmx,
                                            uint64_t * vtcm_bytes,
                                            uint32_t * capabilities_mask) {
    if (!ggml_backend_is_hexagon(backend) || !backend->device ||
        !n_hvx || !n_hmx || !vtcm_bytes || !capabilities_mask) {
        return false;
    }
    auto * dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(backend->device->context);
    if (!dev_ctx || !dev_ctx->sess) {
        return false;
    }
    const auto * session = dev_ctx->sess.get();
    if (!ggml_hexagon_session_handshake_ready(
            session->virt_idx,
            session->valid_session,
            session->valid_handle,
            session->valid_queue,
            session->valid_iface) ||
        session->is_dsp_fatal()) {
        return false;
    }
    *n_hvx = session->n_hvx;
    *n_hmx = session->n_hmx;
    *vtcm_bytes = session->vtcm_size;
    *capabilities_mask = session->query_capabilities();
    return true;
}

// Extended buffer preparation is registered on all architectures, but requires
// DMA64. Report the resolved setting, including any runtime opt-out.
static bool ggml_backend_hexagon_has_dma64(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return opt_dma64;
}

// Qwen4 diagnostic: report the GDN select value cached by ggml_hexagon_init().
// The Android app uses this to prove that debug.mobiinfer.q4_gdn_select was
// exported before backend registration.
static int ggml_backend_hexagon_gdn_select(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return opt_gdn_select;
}

// ---- Elastic-window & chunk-paging backend procs ----

#if defined(GGML_HEXAGON_ENABLE_TEST_PROCS)
static bool ggml_backend_hexagon_slab_bind(ggml_tensor * w0, ggml_tensor * w1, int32_t n_local0) {
    if (!w0 || !w1 || w0 == w1) return false;
    if (!w0->buffer || !ggml_backend_buffer_is_hexagon(w0->buffer)) return false;
    if (!w1->buffer || !ggml_backend_buffer_is_hexagon(w1->buffer)) return false;
    if (w0->ne[3] != 1 || w1->ne[3] != 1) return false;
    if (w0->type != w1->type || w0->ne[0] != w1->ne[0] || w0->ne[1] != w1->ne[1]) return false;
    if (ggml_hexagon_tensor_is_q3k_compact(w0) != ggml_hexagon_tensor_is_q3k_compact(w1)) return false;
    if (n_local0 < 0 || n_local0 > w0->ne[2]) return false;
    const int64_t n_slots = (int64_t) n_local0 + w1->ne[2];
    if (n_slots <= 0 || n_slots > HTP_SLAB_TABLE_MAX) return false;

    {
        std::lock_guard<std::mutex> lock(g_hexagon_slab_meta_mutex);
        auto & meta = g_hexagon_slab_meta[w0];
        meta.peer            = w1;
        meta.n_local0        = (uint32_t) n_local0;
        meta.n_slots         = (uint32_t) n_slots;
        meta.group.clear();
        meta.chunk_routes    = nullptr;
        meta.registry_id     = 0;
        meta.registry_family = 0;
        meta.registry_slots  = 0;
        meta.bind_buffer     = w0->buffer;
        meta.member_buffers  = { w0->buffer, w1->buffer };
    }
    g_hexagon_slab_binding_gen.fetch_add(1, std::memory_order_release);

    HEX_VERBOSE("ggml-hex: slab-bind %s (%lld slots, local0 %d) + %s (%lld slots) => %lld logical slots\n",
                w0->name, (long long) w0->ne[2], (int) n_local0, w1->name, (long long) w1->ne[2],
                (long long) n_slots);
    return true;
}

static bool ggml_backend_hexagon_slab_unbind(ggml_tensor * w0) {
    if (!w0) return false;
    ggml_hexagon_slab_meta meta;
    if (!ggml_hexagon_slab_meta_get(w0, &meta) || !meta.peer) return false;
    {
        std::lock_guard<std::mutex> lock(g_hexagon_slab_meta_mutex);
        g_hexagon_slab_meta.erase(w0);
    }
    g_hexagon_slab_binding_gen.fetch_add(1, std::memory_order_release);
    HEX_VERBOSE("ggml-hex: slab-unbind %s\n", w0->name);
    return true;
}

struct ggml_hexagon_slab_table_stats {
    uint32_t n_slots;
    uint32_t n_local0;
    uint32_t valid_now;
    uint32_t max_slots;
    uint32_t n_weights;
    uint32_t n_local0_1;
    uint32_t reserved;
    uint32_t reserved2;
    uint64_t base0;
    uint64_t base1;
    uint64_t base0_1;
    uint64_t base1_1;
    uint64_t publishes;
    uint64_t releases;
};

static bool ggml_backend_hexagon_slab_stats(ggml_backend_t backend, struct ggml_hexagon_slab_table_stats * stats) {
    if (!backend || !stats) return false;
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    if (!sess || !sess->valid_handle) return false;

    htp_iface_slab_table_stats st{};
    if (htp_iface_slab_table(sess->handle, &st) != AEE_SUCCESS) return false;
    stats->n_slots    = st.n_slots;
    stats->n_local0   = st.n_local0;
    stats->valid_now  = st.valid_now;
    stats->max_slots  = st.max_slots;
    stats->n_weights  = st.n_weights;
    stats->n_local0_1 = st.n_local0_1;
    stats->reserved   = 0;
    stats->reserved2  = 0;
    stats->base0      = st.base0;
    stats->base1      = st.base1;
    stats->base0_1    = st.base0_1;
    stats->base1_1    = st.base1_1;
    stats->publishes  = st.publishes;
    stats->releases   = st.releases;
    return true;
}
#endif // defined(GGML_HEXAGON_ENABLE_TEST_PROCS)

static bool ggml_backend_hexagon_tiled_layout(ggml_tensor * t, uint64_t * row, uint64_t * slot) {
    if (!t || !row || !slot) return false;
    const bool compact = ggml_hexagon_tensor_is_q3k_compact(t);
    const int64_t ne1  = hex_round_up(t->ne[1], 32);
    const size_t  r    = ggml_hexagon_tiled_row_size(t->type, t->ne[0], compact);
    if (!r) return false;
    *row  = (uint64_t) r;
    *slot = (uint64_t) r * (uint64_t) ne1;
    return true;
}

static bool ggml_backend_hexagon_slab_bind_n_impl(ggml_tensor * w0, ggml_tensor ** weights,
                                                  int32_t n_weights, bool sparse) {
    if (!w0 || !weights || n_weights < 2 || n_weights + 2 > HTP_OP_MAX_INPUTS) return false;
    if (weights[0] != w0) return false;
    const ggml_tensor * ref = w0;
    uint32_t total = 0;
    for (int32_t i = 0; i < n_weights; ++i) {
        ggml_tensor * t = weights[i];
        if (sparse && !t) {
            total += (uint32_t) ref->ne[2];
            continue;
        }
        if (!t || !t->buffer || !ggml_backend_buffer_is_hexagon(t->buffer)) return false;
        if (t->ne[3] != 1 || t->type != ref->type || t->ne[0] != ref->ne[0] || t->ne[1] != ref->ne[1]) return false;
        if (ggml_hexagon_tensor_is_q3k_compact(t) != ggml_hexagon_tensor_is_q3k_compact(ref)) return false;
        if (t->ne[2] <= 0 || (sparse && t->ne[2] != ref->ne[2])) return false;
        total += (uint32_t) t->ne[2];
    }
    if (total == 0 || total > HTP_SLAB_TABLE_MAX) return false;
    {
        std::lock_guard<std::mutex> lock(g_hexagon_slab_meta_mutex);
        auto & meta = g_hexagon_slab_meta[w0];
        HEX_VERBOSE("ggml-hex: slab-bind-N tensor=%s n=%d per=%lld total=%u\n",
                    w0->name, (int) n_weights, (long long) w0->ne[2], (unsigned) total);
        meta.group.assign(weights, weights + n_weights);
        meta.peer         = nullptr;
        meta.chunk_routes = nullptr;
        meta.n_local0     = (uint32_t) w0->ne[2];
        meta.n_slots      = total;
        meta.bind_buffer  = w0->buffer;
        meta.member_buffers.clear();
        meta.member_buffers.reserve((size_t) n_weights);
        for (int32_t i = 0; i < n_weights; ++i) {
            if (weights[i] && weights[i]->buffer) {
                meta.member_buffers.push_back(weights[i]->buffer);
            }
        }
    }
    g_hexagon_slab_binding_gen.fetch_add(1, std::memory_order_release);
    return true;
}

static bool ggml_backend_hexagon_slab_bind_n(ggml_tensor * w0, ggml_tensor ** weights, int32_t n_weights) {
    return ggml_backend_hexagon_slab_bind_n_impl(w0, weights, n_weights, false);
}

static bool ggml_backend_hexagon_slab_bind_sparse(ggml_tensor * w0, ggml_tensor ** weights, int32_t n_weights) {
    return ggml_backend_hexagon_slab_bind_n_impl(w0, weights, n_weights, true);
}

#if defined(GGML_HEXAGON_ENABLE_TEST_PROCS)
static bool ggml_backend_hexagon_slab_unbind_n(ggml_tensor * w0) {
    if (!w0) return false;
    ggml_hexagon_slab_meta meta;
    if (!ggml_hexagon_slab_meta_get(w0, &meta) || meta.group.size() < 2) return false;
    {
        std::lock_guard<std::mutex> lock(g_hexagon_slab_meta_mutex);
        g_hexagon_slab_meta.erase(w0);
    }
    g_hexagon_slab_binding_gen.fetch_add(1, std::memory_order_release);
    HEX_VERBOSE("ggml-hex: slab-unbind-N %s\n", w0->name);
    return true;
}

struct ggml_hexagon_nx_fusion_stats {
    int32_t  enabled;
    uint32_t reserved;
    uint64_t mmid_nx;
    uint64_t mmid_slab_nx;
};

static void ggml_backend_hexagon_nx_fuse_enable(int32_t enable) {
    g_hexagon_nx_fuse_enabled.store(enable ? 1 : 0, std::memory_order_relaxed);
}

static bool ggml_backend_hexagon_nx_fusion_stats(ggml_backend_t backend, struct ggml_hexagon_nx_fusion_stats * stats) {
    GGML_UNUSED(backend);
    if (!stats) return false;
    stats->enabled      = g_hexagon_nx_fuse_enabled.load(std::memory_order_relaxed);
    stats->reserved     = 0;
    stats->mmid_nx      = g_hexagon_mmid_nx_fusions.load(std::memory_order_relaxed);
    stats->mmid_slab_nx = g_hexagon_mmid_slab_nx_fusions.load(std::memory_order_relaxed);
    return true;
}

struct ggml_hexagon_hap_cmd {
    uint32_t op;
    uint32_t flags;
    int32_t  fd;
    uint32_t seed;
    uint32_t write;
    int32_t  status;
    uint32_t aux0;
    uint32_t aux1;
    uint64_t len;
    uint64_t addr;
    uint64_t out_va;
    uint64_t out_pa;
    uint64_t out_len;
    uint64_t out_bad;
    uint64_t heap_bytes_free;
    uint64_t heap_bytes_used;
    uint64_t heap_seg_free;
    uint64_t heap_seg_used;
};

static bool ggml_backend_hexagon_hap_cmd(ggml_backend_t backend,
                                         const struct ggml_hexagon_hap_cmd * in,
                                         struct ggml_hexagon_hap_cmd * out) {
    if (!in || !out) return false;
    *out = *in;

    auto sess = static_cast<ggml_hexagon_session *>(backend->context);

    if (in->op == 90) {
        const uint32_t reg_mode = in->flags & 0xffu;
        const bool     uncached = (in->flags & 0x100u) != 0;
        const uint32_t alloc_flags = uncached ? (uint32_t) RPCMEM_FLAG_UNCACHED : (uint32_t) RPCMEM_DEFAULT_FLAGS;
        void * p = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, alloc_flags, (size_t) in->len);
        if (!p) {
            out->status = -1;
            return true;
        }
        const int fd = rpcmem_to_fd(p);
        if (fd < 0) {
            rpcmem_free(p);
            out->status = -2;
            return true;
        }
        out->status  = 0;
        out->fd      = fd;
        out->out_va  = (uint64_t) (uintptr_t) p;
        out->out_len = in->len;
        out->aux1    = in->flags;
        if (sess) {
            fastrpc_map_flags mmap_flags = FASTRPC_MAP_FD_DELAYED;
            bool do_register = true;
            switch (reg_mode) {
                case 0: mmap_flags = FASTRPC_MAP_FD_DELAYED;          break;
                case 1: mmap_flags = FASTRPC_MAP_FD_DELAYED_EXTENDED; break;
                case 2: mmap_flags = FASTRPC_MAP_FD_EXTENDED;         break;
                case 3: mmap_flags = FASTRPC_MAP_FD;                  break;
                default: do_register = false;                         break;
            }
            int err = 0;
            if (do_register) {
                err = fastrpc_mmap(sess->domain_id, fd, p, 0, (size_t) in->len, mmap_flags);
            }
            out->aux0 = (uint32_t) err;
            if (err != 0) {
                out->status = -4;
            }
        } else {
            out->aux0 = 0xffffffffu;
        }
        return true;
    }
    if (in->op == 91) {
        void * p = (void *) (uintptr_t) in->addr;
        if (p) {
            const int fd = rpcmem_to_fd(p);
            if (sess && fd >= 0) {
                fastrpc_munmap(sess->domain_id, fd, p, (size_t) in->len);
            }
            rpcmem_free(p);
        }
        out->status = 0;
        return true;
    }

    if (!sess || !sess->valid_handle) {
        out->status = -3;
        return false;
    }

    htp_iface_hap_payload cin{};
    cin.op     = in->op;
    cin.flags  = in->flags;
    cin.fd     = in->fd;
    cin.seed   = in->seed;
    cin.write  = in->write;
    cin.len    = in->len;
    cin.addr   = in->addr;
    cin.aux0   = in->aux0;
    cin.aux1   = in->aux1;
    cin.out_pa = in->out_pa;
    htp_iface_hap_payload cout{};
    const int err = htp_iface_hap_cmd(sess->handle, &cin, &cout);
    out->op              = cout.op;
    out->flags           = cout.flags;
    out->fd              = cout.fd;
    out->seed            = cout.seed;
    out->write           = cout.write;
    out->status          = (err == AEE_SUCCESS) ? cout.status : err;
    out->aux0            = cout.aux0;
    out->aux1            = cout.aux1;
    out->len             = cout.len;
    out->addr            = cout.addr;
    out->out_va          = cout.out_va;
    out->out_pa          = cout.out_pa;
    out->out_len         = cout.out_len;
    out->out_bad         = cout.out_bad;
    out->heap_bytes_free = cout.heap_bytes_free;
    out->heap_bytes_used = cout.heap_bytes_used;
    out->heap_seg_free   = cout.heap_seg_free;
    out->heap_seg_used   = cout.heap_seg_used;
    return err == AEE_SUCCESS;
}
#endif // defined(GGML_HEXAGON_ENABLE_TEST_PROCS)

static bool ggml_backend_hexagon_fixedva_reserve_buffer(ggml_backend_buffer_t buffer, uint64_t bytes, uint64_t * out_va) {
    if (!buffer || !out_va || bytes == 0 || !ggml_backend_buffer_is_hexagon(buffer)) return false;
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    if (!sbuf || !sbuf->sess || !sbuf->sess->valid_handle) return false;
    htp_iface_hap_payload cin{};
    htp_iface_hap_payload cout{};
    cin.op    = 1;
    cin.len   = bytes;
    cin.flags = 2;
    const int err = htp_iface_hap_cmd(sbuf->sess->handle, &cin, &cout);
    if (err != AEE_SUCCESS || cout.status != 0 || cout.out_va == 0) {
        return false;
    }
    *out_va = cout.out_va;
    return true;
}

static bool ggml_backend_hexagon_fixedva_unreserve_buffer(ggml_backend_buffer_t buffer, uint64_t va, uint64_t bytes) {
    if (!buffer || va == 0 || bytes == 0 || !ggml_backend_buffer_is_hexagon(buffer)) return false;
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    if (!sbuf || !sbuf->sess || !sbuf->sess->valid_handle) return false;
    htp_iface_hap_payload cin{};
    htp_iface_hap_payload cout{};
    cin.op   = 4;
    cin.addr = va;
    cin.len  = bytes;
    const int err = htp_iface_hap_cmd(sbuf->sess->handle, &cin, &cout);
    return err == AEE_SUCCESS && cout.status == 0;
}

static bool ggml_backend_hexagon_fixedva_premap_buffer(ggml_backend_buffer_t buffer) {
    if (!buffer || !ggml_backend_buffer_is_hexagon(buffer)) return false;
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    if (!sbuf || !sbuf->sess) return false;
    try {
        sbuf->mmap(true);
    } catch (...) {
        GGML_LOG_WARN("ggml-hex: fixedva premap failed fd=%d size=%zu fixed_va=0x%llx; "
                      "clearing stale host registration and retrying once\n",
                sbuf->fd(), sbuf->size(), (unsigned long long) sbuf->fixed_va);
        const int rc = fastrpc_munmap(sbuf->sess->domain_id, sbuf->fd(), (void *) sbuf->base(), sbuf->size());
        if (rc != 0) {
            GGML_LOG_WARN("ggml-hex: fixedva premap cleanup fastrpc_munmap returned 0x%08x (ignored)\n",
                    (unsigned) rc);
        }
        try {
            sbuf->mmap(true);
        } catch (...) {
            return false;
        }
    }
    if (!sbuf->mapped) return false;
    if (!elastic_map_confirm(sbuf->fd(), buffer, sbuf->fixed_va, sbuf->size(), false)) {
        GGML_LOG_ERROR("ggml-hex: fixedva premap fd=%d has no map-tracker entry (fail closed)\n", sbuf->fd());
        return false;
    }
    return true;
}

static uint64_t ggml_backend_hexagon_fixedva_map_size(ggml_backend_buffer_t buffer) {
    if (!buffer || !ggml_backend_buffer_is_hexagon(buffer)) return 0;
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    return sbuf ? (uint64_t) sbuf->size() : 0;
}

static bool ggml_backend_hexagon_use_32bit_mapping(ggml_backend_buffer_t buffer) {
    if (!buffer || !ggml_backend_buffer_is_hexagon(buffer)) return false;
    auto * sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    if (sbuf->mapped || sbuf->fixed_va) return false;
    sbuf->use_32bit_mapping = true;
    return true;
}

static bool ggml_backend_hexagon_extended_prepare_buffer(ggml_backend_buffer_t buffer) {
    if (!opt_dma64 || !buffer || !ggml_backend_buffer_is_hexagon(buffer)) return false;
    auto * sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    if (!sbuf || !sbuf->sess || !sbuf->sess->valid_handle || sbuf->fixed_va || sbuf->pinned) return false;
    uint64_t req_seq = 0;
    uint64_t rsp_seq = 0;
    const bool quiesced = sbuf->sess->is_queue_quiesced(&req_seq, &rsp_seq);
    const auto gate = ggml_hexagon_check_map_op_gate(
            sbuf->sess->is_dsp_fatal(), quiesced ? 0 : req_seq, quiesced ? 0 : rsp_seq);
    if (gate == ggml_hexagon_map_op_gate::refuse_dsp_fatal) {
        GGML_LOG_ERROR("ggml-hex: extended_prepare refused fd=%d: DSP session is already fatal\n", sbuf->fd());
        return false;
    }
    if (gate == ggml_hexagon_map_op_gate::refuse_not_quiesced) {
        GGML_LOG_ERROR("ggml-hex: extended_prepare refused fd=%d: DSP queue not quiesced (req=%llu rsp=%llu)\n",
                sbuf->fd(), (unsigned long long) req_seq, (unsigned long long) rsp_seq);
        return false;
    }
    try {
        sbuf->mmap(true);
    } catch (const std::exception &) {
        return false;
    }
    const bool inject = g_hexagon_config.test_fail_k8_map ||
                        ggml_hexagon_cfg_resolve_bool_flag("LLAMA_MOE_TEST_FAIL_K8_MAP", false);
    const int err = inject ? AEE_EFAILED :
        htp_iface_mmap_extended(sbuf->sess->handle, sbuf->fd(), sbuf->size());
    HEX_VERBOSE("ggml-hex: extended_prepare fd=%d bytes=%zu err=0x%08x\n",
                sbuf->fd(), sbuf->size(), (unsigned) err);
    if (err != AEE_SUCCESS) {
        if (!inject && ggml_hexagon_is_fatal_fastrpc_err(err)) {
            sbuf->sess->mark_dsp_fatal((uint32_t) err, "htp_iface_mmap_extended");
        }
        return false;
    }
    if (!elastic_map_confirm(sbuf->fd(), buffer, 0, sbuf->size(), false)) {
        GGML_LOG_ERROR("ggml-hex: extended_prepare fd=%d has no map-tracker entry; mapping left untracked\n",
                sbuf->fd());
        return false;
    }
    return true;
}

static bool ggml_backend_hexagon_extended_unmap_buffer(ggml_backend_buffer_t buffer) {
    if (!buffer || !ggml_backend_buffer_is_hexagon(buffer)) return false;
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    if (hex_trace_buffer()) {
        GGML_LOG_INFO("ggml-hex: TRACE ext-unmap enter buffer=%p ctx=%p sess=%p mapped=%d mem=%p\n",
                (void *) buffer, (void *) sbuf,
                sbuf ? (void *) sbuf->sess : nullptr,
                sbuf ? (int) sbuf->mapped : -1,
                sbuf ? (void *) sbuf->mem.get() : nullptr);
    }
    if (!sbuf || !sbuf->sess || !sbuf->sess->valid_handle) return false;
    if (!sbuf->mapped) {
        elastic_map_erase(sbuf->fd());
        return true;
    }
    {
        uint64_t req_seq = 0;
        uint64_t rsp_seq = 0;
        const bool quiesced = sbuf->sess->is_queue_quiesced(&req_seq, &rsp_seq);
        const auto gate = ggml_hexagon_check_map_op_gate(
                sbuf->sess->is_dsp_fatal(), quiesced ? 0 : req_seq, quiesced ? 0 : rsp_seq);
        if (gate == ggml_hexagon_map_op_gate::refuse_dsp_fatal) {
            GGML_LOG_ERROR("ggml-hex: extended_unmap refused fd=%d: DSP session is already fatal (fail closed)\n",
                    sbuf->fd());
            return false;
        }
        if (gate == ggml_hexagon_map_op_gate::refuse_not_quiesced) {
            GGML_LOG_ERROR("ggml-hex: extended_unmap refused fd=%d: DSP queue not quiesced (req=%llu rsp=%llu, fail closed)\n",
                    sbuf->fd(), (unsigned long long) req_seq, (unsigned long long) rsp_seq);
            return false;
        }
    }

    ggml_hexagon_elastic_map rec;
    if (!elastic_map_lookup(sbuf->fd(), buffer, &rec)) {
        GGML_LOG_ERROR("ggml-hex: extended_unmap fd=%d has no tracked DSP mapping; "
                "refusing to clear mapped (fail closed)\n", sbuf->fd());
        return false;
    }

    bool dsp_ok = false;
    if (rec.direct_hap) {
        if (rec.va == 0) {
            GGML_LOG_ERROR("ggml-hex: extended_unmap fd=%d direct-HAP mapping has no VA; "
                    "cannot confirm unmap (fail closed)\n", sbuf->fd());
            return false;
        }
        htp_iface_hap_payload cin{}, cout{};
        cin.op   = 3;
        cin.addr = rec.va;
        cin.len  = rec.size;
        const int err = htp_iface_hap_cmd(sbuf->sess->handle, &cin, &cout);
        if (ggml_hexagon_is_fatal_fastrpc_err(err)) {
            sbuf->sess->mark_dsp_fatal((uint32_t) err, "extended_unmap htp_iface_hap_cmd");
        }
        dsp_ok = (err == AEE_SUCCESS && cout.status == 0);
        HEX_VERBOSE("ggml-hex: extended_unmap DIRECT-HAP fd=%d size=%llu va=0x%llx err=0x%08x status=%d\n",
                    sbuf->fd(), (unsigned long long) rec.size, (unsigned long long) rec.va,
                    (unsigned) err, cout.status);
    } else {
        const int err = htp_iface_munmap(sbuf->sess->handle, sbuf->fd());
        if (ggml_hexagon_is_fatal_fastrpc_err(err)) {
            sbuf->sess->mark_dsp_fatal((uint32_t) err, "extended_unmap htp_iface_munmap");
        }
        dsp_ok = (err == AEE_SUCCESS);
        HEX_VERBOSE("ggml-hex: extended_unmap fd=%d size=%zu htp_iface_munmap err=0x%08x\n",
                    sbuf->fd(), sbuf->size(), (unsigned) err);
    }
    if (!dsp_ok) {
        GGML_LOG_WARN("ggml-hex: extended_unmap DSP unmap NOT confirmed fd=%d; keeping mapped\n", sbuf->fd());
        return false;
    }

    const int herr = fastrpc_munmap(sbuf->sess->domain_id, sbuf->fd(), (void *) sbuf->base(), sbuf->size());
    if (herr != 0) {
        GGML_LOG_WARN("ggml-hex: extended_unmap fastrpc_munmap best-effort failed fd=%d err=0x%08x\n",
                sbuf->fd(), (unsigned) herr);
    }
    elastic_map_erase(sbuf->fd());
    sbuf->mapped = false;
    p1a_note_map(-1);
    return true;
}

static bool ggml_backend_hexagon_fixedva_unmap_buffer(ggml_backend_buffer_t buffer, uint64_t va, uint64_t bytes) {
    if (!buffer || va == 0 || bytes == 0 || !ggml_backend_buffer_is_hexagon(buffer)) {
        GGML_LOG_ERROR("ggml-hex: fixedva_hap_unmap invalid args buffer=%p va=0x%llx bytes=%llu\n",
                (void *) buffer, (unsigned long long) va, (unsigned long long) bytes);
        return false;
    }
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    if (!sbuf || !sbuf->sess || !sbuf->sess->valid_handle) {
        GGML_LOG_ERROR("ggml-hex: fixedva_hap_unmap no session\n");
        return false;
    }
    if (sbuf->fixed_va != va) {
        GGML_LOG_ERROR("ggml-hex: fixedva_hap_unmap va mismatch sbuf=0x%llx want=0x%llx\n",
                (unsigned long long) sbuf->fixed_va, (unsigned long long) va);
        return false;
    }
    if (!sbuf->mapped) {
        elastic_map_erase(sbuf->fd());
        return true;
    }
    {
        uint64_t req_seq = 0;
        uint64_t rsp_seq = 0;
        const bool quiesced = sbuf->sess->is_queue_quiesced(&req_seq, &rsp_seq);
        const auto gate = ggml_hexagon_check_map_op_gate(
                sbuf->sess->is_dsp_fatal(), quiesced ? 0 : req_seq, quiesced ? 0 : rsp_seq);
        if (gate == ggml_hexagon_map_op_gate::refuse_dsp_fatal) {
            GGML_LOG_ERROR("ggml-hex: fixedva_hap_unmap refused fd=%d: DSP session is already fatal (fail closed)\n",
                    sbuf->fd());
            return false;
        }
        if (gate == ggml_hexagon_map_op_gate::refuse_not_quiesced) {
            GGML_LOG_ERROR("ggml-hex: fixedva_hap_unmap refused fd=%d: DSP queue not quiesced (req=%llu rsp=%llu, fail closed)\n",
                    sbuf->fd(), (unsigned long long) req_seq, (unsigned long long) rsp_seq);
            return false;
        }
    }

    ggml_hexagon_elastic_map rec;
    if (!elastic_map_lookup(sbuf->fd(), buffer, &rec)) {
        GGML_LOG_ERROR("ggml-hex: fixedva_hap_unmap fd=%d has no tracked DSP mapping; "
                "refusing to clear mapped (fail closed)\n", sbuf->fd());
        return false;
    }
    if (rec.va != va || rec.size != bytes) {
        GGML_LOG_ERROR("ggml-hex: fixedva_hap_unmap tracker mismatch va=0x%llx/0x%llx size=%llu/%llu (fail closed)\n",
                (unsigned long long) rec.va, (unsigned long long) va,
                (unsigned long long) rec.size, (unsigned long long) bytes);
        return false;
    }

    bool dsp_ok = false;
    if (rec.direct_hap) {
        htp_iface_hap_payload cin{}, cout{};
        cin.op   = 3;
        cin.addr = va;
        cin.len  = bytes;
        const int oerr = htp_iface_hap_cmd(sbuf->sess->handle, &cin, &cout);
        if (ggml_hexagon_is_fatal_fastrpc_err(oerr)) {
            sbuf->sess->mark_dsp_fatal((uint32_t) oerr, "fixedva_hap_unmap htp_iface_hap_cmd");
        }
        dsp_ok = (oerr == AEE_SUCCESS && cout.status == 0);
    } else {
        const int ierr = htp_iface_munmap(sbuf->sess->handle, sbuf->fd());
        if (ggml_hexagon_is_fatal_fastrpc_err(ierr)) {
            sbuf->sess->mark_dsp_fatal((uint32_t) ierr, "fixedva_hap_unmap htp_iface_munmap");
        }
        dsp_ok = (ierr == AEE_SUCCESS);
    }
    if (!dsp_ok) {
        GGML_LOG_WARN("ggml-hex: fixedva_hap_unmap DSP side NOT confirmed fd=%d va=0x%llx; keeping mapped\n",
                sbuf->fd(), (unsigned long long) va);
        return false;
    }

    const int herr = fastrpc_munmap(sbuf->sess->domain_id, sbuf->fd(), (void *) sbuf->base(), sbuf->size());
    if (herr != 0) {
        GGML_LOG_WARN("ggml-hex: fixedva_hap_unmap fastrpc_munmap best-effort failed fd=%d size=%zu err=0x%08x\n",
                sbuf->fd(), sbuf->size(), (unsigned) herr);
    }
    elastic_map_erase(sbuf->fd());
    sbuf->mapped = false;
    p1a_note_map(-1);
    if (hex_p0_profile()) {
        char st[512];
        hex_p0_log("{\"ev\":\"fixedva-hap-unmap\",\"fd\":%d,\"bytes\":%llu,\"va\":\"0x%llx\",%s}",
                sbuf->fd(), (unsigned long long) bytes, (unsigned long long) va,
                p1a_stats_json(st, sizeof(st)));
    }
    return true;
}

static bool ggml_backend_hexagon_fixedva_hap_map_buffer(ggml_backend_buffer_t buffer) {
    if (!buffer || !ggml_backend_buffer_is_hexagon(buffer)) return false;
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    if (!sbuf || !sbuf->sess || !sbuf->sess->valid_handle || sbuf->fixed_va == 0) return false;
    if (!elastic_map_has(sbuf->fd(), buffer)) {
        GGML_LOG_ERROR("ggml-hex: fixedva_hap_map fd=%d has no map-tracker entry; refusing direct HAP map\n", sbuf->fd());
        return false;
    }
    htp_iface_hap_payload cin{}, cout{};
    cin.op    = 2;
    cin.fd    = sbuf->fd();
    cin.len   = sbuf->size();
    cin.addr  = sbuf->fixed_va;
    cin.flags = 2;
    cin.aux0  = 0x21;
    const int err = htp_iface_hap_cmd(sbuf->sess->handle, &cin, &cout);
    if (ggml_hexagon_is_fatal_fastrpc_err(err)) {
        sbuf->sess->mark_dsp_fatal((uint32_t) err, "fixedva_hap_map htp_iface_hap_cmd");
    }
    const bool ok = err == AEE_SUCCESS && cout.status == 0 && cout.out_va == sbuf->fixed_va;
    if (!ok) {
        if (err == AEE_SUCCESS && cout.status == 0 && cout.out_va != 0) {
            htp_iface_hap_payload uin{}, uout{};
            uin.op = 3; uin.addr = cout.out_va; uin.len = sbuf->size();
            const int uerr = htp_iface_hap_cmd(sbuf->sess->handle, &uin, &uout);
            if (uerr != AEE_SUCCESS || uout.status != 0) {
                sbuf->dsp_munmap_failed = true;
                sbuf->sess->quarantine_requires_leak.store(true, std::memory_order_relaxed);
                GGML_LOG_ERROR("ggml-hex: fixedva_hap_map unexpected va=0x%llx rollback failed 0x%x/%d; quarantining\n",
                        (unsigned long long) cout.out_va, (unsigned) uerr, uout.status);
            }
        }
        return false;
    }
    if (!elastic_map_confirm(sbuf->fd(), buffer, sbuf->fixed_va, sbuf->size(), true)) {
        GGML_LOG_ERROR("ggml-hex: fixedva_hap_map fd=%d has no map-tracker entry; rolling back\n", sbuf->fd());
        htp_iface_hap_payload uin{}, uout{};
        uin.op = 3; uin.addr = sbuf->fixed_va; uin.len = sbuf->size();
        const int uerr = htp_iface_hap_cmd(sbuf->sess->handle, &uin, &uout);
        if (uerr != AEE_SUCCESS || uout.status != 0) {
            sbuf->dsp_munmap_failed = true;
            sbuf->sess->quarantine_requires_leak.store(true, std::memory_order_relaxed);
            GGML_LOG_ERROR("ggml-hex: untracked direct-HAP map rollback failed fd=%d; quarantining backing\n", sbuf->fd());
        }
        return false;
    }
    return true;
}

static bool ggml_backend_hexagon_fixedva_set_buffer(ggml_backend_buffer_t buffer, uint64_t va) {
    if (!buffer || !ggml_backend_buffer_is_hexagon(buffer)) return false;
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    if (!sbuf || sbuf->mapped) return false;
    if (va == 0 || (va & ((1ull << 20) - 1ull)) != 0) return false;
    sbuf->fixed_va     = va;
    sbuf->fixed_va_ext = true;
    if (!elastic_map_set_va(sbuf->fd(), buffer, va, sbuf->size())) {
        GGML_LOG_ERROR("ggml-hex: fixedva_set_buffer fd=%d has no map-tracker entry (fail closed)\n", sbuf->fd());
        return false;
    }
    return true;
}

#if defined(GGML_HEXAGON_ENABLE_TEST_PROCS)
static bool ggml_backend_slab_registry_create(ggml_backend_t backend, uint64_t max_entries,
                                              uint64_t epoch, uint64_t * out_id) {
    if (!backend || !out_id || !ggml_backend_is_hexagon(backend)) return false;
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    if (!sess || !sess->valid_handle) return false;
    htp_iface_hap_payload cin{}, cout{};
    cin.op   = 40;
    cin.len  = max_entries;
    cin.addr = epoch;
    const int err = htp_iface_hap_cmd(sess->handle, &cin, &cout);
    if (err != AEE_SUCCESS || cout.status != 0 || cout.out_va == 0) return false;
    *out_id = cout.out_va;
    return true;
}

static bool ggml_backend_slab_registry_register(ggml_tensor * t, uint64_t id, int32_t family,
                                                int32_t slot, uint64_t * out_base) {
    if (!t || !t->buffer || !out_base || !ggml_backend_buffer_is_hexagon(t->buffer)) return false;
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(t->buffer->context);
    if (!sbuf || !sbuf->sess || !sbuf->sess->valid_handle) return false;
    try {
        if (!sbuf->mapped) sbuf->mmap(false);
    } catch (...) {
        return false;
    }
    htp_iface_hap_payload cin{}, cout{};
    cin.op    = 41;
    cin.fd    = sbuf->fd();
    cin.len   = sbuf->size();
    cin.addr  = id;
    cin.flags = 0;
    cin.aux0  = (uint32_t) family;
    cin.aux1  = (uint32_t) slot;
    const int err = htp_iface_hap_cmd(sbuf->sess->handle, &cin, &cout);
    if (err != AEE_SUCCESS || cout.status != 0 || cout.out_va == 0) return false;
    *out_base = cout.out_va;
    return true;
}
#endif // defined(GGML_HEXAGON_ENABLE_TEST_PROCS)

static bool ggml_backend_chunk_routes_wide_supported(ggml_backend_buffer_type_t buft) {
    return opt_dma64 && buft && buft->iface.get_alignment == ggml_backend_hexagon_buffer_type_get_alignment;
}

static bool ggml_backend_chunk_routes_bind_impl(ggml_tensor * bank, ggml_tensor * routes, bool wide) {
    if (!bank || !routes || !bank->buffer || !routes->buffer ||
            !ggml_backend_buffer_is_hexagon(bank->buffer) || !ggml_backend_buffer_is_hexagon(routes->buffer) ||
            routes->type != GGML_TYPE_I32 || routes->ne[0] != 2 || routes->ne[1] < 1 ||
            routes->ne[1] > HTP_SLAB_TABLE_MAX || (!wide && routes->ne[1] > bank->ne[2]) ||
            (wide && !opt_dma64) || !ggml_is_contiguous(routes)) return false;
    {
        std::lock_guard<std::mutex> lock(g_hexagon_slab_meta_mutex);
        ggml_hexagon_slab_meta meta;
        meta.chunk_routes   = routes;
        meta.n_slots        = (uint32_t) routes->ne[1];
        meta.n_local0       = wide ? HTP_CHUNK_ROUTES_FLAG_WIDE : 0u;
        meta.bind_buffer    = bank->buffer;
        meta.member_buffers = { bank->buffer, routes->buffer };
        g_hexagon_slab_meta[bank] = std::move(meta);
    }
    g_hexagon_slab_binding_gen.fetch_add(1, std::memory_order_release);
    return true;
}

static bool ggml_backend_chunk_routes_bind(ggml_tensor * bank, ggml_tensor * routes) {
    return ggml_backend_chunk_routes_bind_impl(bank, routes, false);
}

static bool ggml_backend_chunk_routes_bind_wide(ggml_tensor * bank, ggml_tensor * routes) {
    return ggml_backend_chunk_routes_bind_impl(bank, routes, true);
}

static bool ggml_backend_chunk_routes_unbind(ggml_tensor * bank) {
    if (!bank) return false;
    ggml_hexagon_slab_meta meta;
    if (!ggml_hexagon_slab_meta_get(bank, &meta) || !meta.chunk_routes) return false;
    {
        std::lock_guard<std::mutex> lock(g_hexagon_slab_meta_mutex);
        g_hexagon_slab_meta.erase(bank);
    }
    g_hexagon_slab_binding_gen.fetch_add(1, std::memory_order_release);
    return true;
}

static int ggml_backend_chunk_fd(ggml_backend_buffer_t buffer) {
    if (!buffer || !ggml_backend_buffer_is_hexagon(buffer)) return -1;
    auto * sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    return sbuf && sbuf->mapped ? sbuf->fd() : -1;
}

static bool ggml_backend_hexagon_buffer_sync(ggml_backend_buffer_t buffer) {
    if (!buffer || !ggml_backend_buffer_is_hexagon(buffer)) return false;
    auto * sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    if (!sbuf || !sbuf->sess) return false;
    auto * sess = sbuf->sess;
    try {
        std::vector<ggml_hexagon_session *> peers;
        {
            std::lock_guard<std::mutex> lk(sess->flush_mtx);
            {
                std::lock_guard<std::mutex> plk(sess->peers_mtx);
                peers.assign(sess->phys_peers.begin(), sess->phys_peers.end());
            }
            sess->flush_sync(true);
        }
        bool ok = !sess->has_error();
        for (auto * peer : peers) {
            if (peer && peer != sess) {
                std::lock_guard<std::mutex> plk(peer->flush_mtx);
                peer->flush_sync(true);
                if (peer->has_error()) {
                    ok = false;
                }
            }
        }
        return ok;
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s buffer_sync exception: %s\n", sess->c_name(), exc.what());
        sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
        return false;
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: %s buffer_sync unknown exception\n", sess->c_name());
        sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
        return false;
    }
}

#if defined(GGML_HEXAGON_ENABLE_TEST_PROCS)
static bool ggml_backend_slab_registry_bind(ggml_tensor * w0, uint64_t id, int64_t family, int64_t slots) {
    if (!w0 || id == 0 || slots <= 0) return false;
    {
        std::lock_guard<std::mutex> lock(g_hexagon_slab_meta_mutex);
        auto & meta = g_hexagon_slab_meta[w0];
        meta.registry_id     = (uint32_t) id;
        meta.registry_family = (uint32_t) family;
        meta.registry_slots  = (uint32_t) slots;
        meta.bind_buffer     = w0->buffer;
        meta.member_buffers  = { w0->buffer };
    }
    g_hexagon_slab_binding_gen.fetch_add(1, std::memory_order_release);
    return true;
}

struct ggml_hexagon_fixedva_info {
    uint64_t buf_size;
    uint64_t fixed_va;
    int32_t  mapped;
    int32_t  extended;
};

static bool ggml_backend_hexagon_fixedva_set(ggml_tensor * t, uint64_t va, int32_t extended) {
    if (!t || !t->buffer || !ggml_backend_buffer_is_hexagon(t->buffer)) return false;
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(t->buffer->context);
    if (!sbuf || sbuf->mapped) return false;
    if (va != 0 && (va & ((1ull << 20) - 1ull)) != 0) return false;
    sbuf->fixed_va     = va;
    sbuf->fixed_va_ext = extended != 0;
    return true;
}

static bool ggml_backend_hexagon_fixedva_info_get(ggml_tensor * t, struct ggml_hexagon_fixedva_info * out) {
    if (!t || !out || !t->buffer || !ggml_backend_buffer_is_hexagon(t->buffer)) return false;
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(t->buffer->context);
    if (!sbuf) return false;
    out->buf_size = sbuf->size();
    out->fixed_va = sbuf->fixed_va;
    out->mapped   = sbuf->mapped ? 1 : 0;
    out->extended = sbuf->extended ? 1 : 0;
    return true;
}

static bool ggml_backend_hexagon_tiled_adopt(ggml_tensor * t) {
    if (!t || !t->buffer || !ggml_backend_buffer_is_hexagon(t->buffer)) return false;
    if (!htp_is_tiled_weight_type(t->type) || t->ne[3] != 1) return false;
    ggml_hexagon_tensor_set_flags(t, HTP_TENSOR_TILED | HTP_TENSOR_WEIGHT);
    const int64_t ne0 = hex_round_up(t->ne[0], 32);
    const int64_t ne1 = hex_round_up(t->ne[1], 32);
    const size_t  row = htp_tiled_row_size(t->type, ne0);
    t->nb[1] = row;
    t->nb[2] = row * (size_t) ne1;
    t->nb[3] = t->nb[2] * (size_t) t->ne[2];
    return true;
}

static bool ggml_backend_hexagon_tiled_import(ggml_tensor * t, int32_t slot, const void * src, size_t size) {
    if (!t || !src || !t->buffer || !ggml_backend_buffer_is_hexagon(t->buffer)) return false;
    if (slot < 0 || slot >= t->ne[2]) return false;
    if (!ggml_hexagon_tensor_is_tiled(t)) return false;
    if (size != (size_t) t->nb[2]) return false;
    memcpy((uint8_t *) t->data + (size_t) slot * (size_t) t->nb[2], src, size);
    return true;
}

static bool ggml_backend_hexagon_test_inject_error_once(uint32_t htp_status) {
    if (htp_status == 0u) {
        g_test_inject_error_once.store(0u, std::memory_order_release);
        return true;
    }
    if (!ggml_hexagon_is_valid_test_inject_status(htp_status)) {
        return false;
    }
    g_test_inject_error_once.store(htp_status, std::memory_order_release);
    return true;
}
#endif // defined(GGML_HEXAGON_ENABLE_TEST_PROCS)

// Caller must retire all tensor views and fence all producers first.
// Same device, session and device allocation family only. Do not scrub: consumers must initialize
// their entire readable range before publishing a new tensor.
static bool ggml_backend_hexagon_handoff(ggml_backend_buffer_t buf, ggml_backend_buffer_type_t dst) {
    if (!buf || !dst || !ggml_backend_buffer_is_hexagon(buf) ||
        !dst->device || buf->buft->device != dst->device) return false;
    auto * dev = static_cast<ggml_backend_hexagon_device_context *>(dst->device->context);
    if (!dev || (dst != &dev->buffer_type && dst != &dev->alloc_only_buffer_type) ||
        (buf->buft != &dev->buffer_type && buf->buft != &dev->alloc_only_buffer_type)) return false;
    auto * sb = static_cast<ggml_hexagon_shared_buffer *>(buf->context);
    ggml_hexagon_elastic_map rec;
    auto session = dev->acquire_session_borrow();
    if (!sb || !sb->sess || sb->sess != session.get() || !sb->mapped || sb->fixed_va || sb->pinned || sb->use_32bit_mapping ||
        sb->dsp_munmap_failed || sb->mem.use_count() != 1 || sb->sess->is_dsp_fatal() ||
        !sb->sess->is_queue_quiesced(nullptr, nullptr) ||
        !elastic_map_lookup(sb->fd(), buf, &rec) || !rec.dsp_confirmed || rec.direct_hap ||
        rec.size != sb->size()) return false;
    ggml_hexagon_slab_meta_purge_buffer(buf);
    buf->buft = dst;
    buf->usage = GGML_BACKEND_BUFFER_USAGE_ANY;
    g_hexagon_buffer_gen.fetch_add(1, std::memory_order_release);
    return true;
}

void * ggml_backend_hexagon_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_synchronize_checked") == 0) {
        return (void *) ggml_backend_hexagon_synchronize_checked;
    }
    if (strcmp(name, "ggml_backend_event_synchronize_checked") == 0) {
        return (void *) ggml_backend_hexagon_event_synchronize_checked;
    }
    if (strcmp(name, "ggml_backend_hexagon_get_arch") == 0) {
        return (void *) ggml_backend_hexagon_get_arch;
    }
    if (strcmp(name, "ggml_backend_hexagon_get_hwinfo") == 0) {
        return (void *) ggml_backend_hexagon_get_hwinfo;
    }
    if (strcmp(name, "ggml_backend_hexagon_has_dma64") == 0) {
        return (void *) ggml_backend_hexagon_has_dma64;
    }
    if (strcmp(name, "ggml_backend_hexagon_gdn_select") == 0) {
        return (void *) ggml_backend_hexagon_gdn_select;
    }
    if (strcmp(name, "ggml_hexagon_set_dma_pace_mode") == 0) {
        return (void *) ggml_hexagon_set_dma_pace_mode;
    }
    if (strcmp(name, "ggml_hexagon_get_dma_pace_mode") == 0) {
        return (void *) ggml_hexagon_get_dma_pace_mode;
    }
    if (strcmp(name, "ggml_backend_split_buffer_type") == 0) {
        return (void *) ggml_backend_hexagon_split_buffer_type;
    }
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *) ggml_backend_hexagon_comm_init;
    }
    if (strcmp(name, "ggml_backend_dev_buffer_type_alloc_only") == 0) {
        return (void *) ggml_backend_hexagon_buffer_type_alloc_only;
    }
    if (strcmp(name, "ggml_backend_pack_moe_expert") == 0) {
        return (void *) ggml_backend_hexagon_pack_moe_expert;
    }
    if (strcmp(name, "ggml_backend_pack_moe_expert_compact") == 0) {
        return (void *) ggml_backend_hexagon_pack_moe_expert_compact;
    }
    if (strcmp(name, "ggml_backend_mark_moe_expert_compact") == 0) {
        return (void *) ggml_backend_hexagon_mark_moe_expert_compact;
    }
    if (strcmp(name, "ggml_backend_unmark_moe_expert_compact") == 0) {
        return (void *) ggml_backend_hexagon_unmark_moe_expert_compact;
    }
    if (strcmp(name, "ggml_backend_moe_expert_slot_size") == 0) {
        return (void *) ggml_backend_hexagon_moe_expert_slot_size;
    }
    if (strcmp(name, "ggml_backend_upload_moe_expert") == 0) {
        return (void *) ggml_backend_hexagon_upload_moe_expert;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *) ggml_backend_hexagon_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *) ggml_backend_hexagon_comm_allreduce_tensor;
    }
    // Elastic-window & chunk-paging procs (production)
    if (strcmp(name, "ggml_backend_tiled_layout") == 0) {
        return (void *) ggml_backend_hexagon_tiled_layout;
    }
    if (strcmp(name, "ggml_backend_slab_bind_n") == 0) {
        return (void *) ggml_backend_hexagon_slab_bind_n;
    }
    if (strcmp(name, "ggml_backend_slab_bind_sparse") == 0) {
        return (void *) ggml_backend_hexagon_slab_bind_sparse;
    }
    if (strcmp(name, "ggml_backend_fixedva_reserve_buffer") == 0) {
        return (void *) ggml_backend_hexagon_fixedva_reserve_buffer;
    }
    if (strcmp(name, "ggml_backend_fixedva_unreserve_buffer") == 0) {
        return (void *) ggml_backend_hexagon_fixedva_unreserve_buffer;
    }
    if (strcmp(name, "ggml_backend_fixedva_unmap_buffer") == 0) {
        return (void *) ggml_backend_hexagon_fixedva_unmap_buffer;
    }
    if (strcmp(name, "ggml_backend_hexagon_handoff") == 0) {
        return (void *) ggml_backend_hexagon_handoff;
    }
    if (strcmp(name, "ggml_backend_extended_unmap_buffer") == 0) {
        return (void *) ggml_backend_hexagon_extended_unmap_buffer;
    }
    if (strcmp(name, "ggml_backend_use_32bit_mapping") == 0) {
        return (void *) ggml_backend_hexagon_use_32bit_mapping;
    }
    if (strcmp(name, "ggml_backend_extended_prepare_buffer") == 0) {
        return (void *) ggml_backend_hexagon_extended_prepare_buffer;
    }
    if (strcmp(name, "ggml_backend_fixedva_set_buffer") == 0) {
        return (void *) ggml_backend_hexagon_fixedva_set_buffer;
    }
    if (strcmp(name, "ggml_backend_fixedva_premap_buffer") == 0) {
        return (void *) ggml_backend_hexagon_fixedva_premap_buffer;
    }
    if (strcmp(name, "ggml_backend_fixedva_hap_map_buffer") == 0) {
        return (void *) ggml_backend_hexagon_fixedva_hap_map_buffer;
    }
    if (strcmp(name, "ggml_backend_fixedva_map_size") == 0) {
        return (void *) ggml_backend_hexagon_fixedva_map_size;
    }
    if (strcmp(name, "ggml_backend_chunk_routes_bind") == 0) {
        return (void *) ggml_backend_chunk_routes_bind;
    }
    if (strcmp(name, "ggml_backend_chunk_routes_bind_wide") == 0) {
        return (void *) ggml_backend_chunk_routes_bind_wide;
    }
    if (strcmp(name, "ggml_backend_chunk_routes_unbind") == 0) {
        return (void *) ggml_backend_chunk_routes_unbind;
    }
    if (strcmp(name, "ggml_backend_chunk_routes_wide_supported") == 0) {
        return (void *) ggml_backend_chunk_routes_wide_supported;
    }
    if (strcmp(name, "ggml_backend_chunk_fd") == 0) {
        return (void *) ggml_backend_chunk_fd;
    }
    if (strcmp(name, "ggml_backend_buffer_sync") == 0) {
        return (void *) ggml_backend_hexagon_buffer_sync;
    }
#if defined(GGML_HEXAGON_ENABLE_TEST_PROCS)
    // Test-only probe & raw fastrpc_mmap/slab/fixedva RPC procs (disabled in release APK builds)
    if (strcmp(name, "ggml_backend_slab_bind") == 0) {
        return (void *) ggml_backend_hexagon_slab_bind;
    }
    if (strcmp(name, "ggml_backend_slab_unbind") == 0) {
        return (void *) ggml_backend_hexagon_slab_unbind;
    }
    if (strcmp(name, "ggml_backend_slab_stats") == 0) {
        return (void *) ggml_backend_hexagon_slab_stats;
    }
    if (strcmp(name, "ggml_backend_slab_unbind_n") == 0) {
        return (void *) ggml_backend_hexagon_slab_unbind_n;
    }
    if (strcmp(name, "ggml_backend_fixedva_set") == 0) {
        return (void *) ggml_backend_hexagon_fixedva_set;
    }
    if (strcmp(name, "ggml_backend_slab_registry_create") == 0) {
        return (void *) ggml_backend_slab_registry_create;
    }
    if (strcmp(name, "ggml_backend_slab_registry_register") == 0) {
        return (void *) ggml_backend_slab_registry_register;
    }
    if (strcmp(name, "ggml_backend_slab_registry_bind") == 0) {
        return (void *) ggml_backend_slab_registry_bind;
    }
    if (strcmp(name, "ggml_backend_fixedva_info") == 0) {
        return (void *) ggml_backend_hexagon_fixedva_info_get;
    }
    if (strcmp(name, "ggml_backend_tiled_adopt") == 0) {
        return (void *) ggml_backend_hexagon_tiled_adopt;
    }
    if (strcmp(name, "ggml_backend_tiled_import") == 0) {
        return (void *) ggml_backend_hexagon_tiled_import;
    }
    if (strcmp(name, "ggml_backend_nx_fuse_enable") == 0) {
        return (void *) ggml_backend_hexagon_nx_fuse_enable;
    }
    if (strcmp(name, "ggml_backend_nx_fusion_stats") == 0) {
        return (void *) ggml_backend_hexagon_nx_fusion_stats;
    }
    if (strcmp(name, "ggml_backend_hap_cmd") == 0) {
        return (void *) ggml_backend_hexagon_hap_cmd;
    }
    if (strcmp(name, "ggml_backend_hexagon_test_inject_error_once") == 0) {
        return (void *) ggml_backend_hexagon_test_inject_error_once;
    }
#endif // defined(GGML_HEXAGON_ENABLE_TEST_PROCS)
    return NULL;
}

