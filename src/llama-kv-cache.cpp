#include "llama-kv-cache.h"
#include "llama-moe-slot.h"
#include "llama-kv-cache-internal.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-context.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>
#include <stdexcept>

static void kv_zero_tensor_bytes(
              ggml_tensor * dst,
                   size_t   dst_off,
                   size_t   nbytes,
                   size_t   unit_bytes,
     std::vector<uint8_t> & staging) {
    if (nbytes == 0) {
        return;
    }
    if (dst->buffer && ggml_backend_buffer_is_host(dst->buffer)) {
        std::memset((uint8_t *) dst->data + dst_off, 0, nbytes);
        return;
    }
    constexpr size_t k_max_chunk = 4u * 1024u * 1024u;
    const size_t align      = unit_bytes > 0 ? unit_bytes : 1u;
    const size_t chunk_step = std::max(align, (k_max_chunk / align) * align);
    const size_t chunk_cap  = std::min(nbytes, chunk_step);
    if (staging.size() < chunk_cap) {
        staging.resize(chunk_cap);
    }
    std::memset(staging.data(), 0, chunk_cap);
    size_t done = 0;
    while (done < nbytes) {
        const size_t chunk = std::min(nbytes - done, chunk_cap);
        ggml_backend_tensor_set(dst, staging.data(), dst_off + done, chunk);
        done += chunk;
    }
}

// orthonormal Walsh-Hadamard rotation matrix
// note: res^2 == I
static void ggml_gen_hadamard(ggml_tensor * tensor) {
    GGML_ASSERT(tensor->type == GGML_TYPE_F32);

    const int n = (int) tensor->ne[0];

    GGML_ASSERT(n > 0 && (n & (n - 1)) == 0);
    GGML_ASSERT(tensor->ne[1] == n);
    GGML_ASSERT(tensor->ne[2] == 1);
    GGML_ASSERT(tensor->ne[3] == 1);

    float * data = (float *) tensor->data;

    data[0*n + 0] = 1.0f / sqrtf((float) n);

    for (int s = 1; s < n; s *= 2) {
        for (int i = 0; i < s; i++) {
            for (int j = 0; j < s; j++) {
                const float val = data[i*n + j];

                data[(i + s)*n + (j    )] =  val;
                data[(i    )*n + (j + s)] =  val;
                data[(i + s)*n + (j + s)] = -val;
            }
        }
    }
}

//
// llama_kv_cache
//

llama_kv_cache::llama_kv_cache(
        const llama_model & model,
        const llama_hparams & hparams,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_pad,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse,
             const char *   name_tag,
    llama_kv_paged_params   paged,
                     bool   allow_attn_rot,
                 uint32_t   n_swa_sink) :
    model(model), hparams(hparams), type_k_cfg(type_k), type_v_cfg(type_v),
    name_tag_str(name_tag ? name_tag : ""), v_trans(v_trans),
    n_seq_max(n_seq_max), n_stream(unified ? 1 : n_seq_max), n_pad(n_pad),
    n_swa(n_swa),
    n_swa_sink((swa_type == LLAMA_SWA_TYPE_STANDARD && n_swa > 0 && n_swa_sink < n_swa) ? n_swa_sink : 0),
    swa_type(swa_type) {

    GGML_ASSERT(kv_size % n_pad == 0);

    kv_cfg = llama_kv_runtime_config::from_env();
    if (const std::string overrides = kv_cfg.format_overrides(); !overrides.empty()) {
        LLAMA_LOG_INFO("[kv-cfg] %s\n", overrides.c_str());
    }

    kv_size_max   = kv_size;
    kv_size_alloc = kv_size;

    // Resolve on-demand paged KV configuration.
    // When paged.explicit_cfg is true (e.g. CLI --kv-paged / --no-kv-paged or resolved
    // runtime policy), caller-provided values take precedence over LLAMA_KV_PAGED* env vars.
    paged_enabled = paged.explicit_cfg ? paged.enabled : kv_cfg.resolve_kv_paged(paged.enabled);
    if (paged_enabled && kv_size_max > 0) {
        const uint32_t align_min = std::lcm(n_pad, 256u);
        uint32_t req_page = paged.page_size > 0
            ? paged.page_size
            : (paged.explicit_cfg ? llama_kv_runtime_config::k_default_paged_block_size : kv_cfg.kv_paged_block_size);
        req_page = std::min(req_page, kv_size_max);
        if (req_page >= kv_size_max || align_min >= kv_size_max) {
            page_size = kv_size_max;
        } else {
            req_page = std::max(req_page, align_min);
            // Round up to a multiple of lcm(n_pad, 256) without overflow.
            const uint32_t rem = req_page % align_min;
            const uint32_t pad = rem == 0 ? 0u : (align_min - rem);
            page_size = (pad > kv_size_max - req_page) ? kv_size_max : (req_page + pad);
        }
        n_pages_max = (kv_size_max + page_size - 1) / page_size;
        uint32_t req_init = paged.init_pages > 0
            ? paged.init_pages
            : (paged.explicit_cfg ? llama_kv_runtime_config::k_default_paged_init_pages : kv_cfg.kv_paged_init_pages);
        n_pages_min = std::max(1u, std::min(req_init, n_pages_max));
    } else {
        paged_enabled = false;
        page_size     = kv_size_max;
        n_pages_max   = 1;
        n_pages_min   = 1;
        n_pages_alloc = 1;
    }

    const uint32_t n_layer_kv = hparams.n_layer_kv();

    // define a comparator for the buft -> ctx map to ensure that the order is well-defined:
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;

    // create a context for each buffer type (legacy non-paged path)
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ size_t(2u*(1 + n_stream)*n_layer_kv*ggml_tensor_overhead()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map.emplace(buft, ctx);

            return ctx;
        }

        return it->second.get();
    };

    GGML_ASSERT(n_stream == 1 || n_stream == n_seq_max);

    v_heads.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_heads[s] = 0;
    }

    v_cells.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].resize(kv_size_max);
    }

    // by default, all sequence ids are mapped to the 0th stream
    seq_to_stream.resize(LLAMA_MAX_SEQ, 0);

    if (n_stream > 1) {
        seq_to_stream.resize(n_stream, 0);
        for (uint32_t s = 0; s < n_stream; ++s) {
            seq_to_stream[s] = s;
        }
    }

    // [TAG_V_CACHE_VARIABLE]
    if (v_trans && hparams.is_n_embd_v_gqa_variable()) {
        LLAMA_LOG_WARN("%s: the V embeddings have different sizes across layers and FA is not enabled - padding V cache to %d\n",
                __func__, hparams.n_embd_v_gqa_max());
    }

    const bool is_mla = hparams.is_mla();

    std::map<ggml_backend_buffer_type_t, std::vector<uint32_t>, ggml_backend_buft_comparator> paged_buft_layers;

    for (uint32_t il = 0; il < hparams.n_layer; il++) {
        if (!hparams.has_kv(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: does not have KV cache\n", __func__, il);
            continue;
        }

        if (filter && !filter(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: filtered\n", __func__, il);
            continue;
        }

        if (n_embd_head_k_all == 0) {
            n_embd_head_k_all = (int32_t) hparams.n_embd_head_k(il);
        } else if (n_embd_head_k_all > 0 && n_embd_head_k_all != (int32_t) hparams.n_embd_head_k(il)) {
            n_embd_head_k_all = -1;
        }

        if (n_embd_head_v_all == 0) {
            n_embd_head_v_all = (int32_t) hparams.n_embd_head_v(il);
        } else if (n_embd_head_v_all > 0 && n_embd_head_v_all != (int32_t) hparams.n_embd_head_v(il)) {
            n_embd_head_v_all = -1;
        }

        // [TAG_V_CACHE_VARIABLE]
        const uint32_t n_embd_k_gqa =            hparams.n_embd_k_gqa(il);
        const uint32_t n_embd_v_gqa = !v_trans ? hparams.n_embd_v_gqa(il) : hparams.n_embd_v_gqa_max();
        const uint32_t n_head_dim_k =            hparams.n_embd_head_k(il);
        const uint32_t n_head_dim_v =            hparams.n_embd_head_v(il);

        if ((type_k == GGML_TYPE_TQ4_0 || type_k == GGML_TYPE_TQ3_0) &&
            (n_head_dim_k < 128u || (n_head_dim_k % 128u) != 0u)) {
            throw std::runtime_error(
                "KV cache type " + std::string(ggml_type_name(type_k)) +
                " requires head_dim_k to be a multiple of 128 (got " + std::to_string(n_head_dim_k) + ")");
        }
        if (!is_mla && n_embd_v_gqa > 0 &&
            (type_v == GGML_TYPE_TQ4_0 || type_v == GGML_TYPE_TQ3_0) &&
            (n_head_dim_v < 128u || (n_head_dim_v % 128u) != 0u)) {
            throw std::runtime_error(
                "KV cache type " + std::string(ggml_type_name(type_v)) +
                " requires head_dim_v to be a multiple of 128 (got " + std::to_string(n_head_dim_v) + ")");
        }

        const char * dev_name = "CPU";

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

        if (offload) {
            auto * dev = model.dev_layer(il);
            buft = ggml_backend_dev_buffer_type(dev);

            dev_name = ggml_backend_dev_name(dev);
        }

        LLAMA_LOG_DEBUG("%s: layer %3d: dev = %s\n", __func__, il, dev_name);

        const bool has_k = true;
        const bool has_v = !is_mla && n_embd_v_gqa > 0;

        const uint32_t ikv = (uint32_t) layers.size();
        map_layer_ids[il] = (int32_t) ikv;

        if (paged_enabled) {
            layers.push_back({ il, n_embd_k_gqa, n_embd_v_gqa, has_k, has_v, buft, nullptr, nullptr, {}, {} });
            paged_buft_layers[buft].push_back(ikv);
        } else {
            ggml_context * ctx = ctx_for_buft(buft);
            if (!ctx) {
                throw std::runtime_error("failed to create ggml context for kv cache");
            }

            ggml_tensor * k = has_k ? ggml_new_tensor_3d(ctx, type_k, n_embd_k_gqa, kv_size, n_stream) : nullptr;
            ggml_tensor * v = has_v ? ggml_new_tensor_3d(ctx, type_v, n_embd_v_gqa, kv_size, n_stream) : nullptr;

            has_k && ggml_format_name(k, "cache_%sk_l%d", name_tag_str.c_str(), il);
            has_v && ggml_format_name(v, "cache_%sv_l%d", name_tag_str.c_str(), il);

            std::vector<ggml_tensor *> k_stream;
            std::vector<ggml_tensor *> v_stream;

            for (uint32_t s = 0; s < n_stream; ++s) {
                k_stream.push_back(has_k ? ggml_view_2d(ctx, k, n_embd_k_gqa, kv_size, k->nb[1], s*k->nb[2]) : nullptr);
                v_stream.push_back(has_v ? ggml_view_2d(ctx, v, n_embd_v_gqa, kv_size, v->nb[1], s*v->nb[2]) : nullptr);
            }

            layers.push_back({ il, n_embd_k_gqa, n_embd_v_gqa, has_k, has_v, buft, k, v, std::move(k_stream), std::move(v_stream) });
        }
    }

    if (reuse) {
        LLAMA_LOG_DEBUG("%s: reusing layers:\n", __func__);

        for (uint32_t il = 0; il < hparams.n_layer; il++) {
            const int32_t il_reuse = reuse(il);

            if (il_reuse < 0) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: no reuse\n", __func__, il);
                continue;
            }

            if (filter && !filter(il)) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: filtered\n", __func__, il);
                continue;
            }

            GGML_ASSERT(map_layer_ids.find(il_reuse) != map_layer_ids.end());

            map_layer_ids[il] = map_layer_ids[il_reuse];

            LLAMA_LOG_DEBUG("%s: - layer %3d: reuse layer %d, is_swa = %d\n", __func__, il, il_reuse, hparams.is_swa(il));
        }
    }

    if (paged_enabled) {
        // Partition each buffer type's layers into groups:
        // - Size small caches (e.g. QSA indexer 10 MiB full, draft SWA 11.25 MiB full, 4K F16
        //   attention 80 MiB full) down to 1-2 groups (~40 MiB full target per group) so they do
        //   not shatter into 5-8 separate 2 MiB-aligned ION/DMA-BUF allocations on Hexagon.
        // - Mid/long contexts (8K-32K) scale up to 8 baseline groups to keep temporary resize
        //   peak RAM overhead bounded (~12.5%) and rpcmem FD count small (<< HTP_OP_MAX_BUFS=256).
        // - Ultra-long contexts (64K-128K) where 8 groups would exceed ~160 MiB per group scale
        //   up (capped at 32 per buft) to stay well below opt_mbuf_static and ION fragmentation cliffs.
        constexpr size_t k_min_group_full_bytes    = 40u * 1024u * 1024u;
        constexpr size_t k_base_groups_per_buft    = 8;
        constexpr size_t k_abs_max_groups_per_buft = 32;
        constexpr size_t k_target_max_group_bytes  = 160u * 1024u * 1024u;
        for (auto & [buft, idx_list] : paged_buft_layers) {
            size_t total_full_bytes = 0;
            for (uint32_t ikv : idx_list) {
                const auto & layer = layers[ikv];
                if (layer.has_k) {
                    total_full_bytes += ggml_row_size(type_k_cfg, layer.n_embd_k_gqa) * (size_t) kv_size_max * (size_t) n_stream;
                }
                if (layer.has_v) {
                    total_full_bytes += ggml_row_size(type_v_cfg, layer.n_embd_v_gqa) * (size_t) kv_size_max * (size_t) n_stream;
                }
            }
            size_t target_group_bytes = k_target_max_group_bytes;
            const size_t buft_max = ggml_backend_buft_get_max_size(buft);
            if (buft_max >= 64u * 1024u * 1024u) {
                target_group_bytes = std::min(target_group_bytes, buft_max / 2);
            }
            size_t desired_groups = 1;
            if (total_full_bytes > k_min_group_full_bytes) {
                const size_t floor_groups = (total_full_bytes + k_min_group_full_bytes - 1) / k_min_group_full_bytes;
                desired_groups = std::min(floor_groups, k_base_groups_per_buft);
            }
            if (total_full_bytes > target_group_bytes) {
                const size_t size_groups = (total_full_bytes + target_group_bytes - 1) / target_group_bytes;
                desired_groups = std::max(desired_groups, size_groups);
            }
            const size_t n_groups = std::min(idx_list.size(), std::min(desired_groups, k_abs_max_groups_per_buft));
            for (size_t g = 0; g < n_groups; ++g) {
                const size_t b = (g * idx_list.size()) / n_groups;
                const size_t e = ((g + 1) * idx_list.size()) / n_groups;
                kv_storage_group grp;
                grp.buft = buft;
                grp.layer_indices.assign(idx_list.begin() + b, idx_list.begin() + e);
                storage_groups.push_back(std::move(grp));
            }
        }

        n_pages_alloc = 0;
        kv_size_alloc = 0;
        if (!resize_storage(n_pages_min)) {
            throw std::runtime_error("failed to allocate initial paged kv cache buffer");
        }
        // Constructor allocation is baseline, not a runtime grow event.
        stat_grow_count = 0;
        stat_peak_pages = n_pages_alloc;

        const size_t memory_size_k = size_k_bytes();
        const size_t memory_size_v = size_v_bytes();
        const double scale_full    = kv_size_alloc > 0 ? (double) kv_size_max / (double) kv_size_alloc : 1.0;

        LLAMA_LOG_INFO("%s: paged KV enabled: page_size = %u, pages = %u/%u (%u/%u cells, %zu groups), "
                "initial = %7.2f MiB (full %7.2f MiB), K (%s): %7.2f MiB, V (%s): %7.2f MiB\n",
                __func__, page_size, n_pages_alloc, n_pages_max, kv_size_alloc, kv_size_max, storage_groups.size(),
                (float)(memory_size_k + memory_size_v) / (1024.0f * 1024.0f),
                (float)((memory_size_k + memory_size_v) * scale_full) / (1024.0f * 1024.0f),
                ggml_type_name(type_k), (float)memory_size_k / (1024.0f * 1024.0f),
                ggml_type_name(type_v), (float)memory_size_v / (1024.0f * 1024.0f));
    } else {
        // allocate tensors and initialize the buffers to avoid NaNs in the padding
        for (auto & [buft, ctx] : ctx_map) {
            ggml_backend_buffer_t buf;
            if (hparams.no_alloc) {
                buf = ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0); // dummy buffer
                for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
                    t->buffer = buf; // set dummy buffer for KV cache so that the backend scheduler won't try to allocate it
                }
            } else {
                buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft); // real buffer
            }
            if (!buf) {
                throw std::runtime_error("failed to allocate buffer for kv cache");
            }

            LLAMA_LOG_INFO("%s: %10s KV buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);

            ggml_backend_buffer_clear(buf, 0);
            ctxs_bufs.push_back({ buft, std::move(ctx), ggml_backend_buffer_ptr(buf) });
        }

        {
            const size_t memory_size_k = size_k_bytes();
            const size_t memory_size_v = size_v_bytes();

            LLAMA_LOG_INFO("%s: size = %7.2f MiB (%6u cells, %3d layers, %2u/%u seqs), K (%s): %7.2f MiB, V (%s): %7.2f MiB\n", __func__,
                    (float)(memory_size_k + memory_size_v) / (1024.0f * 1024.0f), kv_size, (int) layers.size(), n_seq_max, n_stream,
                    ggml_type_name(type_k), (float)memory_size_k / (1024.0f * 1024.0f),
                    ggml_type_name(type_v), (float)memory_size_v / (1024.0f * 1024.0f));
        }
    }

    const bool attn_rot_disable = kv_cfg.attn_rot_disable;
    if (attn_rot_disable) {
        LLAMA_LOG_WARN("%s: attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)\n", __func__);
        if (type_k == GGML_TYPE_TQ4_0 || type_k == GGML_TYPE_TQ3_0 ||
            type_v == GGML_TYPE_TQ4_0 || type_v == GGML_TYPE_TQ3_0) {
            LLAMA_LOG_WARN("%s: TurboQuant KV cache (%s/%s) uses Gaussian Lloyd-Max N(0,1) codebooks and expects Hadamard rotation; accuracy may degrade with LLAMA_ATTN_ROT_DISABLE\n",
                    __func__, ggml_type_name(type_k), ggml_type_name(type_v));
        }
    }

    attn_rot_k =
        allow_attn_rot &&
        !attn_rot_disable &&
        n_embd_head_k_all > 0 &&
        ggml_is_quantized(type_k) &&
        hparams.n_embd_head_k() % 64 == 0;

    // always create Hadamard rotation tensors for DeepSeek V3.2 DSA lightning indexer
    if (allow_attn_rot && model.arch == LLM_ARCH_DEEPSEEK32 && hparams.n_embd_head_k_full == hparams.indexer_head_size) {
        attn_rot_k = true;
    }

    attn_rot_v =
        allow_attn_rot &&
        !attn_rot_disable &&
        n_embd_head_v_all > 0 &&
        ggml_is_quantized(type_v) &&
        hparams.n_embd_head_v() % 64 == 0;

    LLAMA_LOG_INFO("%s: attn_rot_k = %d, n_embd_head_k_all = %d\n", __func__, attn_rot_k, n_embd_head_k_all);
    LLAMA_LOG_INFO("%s: attn_rot_v = %d, n_embd_head_k_all = %d\n", __func__, attn_rot_v, n_embd_head_v_all);

    // pre-compute the haramard matrices and keep them in host memory
    // TODO: in the future, we can make copies in the backend buffers to avoid host -> device transfers
    if (attn_rot_k || attn_rot_v) {
        for (int64_t n = 64; n <= std::max(n_embd_head_k_all, n_embd_head_v_all); n *= 2) {
            attn_rot_hadamard[n] = std::vector<float>(n*n);

            ggml_init_params params = {
                /* .mem_size   = */ 1*ggml_tensor_overhead(),
                /* .mem_buffer = */ nullptr,
                /* .no_alloc   = */ true,
            };

            ggml_context_ptr ctx { ggml_init(params) };

            ggml_tensor * tmp = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, n);
            tmp->data = attn_rot_hadamard[n].data();

            ggml_gen_hadamard(tmp);
        }
    }

    debug = kv_cfg.kv_cache_debug;
}

llama_kv_cache::~llama_kv_cache() {
    teardown_flash_streamer_files();
}

void llama_kv_cache::clear(bool data) {
    ++clear_gen;
    record_edit(-1, 0);
    n_pages_reserved = 0;

    last_tree_cells.clear();
    last_tree_seq_id = -1;
    last_tree_anchor = -1;

    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].reset();
        v_heads[s] = 0;
    }

    sc_info.ssrc.clear();
    sc_info.sdst.clear();

    if (flash_streaming) {
        if (sync_cb) {
            sync_cb();
        }
        if (flash_streamer) {
            try {
                flash_streamer->reset_backing_storage();
            } catch (const std::exception & e) {
                LLAMA_LOG_WARN("%s: reset_backing_storage failed during clear: %s (falling back to invalidate_slots)\n",
                        __func__, e.what());
                flash_streamer->invalidate_slots();
            }
        }
        if (paged_enabled && n_pages_alloc != n_pages_min) {
            resize_storage(n_pages_min);
        }
        if (data) {
            if (stream_buf_k) {
                ggml_backend_buffer_clear(stream_buf_k.get(), 0);
            }
            if (stream_buf_v) {
                ggml_backend_buffer_clear(stream_buf_v.get(), 0);
            }
        }
        return;
    }

    if (paged_enabled) {
        if (evicted) {
            return;
        }
        bool shrunk = false;
        if (n_pages_alloc > n_pages_min) {
            shrunk = resize_storage(n_pages_min);
        }
        if (!shrunk && data && !hparams.no_alloc) {
            if (sync_cb) {
                sync_cb();
            }
            for (auto & g : storage_groups) {
                if (g.buf) {
                    g.buf.clear();
                }
            }
        }
        return;
    }

    if (data) {
        if (sync_cb) {
            sync_cb();
        }
        for (auto & entry : ctxs_bufs) {
            if (entry.buf) {
                ggml_backend_buffer_clear(entry.buf.get(), 0);
            }
        }
    }
}

void llama_kv_cache::set_sync_cb(sync_cb_t cb) {
    sync_cb = std::move(cb);
}

size_t llama_kv_cache::trim() {
    n_pages_reserved = 0;
    if (!paged_enabled || evicted || !sc_info.empty() || get_has_shift()) {
        return 0;
    }
    compact_pages();
    return reclaim_trailing_pages(/*min_free_pages_to_shrink=*/ 1);
}

bool llama_kv_cache::reserve(uint32_t min_cells) {
    if (!paged_enabled || min_cells == 0 || kv_size_max == 0 || page_size == 0) {
        return true;
    }
    if (evicted || in_prepare) {
        return false;
    }
    const uint32_t clamped_cells = std::min(min_cells, kv_size_max);
    const uint32_t needed_pages  = std::min(n_pages_max, std::max(n_pages_min, (clamped_cells - 1u) / page_size + 1u));
    if (needed_pages <= n_pages_alloc) {
        if (needed_pages > n_pages_min) {
            n_pages_reserved = std::max(n_pages_reserved, needed_pages);
        }
        return true;
    }
    if (!resize_storage(needed_pages)) {
        return false;
    }
    if (n_pages_alloc > n_pages_min) {
        n_pages_reserved = std::max(n_pages_reserved, n_pages_alloc);
    }
    return true;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    if (flash_streaming) {
        if (stream_buf_k) {
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(stream_buf_k.get());
            ret[buft] += ggml_backend_buffer_get_size(stream_buf_k.get());
        }
        if (stream_buf_v) {
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(stream_buf_v.get());
            ret[buft] += ggml_backend_buffer_get_size(stream_buf_v.get());
        }
        return ret;
    }
    if (paged_enabled) {
        for (const auto & g : storage_groups) {
            if (!g.buf) {
                continue;
            }
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(g.buf.get());
            if (hparams.no_alloc) {
                GGML_ASSERT(ggml_backend_buffer_get_base(g.buf.get()) == nullptr);
                ret[buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(g.ctx.get(), buft);
            } else {
                ret[buft] += g.buf.size();
            }
        }
        return ret;
    }

    for (const auto & entry : ctxs_bufs) {
        if (!entry.buf) {
            continue;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(entry.buf.get());

        if (hparams.no_alloc) {
            GGML_ASSERT(ggml_backend_buffer_get_base(entry.buf.get()) == nullptr);
            ret[buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(entry.ctx.get(), buft);
        } else {
            // GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) != nullptr); // multi_buffer does not have a defined base
            ret[buft] += ggml_backend_buffer_get_size(entry.buf.get());
        }
    }

    return ret;
}

size_t llama_kv_cache::release_buffers() {
    last_tree_cells.clear();
    last_tree_seq_id = -1;
    last_tree_anchor = -1;

    if (hparams.no_alloc || evicted) {
        return 0;
    }

    if (sync_cb) {
        sync_cb();
    }

    size_t freed = 0;
    if (flash_streaming.load(std::memory_order_acquire)) {
        freed += stream_backend_bytes();
        freed += flash_streaming_host_bytes();
        flash_streaming.store(false, std::memory_order_release);
        teardown_flash_streamer_files();
        stream_buf_k.reset();
        stream_ctx_k.reset();
        stream_buf_v.reset();
        stream_ctx_v.reset();
        stream_k = nullptr;
        stream_v = nullptr;
        stream_k_view = nullptr;
        stream_v_view = nullptr;

        if (paged_enabled) {
            for (auto & g : storage_groups) {
                g.buf.reset();
                g.ctx.reset();
            }
            for (auto & layer : layers) {
                layer.k = nullptr;
                layer.v = nullptr;
                layer.k_stream.clear();
                layer.v_stream.clear();
            }
            n_pages_alloc = 0;
            kv_size_alloc = 0;
        } else {
            for (size_t i = 0; i < layers.size() && i < stream_orig_layers.size(); ++i) {
                layers[i].k        = stream_orig_layers[i].k;
                layers[i].v        = stream_orig_layers[i].v;
                layers[i].k_stream = stream_orig_layers[i].k_stream;
                layers[i].v_stream = stream_orig_layers[i].v_stream;
            }
            stream_orig_layers.clear();
            for (auto & entry : ctxs_bufs) {
                if (entry.ctx) {
                    for (ggml_tensor * t = ggml_get_first_tensor(entry.ctx.get()); t != nullptr; t = ggml_get_next_tensor(entry.ctx.get(), t)) {
                        t->data   = nullptr;
                        t->buffer = nullptr;
                    }
                }
                entry.buf.reset();
            }
        }

        evicted = true;
        clear(false);
        ++buf_gen;
        ++storage_gen;

        LLAMA_LOG_INFO("%s: released flash-streaming KV buffers (%.2f MiB freed)\n", __func__, freed / 1024.0 / 1024.0);
        return freed;
    }

    if (paged_enabled) {
        for (auto & g : storage_groups) {
            if (g.buf) {
                freed += g.buf.size();
                if (g.ctx) {
                    for (ggml_tensor * t = ggml_get_first_tensor(g.ctx.get()); t != nullptr; t = ggml_get_next_tensor(g.ctx.get(), t)) {
                        t->data   = nullptr;
                        t->buffer = nullptr;
                    }
                }
                g.buf.reset();
            }
            g.ctx.reset();
        }
        for (auto & layer : layers) {
            layer.k = nullptr;
            layer.v = nullptr;
            layer.k_stream.clear();
            layer.v_stream.clear();
        }
        n_pages_alloc = 0;
        kv_size_alloc = 0;
        evicted = true;
        clear(false);
        ++buf_gen;
        ++storage_gen;

        LLAMA_LOG_INFO("%s: released paged KV buffers (%.2f MiB freed)\n", __func__, freed / 1024.0 / 1024.0);
        return freed;
    }

    for (auto & entry : ctxs_bufs) {
        if (entry.buf) {
            freed += ggml_backend_buffer_get_size(entry.buf.get());
            for (ggml_tensor * t = ggml_get_first_tensor(entry.ctx.get()); t != nullptr; t = ggml_get_next_tensor(entry.ctx.get(), t)) {
                t->data   = nullptr;
                t->buffer = nullptr;
            }
            entry.buf.reset();
        }
    }

    clear(false);
    evicted = true;
    ++buf_gen;
    ++storage_gen;

    LLAMA_LOG_INFO("%s: released KV buffers (%.2f MiB freed)\n", __func__, freed / 1024.0 / 1024.0);
    return freed;
}

bool llama_kv_cache::ensure_buffers() {
    if (!evicted || hparams.no_alloc) {
        return true;
    }

    if (paged_enabled) {
        if (!resize_storage(n_pages_min)) {
            LLAMA_LOG_ERROR("%s: failed to reallocate paged KV buffers\n", __func__);
            return false;
        }
        evicted = false;
        ++buf_gen;
        LLAMA_LOG_INFO("%s: reallocated paged KV buffers (%.2f MiB, %u pages)\n",
                __func__, total_size() / 1024.0 / 1024.0, n_pages_alloc);
        return true;
    }

    for (auto & entry : ctxs_bufs) {
        if (!entry.buf) {
            ggml_backend_buffer_t new_buf = ggml_backend_alloc_ctx_tensors_from_buft(entry.ctx.get(), entry.buft);
            if (!new_buf) {
                LLAMA_LOG_ERROR("%s: failed to reallocate KV buffer for %s\n", __func__, ggml_backend_buft_name(entry.buft));
                for (auto & prev : ctxs_bufs) {
                    for (ggml_tensor * t = ggml_get_first_tensor(prev.ctx.get()); t != nullptr; t = ggml_get_next_tensor(prev.ctx.get(), t)) {
                        t->data   = nullptr;
                        t->buffer = nullptr;
                    }
                    prev.buf.reset();
                }
                return false;
            }
            ggml_backend_buffer_clear(new_buf, 0);
            entry.buf.reset(new_buf);
        }
    }

    evicted = false;
    ++buf_gen;
    ++storage_gen;

    LLAMA_LOG_INFO("%s: reallocated KV buffers (%.2f MiB)\n", __func__, total_size() / 1024.0 / 1024.0);
    return true;
}

bool llama_kv_cache::is_evicted() const {
    return evicted;
}

uint64_t llama_kv_cache::buffer_generation() const {
    return buf_gen + storage_gen;
}

uint64_t llama_kv_cache::clear_generation() const {
    return clear_gen;
}

uint32_t llama_kv_cache::get_used_cells_max_p1() const {
    uint32_t max_p1 = 0;
    for (uint32_t s = 0; s < n_stream; ++s) {
        max_p1 = std::max(max_p1, v_cells[s].used_max_p1());
    }
    return max_p1;
}

llama_memory_context_ptr llama_kv_cache::init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) {
    GGML_UNUSED(embd_all);

    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = n_stream == 1 ? balloc.split_simple(n_ubatch) : balloc.split_equal(n_ubatch, true);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos = prepare(ubatches);
        if (sinfos.empty()) {
            break;
        }

        return std::make_unique<llama_kv_cache_context>(
                this, std::move(sinfos), std::move(ubatches));
    } while (false);

    return std::make_unique<llama_kv_cache_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_kv_cache::init_full() {
    return std::make_unique<llama_kv_cache_context>(this);
}

llama_memory_context_ptr llama_kv_cache::init_update(llama_context * lctx, bool optimize) {
    GGML_UNUSED(optimize);

    const bool do_shift = get_has_shift();
    // Validate every component before applying a composite update. A streaming
    // cache first needs the restore step in update() to test its capabilities.
    if (do_shift && !is_flash_streaming() && !get_can_shift()) {
        LLAMA_LOG_ERROR("%s: the current KV cache / model configuration does not support K-shift\n", __func__);
        return std::make_unique<llama_kv_cache_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }

    // A sibling can fail before this component is applied. Keep its copies queued until then.
    return std::make_unique<llama_kv_cache_context>(this, lctx, do_shift, !sc_info.empty());
}

// Callers synchronize pending backend writes before copying.
void llama_kv_cache::apply_stream_copies() {
    assert(n_stream > 1 && "stream copy should never happen with a single stream");

    const size_t n_copy = sc_info.ssrc.size();

    for (size_t i = 0; i < n_copy; ++i) {
        const auto ssrc = sc_info.ssrc[i];
        const auto sdst = sc_info.sdst[i];

        assert(ssrc < n_stream);
        assert(sdst < n_stream);

        LLAMA_LOG_DEBUG("%s: copying KV buffer: stream %d to stream %d\n", __func__, ssrc, sdst);

        assert(ssrc != sdst);

        for (uint32_t il = 0; il < layers.size(); ++il) {
            const auto & layer = layers[il];

            ggml_backend_tensor_copy(layer.k_stream[ssrc], layer.k_stream[sdst]);

            if (layer.v_stream[ssrc]) {
                ggml_backend_tensor_copy(layer.v_stream[ssrc], layer.v_stream[sdst]);
            }
        }
    }

    // A later shift failure must not replay an already completed chain of copies.
    sc_info.ssrc.clear();
    sc_info.sdst.clear();
}

bool llama_kv_cache::update(llama_context * lctx, bool do_shift) {
    auto * sched = lctx->get_sched();

    if (!sc_info.empty()) {
        lctx->sync_backends_no_perf();
        apply_stream_copies();
        record_edit(-1, 0);
    }

    if (do_shift) {
        if (flash_streaming.load(std::memory_order_acquire)) {
            LLAMA_LOG_WARN("%s: K-shift requested during active Flash KV streaming; migrating KV back to RAM first\n", __func__);
            if (!disable_flash_streaming()) {
                LLAMA_LOG_ERROR("%s: failed to restore Flash KV before K-shift; aborting shift without clearing shift flags\n", __func__);
                return false;
            }
        }
        if (!get_can_shift()) {
            LLAMA_LOG_ERROR("%s: the current KV cache / model configuration does not support K-shift\n", __func__);
            return false;
        }

        LLAMA_LOG_DEBUG("%s: applying K-shift\n", __func__);

        // The base component of an all-SWA model has cells but no key tensors.
        if (!layers.empty() && hparams.rope_type != LLAMA_ROPE_TYPE_NONE) {
            ggml_backend_sched_reset(sched);

            auto * res = lctx->get_gf_res_reserve();

            res->reset();

            auto * gf = build_graph_shift(res, lctx);
            if (!ggml_backend_sched_alloc_graph(sched, gf)) {
                LLAMA_LOG_ERROR("%s: failed to allocate compute graph for K-shift\n", __func__);
                return false;
            }

            res->set_inputs(nullptr);

            if (lctx->graph_compute(gf, false) != GGML_STATUS_SUCCESS) {
                LLAMA_LOG_ERROR("%s: failed to compute K-shift\n", __func__);
                return false;
            }
        }

        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];

            cells.reset_shift();
        }
        record_edit(-1, 0);
    }

    if (paged_enabled) {
        reclaim_trailing_pages(/*min_free_pages_to_shrink=*/ 2);
    }

    // Copy-only and no-op components of a composite update also succeed.
    return !evicted;
}

bool llama_kv_cache::get_can_shift() const {
    if (flash_streaming.load(std::memory_order_acquire)) {
        return false;
    }
    // Attention-sink SWA relies on fixed sink positions [0, n_swa_sink); shifting KV positions
    // would corrupt sink RoPE coordinates and move tokens across the sink boundary.
    if (n_swa_sink > 0) {
        return false;
    }
    // Step35 uses per-layer RoPE dims; K-shift assumes a single global n_rot.
    if (model.arch == LLM_ARCH_STEP35) {
        return false;
    }
    if (hparams.n_pos_per_embd() > 1) {
        return false;
    }
    return true;
}

uint32_t llama_kv_cache::get_size() const {
    const auto & cells = v_cells[seq_to_stream[0]];

    return cells.size();
}

uint32_t llama_kv_cache::get_alloc_size() const {
    return paged_enabled ? kv_size_alloc : get_size();
}

bool llama_kv_cache::is_paged() const {
    return paged_enabled;
}

uint32_t llama_kv_cache::get_page_size() const {
    return page_size;
}

uint32_t llama_kv_cache::get_n_pages_alloc() const {
    return n_pages_alloc;
}

uint32_t llama_kv_cache::get_n_pages_max() const {
    return n_pages_max;
}

uint64_t llama_kv_cache::get_storage_gen() const {
    return storage_gen + buf_gen;
}

static uint32_t llama_kv_growth_quantum_cells(uint32_t cells) {
    // Keep exact page-level allocation up to 2K cells (zero RAM overshoot on short chats),
    // then step growth quanta geometrically with bounded worst-case overshoot (<= 25% at 2K..16K,
    // <= 6.25% at 1M) so unknown-length streaming avoids O(N^2) linear 256-cell resize storms
    // while preserving exact page boundaries at 2K / 4K / 8K / 16K / 64K / 256K / 512K / 1M.
    if (cells <= 2048u) {
        return 0u;
    }
    if (cells <= 4096u) {
        return 512u;
    }
    if (cells <= 8192u) {
        return 1024u;
    }
    if (cells <= 16384u) {
        return 2048u;
    }
    if (cells <= 65536u) {
        return 4096u;
    }
    if (cells <= 262144u) {
        return 16384u;
    }
    if (cells <= 524288u) {
        return 32768u;
    }
    return 65536u;
}

bool llama_kv_cache::ensure_capacity_for_cells(uint32_t required_cells) {
    if (evicted && !ensure_buffers()) {
        return false;
    }
    if (!paged_enabled) {
        return required_cells <= get_size();
    }
    if (required_cells > kv_size_max) {
        LLAMA_LOG_ERROR("%s: required_cells = %u exceeds kv_size_max = %u\n", __func__, required_cells, kv_size_max);
        return false;
    }
    const uint32_t needed_pages = std::max(n_pages_min, (required_cells + page_size - 1) / page_size);
    if (needed_pages <= n_pages_alloc) {
        return true;
    }
    uint32_t target_pages = needed_pages;
    const uint32_t growth_quantum_cells = llama_kv_growth_quantum_cells(required_cells);
    if (growth_quantum_cells > 0u && page_size < growth_quantum_cells) {
        const uint32_t quantum_pages = std::max(1u, growth_quantum_cells / page_size);
        target_pages = std::min(n_pages_max, ((needed_pages + quantum_pages - 1) / quantum_pages) * quantum_pages);
    }
    if (resize_storage(target_pages)) {
        return true;
    }
    if (!evicted && target_pages > needed_pages) {
        LLAMA_LOG_WARN("%s: quantized paged KV resize to %u pages failed; retrying exact %u pages\n",
                __func__, target_pages, needed_pages);
        return resize_storage(needed_pages);
    }
    return false;
}

bool llama_kv_cache::ensure_capacity_for_restore(uint32_t cell_count) {
    if (evicted) {
        return false;
    }
    if (!paged_enabled) {
        return cell_count <= get_size();
    }
    if (cell_count > kv_size_max) {
        LLAMA_LOG_ERROR("%s: cell_count = %u exceeds kv_size_max = %u\n", __func__, cell_count, kv_size_max);
        return false;
    }
    const uint32_t needed_pages = std::max(n_pages_min, (cell_count + page_size - 1) / page_size);
    if (needed_pages <= n_pages_alloc) {
        // Reuse existing paged allocation in-place unless massively oversized (> 2x + >= 64 spare pages).
        if (n_pages_alloc > needed_pages * 2 && (n_pages_alloc - needed_pages) >= 64) {
            return resize_storage(needed_pages, needed_pages <= n_pages_min ? 0u : cell_count);
        }
        return true;
    }
    uint32_t target_pages = needed_pages;
    const uint32_t growth_quantum_cells = llama_kv_growth_quantum_cells(cell_count);
    if (growth_quantum_cells > 0u && page_size < growth_quantum_cells) {
        const uint32_t quantum_pages = std::max(1u, growth_quantum_cells / page_size);
        target_pages = std::min(n_pages_max, ((needed_pages + quantum_pages - 1) / quantum_pages) * quantum_pages);
    }
    if (resize_storage(target_pages, cell_count)) {
        return true;
    }
    if (!evicted && target_pages > needed_pages) {
        LLAMA_LOG_WARN("%s: quantized paged KV restore resize to %u pages failed; retrying exact %u pages\n",
                __func__, target_pages, needed_pages);
        return resize_storage(needed_pages, cell_count);
    }
    return false;
}

bool llama_kv_cache::ensure_capacity_for_sinfo(const slot_info & sinfo) {
    if (!paged_enabled) {
        return true;
    }
    uint32_t max_cell_p1 = 0;
    for (uint32_t s = 0; s < n_stream; ++s) {
        max_cell_p1 = std::max(max_cell_p1, v_cells[s].used_max_p1());
    }
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        for (uint32_t idx : sinfo.idxs[s]) {
            max_cell_p1 = std::max(max_cell_p1, idx + 1);
        }
    }
    return ensure_capacity_for_cells(max_cell_p1);
}

bool llama_kv_cache::ensure_capacity_for_sinfos(const slot_info_vec_t & sinfos) {
    if (!paged_enabled) {
        return true;
    }
    uint32_t max_cell_p1 = 0;
    for (uint32_t s = 0; s < n_stream; ++s) {
        max_cell_p1 = std::max(max_cell_p1, v_cells[s].used_max_p1());
    }
    for (const auto & sinfo : sinfos) {
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            for (uint32_t idx : sinfo.idxs[s]) {
                max_cell_p1 = std::max(max_cell_p1, idx + 1);
            }
        }
    }
    return ensure_capacity_for_cells(max_cell_p1);
}

bool llama_kv_cache::can_compact_preserving_pos() const {
    if (!paged_enabled) {
        return true;
    }

    const uint32_t n_pad_cur = std::max(n_pad, 256u);
    std::vector<uint32_t> stream_compacted_used(n_stream, 0);
    std::vector<llama_pos> stream_max_pos(n_stream, -1);
    uint32_t max_compacted_used_p1 = 0;

    for (uint32_t s = 0; s < n_stream; ++s) {
        const auto & cells = v_cells[s];
        uint32_t dst_p = 0;
        for (uint32_t p = 0; p < n_pages_alloc; ++p) {
            const uint32_t c0 = p * page_size;
            const uint32_t c1 = std::min(kv_size_alloc, c0 + page_size);
            uint32_t last_in_page = 0;
            bool occupied = false;
            for (uint32_t c = c0; c < c1; ++c) {
                if (!cells.is_empty(c)) {
                    occupied = true;
                    last_in_page = (c - c0) + 1;
                    stream_max_pos[s] = std::max(stream_max_pos[s], cells.pos_get(c));
                }
            }
            if (occupied) {
                stream_compacted_used[s] = dst_p * page_size + last_in_page;
                ++dst_p;
            }
        }
        max_compacted_used_p1 = std::max(max_compacted_used_p1, stream_compacted_used[s]);
    }

    const uint32_t new_pages = std::max(n_pages_min, (max_compacted_used_p1 + page_size - 1) / page_size);
    const uint32_t new_cap   = std::min(kv_size_max, new_pages * page_size);

    for (uint32_t s = 0; s < n_stream; ++s) {
        if (stream_max_pos[s] < 0) {
            continue;
        }
        const uint32_t stream_n_kv = std::min(new_cap, std::max(n_pad_cur, GGML_PAD(stream_compacted_used[s], n_pad_cur)));
        if (stream_n_kv <= (uint32_t) stream_max_pos[s]) {
            return false;
        }
    }

    return true;
}

const llama_kv_cells & llama_kv_cache::get_cells(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    return v_cells[seq_to_stream[seq_id]];
}

uint32_t llama_kv_cache::get_n_stream() const {
    return n_stream;
}

bool llama_kv_cache::get_has_shift() const {
    bool result = false;

    for (uint32_t s = 0; s < n_stream; ++s) {
        result |= v_cells[s].get_has_shift();
    }

    return result;
}

ggml_type llama_kv_cache::type_k() const {
    return layers[0].k->type;
}

ggml_type llama_kv_cache::type_v() const {
    return layers.empty() || !layers[0].v ? GGML_TYPE_COUNT : layers[0].v->type;
}

std::vector<uint32_t> llama_kv_cache::get_layer_ids() const {
    std::vector<uint32_t> ids;
    ids.reserve(layers.size());
    for (const auto & layer : layers) {
        ids.push_back(layer.il);
    }
    return ids;
}

ggml_tensor * llama_kv_cache::get_k_storage(int32_t il) const {
    const auto it = map_layer_ids.find(il);
    if (it == map_layer_ids.end()) {
        return nullptr;
    }
    return layers[it->second].k;
}

size_t llama_kv_cache::total_size() const {
    if (flash_streaming) {
        return stream_backend_bytes();
    }
    size_t size = 0;

    if (paged_enabled) {
        for (const auto & g : storage_groups) {
            if (g.buf) {
                size += g.buf.size();
            }
        }
        return size;
    }

    for (const auto & entry : ctxs_bufs) {
        if (entry.buf) {
            size += ggml_backend_buffer_get_size(entry.buf.get());
        }
    }

    return size;
}

size_t llama_kv_cache::size_k_bytes() const {
    if (flash_streaming) {
        return stream_k ? ggml_nbytes(stream_k) : 0;
    }
    size_t size_k_bytes = 0;

    for (const auto & layer : layers) {
        size_k_bytes += layer.k ? ggml_nbytes(layer.k) : 0;
    }

    return size_k_bytes;
}

size_t llama_kv_cache::size_v_bytes() const {
    if (flash_streaming) {
        return stream_v ? ggml_nbytes(stream_v) : 0;
    }
    size_t size_v_bytes = 0;

    for (const auto & layer : layers) {
        size_v_bytes += layer.v ? ggml_nbytes(layer.v) : 0;
    }

    return size_v_bytes;
}

bool llama_kv_cache::resize_storage_group(
        kv_storage_group     & group,
        uint32_t               old_alloc_cells,
        uint32_t               new_alloc_cells,
        uint32_t               copy_cells,
        uint32_t               skip_zero_cells,
        std::vector<uint8_t> & staging,
        uint64_t             * out_copy_bytes) {
    const size_t n_group_layers = group.layer_indices.size();
    if (n_group_layers == 0) {
        return true;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ size_t(2u * (1 + n_stream) * n_group_layers * ggml_tensor_overhead()),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };

    ggml_context_ptr new_ctx(ggml_init(params));
    if (!new_ctx) {
        LLAMA_LOG_ERROR("%s: failed to create ggml context for paged kv group\n", __func__);
        return false;
    }

    struct new_layer_tensors {
        uint32_t ikv;
        ggml_tensor * k;
        ggml_tensor * v;
        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;
    };

    std::vector<new_layer_tensors> created;
    created.reserve(n_group_layers);

    for (uint32_t ikv : group.layer_indices) {
        const auto & layer = layers[ikv];

        ggml_tensor * k = layer.has_k ? ggml_new_tensor_3d(new_ctx.get(), type_k_cfg, layer.n_embd_k_gqa, new_alloc_cells, n_stream) : nullptr;
        ggml_tensor * v = layer.has_v ? ggml_new_tensor_3d(new_ctx.get(), type_v_cfg, layer.n_embd_v_gqa, new_alloc_cells, n_stream) : nullptr;

        if (k) {
            ggml_format_name(k, "cache_%sk_l%d", name_tag_str.c_str(), layer.il);
        }
        if (v) {
            ggml_format_name(v, "cache_%sv_l%d", name_tag_str.c_str(), layer.il);
        }

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;
        k_stream.reserve(n_stream);
        v_stream.reserve(n_stream);

        for (uint32_t s = 0; s < n_stream; ++s) {
            k_stream.push_back(k ? ggml_view_2d(new_ctx.get(), k, layer.n_embd_k_gqa, new_alloc_cells, k->nb[1], s * k->nb[2]) : nullptr);
            v_stream.push_back(v ? ggml_view_2d(new_ctx.get(), v, layer.n_embd_v_gqa, new_alloc_cells, v->nb[1], s * v->nb[2]) : nullptr);
        }

        created.push_back({ ikv, k, v, std::move(k_stream), std::move(v_stream) });
    }

    llama_physical::storage new_buf;
    ggml_backend_buffer_t raw_buf = nullptr;
    if (hparams.no_alloc) {
        raw_buf = ggml_backend_buft_alloc_buffer(group.buft, /*size =*/ 0);
        if (raw_buf) {
            for (ggml_tensor * t = ggml_get_first_tensor(new_ctx.get()); t != nullptr; t = ggml_get_next_tensor(new_ctx.get(), t)) {
                t->buffer = raw_buf;
            }
        }
    } else {
        if (physical_pool && new_alloc_cells > page_size) {
            const size_t need = ggml_backend_alloc_ctx_tensors_from_buft_size(new_ctx.get(), group.buft);
            new_buf.part = physical_pool->physical_kv(group.buft, need);
            if (new_buf.part) {
                raw_buf = new_buf.get();
                if (!llama_physical::bind(new_ctx.get(), raw_buf, new_buf.part->offset, need)) return false;
            }
        }
        if (!raw_buf) raw_buf = ggml_backend_alloc_ctx_tensors_from_buft(new_ctx.get(), group.buft);
    }

    if (!raw_buf) {
        LLAMA_LOG_ERROR("%s: failed to allocate paged KV buffer (%u cells, %zu layers, buft=%s)\n",
                __func__, new_alloc_cells, n_group_layers, ggml_backend_buft_name(group.buft));
        return false;
    }

    if (!new_buf.part) new_buf.owned.reset(raw_buf);

    if (!hparams.no_alloc) {
        if (!group.buf || old_alloc_cells == 0 || copy_cells == 0) {
            if (skip_zero_cells > 0 && !v_trans && n_stream == 1) {
                // Restore fast path: cells [0, skip_zero_cells) are about to be overwritten
                // directly from the state stream; only zero any trailing padding cells.
                const uint32_t zero_start = std::min(skip_zero_cells, new_alloc_cells);
                const uint32_t zero_cells = new_alloc_cells - zero_start;
                if (zero_cells > 0) {
                    for (const auto & item : created) {
                        const auto & old_layer = layers[item.ikv];
                        if (item.k) {
                            const size_t row_bytes = ggml_row_size(item.k->type, old_layer.n_embd_k_gqa);
                            kv_zero_tensor_bytes(item.k, (size_t) zero_start * row_bytes, (size_t) zero_cells * row_bytes, row_bytes, staging);
                        }
                        if (item.v) {
                            const size_t row_bytes = ggml_row_size(item.v->type, old_layer.n_embd_v_gqa);
                            kv_zero_tensor_bytes(item.v, (size_t) zero_start * row_bytes, (size_t) zero_cells * row_bytes, row_bytes, staging);
                        }
                    }
                }
            } else {
                new_buf.clear();
            }
        } else {
            uint64_t group_copy_bytes = 0;
            auto copy = [&](ggml_tensor * dst, size_t to, const ggml_tensor * src, size_t from,
                            size_t bytes, size_t unit) {
                llama_kv_copy_tensor_bytes(dst, to, src, from, bytes, unit, staging);
                if (new_buf.part && new_buf.part->owner->verify && bytes) {
                    std::vector<uint8_t> a(bytes), b(bytes);
                    ggml_backend_tensor_get(src, a.data(), from, bytes);
                    ggml_backend_tensor_get(dst, b.data(), to, bytes);
                    GGML_ASSERT(a == b);
                }
            };
            for (const auto & item : created) {
                const auto & old_layer = layers[item.ikv];

                if (item.k && old_layer.k) {
                    const size_t row_bytes  = ggml_row_size(item.k->type, old_layer.n_embd_k_gqa);
                    const size_t copy_bytes = (size_t) copy_cells * row_bytes;
                    const size_t zero_bytes = (size_t) (new_alloc_cells - copy_cells) * row_bytes;

                    for (uint32_t s = 0; s < n_stream; ++s) {
                        const size_t old_off = (size_t) s * old_alloc_cells * row_bytes;
                        const size_t new_off = (size_t) s * new_alloc_cells * row_bytes;
                        copy(item.k, new_off, old_layer.k, old_off, copy_bytes, row_bytes);
                        kv_zero_tensor_bytes(item.k, new_off + copy_bytes, zero_bytes, row_bytes, staging);
                        group_copy_bytes += copy_bytes;
                    }
                }

                if (item.v && old_layer.v) {
                    if (!v_trans) {
                        const size_t row_bytes  = ggml_row_size(item.v->type, old_layer.n_embd_v_gqa);
                        const size_t copy_bytes = (size_t) copy_cells * row_bytes;
                        const size_t zero_bytes = (size_t) (new_alloc_cells - copy_cells) * row_bytes;

                        for (uint32_t s = 0; s < n_stream; ++s) {
                            const size_t old_off = (size_t) s * old_alloc_cells * row_bytes;
                            const size_t new_off = (size_t) s * new_alloc_cells * row_bytes;
                            copy(item.v, new_off, old_layer.v, old_off, copy_bytes, row_bytes);
                            kv_zero_tensor_bytes(item.v, new_off + copy_bytes, zero_bytes, row_bytes, staging);
                            group_copy_bytes += copy_bytes;
                        }
                    } else {
                        const size_t el_size    = ggml_type_size(item.v->type);
                        const size_t copy_bytes = (size_t) copy_cells * el_size;
                        const size_t zero_bytes = (size_t) (new_alloc_cells - copy_cells) * el_size;

                        for (uint32_t s = 0; s < n_stream; ++s) {
                            for (uint32_t j = 0; j < old_layer.n_embd_v_gqa; ++j) {
                                const size_t old_off = ((size_t) s * old_layer.n_embd_v_gqa + j) * old_alloc_cells * el_size;
                                const size_t new_off = ((size_t) s * old_layer.n_embd_v_gqa + j) * new_alloc_cells * el_size;
                                copy(item.v, new_off, old_layer.v, old_off, copy_bytes, el_size);
                                kv_zero_tensor_bytes(item.v, new_off + copy_bytes, zero_bytes, el_size, staging);
                                group_copy_bytes += copy_bytes;
                            }
                        }
                    }
                }
            }
            if (new_buf.part && new_buf.part->owner->verify) {
                fprintf(stderr, "physical verified kv=%zu\n", size_t(group_copy_bytes));
            }
            if (out_copy_bytes) {
                *out_copy_bytes += group_copy_bytes;
            }
        }
    }

    // Commit new tensors for this group and IMMEDIATELY release the old buffer
    // before the next group allocates, keeping peak resize RAM spike at ~1/G.
    for (auto & item : created) {
        auto & layer   = layers[item.ikv];
        layer.k        = item.k;
        layer.v        = item.v;
        layer.k_stream = std::move(item.k_stream);
        layer.v_stream = std::move(item.v_stream);
    }

    group.buf = std::move(new_buf);
    group.ctx = std::move(new_ctx);

    return true;
}

bool llama_kv_cache::rollback_storage_group(
        kv_storage_group     & group,
        uint32_t               cur_alloc_cells,
        uint32_t               target_alloc_cells,
        uint32_t               copy_cells,
        std::vector<uint8_t> & staging) {
    // Fast path: try shrinking directly while old buffer is live.
    if (resize_storage_group(group, cur_alloc_cells, target_alloc_cells, copy_cells, /*skip_zero_cells=*/ 0, staging)) {
        return true;
    }

    // Under tight device/ION OOM, spill live [0, copy_cells) to temporary host memory,
    // FREE the larger grown group buffer first, then re-allocate the smaller original buffer.
    struct saved_layer_data {
        uint32_t             ikv;
        std::vector<uint8_t> k_data;
        std::vector<uint8_t> v_data;
    };

    std::vector<saved_layer_data> saved;
    if (!hparams.no_alloc && group.buf && copy_cells > 0) {
        saved.reserve(group.layer_indices.size());
        for (uint32_t ikv : group.layer_indices) {
            const auto & layer = layers[ikv];
            saved_layer_data sdata;
            sdata.ikv = ikv;

            if (layer.k) {
                const size_t row_bytes  = ggml_row_size(layer.k->type, layer.n_embd_k_gqa);
                const size_t copy_bytes = (size_t) copy_cells * row_bytes;
                sdata.k_data.resize(copy_bytes * n_stream);
                for (uint32_t s = 0; s < n_stream; ++s) {
                    const size_t off = (size_t) s * cur_alloc_cells * row_bytes;
                    ggml_backend_tensor_get(layer.k, sdata.k_data.data() + (size_t) s * copy_bytes, off, copy_bytes);
                }
            }
            if (layer.v) {
                if (!v_trans) {
                    const size_t row_bytes  = ggml_row_size(layer.v->type, layer.n_embd_v_gqa);
                    const size_t copy_bytes = (size_t) copy_cells * row_bytes;
                    sdata.v_data.resize(copy_bytes * n_stream);
                    for (uint32_t s = 0; s < n_stream; ++s) {
                        const size_t off = (size_t) s * cur_alloc_cells * row_bytes;
                        ggml_backend_tensor_get(layer.v, sdata.v_data.data() + (size_t) s * copy_bytes, off, copy_bytes);
                    }
                } else {
                    const size_t el_size    = ggml_type_size(layer.v->type);
                    const size_t copy_bytes = (size_t) copy_cells * el_size;
                    sdata.v_data.resize(copy_bytes * layer.n_embd_v_gqa * n_stream);
                    for (uint32_t s = 0; s < n_stream; ++s) {
                        for (uint32_t j = 0; j < layer.n_embd_v_gqa; ++j) {
                            const size_t src_off = ((size_t) s * layer.n_embd_v_gqa + j) * cur_alloc_cells * el_size;
                            const size_t dst_off = ((size_t) s * layer.n_embd_v_gqa + j) * copy_bytes;
                            ggml_backend_tensor_get(layer.v, sdata.v_data.data() + dst_off, src_off, copy_bytes);
                        }
                    }
                }
            }
            saved.push_back(std::move(sdata));
        }
    }

    // Release the grown buffer BEFORE allocating the smaller target buffer.
    for (uint32_t ikv : group.layer_indices) {
        layers[ikv].k = nullptr;
        layers[ikv].v = nullptr;
        layers[ikv].k_stream.clear();
        layers[ikv].v_stream.clear();
    }
    group.buf.reset();
    group.ctx.reset();

    if (!resize_storage_group(group, /*old_alloc_cells=*/ 0, target_alloc_cells, /*copy_cells=*/ 0, /*skip_zero_cells=*/ 0, staging)) {
        return false;
    }

    if (!hparams.no_alloc && !saved.empty()) {
        for (const auto & sdata : saved) {
            const auto & layer = layers[sdata.ikv];
            if (layer.k && !sdata.k_data.empty()) {
                const size_t row_bytes  = ggml_row_size(layer.k->type, layer.n_embd_k_gqa);
                const size_t copy_bytes = (size_t) copy_cells * row_bytes;
                for (uint32_t s = 0; s < n_stream; ++s) {
                    const size_t dst_off = (size_t) s * target_alloc_cells * row_bytes;
                    ggml_backend_tensor_set(layer.k, sdata.k_data.data() + (size_t) s * copy_bytes, dst_off, copy_bytes);
                }
            }
            if (layer.v && !sdata.v_data.empty()) {
                if (!v_trans) {
                    const size_t row_bytes  = ggml_row_size(layer.v->type, layer.n_embd_v_gqa);
                    const size_t copy_bytes = (size_t) copy_cells * row_bytes;
                    for (uint32_t s = 0; s < n_stream; ++s) {
                        const size_t dst_off = (size_t) s * target_alloc_cells * row_bytes;
                        ggml_backend_tensor_set(layer.v, sdata.v_data.data() + (size_t) s * copy_bytes, dst_off, copy_bytes);
                    }
                } else {
                    const size_t el_size    = ggml_type_size(layer.v->type);
                    const size_t copy_bytes = (size_t) copy_cells * el_size;
                    for (uint32_t s = 0; s < n_stream; ++s) {
                        for (uint32_t j = 0; j < layer.n_embd_v_gqa; ++j) {
                            const size_t src_off = ((size_t) s * layer.n_embd_v_gqa + j) * copy_bytes;
                            const size_t dst_off = ((size_t) s * layer.n_embd_v_gqa + j) * target_alloc_cells * el_size;
                            ggml_backend_tensor_set(layer.v, sdata.v_data.data() + src_off, dst_off, copy_bytes);
                        }
                    }
                }
            }
        }
    }

    return true;
}

bool llama_kv_cache::resize_storage(uint32_t new_n_pages, uint32_t skip_zero_cells) {
    GGML_ASSERT(paged_enabled);
    GGML_ASSERT(!in_prepare);
    GGML_ASSERT(new_n_pages >= n_pages_min && new_n_pages <= n_pages_max);

    const uint32_t old_n_pages     = n_pages_alloc;
    const uint32_t old_alloc_cells = kv_size_alloc;
    const uint32_t new_alloc_cells = std::min(kv_size_max, new_n_pages * page_size);
    GGML_ASSERT(new_alloc_cells % n_pad == 0);

    if (old_n_pages == new_n_pages && old_alloc_cells == new_alloc_cells) {
        return true;
    }

    if (flash_streaming) {
        if (old_n_pages > 0 && sync_cb) {
            sync_cb();
        }
        // Do NOT eagerly grow flash_streamer host staging to new_alloc_cells here:
        // Mode B2 (QSA block-sparse gather) keeps host staging <= 34 MiB all the way to 1M,
        // while Mode B1 (dense) grows host staging on demand in prefetch_layer_async/acquire_layer.
        if (flash_streamer && new_alloc_cells < old_alloc_cells) {
            flash_streamer->invalidate_tokens_all_layers(new_alloc_cells, old_alloc_cells - new_alloc_cells);
        }
        // All live KV tokens are safely persisted in flash_streamer's backing file, so release the old
        // staging buffers before allocating the new ones to eliminate a 2x (~1.06 GiB) peak ION spike at 1M.
        for (auto & layer : layers) {
            layer.k = nullptr;
            layer.v = nullptr;
            layer.k_stream.clear();
            layer.v_stream.clear();
        }
        stream_buf_k.reset();
        stream_ctx_k.reset();
        stream_buf_v.reset();
        stream_ctx_v.reset();
        stream_k      = nullptr;
        stream_v      = nullptr;
        stream_k_view = nullptr;
        stream_v_view = nullptr;

        ggml_context_ptr        new_ctx_k;
        ggml_backend_buffer_ptr new_buf_k;
        ggml_context_ptr        new_ctx_v;
        ggml_backend_buffer_ptr new_buf_v;
        ggml_tensor * new_k      = nullptr;
        ggml_tensor * new_v      = nullptr;
        ggml_tensor * new_k_view = nullptr;
        ggml_tensor * new_v_view = nullptr;
        if (!allocate_stream_staging(new_alloc_cells, stream_buft,
                new_ctx_k, new_buf_k, new_ctx_v, new_buf_v,
                new_k, new_v, new_k_view, new_v_view)) {
            LLAMA_LOG_ERROR("%s: failed to resize flash KV staging buffers (%u cells); rolling back to %u cells\n",
                    __func__, new_alloc_cells, old_alloc_cells);
            if (old_alloc_cells > 0 && allocate_stream_staging(old_alloc_cells, stream_buft,
                    new_ctx_k, new_buf_k, new_ctx_v, new_buf_v,
                    new_k, new_v, new_k_view, new_v_view)) {
                stream_ctx_k  = std::move(new_ctx_k);
                stream_buf_k  = std::move(new_buf_k);
                stream_ctx_v  = std::move(new_ctx_v);
                stream_buf_v  = std::move(new_buf_v);
                stream_k      = new_k;
                stream_v      = new_v;
                stream_k_view = new_k_view;
                stream_v_view = new_v_view;
                for (auto & layer : layers) {
                    layer.k = stream_k;
                    layer.v = stream_v;
                    layer.k_stream.assign(1, stream_k_view);
                    layer.v_stream.assign(1, stream_v_view);
                }
                ++storage_gen;
                ++buf_gen;
            } else {
                // Rollback also failed under double-OOM: clear allocated-page bookkeeping and bump
                // generations so graph_cache never references freed staging pointers and future
                // ensure_capacity_for_cells() calls always reallocate cleanly.
                n_pages_alloc = 0;
                kv_size_alloc = 0;
                ++storage_gen;
                ++buf_gen;
                std::lock_guard<std::mutex> lk(flash_streamer_mu);
                stream_backend_saved = 0;
            }
            return false;
        }
        stream_ctx_k  = std::move(new_ctx_k);
        stream_buf_k  = std::move(new_buf_k);
        stream_ctx_v  = std::move(new_ctx_v);
        stream_buf_v  = std::move(new_buf_v);
        stream_k      = new_k;
        stream_v      = new_v;
        stream_k_view = new_k_view;
        stream_v_view = new_v_view;
        for (auto & layer : layers) {
            layer.k = stream_k;
            layer.v = stream_v;
            layer.k_stream.assign(1, stream_k_view);
            layer.v_stream.assign(1, stream_v_view);
        }
        n_pages_alloc = new_n_pages;
        kv_size_alloc = new_alloc_cells;
        ++storage_gen;
        ++buf_gen;
        if (old_n_pages > 0) {
            if (new_n_pages > old_n_pages) {
                ++stat_grow_count;
                stat_peak_pages = std::max(stat_peak_pages, n_pages_alloc);
            } else if (new_n_pages < old_n_pages) {
                ++stat_shrink_count;
            }
        }
        // Every FA layer uses the same K/V shapes and backend as the staging layer.
        // Publish only the backend difference. Host buffers can grow between page resizes.
        const size_t backend_saved = (layers.size() - 1) * stream_backend_bytes();
        std::lock_guard<std::mutex> lk(flash_streamer_mu);
        stream_backend_saved = backend_saved;
        return true;
    }

    // Drain any in-flight async GPU / Hexagon DSP work before reading, copying, or freeing KV buffers.
    if (old_n_pages > 0 && sync_cb) {
        sync_cb();
    }

    uint32_t copy_cells = 0;
    if (skip_zero_cells == 0) {
        uint32_t max_used_p1 = 0;
        for (uint32_t s = 0; s < n_stream; ++s) {
            max_used_p1 = std::max(max_used_p1, v_cells[s].used_max_p1());
        }
        copy_cells = old_alloc_cells == 0 ? 0 : std::min({ old_alloc_cells, new_alloc_cells, max_used_p1 });
    }

    std::vector<uint8_t> staging;
    uint64_t total_copy_bytes = 0;

    for (size_t g = 0; g < storage_groups.size(); ++g) {
        if (!resize_storage_group(storage_groups[g], old_alloc_cells, new_alloc_cells, copy_cells, skip_zero_cells, staging, &total_copy_bytes)) {
            // Roll back already-resized groups back to old_alloc_cells if we were growing an existing cache.
            if (old_n_pages > 0 && old_alloc_cells > 0) {
                bool rollback_ok = true;
                for (size_t rb = 0; rb < g; ++rb) {
                    if (!rollback_storage_group(storage_groups[rb], new_alloc_cells, old_alloc_cells, copy_cells, staging)) {
                        rollback_ok = false;
                        break;
                    }
                }
                if (!rollback_ok) {
                    // Double-OOM during rollback: we cannot leave mixed layer shapes across groups,
                    // so cleanly evict all storage groups and clear cells so the cache transitions
                    // to a safe evicted state instead of terminating the process.
                    LLAMA_LOG_ERROR("%s: failed to roll back paged KV cache group after OOM; evicting cache to avoid mixed layer shapes\n", __func__);
                    for (auto & grp : storage_groups) {
                        if (grp.ctx) {
                            for (ggml_tensor * t = ggml_get_first_tensor(grp.ctx.get()); t != nullptr; t = ggml_get_next_tensor(grp.ctx.get(), t)) {
                                t->data   = nullptr;
                                t->buffer = nullptr;
                            }
                        }
                        grp.buf.reset();
                        grp.ctx.reset();
                    }
                    for (auto & layer : layers) {
                        layer.k = nullptr;
                        layer.v = nullptr;
                        layer.k_stream.clear();
                        layer.v_stream.clear();
                    }
                    n_pages_alloc = 0;
                    kv_size_alloc = 0;
                    evicted = true;
                    clear(false);
                    ++buf_gen;
                }
                ++storage_gen;
            } else {
                // Clean up partially allocated groups [0..g-1] when allocating from empty/evicted state.
                for (size_t rb = 0; rb < g; ++rb) {
                    for (uint32_t ikv : storage_groups[rb].layer_indices) {
                        layers[ikv].k = nullptr;
                        layers[ikv].v = nullptr;
                        layers[ikv].k_stream.clear();
                        layers[ikv].v_stream.clear();
                    }
                    storage_groups[rb].buf.reset();
                    storage_groups[rb].ctx.reset();
                }
            }
            return false;
        }
    }

    n_pages_alloc = new_n_pages;
    kv_size_alloc = new_alloc_cells;
    ++storage_gen;

    if (old_n_pages > 0) {
        stat_resize_copy_bytes += total_copy_bytes;
        stat_resize_copy_cells += copy_cells;
        if (new_n_pages > old_n_pages) {
            ++stat_grow_count;
            stat_peak_pages = std::max(stat_peak_pages, n_pages_alloc);
        } else if (new_n_pages < old_n_pages) {
            ++stat_shrink_count;
        }
        LLAMA_LOG_DEBUG("%s: paged KV resized %u -> %u pages (%u -> %u cells, %.2f MiB, gen=%llu)\n",
                __func__, old_n_pages, n_pages_alloc, old_alloc_cells, kv_size_alloc,
                (double) total_size() / (1024.0 * 1024.0), (unsigned long long) storage_gen);
    }

    return true;
}

size_t llama_kv_cache::compact_pages() {
    if (!paged_enabled || evicted || flash_streaming || in_prepare || !sc_info.empty() || get_has_shift() || n_pages_alloc <= n_pages_min) {
        return 0;
    }

    size_t total_moved = 0;
    bool synced = false;
    std::vector<uint8_t> staging;

    for (uint32_t s = 0; s < n_stream; ++s) {
        auto & cells = v_cells[s];

        // Build order-preserving left-slide plan: move non-empty pages into lower completely-empty pages.
        std::vector<std::pair<uint32_t, uint32_t>> moves; // (src_page, dst_page)
        uint32_t dst_p = 0;
        for (uint32_t p = 0; p < n_pages_alloc; ++p) {
            const uint32_t c0 = p * page_size;
            const uint32_t c1 = std::min(kv_size_alloc, c0 + page_size);
            bool occupied = false;
            for (uint32_t c = c0; c < c1; ++c) {
                if (!cells.is_empty(c)) {
                    occupied = true;
                    break;
                }
            }
            if (occupied) {
                if (p != dst_p) {
                    moves.emplace_back(p, dst_p);
                }
                ++dst_p;
            }
        }

        if (moves.empty()) {
            continue;
        }

        if (!synced && sync_cb) {
            sync_cb();
            synced = true;
        }

        for (const auto & [src_p, dst_p_cur] : moves) {
            const uint32_t src_c0 = src_p * page_size;
            const uint32_t dst_c0 = dst_p_cur * page_size;
            const uint32_t n_c    = std::min(page_size, kv_size_alloc - src_c0);

            if (!hparams.no_alloc) {
                for (const auto & layer : layers) {
                    if (layer.k) {
                        const size_t row_bytes = ggml_row_size(layer.k->type, layer.n_embd_k_gqa);
                        const size_t base_off  = (size_t) s * kv_size_alloc * row_bytes;
                        llama_kv_copy_tensor_bytes(layer.k, base_off + (size_t) dst_c0 * row_bytes,
                                             layer.k, base_off + (size_t) src_c0 * row_bytes,
                                             (size_t) n_c * row_bytes, row_bytes, staging);
                    }
                    if (layer.v) {
                        if (!v_trans) {
                            const size_t row_bytes = ggml_row_size(layer.v->type, layer.n_embd_v_gqa);
                            const size_t base_off  = (size_t) s * kv_size_alloc * row_bytes;
                            llama_kv_copy_tensor_bytes(layer.v, base_off + (size_t) dst_c0 * row_bytes,
                                                 layer.v, base_off + (size_t) src_c0 * row_bytes,
                                                 (size_t) n_c * row_bytes, row_bytes, staging);
                        } else {
                            const size_t el_size = ggml_type_size(layer.v->type);
                            for (uint32_t j = 0; j < layer.n_embd_v_gqa; ++j) {
                                const size_t row_base = ((size_t) s * layer.n_embd_v_gqa + j) * kv_size_alloc * el_size;
                                llama_kv_copy_tensor_bytes(layer.v, row_base + (size_t) dst_c0 * el_size,
                                                     layer.v, row_base + (size_t) src_c0 * el_size,
                                                     (size_t) n_c * el_size, el_size, staging);
                            }
                        }
                    }
                }
            }

            // Move cell metadata from [src_c0, src_c0 + n_c) -> [dst_c0, dst_c0 + n_c)
            auto tmp = cells.cp(src_c0, n_c);
            cells.set(dst_c0, tmp);
            for (uint32_t c = src_c0; c < src_c0 + n_c; ++c) {
                if (!cells.is_empty(c)) {
                    cells.rm(c);
                }
            }

            ++total_moved;
            ++stat_compact_pages;
        }

        v_heads[s] = 0;
    }

    return total_moved;
}

size_t llama_kv_cache::reclaim_trailing_pages(uint32_t min_free_pages_to_shrink) {
    if (min_free_pages_to_shrink <= 1u) {
        n_pages_reserved = 0;
    }
    if (!paged_enabled || evicted || in_prepare || !sc_info.empty() || get_has_shift()) {
        return 0;
    }

    uint32_t max_used_p1 = 0;
    for (uint32_t s = 0; s < n_stream; ++s) {
        max_used_p1 = std::max(max_used_p1, v_cells[s].used_max_p1());
    }

    uint32_t floor_pages = n_pages_min;
    if (min_free_pages_to_shrink >= 2u && n_pages_reserved > floor_pages) {
        floor_pages = std::min(n_pages_max, n_pages_reserved);
    }
    const uint32_t needed_pages = std::max(floor_pages, (max_used_p1 + page_size - 1) / page_size);
    if (needed_pages >= n_pages_alloc) {
        return 0;
    }

    const uint32_t free_pages = n_pages_alloc - needed_pages;
    uint32_t effective_min_free = min_free_pages_to_shrink;
    // Match the tiered quantized growth hysteresis on automatic reclaim paths
    // (min_free_pages_to_shrink >= 2) so speculative decode rollbacks or small seq_rm()
    // above 16K never trigger repeated shrink/grow thrashing. Explicit trim() passes 1
    // and still reclaims down to exact needed_pages.
    const uint32_t growth_quantum_cells = llama_kv_growth_quantum_cells(max_used_p1);
    if (min_free_pages_to_shrink >= 2u && growth_quantum_cells > 0u && page_size < growth_quantum_cells) {
        const uint32_t quantum_pages = std::max(1u, growth_quantum_cells / page_size);
        effective_min_free = std::max(effective_min_free, quantum_pages + 2u);
    }
    if (max_used_p1 > 0 && free_pages < effective_min_free) {
        return 0;
    }

    // A sublease shrinking leaves the parent DMA buffer mapped. Only
    // standalone allocations and confirmed whole-frame drops count here.
    auto exclusive = [&]() {
        if (flash_streaming) return stream_backend_bytes();
        size_t n = 0;
        for (const auto & g : storage_groups) n += g.buf.owned_bytes();
        return n;
    };
    const size_t bytes_before = physical_pool ? exclusive() : total_size();
    if (!resize_storage(needed_pages)) {
        return 0;
    }
    const size_t dropped = physical_pool && min_free_pages_to_shrink <= 1
            ? physical_pool->release_unused_frames() : 0;
    const size_t bytes_after = physical_pool ? exclusive() : total_size();
    return bytes_before + dropped > bytes_after ? bytes_before + dropped - bytes_after : 0;
}
