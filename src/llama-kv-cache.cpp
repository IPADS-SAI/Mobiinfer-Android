#include "llama-kv-cache.h"
#include "llama-moe-slot.h"
#include "llama-kv-kq-mask.h"

#include "llama-impl.h"
#include "llama-io.h"
#include "llama-model.h"
#include "llama-context.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>

static bool ggml_is_power_of_2(int n) {
    return (n & (n - 1)) == 0;
}

static void kv_copy_tensor_bytes(
              ggml_tensor * dst,
                   size_t   dst_off,
        const ggml_tensor * src,
                   size_t   src_off,
                   size_t   nbytes,
                   size_t   unit_bytes,
     std::vector<uint8_t> & staging) {
    if (nbytes == 0) {
        return;
    }
    if (dst->buffer && src->buffer &&
        ggml_backend_buffer_is_host(dst->buffer) &&
        ggml_backend_buffer_is_host(src->buffer)) {
        std::memmove((uint8_t *) dst->data + dst_off, (const uint8_t *) src->data + src_off, nbytes);
        return;
    }
    constexpr size_t k_max_chunk = 4u * 1024u * 1024u;
    const size_t align      = unit_bytes > 0 ? unit_bytes : 1u;
    const size_t chunk_step = std::max(align, (k_max_chunk / align) * align);
    size_t done = 0;
    while (done < nbytes) {
        const size_t chunk = std::min(nbytes - done, chunk_step);
        if (staging.size() < chunk) {
            staging.resize(chunk);
        }
        ggml_backend_tensor_get(src, staging.data(), src_off + done, chunk);
        ggml_backend_tensor_set(dst, staging.data(), dst_off + done, chunk);
        done += chunk;
    }
}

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
    assert(tensor->type == GGML_TYPE_F32);

    const int n = tensor->ne[0];

    assert(ggml_is_power_of_2(n));
    assert(tensor->ne[1] == n);
    assert(tensor->ne[2] == 1);
    assert(tensor->ne[3] == 1);

    std::vector<float> data_f32;

    float * data = (float *) tensor->data;

    if (tensor->type != GGML_TYPE_F32) {
        data_f32.resize(n*n);
        data = data_f32.data();
    }

    data[0*n + 0] = 1.0 / sqrtf(n);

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

    if (tensor->type != GGML_TYPE_F32) {
        ggml_quantize_chunk(tensor->type, data, tensor->data, 0, 1, n*n, nullptr);
    }
}

static ggml_tensor * ggml_mul_mat_aux(
        ggml_context * ctx,
        ggml_tensor * cur,
        ggml_tensor * rot) {
    const auto n = rot->ne[0];

    ggml_tensor * res;

    res = ggml_reshape_2d(ctx, cur, n, ggml_nelements(cur)/n);
    res = ggml_mul_mat   (ctx, rot, res);
    ggml_mul_mat_set_hint(res, GGML_HINT_SRC0_IS_HADAMARD);
    res = ggml_reshape_4d(ctx, res, cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3]);

    return res;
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

void llama_kv_cache::teardown_flash_streamer_files() {
    std::unique_ptr<llama_qwen4_kv_streamer> old_streamer;
    std::string old_path;
    {
        std::lock_guard<std::mutex> lk(flash_streamer_mu);
        if (flash_streamer) {
            const auto st = flash_streamer->get_stats();
            accum_stream_stats.prefetch_reqs      += st.prefetch_reqs;
            accum_stream_stats.prefetch_bytes     += st.prefetch_bytes;
            accum_stream_stats.prefetch_io_us     += st.prefetch_io_us;
            accum_stream_stats.acquire_stall_us   += st.acquire_stall_us;
            accum_stream_stats.append_bytes       += st.append_bytes;
            accum_stream_stats.qsa_gather_calls    += st.qsa_gather_calls;
            accum_stream_stats.qsa_gather_bytes    += st.qsa_gather_bytes;
            accum_stream_stats.qsa_gather_us       += st.qsa_gather_us;
            accum_stream_stats.qsa_pread_syscalls  += st.qsa_pread_syscalls;
            accum_stream_stats.qsa_cache_hits      += st.qsa_cache_hits;
            accum_stream_stats.qsa_cache_misses    += st.qsa_cache_misses;
            accum_stream_stats.qsa_cache_evictions += st.qsa_cache_evictions;
            accum_stream_stats.fdatasync_calls     += st.fdatasync_calls;
            accum_stream_stats.pwrite_syscalls     += st.pwrite_syscalls;
            accum_stream_stats.qsa_cache_bytes      = 0;
            old_streamer = std::move(flash_streamer);
        }
        qsa_cache_default_bytes     = 0;
        qsa_cache_env_disabled      = false;
        qsa_cache_pressure_released = false;
        stream_backend_saved        = 0;
        old_path = std::move(flash_backing_path);
        flash_backing_path.clear();
    }
    // Join worker thread and unlink backing file outside flash_streamer_mu.
    old_streamer.reset();
    if (!old_path.empty()) {
        std::remove(old_path.c_str());
    }
}

void llama_kv_cache::clear(bool data) {
    ++clear_gen;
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

bool llama_kv_cache::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    return seq_rm_cells(seq_id, p0, p1, /*allow_reclaim=*/ true);
}

bool llama_kv_cache::can_commit_tree(
        llama_seq_id seq_id,
        llama_pos    anchor_pos,
        const int32_t * path_nodes,
        int32_t      path_len) const {
    if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size() || path_nodes == nullptr || path_len <= 0) {
        return false;
    }
    if (evicted || last_tree_cells.empty() || last_tree_seq_id != seq_id || last_tree_anchor != anchor_pos) {
        return false;
    }
    const int32_t m = (int32_t) last_tree_cells.size();
    if (m > 8 || path_len > m) {
        return false;
    }
    for (int32_t k = 0; k < path_len; ++k) {
        const int32_t nid = path_nodes[k];
        if (nid < 0 || nid >= m) {
            return false;
        }
        if (k > 0 && nid <= path_nodes[k - 1]) {
            return false;
        }
    }
    return true;
}

bool llama_kv_cache::can_compact_tree() const {
    const bool do_flash_inval = flash_streaming.load(std::memory_order_acquire) && flash_streamer != nullptr;
    return !do_flash_inval && !get_has_shift() && get_alloc_size() > 0;
}

bool llama_kv_cache::can_compact_tree(
        llama_seq_id seq_id,
        const int32_t * path_nodes,
        int32_t      path_len) const {
    if (!can_compact_tree() || seq_id < 0 || (size_t) seq_id >= seq_to_stream.size() || path_nodes == nullptr || path_len <= 0) {
        return false;
    }
    const int32_t m = (int32_t) last_tree_cells.size();
    if (m <= 0 || path_len > m) {
        return false;
    }
    const uint32_t strm        = seq_to_stream[seq_id];
    const auto &   cells       = v_cells[strm];
    const uint32_t alloc_cells = get_alloc_size();
    for (int32_t k = 0; k < path_len; ++k) {
        const int32_t src_node = path_nodes[k];
        if (src_node < 0 || src_node >= m) {
            return false;
        }
        if (src_node == k) {
            continue;
        }
        const uint32_t src_c = last_tree_cells[src_node];
        const uint32_t dst_c = last_tree_cells[k];
        if (src_c >= cells.size() || dst_c >= cells.size() ||
            src_c >= alloc_cells  || dst_c >= alloc_cells  ||
            !cells.seq_has(src_c, seq_id) || cells.seq_count(src_c) != 1 ||
            (!cells.is_empty(dst_c) && (!cells.seq_has(dst_c, seq_id) || cells.seq_count(dst_c) != 1))) {
            return false;
        }
    }
    return true;
}

bool llama_kv_cache::seq_commit_tree(
        llama_seq_id seq_id,
        llama_pos    anchor_pos,
        const int32_t * path_nodes,
        int32_t      path_len) {
    return seq_commit_tree_ex(seq_id, anchor_pos, path_nodes, path_len, /*allow_compact=*/ true);
}

bool llama_kv_cache::seq_commit_tree_ex(
        llama_seq_id seq_id,
        llama_pos    anchor_pos,
        const int32_t * path_nodes,
        int32_t      path_len,
        bool         allow_compact) {
    if (!can_commit_tree(seq_id, anchor_pos, path_nodes, path_len)) {
        return false;
    }

    const int32_t m = (int32_t) last_tree_cells.size();
    const uint32_t strm = seq_to_stream[seq_id];
    auto & cells = v_cells[strm];
    auto & head  = v_heads[strm];

    const bool do_flash_inval = flash_streaming.load(std::memory_order_acquire) && flash_streamer != nullptr;
    const uint32_t alloc_cells = get_alloc_size();
    uint32_t new_head = cells.size();

    // When KV rows are resident (not flash-streamed and no pending RoPE shift) and callers
    // allow compaction (e.g. hybrid-idx keeps mem_attn and mem_idx in lockstep), compact
    // non-contiguous winning-path cells in-place into last_tree_cells[0..path_len-1] via
    // ascending-order kv_moves. Because path_nodes is strictly increasing (path_nodes[k] >= k),
    // every move satisfies src_idx > dst_idx and never clobbers an unread winning cell.
    // This eliminates interior holes and preserves exact linear-order VKQ16 softmax accumulation.
    const bool can_compact = allow_compact && can_compact_tree(seq_id, path_nodes, path_len);
    std::vector<std::pair<uint32_t, uint32_t>> kv_moves; // (src_cell, dst_cell)
    if (can_compact) {
        kv_moves.reserve((size_t) path_len);
        for (int32_t k = 0; k < path_len; ++k) {
            const int32_t src_node = path_nodes[k];
            if (src_node == k) {
                continue;
            }
            kv_moves.emplace_back(last_tree_cells[src_node], last_tree_cells[k]);
        }
    }

    if (can_compact) {
        if (!kv_moves.empty()) {
            // Synchronize any async backend work (e.g. Hexagon DSP) before mutating physical KV buffers.
            if (sync_cb) {
                sync_cb();
            }

            std::vector<uint8_t> staging;
            for (const auto & [src_c, dst_c] : kv_moves) {
                if (!hparams.no_alloc) {
                    for (const auto & layer : layers) {
                        if (layer.k) {
                            const size_t row_bytes = ggml_row_size(layer.k->type, layer.n_embd_k_gqa);
                            const size_t base_off  = (size_t) strm * alloc_cells * row_bytes;
                            kv_copy_tensor_bytes(layer.k, base_off + (size_t) dst_c * row_bytes,
                                                 layer.k, base_off + (size_t) src_c * row_bytes,
                                                 row_bytes, row_bytes, staging);
                        }
                        if (layer.v) {
                            if (!v_trans) {
                                const size_t row_bytes = ggml_row_size(layer.v->type, layer.n_embd_v_gqa);
                                const size_t base_off  = (size_t) strm * alloc_cells * row_bytes;
                                kv_copy_tensor_bytes(layer.v, base_off + (size_t) dst_c * row_bytes,
                                                     layer.v, base_off + (size_t) src_c * row_bytes,
                                                     row_bytes, row_bytes, staging);
                            } else {
                                const size_t el_size = ggml_type_size(layer.v->type);
                                for (uint32_t j = 0; j < layer.n_embd_v_gqa; ++j) {
                                    const size_t row_base = ((size_t) strm * layer.n_embd_v_gqa + j) * alloc_cells * el_size;
                                    kv_copy_tensor_bytes(layer.v, row_base + (size_t) dst_c * el_size,
                                                         layer.v, row_base + (size_t) src_c * el_size,
                                                         el_size, el_size, staging);
                                }
                            }
                        }
                    }
                }

                // Move cell metadata src_c -> dst_c and free src_c.
                auto tmp = cells.cp(src_c, 1);
                cells.set(dst_c, tmp);
                cells.rm(src_c);
            }
        }

        // Winning nodes now occupy last_tree_cells[0..path_len-1]; free all trailing tree slots [path_len..m-1].
        for (int32_t u = path_len; u < m; ++u) {
            const uint32_t c = last_tree_cells[u];
            if (c < cells.size()) {
                if (cells.seq_has(c, seq_id)) {
                    cells.seq_rm(c, seq_id);
                }
                if (cells.is_empty(c) && (new_head == cells.size() || c < new_head)) {
                    new_head = c;
                }
            }
        }
    } else {
        bool keep_node[8] = {};
        for (int32_t k = 0; k < path_len; ++k) {
            keep_node[path_nodes[k]] = true;
        }

        for (int32_t u = 0; u < m; ++u) {
            if (keep_node[u]) {
                continue;
            }
            const uint32_t c = last_tree_cells[u];
            if (c < cells.size() && cells.seq_has(c, seq_id) && cells.seq_rm(c, seq_id)) {
                if (new_head == cells.size() || c < new_head) {
                    new_head = c;
                }
                if (do_flash_inval) {
                    flash_streamer->invalidate_tokens_all_layers(c, 1u);
                }
            }
        }
    }

    if (new_head != cells.size() && new_head < head) {
        head = new_head;
    }

    last_tree_cells.clear();
    last_tree_seq_id = -1;
    last_tree_anchor = -1;

    if (paged_enabled && !in_prepare) {
        reclaim_trailing_pages(/*min_free_pages_to_shrink=*/ 2);
    }

    return true;
}

bool llama_kv_cache::seq_rm_cells(llama_seq_id seq_id, llama_pos p0, llama_pos p1, bool allow_reclaim) {
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (seq_id < 0 || seq_id == last_tree_seq_id) {
        last_tree_cells.clear();
        last_tree_seq_id = -1;
        last_tree_anchor = -1;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    const bool rm_all = (p0 == 0 && p1 == std::numeric_limits<llama_pos>::max());
    if (evicted) {
        if (!rm_all) {
            // Cannot partially truncate evicted KV buffers; force caller to
            // restore first or perform a full clear so stale tail cannot resurrect.
            return false;
        }
        ++clear_gen;
    }

    uint32_t rm_min_cell = std::numeric_limits<uint32_t>::max();
    uint32_t rm_max_cell = 0;
    bool     rm_any_cell = false;

    if (seq_id >= 0) {
        auto & cells = v_cells[seq_to_stream[seq_id]];
        auto & head  = v_heads[seq_to_stream[seq_id]];

        uint32_t new_head = cells.size();

        cells.for_each_seq_cell_in_pos_range(seq_id, p0, p1, [&](uint32_t i) {
            if (cells.seq_rm(i, seq_id)) {
                if (new_head == cells.size()) {
                    new_head = i;
                }
                rm_min_cell = std::min(rm_min_cell, i);
                rm_max_cell = std::max(rm_max_cell, i);
                rm_any_cell = true;
            }
        });

        // If we freed up a slot, set head to it so searching can start there.
        if (new_head != cells.size() && new_head < head) {
            head = new_head;
        }
    } else {
        // match any sequence
        if (rm_all && !evicted) {
            ++clear_gen;
        }
        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];
            auto & head  = v_heads[s];

            if (cells.get_used() == 0) {
                continue;
            }

            uint32_t new_head = cells.size();
            const uint32_t i_beg = cells.used_min();
            const uint32_t i_end = cells.used_max_p1();

            for (uint32_t i = i_beg; i < i_end; ++i) {
                if (!cells.pos_in(i, p0, p1)) {
                    continue;
                }

                cells.rm(i);

                if (new_head == cells.size()) {
                    new_head = i;
                }
                rm_min_cell = std::min(rm_min_cell, i);
                rm_max_cell = std::max(rm_max_cell, i);
                rm_any_cell = true;
            }

            // If we freed up a slot, set head to it so searching can start there.
            if (new_head != cells.size() && new_head < head) {
                head = new_head;
            }
        }
    }

    if (flash_streaming.load(std::memory_order_acquire) && flash_streamer) {
        if (rm_all) {
            flash_streamer->clear_qsa_cache();
        } else if (rm_any_cell) {
            flash_streamer->invalidate_tokens_all_layers(rm_min_cell, rm_max_cell - rm_min_cell + 1u);
        }
    }

    if (!in_prepare && (rm_any_cell || rm_all)) {
        n_pages_reserved = 0;
    }

    if (paged_enabled && allow_reclaim && !in_prepare && (rm_any_cell || rm_all)) {
        reclaim_trailing_pages(/*min_free_pages_to_shrink=*/ 2);
    }

    return true;
}

void llama_kv_cache::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    GGML_ASSERT(seq_id_src >= 0 && (size_t) seq_id_src < seq_to_stream.size());
    GGML_ASSERT(seq_id_dst >= 0 && (size_t) seq_id_dst < seq_to_stream.size());

    const auto s0 = seq_to_stream[seq_id_src];
    const auto s1 = seq_to_stream[seq_id_dst];

    if (s0 == s1) {
        // since both sequences are in the same stream, no data copy is necessary
        // we just have to update the cells meta data

        auto & cells = v_cells[s0];

        if (seq_id_src == seq_id_dst) {
            return;
        }

        if (p0 < 0) {
            p0 = 0;
        }

        if (p1 < 0) {
            p1 = std::numeric_limits<llama_pos>::max();
        }

        cells.for_each_seq_cell_in_pos_range(seq_id_src, p0, p1, [&](uint32_t i) {
            cells.seq_add(i, seq_id_dst);
        });

        return;
    }

    // cross-stream sequence copies require to copy the actual buffer data

    bool is_full = true;

    if (p0 > 0 && p0 + 1 < (int) get_size()) {
        is_full = false;
    }

    if (p1 > 0 && p1 + 1 < (int) get_size()) {
        is_full = false;
    }

    GGML_ASSERT(is_full && "seq_cp() is only supported for full KV buffers");

    // enqueue the copy operation - the buffer copy will be performed during the next update
    sc_info.ssrc.push_back(s0);
    sc_info.sdst.push_back(s1);

    v_cells[s1].reset();
    if (v_cells[s0].get_used() > 0) {
        const uint32_t i_beg = v_cells[s0].used_min();
        const uint32_t i_end = v_cells[s0].used_max_p1();
        for (uint32_t i = i_beg; i < i_end; ++i) {
            if (v_cells[s0].seq_has(i, seq_id_src)) {
                llama_pos pos   = v_cells[s0].pos_get(i);
                llama_pos shift = v_cells[s0].get_shift(i);

                llama_kv_cell_ext ext = v_cells[s0].ext_get(i);

                if (shift != 0) {
                    pos -= shift;
                    assert(pos >= 0);
                }

                v_cells[s1].pos_set(i, pos);
                v_cells[s1].seq_add(i, seq_id_dst);

                if (shift != 0) {
                    v_cells[s1].pos_add(i, shift);
                }

                v_cells[s1].ext_set(i, ext);
            }
        }
    }

    v_heads[s1] = v_heads[s0];

    //for (uint32_t s = 0; s < n_stream; ++s) {
    //    LLAMA_LOG_WARN("%s: seq %d: min = %d, max = %d\n", __func__, s, v_cells[s].seq_pos_min(s), v_cells[s].seq_pos_max(s));
    //}
}

void llama_kv_cache::seq_keep(llama_seq_id seq_id) {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    last_tree_cells.clear();
    last_tree_seq_id = -1;
    last_tree_anchor = -1;

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    uint32_t new_head = cells.size();
    uint32_t rm_min_cell = std::numeric_limits<uint32_t>::max();
    uint32_t rm_max_cell = 0;
    bool     rm_any_cell = false;

    if (cells.get_used() > 0) {
        const uint32_t i_beg = cells.used_min();
        const uint32_t i_end = cells.used_max_p1();
        for (uint32_t i = i_beg; i < i_end; ++i) {
            if (cells.seq_keep(i, seq_id)) {
                if (new_head == cells.size()) {
                    new_head = i;
                }
                rm_min_cell = std::min(rm_min_cell, i);
                rm_max_cell = std::max(rm_max_cell, i);
                rm_any_cell = true;
            }
        }
    }

    if (flash_streaming.load(std::memory_order_acquire) && flash_streamer && rm_any_cell) {
        flash_streamer->invalidate_tokens_all_layers(rm_min_cell, rm_max_cell - rm_min_cell + 1u);
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != cells.size() && new_head < head) {
        head = new_head;
    }

    if (rm_any_cell) {
        n_pages_reserved = 0;
        if (paged_enabled) {
            reclaim_trailing_pages(/*min_free_pages_to_shrink=*/ 2);
        }
    }
}

void llama_kv_cache::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_add() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    if (shift == 0) {
        return;
    }

    uint32_t new_head = cells.size();

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over all cells.
    if (p0 == p1) {
        return;
    }

    if (cells.get_used() > 0) {
        const uint32_t i_beg = cells.used_min();
        const uint32_t i_end = cells.used_max_p1();
        for (uint32_t i = i_beg; i < i_end; ++i) {
            if (!cells.pos_in(i, p0, p1)) {
                continue;
            }

            if (cells.seq_has(i, seq_id)) {
                if (cells.pos_add(i, shift)) {
                    if (new_head == cells.size()) {
                        new_head = i;
                    }
                }
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    // Otherwise we just start the next search from the beginning.
    head = new_head != cells.size() ? new_head : 0;
}

void llama_kv_cache::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_div() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];

    if (d == 1) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the cache.
    if (p0 == p1) {
        return;
    }

    if (cells.get_used() > 0) {
        const uint32_t i_beg = cells.used_min();
        const uint32_t i_end = cells.used_max_p1();
        for (uint32_t i = i_beg; i < i_end; ++i) {
            if (!cells.pos_in(i, p0, p1)) {
                continue;
            }

            if (cells.seq_has(i, seq_id)) {
                cells.pos_div(i, d);
            }
        }
    }
}

llama_pos llama_kv_cache::seq_pos_min(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_min(seq_id);
}

llama_pos llama_kv_cache::seq_pos_max(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_max(seq_id);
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

    bool do_shift = get_has_shift();

    return std::make_unique<llama_kv_cache_context>(this, lctx, do_shift, std::move(sc_info));
}

llama_kv_cache::slot_info_vec_t llama_kv_cache::prepare(const std::vector<llama_ubatch> & ubatches) {
    struct prepare_guard {
        bool & flag;
        explicit prepare_guard(bool & f) : flag(f) { flag = true; }
        ~prepare_guard() { flag = false; }
    } guard(in_prepare);

    llama_kv_cache::slot_info_vec_t res;

    struct state_t {
        slot_info sinfo; // slot info for the ubatch

        std::vector<uint32_t> v_heads_old; // old positions of the heads, before placing the ubatch

        std::vector<llama_kv_cells> v_cells; // copy of the old cells, before placing the ubatch
    };

    // remember the old state of the cells so we can restore it in the end
    std::vector<state_t> states;

    bool success = true;

    for (const auto & ubatch : ubatches) {
        // only find a suitable slot for the ubatch. don't modify the cells yet
        const auto sinfo_new = find_slot(ubatch, false);
        if (sinfo_new.empty()) {
            success = false;
            break;
        }

        // remember the position that we found
        res.push_back(sinfo_new);

        // store the old state of the cells in the recovery stack
        {
            state_t state = { sinfo_new, v_heads, {} };

            for (uint32_t s = 0; s < sinfo_new.n_stream(); ++s) {
                auto & cells = v_cells[sinfo_new.strm[s]];

                state.v_cells.push_back(cells.cp(sinfo_new.idxs[s]));
            }

            states.push_back(std::move(state));
        }

        // now emplace the ubatch
        apply_ubatch(sinfo_new, ubatch);
    }

    GGML_ASSERT(!states.empty() || !success);

    // iterate backwards and restore the cells to their original state
    for (auto it = states.rbegin(); it != states.rend(); ++it) {
        const auto & sinfo = it->sinfo;

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            auto & cells = v_cells[sinfo.strm[s]];
            auto & head  = v_heads[sinfo.strm[s]];

            cells.set(sinfo.idxs[s], it->v_cells[s]);
            head = it->v_heads_old[s];
        }
    }

    if (!success) {
        return {};
    }

    return res;
}

bool llama_kv_cache::update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info) {
    bool updated = false;

    auto * sched = lctx->get_sched();

    if (!sc_info.empty()) {
        assert(n_stream > 1 && "stream copy should never happen with a single stream");

        lctx->sync_backends_no_perf();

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
            GGML_ABORT("The current KV cache / model configuration does not support K-shift");
        }

        LLAMA_LOG_DEBUG("%s: applying K-shift\n", __func__);

        // apply K-shift if needed
        if (hparams.rope_type != LLAMA_ROPE_TYPE_NONE) {
            ggml_backend_sched_reset(sched);

            auto * res = lctx->get_gf_res_reserve();

            res->reset();

            auto * gf = build_graph_shift(res, lctx);
            if (!ggml_backend_sched_alloc_graph(sched, gf)) {
                LLAMA_LOG_ERROR("%s: failed to allocate compute graph for K-shift\n", __func__);
                return updated;
            }

            res->set_inputs(nullptr);

            if (lctx->graph_compute(gf, false) != GGML_STATUS_SUCCESS) {
                LLAMA_LOG_ERROR("%s: failed to compute K-shift\n", __func__);
                return updated;
            }

            updated = true;
        }

        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];

            cells.reset_shift();
        }
    }

    if (paged_enabled) {
        reclaim_trailing_pages(/*min_free_pages_to_shrink=*/ 2);
    }

    return updated;
}

llama_kv_cache::slot_info llama_kv_cache::find_slot(const llama_ubatch & ubatch, bool cont) const {

    if (debug > 0) {
        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
            const auto seq_id = ubatch.seq_id_unq[s];
            const auto stream_id = seq_to_stream[seq_id];
            const auto & cells = v_cells[stream_id];
            const uint32_t head_cur = v_heads[stream_id];

            LLAMA_LOG_DEBUG("%s: stream[%d], n = %5d, used = %5d, head = %5d, size = %5d, n_swa = %5d\n",
                    __func__, stream_id, cells.used_max_p1(), cells.get_used(), head_cur, get_size(), n_swa);

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    if (cells.is_empty(i)) {
                        ss += '.';
                    } else {
                        assert(cells.seq_count(i) >= 1);

                        if (cells.seq_count(i) == 1) {
                            ss += std::to_string(cells.seq_get(i));
                        } else {
                            ss += 'M';
                        }
                    }
                    if (i%256 == 255) {
                        ss += " *";
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    std::string cur;
                    if (cells.is_empty(i)) {
                        cur = '.';
                    } else {
                        cur = std::to_string(cells.pos_get(i));
                    }
                    const int n = cur.size();
                    for (int j = 0; j < 5 - n; ++j) {
                        cur += ' ';
                    }
                    ss += cur;
                    if (i%256 == 255) {
                        ss += " *";
                    }
                    if (i%64 == 63) {
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (cells.seq_pos_min(s) < 0) {
                    continue;
                }

                LLAMA_LOG_DEBUG("%s: stream[%d] min[%d] = %5d, max[%d] = %5d\n", __func__, stream_id, s, cells.seq_pos_min(s), s, cells.seq_pos_max(s));
            }
        }
    }

    uint32_t n_tokens = ubatch.n_tokens;
    uint32_t n_seqs   = 1;

    if (n_stream > 1) {
        GGML_ASSERT(n_tokens % ubatch.n_seqs_unq == 0);

        n_seqs   = ubatch.n_seqs_unq;
        n_tokens = n_tokens / n_seqs;
    }

    slot_info res = {
        /*.s0   =*/ LLAMA_MAX_SEQ,
        /*.s1   =*/ 0,
        /*.strm =*/ { },
        /*.idxs =*/ { },
    };

    res.resize(n_seqs);

    for (uint32_t s = 0; s < n_seqs; ++s) {
        const auto seq_id = ubatch.seq_id_unq[s];

        if (n_stream > 1) {
            GGML_ASSERT(ubatch.n_seq_id[s*n_tokens]    == 1);
            GGML_ASSERT(ubatch.seq_id  [s*n_tokens][0] == seq_id);
        }

        res.s0 = std::min<uint32_t>(res.s0, seq_to_stream[seq_id]);
        res.s1 = std::max<uint32_t>(res.s1, seq_to_stream[seq_id]);

        res.strm[s] = seq_to_stream[seq_id];
        res.idxs[s].reserve(n_tokens);

        const auto & cells = v_cells[seq_to_stream[seq_id]];

        uint32_t head_cur = v_heads[seq_to_stream[seq_id]];

        // if we have enough unused cells before the current head ->
        //   better to start searching from the beginning of the cache, hoping to fill it
        if (head_cur > cells.get_used() + 2*n_tokens) {
            head_cur = 0;
        }

        // in paged mode, prefer filling free cells inside already-allocated physical pages
        // before advancing past kv_size_alloc and triggering a new page allocation
        if (paged_enabled && head_cur + n_tokens > kv_size_alloc && cells.get_used() + n_tokens <= kv_size_alloc) {
            head_cur = 0;
        }

        if (n_tokens > cells.size()) {
            LLAMA_LOG_ERROR("%s: n_tokens = %d > size = %u\n", __func__, n_tokens, cells.size());
            return { };
        }

        uint32_t n_tested = 0;

        // for continuous slots, we test that all tokens in the ubatch fit, starting from the current head
        // for non-continuous slots, we test the tokens one by one
        const uint32_t n_test = cont ? n_tokens : 1;

        while (true) {
            if (head_cur + n_test > cells.size()) {
                n_tested += cells.size() - head_cur;
                head_cur = 0;
                continue;
            }

            for (uint32_t i = 0; i < n_test; i++) {
                const auto idx = head_cur;

                head_cur++;
                n_tested++;

                //const llama_pos    pos    = ubatch.pos[i];
                //const llama_seq_id seq_id = ubatch.seq_id[i][0];

                // can we use this cell? either:
                //  - the cell is empty
                //  - the cell is occupied only by one sequence:
                //    - (disabled) mask causally, if the sequence is the same as the one we are inserting
                //    - mask SWA, using current max pos for that sequence in the cache
                //                always insert in the cell with minimum pos
                bool can_use = cells.is_empty(idx);

                if (!can_use && cells.seq_count(idx) == 1) {
                    const llama_pos pos_cell = cells.pos_get(idx);

                    // (disabled) causal mask
                    // note: it's better to purge any "future" tokens beforehand
                    //if (cells.seq_has(idx, seq_id)) {
                    //    can_use = pos_cell >= pos;
                    //}

                    if (!can_use) {
                        const llama_seq_id seq_id_cell = cells.seq_get(idx);

                        // SWA mask
                        if (llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(seq_id_cell) + 1, n_swa_sink)) {
                            can_use = true;
                        }
                    }
                }

                if (can_use) {
                    res.idxs[s].push_back(idx);
                } else {
                    if (cont) {
                        break;
                    }
                }
            }

            if (res.idxs[s].size() == n_tokens) {
                break;
            }

            if (cont) {
                res.idxs[s].clear();
            }

            if (n_tested >= cells.size()) {
                //LLAMA_LOG_ERROR("%s: failed to find a slot for %d tokens\n", __func__, n_tokens);
                return { };
            }
        }

        // we didn't find a suitable slot - return empty result
        if (res.idxs[s].size() < n_tokens) {
            return { };
        }
    }

    assert(res.s1 >= res.s0);

    return res;
}

llama_kv_cache::append_state llama_kv_cache::save_append_state() const {
    assert(can_revert_append());
    return {v_heads, last_tree_cells, last_tree_seq_id, last_tree_anchor, n_pages_reserved, n_pages_alloc};
}

void llama_kv_cache::revert_append(const slot_info & sinfo, append_state && before) {
    assert(can_revert_append());
    // A failed paged allocation can leave one (or both) caches untouched.
    // A position range is not precise enough for media with repeated positions.
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        auto & cells = v_cells[sinfo.strm[s]];
        for (const auto i : sinfo.idxs[s]) {
            if (!cells.is_empty(i)) {
                cells.rm(i);
            }
        }
    }
    v_heads          = std::move(before.heads);
    last_tree_cells  = std::move(before.tree_cells);
    last_tree_seq_id = before.tree_seq_id;
    last_tree_anchor = before.tree_anchor;
    n_pages_reserved = before.reserved;
}

// The first ubatch can grow storage for the whole batch. Only return that
// growth, preserving explicit reservations and all pre-existing spare pages.
void llama_kv_cache::release_append_growth(uint32_t old_pages) {
    if (!paged_enabled || n_pages_alloc <= old_pages || old_pages < n_pages_min) {
        return;
    }
    if (!resize_storage(old_pages)) {
        LLAMA_LOG_WARN("%s: retaining %u KV pages after rejected growth to avoid losing live cells\n",
                __func__, n_pages_alloc);
    } else if (physical_pool) {
        physical_pool->release_unused_frames();
    }
}

void llama_kv_cache::apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch) {
    // keep track of the max sequence position that we would overwrite with this ubatch
    // for non-SWA cache, this would be always empty
    llama_seq_id seq_pos_max_rm[LLAMA_MAX_SEQ];
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        seq_pos_max_rm[s] = -1;
    }

    assert(ubatch.n_tokens == sinfo.n_stream()*sinfo.size());

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        for (uint32_t ii = 0; ii < sinfo.size(); ++ii) {
            const uint32_t i = s*sinfo.size() + ii;

            auto & cells = v_cells[sinfo.strm[s]];

            const auto idx = sinfo.idxs[s][ii];

            if (!cells.is_empty(idx)) {
                assert(cells.seq_count(idx) == 1);

                const llama_seq_id seq_id = cells.seq_get(idx);
                const llama_pos    pos    = cells.pos_get(idx);

                seq_pos_max_rm[seq_id] = std::max(seq_pos_max_rm[seq_id], pos);

                cells.rm(idx);
            }

            cells.pos_set(idx, ubatch.pos[i]);

            if (ubatch.is_pos_2d() || hparams.ple_n_heads > 0) {
                llama_kv_cell_ext ext;

                if (ubatch.is_pos_2d()) {
                    ext.x = ubatch.pos[i + ubatch.n_tokens*2];
                    ext.y = ubatch.pos[i + ubatch.n_tokens];
                }

                if (ubatch.token) {
                    ext.tok = ubatch.token[i];
                } else if (hparams.ple_n_heads > 0) {
                    // embd batch (multimodal input) has no token ids, need to pad it with the correct ID for PLE layers
                    // TODO @ngxson : check if we can do the same as gemma 3n / gemma 4
                    ext.tok = hparams.ple_image_token_id != 0
                        ? (llama_token) hparams.ple_image_token_id
                        : (llama_token) hparams.ple_eos_token_id;
                }

                cells.ext_set(idx, ext);
            }

            for (int32_t s = 0; s < ubatch.n_seq_id[i]; s++) {
                cells.seq_add(idx, ubatch.seq_id[i][s]);
            }
        }
    }

    // note: we want to preserve the invariant that all positions between [pos_min, pos_max] for each sequence
    //       will be present in the cache. so we have to purge any position which is less than those we would overwrite
    //       ref: https://github.com/ggml-org/llama.cpp/pull/13746#issuecomment-2916057092
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (seq_pos_max_rm[s] == -1) {
            continue;
        }

        GGML_ASSERT(s < seq_to_stream.size());

        auto & cells = v_cells[seq_to_stream[s]];

        const llama_pos purge_p0 = std::max<llama_pos>(cells.seq_pos_min(s), (llama_pos) n_swa_sink);
        if (purge_p0 <= seq_pos_max_rm[s]) {
            LLAMA_LOG_DEBUG("%s: purging positions [%d, %d] of sequence %d from KV cache\n",
                    __func__, purge_p0, seq_pos_max_rm[s], s);

            // Never shrink physical KV buffers from apply_ubatch (called during both prepare() dry-run
            // and multi-ubatch execution after ensure_capacity_for_sinfos lookahead).
            seq_rm_cells(s, purge_p0, seq_pos_max_rm[s] + 1, /*allow_reclaim=*/ false);
        }
    }

    // move the head at the end of the slot
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        auto & head = v_heads[sinfo.strm[s]];

        head = sinfo.idxs[s].back() + 1;
    }

    if (!in_prepare) {
        if (paged_enabled && n_pages_reserved > 0 && page_size > 0) {
            uint32_t max_used_p1 = 0;
            for (uint32_t s = 0; s < n_stream; ++s) {
                max_used_p1 = std::max(max_used_p1, v_cells[s].used_max_p1());
            }
            const uint32_t used_pages = max_used_p1 > 0 ? ((max_used_p1 - 1u) / page_size + 1u) : 0u;
            if (used_pages >= n_pages_reserved) {
                n_pages_reserved = 0;
            }
        }
        if (ubatch.n_tree_nodes > 0 && sinfo.n_stream() == 1 &&
            sinfo.size() == (uint32_t) ubatch.n_tree_nodes && ubatch.n_tokens == (uint32_t) ubatch.n_tree_nodes) {
            last_tree_cells  = sinfo.idxs[0];
            last_tree_seq_id = ubatch.seq_id[0][0];
            last_tree_anchor = ubatch.pos[0];
        } else {
            last_tree_cells.clear();
            last_tree_seq_id = -1;
            last_tree_anchor = -1;
        }
    }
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
    if (target_pages > needed_pages) {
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
    if (target_pages > needed_pages) {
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

uint32_t llama_kv_cache::get_n_kv(const slot_info & sinfo) const {
    uint32_t result = 0;

    // pad the n_kv value so that the graph remains constant across batches and can be reused
    // note: this also helps some backends with performance (f.ex https://github.com/ggml-org/llama.cpp/pull/16812#issuecomment-3455112220)
    const uint32_t n_pad_cur = std::max(n_pad, 256u);

    const bool pin_width = (model.arch == LLM_ARCH_QWEN4EXP) && kv_cfg.q4_pin_kv_width;
    const uint32_t n_min = pin_width ? 768u : n_pad_cur;
    const uint32_t cap = get_alloc_size();
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const auto & cells = v_cells[sinfo.strm[s]];

        result = std::max(std::min(cap, std::max(n_min, GGML_PAD(cells.used_max_p1(), n_pad_cur))), result);
    }

    return result;
}

ggml_tensor * llama_kv_cache::get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const {
    const int32_t ikv = map_layer_ids.at(il);

    auto * k = layers[ikv].k;

    const uint64_t kv_size      = get_alloc_size();
    const uint64_t n_embd_k_gqa = k->ne[0];

    assert(n_embd_k_gqa == hparams.n_embd_k_gqa(il));
    assert(n_kv <= kv_size);

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    return ggml_view_4d(ctx, k,
            hparams.n_embd_head_k(il), hparams.n_head_kv(il), n_kv, ns,
            ggml_row_size(k->type, hparams.n_embd_head_k(il)),
            ggml_row_size(k->type, n_embd_k_gqa),
            ggml_row_size(k->type, n_embd_k_gqa*kv_size),
            ggml_row_size(k->type, n_embd_k_gqa*kv_size)*sinfo.s0);
}

ggml_tensor * llama_kv_cache::get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const {
    const int32_t ikv = map_layer_ids.at(il);

    auto * v = layers[ikv].v;

    const uint64_t kv_size      = get_alloc_size();
    const uint64_t n_embd_v_gqa = v->ne[0];

    // [TAG_V_CACHE_VARIABLE]
    assert(n_embd_v_gqa >= hparams.n_embd_v_gqa(il));
    assert(n_kv <= kv_size);

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    if (!v_trans) {
        // note: v->nb[1] <= v->nb[2]
        return ggml_view_4d(ctx, v,
                hparams.n_embd_head_v(il), hparams.n_head_kv(il), n_kv, ns,
                ggml_row_size(v->type, hparams.n_embd_head_v(il)),          // v->nb[1]
                ggml_row_size(v->type, n_embd_v_gqa),                   // v->nb[2]
                ggml_row_size(v->type, n_embd_v_gqa*kv_size),           // v->nb[3]
                ggml_row_size(v->type, n_embd_v_gqa*kv_size)*sinfo.s0);
    }

    // note: v->nb[1] > v->nb[2]
    return ggml_view_4d(ctx, v,
            n_kv, hparams.n_head_kv(il), hparams.n_embd_head_v(il), ns,
            ggml_row_size(v->type, kv_size*hparams.n_embd_head_v(il)),  // v->nb[1]
            ggml_row_size(v->type, kv_size),                        // v->nb[2]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa),           // v->nb[3]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa)*sinfo.s0);
}

ggml_tensor * llama_kv_cache::get_k_raw(int32_t il) const {
    const auto it = map_layer_ids.find(il);
    if (it == map_layer_ids.end()) {
        return nullptr;
    }
    return layers[it->second].k;
}

ggml_tensor * llama_kv_cache::get_v_raw(int32_t il) const {
    const auto it = map_layer_ids.find(il);
    if (it == map_layer_ids.end()) {
        return nullptr;
    }
    return layers[it->second].v;
}

void llama_kv_cache::get_seq_cells(llama_seq_id seq_id, std::vector<int32_t> & out_cells) const {
    out_cells.clear();
    if (seq_id < 0 || (size_t) seq_id >= seq_to_stream.size()) {
        return;
    }
    const uint32_t s = seq_to_stream[seq_id];
    if (s >= v_cells.size()) {
        return;
    }
    const auto & cells = v_cells[s];
    const uint32_t n_cells = cells.size();
    std::vector<std::pair<llama_pos, int32_t>> pos_cell;
    pos_cell.reserve(cells.used_max_p1());
    const uint32_t lim = std::min(n_cells, cells.used_max_p1());
    for (uint32_t i = 0; i < lim; ++i) {
        if (!cells.is_empty(i) && cells.seq_has(i, seq_id)) {
            pos_cell.emplace_back(cells.pos_get(i), (int32_t) i);
        }
    }
    std::sort(pos_cell.begin(), pos_cell.end(),
              [](const auto & a, const auto & b) { return a.first < b.first; });
    out_cells.reserve(pos_cell.size());
    for (const auto & pc : pos_cell) {
        out_cells.push_back(pc.second);
    }
}

ggml_tensor * llama_kv_cache::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    const int32_t ikv = map_layer_ids.at(il);

    ggml_tensor * k = layers[ikv].k;

    const int64_t n_embd_head = k_cur->ne[0];
    const int64_t n_head      = k_cur->ne[1];
    const int64_t n_tokens    = k_cur->ne[2];

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    // TODO: add ggml helper function for this?
    GGML_ASSERT(ggml_row_size(k_cur->type, n_embd_head) == k_cur->nb[1]);

    k_cur = ggml_view_2d(ctx, k_cur, n_embd_gqa, n_tokens, k_cur->nb[2], 0);

    const int64_t n_stream = k->ne[2];

    if (n_stream > 1) {
        const int64_t kv_size = get_alloc_size();

        assert(n_embd_gqa == k->ne[0]);
        assert(kv_size    == k->ne[1]);

        // merge the buffer across all streams because the idxs are global
        k = ggml_reshape_2d(ctx, k, n_embd_gqa, kv_size*n_stream);
    }

    // store the current K values into the cache
    return ggml_set_rows(ctx, k, k_cur, k_idxs);
}

ggml_tensor * llama_kv_cache::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    const int32_t ikv = map_layer_ids.at(il);

    auto * v = layers[ikv].v;

    const int64_t n_embd_head = v_cur->ne[0];
    const int64_t n_head      = v_cur->ne[1];
    const int64_t n_tokens    = v_cur->ne[2];

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    GGML_ASSERT(ggml_row_size(v_cur->type, n_embd_head) == v_cur->nb[1]);

    const int64_t n_stream = v->ne[2];

    // take this branch when FA is enabled (the V cache is not transposed)
    if (!v_trans) {
        v_cur = ggml_view_2d(ctx, v_cur, n_embd_gqa, n_tokens, v_cur->nb[2], 0);

        if (n_stream > 1) {
            const int64_t kv_size = get_alloc_size();

            assert(n_embd_gqa == v->ne[0]);
            assert(kv_size    == v->ne[1]);

            // merge the buffer across all streams because the idxs are global
            v = ggml_reshape_2d(ctx, v, n_embd_gqa, kv_size*n_stream);
        }

        return ggml_set_rows(ctx, v, v_cur, v_idxs);
    }

    if (ggml_row_size(v_cur->type, n_embd_gqa) == v_cur->nb[2]) {
        // we can merge dims 0, 1 and 2
        v_cur = ggml_reshape_2d(ctx, v_cur, n_embd_gqa, n_tokens);
    } else {
        // otherwise -> make a copy to get contiguous data
        v_cur = ggml_cont_2d   (ctx, v_cur, n_embd_gqa, n_tokens);
    }

    // [TAG_V_CACHE_VARIABLE]
    if (n_embd_gqa < v->ne[0]) {
        v_cur = ggml_pad(ctx, v_cur, v->ne[0] - n_embd_gqa, 0, 0, 0);
    }

    // in this branch the v_idxs are constructed in such a way that each row is a single head element
    ggml_tensor * v_view = ggml_reshape_2d(ctx, v, 1, ggml_nelements(v));

    v_cur = ggml_reshape_2d(ctx, v_cur, 1, ggml_nelements(v_cur));

    return ggml_set_rows(ctx, v_view, v_cur, v_idxs);
}

ggml_tensor * llama_kv_cache::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);

    ggml_set_input(k_idxs);

    return k_idxs;
}

ggml_tensor * llama_kv_cache::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * v_idxs;

    if (!v_trans) {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    } else {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens*hparams.n_embd_v_gqa_max());
    }

    ggml_set_input(v_idxs);

    return v_idxs;
}

int32_t llama_kv_cache::get_attn_rot_k_n() const {
    if (!attn_rot_k) {
        return 0;
    }

    int32_t nrot = 64;

    // TODO: investigate if using the smallest rotation matrix is beneficial also for K (similar as for V)
    // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4141323088
    do {
        nrot *= 2;
    } while (n_embd_head_k_all % nrot == 0);
    nrot /= 2;

    return nrot;
}

int32_t llama_kv_cache::get_attn_rot_v_n() const {
    if (!attn_rot_v) {
        return 0;
    }

    // using smaller rotation matrices for V seems beneficial
    // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4146397570
    return 64;
}

const float * llama_kv_cache::get_attn_rot_hadamard(int64_t n_rot) const {
    const auto it = attn_rot_hadamard.find(n_rot);
    return (it != attn_rot_hadamard.end() && !it->second.empty()) ? it->second.data() : nullptr;
}

ggml_tensor * llama_kv_cache::build_input_k_rot(ggml_context * ctx) const {
    ggml_tensor * res = nullptr;

    const int32_t nrot = get_attn_rot_k_n();
    if (nrot > 0) {
        res = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nrot, nrot);
        ggml_set_input(res);
        ggml_set_name(res, "attn_inp_k_rot");
    }

    return res;
}

ggml_tensor * llama_kv_cache::build_input_v_rot(ggml_context * ctx) const {
    ggml_tensor * res = nullptr;

    const int32_t nrot = get_attn_rot_v_n();
    if (nrot > 0) {
        res = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nrot, nrot);
        ggml_set_input(res);
        ggml_set_name(res, "attn_inp_v_rot");
    }

    return res;
}

void llama_kv_cache::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const int64_t offs = sinfo.strm[s]*get_alloc_size();

        for (uint32_t i = 0; i < sinfo.size(); ++i) {
            data[s*sinfo.size() + i] = offs + sinfo.idxs[s][i];
        }
    }
}

void llama_kv_cache::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    if (!v_trans) {
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*get_alloc_size();

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                data[s*sinfo.size() + i] = offs + sinfo.idxs[s][i];
            }
        }
    } else {
        // note: the V cache is transposed when not using flash attention
        const int64_t kv_size = get_alloc_size();

        const int64_t n_embd_v_gqa = hparams.n_embd_v_gqa_max();

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*kv_size*n_embd_v_gqa;

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    data[s*sinfo.size()*n_embd_v_gqa + i*n_embd_v_gqa + j] = offs + j*kv_size + sinfo.idxs[s][i];
                }
            }
        }
    }
}

void llama_kv_cache::set_input_k_shift(ggml_tensor * dst) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    int32_t * data = (int32_t *) dst->data;

    const uint32_t alloc_size = get_alloc_size();

    for (uint32_t s = 0; s < n_stream; ++s) {
        const auto & cells = v_cells[s];

        for (uint32_t i = 0; i < alloc_size; ++i) {
            data[s*alloc_size + i] = cells.is_empty(i) ? 0 : cells.get_shift(i);
        }
    }
}

void llama_kv_cache::set_input_kq_mask(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const {
    const uint32_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    const int64_t n_kv     = dst->ne[0];
    const int64_t n_stream = dst->ne[3]; // num streams in the current ubatch

    GGML_ASSERT(n_tokens%n_stream == 0);

    // n_tps == n_tokens_per_stream
    const int64_t n_tps = n_tokens/n_stream;

    //const int64_t t_start = ggml_time_us();

    const bool use_tree_mask =
        ubatch->n_tree_nodes > 0 &&
        last_tree_cells.size() == (size_t) ubatch->n_tree_nodes &&
        n_stream == 1 && n_tps == (int64_t) ubatch->n_tree_nodes;

    const llama_kv_kq_mask_args args = {
        /*.hparams          =*/ hparams,
        /*.ubatch           =*/ ubatch,
        /*.v_cells          =*/ v_cells,
        /*.seq_to_stream    =*/ seq_to_stream,
        /*.n_swa            =*/ n_swa,
        /*.n_swa_sink       =*/ n_swa_sink,
        /*.swa_type         =*/ swa_type,
        /*.n_kv             =*/ n_kv,
        /*.n_stream         =*/ n_stream,
        /*.n_tps            =*/ n_tps,
        /*.tree_cells       =*/ use_tree_mask ? last_tree_cells.data() : nullptr,
        /*.n_tree_nodes     =*/ use_tree_mask ? ubatch->n_tree_nodes : (uint8_t) 0,
    };

    if (dst->type == GGML_TYPE_F16) {
        llama_kv_set_input_kq_mask<ggml_fp16_t>(args, (ggml_fp16_t *) dst->data, causal_attn);
    } else {
        llama_kv_set_input_kq_mask<float>(args, (float *) dst->data, causal_attn);
    }

    //const int64_t t_end = ggml_time_us();

    //LLAMA_LOG_ERROR("%s: kq mask time: %0.3f ms\n", __func__, (t_end - t_start)/1000.0);
}

void llama_kv_cache::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(n_stream == 1 && "TODO: support multiple streams");
    const auto & cells = v_cells[0];

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

    int32_t * data = (int32_t *) dst->data;

    const int32_t n_kv = dst->ne[0];

    for (int h = 0; h < 1; ++h) {
        for (int i = 0; i < n_tokens; ++i) {
            for (int j = 0; j < n_kv; ++j) {
                // the position when the cells is empty is irrelevant - it will be masked out later in the attention
                const llama_pos p0 = cells.is_empty(j) ? -1 : cells.pos_get(j);

                data[h*(n_kv*n_tokens) + i*n_kv + j] = llama_relative_position_bucket(p0, ubatch->pos[i], hparams.n_rel_attn_bkts, false);
            }
        }
    }
}

void llama_kv_cache::set_input_k_rot(ggml_tensor * dst) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    const auto n_rot = dst->ne[0];
    GGML_ASSERT(attn_rot_hadamard.count(dst->ne[0]));

    memcpy(dst->data, attn_rot_hadamard.at(n_rot).data(), ggml_nbytes(dst));
}

void llama_kv_cache::set_input_v_rot(ggml_tensor * dst) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    const auto n_rot = dst->ne[0];
    GGML_ASSERT(attn_rot_hadamard.count(dst->ne[0]));

    memcpy(dst->data, attn_rot_hadamard.at(n_rot).data(), ggml_nbytes(dst));
}

bool llama_kv_cache::has_cell_ext() const {
    // M-RoPE needs the 2D position, the PLE n-gram hash needs the token id
    return hparams.n_pos_per_embd() > 1 || hparams.ple_n_heads > 0;
}

void llama_kv_cache::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    res.clear();
    res.resize(n_tokens*n, LLAMA_TOKEN_NULL);

    if (n == 0) {
        return;
    }

    // note: apply_ubatch() has already stored the current ubatch
    //       the window below thus covers tokens of this very ubatch as well, which is what we want
    llama_pos p_min = std::numeric_limits<llama_pos>::max();
    llama_pos p_max = std::numeric_limits<llama_pos>::min();

    std::bitset<LLAMA_MAX_SEQ> seqs;

    for (uint32_t i = 0; i < n_tokens; ++i) {
        p_min = std::min(p_min, ubatch.pos[i]);
        p_max = std::max(p_max, ubatch.pos[i]);
    }

    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
        seqs.set(ubatch.seq_id_unq[s]);
    }

    const llama_pos w0 = p_min - (llama_pos) n;

    // (seq_id, pos) -> token, for every cell that could be a predecessor of a ubatch token
    std::unordered_map<uint64_t, llama_token> hist;

    const auto key = [](llama_seq_id seq_id, llama_pos pos) {
        return ((uint64_t) seq_id << 32) | (uint32_t) pos;
    };

    // handle M-RoPE gaps: multiple tokens share the same temporal pos
    // TODO @ngxson : improve this in the future
    std::array<std::pair<llama_pos, llama_token>, LLAMA_MAX_SEQ> below;
    below.fill({ -1, LLAMA_TOKEN_NULL });

    for (uint32_t s = 0; s < n_stream; ++s) {
        // p_max inclusive: an embd token looks up cells at its own (shared) position
        v_cells[s].for_each_token_in(seqs, 0, p_max + 1,
            [&](llama_seq_id seq_id, llama_pos pos, llama_token tok) {
                if (pos >= w0) {
                    hist[key(seq_id, pos)] = tok;
                } else if (pos > below[seq_id].first) {
                    below[seq_id] = { pos, tok };
                }
            });
    }

    // the token at pos p, or the nearest earlier one when p falls in an M-RoPE gap
    const auto lookup = [&](llama_seq_id seq_id, llama_pos p) -> llama_token {
        for (llama_pos q = p; q >= w0; --q) {
            const auto it = hist.find(key(seq_id, q));
            if (it != hist.end()) {
                return it->second;
            }
        }
        return below[seq_id].second;
    };

    // an embd (multimodal) ubatch can repeat one position for a whole image, so positions
    // do not encode the token order; resolve its predecessors by ubatch order instead
    std::vector<uint32_t> ord; // index among the ubatch tokens of the same seq
    std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idx;

    if (!ubatch.token) {
        ord.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            auto & v = seq_idx[ubatch.seq_id[i][0]];
            ord[i] = v.size();
            v.push_back(i);
        }
    }

    for (uint32_t i = 0; i < n_tokens; ++i) {
        // TODO: a token that belongs to more than one sequence has an ambiguous history.
        //       the n-gram architectures have to reject such batches
        const llama_seq_id seq_id = ubatch.seq_id[i][0];

        for (uint32_t j = 0; j < n; ++j) {
            const llama_pos d = (llama_pos) (n - j);

            llama_pos p;
            if (!ubatch.token) {
                const auto & v = seq_idx[seq_id];
                const int64_t k = (int64_t) ord[i] - d;
                // k >= 0: an earlier token of this very ubatch; k < 0: before the chunk
                p = k >= 0 ? ubatch.pos[v[k]] : ubatch.pos[v[0]] + (llama_pos) k;
            } else {
                p = ubatch.pos[i] - d;
            }

            if (p < 0) {
                continue;
            }

            res[i*n + j] = lookup(seq_id, p);
        }
    }
}

size_t llama_kv_cache::stream_backend_bytes() const {
    size_t bytes = 0;
    if (stream_buf_k) {
        bytes += ggml_backend_buffer_get_size(stream_buf_k.get());
    }
    if (stream_buf_v) {
        bytes += ggml_backend_buffer_get_size(stream_buf_v.get());
    }
    return bytes;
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
                kv_copy_tensor_bytes(dst, to, src, from, bytes, unit, staging);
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
                for (size_t rb = 0; rb < g; ++rb) {
                    if (!rollback_storage_group(storage_groups[rb], new_alloc_cells, old_alloc_cells, copy_cells, staging)) {
                        GGML_ABORT("failed to roll back paged KV cache group after OOM; cannot leave mixed layer shapes");
                    }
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
                        kv_copy_tensor_bytes(layer.k, base_off + (size_t) dst_c0 * row_bytes,
                                             layer.k, base_off + (size_t) src_c0 * row_bytes,
                                             (size_t) n_c * row_bytes, row_bytes, staging);
                    }
                    if (layer.v) {
                        if (!v_trans) {
                            const size_t row_bytes = ggml_row_size(layer.v->type, layer.n_embd_v_gqa);
                            const size_t base_off  = (size_t) s * kv_size_alloc * row_bytes;
                            kv_copy_tensor_bytes(layer.v, base_off + (size_t) dst_c0 * row_bytes,
                                                 layer.v, base_off + (size_t) src_c0 * row_bytes,
                                                 (size_t) n_c * row_bytes, row_bytes, staging);
                        } else {
                            const size_t el_size = ggml_type_size(layer.v->type);
                            for (uint32_t j = 0; j < layer.n_embd_v_gqa; ++j) {
                                const size_t row_base = ((size_t) s * layer.n_embd_v_gqa + j) * kv_size_alloc * el_size;
                                kv_copy_tensor_bytes(layer.v, row_base + (size_t) dst_c0 * el_size,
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

ggml_tensor * llama_kv_cache::build_rope_shift(
        const llama_cparams & cparams,
               ggml_context * ctx,
                ggml_tensor * cur,
                ggml_tensor * shift,
                ggml_tensor * rot,
                ggml_tensor * factors,
                      float   freq_base,
                      float   freq_scale,
                   uint32_t   il) const {
    const auto & n_ctx_orig = cparams.n_ctx_orig_yarn;

    const auto & yarn_ext_factor  = cparams.yarn_ext_factor;
    const auto & yarn_beta_fast   = cparams.yarn_beta_fast;
    const auto & yarn_beta_slow   = cparams.yarn_beta_slow;
    const auto & yarn_attn_factor = cparams.yarn_attn_factor;

    const auto & n_rot     = hparams.n_rot(il);
    const auto & rope_type = hparams.rope_type == LLAMA_ROPE_TYPE_MROPE || hparams.rope_type == LLAMA_ROPE_TYPE_IMROPE
                                // @ngxson : this is a workaround
                                // for M-RoPE, we want to rotate the whole vector when doing KV shift
                                // a normal RoPE should work, we just need to use the correct ordering
                                // ref: https://github.com/ggml-org/llama.cpp/pull/13870
                                ? LLAMA_ROPE_TYPE_NEOX
                                : hparams.rope_type;
    ggml_tensor * tmp;

    if (ggml_is_quantized(cur->type)) {
        // dequantize to f32 -> RoPE -> quantize back
        tmp = ggml_cast(ctx, cur, GGML_TYPE_F32);

        // rotate back
        tmp = ggml_mul_mat_aux(ctx, tmp, rot);

        tmp = ggml_rope_ext(ctx, tmp,
                shift, factors, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                yarn_ext_factor, yarn_attn_factor, yarn_beta_fast, yarn_beta_slow);

        // rotate fwd
        tmp = ggml_mul_mat_aux(ctx, tmp, rot);

        tmp = ggml_cpy(ctx, tmp, cur);
    } else {
        // we rotate only the first n_rot dimensions
        tmp = ggml_rope_ext_inplace(ctx, cur,
                shift, factors, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                yarn_ext_factor, yarn_attn_factor, yarn_beta_fast, yarn_beta_slow);
    }

    return tmp;
}

class llm_graph_input_k_shift : public llm_graph_input_i {
public:
    llm_graph_input_k_shift(const llama_kv_cache * kv_self) : kv_self(kv_self) {}
    virtual ~llm_graph_input_k_shift() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * k_shift; // I32 [kv_size*n_stream]

    // note: assumes k_rot^2 == I
    ggml_tensor * k_rot = nullptr;

    const llama_kv_cache * kv_self;
};

void llm_graph_input_k_shift::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    if (k_shift) {
        kv_self->set_input_k_shift(k_shift);
    }

    if (k_rot) {
        kv_self->set_input_k_rot(k_rot);
    }
}

ggml_cgraph * llama_kv_cache::build_graph_shift(llm_graph_result * res, llama_context * lctx) const {
    auto * ctx = res->get_ctx();
    auto * gf  = res->get_gf();

    auto inp = std::make_unique<llm_graph_input_k_shift>(this);

    const uint32_t alloc_size = get_alloc_size();

    inp->k_shift = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) alloc_size*n_stream);
    ggml_set_input(inp->k_shift);

    inp->k_rot = build_input_k_rot(ctx);

    const auto & cparams = lctx->get_cparams();

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const int64_t n_head_kv    = hparams.n_head_kv(il);
        const int64_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        const auto n_rot         = hparams.n_rot(il);
        const auto n_embd_head_k = hparams.n_embd_head_k(il);
        const auto n_embd_nope   = hparams.n_lora_kv > 0 ? n_embd_head_k - n_rot : 0;

        const float freq_base_l  = model.get_rope_freq_base (cparams, il);
        const float freq_scale_l = model.get_rope_freq_scale(cparams, il);

        ggml_tensor * rope_factors = model.get_rope_factors(cparams, il);

        ggml_tensor * k =
            ggml_view_3d(ctx, layer.k,
                n_rot, n_head_kv, alloc_size*n_stream,
                ggml_row_size(layer.k->type, n_embd_head_k),
                ggml_row_size(layer.k->type, n_embd_k_gqa),
                ggml_row_size(layer.k->type, n_embd_nope));

        ggml_tensor * cur = build_rope_shift(cparams, ctx, k, inp->k_shift, inp->k_rot, rope_factors, freq_base_l, freq_scale_l, il);

        ggml_build_forward_expand(gf, cur);
    }

    res->add_input(std::move(inp));

    return gf;
}

void llama_kv_cache::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    GGML_UNUSED(flags);

    io.write(&n_stream, sizeof(n_stream));

    for (uint32_t s = 0; s < n_stream; ++s) {
        cell_ranges_t cr { s, {} };

        uint32_t cell_count = 0;

        const auto & cells = v_cells[s];

        // Count the number of cells with the specified seq_id
        // Find all the ranges of cells with this seq id (or all, when -1)
        uint32_t cell_range_begin = cells.size();

        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.is_empty(i) && (seq_id == -1 || cells.seq_has(i, seq_id))) {
                ++cell_count;
                if (cell_range_begin == cells.size()) {
                    cell_range_begin = i;
                }
            } else {
                if (cell_range_begin != cells.size()) {
                    cr.data.emplace_back(cell_range_begin, i);
                    cell_range_begin = cells.size();
                }
            }
        }

        if (cell_range_begin != cells.size()) {
            cr.data.emplace_back(cell_range_begin, cells.size());
        }

        // DEBUG CHECK: Sum of cell counts in ranges should equal the total cell count
        uint32_t cell_count_check = 0;
        for (const auto & range : cr.data) {
            cell_count_check += range.second - range.first;
        }
        GGML_ASSERT(cell_count == cell_count_check);

        io.write(&cell_count, sizeof(cell_count));

        // skip empty streams
        if (cell_count == 0) {
            continue;
        }

        state_write_meta(io, cr, seq_id);
        state_write_data(io, cr);
    }
}

void llama_kv_cache::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    state_read_sinfo(io, seq_id, flags, nullptr, nullptr);
}

void llama_kv_cache::state_read_sinfo(
        llama_io_read_i & io,
           llama_seq_id   seq_id,
  llama_state_seq_flags   flags,
      slot_info_vec_t *   sinfos_out,
const slot_info_vec_t *   sinfos_in) {
    GGML_UNUSED(flags);

    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (sinfos_out) {
        sinfos_out->assign(n_stream, slot_info{});
    }

    if (sinfos_in && sinfos_in->size() != n_stream) {
        throw std::runtime_error("failed to restore kv cache: mirrored slot layout has the wrong stream count");
    }

    uint32_t n_stream_cur;
    io.read(&n_stream_cur, sizeof(n_stream_cur));
    if (n_stream_cur != n_stream) {
        throw std::runtime_error("n_stream mismatch");
    }

    // a whole-context restore replaces every stream, so the cache is emptied once here
    // clear() resets all streams at once, so doing it per stream below would keep only the last one
    if (seq_id == -1) {
        clear(true);
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        uint32_t cell_count;
        io.read(&cell_count, sizeof(cell_count));

        if (cell_count == 0) {
            // a mirrored cache must be empty here as well, or the two no longer agree cell for cell
            if (sinfos_in && !(*sinfos_in)[s].empty()) {
                throw std::runtime_error("failed to restore kv cache: mirrored cache holds cells this one does not");
            }
            continue;
        }

        const uint32_t strm = seq_id == -1 ? s : seq_to_stream[seq_id];

        slot_info sinfo;

        bool res = true;
        res = res && state_read_meta(io, strm, cell_count, sinfo, seq_id, sinfos_in ? &(*sinfos_in)[s] : nullptr);

        try {
            res = res && state_read_data(io, strm, cell_count, sinfo);
        } catch (...) {
            res = false;
        }

        if (!res) {
            if (seq_id == -1) {
                clear(true);
            } else {
                seq_rm(seq_id, -1, -1);
                if (n_stream == 1 && v_cells[0].get_used() == 0) {
                    clear(true);
                }
            }
            throw std::runtime_error("failed to restore kv cache");
        }

        if (sinfos_out) {
            (*sinfos_out)[s] = sinfo;
        }
    }
}

void llama_kv_cache::state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id) const {
    const auto & cells = v_cells[cr.strm];
    const bool has_mrope = hparams.n_pos_per_embd() > 1;
    const bool has_ple   = hparams.ple_n_heads > 0;

    constexpr size_t k_flush_bytes = 64u * 1024u;
    const size_t max_rec_bytes =
        sizeof(llama_pos) + sizeof(uint32_t) +
        (has_mrope ? 2u * sizeof(llama_pos) : 0u) +
        (has_ple   ? sizeof(llama_token)    : 0u) +
        (size_t) std::max<uint32_t>(1u, n_seq_max) * sizeof(llama_seq_id);
    std::vector<uint8_t> buf(k_flush_bytes + max_rec_bytes);
    size_t buf_used = 0;

    auto append_raw = [&buf, &buf_used](const void * src, size_t n) {
        std::memcpy(buf.data() + buf_used, src, n);
        buf_used += n;
    };

    std::vector<llama_seq_id> seq_ids;
    if (seq_id == -1) {
        seq_ids.reserve(n_seq_max);
    }

    for (const auto & range : cr.data) {
        for (uint32_t i = range.first; i < range.second; ++i) {
            const llama_pos pos = cells.pos_get(i);

            if (seq_id != -1) {
                const bool has_seq = cells.seq_has(i, seq_id);
                const uint32_t n_seq_id = has_seq ? 1u : 0u;
                append_raw(&pos, sizeof(pos));
                append_raw(&n_seq_id, sizeof(n_seq_id));
                if (has_mrope || has_ple) {
                    const auto & ext = cells.ext_get(i);
                    if (has_mrope) {
                        append_raw(&ext.x, sizeof(ext.x));
                        append_raw(&ext.y, sizeof(ext.y));
                    }
                    if (has_ple) {
                        append_raw(&ext.tok, sizeof(ext.tok));
                    }
                }
                if (has_seq) {
                    append_raw(&seq_id, sizeof(seq_id));
                }
            } else {
                seq_ids.clear();
                for (llama_seq_id cur = 0; cur < (int) n_seq_max; ++cur) {
                    if (cells.seq_has(i, cur)) {
                        seq_ids.push_back(cur);
                    }
                }
                const uint32_t n_seq_id = (uint32_t) seq_ids.size();
                append_raw(&pos, sizeof(pos));
                append_raw(&n_seq_id, sizeof(n_seq_id));
                if (has_mrope || has_ple) {
                    const auto & ext = cells.ext_get(i);
                    if (has_mrope) {
                        append_raw(&ext.x, sizeof(ext.x));
                        append_raw(&ext.y, sizeof(ext.y));
                    }
                    if (has_ple) {
                        append_raw(&ext.tok, sizeof(ext.tok));
                    }
                }
                if (!seq_ids.empty()) {
                    append_raw(seq_ids.data(), seq_ids.size() * sizeof(llama_seq_id));
                }
            }

            if (buf_used >= k_flush_bytes) {
                io.write(buf.data(), buf_used);
                buf_used = 0;
            }
        }
    }

    if (buf_used > 0) {
        io.write(buf.data(), buf_used);
    }
}

void llama_kv_cache::state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const {
    const uint32_t v_trans = this->v_trans ? 1 : 0;
    const uint32_t n_layer = layers.size();

    io.write(&v_trans, sizeof(v_trans));
    io.write(&n_layer, sizeof(n_layer));

    if (flash_streaming && flash_streamer && !this->v_trans) {
        uint32_t max_cell_end = 0;
        for (const auto & range : cr.data) {
            max_cell_end = std::max(max_cell_end, range.second);
        }
        for (uint32_t ikv = 0; ikv < n_layer; ++ikv) {
            const uint32_t il = layers[ikv].il;
            const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);
            auto * k = layers[ikv].k_stream[cr.strm];
            const int32_t k_type_i = (int32_t) k->type;
            io.write(&k_type_i, sizeof(k_type_i));
            const uint64_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
            io.write(&k_size_row, sizeof(k_size_row));
            if (max_cell_end > 0) {
                const auto view = flash_streamer->acquire_layer(ikv, max_cell_end);
                for (const auto & range : cr.data) {
                    const size_t range_size = range.second - range.first;
                    io.write(view.k_data + (size_t) range.first * k_size_row, range_size * k_size_row);
                }
            }
        }
        for (uint32_t ikv = 0; ikv < n_layer; ++ikv) {
            const uint32_t il = layers[ikv].il;
            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);
            auto * v = layers[ikv].v_stream[cr.strm];
            if (!v) {
                continue;
            }
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));
            const uint64_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            io.write(&v_size_row, sizeof(v_size_row));
            if (max_cell_end > 0) {
                const auto view = flash_streamer->acquire_layer(ikv, max_cell_end);
                for (const auto & range : cr.data) {
                    const size_t range_size = range.second - range.first;
                    io.write(view.v_data + (size_t) range.first * v_size_row, range_size * v_size_row);
                }
            }
        }
        return;
    }

    // Iterate and write all the keys first, each row is a cell
    // Get whole range at a time
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[cr.strm];

        // Write key type
        const int32_t k_type_i = (int32_t) k->type;
        io.write(&k_type_i, sizeof(k_type_i));

        // Write row size of key
        const uint64_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        io.write(&k_size_row, sizeof(k_size_row));

        // Read each range of cells of k_size length and write out
        for (const auto & range : cr.data) {
            const size_t range_size = range.second - range.first;
            const size_t buf_size = range_size * k_size_row;
            io.write_tensor(k, range.first * k_size_row, buf_size);
        }
    }

    if (!v_trans) {
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write row size of value
            const uint64_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            io.write(&v_size_row, sizeof(v_size_row));

            // Read each range of cells of v_size length and write out
            for (const auto & range : cr.data) {
                const size_t range_size = range.second - range.first;
                const size_t buf_size = range_size * v_size_row;
                io.write_tensor(v, range.first * v_size_row, buf_size);
            }
        }
    } else {
        // When v is transposed, we also need the element size and get the element ranges from each row
        const uint32_t kv_size = get_alloc_size();

        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write element size
            const uint32_t v_size_el = ggml_type_size(v->type);
            io.write(&v_size_el, sizeof(v_size_el));

            // Write GQA embedding size
            io.write(&n_embd_v_gqa, sizeof(n_embd_v_gqa));

            // For each row, we get the element values of each cell
            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                // Read each range of cells of v_size_el length and write out
                for (const auto & range : cr.data) {
                    const size_t range_size = range.second - range.first;
                    const size_t src_offset = (range.first + j * kv_size) * v_size_el;
                    const size_t buf_size = range_size * v_size_el;
                    io.write_tensor(v, src_offset, buf_size);
                }
            }
        }
    }
}

bool llama_kv_cache::state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, slot_info & sinfo, llama_seq_id dest_seq_id, const slot_info * sinfo_in) {
    auto & cells = v_cells[strm];
    auto & head  = v_heads[strm];

    if (dest_seq_id != -1) {
        // single sequence: avoid shrinking paged buffers right before restoring cell_count cells
        seq_rm_cells(dest_seq_id, -1, -1, /*allow_reclaim=*/ false);
        if (cells.get_used() == 0) {
            head = 0;
        }

        llama_batch_allocr balloc(hparams.n_pos_per_embd());

        llama_ubatch ubatch = balloc.ubatch_reserve(cell_count, 1);

        ubatch.seq_id_unq[0] = dest_seq_id;

        const bool has_mrope = hparams.n_pos_per_embd() > 1;
        const bool has_ple   = hparams.ple_n_heads > 0;
        const size_t rec_bytes =
            sizeof(llama_pos) +
            sizeof(uint32_t) +
            (has_mrope ? 2u * sizeof(llama_pos) : 0u) +
            (has_ple   ? sizeof(llama_token)    : 0u) +
            sizeof(llama_seq_id);

        constexpr uint32_t k_chunk_cells = 4096u;
        std::vector<uint8_t> chunk_buf(std::min(cell_count, k_chunk_cells) * rec_bytes);

        for (uint32_t i0 = 0; i0 < cell_count; i0 += k_chunk_cells) {
            const uint32_t n_cur = std::min(k_chunk_cells, cell_count - i0);
            io.read(chunk_buf.data(), (size_t) n_cur * rec_bytes);

            const uint8_t * p = chunk_buf.data();
            for (uint32_t k = 0; k < n_cur; ++k) {
                const uint32_t i = i0 + k;
                llama_pos pos = 0;
                uint32_t  n_seq_id = 0;

                std::memcpy(&pos, p, sizeof(pos));
                p += sizeof(pos);
                std::memcpy(&n_seq_id, p, sizeof(n_seq_id));
                p += sizeof(n_seq_id);

                if (n_seq_id != 1) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
                    return false;
                }

                if (has_mrope) {
                    std::memcpy(&ubatch.pos[i + ubatch.n_tokens*2], p, sizeof(llama_pos));
                    p += sizeof(llama_pos);
                    std::memcpy(&ubatch.pos[i + ubatch.n_tokens], p, sizeof(llama_pos));
                    p += sizeof(llama_pos);
                }
                if (has_ple) {
                    std::memcpy(&ubatch.token[i], p, sizeof(llama_token));
                    p += sizeof(llama_token);
                }

                // discard saved seq_id - we use dest_seq_id instead
                p += sizeof(llama_seq_id);

                ubatch.pos[i]      = pos;
                ubatch.n_seq_id[i] = n_seq_id;
                ubatch.seq_id[i]   = &dest_seq_id;
            }
        }

        if (sinfo_in) {
            // this cache mirrors another one, so it takes that cache's layout instead of searching for its own cells
            if (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count) {
                LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                        sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
                return false;
            }

            sinfo = *sinfo_in;

            // the layout is cell indices, so it means the same in both caches only while their streams line up
            sinfo.s0 = strm;
            sinfo.s1 = strm;
            sinfo.strm[0] = strm;

            // seq_rm above freed exactly the cells this sequence held
            // anything else in the way is a cache that had already drifted, which this restore must not hide
            for (uint32_t i = 0; i < cell_count; ++i) {
                const uint32_t idx = sinfo.idxs[0][i];

                if (idx >= cells.size() || !cells.is_empty(idx)) {
                    LLAMA_LOG_ERROR("%s: cell %u of the mirrored slot layout is not free\n", __func__, idx);
                    return false;
                }
            }
        } else {
            sinfo = find_slot(ubatch, false);
            if (sinfo.empty()) {
                LLAMA_LOG_ERROR("%s: failed to find %d available cells in kv cache\n", __func__,  cell_count);
                return false;
            }
        }

        apply_ubatch(sinfo, ubatch);

        LLAMA_LOG_DEBUG("%s: cell_count = %d, dest_seq_id = %d\n", __func__, cell_count, dest_seq_id);

        // DEBUG CHECK: verify that all cells were allocated and have correct seq_id and pos values
        GGML_ASSERT(sinfo.n_stream() == 1);
        GGML_ASSERT(sinfo.idxs[0].size() == cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            const uint32_t idx = sinfo.idxs[0][i];
            GGML_ASSERT(cells.pos_get(idx) == ubatch.pos[i]);
            GGML_ASSERT(cells.seq_has(idx, dest_seq_id));
        }
    } else {
        // whole KV cache restore

        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        // the cells go in from 0, so a mirrored cache lands on the same ones as long as it restores the same count. the layout itself carries no more information here
        if (sinfo_in && (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count)) {
            LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                    sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
            return false;
        }

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t  n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            cells.pos_set(i, pos);

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                if (hparams.n_pos_per_embd() > 1) {
                    io.read(&ext.x, sizeof(ext.x));
                    io.read(&ext.y, sizeof(ext.y));
                }
                if (hparams.ple_n_heads > 0) {
                    io.read(&ext.tok, sizeof(ext.tok));
                }
                cells.ext_set(i, ext);
            }

            for (uint32_t j = 0; j < n_seq_id; ++j) {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));

                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, %u)\n", __func__, seq_id, n_seq_max);
                    return false;
                }

                cells.seq_add(i, seq_id);
            }
        }

        // Create contiguous slot_info for whole cache restore
        sinfo.s0 = strm;
        sinfo.s1 = strm;
        sinfo.resize(1);
        sinfo.strm[0] = strm;
        sinfo.idxs[0].resize(cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            sinfo.idxs[0][i] = i;
        }

        head = 0;
    }

    return true;
}

bool llama_kv_cache::state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo) {
    auto & cells = v_cells[strm];

    uint32_t v_trans;
    uint32_t n_layer;

    io.read(&v_trans, sizeof(v_trans));
    io.read(&n_layer, sizeof(n_layer));

    if (n_layer != layers.size()) {
        LLAMA_LOG_ERROR("%s: mismatched layer count (%u instead of %u)\n", __func__, n_layer, (uint32_t) layers.size());
        return false;
    }

    if (cell_count > cells.size()) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache to restore state (%u > %u)\n", __func__, cell_count, cells.size());
        return false;
    }

    if (this->v_trans != (bool) v_trans) {
        LLAMA_LOG_ERROR("%s: incompatible V transposition\n", __func__);
        return false;
    }

    if (cell_count > 0) {
        if (sync_cb) {
            sync_cb();
        }
        if (paged_enabled) {
            // In multi-stream restores, flush any deferred reads from earlier streams
            // before resize_storage() can reallocate or copy backing buffers.
            if (n_stream > 1) {
                io.flush();
            }
            const bool can_skip_zero =
                !flash_streaming && !this->v_trans && n_stream == 1 &&
                sinfo.is_contiguous() && sinfo.head() == 0 &&
                v_cells[0].get_used() == cell_count;
            const bool cap_ok = can_skip_zero
                ? ensure_capacity_for_restore(cell_count)
                : ensure_capacity_for_sinfo(sinfo);
            if (!cap_ok) {
                LLAMA_LOG_ERROR("%s: failed to grow paged kv cache to restore %u cells\n", __func__, cell_count);
                return false;
            }
        }
    }

    if (flash_streaming && flash_streamer && !this->v_trans) {
        std::vector<std::vector<uint8_t>> k_bufs(layers.size());
        for (uint32_t ikv = 0; ikv < layers.size(); ++ikv) {
            const uint32_t il = layers[ikv].il;
            const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);
            auto * k = layers[ikv].k_stream[strm];
            int32_t k_type_i_ref;
            io.read(&k_type_i_ref, sizeof(k_type_i_ref));
            if ((int32_t) k->type != k_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched key type (%d != %d, layer %d)\n", __func__, (int32_t) k->type, k_type_i_ref, il);
                return false;
            }
            uint64_t k_size_row_ref;
            io.read(&k_size_row_ref, sizeof(k_size_row_ref));
            const size_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
            if (k_size_row != k_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched key row size (%zu != %zu, layer %d)\n", __func__, k_size_row, (size_t) k_size_row_ref, il);
                return false;
            }
            if (cell_count > 0) {
                k_bufs[ikv].resize((size_t) cell_count * k_size_row);
                io.read(k_bufs[ikv].data(), k_bufs[ikv].size());
            }
        }
        std::vector<uint8_t> v_tmp;
        for (uint32_t ikv = 0; ikv < layers.size(); ++ikv) {
            const uint32_t il = layers[ikv].il;
            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);
            auto * v = layers[ikv].v_stream[strm];
            if (!v) {
                continue;
            }
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            if ((int32_t) v->type != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, (int32_t) v->type, v_type_i_ref, il);
                return false;
            }
            uint64_t v_size_row_ref;
            io.read(&v_size_row_ref, sizeof(v_size_row_ref));
            const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            if (v_size_row != v_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value row size (%zu != %zu, layer %d)\n", __func__, v_size_row, (size_t) v_size_row_ref, il);
                return false;
            }
            if (cell_count > 0) {
                v_tmp.resize((size_t) cell_count * v_size_row);
                io.read(v_tmp.data(), v_tmp.size());
                try {
                    if (sinfo.is_contiguous()) {
                        flash_streamer->write_tokens(ikv, sinfo.head(), cell_count, k_bufs[ikv].data(), v_tmp.data());
                    } else {
                        uint32_t i = 0;
                        while (i < cell_count) {
                            const uint32_t run_pos = sinfo.idxs[0][i];
                            uint32_t run_len = 1;
                            while (i + run_len < cell_count &&
                                   sinfo.idxs[0][i + run_len] == run_pos + run_len) {
                                ++run_len;
                            }
                            flash_streamer->write_tokens(ikv, run_pos, run_len,
                                    k_bufs[ikv].data() + (size_t) i * stream_k_row_bytes,
                                    v_tmp.data() + (size_t) i * v_size_row);
                            i += run_len;
                        }
                    }
                } catch (const std::exception & e) {
                    LLAMA_LOG_ERROR("%s: flash streamer write failed during state_read: %s\n", __func__, e.what());
                    return false;
                }
            }
        }
        return true;
    }

    // For each layer, read the keys for each cell, one row is one cell, read as one contiguous block
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[strm];

        // Read type of key
        int32_t k_type_i_ref;
        io.read(&k_type_i_ref, sizeof(k_type_i_ref));
        const int32_t k_type_i = (int32_t) k->type;
        if (k_type_i != k_type_i_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key type (%d != %d, layer %d)\n", __func__, k_type_i, k_type_i_ref, il);
            return false;
        }

        // Read row size of key
        uint64_t k_size_row_ref;
        io.read(&k_size_row_ref, sizeof(k_size_row_ref));
        const size_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        if (k_size_row != k_size_row_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key row size (%zu != %zu, layer %d)\n", __func__, k_size_row, (size_t) k_size_row_ref, il);
            return false;
        }

        if (cell_count) {
            if (sinfo.is_contiguous()) {
                // Fast path: contiguous cells, single memcpy
                io.read_tensor(k, sinfo.head() * k_size_row, cell_count * k_size_row);
            } else {
                // Slow path: scatter to non-contiguous positions
                for (uint32_t i = 0; i < cell_count; ++i) {
                    const size_t dst_offset = sinfo.idxs[0][i] * k_size_row;
                    io.read_tensor(k, dst_offset, k_size_row);
                }
            }
        }
    }

    if (!this->v_trans) {
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read row size of value
            uint64_t v_size_row_ref;
            io.read(&v_size_row_ref, sizeof(v_size_row_ref));
            const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            if (v_size_row != v_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value row size (%zu != %zu, layer %d)\n", __func__, v_size_row, (size_t) v_size_row_ref, il);
                return false;
            }

            if (cell_count) {
                if (sinfo.is_contiguous()) {
                    // Fast path: contiguous cells, single memcpy
                    io.read_tensor(v, sinfo.head() * v_size_row, cell_count * v_size_row);
                } else {
                    // Slow path: scatter to non-contiguous positions
                    for (uint32_t i = 0; i < cell_count; ++i) {
                        const size_t dst_offset = sinfo.idxs[0][i] * v_size_row;
                        io.read_tensor(v, dst_offset, v_size_row);
                    }
                }
            }
        }
    } else {
        // For each layer, read the values for each cell (transposed)
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read element size of value
            uint32_t v_size_el_ref;
            io.read(&v_size_el_ref, sizeof(v_size_el_ref));
            const size_t v_size_el = ggml_type_size(v->type);
            if (v_size_el != v_size_el_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value element size (%zu != %zu, layer %d)\n", __func__, v_size_el, (size_t) v_size_el_ref, il);
                return false;
            }

            // Read GQA embedding size
            uint32_t n_embd_v_gqa_ref;
            io.read(&n_embd_v_gqa_ref, sizeof(n_embd_v_gqa_ref));
            if (n_embd_v_gqa != n_embd_v_gqa_ref) {
                LLAMA_LOG_ERROR("%s: mismatched GQA embedding size (%u != %u, layer %d)\n", __func__, n_embd_v_gqa, n_embd_v_gqa_ref, il);
                return false;
            }

            if (cell_count) {
                const uint32_t alloc_size = get_alloc_size();
                if (sinfo.is_contiguous()) {
                    // Fast path: contiguous cells
                    const uint32_t h = sinfo.head();
                    for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                        const size_t dst_offset = (h + j * alloc_size) * v_size_el;
                        io.read_tensor(v, dst_offset, cell_count * v_size_el);
                    }
                } else {
                    // Slow path: scatter to non-contiguous positions
                    for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                        for (uint32_t i = 0; i < cell_count; ++i) {
                            const size_t dst_offset = (sinfo.idxs[0][i] + j * alloc_size) * v_size_el;
                            io.read_tensor(v, dst_offset, v_size_el);
                        }
                    }
                }
            }
        }
    }

    return true;
}

//
// llama_kv_cache_context
//

llama_kv_cache_context::llama_kv_cache_context(llama_memory_status status) : status(status) {}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv) {
    n_kv = kv->get_alloc_size();

    const uint32_t n_stream = kv->get_n_stream();

    // create a dummy slot info - the actual data is irrelevant. we just need to build the graph
    sinfos.resize(1);
    sinfos[0].s0 = 0;
    sinfos[0].s1 = n_stream - 1;
    sinfos[0].idxs.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        sinfos[0].strm.push_back(s);
        sinfos[0].idxs[s].resize(1, 0);
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_context * lctx,
        bool do_shift,
        stream_copy_info sc_info) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), lctx(lctx), do_shift(do_shift), sc_info(std::move(sc_info)) {
    if (!do_shift && this->sc_info.empty()) {
        status = LLAMA_MEMORY_STATUS_NO_UPDATE;
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_kv_cache::slot_info_vec_t sinfos,
        std::vector<llama_ubatch> ubatches) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), sinfos(std::move(sinfos)), ubatches(std::move(ubatches)) {
}

llama_kv_cache_context::~llama_kv_cache_context() = default;

bool llama_kv_cache_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (++i_cur >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_kv_cache_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    // no ubatches -> this is a KV cache update
    if (ubatches.empty()) {
        kv->update(lctx, do_shift, sc_info);

        return true;
    }

    if (kv->is_paged()) {
        if (i_cur == 0) {
            if (!kv->ensure_capacity_for_sinfos(sinfos)) {
                return false;
            }
        } else {
            if (!kv->ensure_capacity_for_sinfo(sinfos[i_cur])) {
                return false;
            }
        }
    }

    kv->apply_ubatch(sinfos[i_cur], ubatches[i_cur]);
    n_kv = kv->get_n_kv(sinfos[i_cur]);

    return true;
}

llama_memory_status llama_kv_cache_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_cur];
}

uint64_t llama_kv_cache_context::get_storage_gen() const {
    return kv ? kv->get_storage_gen() : 0;
}

uint32_t llama_kv_cache_context::get_n_kv() const {
    return n_kv;
}

ggml_type llama_kv_cache_context::type_k() const {
    return kv->type_k();
}

ggml_type llama_kv_cache_context::type_v() const {
    return kv->type_v();
}

ggml_tensor * llama_kv_cache_context::get_k(ggml_context * ctx, int32_t il) const {
    return kv->get_k(ctx, il, n_kv, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::get_v(ggml_context * ctx, int32_t il) const {
    return kv->get_v(ctx, il, n_kv, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const {
    return kv->cpy_k(ctx, k_cur, k_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const {
    return kv->cpy_v(ctx, v_cur, v_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_k_idxs(ctx, ubatch);
}

ggml_tensor * llama_kv_cache_context::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_v_idxs(ctx, ubatch);
}

ggml_tensor * llama_kv_cache_context::build_input_k_rot(ggml_context * ctx) const {
    return kv->build_input_k_rot(ctx);
}

ggml_tensor * llama_kv_cache_context::build_input_v_rot(ggml_context * ctx) const {
    return kv->build_input_v_rot(ctx);
}

void llama_kv_cache_context::set_input_k_shift(ggml_tensor * dst) const {
    kv->set_input_k_shift(dst);
}

void llama_kv_cache_context::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_k_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_v_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_kq_mask(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const {
    kv->set_input_kq_mask(dst, ubatch, causal_attn);
}

void llama_kv_cache_context::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_pos_bucket(dst, ubatch);
}

void llama_kv_cache_context::set_input_k_rot(ggml_tensor * dst) const {
    kv->set_input_k_rot(dst);
}

void llama_kv_cache_context::set_input_v_rot(ggml_tensor * dst) const {
    kv->set_input_v_rot(dst);
}

//
// Active Flash KV Streaming (Tier 2 — 1-layer backend staging + 2-slot async 3:1 / QSA streamer)
//

bool llama_kv_cache::allocate_stream_staging(
        uint32_t                   alloc_cells,
        ggml_backend_buffer_type_t buft,
        ggml_context_ptr         & out_ctx_k,
        ggml_backend_buffer_ptr  & out_buf_k,
        ggml_context_ptr         & out_ctx_v,
        ggml_backend_buffer_ptr  & out_buf_v,
        ggml_tensor             *& out_k,
        ggml_tensor             *& out_v,
        ggml_tensor             *& out_k_view,
        ggml_tensor             *& out_v_view) const {
    if (!buft || layers.empty() || alloc_cells == 0) {
        return false;
    }
    const auto & l0 = layers[0];
    ggml_init_params init_params = {
        /*.mem_size   =*/ (size_t) (2u * ggml_tensor_overhead() + 1024u),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    // Allocate K and V into two separate backend buffers so at 1M Q8_0 each buffer is 544 MiB
    // instead of a single 1,088 MiB allocation that would exceed Hexagon's 1 GiB static mbuf limit.
    ggml_context_ptr ctx_k(ggml_init(init_params));
    ggml_context_ptr ctx_v(ggml_init(init_params));
    if (!ctx_k || !ctx_v) {
        return false;
    }
    ggml_tensor * k = ggml_new_tensor_3d(ctx_k.get(), type_k_cfg, l0.n_embd_k_gqa, alloc_cells, 1);
    ggml_tensor * v = ggml_new_tensor_3d(ctx_v.get(), type_v_cfg, l0.n_embd_v_gqa, alloc_cells, 1);
    ggml_format_name(k, "cache_%sstream_k", name_tag_str.c_str());
    ggml_format_name(v, "cache_%sstream_v", name_tag_str.c_str());
    ggml_tensor * kv_view = ggml_view_2d(ctx_k.get(), k, l0.n_embd_k_gqa, alloc_cells, k->nb[1], 0);
    ggml_tensor * vv_view = ggml_view_2d(ctx_v.get(), v, l0.n_embd_v_gqa, alloc_cells, v->nb[1], 0);

    ggml_backend_buffer_ptr buf_k(ggml_backend_alloc_ctx_tensors_from_buft(ctx_k.get(), buft));
    if (!buf_k) {
        return false;
    }
    ggml_backend_buffer_ptr buf_v(ggml_backend_alloc_ctx_tensors_from_buft(ctx_v.get(), buft));
    if (!buf_v) {
        return false;
    }
    ggml_backend_buffer_clear(buf_k.get(), 0);
    ggml_backend_buffer_clear(buf_v.get(), 0);

    out_ctx_k  = std::move(ctx_k);
    out_buf_k  = std::move(buf_k);
    out_ctx_v  = std::move(ctx_v);
    out_buf_v  = std::move(buf_v);
    out_k      = k;
    out_v      = v;
    out_k_view = kv_view;
    out_v_view = vv_view;
    return true;
}

bool llama_kv_cache::can_enable_flash_streaming() const {
    if (hparams.no_alloc || evicted || flash_streaming.load(std::memory_order_acquire) || v_trans || n_stream != 1) {
        return false;
    }
    if (layers.size() < 4) {
        // 1 backend staging layer + 2 host staging slots = 3 layers; need >= 4 layers to save net RAM
        return false;
    }
    if (!sc_info.empty() || get_has_shift()) {
        return false;
    }
    const auto & l0 = layers[0];
    if (!l0.k || !l0.v || !l0.k->buffer || !l0.v->buffer) {
        return false;
    }
    ggml_backend_buffer_type_t buft0 = ggml_backend_buffer_get_type(l0.k->buffer);
    ggml_backend_dev_t dev0 = model.dev_layer(l0.il);
    for (const auto & layer : layers) {
        if (!layer.k || !layer.v || !layer.k->buffer || !layer.v->buffer) {
            return false;
        }
        if (layer.k->type != l0.k->type || layer.v->type != l0.v->type ||
            layer.n_embd_k_gqa != l0.n_embd_k_gqa || layer.n_embd_v_gqa != l0.n_embd_v_gqa) {
            return false;
        }
        if (ggml_backend_buffer_get_type(layer.k->buffer) != buft0 ||
            ggml_backend_buffer_get_type(layer.v->buffer) != buft0) {
            return false;
        }
        // Guard against cross-backend split->inputs static copies: every Full-Attn
        // layer must execute on the same device and that device must directly support buft0.
        ggml_backend_dev_t dev = model.dev_layer(layer.il);
        if (dev != dev0) {
            return false;
        }
        if (dev && !ggml_backend_dev_supports_buft(dev, buft0)) {
            return false;
        }
    }
    return estimate_flash_streaming_savings() > 0;
}

size_t llama_kv_cache::estimate_flash_streaming_savings() const {
    if (hparams.no_alloc || evicted || flash_streaming || layers.size() < 4 || !layers[0].k || !layers[0].v) {
        return 0;
    }
    const uint32_t alloc_cells = get_alloc_size();
    const size_t k_row = ggml_row_size(layers[0].k->type, layers[0].n_embd_k_gqa);
    const size_t v_row = ggml_row_size(layers[0].v->type, layers[0].n_embd_v_gqa);
    const size_t cur_backend = total_size();
    const size_t k_slab = ((size_t) alloc_cells * k_row + 4095u) & ~size_t(4095u);
    const size_t v_slab = ((size_t) alloc_cells * v_row + 4095u) & ~size_t(4095u);
    const size_t one_backend = (size_t) alloc_cells * (k_row + v_row);
    const size_t two_host    = 2u * (k_slab + v_slab);
    const size_t stream_ram  = one_backend + two_host;
    return cur_backend > stream_ram ? cur_backend - stream_ram : 0;
}

size_t llama_kv_cache::compute_default_qsa_cache_bytes(
        uint32_t k_row,
        uint32_t v_row,
        uint32_t block_tokens) const {
    if (layers.empty() || kv_size_max == 0 || (k_row == 0 && v_row == 0)) {
        return 0;
    }
    const uint64_t n_layers  = (uint64_t) layers.size();
    const uint64_t row_bytes = (uint64_t) k_row + (uint64_t) v_row;
    const uint64_t logical_full_kv_max = n_layers * (uint64_t) kv_size_max * row_bytes;
    const uint64_t max_quarter_kv      = logical_full_kv_max / 4u;
    if (max_quarter_kv == 0) {
        return 0;
    }

    const uint32_t qsa_top_k = std::max<uint32_t>(hparams.indexer_top_k, 2048u);
    const uint64_t ws_tokens = std::min<uint64_t>((uint64_t) kv_size_max, (uint64_t) qsa_top_k);

    uint32_t min_qsa_r = 0;
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;
        if (il < hparams.dsv4_compress_ratios.size() && hparams.dsv4_compress_ratios[il] > 0) {
            const uint32_t r = hparams.dsv4_compress_ratios[il];
            min_qsa_r = (min_qsa_r == 0) ? r : std::min(min_qsa_r, r);
        }
    }
    // Account for block-packing amplification (e.g. r=4 scattered blocks inside B=8 interleaved
    // storage blocks -> up to 2x blocks touched per top-k token) plus multi-step reuse headroom.
    // This sizes Qwen4 Q8_0 at 64-96 MiB and F16 (~80 MiB 1-step WS) at 120-128 MiB, preventing
    // both paged-KV 1-page collapse (680 KiB) and F16 64 MiB Belady thrashing while remaining
    // bounded by logical_full_kv_max / 4 and immediately reclaimable to 0 B under pressure.
    const uint64_t pack_num = (min_qsa_r > 0 && block_tokens > min_qsa_r)
        ? std::min<uint64_t>((uint64_t) block_tokens, 2u * (uint64_t) min_qsa_r)
        : 1u;
    const uint64_t pack_den = (min_qsa_r > 0 && block_tokens > min_qsa_r)
        ? (uint64_t) min_qsa_r
        : 1u;
    const uint64_t reuse_num = (kv_size_max > 131072u) ? 2u : 3u;
    const uint64_t reuse_den = (kv_size_max > 131072u) ? 1u : 2u;

    const uint64_t ws_raw_bytes = n_layers * ws_tokens * row_bytes;
    const uint64_t target_bytes = (ws_raw_bytes * pack_num * reuse_num) / (pack_den * reuse_den);

    constexpr uint64_t kMinQsaCacheBytes =  64ull * 1024ull * 1024ull;
    constexpr uint64_t kMaxQsaCacheBytes = 128ull * 1024ull * 1024ull;
    const uint64_t clamped = std::min<uint64_t>(kMaxQsaCacheBytes, std::max<uint64_t>(kMinQsaCacheBytes, target_bytes));
    return (size_t) std::min<uint64_t>(clamped, max_quarter_kv);
}

size_t llama_kv_cache::enable_flash_streaming(const std::string & backing_path) {
    if (!can_enable_flash_streaming() || backing_path.empty()) {
        return 0;
    }

    if (sync_cb) {
        sync_cb();
    }

    const uint32_t alloc_cells = get_alloc_size();
    const uint32_t n_live      = get_used_cells_max_p1();
    const size_t   old_backend = total_size();

    const auto & l0 = layers[0];
    ggml_backend_buffer_type_t buft0 = ggml_backend_buffer_get_type(l0.k->buffer);
    const uint32_t k_row = (uint32_t) ggml_row_size(l0.k->type, l0.n_embd_k_gqa);
    const uint32_t v_row = (uint32_t) ggml_row_size(l0.v->type, l0.n_embd_v_gqa);

    llama_qwen4_kv_streamer::config cfg{};
    cfg.n_fa_layers        = (uint32_t) layers.size();
    cfg.n_ctx_max          = kv_size_max;
    cfg.k_row_bytes        = k_row;
    cfg.v_row_bytes        = v_row;
    cfg.idx_row_bytes      = 0; // Indexer K stays resident in backend RAM for QSA top-k scoring
    cfg.n_slots            = 2;
    // Cap initial host staging to <= 16K tokens (~34 MiB for 2 Q8_0 slots); Mode B2 QSA gather
    // chunks to <= 16K so host staging never bloats to 2.13 GiB at 1M, while dense B1 grows on demand.
    cfg.staging_cap_tokens = std::min(alloc_cells, kMaxQsaGatherTokens);
    cfg.backing_path       = backing_path;
    cfg.unlink_on_open     = true;
    cfg.unlink_on_close    = true;
    // Match interleaved block granularity to fine-grained QSA compression ratios (e.g. Qwen4 r=4):
    // 64-token blocks (68 KiB) cause 16x read amplification on scattered r=4 QSA gathers and blow
    // up the 10-layer working set (~238 MiB > 96 MiB LRU -> 0% thrashing); 8-token blocks (8.5 KiB
    // RAM / 12 KiB aligned on disk) cut read amp 5.7x and fit ~2.2-3x inside the 96 MiB LRU!
    uint32_t min_qsa_r = 0;
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;
        if (il < hparams.dsv4_compress_ratios.size() && hparams.dsv4_compress_ratios[il] > 0) {
            const uint32_t r = (uint32_t) hparams.dsv4_compress_ratios[il];
            min_qsa_r = (min_qsa_r == 0) ? r : std::min(min_qsa_r, r);
        }
    }
    if (min_qsa_r > 0 && min_qsa_r <= 8u) {
        cfg.block_tokens = 8u;
    }
    if (kv_cfg.kv_offload_block_tokens > 0u) {
        cfg.block_tokens = kv_cfg.kv_offload_block_tokens;
    }
    // Auto-enable a bounded QSA Hot-Block RAM LRU cache when LLAMA_QWEN4_KV_QSA_CACHE_MB is not
    // explicitly set: sizes against the logical QSA working set (using kv_size_max, NOT currently
    // allocated paged KV pages!) clamped to [64 MiB, 128 MiB] and bounded by logical_full_kv_max / 4.
    // Always reclaimable to 0 bytes under pressure and restorable once RAM recovers.
    const bool   qsa_env_disabled  = kv_cfg.qsa_cache_mb_set && (kv_cfg.qsa_cache_bytes == 0);
    const size_t default_qsa_bytes = kv_cfg.qsa_cache_mb_set
        ? kv_cfg.qsa_cache_bytes
        : compute_default_qsa_cache_bytes(k_row, v_row, cfg.block_tokens);
    cfg.qsa_block_cache_bytes = default_qsa_bytes;

    std::unique_ptr<llama_qwen4_kv_streamer> new_streamer;
    try {
        new_streamer = std::make_unique<llama_qwen4_kv_streamer>(cfg);
        if (n_live > 0) {
            // Transfer in fixed 2048-token chunks (aligned to 64-token interleaved blocks) so
            // activating Tier 2 under memory pressure avoids a full-layer heap spike
            // (128K Q8_0: ~133 MiB -> <= 2.13 MiB, -98.4%; F16: ~256 MiB -> <= 4.0 MiB).
            constexpr uint32_t kFlashTransferChunkTokens = 2048;
            const uint32_t chunk_cap = std::min<uint32_t>(n_live, kFlashTransferChunkTokens);
            std::vector<uint8_t> k_tmp((size_t) chunk_cap * k_row);
            std::vector<uint8_t> v_tmp((size_t) chunk_cap * v_row);
            for (uint32_t ikv = 0; ikv < layers.size(); ++ikv) {
                for (uint32_t pos = 0; pos < n_live; ) {
                    const uint32_t chunk = std::min<uint32_t>(chunk_cap, n_live - pos);
                    const size_t k_off = (size_t) pos * k_row;
                    const size_t v_off = (size_t) pos * v_row;
                    const size_t k_len = (size_t) chunk * k_row;
                    const size_t v_len = (size_t) chunk * v_row;
                    ggml_backend_tensor_get(layers[ikv].k, k_tmp.data(), k_off, k_len);
                    ggml_backend_tensor_get(layers[ikv].v, v_tmp.data(), v_off, v_len);
                    new_streamer->write_tokens(ikv, pos, chunk, k_tmp.data(), v_tmp.data());
                    pos += chunk;
                }
            }
        }
    } catch (const std::exception & e) {
        LLAMA_LOG_WARN("%s: failed to initialize flash KV streamer at '%s': %s (keeping RAM KV intact)\n",
                __func__, backing_path.c_str(), e.what());
        new_streamer.reset();
        std::remove(backing_path.c_str());
        return 0;
    }

    ggml_context_ptr        new_ctx_k;
    ggml_backend_buffer_ptr new_buf_k;
    ggml_context_ptr        new_ctx_v;
    ggml_backend_buffer_ptr new_buf_v;
    ggml_tensor * new_k      = nullptr;
    ggml_tensor * new_v      = nullptr;
    ggml_tensor * new_k_view = nullptr;
    ggml_tensor * new_v_view = nullptr;
    if (!allocate_stream_staging(alloc_cells, buft0,
            new_ctx_k, new_buf_k, new_ctx_v, new_buf_v,
            new_k, new_v, new_k_view, new_v_view)) {
        LLAMA_LOG_WARN("%s: failed to allocate 1-layer flash KV staging buffers (keeping RAM KV intact)\n", __func__);
        new_streamer.reset();
        std::remove(backing_path.c_str());
        return 0;
    }

    const size_t new_backend = ggml_backend_buffer_get_size(new_buf_k.get()) +
                               ggml_backend_buffer_get_size(new_buf_v.get());
    const size_t host_ram    = new_streamer->staging_ram_bytes();
    if (old_backend <= new_backend + host_ram) {
        LLAMA_LOG_INFO("%s: flash KV streaming would not save net RAM (old=%zu <= new_backend=%zu + host=%zu)\n",
                __func__, old_backend, new_backend, host_ram);
        new_buf_v.reset();
        new_ctx_v.reset();
        new_buf_k.reset();
        new_ctx_k.reset();
        new_streamer.reset();
        std::remove(backing_path.c_str());
        return 0;
    }

    // Commit: release full N-layer backend buffers and point all layers to the 1-layer staging tensor
    if (paged_enabled) {
        for (auto & g : storage_groups) {
            if (g.ctx) {
                for (ggml_tensor * t = ggml_get_first_tensor(g.ctx.get()); t != nullptr; t = ggml_get_next_tensor(g.ctx.get(), t)) {
                    t->data   = nullptr;
                    t->buffer = nullptr;
                }
            }
            g.buf.reset();
            g.ctx.reset();
        }
    } else {
        stream_orig_layers.resize(layers.size());
        for (size_t i = 0; i < layers.size(); ++i) {
            stream_orig_layers[i].k        = layers[i].k;
            stream_orig_layers[i].v        = layers[i].v;
            stream_orig_layers[i].k_stream = layers[i].k_stream;
            stream_orig_layers[i].v_stream = layers[i].v_stream;
        }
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

    stream_buft        = buft0;
    stream_ctx_k       = std::move(new_ctx_k);
    stream_buf_k       = std::move(new_buf_k);
    stream_ctx_v       = std::move(new_ctx_v);
    stream_buf_v       = std::move(new_buf_v);
    stream_k           = new_k;
    stream_v           = new_v;
    stream_k_view      = new_k_view;
    stream_v_view      = new_v_view;
    stream_k_row_bytes = k_row;
    stream_v_row_bytes = v_row;
    const size_t net_saved = old_backend - (new_backend + host_ram);
    {
        std::lock_guard<std::mutex> lk(flash_streamer_mu);
        flash_streamer              = std::move(new_streamer);
        flash_backing_path          = backing_path;
        qsa_cache_default_bytes     = default_qsa_bytes;
        qsa_window_limit_bytes      = SIZE_MAX;
        qsa_cache_env_disabled      = qsa_env_disabled;
        qsa_cache_pressure_released = false;
        stream_backend_saved        = old_backend - new_backend;
        flash_streaming.store(true, std::memory_order_release);
    }

    for (auto & layer : layers) {
        layer.k = stream_k;
        layer.v = stream_v;
        layer.k_stream.assign(1, stream_k_view);
        layer.v_stream.assign(1, stream_v_view);
    }

    ++buf_gen;
    ++storage_gen;

    LLAMA_LOG_INFO("%s: activated active Flash KV streaming (%zu layers -> 1 backend + 2 host slots, "
                   "n_live=%u/%u, old=%.2f MiB, staging=%.2f+%.2f MiB, net_saved=%.2f MiB, path=%s)\n",
                   __func__, layers.size(), n_live, alloc_cells,
                   old_backend / (1024.0 * 1024.0),
                   new_backend / (1024.0 * 1024.0),
                   host_ram / (1024.0 * 1024.0),
                   net_saved / (1024.0 * 1024.0),
                   backing_path.c_str());
    return net_saved;
}

bool llama_kv_cache::disable_flash_streaming() {
    if (!flash_streaming) {
        return true;
    }

    if (sync_cb) {
        sync_cb();
    }

    const uint32_t n_live = get_used_cells_max_p1();
    uint32_t alloc_cells  = get_alloc_size();
    uint32_t restore_pages = n_pages_alloc;
    if (paged_enabled && alloc_cells == 0) {
        // Recover cleanly if a prior double-OOM during streaming resize left n_pages_alloc == 0.
        restore_pages = std::max(n_pages_min, (n_live + page_size - 1) / page_size);
        alloc_cells   = std::min(kv_size_max, restore_pages * page_size);
    }
    if (alloc_cells == 0) {
        LLAMA_LOG_WARN("%s: cannot restore Flash KV buffers with alloc_cells=0\n", __func__);
        return false;
    }

    if (paged_enabled) {
        std::vector<uint8_t> staging;
        for (size_t g = 0; g < storage_groups.size(); ++g) {
            if (!resize_storage_group(storage_groups[g], /*old_alloc_cells=*/ 0, alloc_cells, /*copy_cells=*/ 0, /*skip_zero_cells=*/ 0, staging)) {
                for (size_t rb = 0; rb < g; ++rb) {
                    storage_groups[rb].buf.reset();
                    storage_groups[rb].ctx.reset();
                }
                for (auto & layer : layers) {
                    layer.k = stream_k;
                    layer.v = stream_v;
                    if (stream_k_view && stream_v_view) {
                        layer.k_stream.assign(1, stream_k_view);
                        layer.v_stream.assign(1, stream_v_view);
                    } else {
                        layer.k_stream.clear();
                        layer.v_stream.clear();
                    }
                }
                LLAMA_LOG_WARN("%s: OOM reallocating full paged KV buffers; retaining Flash KV streaming\n", __func__);
                return false;
            }
        }
    } else {
        for (size_t e = 0; e < ctxs_bufs.size(); ++e) {
            auto & entry = ctxs_bufs[e];
            ggml_backend_buffer_t new_buf = ggml_backend_alloc_ctx_tensors_from_buft(entry.ctx.get(), entry.buft);
            if (!new_buf) {
                for (size_t rb = 0; rb < e; ++rb) {
                    if (ctxs_bufs[rb].ctx) {
                        for (ggml_tensor * t = ggml_get_first_tensor(ctxs_bufs[rb].ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctxs_bufs[rb].ctx.get(), t)) {
                            t->data   = nullptr;
                            t->buffer = nullptr;
                        }
                    }
                    ctxs_bufs[rb].buf.reset();
                }
                LLAMA_LOG_WARN("%s: OOM reallocating full KV buffers; retaining Flash KV streaming\n", __func__);
                return false;
            }
            ggml_backend_buffer_clear(new_buf, 0);
            entry.buf.reset(new_buf);
        }
        for (size_t i = 0; i < layers.size() && i < stream_orig_layers.size(); ++i) {
            layers[i].k        = stream_orig_layers[i].k;
            layers[i].v        = stream_orig_layers[i].v;
            layers[i].k_stream = stream_orig_layers[i].k_stream;
            layers[i].v_stream = stream_orig_layers[i].v_stream;
        }
    }

    if (n_live > 0 && flash_streamer) {
        try {
            flash_streamer->flush_dirty_tail_blocks();
            for (uint32_t ikv = 0; ikv < layers.size(); ++ikv) {
                const auto view = flash_streamer->acquire_layer(ikv, n_live);
                ggml_backend_tensor_set(layers[ikv].k, view.k_data, 0, (size_t) n_live * stream_k_row_bytes);
                ggml_backend_tensor_set(layers[ikv].v, view.v_data, 0, (size_t) n_live * stream_v_row_bytes);
            }
        } catch (const std::exception & e) {
            LLAMA_LOG_ERROR("%s: failed to read back Flash KV layers during restore: %s\n", __func__, e.what());
            // Roll back to active streaming cleanly so data is not lost
            if (paged_enabled) {
                for (auto & g : storage_groups) {
                    g.buf.reset();
                    g.ctx.reset();
                }
            } else {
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
            for (auto & layer : layers) {
                layer.k = stream_k;
                layer.v = stream_v;
                if (stream_k_view && stream_v_view) {
                    layer.k_stream.assign(1, stream_k_view);
                    layer.v_stream.assign(1, stream_v_view);
                } else {
                    layer.k_stream.clear();
                    layer.v_stream.clear();
                }
            }
            return false;
        }
    }

    if (paged_enabled) {
        n_pages_alloc = restore_pages;
        kv_size_alloc = alloc_cells;
    }
    flash_streaming.store(false, std::memory_order_release);
    teardown_flash_streamer_files();
    stream_orig_layers.clear();
    stream_buf_k.reset();
    stream_ctx_k.reset();
    stream_buf_v.reset();
    stream_ctx_v.reset();
    stream_k           = nullptr;
    stream_v           = nullptr;
    stream_k_view      = nullptr;
    stream_v_view      = nullptr;
    ++buf_gen;
    ++storage_gen;

    LLAMA_LOG_INFO("%s: restored full %zu-layer RAM KV buffers (n_live=%u/%u, %.2f MiB)\n",
                   __func__, layers.size(), n_live, alloc_cells, total_size() / (1024.0 * 1024.0));
    return true;
}

uint32_t llama_kv_cache::unified_staging_tokens(uint32_t live, uint32_t qsa_min) {
    // B1 reads the entire history. B2 splits even a large union into bounded reads.
    return live > qsa_min ? std::min(live, kMaxQsaGatherTokens) : live;
}

size_t llama_kv_cache::unified_bytes(size_t * evictable_qsa, uint32_t staging_tokens) const {
    size_t bytes = total_size();
    size_t hot = 0;
    if (is_flash_streaming()) {
        std::lock_guard<std::mutex> lk(flash_streamer_mu);
        if (flash_streamer) {
            hot = flash_streamer->qsa_cache_bytes();
            bytes += flash_streamer->staging_ram_bytes() + hot;
            if (staging_tokens > flash_streamer->staging_capacity_tokens()) {
                bytes += flash_streamer->staging_growth_peak_bytes(staging_tokens);
            }
        }
    }
    if (evictable_qsa) {
        *evictable_qsa = hot;
    }
    return bytes;
}

bool llama_kv_cache::reserve_unified_staging(uint32_t staging_tokens) {
    if (staging_tokens == 0 || !is_flash_streaming()) {
        return true;
    }
    try {
        std::lock_guard<std::mutex> lk(flash_streamer_mu);
        if (flash_streamer && staging_tokens > flash_streamer->staging_capacity_tokens()) {
            flash_streamer->ensure_staging_capacity(staging_tokens);
        }
        return true;
    } catch (const std::exception & e) {
        LLAMA_LOG_ERROR("%s: cannot reserve staging for %u tokens: %s\n", __func__, staging_tokens, e.what());
        return false;
    }
}

size_t llama_kv_cache::set_unified_qsa_limit(size_t available) {
    if (!is_flash_streaming()) {
        return 0;
    }
    std::lock_guard<std::mutex> lk(flash_streamer_mu);
    if (!flash_streamer) {
        return 0;
    }
    // A local window constraint can disappear on the next microbatch.
    // A system pressure release must wait for its own high watermark.
    qsa_window_limit_bytes = available;
    if (qsa_cache_env_disabled) {
        return 0;
    }
    const size_t limit = qsa_cache_pressure_released ? 0 : std::min(available, qsa_cache_default_bytes);
    if (limit != flash_streamer->qsa_cache_capacity_bytes()) {
        flash_streamer->set_qsa_cache_bytes(limit);
    }
    return limit;
}

bool llama_kv_cache::full_kv_fits_unified_window() const {
    std::lock_guard<std::mutex> lk(flash_streamer_mu);
    if (!flash_streamer || qsa_window_limit_bytes == SIZE_MAX) {
        return true;
    }
    // Full KV replaces both host slots and the LRU. The published room
    // already includes all LRU bytes, so count only the slots as credit.
    const size_t host = flash_streamer->staging_ram_bytes();
    return stream_backend_saved <= host || stream_backend_saved - host <= qsa_window_limit_bytes;
}

llama_kv_cache::stream_usage llama_kv_cache::flash_streaming_usage() const {
    std::lock_guard<std::mutex> lk(flash_streamer_mu);
    if (!flash_streaming.load(std::memory_order_acquire) || !flash_streamer) {
        return {};
    }
    return { stream_backend_saved, flash_streamer->staging_ram_bytes() + flash_streamer->qsa_cache_bytes() };
}

size_t llama_kv_cache::flash_streaming_restore_peak_bytes() const {
    // disable_flash_streaming() allocates all full FA buffers before dropping
    // the streaming buffers, which are already reflected in MemAvailable.
    const uint32_t live = get_used_cells_max_p1();
    size_t full, staging_growth;
    {
        std::lock_guard<std::mutex> lk(flash_streamer_mu);
        if (!flash_streaming.load(std::memory_order_acquire) || !flash_streamer) {
            return 0;
        }
        full = stream_backend_saved;
        staging_growth = flash_streamer->staging_growth_peak_bytes(live);
    }
    full += stream_backend_bytes();
    if (paged_enabled && get_alloc_size() == 0) {
        // Match the recovery geometry after a failed staging resize and rollback.
        const uint32_t pages = std::max(n_pages_min, (live + page_size - 1) / page_size);
        const size_t cells = std::min(kv_size_max, pages * page_size);
        const size_t align = ggml_backend_buft_get_alignment(stream_buft);
        full = layers.size() * (GGML_PAD(cells * stream_k_row_bytes, align) +
                                GGML_PAD(cells * stream_v_row_bytes, align));
    }
    return full + staging_growth;
}

size_t llama_kv_cache::flash_streaming_qsa_cache_bytes() const {
    std::lock_guard<std::mutex> lk(flash_streamer_mu);
    return (flash_streaming.load(std::memory_order_acquire) && flash_streamer)
        ? flash_streamer->qsa_cache_bytes() : 0;
}

size_t llama_kv_cache::flash_streaming_qsa_cache_capacity_bytes() const {
    std::lock_guard<std::mutex> lk(flash_streamer_mu);
    return (flash_streaming.load(std::memory_order_acquire) && flash_streamer)
        ? flash_streamer->qsa_cache_capacity_bytes() : 0;
}

size_t llama_kv_cache::flash_streaming_qsa_cache_default_bytes() const {
    std::lock_guard<std::mutex> lk(flash_streamer_mu);
    return (flash_streaming.load(std::memory_order_acquire) && flash_streamer)
        ? qsa_cache_default_bytes : 0;
}

size_t llama_kv_cache::flash_streaming_qsa_cache_restore_bytes() const {
    std::lock_guard<std::mutex> lk(flash_streamer_mu);
    if (!flash_streaming.load(std::memory_order_acquire) || !flash_streamer ||
        qsa_cache_env_disabled || !qsa_cache_pressure_released) {
        return 0;
    }
    return qsa_cache_default_bytes;
}

uint32_t llama_kv_cache::flash_streaming_staging_cap_tokens() const {
    std::lock_guard<std::mutex> lk(flash_streamer_mu);
    return (flash_streaming.load(std::memory_order_acquire) && flash_streamer)
        ? flash_streamer->staging_capacity_tokens() : 0;
}

size_t llama_kv_cache::release_flash_qsa_cache() {
    std::lock_guard<std::mutex> lk(flash_streamer_mu);
    if (!flash_streaming.load(std::memory_order_acquire) || !flash_streamer) {
        return 0;
    }
    const size_t freed    = flash_streamer->qsa_cache_bytes();
    flash_streamer->set_qsa_cache_bytes(0);
    if (!qsa_cache_env_disabled && qsa_cache_default_bytes > 0) {
        qsa_cache_pressure_released = true;
    }
    return freed;
}

size_t llama_kv_cache::restore_flash_qsa_cache(bool require_window) {
    std::unique_lock<std::mutex> lk(flash_streamer_mu);
    if (require_window && qsa_window_limit_bytes == SIZE_MAX) {
        return 0;
    }
    if (!flash_streaming.load(std::memory_order_acquire) || !flash_streamer ||
        qsa_cache_env_disabled || !qsa_cache_pressure_released || qsa_cache_default_bytes == 0) {
        return 0;
    }
    const size_t restored = std::min(qsa_cache_default_bytes, qsa_window_limit_bytes);
    flash_streamer->set_qsa_cache_bytes(restored);
    qsa_cache_pressure_released = false;
    lk.unlock(); // A log callback may query pressure stats.
    LLAMA_LOG_INFO("%s: restored Flash KV QSA hot-block LRU cache capacity to %.2f MiB\n",
                   __func__, restored / (1024.0 * 1024.0));
    return restored;
}

llama_qwen4_kv_streamer::stats llama_kv_cache::flash_streaming_stats(stream_usage * usage) const {
    std::lock_guard<std::mutex> lk(flash_streamer_mu);
    if (usage) {
        *usage = {};
    }
    llama_qwen4_kv_streamer::stats out = accum_stream_stats;
    if (flash_streamer) {
        const auto cur = flash_streamer->get_stats();
        if (usage && flash_streaming.load(std::memory_order_acquire)) {
            *usage = { stream_backend_saved, flash_streamer->staging_ram_bytes() + (size_t) cur.qsa_cache_bytes };
        }
        out.prefetch_reqs       += cur.prefetch_reqs;
        out.prefetch_bytes      += cur.prefetch_bytes;
        out.prefetch_io_us      += cur.prefetch_io_us;
        out.acquire_stall_us    += cur.acquire_stall_us;
        out.append_bytes        += cur.append_bytes;
        out.qsa_gather_calls    += cur.qsa_gather_calls;
        out.qsa_gather_bytes    += cur.qsa_gather_bytes;
        out.qsa_gather_us       += cur.qsa_gather_us;
        out.qsa_pread_syscalls  += cur.qsa_pread_syscalls;
        out.qsa_cache_hits      += cur.qsa_cache_hits;
        out.qsa_cache_misses    += cur.qsa_cache_misses;
        out.qsa_cache_evictions += cur.qsa_cache_evictions;
        out.fdatasync_calls     += cur.fdatasync_calls;
        out.pwrite_syscalls     += cur.pwrite_syscalls;
        out.qsa_cache_bytes      = cur.qsa_cache_bytes;
    } else {
        out.qsa_cache_bytes      = 0;
    }
    return out;
}

bool llama_kv_cache::stream_is_b2_layer(int32_t il) const {
    const auto it = map_layer_ids.find(il);
    if (it == map_layer_ids.end()) {
        return false;
    }
    const size_t fa = (size_t) it->second;
    return fa < stream_active_b2_layers.size() && stream_active_b2_layers[fa];
}

bool llama_kv_cache::stream_is_pre_done(int32_t il) const {
    const auto it = map_layer_ids.find(il);
    if (it == map_layer_ids.end()) {
        return true;
    }
    const size_t fa = (size_t) it->second;
    return fa < stream_active_pre_done.size() && stream_active_pre_done[fa];
}

bool llama_kv_cache::stream_is_post_done(int32_t il) const {
    const auto it = map_layer_ids.find(il);
    if (it == map_layer_ids.end()) {
        return true;
    }
    const size_t fa = (size_t) it->second;
    return fa < stream_active_post_done.size() && stream_active_post_done[fa];
}

void llama_kv_cache::stream_begin_ubatch(
        const slot_info & sinfo,
        uint32_t          n_live_before,
        const ggml_cgraph * gf,
        uint32_t          ubatch_n_tokens,
        uint32_t          qsa_min_tokens,
        const llama_hparams & hp) {
    stream_io_error = false;
    stream_active_n_live_before   = n_live_before;
    stream_active_ubatch_n_tokens = ubatch_n_tokens;
    stream_active_written_runs.clear();
    stream_active_written_set.clear();
    stream_active_b2_layers.assign(layers.size(), false);
    stream_active_pre_done.assign(layers.size(), false);
    stream_active_post_done.assign(layers.size(), false);
    stream_active_b1_next.assign(layers.size(), -1);

    if (!flash_streaming || !flash_streamer) {
        return;
    }

    if (sinfo.n_stream() > 0 && !sinfo.idxs[0].empty()) {
        stream_active_written_set = sinfo.idxs[0];
        std::sort(stream_active_written_set.begin(), stream_active_written_set.end());
        stream_active_written_set.erase(
            std::unique(stream_active_written_set.begin(), stream_active_written_set.end()),
            stream_active_written_set.end());
        for (uint32_t idx : stream_active_written_set) {
            if (!stream_active_written_runs.empty() &&
                stream_active_written_runs.back().pos + stream_active_written_runs.back().len == idx) {
                stream_active_written_runs.back().len += 1;
            } else {
                stream_active_written_runs.push_back({ idx, 1 });
            }
        }
    }

    // Mode B2 (QSA Block-Sparse Top-K Gather): active for decode (B=1), speculative verify (B>1),
    // AND long-context prefill (ubatch>1) whenever live history exceeds qsa_min_tokens and the built
    // graph contains "indexer_top_k-<il>" for layer il. Reading only the union of top-k historical
    // cells avoids O(N^2) multi-terabyte dense sweeps across 16K..1M prefill and keeps host staging
    // bounded to <= 34 MiB instead of 2.13 GiB.
    if (ubatch_n_tokens >= 1 && n_live_before > qsa_min_tokens && gf != nullptr) {
        constexpr const char * kPrefix = "indexer_top_k-";
        constexpr size_t kPrefixLen = 14;
        auto * gf_mut = const_cast<ggml_cgraph *>(gf);
        const int n_nodes = ggml_graph_n_nodes(gf_mut);
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(gf_mut, i);
            if (!node || std::strncmp(node->name, kPrefix, kPrefixLen) != 0) {
                continue;
            }
            const char * num_str = node->name + kPrefixLen;
            char * end = nullptr;
            const long il_l = std::strtol(num_str, &end, 10);
            if (end == num_str || *end != '\0' || il_l < 0 || il_l > std::numeric_limits<int32_t>::max()) {
                continue;
            }
            const int32_t il = (int32_t) il_l;
            const auto it = map_layer_ids.find(il);
            if (it != map_layer_ids.end() && il >= 0 && (size_t) il < hp.dsv4_compress_ratios.size() &&
                hp.dsv4_compress_ratios[il] > 0) {
                stream_active_b2_layers[(size_t) it->second] = true;
            }
        }
    }

    int32_t first_b1 = -1;
    int32_t prev_b1  = -1;
    for (size_t fa = 0; fa < layers.size(); ++fa) {
        if (!stream_active_b2_layers[fa]) {
            if (first_b1 < 0) {
                first_b1 = (int32_t) fa;
            }
            if (prev_b1 >= 0) {
                stream_active_b1_next[(size_t) prev_b1] = (int32_t) fa;
            }
            prev_b1 = (int32_t) fa;
        }
    }

    // Kick async prefetch of the first B1 Full-Attn layer while the preceding 3 GDN+MoE layers run!
    if (first_b1 >= 0 && n_live_before > 0) {
        // A graph missing its expected indexer must not silently allocate an
        // unpriced full-history buffer after banks and experts were admitted.
        if (physical_pool && n_live_before > flash_streamer->staging_capacity_tokens()) {
            LLAMA_LOG_ERROR("%s: dense read of %u tokens exceeds admitted staging capacity %u\n",
                    __func__, n_live_before, flash_streamer->staging_capacity_tokens());
            stream_io_error = true;
            return;
        }
        try {
            flash_streamer->prefetch_layer_async((uint32_t) first_b1, n_live_before);
        } catch (const std::exception & e) {
            LLAMA_LOG_ERROR("%s: initial prefetch_layer_async(%d) failed: %s\n", __func__, first_b1, e.what());
            stream_io_error = true;
        }
    }
}

bool llama_kv_cache::stream_on_pre_attn(int32_t il) {
    if (!flash_streaming || !flash_streamer || stream_io_error) {
        return !stream_io_error;
    }
    const auto it = map_layer_ids.find(il);
    if (it == map_layer_ids.end()) {
        return true;
    }
    const uint32_t fa = (uint32_t) it->second;
    if (fa < stream_active_pre_done.size()) {
        if (stream_active_pre_done[fa]) {
            return true;
        }
        stream_active_pre_done[fa] = true;
    }
    if (fa < stream_active_b2_layers.size() && stream_active_b2_layers[fa]) {
        // B2 QSA sparse mode: skip dense upload here; gather only top-k blocks at indexer_top_k-<il>.
        return true;
    }
    if (stream_active_n_live_before == 0) {
        return true;
    }
    if (sync_cb && stream_buft != ggml_backend_cpu_buffer_type()) {
        sync_cb();
    }
    try {
        const auto view = flash_streamer->acquire_layer(fa, stream_active_n_live_before);
        ggml_backend_tensor_set(stream_k, view.k_data, 0, (size_t) stream_active_n_live_before * stream_k_row_bytes);
        ggml_backend_tensor_set(stream_v, view.v_data, 0, (size_t) stream_active_n_live_before * stream_v_row_bytes);
        const int32_t next_b1 = fa < stream_active_b1_next.size() ? stream_active_b1_next[fa] : -1;
        if (next_b1 >= 0) {
            flash_streamer->prefetch_layer_async((uint32_t) next_b1, stream_active_n_live_before);
        }
    } catch (const std::exception & e) {
        LLAMA_LOG_ERROR("%s: acquire/upload layer il=%d (fa=%u) failed: %s\n", __func__, il, fa, e.what());
        stream_io_error = true;
        return false;
    }
    return true;
}

bool llama_kv_cache::stream_on_qsa_topk(int32_t il, ggml_tensor * top_k) {
    if (!flash_streaming || !flash_streamer || stream_io_error || !top_k) {
        return !stream_io_error;
    }
    const auto it = map_layer_ids.find(il);
    if (it == map_layer_ids.end()) {
        return true;
    }
    const uint32_t fa = (uint32_t) it->second;
    if (fa >= stream_active_b2_layers.size() || !stream_active_b2_layers[fa]) {
        return true;
    }
    if (fa < stream_active_pre_done.size()) {
        if (stream_active_pre_done[fa]) {
            return true;
        }
        stream_active_pre_done[fa] = true;
    }
    if (stream_active_n_live_before == 0) {
        return true;
    }
    if (top_k->type != GGML_TYPE_I32) {
        LLAMA_LOG_ERROR("%s: unexpected top_k tensor type %d (expected I32) at layer il=%d\n",
                __func__, (int) top_k->type, il);
        stream_io_error = true;
        return false;
    }
    const size_t n_elems = (size_t) ggml_nelements(top_k);
    if (n_elems == 0) {
        return true;
    }
    if (sync_cb && (stream_buft != ggml_backend_cpu_buffer_type() ||
                    (top_k->buffer && !ggml_backend_buffer_is_host(top_k->buffer)))) {
        sync_cb();
    }
    stream_topk_buf.resize(n_elems);
    ggml_backend_tensor_get(top_k, stream_topk_buf.data(), 0, n_elems * sizeof(int32_t));

    const uint32_t n_live = stream_active_n_live_before;
    const size_t   n_words = ((size_t) n_live + 63u) >> 6;
    if (stream_hist_bitset.size() < n_words) {
        stream_hist_bitset.resize(n_words, 0);
    }
    std::memset(stream_hist_bitset.data(), 0, n_words * sizeof(uint64_t));
    uint64_t * bits = stream_hist_bitset.data();

    // O(N) branchless bitset union replaces O(N log N) std::sort + std::binary_search
    // over 2.1M top_k elements per layer during u1024 prefill (~1.5-2.0s saved per chunk!).
    for (int32_t c : stream_topk_buf) {
        if ((uint32_t) c < n_live) {
            bits[(uint32_t) c >> 6] |= (1ull << ((uint32_t) c & 63u));
        }
    }
    for (uint32_t w : stream_active_written_set) {
        if (w < n_live) {
            bits[w >> 6] &= ~(1ull << (w & 63u));
        }
    }

    const uint32_t r = (il >= 0 && (size_t) il < hparams.dsv4_compress_ratios.size() && hparams.dsv4_compress_ratios[il] > 0)
        ? (uint32_t) hparams.dsv4_compress_ratios[il]
        : 1u;

    std::vector<uint32_t> full_blocks;
    std::vector<uint32_t> rem_cells;
    if (r == 4u) {
        // Fast path for Qwen4 compress_ratio=4: test 4-bit aligned nibbles directly per 64-bit word.
        full_blocks.reserve(std::min<size_t>(n_live / 4u + 1u, n_elems / 4u + 16u));
        for (size_t wi = 0; wi < n_words; ++wi) {
            const uint64_t w = bits[wi];
            if (w == 0) {
                continue;
            }
            const uint32_t base_blk = (uint32_t) (wi << 4);
            if (w == ~0ull) {
                for (uint32_t k = 0; k < 16u; ++k) {
                    full_blocks.push_back(base_blk + k);
                }
                continue;
            }
            uint64_t cur = w;
            for (uint32_t k = 0; cur != 0; ++k, cur >>= 4) {
                const uint32_t nib = (uint32_t) (cur & 0xFu);
                if (nib == 0) {
                    continue;
                }
                if (nib == 0xFu) {
                    full_blocks.push_back(base_blk + k);
                } else {
                    const uint32_t c0 = (base_blk + k) << 2;
                    for (uint32_t b = 0; b < 4u; ++b) {
                        if (nib & (1u << b)) {
                            rem_cells.push_back(c0 + b);
                        }
                    }
                }
            }
        }
    } else {
        std::vector<uint32_t> hist_cells;
        hist_cells.reserve(std::min<size_t>(n_live, n_elems));
        for (size_t wi = 0; wi < n_words; ++wi) {
            uint64_t w = bits[wi];
            const uint32_t base = (uint32_t) (wi << 6);
            while (w != 0) {
#if defined(_MSC_VER)
                unsigned long bit = 0;
                _BitScanForward64(&bit, w);
                const uint32_t tz = (uint32_t) bit;
#else
                const uint32_t tz = (uint32_t) __builtin_ctzll(w);
#endif
                hist_cells.push_back(base + tz);
                w &= (w - 1ull);
            }
        }
        size_t i = 0;
        while (i < hist_cells.size()) {
            const uint32_t c = hist_cells[i];
            if (r > 1 && (c % r) == 0 && i + r <= hist_cells.size() && hist_cells[i + r - 1] == c + r - 1) {
                full_blocks.push_back(c / r);
                i += r;
            } else {
                rem_cells.push_back(c);
                ++i;
            }
        }
    }
    if (full_blocks.empty() && rem_cells.empty()) {
        return true;
    }

    const bool direct_host_scatter =
        stream_k && stream_v && stream_k->data && stream_v->data &&
        stream_k->buffer && stream_v->buffer &&
        (ggml_backend_buffer_is_host(stream_k->buffer) ||
         (stream_buft && std::strncmp(ggml_backend_buft_name(stream_buft), "HTP", 3) == 0));

    auto scatter_runs = [&](const llama_qwen4_kv_streamer::layer_view & view,
                            const std::vector<stream_cell_run> & runs) {
        uint64_t dst_tok = 0;
        uint8_t * k_dst_base = direct_host_scatter ? static_cast<uint8_t *>(stream_k->data) : nullptr;
        uint8_t * v_dst_base = direct_host_scatter ? static_cast<uint8_t *>(stream_v->data) : nullptr;
        for (size_t ri = 0; ri < runs.size(); ++ri) {
            const auto & run = runs[ri];
            const size_t k_off = (size_t) run.pos * stream_k_row_bytes;
            const size_t v_off = (size_t) run.pos * stream_v_row_bytes;
            const size_t k_len = (size_t) run.len * stream_k_row_bytes;
            const size_t v_len = (size_t) run.len * stream_v_row_bytes;
            const uint8_t * k_src = view.k_data + (size_t) dst_tok * stream_k_row_bytes;
            const uint8_t * v_src = view.v_data + (size_t) dst_tok * stream_v_row_bytes;
            // On direct host-mapped buffers (CPU / Hexagon rpcmem), issue backend set_tensor on the
            // first run to guarantee session flush/flag invariants, then raw memcpy remaining runs
            // to avoid thousands of per-run virtual dispatches per decode step.
            if (direct_host_scatter && ri > 0) {
                std::memcpy(k_dst_base + k_off, k_src, k_len);
                std::memcpy(v_dst_base + v_off, v_src, v_len);
            } else {
                ggml_backend_tensor_set(stream_k, k_src, k_off, k_len);
                ggml_backend_tensor_set(stream_v, v_src, v_off, v_len);
            }
            dst_tok += run.len;
        }
    };

    try {
        bool rem_is_tail = !rem_cells.empty();
        if (rem_is_tail) {
            for (size_t j = 1; j < rem_cells.size(); ++j) {
                if (rem_cells[j] != rem_cells[j - 1] + 1) {
                    rem_is_tail = false;
                    break;
                }
            }
            if (rem_is_tail && !full_blocks.empty() &&
                (uint64_t) rem_cells[0] < (uint64_t) (full_blocks.back() + 1u) * (uint64_t) r) {
                rem_is_tail = false;
            }
        }

        const uint32_t slot_id = fa % 2u;
        // Allow LRU warming for decode (B=1) and speculative verify (B<=16) even on cold verify
        // batches with >1024 missed blocks, while bypassing LRU insertion on bulk prefill (u>=32).
        const bool allow_lru_insert = (stream_active_ubatch_n_tokens <= 16u);
        const uint32_t max_blocks_per_chunk = std::max<uint32_t>(1u, kMaxQsaGatherTokens / std::max<uint32_t>(1u, r));
        if (!full_blocks.empty() || rem_is_tail) {
            bool tail_emitted = !rem_is_tail;
            for (size_t b_off = 0; b_off < full_blocks.size(); b_off += max_blocks_per_chunk) {
                const uint32_t nb = (uint32_t) std::min<size_t>(max_blocks_per_chunk, full_blocks.size() - b_off);
                const bool is_last = (b_off + nb >= full_blocks.size());
                uint32_t chunk_tail_start = 0;
                uint32_t chunk_tail_len   = 0;
                if (is_last && !tail_emitted &&
                    (uint64_t) nb * (uint64_t) r + rem_cells.size() <= kMaxQsaGatherTokens) {
                    chunk_tail_start = rem_cells[0];
                    chunk_tail_len   = (uint32_t) rem_cells.size();
                    tail_emitted     = true;
                }
                const auto view = flash_streamer->gather_qsa_blocks(
                    fa, full_blocks.data() + b_off, nb, r, chunk_tail_start, chunk_tail_len, slot_id, allow_lru_insert);
                std::vector<stream_cell_run> runs;
                runs.reserve((size_t) nb + (chunk_tail_len > 0 ? 1u : 0u));
                for (uint32_t k = 0; k < nb; ++k) {
                    const uint32_t p = (uint32_t) ((uint64_t) full_blocks[b_off + k] * (uint64_t) r);
                    if (!runs.empty() && runs.back().pos + runs.back().len == p) {
                        runs.back().len += r;
                    } else {
                        runs.push_back({ p, r });
                    }
                }
                if (chunk_tail_len > 0) {
                    if (!runs.empty() && runs.back().pos + runs.back().len == chunk_tail_start) {
                        runs.back().len += chunk_tail_len;
                    } else {
                        runs.push_back({ chunk_tail_start, chunk_tail_len });
                    }
                }
                scatter_runs(view, runs);
            }
            if (!tail_emitted) {
                for (size_t t_off = 0; t_off < rem_cells.size(); t_off += kMaxQsaGatherTokens) {
                    const uint32_t chunk_len = (uint32_t) std::min<size_t>(kMaxQsaGatherTokens, rem_cells.size() - t_off);
                    const uint32_t t_start   = rem_cells[t_off];
                    const auto view = flash_streamer->gather_qsa_blocks(
                        fa, nullptr, 0, r, t_start, chunk_len, slot_id, allow_lru_insert);
                    std::vector<stream_cell_run> runs = { { t_start, chunk_len } };
                    scatter_runs(view, runs);
                }
            }
        }

        if (!rem_is_tail && !rem_cells.empty()) {
            for (size_t r_off = 0; r_off < rem_cells.size(); r_off += kMaxQsaGatherTokens) {
                const uint32_t n_rem = (uint32_t) std::min<size_t>(kMaxQsaGatherTokens, rem_cells.size() - r_off);
                const auto view = flash_streamer->gather_qsa_blocks(
                    fa, rem_cells.data() + r_off, n_rem, 1, 0, 0, slot_id, allow_lru_insert);
                std::vector<stream_cell_run> runs;
                for (uint32_t k = 0; k < n_rem; ++k) {
                    const uint32_t c = rem_cells[r_off + k];
                    if (!runs.empty() && runs.back().pos + runs.back().len == c) {
                        runs.back().len += 1;
                    } else {
                        runs.push_back({ c, 1 });
                    }
                }
                scatter_runs(view, runs);
            }
        }
    } catch (const std::exception & e) {
        LLAMA_LOG_ERROR("%s: gather_qsa_blocks layer il=%d (fa=%u) failed: %s\n", __func__, il, fa, e.what());
        stream_io_error = true;
        return false;
    }

    return true;
}

bool llama_kv_cache::stream_on_post_attn(int32_t il) {
    if (!flash_streaming || !flash_streamer || stream_io_error) {
        return !stream_io_error;
    }
    const auto it = map_layer_ids.find(il);
    if (it == map_layer_ids.end()) {
        return true;
    }
    const uint32_t fa = (uint32_t) it->second;
    if (fa < stream_active_post_done.size()) {
        if (stream_active_post_done[fa]) {
            return true;
        }
        stream_active_post_done[fa] = true;
    }
    if (stream_active_written_runs.empty()) {
        return true;
    }
    if (sync_cb && stream_buft != ggml_backend_cpu_buffer_type()) {
        sync_cb();
    }
    try {
        constexpr uint32_t kFlashWritebackChunkTokens = 2048;
        for (const auto & run : stream_active_written_runs) {
            for (uint32_t off = 0; off < run.len; ) {
                const uint32_t chunk = std::min<uint32_t>(kFlashWritebackChunkTokens, run.len - off);
                const uint32_t pos   = run.pos + off;
                const size_t   k_len = (size_t) chunk * stream_k_row_bytes;
                const size_t   v_len = (size_t) chunk * stream_v_row_bytes;
                stream_wb_k.resize(k_len);
                stream_wb_v.resize(v_len);
                ggml_backend_tensor_get(stream_k, stream_wb_k.data(), (size_t) pos * stream_k_row_bytes, k_len);
                ggml_backend_tensor_get(stream_v, stream_wb_v.data(), (size_t) pos * stream_v_row_bytes, v_len);
                flash_streamer->write_tokens(fa, pos, chunk, stream_wb_k.data(), stream_wb_v.data());
                off += chunk;
            }
        }
    } catch (const std::exception & e) {
        LLAMA_LOG_ERROR("%s: write_tokens layer il=%d (fa=%u) failed: %s\n", __func__, il, fa, e.what());
        stream_io_error = true;
        return false;
    }
    return true;
}

void llama_kv_cache::stream_end_ubatch() {
    stream_active_written_runs.clear();
    stream_active_written_set.clear();
    stream_active_b2_layers.clear();
    stream_active_pre_done.clear();
    stream_active_post_done.clear();
    stream_active_b1_next.clear();
    stream_active_n_live_before   = 0;
    stream_active_ubatch_n_tokens = 0;
}
