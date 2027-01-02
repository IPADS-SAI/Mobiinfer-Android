#include "llama-kv-cache.h"

#include "llama-impl.h"
#include "llama-model.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

//
// Active Flash KV Streaming (Tier 2 — 1-layer backend staging + 2-slot async 3:1 / QSA streamer)
//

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
    // 64-token blocks (68 KiB Q8_0 / 52 KiB K8V4 / 36 KiB Q4_0 & TQ4+TQ4 / 32 KiB TQ4+TQ3, all 4 KiB-aligned)
    // cause 16x read amplification on scattered r=4 QSA gathers; 8-token blocks (12 KiB Q8_0 / 8 KiB K8V4,
    // Q4_0, TQ4+TQ4 / 4 KiB single-page TQ4+TQ3 on disk) cut read amp and fit cleanly in LRU.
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
    if (paged_enabled && n_live == 0 && n_pages_alloc > n_pages_min) {
        // When restoring an empty paged KV cache (e.g. conversation reset), only
        // allocate the minimal base pages instead of re-allocating peak growth.
        restore_pages = n_pages_min;
        alloc_cells   = std::min(kv_size_max, restore_pages * page_size);
    } else if (paged_enabled && alloc_cells == 0) {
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

uint32_t llama_kv_cache::unified_staging_tokens(uint32_t live, uint32_t qsa_min, uint32_t n_kv) const {
    if (live <= qsa_min || live <= kMaxQsaGatherTokens) return live;
    // Only a graph with an indexer_top_k node at every full-attention
    // layer can split all its reads. Match build_layer_attn and the dense
    // shortcut in build_qsa_top_k before any graph inputs are published.
    for (const auto & layer : layers) {
        const uint32_t ratio = hparams.dsv4_compress_ratios[layer.il];
        if (!ratio || n_kv <= uint64_t(hparams.indexer_top_k) + ratio - 1) return live;
    }
    return kMaxQsaGatherTokens;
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
    return std::min(qsa_window_limit_bytes, qsa_cache_default_bytes);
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
    const size_t prev_cap = flash_streamer->qsa_cache_capacity_bytes();
    flash_streamer->set_qsa_cache_bytes(0);
    if (!qsa_cache_env_disabled && (prev_cap > 0 || (qsa_window_limit_bytes != SIZE_MAX && qsa_cache_default_bytes > 0))) {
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
        bool              qsa_stream_topk,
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
    // AND long-context prefill (ubatch>1) whenever live history exceeds the configured threshold and the built
    // graph contains "indexer_top_k-<il>" for layer il. Reading only the union of top-k historical
    // cells avoids O(N^2) multi-terabyte dense sweeps across 16K..1M prefill and keeps host staging
    // bounded to <= 34 MiB instead of 2.13 GiB.
    if (qsa_stream_topk && gf != nullptr) {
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
        const bool direct_scatter_ok =
            direct_host_scatter &&
            stream_k_row_bytes == flash_streamer->k_row_bytes() &&
            stream_v_row_bytes == flash_streamer->v_row_bytes();

        if (direct_scatter_ok) {
            // Preserve Hexagon rpcmem session flush/flag invariants via a 1-byte backend set_tensor
            // on the first token position to be overwritten before parallel direct writes begin.
            const uint32_t first_tok = !full_blocks.empty()
                ? (uint32_t) ((uint64_t) full_blocks[0] * (uint64_t) r)
                : rem_cells[0];
            const uint8_t zero = 0;
            ggml_backend_tensor_set(stream_k, &zero, (size_t) first_tok * stream_k_row_bytes, 1);
            ggml_backend_tensor_set(stream_v, &zero, (size_t) first_tok * stream_v_row_bytes, 1);

            const size_t k_cap_bytes = ggml_nbytes(stream_k);
            const size_t v_cap_bytes = ggml_nbytes(stream_v);
            if (!full_blocks.empty() || rem_is_tail) {
                const uint32_t tail_start = rem_is_tail ? rem_cells[0] : 0u;
                const uint32_t tail_len   = rem_is_tail ? (uint32_t) rem_cells.size() : 0u;
                flash_streamer->gather_qsa_blocks_direct(
                    fa, full_blocks.data(), (uint32_t) full_blocks.size(), r,
                    tail_start, tail_len,
                    stream_k->data, k_cap_bytes, stream_v->data, v_cap_bytes,
                    slot_id, allow_lru_insert);
            }
            if (!rem_is_tail && !rem_cells.empty()) {
                flash_streamer->gather_qsa_blocks_direct(
                    fa, rem_cells.data(), (uint32_t) rem_cells.size(), 1,
                    0, 0,
                    stream_k->data, k_cap_bytes, stream_v->data, v_cap_bytes,
                    slot_id, allow_lru_insert);
            }
        } else {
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
        const bool direct_host_read =
            stream_k && stream_v && stream_k->data && stream_v->data &&
            stream_k->buffer && stream_v->buffer &&
            (ggml_backend_buffer_is_host(stream_k->buffer) ||
             (sync_cb && stream_buft && std::strncmp(ggml_backend_buft_name(stream_buft), "HTP", 3) == 0));
        const size_t k_cap_bytes = direct_host_read ? ggml_nbytes(stream_k) : 0u;
        const size_t v_cap_bytes = direct_host_read ? ggml_nbytes(stream_v) : 0u;
        constexpr uint32_t kFlashWritebackChunkTokens = 2048;
        for (const auto & run : stream_active_written_runs) {
            for (uint32_t off = 0; off < run.len; ) {
                const uint32_t chunk = std::min<uint32_t>(kFlashWritebackChunkTokens, run.len - off);
                const uint32_t pos   = run.pos + off;
                const size_t   k_off = (size_t) pos * stream_k_row_bytes;
                const size_t   v_off = (size_t) pos * stream_v_row_bytes;
                const size_t   k_len = (size_t) chunk * stream_k_row_bytes;
                const size_t   v_len = (size_t) chunk * stream_v_row_bytes;
                if (direct_host_read &&
                    k_off <= k_cap_bytes && k_len <= k_cap_bytes - k_off &&
                    v_off <= v_cap_bytes && v_len <= v_cap_bytes - v_off) {
                    flash_streamer->write_tokens(
                        fa, pos, chunk,
                        static_cast<const uint8_t *>(stream_k->data) + k_off,
                        static_cast<const uint8_t *>(stream_v->data) + v_off);
                } else {
                    stream_wb_k.resize(k_len);
                    stream_wb_v.resize(v_len);
                    ggml_backend_tensor_get(stream_k, stream_wb_k.data(), k_off, k_len);
                    ggml_backend_tensor_get(stream_v, stream_wb_v.data(), v_off, v_len);
                    flash_streamer->write_tokens(fa, pos, chunk, stream_wb_k.data(), stream_wb_v.data());
                }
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
