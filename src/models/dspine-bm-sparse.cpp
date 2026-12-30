#include "dspine-internal.h"

#include "ggml-cpu.h"
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace llama_dspine_detail {

namespace {

bool dspine_dequant_tensor_to_f32(const ggml_tensor * t, std::vector<float> & dst) {
    if (t == nullptr || t->ne[0] <= 0 || t->ne[1] <= 0) {
        return false;
    }
    const int64_t ne0 = t->ne[0];
    const int64_t ne1 = t->ne[1];
    const size_t  n_el = (size_t) ne0 * (size_t) ne1;
    dst.resize(n_el);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, dst.data(), 0, n_el * sizeof(float));
        return true;
    }
    const auto * traits = ggml_get_type_traits(t->type);
    if (traits == nullptr || traits->to_float == nullptr) {
        dst.clear();
        return false;
    }
    const size_t row_bytes = ggml_row_size(t->type, ne0);
    std::vector<uint8_t> raw(row_bytes * (size_t) ne1);
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    for (int64_t r = 0; r < ne1; ++r) {
        traits->to_float(raw.data() + (size_t) r * row_bytes, dst.data() + (size_t) r * (size_t) ne0, ne0);
    }
    return true;
}

bool dspine_ensure_bm_q_cache(
        const llama_model       & model_dft,
        const llama_model       * model_tgt,
        llama_dspine_step_state & st,
        int32_t                   slot_idx,
        int32_t                   tgt_lid) {
    if (slot_idx < 0 || (size_t) slot_idx >= st.bm_proxy.q_cache.size()) {
        return false;
    }
    auto & qc = st.bm_proxy.q_cache[(size_t) slot_idx];
    if (qc.tgt_model == model_tgt && qc.tgt_lid == tgt_lid) {
        return qc.valid;
    }
    qc = {};
    qc.tgt_model = model_tgt;
    qc.tgt_lid   = tgt_lid;
    if (model_tgt == nullptr || tgt_lid < 0 || (size_t) tgt_lid >= model_tgt->layers.size()) {
        return false;
    }
    int32_t tap_idx = -1;
    for (size_t t = 0; t < model_dft.target_layer_ids.size() && t < 5; ++t) {
        if (model_dft.target_layer_ids[t] == tgt_lid) {
            tap_idx = (int32_t) t;
            break;
        }
    }
    const auto & tl = model_tgt->layers[(size_t) tgt_lid];
    if (tap_idx < 0 || tl.attn_norm == nullptr || tl.wq == nullptr) {
        return false;
    }
    const int32_t n_embd    = (int32_t) model_tgt->hparams.n_embd;
    const int32_t n_head    = (int32_t) model_tgt->hparams.n_head((uint32_t) tgt_lid);
    const int32_t n_head_kv = (int32_t) model_tgt->hparams.n_head_kv((uint32_t) tgt_lid);
    const int32_t n_hd      = (int32_t) model_tgt->hparams.n_embd_head_k();
    if (n_embd <= 0 || n_head <= 0 || n_head_kv <= 0 || n_hd <= 0) {
        return false;
    }
    const int64_t q_dim64 = (int64_t) n_head * (int64_t) n_hd;
    if (q_dim64 <= 0 || q_dim64 > (int64_t) INT32_MAX / 2) {
        return false;
    }
    const int32_t q_dim = (int32_t) q_dim64;
    if (tl.wq->ne[0] != n_embd || (tl.wq->ne[1] != q_dim && tl.wq->ne[1] != 2 * q_dim)) {
        return false;
    }
    if (tl.attn_norm->ne[0] != n_embd) {
        return false;
    }

    qc.aux_tap_idx = tap_idx;
    qc.n_embd      = n_embd;
    qc.n_head      = n_head;
    qc.n_head_kv   = n_head_kv;
    qc.n_hd        = n_hd;
    qc.n_rot       = std::min<int32_t>(std::max<int32_t>(0, (int32_t) model_tgt->hparams.n_rot((uint32_t) tgt_lid)), n_hd);
    qc.eps         = model_tgt->hparams.f_norm_rms_eps;
    const bool is_swa = model_tgt->hparams.is_swa((uint32_t) tgt_lid);
    const float fb    = is_swa ? model_tgt->hparams.rope_freq_base_train_swa : model_tgt->hparams.rope_freq_base_train;
    qc.freq_base      = (fb > 0.0f) ? fb : 10000.0f;
    qc.rope_neox      = (llama_model_rope_type(model_tgt) != LLAMA_ROPE_TYPE_NORM);

    // Precompute RoPE inv_freq once (eliminates per-step std::pow)
    const int32_t half_rot = qc.n_rot / 2;
    qc.inv_freq.resize((size_t) half_rot);
    for (int32_t i = 0; i < half_rot; ++i) {
        qc.inv_freq[(size_t) i] = std::pow(qc.freq_base, -2.0f * (float) i / (float) qc.n_rot);
    }

    if (!dspine_dequant_tensor_to_f32(tl.attn_norm, qc.attn_norm) || (int32_t) qc.attn_norm.size() < n_embd) {
        qc.attn_norm.clear();
        return false;
    }
    if (tl.attn_q_norm != nullptr && tl.attn_q_norm->ne[0] == n_hd) {
        if (dspine_dequant_tensor_to_f32(tl.attn_q_norm, qc.q_norm) && (int32_t) qc.q_norm.size() >= n_hd) {
            qc.has_q_norm = true;
        } else {
            qc.q_norm.clear();
            qc.has_q_norm = false;
        }
    }

    // Fast compact host cache for W_q:
    // 1. Prefer exact native quantized rows from tl.wq when a CPU SIMD vec_dot exists and buffer is not opaque-repacked.
    // 2. Otherwise quantize dequantized Q rows into compact Q8_0 (4x smaller than F32, SIMD vec_dot on x86/ARM64).
    // 3. Final fallback: F32.
    const auto * native_tc = (tl.wq->extra == nullptr) ? ggml_get_type_traits_cpu(tl.wq->type) : nullptr;
    const int64_t native_blck = ggml_blck_size(tl.wq->type);
    const ggml_type native_vtype = (native_tc != nullptr) ? native_tc->vec_dot_type : GGML_TYPE_COUNT;
    const auto * native_vtc = (native_tc != nullptr && native_vtype != GGML_TYPE_F32)
            ? ggml_get_type_traits_cpu(native_vtype)
            : nullptr;
    const bool native_ok = (native_tc != nullptr && native_tc->vec_dot != nullptr &&
            native_blck > 0 && (n_embd % native_blck) == 0 &&
            (native_vtype == GGML_TYPE_F32 ||
             (native_vtc != nullptr && native_vtc->from_float != nullptr &&
              ggml_blck_size(native_vtype) > 0 && (n_embd % ggml_blck_size(native_vtype)) == 0)));

    if (native_ok) {
        const size_t row_bytes = ggml_row_size(tl.wq->type, n_embd);
        qc.wq_type      = tl.wq->type;
        qc.wq_row_bytes = row_bytes;
        if (tl.wq->ne[1] == q_dim) {
            qc.wq_raw.resize((size_t) q_dim * row_bytes);
            ggml_backend_tensor_get(tl.wq, qc.wq_raw.data(), 0, qc.wq_raw.size());
        } else {
            // Interleaved [Q, gate] per head -> extract Q rows in raw quantized format
            std::vector<uint8_t> raw_all((size_t) tl.wq->ne[1] * row_bytes);
            ggml_backend_tensor_get(tl.wq, raw_all.data(), 0, raw_all.size());
            qc.wq_raw.resize((size_t) q_dim * row_bytes);
            for (int32_t h = 0; h < n_head; ++h) {
                const size_t src_row0 = (size_t) h * (size_t) (2 * n_hd);
                const size_t dst_row0 = (size_t) h * (size_t) n_hd;
                std::memcpy(
                        qc.wq_raw.data() + dst_row0 * row_bytes,
                        raw_all.data() + src_row0 * row_bytes,
                        (size_t) n_hd * row_bytes);
            }
        }
    } else {
        std::vector<float> wq_all;
        if (!dspine_dequant_tensor_to_f32(tl.wq, wq_all)) {
            return false;
        }
        std::vector<float> wq_f32;
        if (tl.wq->ne[1] == q_dim) {
            wq_f32.swap(wq_all);
        } else {
            wq_f32.resize((size_t) q_dim * (size_t) n_embd);
            for (int32_t h = 0; h < n_head; ++h) {
                const size_t src_row0 = (size_t) h * (size_t) (2 * n_hd);
                const size_t dst_row0 = (size_t) h * (size_t) n_hd;
                std::memcpy(
                        wq_f32.data() + dst_row0 * (size_t) n_embd,
                        wq_all.data() + src_row0 * (size_t) n_embd,
                        (size_t) n_hd * (size_t) n_embd * sizeof(float));
            }
        }
        const auto * q8_tc = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
        if (q8_tc != nullptr && q8_tc->from_float != nullptr && q8_tc->vec_dot != nullptr && (n_embd % 32) == 0) {
            const size_t row_bytes = ggml_row_size(GGML_TYPE_Q8_0, n_embd);
            qc.wq_type      = GGML_TYPE_Q8_0;
            qc.wq_row_bytes = row_bytes;
            qc.wq_raw.resize((size_t) q_dim * row_bytes);
            for (int32_t r = 0; r < q_dim; ++r) {
                q8_tc->from_float(wq_f32.data() + (size_t) r * (size_t) n_embd,
                                  qc.wq_raw.data() + (size_t) r * row_bytes, n_embd);
            }
        } else {
            qc.wq_type = GGML_TYPE_F32;
            qc.wq.swap(wq_f32);
        }
    }

    qc.valid = true;
    const double wq_mib = !qc.wq_raw.empty()
            ? (double) qc.wq_raw.size() / (1024.0 * 1024.0)
            : (double) (qc.wq.size() * sizeof(float)) / (1024.0 * 1024.0);
    LLAMA_LOG_INFO("%s: cached host target blk.%d wq (%dx%d %s, %.2f MiB) + attn_norm for Fast Block-Mean Key Proxy (tap=%d)\n",
            __func__, tgt_lid, q_dim, n_embd, ggml_type_name(qc.wq_type), wq_mib, tap_idx);
    return true;
}

// Fast Block-Mean Key Proxy Sparse Selector (LLAMA_DSPINE_FALLBACK_MODE=2/3, block_size=64, zero target weight edits):
// Uses compact native-quantized W_q + SIMD vec_dot + persistent micro-pool parallel Q projection & head scoring.

} // namespace

void dspine_resolve_target_memory(
        const llama_memory_i          * mem,
        const llama_kv_cache         *& out_kv,
        const llama_memory_recurrent *& out_recr,
        bool                          & out_has_hybrid_idx) {
    out_kv             = nullptr;
    out_recr           = nullptr;
    out_has_hybrid_idx = false;
    if (mem == nullptr) {
        return;
    }
    if (auto * mem_hyb = dynamic_cast<const llama_memory_hybrid *>(mem)) {
        out_has_hybrid_idx = (dynamic_cast<const llama_memory_hybrid_idx *>(mem_hyb) != nullptr);
        out_kv   = mem_hyb->get_mem_attn();
        out_recr = mem_hyb->get_mem_recr();
    } else if (auto * mem_kv = dynamic_cast<const llama_kv_cache *>(mem)) {
        out_kv   = mem_kv;
        out_recr = nullptr;
    }
}

bool dspine_select_block_mean_kv_cells(
        const llama_model          & model_dft,
        const llama_model          * model_tgt,
        const llama_kv_cache       * tgt_kv,
        llama_dspine_step_state    & st,
        int32_t                      slot_idx,
        int32_t                      tgt_lid,
        llama_seq_id                 seq_id,
        int32_t                      kv_stream_off,
        int32_t                      anc_pos,
        const float                * aux_prev,
        bool                         valid_prev,
        const std::vector<int32_t> & cells_in,
        int32_t                      k_sel,
        int32_t                      env_fallback_wloc,
        int32_t                      n_threads,
        std::vector<int32_t>       & out_cells) {
    constexpr int32_t k_blk  = 64;
    constexpr int32_t k_sink = 64;
    const int32_t N = (int32_t) cells_in.size();
    if (tgt_kv == nullptr || k_sel <= 0 || N <= k_sel) {
        out_cells = cells_in;
        return false;
    }
    const int32_t w_loc_raw = (env_fallback_wloc > 0) ? env_fallback_wloc : 512;
    if (slot_idx < 0 || (size_t) slot_idx >= st.bm_proxy.q_cache.size() || k_sel <= k_sink) {
        const int32_t w_loc_fb = std::min<int32_t>(std::max<int32_t>(0, w_loc_raw), k_sel);
        out_cells = cells_in;
        llama_dspine_env_config::select_fallback_kv_cells(out_cells, k_sel, w_loc_fb, 0);
        return false;
    }
    const int32_t w_loc      = std::min<int32_t>(std::max<int32_t>(0, w_loc_raw), k_sel - k_sink);
    const int32_t mid_budget = k_sel - k_sink - w_loc;
    if (mid_budget < k_blk || N <= k_sink + w_loc) {
        out_cells = cells_in;
        llama_dspine_env_config::select_fallback_kv_cells(out_cells, k_sel, w_loc, 0);
        return false;
    }

    ggml_tensor * k_raw = tgt_kv->get_k_raw(tgt_lid);
    if (k_raw == nullptr || kv_stream_off < 0 || k_raw->ne[0] <= 0 || k_raw->ne[1] <= 0 || k_raw->nb[1] == 0 ||
        (k_raw->ne[2] > 1 && k_raw->nb[2] != k_raw->nb[1] * (size_t) k_raw->ne[1])) {
        out_cells = cells_in;
        llama_dspine_env_config::select_fallback_kv_cells(out_cells, k_sel, w_loc, 0);
        return false;
    }
    const auto * k_traits = ggml_get_type_traits(k_raw->type);
    if (k_raw->type != GGML_TYPE_F16 && k_raw->type != GGML_TYPE_F32 &&
        (k_traits == nullptr || k_traits->to_float == nullptr)) {
        out_cells = cells_in;
        llama_dspine_env_config::select_fallback_kv_cells(out_cells, k_sel, w_loc, 0);
        return false;
    }

    const int32_t n_k_dim = (int32_t) k_raw->ne[0];
    int32_t n_head_kv = 0;
    if (model_tgt != nullptr && tgt_lid >= 0 && (uint32_t) tgt_lid < model_tgt->hparams.n_layer) {
        n_head_kv = (int32_t) model_tgt->hparams.n_head_kv((uint32_t) tgt_lid);
    } else if (model_dft.hparams.n_layer > 0) {
        const int32_t dft_lid = std::min<int32_t>(slot_idx, (int32_t) model_dft.hparams.n_layer - 1);
        n_head_kv = (int32_t) model_dft.hparams.n_head_kv((uint32_t) dft_lid);
    }
    const int32_t n_hd = (n_head_kv > 0 && (n_k_dim % n_head_kv) == 0) ? (n_k_dim / n_head_kv) : 0;
    if (n_head_kv <= 0 || n_hd <= 0 || n_head_kv * n_hd != n_k_dim) {
        out_cells = cells_in;
        llama_dspine_env_config::select_fallback_kv_cells(out_cells, k_sel, w_loc, 0);
        return false;
    }

    const int64_t k_raw_total_rows = k_raw->ne[1] * std::max<int64_t>(1, k_raw->ne[2]);
    for (int32_t c : cells_in) {
        if (c < 0 || (int64_t) kv_stream_off + (int64_t) c >= k_raw_total_rows) {
            out_cells = cells_in;
            llama_dspine_env_config::select_fallback_kv_cells(out_cells, k_sel, w_loc, 0);
            return false;
        }
    }

    const bool prof = st.env_cfg.profile_sel;
    const int64_t t0_us = prof ? ggml_time_us() : 0;
    const size_t  row_nb = k_raw->nb[1];
    const int32_t bm_threads = std::min<int32_t>(8, std::max<int32_t>(1, n_threads > 0 ? n_threads : 4));

    const int32_t mid_lo   = k_sink;
    const int32_t mid_hi   = N - w_loc;
    const int32_t mid_len  = mid_hi - mid_lo;
    const int32_t n_full   = mid_len / k_blk;
    const int32_t tail_len = mid_len % k_blk;
    const int32_t n_blocks = n_full + (tail_len > 0 ? 1 : 0);

    auto & bm = st.bm_proxy;
    auto & kc = bm.k_cache[(size_t) slot_idx];
    const uint64_t kv_gen    = tgt_kv->get_storage_gen();
    const uint64_t clear_gen = tgt_kv->clear_generation();

    bool cache_ok = (kc.tgt_kv == tgt_kv &&
                     kc.k_type == k_raw->type &&
                     kc.seq_id == seq_id &&
                     kc.kv_gen == kv_gen &&
                     kc.clear_gen == clear_gen &&
                     kc.cached_mid_hi_pos >= 0 &&
                     !tgt_kv->has_edit_since(kc.edit_gen, seq_id, kc.cached_mid_hi_pos) &&
                     kc.tgt_lid == tgt_lid &&
                     kc.stream_off == kv_stream_off &&
                     kc.cached_n_sink == k_sink &&
                     kc.cached_w_loc == w_loc &&
                     kc.n_k_dim == n_k_dim &&
                     kc.sink_cell0 == cells_in[0] &&
                     kc.sink_cell_last == cells_in[(size_t) (k_sink - 1)] &&
                     anc_pos > kc.last_anc_pos &&
                     anc_pos <= kc.last_anc_pos + 16 &&
                     N >= kc.cached_n_cells &&
                     N <= kc.cached_n_cells + 16 &&
                     kc.n_full_blocks <= n_full &&
                     kc.blk_cell0.size() == (size_t) kc.n_full_blocks);
    if (cache_ok && kc.n_full_blocks > 0) {
        for (int32_t b = 0; b < kc.n_full_blocks; ++b) {
            if (cells_in[(size_t) (mid_lo + b * k_blk)] != kc.blk_cell0[(size_t) b]) {
                cache_ok = false;
                break;
            }
        }
    }

    if (!cache_ok) {
        kc.n_full_blocks = 0;
        kc.blk_means.clear();
        kc.blk_cell0.clear();
        kc.sink_mean.assign((size_t) n_k_dim, 0.0f);
    }

    const int32_t loc_lo  = std::max<int32_t>(0, N - k_blk);
    const int32_t b_start = kc.n_full_blocks;

    bm.deq_k_buf.resize((size_t) n_k_dim);
    bm.last_dma_calls = 0;
    bm.last_dma_bytes = 0;

    const size_t chunk_rows = std::max<size_t>(1u, LLAMA_KV_SPAN_CHUNK_BYTES / row_nb);

    auto fetch_span = [&](int32_t i0, int32_t i1) -> llama_kv_cell_span {
        llama_kv_cell_span sp = llama_kv_fetch_cell_span(
                k_raw, kv_stream_off, cells_in, i0, i1, row_nb, bm.raw_k_buf);
        bm.last_dma_calls += sp.dma_calls;
        bm.last_dma_bytes += sp.dma_bytes;
        return sp;
    };

    auto accum_mean_step = [&](int32_t i0, int32_t i1, const llama_kv_cell_span & sp, float * dst) {
        for (int32_t i = i0; i < i1; ++i) {
            const uint8_t * row_p = sp.row_ptr(bm.raw_k_buf, cells_in, i, row_nb);
            if (k_raw->type == GGML_TYPE_F16) {
                const ggml_fp16_t * hp = reinterpret_cast<const ggml_fp16_t *>(row_p);
                for (int32_t d = 0; d < n_k_dim; ++d) {
                    dst[d] += ggml_fp16_to_fp32(hp[d]);
                }
            } else if (k_raw->type == GGML_TYPE_F32) {
                const float * fp = reinterpret_cast<const float *>(row_p);
                for (int32_t d = 0; d < n_k_dim; ++d) {
                    dst[d] += fp[d];
                }
            } else {
                k_traits->to_float(row_p, bm.deq_k_buf.data(), n_k_dim);
                for (int32_t d = 0; d < n_k_dim; ++d) {
                    dst[d] += bm.deq_k_buf[(size_t) d];
                }
            }
        }
    };

    auto accum_mean_from_buf = [&](int32_t i0, int32_t i1, const llama_kv_cell_span & sp, float * dst) {
        std::fill(dst, dst + n_k_dim, 0.0f);
        const int32_t cnt = i1 - i0;
        if (cnt <= 0) {
            return;
        }
        accum_mean_step(i0, i1, sp, dst);
        const float inv = 1.0f / (float) cnt;
        for (int32_t d = 0; d < n_k_dim; ++d) {
            dst[d] *= inv;
        }
    };

    auto accum_mean_chunked = [&](int32_t i0, int32_t i1, float * dst) {
        std::fill(dst, dst + n_k_dim, 0.0f);
        const int32_t cnt = i1 - i0;
        if (cnt <= 0) {
            return;
        }
        for (int32_t s0 = i0; s0 < i1; ) {
            const int32_t s1 = std::min<int32_t>(i1, s0 + (int32_t) std::min<size_t>(chunk_rows, (size_t) (i1 - s0)));
            const auto sp = fetch_span(s0, s1);
            accum_mean_step(s0, s1, sp, dst);
            s0 = s1;
        }
        const float inv = 1.0f / (float) cnt;
        for (int32_t d = 0; d < n_k_dim; ++d) {
            dst[d] *= inv;
        }
    };

    auto build_mid_range = [&](int32_t b_from) {
        const int32_t mid_fetch_lo = mid_lo + b_from * k_blk;
        const int32_t mid_need     = mid_hi - mid_fetch_lo;
        if (mid_need <= 0) {
            return;
        }
        if ((size_t) mid_need <= chunk_rows) {
            const auto mid_sp = fetch_span(mid_fetch_lo, mid_hi);
            if (b_from < n_full) {
                kc.blk_means.resize((size_t) n_full * (size_t) n_k_dim);
                kc.blk_cell0.resize((size_t) n_full);
                for (int32_t b = b_from; b < n_full; ++b) {
                    const int32_t p0 = mid_lo + b * k_blk;
                    accum_mean_from_buf(p0, p0 + k_blk, mid_sp, kc.blk_means.data() + (size_t) b * (size_t) n_k_dim);
                    kc.blk_cell0[(size_t) b] = cells_in[(size_t) p0];
                }
                kc.n_full_blocks = n_full;
            }
            if (tail_len > 0) {
                accum_mean_from_buf(mid_lo + n_full * k_blk, mid_hi, mid_sp, bm.tail_mean_buf.data());
            }
            return;
        }

        // Large cold-start or rebuild: stream in <= 384 KiB block-aligned chunks so bm.raw_k_buf stays <= 512 KiB.
        if (b_from < n_full) {
            kc.blk_means.resize((size_t) n_full * (size_t) n_k_dim);
            kc.blk_cell0.resize((size_t) n_full);
            if ((size_t) k_blk <= chunk_rows) {
                const int32_t blk_chunk = std::max<int32_t>(1, (int32_t) (chunk_rows / (size_t) k_blk));
                for (int32_t b0 = b_from; b0 < n_full; b0 += blk_chunk) {
                    const int32_t b1 = std::min<int32_t>(n_full, b0 + blk_chunk);
                    const auto blk_sp = fetch_span(mid_lo + b0 * k_blk, mid_lo + b1 * k_blk);
                    for (int32_t b = b0; b < b1; ++b) {
                        const int32_t p0 = mid_lo + b * k_blk;
                        accum_mean_from_buf(p0, p0 + k_blk, blk_sp, kc.blk_means.data() + (size_t) b * (size_t) n_k_dim);
                        kc.blk_cell0[(size_t) b] = cells_in[(size_t) p0];
                    }
                }
            } else {
                for (int32_t b = b_from; b < n_full; ++b) {
                    const int32_t p0 = mid_lo + b * k_blk;
                    accum_mean_chunked(p0, p0 + k_blk, kc.blk_means.data() + (size_t) b * (size_t) n_k_dim);
                    kc.blk_cell0[(size_t) b] = cells_in[(size_t) p0];
                }
            }
            kc.n_full_blocks = n_full;
        }
        if (tail_len > 0) {
            accum_mean_chunked(mid_lo + n_full * k_blk, mid_hi, bm.tail_mean_buf.data());
        }
    };

    bm.tail_mean_buf.resize((size_t) n_k_dim);
    bm.loc_mean_buf.resize((size_t) n_k_dim);

    if (!cache_ok) {
        if ((size_t) N <= chunk_rows) {
            // Small cold start (<= 384 KiB): single bulk fetch covering [0 .. N).
            const auto all_sp = fetch_span(0, N);
            accum_mean_from_buf(0, k_sink, all_sp, kc.sink_mean.data());
            if (n_full > 0) {
                kc.blk_means.resize((size_t) n_full * (size_t) n_k_dim);
                kc.blk_cell0.resize((size_t) n_full);
                for (int32_t b = 0; b < n_full; ++b) {
                    const int32_t p0 = mid_lo + b * k_blk;
                    accum_mean_from_buf(p0, p0 + k_blk, all_sp, kc.blk_means.data() + (size_t) b * (size_t) n_k_dim);
                    kc.blk_cell0[(size_t) b] = cells_in[(size_t) p0];
                }
                kc.n_full_blocks = n_full;
            }
            if (tail_len > 0) {
                accum_mean_from_buf(mid_lo + n_full * k_blk, mid_hi, all_sp, bm.tail_mean_buf.data());
            }
            accum_mean_from_buf(loc_lo, N, all_sp, bm.loc_mean_buf.data());
        } else {
            // Long-context cold start: bounded chunked fetches so bm.raw_k_buf stays <= 512 KiB.
            accum_mean_chunked(0, k_sink, kc.sink_mean.data());
            build_mid_range(0);
            accum_mean_chunked(loc_lo, N, bm.loc_mean_buf.data());
        }
    } else {
        // Warm steady-state: bounded fetches for new mid/tail and local-64.
        build_mid_range(b_start);
        accum_mean_chunked(loc_lo, N, bm.loc_mean_buf.data());
    }

    const int32_t last_cached_idx  = (kc.n_full_blocks > 0) ? (mid_lo + kc.n_full_blocks * k_blk - 1) : (k_sink - 1);
    const int32_t last_cached_cell = cells_in[(size_t) last_cached_idx];
    const auto &  kv_cells_seq     = tgt_kv->get_cells(seq_id);
    const llama_pos cached_hi_pos  = ((uint32_t) last_cached_cell < kv_cells_seq.size())
            ? kv_cells_seq.pos_get((uint32_t) last_cached_cell)
            : (llama_pos) std::max<int32_t>(0, anc_pos);

    kc.tgt_kv            = tgt_kv;
    kc.k_type            = k_raw->type;
    kc.seq_id            = seq_id;
    kc.kv_gen            = kv_gen;
    kc.clear_gen         = clear_gen;
    kc.edit_gen          = tgt_kv->get_edit_gen();
    kc.cached_mid_hi_pos = cached_hi_pos;
    kc.tgt_lid           = tgt_lid;
    kc.stream_off     = kv_stream_off;
    kc.last_anc_pos   = anc_pos;
    kc.cached_n_cells = N;
    kc.cached_n_sink  = k_sink;
    kc.cached_w_loc   = w_loc;
    kc.sink_cell0     = cells_in[0];
    kc.sink_cell_last = cells_in[(size_t) (k_sink - 1)];
    kc.n_k_dim        = n_k_dim;

    const int64_t t1_us = prof ? ggml_time_us() : 0;

    auto block_mean_ptr = [&](int32_t b) -> const float * {
        return (b < n_full)
                ? (kc.blk_means.data() + (size_t) b * (size_t) n_k_dim)
                : bm.tail_mean_buf.data();
    };

    bm.block_scores_buf.assign((size_t) n_blocks, 0.0f);

    // When target K is Hadamard-rotated (attn_rot_k_n > 0), k_raw stores H_k * K;
    // skip unrotated target Q projection and use the orthogonal-invariant K_loc · K_blk cosine proxy.
    bool use_tgt_q = valid_prev && aux_prev != nullptr &&
                     tgt_kv->get_attn_rot_k_n() == 0 &&
                     dspine_ensure_bm_q_cache(model_dft, model_tgt, st, slot_idx, tgt_lid);
    if (use_tgt_q) {
        const auto & qc = bm.q_cache[(size_t) slot_idx];
        if (qc.aux_tap_idx < 0 || qc.aux_tap_idx >= 5 ||
            qc.n_embd != (int32_t) model_dft.hparams.n_embd ||
            qc.n_head <= 0 || qc.n_head_kv != n_head_kv || qc.n_hd != n_hd) {
            use_tgt_q = false;
        }
    }
    int64_t t2_us = t1_us;
    if (use_tgt_q) {
        const auto & qc = bm.q_cache[(size_t) slot_idx];
        const int32_t H = qc.n_embd;
        const float * x_in = aux_prev + (size_t) qc.aux_tap_idx * (size_t) H;

        // 1. RMSNorm(x_in) * attn_norm
        double ss = 0.0;
        for (int32_t i = 0; i < H; ++i) {
            ss += (double) x_in[i] * (double) x_in[i];
        }
        const float inv_rms = 1.0f / std::sqrt((float) (ss / (double) H) + qc.eps);
        bm.x_norm_buf.resize((size_t) H);
        for (int32_t i = 0; i < H; ++i) {
            bm.x_norm_buf[(size_t) i] = x_in[i] * inv_rms * qc.attn_norm[(size_t) i];
        }

        // 2. Fast parallel SIMD Q = W_q @ x_norm ([n_head * n_hd])
        const int32_t q_dim = qc.n_head * qc.n_hd;
        bm.q_vec_buf.resize((size_t) q_dim);
        const float * xn    = bm.x_norm_buf.data();
        float       * q_out = bm.q_vec_buf.data();

        dspine_mt_walk_guard pool(st, bm_threads);

        bool q_computed = false;
        if (!qc.wq_raw.empty()) {
            const auto * tc = ggml_get_type_traits_cpu(qc.wq_type);
            if (tc != nullptr && tc->vec_dot != nullptr) {
                const ggml_type vtype = tc->vec_dot_type;
                const void * x_ptr = nullptr;
                if (vtype == GGML_TYPE_F32) {
                    x_ptr = (const void *) xn;
                } else {
                    const auto * x_tc = ggml_get_type_traits_cpu(vtype);
                    if (x_tc != nullptr && x_tc->from_float != nullptr) {
                        bm.x_q_buf.resize(ggml_row_size(vtype, H));
                        x_tc->from_float(xn, bm.x_q_buf.data(), H);
                        x_ptr = bm.x_q_buf.data();
                    }
                }
                if (x_ptr != nullptr) {
                    const uint8_t * w_base   = qc.wq_raw.data();
                    const size_t    row_nb_q = qc.wq_row_bytes;
                    const ggml_vec_dot_t dot_fn = tc->vec_dot;
                    pool.parallel_rows(q_dim, [&](int32_t r0, int32_t r1) {
#if defined(__aarch64__) && (defined(__ARM_FEATURE_DOTPROD) || defined(DSPINE_ARM64_DOTPROD_RUNTIME))
                        if (qc.wq_type == GGML_TYPE_Q8_0 && vtype == GGML_TYPE_Q8_0 && (H & 31) == 0 && dspine_arm64_has_dotprod()) {
                            dspine_mt_matvec_q8_0_q8_0_neon(
                                    q_out + r0, w_base + (size_t) r0 * row_nb_q, row_nb_q,
                                    (const uint8_t *) x_ptr, H, r1 - r0, nullptr);
                            return;
                        }
#endif
                        for (int32_t r = r0; r < r1; ++r) {
                            dot_fn(H, q_out + r, 0, w_base + (size_t) r * row_nb_q, 0, x_ptr, 0, 1);
                        }
                    });
                    q_computed = true;
                }
            }
        }
        if (!q_computed && !qc.wq.empty()) {
            const float * w_f32 = qc.wq.data();
            pool.parallel_rows(q_dim, [&](int32_t r0, int32_t r1) {
                for (int32_t r = r0; r < r1; ++r) {
                    q_out[r] = dspine_sel_dot_f32(w_f32 + (size_t) r * (size_t) H, xn, H);
                }
            });
            q_computed = true;
        }
        t2_us = prof ? ggml_time_us() : 0;

        if (q_computed) {
            // 3. Optional per-head Q-norm + RoPE (NEOX or NORM) + parallel multi-head softmax block scoring
            const int32_t half_rot = qc.n_rot / 2;
            const float   pos_f    = (float) std::max<int32_t>(0, anc_pos);
            const float   kq_scale = 1.0f / std::sqrt((float) qc.n_hd);
            const int32_t gqa_grp  = std::max<int32_t>(1, qc.n_head / std::max<int32_t>(1, qc.n_head_kv));

            bm.cos_r_buf.resize((size_t) half_rot);
            bm.sin_r_buf.resize((size_t) half_rot);
            for (int32_t i = 0; i < half_rot; ++i) {
                const float ang = pos_f * qc.inv_freq[(size_t) i];
                bm.cos_r_buf[(size_t) i] = std::cos(ang);
                bm.sin_r_buf[(size_t) i] = std::sin(ang);
            }

            bm.head_scores_buf.resize((size_t) qc.n_head * (size_t) n_blocks);
            const float * cos_r  = bm.cos_r_buf.data();
            const float * sin_r  = bm.sin_r_buf.data();
            const float * sink_p = kc.sink_mean.data();
            const float * loc_p  = bm.loc_mean_buf.data();

            const auto * f32_tc = ggml_get_type_traits_cpu(GGML_TYPE_F32);
            const ggml_vec_dot_t f32_dot = (f32_tc != nullptr) ? f32_tc->vec_dot : nullptr;

            pool.parallel_items(qc.n_head, 8, 4, [&](int32_t h0, int32_t h1) {
                for (int32_t h = h0; h < h1; ++h) {
                    float * qh = q_out + (size_t) h * (size_t) qc.n_hd;
                    if (qc.has_q_norm) {
                        double hss = 0.0;
                        for (int32_t d = 0; d < qc.n_hd; ++d) {
                            hss += (double) qh[d] * (double) qh[d];
                        }
                        const float hinv = 1.0f / std::sqrt((float) (hss / (double) qc.n_hd) + qc.eps);
                        for (int32_t d = 0; d < qc.n_hd; ++d) {
                            qh[d] = qh[d] * hinv * qc.q_norm[(size_t) d];
                        }
                    }
                    if (qc.rope_neox) {
                        for (int32_t i = 0; i < half_rot; ++i) {
                            const float x0 = qh[i];
                            const float x1 = qh[i + half_rot];
                            const float c  = cos_r[i];
                            const float s  = sin_r[i];
                            qh[i]            = x0 * c - x1 * s;
                            qh[i + half_rot] = x0 * s + x1 * c;
                        }
                    } else {
                        for (int32_t i = 0; i < half_rot; ++i) {
                            const float x0 = qh[2 * i];
                            const float x1 = qh[2 * i + 1];
                            const float c  = cos_r[i];
                            const float s  = sin_r[i];
                            qh[2 * i]     = x0 * c - x1 * s;
                            qh[2 * i + 1] = x0 * s + x1 * c;
                        }
                    }

                    const int32_t kh    = std::min<int32_t>(h / gqa_grp, n_head_kv - 1);
                    const size_t  k_off = (size_t) kh * (size_t) n_hd;

                    auto dot_hd = [&](const float * kp) -> float {
                        float v = 0.0f;
                        if (f32_dot != nullptr) {
                            f32_dot(qc.n_hd, &v, 0, qh, 0, kp, 0, 1);
                        } else {
                            v = dspine_sel_dot_f32(qh, kp, qc.n_hd);
                        }
                        v *= kq_scale;
                        return std::isfinite(v) ? v : -1.0e30f;
                    };

                    float * hs = bm.head_scores_buf.data() + (size_t) h * (size_t) n_blocks;
                    const float s_sink = dot_hd(sink_p + k_off);
                    const float s_loc  = dot_hd(loc_p + k_off);
                    float max_l = std::max(s_sink, s_loc);
                    for (int32_t b = 0; b < n_blocks; ++b) {
                        const float l = dot_hd(block_mean_ptr(b) + k_off);
                        hs[b] = l;
                        if (l > max_l) max_l = l;
                    }
                    float denom = std::exp(s_sink - max_l) + std::exp(s_loc - max_l);
                    for (int32_t b = 0; b < n_blocks; ++b) {
                        const float w = std::exp(hs[b] - max_l);
                        hs[b] = w;
                        denom += w;
                    }
                    const float inv_z = (std::isfinite(denom) && denom > 0.0f) ? (1.0f / denom) : 0.0f;
                    for (int32_t b = 0; b < n_blocks; ++b) {
                        hs[b] *= inv_z;
                    }
                }
            });

            for (int32_t h = 0; h < qc.n_head; ++h) {
                const float * hs = bm.head_scores_buf.data() + (size_t) h * (size_t) n_blocks;
                for (int32_t b = 0; b < n_blocks; ++b) {
                    bm.block_scores_buf[(size_t) b] += hs[b];
                }
            }
        } else {
            use_tgt_q = false;
        }
    }
    if (!use_tgt_q) {
        for (int32_t kh = 0; kh < n_head_kv; ++kh) {
            const float * ql = bm.loc_mean_buf.data() + (size_t) kh * (size_t) n_hd;
            float nq = 1e-6f;
            for (int32_t d = 0; d < n_hd; ++d) {
                nq += ql[d] * ql[d];
            }
            const float inv_nq = 1.0f / std::sqrt(nq);
            for (int32_t b = 0; b < n_blocks; ++b) {
                const float * kb = block_mean_ptr(b) + (size_t) kh * (size_t) n_hd;
                float dot = 0.0f;
                float nk  = 1e-6f;
                for (int32_t d = 0; d < n_hd; ++d) {
                    dot += ql[d] * kb[d];
                    nk  += kb[d] * kb[d];
                }
                const float sim = dot * inv_nq / std::sqrt(nk);
                bm.block_scores_buf[(size_t) b] += std::isfinite(sim) ? sim : 0.0f;
            }
        }
    }

    // Sanitize scores so std::partial_sort always sees a strict weak ordering even under non-finite inputs.
    for (int32_t b = 0; b < n_blocks; ++b) {
        if (!std::isfinite(bm.block_scores_buf[(size_t) b])) {
            bm.block_scores_buf[(size_t) b] = -std::numeric_limits<float>::max();
        }
    }

    // Select top blocks by descending score (deterministic recency tie-break: higher block index wins)
    // until mid_budget cells are filled, then restore strictly ascending block order.
    const int32_t n_need_sort = std::min<int32_t>(
            n_blocks,
            (mid_budget + k_blk - 1) / k_blk + (tail_len > 0 ? 1 : 0));
    bm.order_buf.resize((size_t) n_blocks);
    for (int32_t b = 0; b < n_blocks; ++b) {
        bm.order_buf[(size_t) b] = b;
    }
    std::partial_sort(
            bm.order_buf.begin(), bm.order_buf.begin() + n_need_sort, bm.order_buf.end(),
            [&](int32_t a, int32_t b) {
                const float sa = bm.block_scores_buf[(size_t) a];
                const float sb = bm.block_scores_buf[(size_t) b];
                if (sa != sb) {
                    return sa > sb;
                }
                return a > b;
            });

    bm.chosen_buf.clear();
    bm.chosen_buf.reserve((size_t) n_need_sort);
    int32_t mid_taken = 0;
    for (int32_t i = 0; i < n_need_sort && mid_taken < mid_budget; ++i) {
        const int32_t b     = bm.order_buf[(size_t) i];
        const int32_t p0    = mid_lo + b * k_blk;
        const int32_t p1    = std::min<int32_t>(mid_hi, p0 + k_blk);
        const int32_t avail = std::min<int32_t>(p1 - p0, mid_budget - mid_taken);
        if (avail > 0) {
            bm.chosen_buf.emplace_back(b, avail);
            mid_taken += avail;
        }
    }
    std::sort(bm.chosen_buf.begin(), bm.chosen_buf.end(),
              [](const std::pair<int32_t, int32_t> & a, const std::pair<int32_t, int32_t> & b) {
                  return a.first < b.first;
              });

    out_cells.clear();
    out_cells.reserve((size_t) k_sel);
    out_cells.insert(out_cells.end(), cells_in.begin(), cells_in.begin() + k_sink);
    for (const auto & item : bm.chosen_buf) {
        const int32_t p0 = mid_lo + item.first * k_blk;
        out_cells.insert(out_cells.end(), cells_in.begin() + p0, cells_in.begin() + p0 + item.second);
    }
    out_cells.insert(out_cells.end(), cells_in.end() - w_loc, cells_in.end());

    if (prof) {
        const int64_t t3_us = ggml_time_us();
        bm.prof_calls  += 1;
        bm.prof_dma_us += (t1_us - t0_us);
        bm.prof_q_us   += (t2_us - t1_us);
        bm.prof_sc_us  += (t3_us - t2_us);
        bm.prof_tot_us += (t3_us - t0_us);
        if (bm.prof_calls == 1 || (bm.prof_calls % 200) == 0) {
            const double inv_c = 1.0 / (1000.0 * (double) bm.prof_calls);
            LLAMA_LOG_INFO("[bm-proxy] calls=%lld avg_tot=%.3f ms (dma=%.3f, q_proj=%.3f, score=%.3f) n_kv=%d n_blk=%d thr=%d\n",
                    (long long) bm.prof_calls,
                    (double) bm.prof_tot_us * inv_c,
                    (double) bm.prof_dma_us * inv_c,
                    (double) bm.prof_q_us   * inv_c,
                    (double) bm.prof_sc_us  * inv_c,
                    N, n_blocks, bm_threads);
        }
    }
    return true;
}

bool dspine_select_quest_kv_cells(
        const llama_model          & model_dft,
        const llama_model          * model_tgt,
        const llama_kv_cache       * tgt_kv,
        llama_dspine_step_state    & st,
        int32_t                      slot_idx,
        int32_t                      tgt_lid,
        llama_seq_id                 seq_id,
        int32_t                      kv_stream_off,
        int32_t                      anc_pos,
        const float                * aux_prev,
        bool                         valid_prev,
        const std::vector<int32_t> & cells_in,
        int32_t                      k_sel,
        int32_t                      env_fallback_wloc,
        int32_t                      n_threads,
        std::vector<int32_t>       & out_cells) {
    constexpr int32_t k_blk  = 64;
    constexpr int32_t k_sink = 64;
    const int32_t N = (int32_t) cells_in.size();
    if (tgt_kv == nullptr || k_sel <= 0 || N <= k_sel) {
        out_cells = cells_in;
        return false;
    }
    const int32_t w_loc_raw = (env_fallback_wloc > 0) ? env_fallback_wloc : 512;
    if (slot_idx < 0 || (size_t) slot_idx >= st.bm_proxy.quest_index.size() || k_sel <= k_sink) {
        const int32_t w_loc_fb = std::min<int32_t>(std::max<int32_t>(0, w_loc_raw), k_sel);
        out_cells = cells_in;
        llama_dspine_env_config::select_fallback_kv_cells(out_cells, k_sel, w_loc_fb, 0);
        return false;
    }
    const int32_t w_loc      = std::min<int32_t>(std::max<int32_t>(0, w_loc_raw), k_sel - k_sink);
    const int32_t mid_budget = k_sel - k_sink - w_loc;
    if (mid_budget < k_blk || N <= k_sink + w_loc) {
        out_cells = cells_in;
        llama_dspine_env_config::select_fallback_kv_cells(out_cells, k_sel, w_loc, 0);
        return false;
    }

    ggml_tensor * k_raw = tgt_kv->get_k_raw(tgt_lid);
    if (k_raw == nullptr || k_raw->ne[0] <= 0) {
        out_cells = cells_in;
        llama_dspine_env_config::select_fallback_kv_cells(out_cells, k_sel, w_loc, 0);
        return false;
    }

    const int32_t n_k_dim = (int32_t) k_raw->ne[0];
    int32_t n_head_kv = 0;
    if (model_tgt != nullptr && tgt_lid >= 0 && (uint32_t) tgt_lid < model_tgt->hparams.n_layer) {
        n_head_kv = (int32_t) model_tgt->hparams.n_head_kv((uint32_t) tgt_lid);
    } else if (model_dft.hparams.n_layer > 0) {
        const int32_t dft_lid = std::min<int32_t>(slot_idx, (int32_t) model_dft.hparams.n_layer - 1);
        n_head_kv = (int32_t) model_dft.hparams.n_head_kv((uint32_t) dft_lid);
    }
    const int32_t n_hd = (n_head_kv > 0 && (n_k_dim % n_head_kv) == 0) ? (n_k_dim / n_head_kv) : 0;
    if (n_head_kv <= 0 || n_hd <= 0 || n_head_kv * n_hd != n_k_dim) {
        out_cells = cells_in;
        llama_dspine_env_config::select_fallback_kv_cells(out_cells, k_sel, w_loc, 0);
        return false;
    }

    const bool    prof       = st.env_cfg.profile_sel;
    const int64_t t0_us      = prof ? ggml_time_us() : 0;
    const int32_t bm_threads = std::min<int32_t>(8, std::max<int32_t>(1, n_threads > 0 ? n_threads : 4));
    const int32_t rot_k_n    = tgt_kv->get_attn_rot_k_n();
    const bool    rot_ok     = (rot_k_n == 0) || llama_kv_block_index::is_valid_rot_n(n_hd, rot_k_n);

    auto & bm   = st.bm_proxy;
    auto & qidx = bm.quest_index[(size_t) slot_idx];
    if (qidx.n_k_dim() != n_k_dim || qidx.config().n_head_kv != n_head_kv || qidx.config().n_hd != n_hd ||
        qidx.config().block_size != k_blk) {
        llama_kv_block_index_config cfg;
        cfg.block_size   = k_blk;
        cfg.n_head_kv    = n_head_kv;
        cfg.n_hd         = n_hd;
        cfg.attn_rot_k_n = rot_ok ? rot_k_n : 0;
        cfg.dtype        = LLAMA_KV_BLOCK_DTYPE_F16;
        cfg.score_mode   = LLAMA_KV_BLOCK_SCORE_QUEST;
        cfg.agg_mode     = LLAMA_KV_BLOCK_AGG_SOFTMAX;
        qidx.configure(cfg);
    }

    if (!qidx.sync_from_kv_cache(tgt_kv, tgt_lid, seq_id, kv_stream_off, cells_in, k_sink, w_loc, anc_pos)) {
        out_cells = cells_in;
        llama_dspine_env_config::select_fallback_kv_cells(out_cells, k_sel, w_loc, 0);
        return false;
    }

    const int64_t t1_us    = prof ? ggml_time_us() : 0;
    const int32_t mid_lo   = k_sink;
    const int32_t mid_hi   = N - w_loc;
    const int32_t tail_len = (mid_hi - mid_lo) % k_blk;
    const int32_t n_blocks = qidx.n_blocks();
    if (n_blocks <= 0) {
        out_cells = cells_in;
        llama_dspine_env_config::select_fallback_kv_cells(out_cells, k_sel, w_loc, 0);
        return false;
    }

    bm.block_scores_buf.assign((size_t) n_blocks, 0.0f);

    // Unlike legacy Block-Mean (mode=2/3), Quest (mode=4/5) supports Hadamard-rotated KV
    // directly by applying an exact in-place orthonormal FWHT to every projected Q head.
    bool use_tgt_q = valid_prev && aux_prev != nullptr && rot_ok &&
                     dspine_ensure_bm_q_cache(model_dft, model_tgt, st, slot_idx, tgt_lid);
    if (use_tgt_q) {
        const auto & qc = bm.q_cache[(size_t) slot_idx];
        if (qc.aux_tap_idx < 0 || qc.aux_tap_idx >= 5 ||
            qc.n_embd != (int32_t) model_dft.hparams.n_embd ||
            qc.n_head <= 0 || qc.n_head_kv != n_head_kv || qc.n_hd != n_hd) {
            use_tgt_q = false;
        }
    }

    int64_t t2_us = t1_us;
    if (use_tgt_q) {
        const auto & qc    = bm.q_cache[(size_t) slot_idx];
        const int32_t H    = qc.n_embd;
        const float * x_in = aux_prev + (size_t) qc.aux_tap_idx * (size_t) H;

        // 1. RMSNorm(x_in) * attn_norm
        double ss = 0.0;
        for (int32_t i = 0; i < H; ++i) {
            ss += (double) x_in[i] * (double) x_in[i];
        }
        const float inv_rms = 1.0f / std::sqrt((float) (ss / (double) H) + qc.eps);
        bm.x_norm_buf.resize((size_t) H);
        for (int32_t i = 0; i < H; ++i) {
            bm.x_norm_buf[(size_t) i] = x_in[i] * inv_rms * qc.attn_norm[(size_t) i];
        }

        // 2. Parallel SIMD Q = W_q @ x_norm ([n_head * n_hd])
        const int32_t q_dim = qc.n_head * qc.n_hd;
        bm.q_vec_buf.resize((size_t) q_dim);
        const float * xn    = bm.x_norm_buf.data();
        float       * q_out = bm.q_vec_buf.data();

        dspine_mt_walk_guard pool(st, bm_threads);

        bool q_computed = false;
        if (!qc.wq_raw.empty()) {
            const auto * tc = ggml_get_type_traits_cpu(qc.wq_type);
            if (tc != nullptr && tc->vec_dot != nullptr) {
                const ggml_type vtype = tc->vec_dot_type;
                const void * x_ptr = nullptr;
                if (vtype == GGML_TYPE_F32) {
                    x_ptr = (const void *) xn;
                } else {
                    const auto * x_tc = ggml_get_type_traits_cpu(vtype);
                    if (x_tc != nullptr && x_tc->from_float != nullptr) {
                        bm.x_q_buf.resize(ggml_row_size(vtype, H));
                        x_tc->from_float(xn, bm.x_q_buf.data(), H);
                        x_ptr = bm.x_q_buf.data();
                    }
                }
                if (x_ptr != nullptr) {
                    const uint8_t * w_base   = qc.wq_raw.data();
                    const size_t    row_nb_q = qc.wq_row_bytes;
                    const ggml_vec_dot_t dot_fn = tc->vec_dot;
                    pool.parallel_rows(q_dim, [&](int32_t r0, int32_t r1) {
#if defined(__aarch64__) && (defined(__ARM_FEATURE_DOTPROD) || defined(DSPINE_ARM64_DOTPROD_RUNTIME))
                        if (qc.wq_type == GGML_TYPE_Q8_0 && vtype == GGML_TYPE_Q8_0 && (H & 31) == 0 && dspine_arm64_has_dotprod()) {
                            dspine_mt_matvec_q8_0_q8_0_neon(
                                    q_out + r0, w_base + (size_t) r0 * row_nb_q, row_nb_q,
                                    (const uint8_t *) x_ptr, H, r1 - r0, nullptr);
                            return;
                        }
#endif
                        for (int32_t r = r0; r < r1; ++r) {
                            dot_fn(H, q_out + r, 0, w_base + (size_t) r * row_nb_q, 0, x_ptr, 0, 1);
                        }
                    });
                    q_computed = true;
                }
            }
        }
        if (!q_computed && !qc.wq.empty()) {
            const float * w_f32 = qc.wq.data();
            pool.parallel_rows(q_dim, [&](int32_t r0, int32_t r1) {
                for (int32_t r = r0; r < r1; ++r) {
                    q_out[r] = dspine_sel_dot_f32(w_f32 + (size_t) r * (size_t) H, xn, H);
                }
            });
            q_computed = true;
        }
        t2_us = prof ? ggml_time_us() : 0;

        if (q_computed) {
            // 3. Optional Q-norm + RoPE + optional FWHT rotation + parallel Quest upper-bound softmax scoring
            const int32_t half_rot = qc.n_rot / 2;
            const float   pos_f    = (float) std::max<int32_t>(0, anc_pos);
            const float   kq_scale = 1.0f / std::sqrt((float) qc.n_hd);
            const int32_t gqa_grp  = std::max<int32_t>(1, qc.n_head / std::max<int32_t>(1, qc.n_head_kv));

            bm.cos_r_buf.resize((size_t) half_rot);
            bm.sin_r_buf.resize((size_t) half_rot);
            for (int32_t i = 0; i < half_rot; ++i) {
                const float ang = pos_f * qc.inv_freq[(size_t) i];
                bm.cos_r_buf[(size_t) i] = std::cos(ang);
                bm.sin_r_buf[(size_t) i] = std::sin(ang);
            }

            bm.head_scores_buf.resize((size_t) qc.n_head * (size_t) n_blocks);
            const float * cos_r     = bm.cos_r_buf.data();
            const float * sin_r     = bm.sin_r_buf.data();
            const float * sink_min  = qidx.sink_min().data();
            const float * sink_max  = qidx.sink_max().data();
            const float * sink_mean = qidx.sink_mean().data();
            const float * loc_min   = qidx.loc_min().data();
            const float * loc_max   = qidx.loc_max().data();
            const float * loc_mean  = qidx.loc_mean().data();

            pool.parallel_items(qc.n_head, 8, 4, [&](int32_t h0, int32_t h1) {
                for (int32_t h = h0; h < h1; ++h) {
                    float * qh = q_out + (size_t) h * (size_t) qc.n_hd;
                    if (qc.has_q_norm) {
                        double hss = 0.0;
                        for (int32_t d = 0; d < qc.n_hd; ++d) {
                            hss += (double) qh[d] * (double) qh[d];
                        }
                        const float hinv = 1.0f / std::sqrt((float) (hss / (double) qc.n_hd) + qc.eps);
                        for (int32_t d = 0; d < qc.n_hd; ++d) {
                            qh[d] = qh[d] * hinv * qc.q_norm[(size_t) d];
                        }
                    }
                    if (qc.rope_neox) {
                        for (int32_t i = 0; i < half_rot; ++i) {
                            const float x0 = qh[i];
                            const float x1 = qh[i + half_rot];
                            const float c  = cos_r[i];
                            const float s  = sin_r[i];
                            qh[i]            = x0 * c - x1 * s;
                            qh[i + half_rot] = x0 * s + x1 * c;
                        }
                    } else {
                        for (int32_t i = 0; i < half_rot; ++i) {
                            const float x0 = qh[2 * i];
                            const float x1 = qh[2 * i + 1];
                            const float c  = cos_r[i];
                            const float s  = sin_r[i];
                            qh[2 * i]     = x0 * c - x1 * s;
                            qh[2 * i + 1] = x0 * s + x1 * c;
                        }
                    }

                    // Align Q into the target KV Hadamard-rotated domain before Quest scoring.
                    if (rot_k_n > 1) {
                        llama_kv_block_index::apply_fwht_inplace(qh, qc.n_hd, rot_k_n);
                    }

                    const int32_t kh    = std::min<int32_t>(h / gqa_grp, n_head_kv - 1);
                    const size_t  k_off = (size_t) kh * (size_t) n_hd;

                    float s_sink = llama_kv_block_index::score_envelope_f32(
                            qh, sink_min + k_off, sink_max + k_off, sink_mean + k_off,
                            qc.n_hd, LLAMA_KV_BLOCK_SCORE_QUEST) * kq_scale;
                    float s_loc  = llama_kv_block_index::score_envelope_f32(
                            qh, loc_min + k_off, loc_max + k_off, loc_mean + k_off,
                            qc.n_hd, LLAMA_KV_BLOCK_SCORE_QUEST) * kq_scale;
                    if (!std::isfinite(s_sink)) s_sink = -1.0e30f;
                    if (!std::isfinite(s_loc))  s_loc  = -1.0e30f;

                    float * hs = bm.head_scores_buf.data() + (size_t) h * (size_t) n_blocks;
                    float max_l = std::max(s_sink, s_loc);
                    for (int32_t b = 0; b < n_blocks; ++b) {
                        float l = qidx.score_block_head(b, kh, qh, LLAMA_KV_BLOCK_SCORE_QUEST) * kq_scale;
                        if (!std::isfinite(l)) l = -1.0e30f;
                        hs[b] = l;
                        if (l > max_l) max_l = l;
                    }
                    float denom = std::exp(s_sink - max_l) + std::exp(s_loc - max_l);
                    for (int32_t b = 0; b < n_blocks; ++b) {
                        const float w = std::exp(hs[b] - max_l);
                        hs[b] = w;
                        denom += w;
                    }
                    const float inv_z = (std::isfinite(denom) && denom > 0.0f) ? (1.0f / denom) : 0.0f;
                    for (int32_t b = 0; b < n_blocks; ++b) {
                        hs[b] *= inv_z;
                    }
                }
            });

            for (int32_t h = 0; h < qc.n_head; ++h) {
                const float * hs = bm.head_scores_buf.data() + (size_t) h * (size_t) n_blocks;
                for (int32_t b = 0; b < n_blocks; ++b) {
                    bm.block_scores_buf[(size_t) b] += hs[b];
                }
            }
        } else {
            use_tgt_q = false;
        }
    }

    if (!use_tgt_q) {
        // Fallback when aux_prev/W_q is unavailable: use unit-normalized local mean K as query
        // (already in the same rotated or unrotated domain as k_raw) with Quest upper-bound scoring.
        std::vector<float> q_hat((size_t) n_hd);
        const float * loc_mean = qidx.loc_mean().data();
        for (int32_t kh = 0; kh < n_head_kv; ++kh) {
            const float * ql = loc_mean + (size_t) kh * (size_t) n_hd;
            float nq = 1e-6f;
            for (int32_t d = 0; d < n_hd; ++d) {
                nq += ql[d] * ql[d];
            }
            const float inv_nq = 1.0f / std::sqrt(nq);
            for (int32_t d = 0; d < n_hd; ++d) {
                q_hat[(size_t) d] = ql[d] * inv_nq;
            }
            for (int32_t b = 0; b < n_blocks; ++b) {
                const float sc = qidx.score_block_head(b, kh, q_hat.data(), LLAMA_KV_BLOCK_SCORE_QUEST);
                bm.block_scores_buf[(size_t) b] += std::isfinite(sc) ? sc : 0.0f;
            }
        }
    }

    for (int32_t b = 0; b < n_blocks; ++b) {
        if (!std::isfinite(bm.block_scores_buf[(size_t) b])) {
            bm.block_scores_buf[(size_t) b] = -std::numeric_limits<float>::max();
        }
    }

    const int32_t n_need_sort = std::min<int32_t>(
            n_blocks,
            (mid_budget + k_blk - 1) / k_blk + (tail_len > 0 ? 1 : 0));
    bm.order_buf.resize((size_t) n_blocks);
    for (int32_t b = 0; b < n_blocks; ++b) {
        bm.order_buf[(size_t) b] = b;
    }
    std::partial_sort(
            bm.order_buf.begin(), bm.order_buf.begin() + n_need_sort, bm.order_buf.end(),
            [&](int32_t a, int32_t b) {
                const float sa = bm.block_scores_buf[(size_t) a];
                const float sb = bm.block_scores_buf[(size_t) b];
                if (sa != sb) {
                    return sa > sb;
                }
                return a > b;
            });

    bm.chosen_buf.clear();
    bm.chosen_buf.reserve((size_t) n_need_sort);
    int32_t mid_taken = 0;
    for (int32_t i = 0; i < n_need_sort && mid_taken < mid_budget; ++i) {
        const int32_t b     = bm.order_buf[(size_t) i];
        const int32_t p0    = mid_lo + b * k_blk;
        const int32_t p1    = std::min<int32_t>(mid_hi, p0 + k_blk);
        const int32_t avail = std::min<int32_t>(p1 - p0, mid_budget - mid_taken);
        if (avail > 0) {
            bm.chosen_buf.emplace_back(b, avail);
            mid_taken += avail;
        }
    }
    std::sort(bm.chosen_buf.begin(), bm.chosen_buf.end(),
              [](const std::pair<int32_t, int32_t> & a, const std::pair<int32_t, int32_t> & b) {
                  return a.first < b.first;
              });

    out_cells.clear();
    out_cells.reserve((size_t) k_sel);
    out_cells.insert(out_cells.end(), cells_in.begin(), cells_in.begin() + k_sink);
    for (const auto & item : bm.chosen_buf) {
        const int32_t p0 = mid_lo + item.first * k_blk;
        out_cells.insert(out_cells.end(), cells_in.begin() + p0, cells_in.begin() + p0 + item.second);
    }
    out_cells.insert(out_cells.end(), cells_in.end() - w_loc, cells_in.end());

    if (prof) {
        const int64_t t3_us = ggml_time_us();
        bm.prof_calls  += 1;
        bm.prof_dma_us += (t1_us - t0_us);
        bm.prof_q_us   += (t2_us - t1_us);
        bm.prof_sc_us  += (t3_us - t2_us);
        bm.prof_tot_us += (t3_us - t0_us);
        if (bm.prof_calls == 1 || (bm.prof_calls % 200) == 0) {
            const double inv_c = 1.0 / (1000.0 * (double) bm.prof_calls);
            LLAMA_LOG_INFO("[quest-proxy] calls=%lld avg_tot=%.3f ms (dma=%.3f, q_proj=%.3f, score=%.3f) n_kv=%d n_blk=%d rot=%d thr=%d\n",
                    (long long) bm.prof_calls,
                    (double) bm.prof_tot_us * inv_c,
                    (double) bm.prof_dma_us * inv_c,
                    (double) bm.prof_q_us   * inv_c,
                    (double) bm.prof_sc_us  * inv_c,
                    N, n_blocks, rot_k_n, bm_threads);
        }
    }
    return true;
}

void llm_graph_input_dspine::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);
    GGML_ASSERT(state != nullptr && state->active);

    if (t_anc_tok != nullptr) {
        const int32_t anc_tok = state->anc_tok;
        ggml_backend_tensor_set(t_anc_tok, &anc_tok, 0, sizeof(int32_t));
    }
    if (t_raw_e_a != nullptr) {
        GGML_ASSERT(state->anc_embd_host.size() == (size_t) n_embd);
        ggml_backend_tensor_set(t_raw_e_a, state->anc_embd_host.data(), 0, (size_t) n_embd * sizeof(float));
    }
    if (t_anc_rms != nullptr && t_anc_rms->buffer != nullptr) {
        GGML_ASSERT(state->anc_embd_host.size() == (size_t) n_embd);
        double ss = 0.0;
        const float * ep = state->anc_embd_host.data();
        for (int64_t i = 0; i < n_embd; ++i) {
            ss += (double) ep[i] * (double) ep[i];
        }
        const float mean_sq = std::clamp<float>((float) (ss / (double) n_embd), 1.0e-6f, 1.0e30f);
        const float rms     = std::sqrt(mean_sq);
        ggml_backend_tensor_set(t_anc_rms, &rms, 0, sizeof(float));
    }

    buf_pos.resize((size_t) n_prop);
    for (int64_t s = 0; s < n_prop; ++s) {
        buf_pos[s] = state->anc_pos + (int32_t) s;
    }
    ggml_backend_tensor_set(t_pos, buf_pos.data(), 0, sizeof(int32_t) * n_prop);

    if (t_valid_prev != nullptr) {
        const float vp = state->valid_prev ? 1.0f : 0.0f;
        ggml_backend_tensor_set(t_valid_prev, &vp, 0, sizeof(float));
    }

    const size_t h_bytes = (size_t) n_embd * sizeof(float);
    if (t_taps6 != nullptr) {
        buf_taps6.assign((size_t) (6 * n_embd), 0.0f);
        if (state->valid_prev) {
            if (state->aux_prev.size() == (size_t) (5 * n_embd)) {
                std::memcpy(buf_taps6.data(), state->aux_prev.data(), 5 * h_bytes);
            }
            if (state->h_prev.size() == (size_t) n_embd) {
                std::memcpy(buf_taps6.data() + 5 * n_embd, state->h_prev.data(), h_bytes);
            }
        }
        ggml_backend_tensor_set(t_taps6, buf_taps6.data(), 0, 6 * h_bytes);

        if (t_res_ctx_5 != nullptr) {
            GGML_ASSERT(state->layer_fusion_probs_loaded &&
                        state->layer_fusion_probs_host.size() == (size_t) (6 * n_layer));
            buf_res_ctx.assign((size_t) n_layer * (size_t) n_embd, 0.0f);
            if (state->valid_prev) {
                for (int64_t li = 0; li < n_layer; ++li) {
                    const float * w   = state->layer_fusion_probs_host.data() + li * 6;
                    float *       dst = buf_res_ctx.data() + li * n_embd;
                    const float * t0  = buf_taps6.data() + 0 * n_embd;
                    const float * t1  = buf_taps6.data() + 1 * n_embd;
                    const float * t2  = buf_taps6.data() + 2 * n_embd;
                    const float * t3  = buf_taps6.data() + 3 * n_embd;
                    const float * t4  = buf_taps6.data() + 4 * n_embd;
                    const float * t5  = buf_taps6.data() + 5 * n_embd;
                    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4], w5 = w[5];
                    for (int64_t j = 0; j < n_embd; ++j) {
                        dst[j] = w0 * t0[j] + w1 * t1[j] + w2 * t2[j] + w3 * t3[j] + w4 * t4[j] + w5 * t5[j];
                    }
                }
            }
            ggml_backend_tensor_set(t_res_ctx_5, buf_res_ctx.data(), 0, buf_res_ctx.size() * sizeof(float));
        }
    } else {
        if (state->valid_prev && state->h_prev.size() == (size_t) n_embd) {
            ggml_backend_tensor_set(t_h_prev, state->h_prev.data(), 0, h_bytes);
        } else {
            std::vector<float> z(n_embd, 0.0f);
            ggml_backend_tensor_set(t_h_prev, z.data(), 0, h_bytes);
        }

        if (state->valid_prev && state->aux_prev.size() == (size_t) (5 * n_embd)) {
            ggml_backend_tensor_set(t_aux_prev, state->aux_prev.data(), 0, 5 * h_bytes);
        } else {
            std::vector<float> z(5 * n_embd, 0.0f);
            ggml_backend_tensor_set(t_aux_prev, z.data(), 0, 5 * h_bytes);
        }
    }

    // Pre-mask 3-token GDN boundary activations on host so invalid boundary slots are exact 0.
    if (t_gdn_bnd != nullptr && t_gdn_bnd->buffer != nullptr) {
        buf_bnd.assign((size_t) (6 * n_embd), 0.0f);
        if (state->gdn_bnd_34.size() == (size_t) (3 * n_embd)) {
            for (int t = 0; t < 3; ++t) {
                if (state->gdn_bnd_valid[t]) {
                    std::memcpy(buf_bnd.data() + (size_t) t * n_embd,
                                state->gdn_bnd_34.data() + (size_t) t * n_embd, h_bytes);
                }
            }
        }
        if (state->gdn_bnd_38.size() == (size_t) (3 * n_embd)) {
            for (int t = 0; t < 3; ++t) {
                if (state->gdn_bnd_valid[t]) {
                    std::memcpy(buf_bnd.data() + (size_t) (3 + t) * n_embd,
                                state->gdn_bnd_38.data() + (size_t) t * n_embd, h_bytes);
                }
            }
        }
        ggml_backend_tensor_set(t_gdn_bnd, buf_bnd.data(), 0, 6 * h_bytes);
    }

    // QSA attention mask: [qsa_n_kv + n_prop, n_prop]
    // Active prefix [0..n_valid-1] visible (0.0f); padded bucket tail [n_valid..qsa_n_kv-1] masked (-inf);
    // in-block j <= i visible (0.0f), j > i masked (-inf).
    // Cache host-side mask buffers when (n_valid, n_tot) is unchanged, but ALWAYS upload via
    // ggml_backend_tensor_set because gallocr may alias/reuse input tensor memory after its last consumer.
    {
        const int64_t n_valid = std::min<int64_t>(state->qsa_n_kv, qsa_n_kv);
        const int64_t n_tot   = qsa_n_kv + n_prop;
        if (n_valid != last_mask_n_valid || n_tot != last_mask_n_tot) {
            buf_mask.assign((size_t) (n_tot * n_prop), 0.0f);
            for (int64_t i = 0; i < n_prop; ++i) {
                for (int64_t j = n_valid; j < qsa_n_kv; ++j) {
                    buf_mask[i * n_tot + j] = -INFINITY;
                }
                for (int64_t j = i + 1; j < n_prop; ++j) {
                    buf_mask[i * n_tot + (qsa_n_kv + j)] = -INFINITY;
                }
            }
            if (t_qsa_mask_f16 != nullptr && t_qsa_mask_f16->buffer != nullptr) {
                buf_mask_f16.resize(buf_mask.size());
                for (size_t idx = 0; idx < buf_mask.size(); ++idx) {
                    buf_mask_f16[idx] = ggml_fp32_to_fp16(buf_mask[idx]);
                }
            }
            last_mask_n_valid = n_valid;
            last_mask_n_tot   = n_tot;
        }
        if (t_qsa_mask != nullptr && t_qsa_mask->buffer != nullptr) {
            ggml_backend_tensor_set(t_qsa_mask, buf_mask.data(), 0, buf_mask.size() * sizeof(float));
        }
        if (t_qsa_mask_f16 != nullptr && t_qsa_mask_f16->buffer != nullptr) {
            ggml_backend_tensor_set(t_qsa_mask_f16, buf_mask_f16.data(), 0, buf_mask_f16.size() * sizeof(ggml_fp16_t));
        }
    }

    // QSP-Bridge 8-head causal ALiBi mask: [n_prop, n_prop, qsp_nh]
    if (t_qsp_alibi) {
        std::vector<float> alibi(n_prop * n_prop * qsp_nh, 0.0f);
        for (int64_t h = 0; h < qsp_nh; ++h) {
            const float slope = -0.25f * std::pow(2.0f, (float) h / (float) std::max<int64_t>(1, qsp_nh - 1));
            for (int64_t i = 0; i < n_prop; ++i) {
                for (int64_t j = 0; j < n_prop; ++j) {
                    const float v = (j <= i) ? (slope * (float) (i - j)) : -INFINITY;
                    alibi[(h * n_prop + i) * n_prop + j] = v;
                }
            }
        }
        ggml_backend_tensor_set(t_qsp_alibi, alibi.data(), 0, alibi.size() * sizeof(float));
    }

    // CausalTailCorrector 16-head ALiBi bias: [n_prop, n_prop, tail_nh]
    if (t_tail_alibi) {
        std::vector<float> alibi(n_prop * n_prop * tail_nh, 0.0f);
        for (int64_t h = 0; h < tail_nh; ++h) {
            const float slope = -0.25f * std::pow(2.0f, (float) h / (float) std::max<int64_t>(1, tail_nh - 1));
            for (int64_t i = 0; i < n_prop; ++i) {
                for (int64_t j = 0; j < n_prop; ++j) {
                    alibi[(h * n_prop + i) * n_prop + j] = (j <= i) ? (slope * (float) (i - j)) : 0.0f;
                }
            }
        }
        ggml_backend_tensor_set(t_tail_alibi, alibi.data(), 0, alibi.size() * sizeof(float));
    }

    if (use_ext_clsm) {
        if (qsa_n_kv > 0) {
            const size_t kv_bytes = (size_t) qsa_n_kv * 2 * 256 * sizeof(float);
            for (int li = 0; li < n_layer; ++li) {
                GGML_ASSERT(state->qsa_k_ext[li] != nullptr && state->qsa_v_ext[li] != nullptr);
                ggml_backend_tensor_set(t_qsa_k_ext[li], state->qsa_k_ext[li], 0, kv_bytes);
                ggml_backend_tensor_set(t_qsa_v_ext[li], state->qsa_v_ext[li], 0, kv_bytes);
            }
        }
        if (has_gdn_state) {
            const size_t s_bytes = (size_t) 128 * 128 * 32 * sizeof(float);
            for (int gi = 0; gi < 2; ++gi) {
                if (t_gdn_s_ext[gi] != nullptr && t_gdn_s_ext[gi]->buffer != nullptr) {
                    if (state->gdn_s_ext[gi] != nullptr && state->valid_prev) {
                        ggml_backend_tensor_set(t_gdn_s_ext[gi], state->gdn_s_ext[gi], 0, s_bytes);
                    } else {
                        std::vector<float> z(128 * 128 * 32, 0.0f);
                        ggml_backend_tensor_set(t_gdn_s_ext[gi], z.data(), 0, s_bytes);
                    }
                }
            }
        }
    } else if (qsa_n_kv > 0) {
        const int64_t n_valid = std::min<int64_t>(state->qsa_n_kv, qsa_n_kv);
        buf_cells.resize((size_t) qsa_n_kv);
        for (int li = 0; li < n_layer; ++li) {
            if (t_qsa_cells[li] != nullptr) {
                GGML_ASSERT((int64_t) state->qsa_sel_slots[li].size() >= n_valid);
                const int32_t pad_cell = (n_valid > 0) ? state->qsa_sel_slots[li][0] : 0;
                if (n_valid > 0) {
                    std::memcpy(buf_cells.data(), state->qsa_sel_slots[li].data(), (size_t) n_valid * sizeof(int32_t));
                }
                for (int64_t j = n_valid; j < qsa_n_kv; ++j) {
                    buf_cells[j] = pad_cell;
                }
                ggml_backend_tensor_set(t_qsa_cells[li], buf_cells.data(),
                                        0, (size_t) qsa_n_kv * sizeof(int32_t));
            }
        }
    }

    if (t_gdn_slot != nullptr && t_gdn_slot->buffer != nullptr) {
        const int32_t slot = std::max<int32_t>(0, state->gdn_cell);
        ggml_backend_tensor_set(t_gdn_slot, &slot, 0, sizeof(int32_t));
    }
    if (t_gdn_rows != nullptr && t_gdn_rows->buffer != nullptr) {
        // 64 chunked rows of 8192 elems (= 128*128*32 = 524,288 elems/plane): 64x fewer
        // GET_ROWS dispatches than 4096x128 while saturating all 8 HVX threads cleanly.
        static constexpr int32_t k_gdn_chunk_rows = 64;
        const int32_t raw_cell = std::max<int32_t>(0, state->gdn_cell);
        const int32_t slot     = state->gdn_from_snap ? std::max<int32_t>(0, raw_cell - 1) : raw_cell;
        const int32_t base     = slot * k_gdn_chunk_rows;
        int32_t rows[k_gdn_chunk_rows];
        for (int32_t r = 0; r < k_gdn_chunk_rows; ++r) {
            rows[r] = base + r;
        }
        ggml_backend_tensor_set(t_gdn_rows, rows, 0, sizeof(rows));
    }
}

bool llm_graph_input_dspine::can_reuse(const llm_graph_params & params) {
    return params.dspine_active &&
           params.dspine_n_seq         == 1 &&
           params.dspine_n_prop_active == n_prop &&
           params.dspine_valid_prev    == valid_prev_graph &&
           params.dspine_qsa_n_kv      == qsa_n_kv &&
           params.dspine_use_ext_clsm  == use_ext_clsm &&
           params.dspine_has_gdn_state == has_gdn_state &&
           params.dspine_use_host_embd == use_host_embd &&
           params.dspine_qsa_rot_k_n   == qsa_rot_k_n &&
           params.dspine_qsa_rot_v_n   == qsa_rot_v_n &&
           params.dspine_tgt_kv_gen       == tgt_kv_gen &&
           params.dspine_tgt_recr_gen     == tgt_recr_gen &&
           params.dspine_tgt_kv_alloc     == tgt_kv_alloc &&
           params.dspine_tgt_kv_n_stream  == tgt_kv_n_stream;
}

void llm_graph_input_dspine_batch::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);
    GGML_ASSERT(state != nullptr && state->active && state->n_seq == n_seq);
    GGML_ASSERT((int64_t) state->batch_seqs.size() == n_seq);

    if (t_anc_tok != nullptr) {
        buf_anc_tok.resize((size_t) n_seq);
        for (int64_t b = 0; b < n_seq; ++b) {
            buf_anc_tok[b] = state->batch_seqs[b].anc_tok;
        }
        ggml_backend_tensor_set(t_anc_tok, buf_anc_tok.data(), 0, (size_t) n_seq * sizeof(int32_t));
    }
    if (t_raw_e_a != nullptr) {
        GGML_ASSERT(state->batch_anc_embd_host.size() == (size_t) (n_seq * n_embd));
        ggml_backend_tensor_set(t_raw_e_a, state->batch_anc_embd_host.data(), 0,
                (size_t) (n_seq * n_embd) * sizeof(float));
    }
    if (t_anc_rms != nullptr) {
        GGML_ASSERT(state->batch_anc_rms_host.size() == (size_t) n_seq);
        ggml_backend_tensor_set(t_anc_rms, state->batch_anc_rms_host.data(), 0,
                (size_t) n_seq * sizeof(float));
    }

    buf_pos.resize((size_t) (n_prop * n_seq));
    for (int64_t b = 0; b < n_seq; ++b) {
        const int32_t p0 = state->batch_seqs[b].anc_pos;
        for (int64_t s = 0; s < n_prop; ++s) {
            buf_pos[b * n_prop + s] = p0 + (int32_t) s;
        }
    }
    ggml_backend_tensor_set(t_pos, buf_pos.data(), 0, buf_pos.size() * sizeof(int32_t));

    buf_vp.resize((size_t) n_seq);
    for (int64_t b = 0; b < n_seq; ++b) {
        buf_vp[b] = state->batch_seqs[b].valid_prev ? 1.0f : 0.0f;
    }
    ggml_backend_tensor_set(t_valid_prev, buf_vp.data(), 0, buf_vp.size() * sizeof(float));

    const size_t h_bytes = (size_t) n_embd * sizeof(float);
    buf_taps6.assign((size_t) (6 * n_embd * n_seq), 0.0f);
    for (int64_t b = 0; b < n_seq; ++b) {
        const auto & seq = state->batch_seqs[b];
        if (seq.valid_prev) {
            float * dst_b = buf_taps6.data() + (size_t) b * (size_t) (6 * n_embd);
            if (seq.aux_prev != nullptr) {
                std::memcpy(dst_b, seq.aux_prev, 5 * h_bytes);
            }
            if (seq.h_prev != nullptr) {
                std::memcpy(dst_b + 5 * n_embd, seq.h_prev, h_bytes);
            }
        }
    }
    ggml_backend_tensor_set(t_taps6, buf_taps6.data(), 0, buf_taps6.size() * sizeof(float));

    if (t_res_ctx_5 != nullptr) {
        GGML_ASSERT(state->layer_fusion_probs_loaded &&
                    state->layer_fusion_probs_host.size() == (size_t) (6 * n_layer));
        buf_res_ctx.assign((size_t) (n_layer * n_embd * n_seq), 0.0f);
        for (int64_t b = 0; b < n_seq; ++b) {
            if (!state->batch_seqs[b].valid_prev) {
                continue;
            }
            const float * taps_b = buf_taps6.data() + (size_t) b * (size_t) (6 * n_embd);
            const float * t0 = taps_b + 0 * n_embd;
            const float * t1 = taps_b + 1 * n_embd;
            const float * t2 = taps_b + 2 * n_embd;
            const float * t3 = taps_b + 3 * n_embd;
            const float * t4 = taps_b + 4 * n_embd;
            const float * t5 = taps_b + 5 * n_embd;
            float * res_b = buf_res_ctx.data() + (size_t) b * (size_t) (n_layer * n_embd);
            for (int64_t li = 0; li < n_layer; ++li) {
                const float * w   = state->layer_fusion_probs_host.data() + li * 6;
                float *       dst = res_b + li * n_embd;
                const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4], w5 = w[5];
                for (int64_t j = 0; j < n_embd; ++j) {
                    dst[j] = w0 * t0[j] + w1 * t1[j] + w2 * t2[j] + w3 * t3[j] + w4 * t4[j] + w5 * t5[j];
                }
            }
        }
        ggml_backend_tensor_set(t_res_ctx_5, buf_res_ctx.data(), 0, buf_res_ctx.size() * sizeof(float));
    }

    // Pre-mask per-sequence 3-token GDN boundary activations: [H, 3, N] for each of the 2 GDN target layers.
    if (t_gdn_bnd_0 != nullptr && t_gdn_bnd_0->buffer != nullptr) {
        buf_bnd_0.assign((size_t) (3 * n_embd * n_seq), 0.0f);
        for (int64_t b = 0; b < n_seq; ++b) {
            const auto & seq = state->batch_seqs[b];
            if (seq.gdn_bnd_34 != nullptr) {
                float * dst_b = buf_bnd_0.data() + (size_t) b * (size_t) (3 * n_embd);
                for (int t = 0; t < 3; ++t) {
                    if (seq.gdn_bnd_valid[t]) {
                        std::memcpy(dst_b + (size_t) t * n_embd, seq.gdn_bnd_34 + (size_t) t * n_embd, h_bytes);
                    }
                }
            }
        }
        ggml_backend_tensor_set(t_gdn_bnd_0, buf_bnd_0.data(), 0, buf_bnd_0.size() * sizeof(float));
    }
    if (t_gdn_bnd_1 != nullptr && t_gdn_bnd_1->buffer != nullptr) {
        buf_bnd_1.assign((size_t) (3 * n_embd * n_seq), 0.0f);
        for (int64_t b = 0; b < n_seq; ++b) {
            const auto & seq = state->batch_seqs[b];
            if (seq.gdn_bnd_38 != nullptr) {
                float * dst_b = buf_bnd_1.data() + (size_t) b * (size_t) (3 * n_embd);
                for (int t = 0; t < 3; ++t) {
                    if (seq.gdn_bnd_valid[t]) {
                        std::memcpy(dst_b + (size_t) t * n_embd, seq.gdn_bnd_38 + (size_t) t * n_embd, h_bytes);
                    }
                }
            }
        }
        ggml_backend_tensor_set(t_gdn_bnd_1, buf_bnd_1.data(), 0, buf_bnd_1.size() * sizeof(float));
    }

    // Per-sequence QSA attention mask: [qsa_n_kv + n_prop, n_prop, 1, n_seq]
    {
        const int64_t n_tot = qsa_n_kv + n_prop;
        const size_t  slice = (size_t) (n_tot * n_prop);
        buf_mask.assign(slice * (size_t) n_seq, 0.0f);
        for (int64_t b = 0; b < n_seq; ++b) {
            const int64_t n_valid = std::min<int64_t>(state->batch_seqs[b].qsa_n_kv, qsa_n_kv);
            float * mb = buf_mask.data() + (size_t) b * slice;
            for (int64_t i = 0; i < n_prop; ++i) {
                for (int64_t j = n_valid; j < qsa_n_kv; ++j) {
                    mb[i * n_tot + j] = -INFINITY;
                }
                for (int64_t j = i + 1; j < n_prop; ++j) {
                    mb[i * n_tot + (qsa_n_kv + j)] = -INFINITY;
                }
            }
        }
        if (t_qsa_mask != nullptr && t_qsa_mask->buffer != nullptr) {
            ggml_backend_tensor_set(t_qsa_mask, buf_mask.data(), 0, buf_mask.size() * sizeof(float));
        }
        if (t_qsa_mask_f16 != nullptr && t_qsa_mask_f16->buffer != nullptr) {
            buf_mask_f16.resize(buf_mask.size());
            for (size_t idx = 0; idx < buf_mask.size(); ++idx) {
                buf_mask_f16[idx] = ggml_fp32_to_fp16(buf_mask[idx]);
            }
            ggml_backend_tensor_set(t_qsa_mask_f16, buf_mask_f16.data(), 0,
                    buf_mask_f16.size() * sizeof(ggml_fp16_t));
        }
    }

    if (t_qsp_alibi != nullptr && t_qsp_alibi->buffer != nullptr) {
        std::vector<float> alibi((size_t) (n_prop * n_prop * qsp_nh), 0.0f);
        for (int64_t h = 0; h < qsp_nh; ++h) {
            const float slope = -0.25f * std::pow(2.0f, (float) h / (float) std::max<int64_t>(1, qsp_nh - 1));
            for (int64_t i = 0; i < n_prop; ++i) {
                for (int64_t j = 0; j < n_prop; ++j) {
                    alibi[(h * n_prop + i) * n_prop + j] = (j <= i) ? (slope * (float) (i - j)) : -INFINITY;
                }
            }
        }
        ggml_backend_tensor_set(t_qsp_alibi, alibi.data(), 0, alibi.size() * sizeof(float));
    }

    if (t_tail_alibi != nullptr && t_tail_alibi->buffer != nullptr) {
        std::vector<float> alibi((size_t) (n_prop * n_prop * tail_nh), 0.0f);
        for (int64_t h = 0; h < tail_nh; ++h) {
            const float slope = -0.25f * std::pow(2.0f, (float) h / (float) std::max<int64_t>(1, tail_nh - 1));
            for (int64_t i = 0; i < n_prop; ++i) {
                for (int64_t j = 0; j < n_prop; ++j) {
                    alibi[(h * n_prop + i) * n_prop + j] = (j <= i) ? (slope * (float) (i - j)) : 0.0f;
                }
            }
        }
        ggml_backend_tensor_set(t_tail_alibi, alibi.data(), 0, alibi.size() * sizeof(float));
    }

    if (qsa_n_kv > 0) {
        buf_cells.resize((size_t) (qsa_n_kv * n_seq));
        for (int li = 0; li < n_layer; ++li) {
            if (t_qsa_cells[li] == nullptr) {
                continue;
            }
            // Pick any guaranteed-written finite cell in the batch as fallback pad for sequences with qsa_n_kv == 0
            // (padded entries are always masked -INFINITY, and using a written cell eliminates any 0*NaN risk).
            int32_t fallback_cell = 0;
            for (int64_t b = 0; b < n_seq; ++b) {
                if (state->batch_seqs[b].qsa_n_kv > 0 && !state->batch_seqs[b].qsa_sel_slots[li].empty()) {
                    fallback_cell = state->batch_seqs[b].qsa_sel_slots[li][0];
                    break;
                }
            }
            for (int64_t b = 0; b < n_seq; ++b) {
                const auto & seq = state->batch_seqs[b];
                const int64_t n_valid = std::min<int64_t>(seq.qsa_n_kv, qsa_n_kv);
                int32_t * dst_b = buf_cells.data() + (size_t) b * (size_t) qsa_n_kv;
                GGML_ASSERT((int64_t) seq.qsa_sel_slots[li].size() >= n_valid);
                const int32_t pad_cell = (n_valid > 0) ? seq.qsa_sel_slots[li][0] : fallback_cell;
                if (n_valid > 0) {
                    std::memcpy(dst_b, seq.qsa_sel_slots[li].data(), (size_t) n_valid * sizeof(int32_t));
                }
                for (int64_t j = n_valid; j < qsa_n_kv; ++j) {
                    dst_b[j] = pad_cell;
                }
            }
            ggml_backend_tensor_set(t_qsa_cells[li], buf_cells.data(), 0, buf_cells.size() * sizeof(int32_t));
        }
    }

    if (t_gdn_rows != nullptr && t_gdn_rows->buffer != nullptr) {
        static constexpr int32_t k_gdn_chunk_rows = 64;
        buf_gdn_rows.resize((size_t) (k_gdn_chunk_rows * n_seq));
        for (int64_t b = 0; b < n_seq; ++b) {
            const auto & seq = state->batch_seqs[b];
            int32_t slot = 0;
            if (seq.has_gdn_state) {
                const int32_t raw_cell = std::max<int32_t>(0, seq.gdn_cell);
                slot = gdn_from_snap ? std::max<int32_t>(0, raw_cell - gdn_snap_base) : raw_cell;
            }
            const int32_t base = slot * k_gdn_chunk_rows;
            for (int32_t r = 0; r < k_gdn_chunk_rows; ++r) {
                buf_gdn_rows[b * k_gdn_chunk_rows + r] = base + r;
            }
        }
        ggml_backend_tensor_set(t_gdn_rows, buf_gdn_rows.data(), 0, buf_gdn_rows.size() * sizeof(int32_t));
    }

    if (t_has_gdn != nullptr && t_has_gdn->buffer != nullptr) {
        buf_has_gdn.resize((size_t) n_seq);
        for (int64_t b = 0; b < n_seq; ++b) {
            buf_has_gdn[b] = state->batch_seqs[b].has_gdn_state ? 1.0f : 0.0f;
        }
        ggml_backend_tensor_set(t_has_gdn, buf_has_gdn.data(), 0, buf_has_gdn.size() * sizeof(float));
    }
}

bool llm_graph_input_dspine_batch::can_reuse(const llm_graph_params & params) {
    return params.dspine_active &&
           params.dspine_n_seq            == n_seq &&
           params.dspine_valid_prev       == all_gdn_graph &&
           params.dspine_qsa_n_kv         == qsa_n_kv &&
           !params.dspine_use_ext_clsm &&
           params.dspine_has_gdn_state    == any_gdn_state &&
           params.dspine_gdn_from_snap    == gdn_from_snap &&
           params.dspine_use_host_embd    == use_host_embd &&
           params.dspine_qsa_rot_k_n      == qsa_rot_k_n &&
           params.dspine_qsa_rot_v_n      == qsa_rot_v_n &&
           params.dspine_tgt_kv_gen       == tgt_kv_gen &&
           params.dspine_tgt_recr_gen     == tgt_recr_gen &&
           params.dspine_tgt_kv_alloc     == tgt_kv_alloc &&
           params.dspine_tgt_kv_n_stream  == tgt_kv_n_stream;
}

} // namespace llama_dspine_detail
