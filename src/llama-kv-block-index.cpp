#include "llama-kv-block-index.h"

#include "ggml-backend.h"
#include "llama-kv-cache.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace {

constexpr float k_fp16_max_finite = 65504.0f;

inline float sanitize_k_val(float x) {
    return std::isfinite(x) ? x : 0.0f;
}

inline float clamp_alpha(float alpha) {
    if (!std::isfinite(alpha)) {
        return 0.85f;
    }
    return std::min(1.0f, std::max(0.0f, alpha));
}

inline float clamp_fp16_range(float x) {
    if (!std::isfinite(x)) {
        return 0.0f;
    }
    return std::min(k_fp16_max_finite, std::max(-k_fp16_max_finite, x));
}

inline uint64_t hash_cell_span(const std::vector<int32_t> & cells, int32_t i0, int32_t i1) {
    uint64_t h = 14695981039346656037ULL;
    for (int32_t i = i0; i < i1; ++i) {
        h ^= (uint64_t) (uint32_t) cells[(size_t) i];
        h *= 1099511628211ULL;
    }
    return h;
}

} // namespace

llama_kv_block_index::llama_kv_block_index(const llama_kv_block_index_config & cfg) {
    configure(cfg);
}

void llama_kv_block_index::configure(const llama_kv_block_index_config & cfg) {
    const int32_t new_bs    = (cfg.block_size > 0) ? cfg.block_size : 64;
    const int32_t new_nh_kv = std::max<int32_t>(0, cfg.n_head_kv);
    const int32_t new_nhd   = std::max<int32_t>(0, cfg.n_hd);
    const int64_t dim64     = (int64_t) new_nh_kv * (int64_t) new_nhd;
    const int32_t new_k_dim = (dim64 > 0 && dim64 <= (int64_t) INT32_MAX / 4) ? (int32_t) dim64 : 0;

    const bool geom_changed =
            (cfg_.block_size != new_bs) ||
            (cfg_.n_head_kv  != new_nh_kv) ||
            (cfg_.n_hd       != new_nhd) ||
            (cfg_.dtype      != cfg.dtype) ||
            (n_k_dim_        != new_k_dim);

    cfg_              = cfg;
    cfg_.block_size   = new_bs;
    cfg_.n_head_kv    = new_nh_kv;
    cfg_.n_hd         = new_nhd;
    cfg_.attn_rot_k_n = is_valid_rot_n(new_nhd, cfg.attn_rot_k_n) ? cfg.attn_rot_k_n : 0;
    cfg_.hybrid_alpha = clamp_alpha(cfg.hybrid_alpha);
    n_k_dim_          = new_k_dim;

    if (geom_changed) {
        reset();
    }
}

void llama_kv_block_index::reset() {
    n_full_blocks_ = 0;

    blk_min_f16_.clear();
    blk_max_f16_.clear();
    blk_mean_f16_.clear();
    blk_min_f32_.clear();
    blk_max_f32_.clear();
    blk_mean_f32_.clear();
    blk_cell0_.clear();
    blk_cells_hash_.clear();
    blk_max_pos_.clear();

    open_count_   = 0;
    open_cell0_   = -1;
    open_max_pos_ = -1;
    open_min_.clear();
    open_max_.clear();
    open_sum_.clear();
    open_mean_.clear();
    open_tokens_k_.clear();

    token_cells_.clear();
    token_pos_.clear();

    synced_mode_        = false;
    tgt_kv_             = nullptr;
    k_type_             = GGML_TYPE_COUNT;
    seq_id_             = -1;
    kv_gen_             = 0;
    clear_gen_          = 0;
    edit_gen_           = 0;
    cached_sink_hi_pos_ = -1;
    cached_mid_hi_pos_  = -1;
    tgt_lid_            = -1;
    stream_off_         = 0;
    cached_n_cells_     = 0;
    cached_n_sink_      = 0;
    cached_w_loc_       = 0;
    sink_cell0_         = -1;
    sink_cell_last_     = -1;
    sink_cells_hash_    = 0;
    cached_has_shift_   = false;
    synced_cells_.clear();
    sink_min_.clear();
    sink_max_.clear();
    sink_mean_.clear();
    loc_min_.clear();
    loc_max_.clear();
    loc_mean_.clear();
    std::vector<uint8_t>().swap(raw_k_buf_);
    std::vector<float>().swap(deq_k_buf_);
    std::vector<int32_t>().swap(synced_cells_);

    last_warm_hit_     = false;
    last_rebuilt_blks_ = 0;
    last_dma_calls_    = 0;
    last_dma_bytes_    = 0;
}

size_t llama_kv_block_index::memory_bytes() const {
    size_t bytes = 0;
    bytes += blk_min_f16_.size()  * sizeof(ggml_fp16_t);
    bytes += blk_max_f16_.size()  * sizeof(ggml_fp16_t);
    bytes += blk_mean_f16_.size() * sizeof(ggml_fp16_t);
    bytes += blk_min_f32_.size()  * sizeof(float);
    bytes += blk_max_f32_.size()  * sizeof(float);
    bytes += blk_mean_f32_.size() * sizeof(float);
    bytes += blk_cell0_.size()      * sizeof(int32_t);
    bytes += blk_cells_hash_.size() * sizeof(uint64_t);
    bytes += blk_max_pos_.size()    * sizeof(llama_pos);
    bytes += (open_min_.size() + open_max_.size() + open_sum_.size() + open_mean_.size()) * sizeof(float);
    bytes += open_tokens_k_.size() * sizeof(float);
    bytes += token_cells_.size()  * sizeof(int32_t);
    bytes += token_pos_.size()    * sizeof(llama_pos);
    bytes += (sink_min_.size() + sink_max_.size() + sink_mean_.size()) * sizeof(float);
    bytes += (loc_min_.size()  + loc_max_.size()  + loc_mean_.size())  * sizeof(float);
    bytes += raw_k_buf_.capacity();
    bytes += deq_k_buf_.capacity()    * sizeof(float);
    bytes += synced_cells_.capacity() * sizeof(int32_t);
    return bytes;
}

llama_kv_cell_span llama_kv_fetch_cell_span(
        const ggml_tensor          * k_raw,
        int32_t                      kv_stream_off,
        const std::vector<int32_t> & cells_in,
        int32_t                      i0,
        int32_t                      i1,
        size_t                       row_nb,
        std::vector<uint8_t>       & raw_buf) {
    llama_kv_cell_span sp;
    sp.i0 = i0;
    if (k_raw == nullptr || row_nb == 0 || i1 <= i0) {
        return sp;
    }

    auto resize_raw_bounded = [&](size_t need_bytes) {
        if (need_bytes > raw_buf.capacity()) {
            const size_t cap_limit = std::max<size_t>(need_bytes, LLAMA_KV_SPAN_MAX_BUF_BYTES);
            const size_t grown     = (raw_buf.capacity() <= cap_limit / 2u)
                    ? std::max<size_t>(need_bytes, raw_buf.capacity() * 2u)
                    : cap_limit;
            raw_buf.reserve(std::min<size_t>(grown, cap_limit));
        }
        raw_buf.resize(need_bytes);
    };

    int32_t lo = INT32_MAX;
    int32_t hi = -1;
    for (int32_t i = i0; i < i1; ++i) {
        const int32_t c = cells_in[(size_t) i];
        if (c < lo) lo = c;
        if (c > hi) hi = c;
    }
    const size_t cnt  = (size_t) (i1 - i0);
    const size_t rows = (hi >= lo) ? ((size_t) (hi - lo) + 1u) : 0u;

    const size_t split_gap_rows      = LLAMA_KV_SPAN_SPLIT_GAP_BYTES / row_nb;
    const size_t max_buf_rows        = std::max<size_t>(cnt, LLAMA_KV_SPAN_MAX_BUF_BYTES / row_nb);
    const size_t max_dead_rows       = (max_buf_rows > cnt) ? (max_buf_rows - cnt) : 0u;
    const size_t max_contiguous_rows = std::max<size_t>(cnt * 2u, 64u);

    if ((rows <= max_contiguous_rows || rows <= cnt + split_gap_rows) && rows <= max_buf_rows) {
        sp.lo     = lo;
        sp.packed = false;
        const size_t nbytes = rows * row_nb;
        resize_raw_bounded(nbytes);
        if (rows > 0) {
            ggml_backend_tensor_get(
                    k_raw,
                    raw_buf.data(),
                    ((size_t) kv_stream_off + (size_t) lo) * row_nb,
                    nbytes);
            sp.dma_calls = 1u;
            sp.dma_bytes = nbytes;
        }
        return sp;
    }

    // Fragmented physical cells: sort, deduplicate repeated IDs, and coalesce gaps <= 128 KiB
    // while strictly bounding dead-gap rows so raw_buf stays <= max(cnt*row_nb, 512 KiB).
    std::vector<std::pair<int32_t, size_t>> order;
    order.reserve(cnt);
    for (int32_t i = i0; i < i1; ++i) {
        order.emplace_back(cells_in[(size_t) i], (size_t) (i - i0));
    }
    std::sort(order.begin(), order.end());

    struct cell_run {
        int32_t start;
        size_t  len;
        size_t  dst_row;
    };
    std::vector<cell_run> runs;
    runs.reserve(cnt);
    sp.row_idx.resize(cnt);
    sp.packed = true;

    size_t packed_rows    = 0;
    size_t dead_rows_used = 0;
    for (size_t k = 0; k < order.size(); ++k) {
        const int32_t c = order[k].first;
        if (k == 0) {
            runs.push_back({ c, 1u, packed_rows });
            sp.row_idx[order[k].second] = packed_rows++;
            continue;
        }
        const int32_t prev_c = order[k - 1].first;
        if (c == prev_c) {
            sp.row_idx[order[k].second] = packed_rows - 1u;
            continue;
        }
        const size_t gap_rows = (size_t) (c - prev_c - 1);
        if (gap_rows <= split_gap_rows && dead_rows_used + gap_rows <= max_dead_rows) {
            dead_rows_used  += gap_rows;
            packed_rows     += gap_rows;
            runs.back().len += gap_rows + 1u;
            sp.row_idx[order[k].second] = packed_rows++;
        } else {
            runs.push_back({ c, 1u, packed_rows });
            sp.row_idx[order[k].second] = packed_rows++;
        }
    }

    resize_raw_bounded(packed_rows * row_nb);
    for (const auto & run : runs) {
        const size_t nbytes = run.len * row_nb;
        ggml_backend_tensor_get(
                k_raw,
                raw_buf.data() + run.dst_row * row_nb,
                ((size_t) kv_stream_off + (size_t) run.start) * row_nb,
                nbytes);
        sp.dma_calls += 1u;
        sp.dma_bytes += nbytes;
    }
    return sp;
}

// ── Static Math & Rotated-Domain Helpers ─────────────────────────────────────

bool llama_kv_block_index::is_valid_rot_n(int32_t n_hd, int32_t rot_n) {
    return rot_n > 0 && (rot_n & (rot_n - 1)) == 0 && n_hd > 0 && (n_hd % rot_n) == 0;
}

void llama_kv_block_index::apply_fwht_inplace(float * data, int32_t n_dim, int32_t rot_n) {
    if (data == nullptr || n_dim <= 0 || rot_n <= 1 || (rot_n & (rot_n - 1)) != 0 || (n_dim % rot_n) != 0) {
        return;
    }
    const float inv_sqrt = 1.0f / std::sqrt((float) rot_n);
    for (int32_t base = 0; base < n_dim; base += rot_n) {
        float * blk = data + base;
        for (int32_t step = 1; step < rot_n; step <<= 1) {
            const int32_t stride = step << 1;
            for (int32_t i = 0; i < rot_n; i += stride) {
                float * p0 = blk + i;
                float * p1 = p0 + step;
                for (int32_t j = 0; j < step; ++j) {
                    const float u = p0[j];
                    const float v = p1[j];
                    p0[j] = u + v;
                    p1[j] = u - v;
                }
            }
        }
        for (int32_t i = 0; i < rot_n; ++i) {
            blk[i] *= inv_sqrt;
        }
    }
}

ggml_fp16_t llama_kv_block_index::fp32_to_fp16_floor(float x) {
    const float xc = clamp_fp16_range(x);
    ggml_fp16_t h  = ggml_fp32_to_fp16(xc);
    const float r  = ggml_fp16_to_fp32(h);
    if (r > xc) {
        if ((h & 0x7FFFu) == 0u) {
            h = (ggml_fp16_t) 0x8001u; // -min_subnormal
        } else if ((h & 0x8000u) == 0u) {
            h = (ggml_fp16_t) (h - 1u); // positive -> smaller positive or +0
        } else if (h < 0xFBFFu) {
            h = (ggml_fp16_t) (h + 1u); // negative -> more negative (cap at -65504)
        }
    }
    return h;
}

ggml_fp16_t llama_kv_block_index::fp32_to_fp16_ceil(float x) {
    const float xc = clamp_fp16_range(x);
    ggml_fp16_t h  = ggml_fp32_to_fp16(xc);
    const float r  = ggml_fp16_to_fp32(h);
    if (r < xc) {
        if ((h & 0x7FFFu) == 0u) {
            h = (ggml_fp16_t) 0x0001u; // +min_subnormal
        } else if ((h & 0x8000u) != 0u) {
            h = (ggml_fp16_t) (h - 1u); // negative -> less negative or -0
        } else if (h < 0x7BFFu) {
            h = (ggml_fp16_t) (h + 1u); // positive -> larger positive (cap at +65504)
        }
    }
    return h;
}

float llama_kv_block_index::score_quest_f32(
        const float * q, const float * k_min, const float * k_max, int32_t n_hd) {
    float sum = 0.0f;
    int32_t d = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; d + 8 <= n_hd; d += 8) {
        const float32x4_t q0   = vld1q_f32(q + d);
        const float32x4_t mn0  = vld1q_f32(k_min + d);
        const float32x4_t mx0  = vld1q_f32(k_max + d);
        acc0 = vaddq_f32(acc0, vmaxq_f32(vmulq_f32(q0, mn0), vmulq_f32(q0, mx0)));

        const float32x4_t q1   = vld1q_f32(q + d + 4);
        const float32x4_t mn1  = vld1q_f32(k_min + d + 4);
        const float32x4_t mx1  = vld1q_f32(k_max + d + 4);
        acc1 = vaddq_f32(acc1, vmaxq_f32(vmulq_f32(q1, mn1), vmulq_f32(q1, mx1)));
    }
    for (; d + 4 <= n_hd; d += 4) {
        const float32x4_t q0  = vld1q_f32(q + d);
        const float32x4_t mn0 = vld1q_f32(k_min + d);
        const float32x4_t mx0 = vld1q_f32(k_max + d);
        acc0 = vaddq_f32(acc0, vmaxq_f32(vmulq_f32(q0, mn0), vmulq_f32(q0, mx0)));
    }
    sum = vaddvq_f32(vaddq_f32(acc0, acc1));
#elif defined(__SSE2__)
    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();
    for (; d + 8 <= n_hd; d += 8) {
        const __m128 q0  = _mm_loadu_ps(q + d);
        const __m128 mn0 = _mm_loadu_ps(k_min + d);
        const __m128 mx0 = _mm_loadu_ps(k_max + d);
        acc0 = _mm_add_ps(acc0, _mm_max_ps(_mm_mul_ps(q0, mn0), _mm_mul_ps(q0, mx0)));

        const __m128 q1  = _mm_loadu_ps(q + d + 4);
        const __m128 mn1 = _mm_loadu_ps(k_min + d + 4);
        const __m128 mx1 = _mm_loadu_ps(k_max + d + 4);
        acc1 = _mm_add_ps(acc1, _mm_max_ps(_mm_mul_ps(q1, mn1), _mm_mul_ps(q1, mx1)));
    }
    for (; d + 4 <= n_hd; d += 4) {
        const __m128 q0  = _mm_loadu_ps(q + d);
        const __m128 mn0 = _mm_loadu_ps(k_min + d);
        const __m128 mx0 = _mm_loadu_ps(k_max + d);
        acc0 = _mm_add_ps(acc0, _mm_max_ps(_mm_mul_ps(q0, mn0), _mm_mul_ps(q0, mx0)));
    }
    const __m128 s4 = _mm_add_ps(acc0, acc1);
    float tmp[4];
    _mm_storeu_ps(tmp, s4);
    sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
#endif
    for (; d < n_hd; ++d) {
        const float qd = q[d];
        const float p0 = qd * k_min[d];
        const float p1 = qd * k_max[d];
        sum += (p0 > p1) ? p0 : p1;
    }
    return sum;
}

float llama_kv_block_index::score_quest_f16(
        const float * q, const ggml_fp16_t * k_min, const ggml_fp16_t * k_max, int32_t n_hd) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    float sum = 0.0f;
    int32_t d = 0;
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; d + 8 <= n_hd; d += 8) {
        const float32x4_t q0  = vld1q_f32(q + d);
        const float32x4_t mn0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k_min + d)));
        const float32x4_t mx0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k_max + d)));
        acc0 = vaddq_f32(acc0, vmaxq_f32(vmulq_f32(q0, mn0), vmulq_f32(q0, mx0)));

        const float32x4_t q1  = vld1q_f32(q + d + 4);
        const float32x4_t mn1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k_min + d + 4)));
        const float32x4_t mx1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k_max + d + 4)));
        acc1 = vaddq_f32(acc1, vmaxq_f32(vmulq_f32(q1, mn1), vmulq_f32(q1, mx1)));
    }
    for (; d + 4 <= n_hd; d += 4) {
        const float32x4_t q0  = vld1q_f32(q + d);
        const float32x4_t mn0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k_min + d)));
        const float32x4_t mx0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k_max + d)));
        acc0 = vaddq_f32(acc0, vmaxq_f32(vmulq_f32(q0, mn0), vmulq_f32(q0, mx0)));
    }
    sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; d < n_hd; ++d) {
        const float qd = q[d];
        const float p0 = qd * ggml_fp16_to_fp32(k_min[d]);
        const float p1 = qd * ggml_fp16_to_fp32(k_max[d]);
        sum += (p0 > p1) ? p0 : p1;
    }
    return sum;
#else
    // Chunked bulk FP16->F32 conversion avoids per-element LUT/PLT overhead and unlocks AVX2/F16C.
    float sum = 0.0f;
    float mn_buf[256];
    float mx_buf[256];
    for (int32_t d = 0; d < n_hd; d += 256) {
        const int32_t chunk = std::min<int32_t>(256, n_hd - d);
        ggml_fp16_to_fp32_row(k_min + d, mn_buf, chunk);
        ggml_fp16_to_fp32_row(k_max + d, mx_buf, chunk);
        sum += score_quest_f32(q + d, mn_buf, mx_buf, chunk);
    }
    return sum;
#endif
}

float llama_kv_block_index::score_mean_f32(
        const float * q, const float * k_mean, int32_t n_hd) {
    float sum = 0.0f;
    int32_t d = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; d + 8 <= n_hd; d += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(q + d),     vld1q_f32(k_mean + d));
        acc1 = vfmaq_f32(acc1, vld1q_f32(q + d + 4), vld1q_f32(k_mean + d + 4));
    }
    for (; d + 4 <= n_hd; d += 4) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(q + d), vld1q_f32(k_mean + d));
    }
    sum = vaddvq_f32(vaddq_f32(acc0, acc1));
#elif defined(__SSE2__)
    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();
    for (; d + 8 <= n_hd; d += 8) {
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(q + d),     _mm_loadu_ps(k_mean + d)));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_loadu_ps(q + d + 4), _mm_loadu_ps(k_mean + d + 4)));
    }
    for (; d + 4 <= n_hd; d += 4) {
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(q + d), _mm_loadu_ps(k_mean + d)));
    }
    const __m128 s4 = _mm_add_ps(acc0, acc1);
    float tmp[4];
    _mm_storeu_ps(tmp, s4);
    sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
#endif
    for (; d < n_hd; ++d) {
        sum += q[d] * k_mean[d];
    }
    return sum;
}

float llama_kv_block_index::score_mean_f16(
        const float * q, const ggml_fp16_t * k_mean, int32_t n_hd) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    float sum = 0.0f;
    int32_t d = 0;
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; d + 8 <= n_hd; d += 8) {
        const float32x4_t m0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k_mean + d)));
        const float32x4_t m1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k_mean + d + 4)));
        acc0 = vfmaq_f32(acc0, vld1q_f32(q + d),     m0);
        acc1 = vfmaq_f32(acc1, vld1q_f32(q + d + 4), m1);
    }
    for (; d + 4 <= n_hd; d += 4) {
        const float32x4_t m0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k_mean + d)));
        acc0 = vfmaq_f32(acc0, vld1q_f32(q + d), m0);
    }
    sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; d < n_hd; ++d) {
        sum += q[d] * ggml_fp16_to_fp32(k_mean[d]);
    }
    return sum;
#else
    float sum = 0.0f;
    float m_buf[256];
    for (int32_t d = 0; d < n_hd; d += 256) {
        const int32_t chunk = std::min<int32_t>(256, n_hd - d);
        ggml_fp16_to_fp32_row(k_mean + d, m_buf, chunk);
        sum += score_mean_f32(q + d, m_buf, chunk);
    }
    return sum;
#endif
}

float llama_kv_block_index::score_hybrid_f32(
        const float * q, const float * k_min, const float * k_max, const float * k_mean, int32_t n_hd, float alpha) {
    const float a  = clamp_alpha(alpha);
    const float sq = score_quest_f32(q, k_min, k_max, n_hd);
    const float sm = score_mean_f32(q, k_mean, n_hd);
    return a * sq + (1.0f - a) * sm;
}

float llama_kv_block_index::score_hybrid_f16(
        const float * q, const ggml_fp16_t * k_min, const ggml_fp16_t * k_max, const ggml_fp16_t * k_mean, int32_t n_hd, float alpha) {
    const float a  = clamp_alpha(alpha);
    const float sq = score_quest_f16(q, k_min, k_max, n_hd);
    const float sm = score_mean_f16(q, k_mean, n_hd);
    return a * sq + (1.0f - a) * sm;
}

float llama_kv_block_index::score_envelope_f32(
        const float             * q,
        const float             * k_min,
        const float             * k_max,
        const float             * k_mean,
        int32_t                   n_hd,
        llama_kv_block_score_mode mode,
        float                     hybrid_alpha) {
    switch (mode) {
        case LLAMA_KV_BLOCK_SCORE_MEAN:
            return score_mean_f32(q, k_mean, n_hd);
        case LLAMA_KV_BLOCK_SCORE_HYBRID:
            return score_hybrid_f32(q, k_min, k_max, k_mean, n_hd, hybrid_alpha);
        case LLAMA_KV_BLOCK_SCORE_QUEST:
        default:
            return score_quest_f32(q, k_min, k_max, n_hd);
    }
}

// ── Private Block Commit / Truncation Helpers ────────────────────────────────

void llama_kv_block_index::commit_open_block(int32_t first_cell, llama_pos max_pos) {
    const float inv_cnt = (open_count_ > 0) ? (1.0f / (float) open_count_) : 0.0f;
    const size_t base   = (size_t) n_full_blocks_ * (size_t) n_k_dim_;
    const size_t new_sz = base + (size_t) n_k_dim_;

    if (cfg_.dtype == LLAMA_KV_BLOCK_DTYPE_F16) {
        blk_min_f16_.resize(new_sz);
        blk_max_f16_.resize(new_sz);
        blk_mean_f16_.resize(new_sz);
        for (int32_t d = 0; d < n_k_dim_; ++d) {
            blk_min_f16_[base + (size_t) d]  = fp32_to_fp16_floor(open_min_[(size_t) d]);
            blk_max_f16_[base + (size_t) d]  = fp32_to_fp16_ceil(open_max_[(size_t) d]);
            blk_mean_f16_[base + (size_t) d] = ggml_fp32_to_fp16(clamp_fp16_range(open_sum_[(size_t) d] * inv_cnt));
        }
    } else {
        blk_min_f32_.resize(new_sz);
        blk_max_f32_.resize(new_sz);
        blk_mean_f32_.resize(new_sz);
        for (int32_t d = 0; d < n_k_dim_; ++d) {
            blk_min_f32_[base + (size_t) d]  = open_min_[(size_t) d];
            blk_max_f32_[base + (size_t) d]  = open_max_[(size_t) d];
            blk_mean_f32_[base + (size_t) d] = open_sum_[(size_t) d] * inv_cnt;
        }
    }

    blk_cell0_.push_back(first_cell);
    blk_cells_hash_.push_back(0ULL);
    blk_max_pos_.push_back(max_pos);
    n_full_blocks_ += 1;

    open_count_   = 0;
    open_cell0_   = -1;
    open_max_pos_ = -1;
    open_tokens_k_.clear();
}

void llama_kv_block_index::shrink_full_blocks(int32_t new_n_full) {
    const int32_t keep = std::min(n_full_blocks_, std::max<int32_t>(0, new_n_full));
    const size_t  sz   = (size_t) keep * (size_t) n_k_dim_;
    if (cfg_.dtype == LLAMA_KV_BLOCK_DTYPE_F16) {
        blk_min_f16_.resize(sz);
        blk_max_f16_.resize(sz);
        blk_mean_f16_.resize(sz);
    } else {
        blk_min_f32_.resize(sz);
        blk_max_f32_.resize(sz);
        blk_mean_f32_.resize(sz);
    }
    blk_cell0_.resize((size_t) keep);
    blk_cells_hash_.resize((size_t) keep);
    blk_max_pos_.resize((size_t) keep);
    n_full_blocks_ = keep;
}

void llama_kv_block_index::recompute_open_envelope_from_buffer() {
    if (open_count_ <= 0 || n_k_dim_ <= 0) {
        open_count_   = 0;
        open_cell0_   = -1;
        open_max_pos_ = -1;
        return;
    }
    open_min_.resize((size_t) n_k_dim_);
    open_max_.resize((size_t) n_k_dim_);
    open_sum_.resize((size_t) n_k_dim_);
    open_mean_.resize((size_t) n_k_dim_);

    const float * first = open_tokens_k_.data();
    for (int32_t d = 0; d < n_k_dim_; ++d) {
        const float v = first[d];
        open_min_[(size_t) d] = v;
        open_max_[(size_t) d] = v;
        open_sum_[(size_t) d] = v;
    }
    for (int32_t t = 1; t < open_count_; ++t) {
        const float * row = open_tokens_k_.data() + (size_t) t * (size_t) n_k_dim_;
        for (int32_t d = 0; d < n_k_dim_; ++d) {
            const float v = row[d];
            if (v < open_min_[(size_t) d]) open_min_[(size_t) d] = v;
            if (v > open_max_[(size_t) d]) open_max_[(size_t) d] = v;
            open_sum_[(size_t) d] += v;
        }
    }
    const float inv = 1.0f / (float) open_count_;
    for (int32_t d = 0; d < n_k_dim_; ++d) {
        open_mean_[(size_t) d] = open_sum_[(size_t) d] * inv;
    }
}

// ── Standalone Incremental Token API ─────────────────────────────────────────

bool llama_kv_block_index::append_token(int32_t cell_id, const float * k_f32, llama_pos pos) {
    if (k_f32 == nullptr || n_k_dim_ <= 0 || cfg_.block_size <= 0) {
        return false;
    }
    if (synced_mode_) {
        reset();
    }

    token_cells_.push_back(cell_id);
    token_pos_.push_back(pos);

    if (open_count_ == 0) {
        open_min_.resize((size_t) n_k_dim_);
        open_max_.resize((size_t) n_k_dim_);
        open_sum_.resize((size_t) n_k_dim_);
        open_mean_.resize((size_t) n_k_dim_);
        open_tokens_k_.clear();
        open_tokens_k_.reserve((size_t) cfg_.block_size * (size_t) n_k_dim_);
        open_cell0_   = cell_id;
        open_max_pos_ = pos;

        const size_t off = open_tokens_k_.size();
        open_tokens_k_.resize(off + (size_t) n_k_dim_);
        for (int32_t d = 0; d < n_k_dim_; ++d) {
            const float v = sanitize_k_val(k_f32[d]);
            open_min_[(size_t) d]     = v;
            open_max_[(size_t) d]     = v;
            open_sum_[(size_t) d]     = v;
            open_mean_[(size_t) d]    = v;
            open_tokens_k_[off + (size_t) d] = v;
        }
        open_count_ = 1;
    } else {
        if (pos > open_max_pos_) {
            open_max_pos_ = pos;
        }
        const size_t off = open_tokens_k_.size();
        open_tokens_k_.resize(off + (size_t) n_k_dim_);
        const int32_t next_cnt = open_count_ + 1;
        const float   inv_cnt  = 1.0f / (float) next_cnt;
        for (int32_t d = 0; d < n_k_dim_; ++d) {
            const float v = sanitize_k_val(k_f32[d]);
            if (v < open_min_[(size_t) d]) open_min_[(size_t) d] = v;
            if (v > open_max_[(size_t) d]) open_max_[(size_t) d] = v;
            open_sum_[(size_t) d]     += v;
            open_mean_[(size_t) d]     = open_sum_[(size_t) d] * inv_cnt;
            open_tokens_k_[off + (size_t) d] = v;
        }
        open_count_ = next_cnt;
    }

    if (open_count_ == cfg_.block_size) {
        commit_open_block(open_cell0_, open_max_pos_);
    }
    return true;
}

int32_t llama_kv_block_index::append_tokens(
        const int32_t   * cell_ids,
        const float     * k_f32,
        int32_t           n_tokens,
        const llama_pos * positions) {
    if (cell_ids == nullptr || k_f32 == nullptr || n_tokens <= 0 || n_k_dim_ <= 0) {
        return 0;
    }
    int32_t appended = 0;
    for (int32_t i = 0; i < n_tokens; ++i) {
        const llama_pos pos = (positions != nullptr) ? positions[i] : (llama_pos) -1;
        if (!append_token(cell_ids[i], k_f32 + (size_t) i * (size_t) n_k_dim_, pos)) {
            break;
        }
        appended += 1;
    }
    return appended;
}

int32_t llama_kv_block_index::truncate(int32_t new_n_tokens) {
    if (synced_mode_) {
        // In KV-synced mode, rollback is handled by sync_from_kv_cache via edit_gen.
        if (new_n_tokens <= 0) {
            reset();
            return 0;
        }
        return cached_n_cells_;
    }

    const int32_t cur_n = (int32_t) token_cells_.size();
    if (new_n_tokens >= cur_n) {
        return cur_n;
    }
    if (new_n_tokens <= 0) {
        reset();
        return 0;
    }

    const int32_t full_tokens = n_full_blocks_ * cfg_.block_size;
    if (new_n_tokens >= full_tokens) {
        // Exact rollback within the open tail block (or exact block boundary)!
        const int32_t keep_open = new_n_tokens - full_tokens;
        token_cells_.resize((size_t) new_n_tokens);
        token_pos_.resize((size_t) new_n_tokens);
        open_count_ = keep_open;
        open_tokens_k_.resize((size_t) keep_open * (size_t) n_k_dim_);
        if (keep_open == 0) {
            open_cell0_   = -1;
            open_max_pos_ = -1;
        } else {
            open_cell0_   = token_cells_[(size_t) full_tokens];
            open_max_pos_ = -1;
            for (int32_t i = full_tokens; i < new_n_tokens; ++i) {
                if (token_pos_[(size_t) i] > open_max_pos_) {
                    open_max_pos_ = token_pos_[(size_t) i];
                }
            }
            recompute_open_envelope_from_buffer();
        }
        return new_n_tokens;
    }

    // Rollback crossed into already-closed blocks: retain all intact blocks [0 .. keep_blocks).
    const int32_t keep_blocks = new_n_tokens / cfg_.block_size;
    const int32_t retained    = keep_blocks * cfg_.block_size;
    shrink_full_blocks(keep_blocks);
    open_count_   = 0;
    open_cell0_   = -1;
    open_max_pos_ = -1;
    open_tokens_k_.clear();
    token_cells_.resize((size_t) retained);
    token_pos_.resize((size_t) retained);
    return retained;
}

int32_t llama_kv_block_index::truncate_to_pos(llama_pos pos_cut) {
    if (synced_mode_) {
        return cached_n_cells_;
    }
    const int32_t cur_n = (int32_t) token_pos_.size();
    int32_t cut_idx = cur_n;
    for (int32_t i = 0; i < cur_n; ++i) {
        if (token_pos_[(size_t) i] >= pos_cut) {
            cut_idx = i;
            break;
        }
    }
    return truncate(cut_idx);
}

// ── KV-Cache Synchronized API ────────────────────────────────────────────────

bool llama_kv_block_index::sync_from_kv_cache(
        const llama_kv_cache       * tgt_kv,
        int32_t                      tgt_lid,
        llama_seq_id                 seq_id,
        int32_t                      kv_stream_off,
        const std::vector<int32_t> & cells_in,
        int32_t                      k_sink,
        int32_t                      w_loc,
        int32_t                      anc_pos) {
    last_warm_hit_     = false;
    last_rebuilt_blks_ = 0;
    last_dma_calls_    = 0;
    last_dma_bytes_    = 0;

    const int32_t N = (int32_t) cells_in.size();
    if (tgt_kv == nullptr || seq_id < 0 || n_k_dim_ <= 0 || cfg_.block_size <= 0 ||
        kv_stream_off < 0 || k_sink < 0 || w_loc < 0 || N <= k_sink + w_loc) {
        reset();
        return false;
    }

    ggml_tensor * k_raw = tgt_kv->get_k_raw(tgt_lid);
    if (k_raw == nullptr || k_raw->ne[0] != n_k_dim_ || k_raw->ne[1] <= 0 || k_raw->nb[1] == 0 ||
        (k_raw->ne[2] > 1 && k_raw->nb[2] != k_raw->nb[1] * (size_t) k_raw->ne[1])) {
        reset();
        return false;
    }
    const auto * k_traits = ggml_get_type_traits(k_raw->type);
    if (k_raw->type != GGML_TYPE_F16 && k_raw->type != GGML_TYPE_F32 &&
        (k_traits == nullptr || k_traits->to_float == nullptr)) {
        reset();
        return false;
    }

    const int64_t k_raw_total_rows = k_raw->ne[1] * std::max<int64_t>(1, k_raw->ne[2]);
    for (int32_t c : cells_in) {
        if (c < 0 || (int64_t) kv_stream_off + (int64_t) c >= k_raw_total_rows) {
            reset();
            return false;
        }
    }

    const int32_t rot_n = tgt_kv->get_attn_rot_k_n();
    cfg_.attn_rot_k_n   = is_valid_rot_n(cfg_.n_hd, rot_n) ? rot_n : 0;

    const size_t   row_nb            = k_raw->nb[1];
    const int32_t  k_blk             = cfg_.block_size;
    const int32_t  mid_lo            = k_sink;
    const int32_t  mid_hi            = N - w_loc;
    const int32_t  mid_len           = mid_hi - mid_lo;
    const int32_t  n_full            = mid_len / k_blk;
    const int32_t  tail_len          = mid_len % k_blk;
    const int32_t  loc_lo            = std::max<int32_t>(0, N - k_blk);
    const uint64_t kv_gen            = tgt_kv->get_storage_gen();
    const uint64_t clear_gen         = tgt_kv->clear_generation();
    const bool     has_pending_shift = tgt_kv->get_has_shift();
    const uint64_t cur_sink_hash     = (k_sink > 0) ? hash_cell_span(cells_in, 0, k_sink) : 0ULL;

    // Check warm reuse & partial-prefix retention using llama_kv_cache's edit_gen ring.
    // Pending (or previously observed pending) K-shift forces a full rebuild because
    // k_raw will be RoPE-shifted in-place during deferred llama_kv_cache::update().
    const bool base_match =
            synced_mode_ &&
            !has_pending_shift &&
            !cached_has_shift_ &&
            tgt_kv_ == tgt_kv &&
            k_type_ == k_raw->type &&
            seq_id_ == seq_id &&
            kv_gen_ == kv_gen &&
            clear_gen_ == clear_gen &&
            tgt_lid_ == tgt_lid &&
            stream_off_ == kv_stream_off &&
            cached_n_sink_ == k_sink &&
            cached_w_loc_ == w_loc &&
            (k_sink == 0 || (sink_cell0_ == cells_in[0] &&
                             sink_cell_last_ == cells_in[(size_t) (k_sink - 1)] &&
                             sink_cells_hash_ == cur_sink_hash));

    const bool sink_clean =
            base_match &&
            (k_sink == 0 ||
             (cached_sink_hi_pos_ >= 0 && !tgt_kv->has_edit_since(edit_gen_, seq_id, cached_sink_hi_pos_)));

    int32_t keep_full = 0;
    bool    warm_hit  = false;
    if (sink_clean) {
        keep_full = std::min(n_full_blocks_, n_full);
        while (keep_full > 0) {
            const llama_pos b_pos = blk_max_pos_[(size_t) (keep_full - 1)];
            if (b_pos >= 0 && !tgt_kv->has_edit_since(edit_gen_, seq_id, b_pos)) {
                break;
            }
            --keep_full;
        }
        for (int32_t b = 0; b < keep_full; ++b) {
            const int32_t p0 = mid_lo + b * k_blk;
            if (cells_in[(size_t) p0] != blk_cell0_[(size_t) b] ||
                hash_cell_span(cells_in, p0, p0 + k_blk) != blk_cells_hash_[(size_t) b]) {
                keep_full = b;
                break;
            }
        }
        warm_hit = (k_sink > 0 || keep_full > 0);
    }

    if (!warm_hit) {
        shrink_full_blocks(0);
        keep_full = 0;
    } else if (keep_full < n_full_blocks_) {
        shrink_full_blocks(keep_full);
    }

    synced_mode_ = true;
    token_cells_.clear();
    token_pos_.clear();
    open_tokens_k_.clear();

    deq_k_buf_.resize((size_t) n_k_dim_);
    open_min_.resize((size_t) n_k_dim_);
    open_max_.resize((size_t) n_k_dim_);
    open_sum_.resize((size_t) n_k_dim_);
    open_mean_.resize((size_t) n_k_dim_);
    sink_min_.resize((size_t) n_k_dim_);
    sink_max_.resize((size_t) n_k_dim_);
    sink_mean_.resize((size_t) n_k_dim_);
    loc_min_.resize((size_t) n_k_dim_);
    loc_max_.resize((size_t) n_k_dim_);
    loc_mean_.resize((size_t) n_k_dim_);

    const size_t chunk_rows = std::max<size_t>(1u, LLAMA_KV_SPAN_CHUNK_BYTES / row_nb);

    auto fetch_span = [&](int32_t i0, int32_t i1) -> llama_kv_cell_span {
        llama_kv_cell_span sp = llama_kv_fetch_cell_span(
                k_raw, kv_stream_off, cells_in, i0, i1, row_nb, raw_k_buf_);
        last_dma_calls_ += sp.dma_calls;
        last_dma_bytes_ += sp.dma_bytes;
        return sp;
    };

    auto accum_envelope_step = [&](int32_t i0, int32_t i1, const llama_kv_cell_span & sp,
                                   float * dst_min, float * dst_max, float * dst_sum) {
        for (int32_t i = i0; i < i1; ++i) {
            const uint8_t * row_p = sp.row_ptr(raw_k_buf_, cells_in, i, row_nb);
            if (k_raw->type == GGML_TYPE_F16) {
                const ggml_fp16_t * hp = reinterpret_cast<const ggml_fp16_t *>(row_p);
                for (int32_t d = 0; d < n_k_dim_; ++d) {
                    const float v = sanitize_k_val(ggml_fp16_to_fp32(hp[d]));
                    if (v < dst_min[d]) dst_min[d] = v;
                    if (v > dst_max[d]) dst_max[d] = v;
                    dst_sum[d] += v;
                }
            } else if (k_raw->type == GGML_TYPE_F32) {
                const float * fp = reinterpret_cast<const float *>(row_p);
                for (int32_t d = 0; d < n_k_dim_; ++d) {
                    const float v = sanitize_k_val(fp[d]);
                    if (v < dst_min[d]) dst_min[d] = v;
                    if (v > dst_max[d]) dst_max[d] = v;
                    dst_sum[d] += v;
                }
            } else {
                k_traits->to_float(row_p, deq_k_buf_.data(), n_k_dim_);
                for (int32_t d = 0; d < n_k_dim_; ++d) {
                    const float v = sanitize_k_val(deq_k_buf_[(size_t) d]);
                    if (v < dst_min[d]) dst_min[d] = v;
                    if (v > dst_max[d]) dst_max[d] = v;
                    dst_sum[d] += v;
                }
            }
        }
    };

    auto accum_envelope_from_buf = [&](int32_t i0, int32_t i1, const llama_kv_cell_span & sp,
                                       float * dst_min, float * dst_max, float * dst_mean) {
        const int32_t cnt = i1 - i0;
        if (cnt <= 0) {
            std::fill(dst_min,  dst_min  + n_k_dim_, 0.0f);
            std::fill(dst_max,  dst_max  + n_k_dim_, 0.0f);
            std::fill(dst_mean, dst_mean + n_k_dim_, 0.0f);
            return;
        }
        std::fill(dst_min,  dst_min  + n_k_dim_,  std::numeric_limits<float>::max());
        std::fill(dst_max,  dst_max  + n_k_dim_, -std::numeric_limits<float>::max());
        std::fill(dst_mean, dst_mean + n_k_dim_,  0.0f);
        accum_envelope_step(i0, i1, sp, dst_min, dst_max, dst_mean);
        const float inv = 1.0f / (float) cnt;
        for (int32_t d = 0; d < n_k_dim_; ++d) {
            dst_mean[d] *= inv;
        }
    };

    auto accum_envelope_chunked = [&](int32_t i0, int32_t i1,
                                      float * dst_min, float * dst_max, float * dst_mean) {
        const int32_t cnt = i1 - i0;
        if (cnt <= 0) {
            std::fill(dst_min,  dst_min  + n_k_dim_, 0.0f);
            std::fill(dst_max,  dst_max  + n_k_dim_, 0.0f);
            std::fill(dst_mean, dst_mean + n_k_dim_, 0.0f);
            return;
        }
        std::fill(dst_min,  dst_min  + n_k_dim_,  std::numeric_limits<float>::max());
        std::fill(dst_max,  dst_max  + n_k_dim_, -std::numeric_limits<float>::max());
        std::fill(dst_mean, dst_mean + n_k_dim_,  0.0f);
        for (int32_t s0 = i0; s0 < i1; ) {
            const int32_t s1 = std::min<int32_t>(i1, s0 + (int32_t) std::min<size_t>(chunk_rows, (size_t) (i1 - s0)));
            const auto sp = fetch_span(s0, s1);
            accum_envelope_step(s0, s1, sp, dst_min, dst_max, dst_mean);
            s0 = s1;
        }
        const float inv = 1.0f / (float) cnt;
        for (int32_t d = 0; d < n_k_dim_; ++d) {
            dst_mean[d] *= inv;
        }
    };

    const auto & kv_cells_seq = tgt_kv->get_cells(seq_id);
    auto range_max_pos = [&](int32_t i0, int32_t i1) -> llama_pos {
        llama_pos hi = -1;
        for (int32_t i = i0; i < i1; ++i) {
            const int32_t c = cells_in[(size_t) i];
            if ((uint32_t) c < kv_cells_seq.size()) {
                const llama_pos p = kv_cells_seq.pos_get((uint32_t) c);
                if (p > hi) hi = p;
            }
        }
        if (hi < 0) {
            hi = (anc_pos >= 0) ? (llama_pos) anc_pos : (llama_pos) std::max<int32_t>(0, i1 - 1);
        }
        return hi;
    };

    auto prepare_closed_block_storage = [&]() {
        const size_t new_sz = (size_t) n_full * (size_t) n_k_dim_;
        if (cfg_.dtype == LLAMA_KV_BLOCK_DTYPE_F16) {
            blk_min_f16_.resize(new_sz);
            blk_max_f16_.resize(new_sz);
            blk_mean_f16_.resize(new_sz);
        } else {
            blk_min_f32_.resize(new_sz);
            blk_max_f32_.resize(new_sz);
            blk_mean_f32_.resize(new_sz);
        }
        blk_cell0_.resize((size_t) n_full);
        blk_cells_hash_.resize((size_t) n_full);
        blk_max_pos_.resize((size_t) n_full);
    };

    auto store_closed_block_meta = [&](int32_t b, int32_t p0) {
        blk_cell0_[(size_t) b]      = cells_in[(size_t) p0];
        blk_cells_hash_[(size_t) b] = hash_cell_span(cells_in, p0, p0 + k_blk);
        blk_max_pos_[(size_t) b]    = range_max_pos(p0, p0 + k_blk);
        last_rebuilt_blks_ += 1;
    };

    auto pack_closed_block_f16 = [&](int32_t b) {
        const size_t base = (size_t) b * (size_t) n_k_dim_;
        for (int32_t d = 0; d < n_k_dim_; ++d) {
            blk_min_f16_[base + (size_t) d]  = fp32_to_fp16_floor(open_min_[(size_t) d]);
            blk_max_f16_[base + (size_t) d]  = fp32_to_fp16_ceil(open_max_[(size_t) d]);
            blk_mean_f16_[base + (size_t) d] = ggml_fp32_to_fp16(clamp_fp16_range(open_mean_[(size_t) d]));
        }
    };

    auto build_closed_blocks_range = [&](int32_t b0, int32_t b1, const llama_kv_cell_span & sp) {
        for (int32_t b = b0; b < b1; ++b) {
            const int32_t p0   = mid_lo + b * k_blk;
            const size_t  base = (size_t) b * (size_t) n_k_dim_;
            if (cfg_.dtype == LLAMA_KV_BLOCK_DTYPE_F16) {
                accum_envelope_from_buf(p0, p0 + k_blk, sp,
                                        open_min_.data(), open_max_.data(), open_mean_.data());
                pack_closed_block_f16(b);
            } else {
                accum_envelope_from_buf(p0, p0 + k_blk, sp,
                                        blk_min_f32_.data()  + base,
                                        blk_max_f32_.data()  + base,
                                        blk_mean_f32_.data() + base);
            }
            store_closed_block_meta(b, p0);
        }
    };

    auto build_mid_range = [&](int32_t b_start) {
        const int32_t mid_fetch_lo = mid_lo + b_start * k_blk;
        const int32_t mid_need     = mid_hi - mid_fetch_lo;
        if (mid_need <= 0) {
            open_count_   = 0;
            open_cell0_   = -1;
            open_max_pos_ = -1;
            return;
        }
        if ((size_t) mid_need <= chunk_rows) {
            // Warm steady-state or small rebuild (<= 384 KiB): single fetch for closed block(s) + open tail.
            const auto mid_sp = fetch_span(mid_fetch_lo, mid_hi);
            if (b_start < n_full) {
                prepare_closed_block_storage();
                build_closed_blocks_range(b_start, n_full, mid_sp);
                n_full_blocks_ = n_full;
            }
            if (tail_len > 0) {
                const int32_t tp0 = mid_lo + n_full * k_blk;
                accum_envelope_from_buf(tp0, mid_hi, mid_sp, open_min_.data(), open_max_.data(), open_mean_.data());
                open_count_   = tail_len;
                open_cell0_   = cells_in[(size_t) tp0];
                open_max_pos_ = range_max_pos(tp0, mid_hi);
            } else {
                open_count_   = 0;
                open_cell0_   = -1;
                open_max_pos_ = -1;
            }
            return;
        }

        // Large cold-start or rollback rebuild: stream in <= 384 KiB block-aligned chunks so
        // raw_k_buf_ stays bounded (<= 512 KiB) instead of pinning N * row_nb permanently.
        if (b_start < n_full) {
            prepare_closed_block_storage();
            if ((size_t) k_blk <= chunk_rows) {
                const int32_t blk_chunk = std::max<int32_t>(1, (int32_t) (chunk_rows / (size_t) k_blk));
                for (int32_t b0 = b_start; b0 < n_full; b0 += blk_chunk) {
                    const int32_t b1 = std::min<int32_t>(n_full, b0 + blk_chunk);
                    const auto blk_sp = fetch_span(mid_lo + b0 * k_blk, mid_lo + b1 * k_blk);
                    build_closed_blocks_range(b0, b1, blk_sp);
                }
            } else {
                for (int32_t b = b_start; b < n_full; ++b) {
                    const int32_t p0   = mid_lo + b * k_blk;
                    const size_t  base = (size_t) b * (size_t) n_k_dim_;
                    if (cfg_.dtype == LLAMA_KV_BLOCK_DTYPE_F16) {
                        accum_envelope_chunked(p0, p0 + k_blk, open_min_.data(), open_max_.data(), open_mean_.data());
                        pack_closed_block_f16(b);
                    } else {
                        accum_envelope_chunked(p0, p0 + k_blk,
                                               blk_min_f32_.data()  + base,
                                               blk_max_f32_.data()  + base,
                                               blk_mean_f32_.data() + base);
                    }
                    store_closed_block_meta(b, p0);
                }
            }
            n_full_blocks_ = n_full;
        }
        if (tail_len > 0) {
            const int32_t tp0 = mid_lo + n_full * k_blk;
            accum_envelope_chunked(tp0, mid_hi, open_min_.data(), open_max_.data(), open_mean_.data());
            open_count_   = tail_len;
            open_cell0_   = cells_in[(size_t) tp0];
            open_max_pos_ = range_max_pos(tp0, mid_hi);
        } else {
            open_count_   = 0;
            open_cell0_   = -1;
            open_max_pos_ = -1;
        }
    };

    if (!warm_hit) {
        if ((size_t) N <= chunk_rows) {
            // Small cold start (<= 384 KiB): keep a single bulk fetch covering [0 .. N).
            const auto all_sp = fetch_span(0, N);
            if (k_sink > 0) {
                accum_envelope_from_buf(0, k_sink, all_sp, sink_min_.data(), sink_max_.data(), sink_mean_.data());
                cached_sink_hi_pos_ = range_max_pos(0, k_sink);
            } else {
                std::fill(sink_min_.begin(),  sink_min_.end(),  0.0f);
                std::fill(sink_max_.begin(),  sink_max_.end(),  0.0f);
                std::fill(sink_mean_.begin(), sink_mean_.end(), 0.0f);
                cached_sink_hi_pos_ = -1;
            }
            if (n_full > 0) {
                prepare_closed_block_storage();
                build_closed_blocks_range(0, n_full, all_sp);
                n_full_blocks_ = n_full;
            }
            if (tail_len > 0) {
                const int32_t tp0 = mid_lo + n_full * k_blk;
                accum_envelope_from_buf(tp0, mid_hi, all_sp, open_min_.data(), open_max_.data(), open_mean_.data());
                open_count_   = tail_len;
                open_cell0_   = cells_in[(size_t) tp0];
                open_max_pos_ = range_max_pos(tp0, mid_hi);
            } else {
                open_count_   = 0;
                open_cell0_   = -1;
                open_max_pos_ = -1;
            }
            accum_envelope_from_buf(loc_lo, N, all_sp, loc_min_.data(), loc_max_.data(), loc_mean_.data());
        } else {
            // Long-context cold start: stream sink, middle blocks, tail, and local-64 with <= 512 KiB scratch.
            if (k_sink > 0) {
                accum_envelope_chunked(0, k_sink, sink_min_.data(), sink_max_.data(), sink_mean_.data());
                cached_sink_hi_pos_ = range_max_pos(0, k_sink);
            } else {
                std::fill(sink_min_.begin(),  sink_min_.end(),  0.0f);
                std::fill(sink_max_.begin(),  sink_max_.end(),  0.0f);
                std::fill(sink_mean_.begin(), sink_mean_.end(), 0.0f);
                cached_sink_hi_pos_ = -1;
            }
            build_mid_range(0);
            accum_envelope_chunked(loc_lo, N, loc_min_.data(), loc_max_.data(), loc_mean_.data());
        }
    } else {
        // Warm steady-state (or partial-prefix rollback): bounded DMAs for new mid/tail and local-64.
        build_mid_range(keep_full);
        accum_envelope_chunked(loc_lo, N, loc_min_.data(), loc_max_.data(), loc_mean_.data());
    }

    cached_mid_hi_pos_ = (n_full_blocks_ > 0) ? blk_max_pos_.back() : cached_sink_hi_pos_;
    tgt_kv_            = tgt_kv;
    k_type_            = k_raw->type;
    seq_id_            = seq_id;
    kv_gen_            = kv_gen;
    clear_gen_         = clear_gen;
    edit_gen_          = tgt_kv->get_edit_gen();
    tgt_lid_           = tgt_lid;
    stream_off_        = kv_stream_off;
    cached_n_cells_    = N;
    cached_n_sink_     = k_sink;
    cached_w_loc_      = w_loc;
    sink_cell0_        = (k_sink > 0) ? cells_in[0] : -1;
    sink_cell_last_    = (k_sink > 0) ? cells_in[(size_t) (k_sink - 1)] : -1;
    sink_cells_hash_   = cur_sink_hash;
    cached_has_shift_  = has_pending_shift;
    synced_cells_      = cells_in;
    last_warm_hit_     = warm_hit;
    return true;
}

// ── Block Scoring & Top-K Selection API ──────────────────────────────────────

float llama_kv_block_index::score_block_head(
        int32_t                   b,
        int32_t                   kh,
        const float             * qh,
        llama_kv_block_score_mode mode,
        float                     hybrid_alpha) const {
    const int32_t total_blks = n_blocks();
    if (qh == nullptr || b < 0 || b >= total_blks || kh < 0 || kh >= cfg_.n_head_kv || cfg_.n_hd <= 0) {
        return -1.0e30f;
    }
    const size_t k_off = (size_t) kh * (size_t) cfg_.n_hd;
    if (b < n_full_blocks_) {
        const size_t base = (size_t) b * (size_t) n_k_dim_ + k_off;
        if (cfg_.dtype == LLAMA_KV_BLOCK_DTYPE_F16) {
            switch (mode) {
                case LLAMA_KV_BLOCK_SCORE_MEAN:
                    return score_mean_f16(qh, blk_mean_f16_.data() + base, cfg_.n_hd);
                case LLAMA_KV_BLOCK_SCORE_HYBRID:
                    return score_hybrid_f16(qh, blk_min_f16_.data() + base, blk_max_f16_.data() + base,
                                            blk_mean_f16_.data() + base, cfg_.n_hd, hybrid_alpha);
                case LLAMA_KV_BLOCK_SCORE_QUEST:
                default:
                    return score_quest_f16(qh, blk_min_f16_.data() + base, blk_max_f16_.data() + base, cfg_.n_hd);
            }
        }
        return score_envelope_f32(
                qh,
                blk_min_f32_.data()  + base,
                blk_max_f32_.data()  + base,
                blk_mean_f32_.data() + base,
                cfg_.n_hd, mode, hybrid_alpha);
    }

    // Open / tail partial block (always F32).
    return score_envelope_f32(
            qh,
            open_min_.data()  + k_off,
            open_max_.data()  + k_off,
            open_mean_.data() + k_off,
            cfg_.n_hd, mode, hybrid_alpha);
}

bool llama_kv_block_index::score_blocks(
        const float        * q,
        int32_t              n_q_heads,
        std::vector<float> & out_scores,
        bool                 q_already_rotated,
        int32_t              n_blocks_limit,
        const float        * sink_min_opt,
        const float        * sink_max_opt,
        const float        * sink_mean_opt,
        const float        * loc_min_opt,
        const float        * loc_max_opt,
        const float        * loc_mean_opt) const {
    return score_blocks_impl(
            q, n_q_heads, out_scores, q_already_rotated, n_blocks_limit,
            sink_min_opt, sink_max_opt, sink_mean_opt,
            loc_min_opt, loc_max_opt, loc_mean_opt,
            nullptr, nullptr);
}

bool llama_kv_block_index::score_blocks_impl(
        const float        * q,
        int32_t              n_q_heads,
        std::vector<float> & out_scores,
        bool                 q_already_rotated,
        int32_t              n_blocks_limit,
        const float        * sink_min_opt,
        const float        * sink_max_opt,
        const float        * sink_mean_opt,
        const float        * loc_min_opt,
        const float        * loc_max_opt,
        const float        * loc_mean_opt,
        float              * out_sink_score,
        float              * out_loc_score) const {
    const int32_t total_blks = n_blocks();
    const int32_t n_eval     = (n_blocks_limit > 0) ? std::min(total_blks, n_blocks_limit) : total_blks;
    const bool    want_edge  = (out_sink_score != nullptr || out_loc_score != nullptr);
    if (q == nullptr || n_q_heads <= 0 || cfg_.n_head_kv <= 0 || cfg_.n_hd <= 0 ||
        (n_eval <= 0 && !want_edge)) {
        out_scores.clear();
        return false;
    }

    const int32_t q_dim    = n_q_heads * cfg_.n_hd;
    const float   kq_scale = 1.0f / std::sqrt((float) cfg_.n_hd);
    const int32_t gqa_grp  = std::max<int32_t>(1, n_q_heads / cfg_.n_head_kv);

    const float * q_ptr = q;
    std::vector<float> q_rot_buf;
    if (!q_already_rotated && cfg_.attn_rot_k_n > 1) {
        q_rot_buf.assign(q, q + q_dim);
        apply_fwht_inplace(q_rot_buf.data(), q_dim, cfg_.attn_rot_k_n);
        q_ptr = q_rot_buf.data();
    }

    const bool has_sink_anchor = (sink_min_opt != nullptr && sink_max_opt != nullptr && sink_mean_opt != nullptr);
    const bool has_loc_anchor  = (loc_min_opt  != nullptr && loc_max_opt  != nullptr && loc_mean_opt  != nullptr);

    const float init_score = (cfg_.agg_mode == LLAMA_KV_BLOCK_AGG_MAX)
            ? -std::numeric_limits<float>::max()
            : 0.0f;
    out_scores.assign((size_t) std::max<int32_t>(0, n_eval), init_score);
    if (out_sink_score != nullptr) *out_sink_score = init_score;
    if (out_loc_score  != nullptr) *out_loc_score  = init_score;

    // GQA-grouped scoring: iterate outer over KV head `kh` and block `b` so each block's
    // FP16 envelope is loaded and converted to F32 ONCE for all `gqa_grp` query heads sharing `kh`!
    std::vector<float> grp_logits;
    std::vector<float> mn_f32((size_t) cfg_.n_hd);
    std::vector<float> mx_f32((size_t) cfg_.n_hd);
    std::vector<float> me_f32((size_t) cfg_.n_hd);
    const bool need_min_max = (cfg_.score_mode != LLAMA_KV_BLOCK_SCORE_MEAN);
    const bool need_mean    = (cfg_.score_mode != LLAMA_KV_BLOCK_SCORE_QUEST);

    for (int32_t kh = 0; kh < cfg_.n_head_kv; ++kh) {
        // Find all Q heads mapped to KV head `kh` (matching std::min(h / gqa_grp, n_head_kv - 1)).
        const int32_t h_lo = kh * gqa_grp;
        const int32_t h_hi = (kh + 1 == cfg_.n_head_kv) ? n_q_heads : std::min<int32_t>(n_q_heads, (kh + 1) * gqa_grp);
        const int32_t n_gh = h_hi - h_lo;
        if (n_gh <= 0) {
            continue;
        }
        grp_logits.resize((size_t) n_gh * (size_t) std::max<int32_t>(0, n_eval));
        const size_t k_off = (size_t) kh * (size_t) cfg_.n_hd;

        for (int32_t b = 0; b < n_eval; ++b) {
            const float * p_mn = nullptr;
            const float * p_mx = nullptr;
            const float * p_me = nullptr;
            if (b < n_full_blocks_) {
                const size_t base = (size_t) b * (size_t) n_k_dim_ + k_off;
                if (cfg_.dtype == LLAMA_KV_BLOCK_DTYPE_F16) {
                    if (need_min_max) {
                        ggml_fp16_to_fp32_row(blk_min_f16_.data() + base, mn_f32.data(), cfg_.n_hd);
                        ggml_fp16_to_fp32_row(blk_max_f16_.data() + base, mx_f32.data(), cfg_.n_hd);
                        p_mn = mn_f32.data();
                        p_mx = mx_f32.data();
                    }
                    if (need_mean) {
                        ggml_fp16_to_fp32_row(blk_mean_f16_.data() + base, me_f32.data(), cfg_.n_hd);
                        p_me = me_f32.data();
                    }
                } else {
                    p_mn = blk_min_f32_.data()  + base;
                    p_mx = blk_max_f32_.data()  + base;
                    p_me = blk_mean_f32_.data() + base;
                }
            } else {
                p_mn = open_min_.data()  + k_off;
                p_mx = open_max_.data()  + k_off;
                p_me = open_mean_.data() + k_off;
            }

            for (int32_t gh = 0; gh < n_gh; ++gh) {
                const float * qh = q_ptr + (size_t) (h_lo + gh) * (size_t) cfg_.n_hd;
                float l = score_envelope_f32(qh, p_mn, p_mx, p_me, cfg_.n_hd, cfg_.score_mode, cfg_.hybrid_alpha) * kq_scale;
                if (!std::isfinite(l)) {
                    l = -1.0e30f;
                }
                grp_logits[(size_t) gh * (size_t) n_eval + (size_t) b] = l;
            }
        }

        for (int32_t gh = 0; gh < n_gh; ++gh) {
            const float * qh = q_ptr + (size_t) (h_lo + gh) * (size_t) cfg_.n_hd;
            float * hl = (n_eval > 0) ? (grp_logits.data() + (size_t) gh * (size_t) n_eval) : nullptr;

            const bool need_sink_s = has_sink_anchor && (cfg_.agg_mode == LLAMA_KV_BLOCK_AGG_SOFTMAX || out_sink_score != nullptr);
            const bool need_loc_s  = has_loc_anchor  && (cfg_.agg_mode == LLAMA_KV_BLOCK_AGG_SOFTMAX || out_loc_score  != nullptr);
            float s_sink = -1.0e30f;
            float s_loc  = -1.0e30f;
            if (need_sink_s) {
                s_sink = score_envelope_f32(qh, sink_min_opt + k_off, sink_max_opt + k_off,
                                            sink_mean_opt + k_off, cfg_.n_hd, cfg_.score_mode, cfg_.hybrid_alpha) * kq_scale;
                if (!std::isfinite(s_sink)) s_sink = -1.0e30f;
            }
            if (need_loc_s) {
                s_loc = score_envelope_f32(qh, loc_min_opt + k_off, loc_max_opt + k_off,
                                           loc_mean_opt + k_off, cfg_.n_hd, cfg_.score_mode, cfg_.hybrid_alpha) * kq_scale;
                if (!std::isfinite(s_loc)) s_loc = -1.0e30f;
            }

            if (cfg_.agg_mode == LLAMA_KV_BLOCK_AGG_SOFTMAX) {
                float max_l = -std::numeric_limits<float>::max();
                for (int32_t b = 0; b < n_eval; ++b) {
                    if (hl[b] > max_l) max_l = hl[b];
                }
                if (has_sink_anchor && s_sink > max_l) max_l = s_sink;
                if (has_loc_anchor  && s_loc  > max_l) max_l = s_loc;
                const float ws = has_sink_anchor ? std::exp(s_sink - max_l) : 0.0f;
                const float wl = has_loc_anchor  ? std::exp(s_loc  - max_l) : 0.0f;
                float denom = ws + wl;
                for (int32_t b = 0; b < n_eval; ++b) {
                    const float w = std::exp(hl[b] - max_l);
                    hl[b] = w;
                    denom += w;
                }
                const float inv_z = (std::isfinite(denom) && denom > 0.0f) ? (1.0f / denom) : 0.0f;
                for (int32_t b = 0; b < n_eval; ++b) {
                    out_scores[(size_t) b] += hl[b] * inv_z;
                }
                if (out_sink_score != nullptr && has_sink_anchor) *out_sink_score += ws * inv_z;
                if (out_loc_score  != nullptr && has_loc_anchor)  *out_loc_score  += wl * inv_z;
            } else if (cfg_.agg_mode == LLAMA_KV_BLOCK_AGG_MAX) {
                for (int32_t b = 0; b < n_eval; ++b) {
                    if (hl[b] > out_scores[(size_t) b]) {
                        out_scores[(size_t) b] = hl[b];
                    }
                }
                if (out_sink_score != nullptr && has_sink_anchor && s_sink > *out_sink_score) *out_sink_score = s_sink;
                if (out_loc_score  != nullptr && has_loc_anchor  && s_loc  > *out_loc_score)  *out_loc_score  = s_loc;
            } else {
                for (int32_t b = 0; b < n_eval; ++b) {
                    out_scores[(size_t) b] += hl[b];
                }
                if (out_sink_score != nullptr && has_sink_anchor) *out_sink_score += s_sink;
                if (out_loc_score  != nullptr && has_loc_anchor)  *out_loc_score  += s_loc;
            }
        }
    }

    for (int32_t b = 0; b < n_eval; ++b) {
        if (!std::isfinite(out_scores[(size_t) b])) {
            out_scores[(size_t) b] = -std::numeric_limits<float>::max();
        }
    }
    if (out_sink_score != nullptr && !std::isfinite(*out_sink_score)) {
        *out_sink_score = -std::numeric_limits<float>::max();
    }
    if (out_loc_score != nullptr && !std::isfinite(*out_loc_score)) {
        *out_loc_score = -std::numeric_limits<float>::max();
    }
    return true;
}

bool llama_kv_block_index::select_top_blocks(
        const float          * q,
        int32_t                n_q_heads,
        int32_t                n_blocks_arg,
        int32_t                k_sink,
        int32_t                k_local,
        int32_t                k_mid,
        std::vector<int32_t> & out_slots,
        bool                   q_already_rotated,
        std::vector<int32_t> * out_selected_blocks) const {
    out_slots.clear();
    if (out_selected_blocks != nullptr) {
        out_selected_blocks->clear();
    }

    const std::vector<int32_t> & cells = synced_mode_ ? synced_cells_ : token_cells_;
    const int32_t N = (int32_t) cells.size();
    if (N <= 0 || k_sink < 0 || k_local < 0 || k_mid < 0) {
        return false;
    }

    const int32_t total_budget = k_sink + k_mid + k_local;
    if (total_budget <= 0) {
        return true;
    }
    if (N <= total_budget) {
        out_slots = cells;
        return true;
    }

    const int32_t eff_sink  = std::min<int32_t>(k_sink, N);
    const int32_t eff_local = std::min<int32_t>(k_local, N - eff_sink);
    const int32_t mid_lo    = eff_sink;
    const int32_t mid_hi    = N - eff_local;
    const int32_t mid_len   = mid_hi - mid_lo;

    if (k_mid == 0 || mid_len <= 0) {
        out_slots.reserve((size_t) (eff_sink + eff_local));
        out_slots.insert(out_slots.end(), cells.begin(), cells.begin() + eff_sink);
        out_slots.insert(out_slots.end(), cells.end() - eff_local, cells.end());
        return true;
    }

    const int32_t k_blk = cfg_.block_size;
    if (q == nullptr || n_q_heads <= 0 || k_blk <= 0) {
        return false;
    }

    if (synced_mode_) {
        // Middle blocks [0 .. n_blocks()) partition [cached_n_sink_ .. N - cached_w_loc_).
        // sink_{min,max,mean}_ covers [0 .. cached_n_sink_) completely, while loc_{min,max,mean}_
        // only covers the trailing block [max(0, N - k_blk) .. N).
        // Reject narrowing k_local < cached_w_loc_ when it would expose unindexed tokens in
        // [N - cached_w_loc_ .. N - k_blk) rather than silently dropping them or scoring them
        // with an unrelated envelope.
        const int32_t loc_env_lo   = std::max<int32_t>(0, N - k_blk);
        const int32_t unidx_loc_lo = std::max<int32_t>(mid_lo, N - cached_w_loc_);
        const int32_t unidx_loc_hi = std::min<int32_t>(mid_hi, loc_env_lo);
        if (cached_w_loc_ > 0 && unidx_loc_hi > unidx_loc_lo) {
            return false;
        }

        const int32_t total_blks = n_blocks();
        const int32_t n_eval     = (n_blocks_arg > 0) ? std::min(total_blks, n_blocks_arg) : total_blks;
        const int32_t unc_sink_lo = mid_lo;
        const int32_t unc_sink_hi = std::min<int32_t>(mid_hi, cached_n_sink_);
        const int32_t unc_loc_lo  = std::max<int32_t>(mid_lo, N - cached_w_loc_);
        const int32_t unc_loc_hi  = mid_hi;
        const bool    have_unc_sink = (unc_sink_hi > unc_sink_lo) && !sink_min_.empty() && cached_n_sink_ > 0;
        const bool    have_unc_loc  = (unc_loc_hi  > unc_loc_lo)  && !loc_min_.empty()  && cached_w_loc_  > 0;
        if (n_eval <= 0 && !have_unc_sink && !have_unc_loc) {
            return false;
        }

        std::vector<float> scores;
        const bool have_sink = !sink_min_.empty() && cached_n_sink_ > 0;
        const bool have_loc  = !loc_min_.empty();
        float edge_sink_score = 0.0f;
        float edge_loc_score  = 0.0f;
        if (!score_blocks_impl(
                q, n_q_heads, scores, q_already_rotated, n_eval,
                have_sink ? sink_min_.data()  : nullptr,
                have_sink ? sink_max_.data()  : nullptr,
                have_sink ? sink_mean_.data() : nullptr,
                have_loc  ? loc_min_.data()   : nullptr,
                have_loc  ? loc_max_.data()   : nullptr,
                have_loc  ? loc_mean_.data()  : nullptr,
                have_unc_sink ? &edge_sink_score : nullptr,
                have_unc_loc  ? &edge_loc_score  : nullptr)) {
            return false;
        }

        struct synced_cand {
            int32_t sort_key; // -1 = uncovered sink, [0..n_eval) = middle block, n_eval = uncovered local
            int32_t s0;
            int32_t s1;
            float   score;
        };
        std::vector<synced_cand> cands;
        cands.reserve((size_t) std::max<int32_t>(0, n_eval) + (have_unc_sink ? 1u : 0u) + (have_unc_loc ? 1u : 0u));

        // Filter candidate blocks to those with non-empty overlap with [mid_lo, mid_hi)
        // BEFORE partial_sort so callers requesting k_sink > cached_n_sink_ or
        // k_local > cached_w_loc_ never waste top-K slots on clipped-out blocks.
        for (int32_t b = 0; b < n_eval; ++b) {
            const int32_t p0 = cached_n_sink_ + b * k_blk;
            const int32_t p1 = std::min<int32_t>(N - cached_w_loc_, p0 + k_blk);
            const int32_t s0 = std::max<int32_t>(p0, mid_lo);
            const int32_t s1 = std::min<int32_t>(p1, mid_hi);
            if (s1 > s0) {
                cands.push_back({ b, s0, s1, scores[(size_t) b] });
            }
        }
        if (have_unc_sink) {
            cands.push_back({ -1, unc_sink_lo, unc_sink_hi, edge_sink_score });
        }
        if (have_unc_loc) {
            cands.push_back({ n_eval, unc_loc_lo, unc_loc_hi, edge_loc_score });
        }

        if (cands.empty()) {
            out_slots.reserve((size_t) (eff_sink + eff_local));
            out_slots.insert(out_slots.end(), cells.begin(), cells.begin() + eff_sink);
            out_slots.insert(out_slots.end(), cells.end() - eff_local, cells.end());
            return true;
        }

        // +4 accounts for partial boundary clipping at mid_lo/mid_hi plus up to 2 narrowed edge slices.
        const size_t n_need_sort = std::min<size_t>(
                cands.size(),
                (size_t) (((int64_t) k_mid + (int64_t) k_blk - 1) / (int64_t) k_blk) + 4u);
        std::partial_sort(
                cands.begin(), cands.begin() + (ptrdiff_t) n_need_sort, cands.end(),
                [](const synced_cand & a, const synced_cand & b) {
                    if (a.score != b.score) {
                        return a.score > b.score;
                    }
                    return a.sort_key > b.sort_key; // deterministic recency tie-break
                });

        struct picked_synced_span {
            int32_t sort_key;
            int32_t s0;
            int32_t len;
        };
        std::vector<picked_synced_span> chosen;
        chosen.reserve(n_need_sort);
        int32_t mid_taken = 0;
        for (size_t i = 0; i < n_need_sort && mid_taken < k_mid; ++i) {
            const auto & cand  = cands[i];
            const int32_t avail = std::min<int32_t>(std::max<int32_t>(0, cand.s1 - cand.s0), k_mid - mid_taken);
            if (avail > 0) {
                chosen.push_back({ cand.sort_key, cand.s0, avail });
                mid_taken += avail;
            }
        }
        std::sort(chosen.begin(), chosen.end(),
                  [](const picked_synced_span & a, const picked_synced_span & b) {
                      return a.sort_key < b.sort_key;
                  });

        out_slots.reserve((size_t) (eff_sink + mid_taken + eff_local));
        out_slots.insert(out_slots.end(), cells.begin(), cells.begin() + eff_sink);
        for (const auto & item : chosen) {
            out_slots.insert(out_slots.end(), cells.begin() + item.s0, cells.begin() + item.s0 + item.len);
            if (out_selected_blocks != nullptr && item.sort_key >= 0 && item.sort_key < n_eval) {
                out_selected_blocks->push_back(item.sort_key);
            }
        }
        out_slots.insert(out_slots.end(), cells.end() - eff_local, cells.end());
        return true;
    }

    // Standalone mode: blocks [0 .. n_blocks()) cover [0 .. N) in chunks of block_size.
    const int32_t total_blks = n_blocks();
    if (total_blks <= 0) {
        return false;
    }
    const int32_t b_lo = mid_lo / k_blk;
    const int32_t b_hi = std::min<int32_t>(total_blks, (mid_hi + k_blk - 1) / k_blk);
    const int32_t n_cand_all = std::max<int32_t>(0, b_hi - b_lo);
    const int32_t n_cand = (n_blocks_arg > 0) ? std::min(n_cand_all, n_blocks_arg) : n_cand_all;
    if (n_cand <= 0) {
        out_slots.reserve((size_t) (eff_sink + eff_local));
        out_slots.insert(out_slots.end(), cells.begin(), cells.begin() + eff_sink);
        out_slots.insert(out_slots.end(), cells.end() - eff_local, cells.end());
        return true;
    }

    // Score all blocks up to b_lo + n_cand (uses block 0 / last block as optional anchors if present).
    std::vector<float> all_scores;
    if (!score_blocks(q, n_q_heads, all_scores, q_already_rotated, b_lo + n_cand)) {
        return false;
    }

    std::vector<int32_t> order((size_t) n_cand);
    for (int32_t i = 0; i < n_cand; ++i) {
        order[(size_t) i] = b_lo + i;
    }
    const int32_t n_need_sort = std::min<int32_t>(n_cand, (k_mid + k_blk - 1) / k_blk + 2);
    std::partial_sort(
            order.begin(), order.begin() + n_need_sort, order.end(),
            [&](int32_t a, int32_t b) {
                if (all_scores[(size_t) a] != all_scores[(size_t) b]) {
                    return all_scores[(size_t) a] > all_scores[(size_t) b];
                }
                return a > b; // deterministic recency tie-break
            });

    struct picked_span {
        int32_t blk;
        int32_t s0;
        int32_t len;
    };
    std::vector<picked_span> chosen;
    chosen.reserve((size_t) n_need_sort);
    int32_t mid_taken = 0;
    for (int32_t i = 0; i < n_need_sort && mid_taken < k_mid; ++i) {
        const int32_t b  = order[(size_t) i];
        const int32_t s0 = std::max<int32_t>(b * k_blk, mid_lo);
        const int32_t s1 = std::min<int32_t>((b + 1) * k_blk, mid_hi);
        const int32_t avail = std::min<int32_t>(std::max<int32_t>(0, s1 - s0), k_mid - mid_taken);
        if (avail > 0) {
            chosen.push_back({ b, s0, avail });
            mid_taken += avail;
        }
    }
    std::sort(chosen.begin(), chosen.end(),
              [](const picked_span & a, const picked_span & b) {
                  return a.blk < b.blk;
              });

    out_slots.reserve((size_t) (eff_sink + mid_taken + eff_local));
    out_slots.insert(out_slots.end(), cells.begin(), cells.begin() + eff_sink);
    for (const auto & sp : chosen) {
        out_slots.insert(out_slots.end(), cells.begin() + sp.s0, cells.begin() + sp.s0 + sp.len);
        if (out_selected_blocks != nullptr) {
            out_selected_blocks->push_back(sp.blk);
        }
    }
    out_slots.insert(out_slots.end(), cells.end() - eff_local, cells.end());
    return true;
}

bool llama_kv_block_index::get_block_envelope_f32(
        int32_t              b,
        std::vector<float> & out_min,
        std::vector<float> & out_max,
        std::vector<float> & out_mean) const {
    const int32_t total_blks = n_blocks();
    if (b < 0 || b >= total_blks || n_k_dim_ <= 0) {
        return false;
    }
    out_min.resize((size_t) n_k_dim_);
    out_max.resize((size_t) n_k_dim_);
    out_mean.resize((size_t) n_k_dim_);

    if (b < n_full_blocks_) {
        const size_t base = (size_t) b * (size_t) n_k_dim_;
        if (cfg_.dtype == LLAMA_KV_BLOCK_DTYPE_F16) {
            for (int32_t d = 0; d < n_k_dim_; ++d) {
                out_min[(size_t) d]  = ggml_fp16_to_fp32(blk_min_f16_[base + (size_t) d]);
                out_max[(size_t) d]  = ggml_fp16_to_fp32(blk_max_f16_[base + (size_t) d]);
                out_mean[(size_t) d] = ggml_fp16_to_fp32(blk_mean_f16_[base + (size_t) d]);
            }
        } else {
            std::memcpy(out_min.data(),  blk_min_f32_.data()  + base, (size_t) n_k_dim_ * sizeof(float));
            std::memcpy(out_max.data(),  blk_max_f32_.data()  + base, (size_t) n_k_dim_ * sizeof(float));
            std::memcpy(out_mean.data(), blk_mean_f32_.data() + base, (size_t) n_k_dim_ * sizeof(float));
        }
        return true;
    }

    std::memcpy(out_min.data(),  open_min_.data(),  (size_t) n_k_dim_ * sizeof(float));
    std::memcpy(out_max.data(),  open_max_.data(),  (size_t) n_k_dim_ * sizeof(float));
    std::memcpy(out_mean.data(), open_mean_.data(), (size_t) n_k_dim_ * sizeof(float));
    return true;
}
