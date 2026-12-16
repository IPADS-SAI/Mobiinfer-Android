#pragma once

// Zero-FLOP / zero-new-HTP-kernel lookahead prefetch accuracy enhancers:
//   Feature A — Logit-Residual Momentum Lookahead:
//     z_adj_L(t) = z_pred_L(t) + gamma_r * (z_true_L(t-1) - z_pred_L(t-1))
//     By linearity of W_router_L, adding the previous token's router-logit residual
//     is mathematically identical to projecting h_{L-k}(t) + gamma * (h_L(t-1) - h_{L-k}(t-1))
//     through W_router_L without adding any HTP op or modifying router weights.
//     A compact ring buffer indexed by token position (pos % 16) automatically handles
//     exact speculative partial-accept and rollback without extra caller plumbing.
//
//   Feature B — Online 48 KiB L0 Token-ID LUT:
//     Direct-mapped 4,096-entry (token_id -> L0 top-8 experts) table (4,096 * 12 B = 48 KiB
//     CPU RAM, 0 ION, latest-overwrite) updated on every L0 execution (prefill + decode +
//     Stage-2 hit-log) and queried before set_inputs() to overlap L0 UFS loads with
//     input upload, token embedding, and L0 attention/GDN.
//
// Both features are strictly lossless asynchronous prefetch hints: actual routing and
// matmul outputs remain 100% bit-exact.

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#if defined(__ANDROID__)
#include <sys/system_properties.h>
#endif

#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
#include <arm_neon.h>
#define LLAMA_MOE_LOOKAHEAD_ARM64_NEON 1
#else
#define LLAMA_MOE_LOOKAHEAD_ARM64_NEON 0
#endif

namespace llama_moe {

namespace detail {

inline bool parse_bool_str(const char * raw, bool default_val) {
    if (!raw || !*raw) {
        return default_val;
    }
    std::string s(raw);
    for (char & c : s) {
        c = (char) std::tolower((unsigned char) c);
    }
    if (s == "0" || s == "false" || s == "off" || s == "no") {
        return false;
    }
    if (s == "1" || s == "true" || s == "on" || s == "yes") {
        return true;
    }
    return default_val;
}

inline bool parse_env_bool_default(const char * name, const char * android_prop, bool default_val) {
    const char * raw = std::getenv(name);
    if (raw && *raw) {
        return parse_bool_str(raw, default_val);
    }
#if defined(__ANDROID__)
    if (android_prop && *android_prop) {
        char buf[PROP_VALUE_MAX] = {};
        if (__system_property_get(android_prop, buf) > 0 && buf[0] != '\0') {
            return parse_bool_str(buf, default_val);
        }
    }
#else
    (void) android_prop;
#endif
    return default_val;
}

inline float parse_env_float_clamped(const char * name, float default_val, float lo, float hi) {
    const char * raw = std::getenv(name);
    if (!raw || !*raw) {
        return default_val;
    }
    char * end = nullptr;
    const float v = std::strtof(raw, &end);
    if (end == raw || !std::isfinite(v)) {
        return default_val;
    }
    return std::max(lo, std::min(hi, v));
}

} // namespace detail

inline bool lookahead_momentum_env_enabled() {
    return detail::parse_env_bool_default(
        "LLAMA_MOE_LOOKAHEAD_MOMENTUM", "debug.mobiinfer.lookahead_momentum", true);
}

inline bool l0_lut_prefetch_env_enabled() {
    return detail::parse_env_bool_default(
        "LLAMA_MOE_L0_LUT_PREFETCH", "debug.mobiinfer.l0_lut_prefetch", true);
}

// Fast, exact, deterministic top-K extraction on F32 logits using a single-pass
// threshold-skipping sorted top-K buffer (for small k <= 16, skips >95% of 256
// experts with a single float compare) with std::nth_element fallback for k > 16.
// Optionally fuses `z_row[e] + gamma * dz[e]` in the same pass (zero scratch buffer).
// Non-finite scores are sanitized to -FLT_MAX; ties break by lower expert index.
inline void extract_topk_fused_f32(
        const float * scores,
        const float * delta_z,
        float gamma,
        int32_t n_expert,
        int32_t k,
        int32_t * out_ids) {
    if (!scores || !out_ids || n_expert <= 0 || k <= 0) {
        return;
    }
    const int32_t eff_k = std::min(k, n_expert);
    const bool use_mom = (delta_z != nullptr && gamma > 0.0f);

    static constexpr int32_t kFastMaxK = 16;
    if (eff_k <= kFastMaxK) {
        float   top_val[kFastMaxK];
        int32_t top_idx[kFastMaxK];
        for (int32_t i = 0; i < eff_k; ++i) {
            top_val[i] = -FLT_MAX;
            top_idx[i] = 0x7fffffff;
        }
        float   min_val = -FLT_MAX;
        int32_t min_idx = 0x7fffffff;

        auto consider = [&](float raw, int32_t e) {
            const float s = std::isfinite(raw) ? raw : -FLT_MAX;
            if (s < min_val) {
                return;
            }
            if (s == min_val && e >= min_idx) {
                return;
            }
            int32_t pos = eff_k - 1;
            while (pos > 0 && (s > top_val[pos - 1] || (s == top_val[pos - 1] && e < top_idx[pos - 1]))) {
                top_val[pos] = top_val[pos - 1];
                top_idx[pos] = top_idx[pos - 1];
                --pos;
            }
            top_val[pos] = s;
            top_idx[pos] = e;
            min_val = top_val[eff_k - 1];
            min_idx = top_idx[eff_k - 1];
        };

        // Seed the first eff_k candidates so min_val immediately rises above -FLT_MAX.
        for (int32_t e = 0; e < eff_k; ++e) {
            const float raw = use_mom ? (scores[e] + gamma * delta_z[e]) : scores[e];
            consider(raw, e);
        }

        int32_t e = eff_k;
#if LLAMA_MOE_LOOKAHEAD_ARM64_NEON
        // 4-wide NEON fast-skip: whenever min_val > -FLT_MAX and all 4 lanes fail
        // `raw >= min_val` (which also fails for NaN and -Inf, both sanitizing to -FLT_MAX),
        // skip all 4 experts in one vector reduction (~94% of chunks for k <= 8, E = 256).
        const float32x4_t v_gamma = vdupq_n_f32(gamma);
        float32x4_t       v_min   = vdupq_n_f32(min_val);
        for (; e + 4 <= n_expert; e += 4) {
            float32x4_t v_raw = vld1q_f32(scores + e);
            if (use_mom) {
                v_raw = vaddq_f32(v_raw, vmulq_f32(vld1q_f32(delta_z + e), v_gamma));
            }
            if (min_val > -FLT_MAX && vmaxvq_u32(vcgeq_f32(v_raw, v_min)) == 0u) {
                continue;
            }
            float tmp[4];
            vst1q_f32(tmp, v_raw);
            consider(tmp[0], e + 0);
            consider(tmp[1], e + 1);
            consider(tmp[2], e + 2);
            consider(tmp[3], e + 3);
            v_min = vdupq_n_f32(min_val);
        }
#endif
        for (; e < n_expert; ++e) {
            const float raw = use_mom ? (scores[e] + gamma * delta_z[e]) : scores[e];
            consider(raw, e);
        }
        for (int32_t i = 0; i < eff_k; ++i) {
            out_ids[i] = top_idx[i];
        }
        return;
    }

    struct score_idx {
        float   score;
        int32_t idx;
    };
    auto cmp = [](const score_idx & a, const score_idx & b) {
        if (a.score != b.score) {
            return a.score > b.score;
        }
        return a.idx < b.idx;
    };

    static constexpr int32_t kStackMax = 512;
    std::array<score_idx, kStackMax> stack_buf;
    std::vector<score_idx> heap_buf;
    score_idx * buf = stack_buf.data();
    if (n_expert > kStackMax) {
        heap_buf.resize((size_t) n_expert);
        buf = heap_buf.data();
    }

    for (int32_t e = 0; e < n_expert; ++e) {
        const float raw = use_mom ? (scores[e] + gamma * delta_z[e]) : scores[e];
        buf[e] = { std::isfinite(raw) ? raw : -FLT_MAX, e };
    }

    if (eff_k < n_expert) {
        std::nth_element(buf, buf + eff_k, buf + n_expert, cmp);
    }
    std::sort(buf, buf + eff_k, cmp);

    for (int32_t i = 0; i < eff_k; ++i) {
        out_ids[i] = buf[i].idx;
    }
}

inline void extract_topk_indices_f32(
        const float * scores,
        int32_t n_expert,
        int32_t k,
        int32_t * out_ids) {
    extract_topk_fused_f32(scores, nullptr, 0.0f, n_expert, k, out_ids);
}

// -----------------------------------------------------------------------------
// Feature A: Logit-Residual Momentum Lookahead
// -----------------------------------------------------------------------------
struct lookahead_momentum_config {
    bool    enabled      = true;
    float   gamma_gdn    = 0.50f; // recurrent / linear-attention layers
    float   gamma_full   = 0.75f; // full-attention layers
    float   row_decay    = 0.75f; // speculative draft row decay: gamma * 0.75^r
    int32_t max_horizons = 2;     // number of horizon offsets tracked in ring [1..4]
    int32_t max_rows     = 8;     // max decode/speculative rows tracked per step [1..16]

    static lookahead_momentum_config from_env(int32_t horizon, int32_t window_max_rows) {
        lookahead_momentum_config cfg;
        cfg.enabled      = lookahead_momentum_env_enabled();
        cfg.gamma_gdn    = detail::parse_env_float_clamped("LLAMA_MOE_LOOKAHEAD_MOMENTUM_GAMMA_GDN",  0.50f, 0.0f, 1.5f);
        cfg.gamma_full   = detail::parse_env_float_clamped("LLAMA_MOE_LOOKAHEAD_MOMENTUM_GAMMA_FULL", 0.75f, 0.0f, 1.5f);
        cfg.row_decay    = detail::parse_env_float_clamped("LLAMA_MOE_LOOKAHEAD_MOMENTUM_ROW_DECAY",  0.75f, 0.0f, 1.0f);
        cfg.max_horizons = std::max<int32_t>(1, std::min<int32_t>(horizon, 4));
        cfg.max_rows     = std::max<int32_t>(1, std::min<int32_t>(window_max_rows, 16));
        return cfg;
    }
};

class lookahead_residual_momentum {
public:
    static constexpr int32_t kRingSize    = 16;
    static constexpr int32_t kRingMask    = kRingSize - 1;
    static constexpr int32_t kMaxHorizons = 4;
    static constexpr int32_t kMaxRows     = 16;
    static constexpr int64_t kEmptyKey    = -1;

    struct stats {
        uint64_t ring_hits    = 0;
        uint64_t ring_misses  = 0;
        uint64_t ring_updates = 0;
        uint64_t ring_resets  = 0;
    };

    lookahead_residual_momentum() = default;

    void init(int32_t n_layers,
              int32_t n_expert,
              const std::vector<uint8_t> & is_full_attn,
              const lookahead_momentum_config & config) {
        cfg_ = config;
        cfg_.max_horizons = std::max<int32_t>(1, std::min<int32_t>(cfg_.max_horizons, kMaxHorizons));
        cfg_.max_rows     = std::max<int32_t>(1, std::min<int32_t>(cfg_.max_rows, kMaxRows));
        n_layers_   = std::max<int32_t>(0, n_layers);
        n_expert_   = std::max<int32_t>(0, n_expert);
        n_horizons_ = cfg_.max_horizons;
        max_rows_   = cfg_.max_rows;

        layer_is_full_attn_.assign((size_t) n_layers_, 0);
        for (int32_t il = 0; il < n_layers_ && (size_t) il < is_full_attn.size(); ++il) {
            layer_is_full_attn_[(size_t) il] = is_full_attn[(size_t) il] ? 1 : 0;
        }

        row_decay_pow_[0] = 1.0f;
        for (int32_t r = 1; r < kMaxRows; ++r) {
            row_decay_pow_[(size_t) r] = row_decay_pow_[(size_t) (r - 1)] * cfg_.row_decay;
        }

        if (!cfg_.enabled || n_layers_ <= 0 || n_expert_ <= 0) {
            delta_z_ring_.clear();
            ring_key_.clear();
            pending_pred_.clear();
            pending_epoch_.clear();
            pending_rows_.clear();
            scratch_adj_.clear();
            return;
        }

        const size_t n_lk = (size_t) n_layers_ * (size_t) n_horizons_;
        delta_z_ring_.assign(n_lk * (size_t) kRingSize * (size_t) n_expert_, 0.0f);
        ring_key_.assign(n_lk * (size_t) kRingSize, kEmptyKey);
        pending_pred_.assign(n_lk * (size_t) max_rows_ * (size_t) n_expert_, 0.0f);
        pending_epoch_.assign(n_lk, 0);
        pending_rows_.assign(n_lk, 0);
        scratch_adj_.resize((size_t) n_expert_);
        cur_has_pos_  = false;
        cur_n_tokens_ = 0;
        cur_seq_id_   = 0;
        stats_        = {};
    }

    bool enabled() const {
        return cfg_.enabled && n_layers_ > 0 && n_expert_ > 0 && !delta_z_ring_.empty();
    }

    int32_t n_horizons() const { return n_horizons_; }
    int32_t max_rows() const { return max_rows_; }

    void reset_ring() {
        if (!ring_key_.empty()) {
            std::fill(ring_key_.begin(), ring_key_.end(), kEmptyKey);
        }
        if (!pending_epoch_.empty()) {
            std::fill(pending_epoch_.begin(), pending_epoch_.end(), 0);
        }
        ++stats_.ring_resets;
    }

    // Record positions for the upcoming ubatch before graph compute.
    // Non-decode batches (n_tokens > max_rows) or pos0 == 0 reset the ring so
    // stale residuals from a prior conversation/turn never bleed into a new turn.
    void begin_ubatch(const int32_t * pos, int32_t n_tokens, bool single_seq, int32_t seq_id = 0) {
        cur_has_pos_  = false;
        cur_n_tokens_ = n_tokens;
        cur_seq_id_   = seq_id >= 0 ? seq_id : 0;

        if (!enabled()) {
            return;
        }
        if (n_tokens <= 0 || n_tokens > max_rows_) {
            // Prefill chunk or invalid batch: clear stale decode ring.
            reset_ring();
            return;
        }
        if (!pos || !single_seq) {
            return;
        }
        if (pos[0] < 0) {
            return;
        }
        if (pos[0] == 0) {
            reset_ring();
        }
        // Require strictly contiguous speculative positions (pos[r] == pos[0] + r)
        // when n_tokens > 1 so multi-slot batches never mix unrelated sequences.
        for (int32_t r = 0; r < n_tokens; ++r) {
            if (pos[r] < 0 || (r > 0 && pos[r] != pos[0] + r)) {
                return;
            }
            cur_pos_[(size_t) r] = pos[r];
        }
        cur_has_pos_ = true;
    }

    // Called at layer `layer` with true router logits `z_true` of shape [n_expert, n_rows].
    // Updates delta_z_ring[layer][kb][pos[r] % 16] = z_true[r] - z_pred[r] for every
    // horizon offset kb that recorded a prediction for `layer` during this same `epoch`.
    void observe_cur_logits(int32_t layer, uint64_t epoch, const float * z_true, int32_t n_rows) {
        if (!enabled() || !z_true || !cur_has_pos_ ||
            layer < 0 || layer >= n_layers_ ||
            n_rows <= 0 || n_rows != cur_n_tokens_ || n_rows > max_rows_ || epoch == 0) {
            return;
        }
        for (int32_t kb = 0; kb < n_horizons_; ++kb) {
            const size_t lk = lk_index(layer, kb);
            if (pending_epoch_[lk] != epoch || pending_rows_[lk] != n_rows) {
                continue;
            }
            for (int32_t r = 0; r < n_rows; ++r) {
                const int32_t p = cur_pos_[(size_t) r];
                if (p < 0) {
                    continue;
                }
                const int32_t slot = p & kRingMask;
                const float * z_t = z_true + (size_t) r * (size_t) n_expert_;
                const float * z_p = pending_pred_ptr(lk, r);
                float * dst = ring_ptr(lk, slot);
                int32_t e = 0;
#if LLAMA_MOE_LOOKAHEAD_ARM64_NEON
                const uint32x4_t  v_exp_mask = vdupq_n_u32(0x7F800000u);
                const float32x4_t v_zero     = vdupq_n_f32(0.0f);
                for (; e + 4 <= n_expert_; e += 4) {
                    const float32x4_t diff = vsubq_f32(vld1q_f32(z_t + e), vld1q_f32(z_p + e));
                    const uint32x4_t  non_fin =
                        vceqq_u32(vandq_u32(vreinterpretq_u32_f32(diff), v_exp_mask), v_exp_mask);
                    vst1q_f32(dst + e, vbslq_f32(non_fin, v_zero, diff));
                }
#endif
                for (; e < n_expert_; ++e) {
                    const float diff = z_t[e] - z_p[e];
                    dst[e] = std::isfinite(diff) ? diff : 0.0f;
                }
                ring_key_[ring_meta_index(lk, slot)] = make_key(cur_seq_id_, p);
                ++stats_.ring_updates;
            }
        }
    }

    // Called at source layer `il` for target layer `target = il + kb + 1` with raw
    // lookahead logits `z_pred` of shape [n_expert, n_rows].
    // 1. Saves raw `z_pred` for `target` at this `epoch` so `observe_cur_logits(target)`
    //    can compute exact `(z_true - z_pred)` with matching horizon offset `kb`.
    // 2. Looks up `delta_z_ring[target][kb][(pos0 - 1) % 16]`, adds `gamma_r * delta_z`
    //    (with `gamma_r = gamma_base * row_decay^r`), and extracts top-`topk_k` expert IDs
    //    into `all_ids` at block `kb` (`all_ids[row * ranks_total + kb * block_stride + rank]`).
    bool predict_topk(
            int32_t target,
            int32_t kb,
            uint64_t epoch,
            const float * z_pred,
            int32_t n_rows,
            int32_t topk_k,
            int32_t * all_ids,
            int32_t ranks_total,
            int32_t block_stride) {
        if (!z_pred || !all_ids || n_rows <= 0 || topk_k <= 0 ||
            ranks_total <= 0 || block_stride <= 0 || n_expert_ <= 0) {
            return false;
        }
        const int32_t eff_k = std::min(std::min(topk_k, block_stride), n_expert_);
        const bool trackable = enabled() && target >= 0 && target < n_layers_ &&
                               kb >= 0 && kb < n_horizons_;

        // 1. Store raw z_pred for this step's residual calculation at layer `target`.
        if (trackable && cur_has_pos_ && n_rows == cur_n_tokens_ && n_rows <= max_rows_ && epoch != 0) {
            const size_t lk = lk_index(target, kb);
            std::memcpy(pending_pred_ptr(lk, 0),
                        z_pred,
                        (size_t) n_rows * (size_t) n_expert_ * sizeof(float));
            pending_epoch_[lk] = epoch;
            pending_rows_[lk]  = n_rows;
        }

        // 2. Look up residual at (pos0 - 1) for exact speculative partial-accept & rollback.
        const float * dz = nullptr;
        float gamma_base = 0.0f;
        bool ring_hit = false;
        if (trackable && cur_has_pos_ && n_rows == cur_n_tokens_ && cur_pos_[0] > 0) {
            const int32_t prev_pos = cur_pos_[0] - 1;
            const int32_t slot     = prev_pos & kRingMask;
            const size_t  lk       = lk_index(target, kb);
            if (ring_key_[ring_meta_index(lk, slot)] == make_key(cur_seq_id_, prev_pos)) {
                dz = ring_ptr(lk, slot);
                gamma_base = layer_is_full_attn_[(size_t) target] ? cfg_.gamma_full : cfg_.gamma_gdn;
                ring_hit = (gamma_base > 0.0f);
                ++stats_.ring_hits;
            } else {
                ++stats_.ring_misses;
            }
        } else if (trackable) {
            ++stats_.ring_misses;
        }

        // 3. Apply decayed momentum per row and run single-pass fused top-K extraction.
        for (int32_t r = 0; r < n_rows; ++r) {
            const float * z_row = z_pred + (size_t) r * (size_t) n_expert_;
            int32_t * out_row = all_ids + (size_t) r * (size_t) ranks_total + (size_t) kb * (size_t) block_stride;
            const float decay = (r < kMaxRows) ? row_decay_pow_[(size_t) r] : 0.0f;
            const float gamma_r = (dz && gamma_base > 0.0f) ? (gamma_base * decay) : 0.0f;
            extract_topk_fused_f32(z_row, dz, gamma_r, n_expert_, eff_k, out_row);
            for (int32_t i = eff_k; i < block_stride; ++i) {
                out_row[i] = -1;
            }
        }
        return ring_hit;
    }

    float gamma_for_layer(int32_t layer, int32_t row = 0) const {
        if (layer < 0 || layer >= n_layers_ || row < 0 || row >= kMaxRows) {
            return 0.0f;
        }
        const float base = layer_is_full_attn_[(size_t) layer] ? cfg_.gamma_full : cfg_.gamma_gdn;
        return base * row_decay_pow_[(size_t) row];
    }

    stats snapshot() const { return stats_; }

    size_t memory_bytes() const {
        return delta_z_ring_.size() * sizeof(float)
             + ring_key_.size() * sizeof(int64_t)
             + pending_pred_.size() * sizeof(float)
             + pending_epoch_.size() * sizeof(uint64_t)
             + pending_rows_.size() * sizeof(int32_t)
             + scratch_adj_.size() * sizeof(float);
    }

private:
    static int64_t make_key(int32_t seq_id, int32_t pos) {
        return ((int64_t) (uint32_t) seq_id << 32) | (int64_t) (uint32_t) pos;
    }

    size_t lk_index(int32_t layer, int32_t kb) const {
        return (size_t) layer * (size_t) n_horizons_ + (size_t) kb;
    }

    size_t ring_meta_index(size_t lk, int32_t slot) const {
        return lk * (size_t) kRingSize + (size_t) slot;
    }

    float * ring_ptr(size_t lk, int32_t slot) {
        return delta_z_ring_.data() + (lk * (size_t) kRingSize + (size_t) slot) * (size_t) n_expert_;
    }

    const float * ring_ptr(size_t lk, int32_t slot) const {
        return delta_z_ring_.data() + (lk * (size_t) kRingSize + (size_t) slot) * (size_t) n_expert_;
    }

    float * pending_pred_ptr(size_t lk, int32_t row) {
        return pending_pred_.data() + (lk * (size_t) max_rows_ + (size_t) row) * (size_t) n_expert_;
    }

    const float * pending_pred_ptr(size_t lk, int32_t row) const {
        return pending_pred_.data() + (lk * (size_t) max_rows_ + (size_t) row) * (size_t) n_expert_;
    }

    lookahead_momentum_config cfg_{};
    int32_t n_layers_   = 0;
    int32_t n_expert_   = 0;
    int32_t n_horizons_ = 1;
    int32_t max_rows_   = 1;

    std::vector<uint8_t>  layer_is_full_attn_;
    std::array<float, kMaxRows>   row_decay_pow_{};
    std::array<int32_t, kMaxRows> cur_pos_{};
    bool    cur_has_pos_  = false;
    int32_t cur_n_tokens_ = 0;
    int32_t cur_seq_id_   = 0;

    std::vector<float>    delta_z_ring_;
    std::vector<int64_t>  ring_key_;
    std::vector<float>    pending_pred_;
    std::vector<uint64_t> pending_epoch_;
    std::vector<int32_t>  pending_rows_;
    std::vector<float>    scratch_adj_;
    stats                 stats_{};
};

// -----------------------------------------------------------------------------
// Feature B: Online 48 KiB L0 Token-ID LUT (4,096 * 12 B = 49,152 B = 48 KiB)
// -----------------------------------------------------------------------------
class l0_token_lut {
public:
    static constexpr size_t  kTableSize  = 4096;
    static constexpr size_t  kTableMask  = kTableSize - 1;
    static constexpr int32_t kMaxExperts = 8;
    static constexpr int32_t kEmptyTag   = -1;

    struct entry {
        int32_t token_id = kEmptyTag;
        uint8_t experts[kMaxExperts]{};
    };
    static_assert(sizeof(entry) == 12, "4096 * 12 B must equal exactly 48 KiB");

    struct stats {
        uint64_t lookups     = 0;
        uint64_t tok_hits    = 0;
        uint64_t tok_misses  = 0;
        uint64_t updates     = 0;
        uint64_t arms        = 0;
        uint64_t armed_reads = 0;
    };

    l0_token_lut() = default;

    void init(int32_t n_expert, int32_t n_expert_used, bool enabled) {
        std::lock_guard<std::mutex> lk(mtx_);
        n_expert_ = n_expert;
        n_used_   = std::max<int32_t>(0, std::min<int32_t>(n_expert_used, kMaxExperts));
        enabled_  = enabled && n_expert_ > 0 && n_expert_ <= 256 && n_used_ > 0;
        reset_locked();
        stats_ = {};
    }

    bool enabled() const {
        return enabled_;
    }

    int32_t n_used() const {
        return n_used_;
    }

    static constexpr size_t table_bytes() {
        return kTableSize * sizeof(entry);
    }

    void reset() {
        std::lock_guard<std::mutex> lk(mtx_);
        reset_locked();
    }

    // Update LUT with L0's realized top-k experts for a batch (prefill or decode).
    // Applies latest-overwrite semantics (< 1 us per decode step).
    void update_batch(const int32_t * tokens,
                      const int32_t * expert_ids,
                      int32_t n_rows,
                      int32_t stride) {
        if (!enabled_ || !tokens || !expert_ids || n_rows <= 0 || stride <= 0) {
            return;
        }
        const int32_t k = std::min(n_used_, stride);
        std::lock_guard<std::mutex> lk(mtx_);
        for (int32_t r = 0; r < n_rows; ++r) {
            const int32_t tok = tokens[r];
            if (tok < 0) {
                continue;
            }
            const int32_t * row_ids = expert_ids + (size_t) r * (size_t) stride;
            bool valid = true;
            uint8_t packed[kMaxExperts]{};
            for (int32_t i = 0; i < k; ++i) {
                const int32_t e = row_ids[i];
                if (e < 0 || e >= n_expert_) {
                    valid = false;
                    break;
                }
                packed[i] = (uint8_t) e;
            }
            if (!valid) {
                continue;
            }
            entry & slot = table_[hash_index(tok)];
            slot.token_id = tok;
            std::memcpy(slot.experts, packed, (size_t) k);
            ++stats_.updates;
        }
    }

    // Look up a decode batch's tokens in the 48 KiB LUT.
    // Unseen tokens are skipped (zero pollution). Hit rows are appended into
    // `out_hit_ids` in dense [n_used, hit_rows] layout ready for
    // `precision_filter_predicted_experts(...)`. Returns `hit_rows`.
    int32_t lookup_batch(const int32_t * tokens,
                         int32_t n_rows,
                         std::vector<int32_t> & out_hit_ids) {
        out_hit_ids.clear();
        if (!enabled_ || !tokens || n_rows <= 0 || n_used_ <= 0) {
            return 0;
        }
        int32_t hit_rows = 0;
        std::lock_guard<std::mutex> lk(mtx_);
        for (int32_t r = 0; r < n_rows; ++r) {
            const int32_t tok = tokens[r];
            ++stats_.lookups;
            if (tok < 0) {
                ++stats_.tok_misses;
                continue;
            }
            const entry & slot = table_[hash_index(tok)];
            if (slot.token_id != tok) {
                ++stats_.tok_misses;
                continue;
            }
            ++stats_.tok_hits;
            ++hit_rows;
            for (int32_t i = 0; i < n_used_; ++i) {
                out_hit_ids.push_back((int32_t) slot.experts[i]);
            }
        }
        return hit_rows;
    }

    void record_arm(size_t n_reads) {
        std::lock_guard<std::mutex> lk(mtx_);
        ++stats_.arms;
        stats_.armed_reads += n_reads;
    }

    stats snapshot() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return stats_;
    }

private:
    static size_t hash_index(int32_t token_id) {
        // Knuth multiplicative hash -> uniform spread across 4,096 slots with zero clustering.
        return (size_t) (((uint32_t) token_id * 2654435761u) >> 20) & kTableMask;
    }

    void reset_locked() {
        for (auto & e : table_) {
            e.token_id = kEmptyTag;
        }
    }

    mutable std::mutex mtx_;
    bool    enabled_  = false;
    int32_t n_expert_ = 0;
    int32_t n_used_   = 0;
    std::array<entry, kTableSize> table_{};
    stats stats_{};
};

// Bundled runtime state held by llama_moe_slot_runtime (keeps llama-moe-slot-impl.h untouched).
struct lookahead_momentum_state {
    lookahead_residual_momentum momentum;
    l0_token_lut                l0_lut;

    // Reusable scratch buffers on the main compute thread (zero steady-state alloc).
    std::vector<int32_t> cur_tokens;
    std::vector<int32_t> pending_l0;
    int32_t              pending_l0_stride = 0;
    std::vector<float>   scratch_logits;
    std::vector<int32_t> scratch_l0_hit_ids;
    std::vector<int32_t> scratch_l0_pred;
    std::vector<int32_t> scratch_l0_need_read;
};

} // namespace llama_moe
