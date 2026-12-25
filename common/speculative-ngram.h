#pragma once

#include "llama.h"
#include "common-runtime-config.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

// Zero-Cost Prompt N-gram Draft Pre-Matcher for Speculative Decoding.
//
// Pure header-only module with O(1) amortized incremental sliding-window suffix hashing
// (<20 us per decode step, bounded flat memory, zero heap allocation on the hot path).
//
// Role in the speculative pipeline:
//   - Runs BEFORE invoking the neural draft trunk (DFlash2 / DSpark).
//   - Matches the longest suffix of [prompt..., id_last] (length n in [n_min, n_max_gram])
//     against earlier occurrences in the sliding context window.
//   - On a high-confidence match (unique continuation or long disambiguated suffix >= n_ambig_min),
//     emits up to n_max continuation tokens directly and skips the neural draft step (dur(g) = 0 ms).
//   - On miss, ambiguity, or active rejection cooldown, returns false in a few microseconds so
//     the caller falls back seamlessly to the neural draft model.
//   - Anti-loop protection: 0-accept rejections trigger exponential step cooldown plus a bounded
//     rejected-(suffix, first_token) TTL ring so repeated mismatches cannot thrash or stall.
//
// Invariant:
//   - Only proposes candidate draft tokens <= caller n_max; target verification and greedy/stochastic
//     acceptance remain untouched, preserving 100% mathematically lossless output.

static constexpr int32_t COMMON_SPEC_NGRAM_MIN_WINDOW = 256;
static constexpr int32_t COMMON_SPEC_NGRAM_MAX_WINDOW = 65536;

struct common_speculative_ngram_config {
    bool    enabled            = false; // default OFF (enable via LLAMA_SPEC_NGRAM_PREMATCH=1)
    int32_t n_min              = 4;     // minimum suffix match length in tokens [2, 12]
    int32_t n_max_gram         = 8;     // maximum backward suffix extension [n_min, 16]
    int32_t n_ambig_min        = 6;     // minimum suffix length to accept when multiple continuations exist
    int32_t min_draft          = 2;     // minimum continuation tokens required to skip neural draft [1, 16]
    int32_t max_draft          = 0;     // optional ceiling <= caller n_max (0 = follow caller n_max)
    int32_t max_window         = 32768; // sliding window of indexed tokens (rounded to power of 2; 32768 = 256 KiB)
    int32_t max_chain_probe    = 16;    // bounded hash-chain walk per query (strict O(1) worst-case)
    int32_t cooldown_steps     = 2;     // initial skip steps after a 0-accept rejection
    int32_t max_cooldown_steps = 8;     // exponential backoff ceiling for consecutive rejections
    int32_t reject_ttl_steps   = 16;    // TTL in steps for rejected (suffix_hash, first_token) pairs
    bool    require_unique     = true;  // reject short (< n_ambig_min) ambiguous suffix matches

    // Long-context precision gating & io_adapt k=0 synergy:
    // At n_kv >= long_ctx_n_kv or when compute inflation is detected, false-positive drafts incur
    // expensive multi-row verify latency (t_verify(M) - t_verify(1)) and larger prompts produce
    // more accidental 4-gram collisions. Require longer suffix confirmation and verify-cost EV > 0.
    int32_t long_ctx_n_kv      = 2048;  // LLAMA_SPEC_NGRAM_LONG_CTX_KV (0 = disable long-ctx tightening)
    int32_t long_ctx_n_min     = 5;     // LLAMA_SPEC_NGRAM_LONG_CTX_MIN [2, 12]
    int32_t long_ctx_ambig_min = 7;     // LLAMA_SPEC_NGRAM_LONG_CTX_AMBIG_MIN [2, 16]
    int32_t inflated_max_draft = 4;     // LLAMA_SPEC_NGRAM_INFLATED_MAX_DRAFT (cap for borderline matches when inflated; 0 = uncapped)
    bool    fallback_on_k0     = true;  // LLAMA_SPEC_NGRAM_K0_FALLBACK (still try zero-cost N-gram when io_adapt plans k=0)

    // Live neural-drafter preemption gate:
    // When the neural drafter (DFlash2/DSpark) is active (k > 0) with high acceptance
    // (p_geo >= neural_hi_p_geo, e.g. code/math AL ~ 4.5-5.0), require stronger suffix
    // confirmation and verify that N-gram's expected throughput beats the neural drafter.
    // Disabled automatically whenever k == 0 or neural p_geo < neural_hi_p_geo.
    float   neural_hi_p_geo     = 0.72f; // LLAMA_SPEC_NGRAM_NEURAL_HI_PGEO (<= 0 disables gate)
    int32_t neural_hi_n_min     = 6;     // LLAMA_SPEC_NGRAM_NEURAL_HI_MIN [2, 12]
    int32_t neural_hi_ambig_min = 8;     // LLAMA_SPEC_NGRAM_NEURAL_HI_AMBIG_MIN [2, 16]

    int32_t effective_n_min() const {
        return std::clamp<int32_t>(n_min, 2, 12);
    }

    int32_t effective_n_max_gram() const {
        const int32_t lo = effective_n_min();
        return std::clamp<int32_t>(n_max_gram, lo, 16);
    }

    int32_t effective_n_ambig_min() const {
        const int32_t lo = effective_n_min();
        const int32_t hi = effective_n_max_gram();
        return std::clamp<int32_t>(n_ambig_min, lo, std::max(lo, hi));
    }

    int32_t effective_long_ctx_n_min() const {
        const int32_t lo = effective_n_min();
        const int32_t hi = effective_n_max_gram();
        return std::clamp<int32_t>(std::max(lo, long_ctx_n_min), lo, std::max(lo, hi));
    }

    int32_t effective_long_ctx_ambig_min() const {
        const int32_t lo = std::max(effective_n_ambig_min(), effective_long_ctx_n_min());
        const int32_t hi = effective_n_max_gram();
        return std::clamp<int32_t>(std::max(lo, long_ctx_ambig_min), lo, std::max(lo, hi));
    }

    int32_t effective_neural_hi_n_min() const {
        const int32_t lo = effective_n_min();
        const int32_t hi = effective_n_max_gram();
        return std::clamp<int32_t>(std::max(lo, neural_hi_n_min), lo, std::max(lo, hi));
    }

    int32_t effective_neural_hi_ambig_min() const {
        const int32_t lo = std::max(effective_n_ambig_min(), effective_neural_hi_n_min());
        const int32_t hi = effective_n_max_gram();
        return std::clamp<int32_t>(std::max(lo, neural_hi_ambig_min), lo, std::max(lo, hi));
    }

    int32_t effective_min_draft() const {
        return std::clamp<int32_t>(min_draft, 1, 16);
    }

    int32_t effective_max_draft(int32_t caller_n_max) const {
        if (caller_n_max <= 0) {
            return 0;
        }
        if (max_draft > 0) {
            return std::min<int32_t>(caller_n_max, max_draft);
        }
        return caller_n_max;
    }

    int32_t effective_window_pow2() const {
        const int32_t clamped = std::clamp<int32_t>(max_window, COMMON_SPEC_NGRAM_MIN_WINDOW, COMMON_SPEC_NGRAM_MAX_WINDOW);
        int32_t p = COMMON_SPEC_NGRAM_MIN_WINDOW;
        while (p < clamped && p < COMMON_SPEC_NGRAM_MAX_WINDOW) {
            p <<= 1;
        }
        return p;
    }

    int32_t effective_max_chain_probe() const {
        return std::clamp<int32_t>(max_chain_probe, 1, 64);
    }
};

// Overlay optional LLAMA_SPEC_NGRAM_PREMATCH* environment variables onto a base config.
template <typename Lookup>
inline common_speculative_ngram_config common_speculative_ngram_apply_lookup(
        common_speculative_ngram_config cfg, const Lookup & lookup) {
    if (const char * v = lookup("LLAMA_SPEC_NGRAM_PREMATCH"); v != nullptr && *v != '\0') {
        cfg.enabled = common_runtime_config::parse_bool_env(v, cfg.enabled);
    }
    int32_t iv = 0;
    if (common_runtime_config::parse_i32_env(lookup("LLAMA_SPEC_NGRAM_MIN"), iv) && iv >= 2 && iv <= 12) {
        cfg.n_min = iv;
    }
    if (common_runtime_config::parse_i32_env(lookup("LLAMA_SPEC_NGRAM_MAX_GRAM"), iv) && iv >= 2 && iv <= 16) {
        cfg.n_max_gram = iv;
    }
    if (common_runtime_config::parse_i32_env(lookup("LLAMA_SPEC_NGRAM_AMBIG_MIN"), iv) && iv >= 2 && iv <= 16) {
        cfg.n_ambig_min = iv;
    }
    if (common_runtime_config::parse_i32_env(lookup("LLAMA_SPEC_NGRAM_MIN_DRAFT"), iv) && iv >= 1 && iv <= 16) {
        cfg.min_draft = iv;
    }
    if (common_runtime_config::parse_i32_env(lookup("LLAMA_SPEC_NGRAM_MAX_DRAFT"), iv) && iv >= 0) {
        cfg.max_draft = iv;
    }
    if (common_runtime_config::parse_i32_env(lookup("LLAMA_SPEC_NGRAM_WINDOW"), iv) &&
        iv >= COMMON_SPEC_NGRAM_MIN_WINDOW && iv <= COMMON_SPEC_NGRAM_MAX_WINDOW) {
        cfg.max_window = iv;
    }
    if (common_runtime_config::parse_i32_env(lookup("LLAMA_SPEC_NGRAM_COOLDOWN"), iv) && iv >= 0 && iv <= 64) {
        cfg.cooldown_steps = iv;
    }
    if (common_runtime_config::parse_i32_env(lookup("LLAMA_SPEC_NGRAM_MAX_COOLDOWN"), iv) && iv >= 0 && iv <= 128) {
        cfg.max_cooldown_steps = iv;
    }
    if (const char * v = lookup("LLAMA_SPEC_NGRAM_UNIQUE"); v != nullptr && *v != '\0') {
        cfg.require_unique = common_runtime_config::parse_bool_env(v, cfg.require_unique);
    }
    if (common_runtime_config::parse_i32_env(lookup("LLAMA_SPEC_NGRAM_LONG_CTX_KV"), iv) && iv >= 0) {
        cfg.long_ctx_n_kv = iv;
    }
    if (common_runtime_config::parse_i32_env(lookup("LLAMA_SPEC_NGRAM_LONG_CTX_MIN"), iv) && iv >= 2 && iv <= 12) {
        cfg.long_ctx_n_min = iv;
    }
    if (common_runtime_config::parse_i32_env(lookup("LLAMA_SPEC_NGRAM_LONG_CTX_AMBIG_MIN"), iv) && iv >= 2 && iv <= 16) {
        cfg.long_ctx_ambig_min = iv;
    }
    if (common_runtime_config::parse_i32_env(lookup("LLAMA_SPEC_NGRAM_INFLATED_MAX_DRAFT"), iv) && iv >= 0 && iv <= 16) {
        cfg.inflated_max_draft = iv;
    }
    if (const char * v = lookup("LLAMA_SPEC_NGRAM_K0_FALLBACK"); v != nullptr && *v != '\0') {
        cfg.fallback_on_k0 = common_runtime_config::parse_bool_env(v, cfg.fallback_on_k0);
    }
    float fv = 0.0f;
    if (common_runtime_config::parse_f32_env(lookup("LLAMA_SPEC_NGRAM_NEURAL_HI_PGEO"), fv) &&
        fv >= 0.0f && fv <= 1.0f) {
        cfg.neural_hi_p_geo = fv;
    }
    if (common_runtime_config::parse_i32_env(lookup("LLAMA_SPEC_NGRAM_NEURAL_HI_MIN"), iv) && iv >= 2 && iv <= 12) {
        cfg.neural_hi_n_min = iv;
    }
    if (common_runtime_config::parse_i32_env(lookup("LLAMA_SPEC_NGRAM_NEURAL_HI_AMBIG_MIN"), iv) && iv >= 2 && iv <= 16) {
        cfg.neural_hi_ambig_min = iv;
    }
    return cfg;
}

inline common_speculative_ngram_config common_speculative_ngram_apply_env(
        common_speculative_ngram_config cfg) {
    return common_speculative_ngram_apply_lookup(cfg, common_runtime_config::raw_env);
}

struct common_speculative_ngram_context {
    int32_t n_kv                 = 0;     // current target KV context length in tokens (0 = short/unknown)
    bool    compute_inflated     = false; // true when io_adapt detects multi-row verify compute inflation
    bool    neural_bypassed_k0   = false; // true when io_adapt contracted neural draft to k=0
    float   verify_row_cost_frac = 0.0f;  // marginal verify cost per extra row relative to t_1
    float   neural_p_geo         = 0.0f;  // live neural drafter p_geo (0 = unknown / not yet warmed)
    float   neural_draft_frac    = 0.0f;  // live t_draft_ms / t_base_ms (0 = unknown)
    int32_t neural_k_cur         = 0;     // live neural drafter active k (>0 = active neural draft)
};

struct common_speculative_ngram_stats {
    uint64_t n_queries              = 0;
    uint64_t n_hits                 = 0;
    uint64_t n_misses               = 0;
    uint64_t n_k0_queries           = 0;
    uint64_t n_k0_hits              = 0;
    uint64_t n_cooldown_skips       = 0;
    uint64_t n_reject_sig_skips     = 0;
    uint64_t n_ambiguous_skips      = 0;
    uint64_t n_long_ctx_skips       = 0;
    uint64_t n_ev_skips             = 0;
    uint64_t n_neural_preempt_skips = 0;
    uint64_t n_draft_tokens         = 0;
    uint64_t n_accepted_tokens      = 0;
    uint64_t n_full_rejects         = 0;
    uint64_t n_rebuilds             = 0;
    uint64_t n_index_inserts        = 0;
    uint64_t n_chain_probes         = 0;
    uint64_t max_chain_probes       = 0;

    double hit_rate() const {
        return n_queries > 0 ? static_cast<double>(n_hits) / static_cast<double>(n_queries) : 0.0;
    }

    double accept_rate() const {
        return n_draft_tokens > 0 ? static_cast<double>(n_accepted_tokens) / static_cast<double>(n_draft_tokens) : 0.0;
    }

    void add_from(const common_speculative_ngram_stats & other) {
        n_queries              += other.n_queries;
        n_hits                 += other.n_hits;
        n_misses               += other.n_misses;
        n_k0_queries           += other.n_k0_queries;
        n_k0_hits              += other.n_k0_hits;
        n_cooldown_skips       += other.n_cooldown_skips;
        n_reject_sig_skips     += other.n_reject_sig_skips;
        n_ambiguous_skips      += other.n_ambiguous_skips;
        n_long_ctx_skips       += other.n_long_ctx_skips;
        n_ev_skips             += other.n_ev_skips;
        n_neural_preempt_skips += other.n_neural_preempt_skips;
        n_draft_tokens         += other.n_draft_tokens;
        n_accepted_tokens      += other.n_accepted_tokens;
        n_full_rejects         += other.n_full_rejects;
        n_rebuilds             += other.n_rebuilds;
        n_index_inserts        += other.n_index_inserts;
        n_chain_probes         += other.n_chain_probes;
        max_chain_probes        = std::max(max_chain_probes, other.max_chain_probes);
    }
};

struct common_speculative_ngram_state {
    static constexpr int32_t kRejectRingSize = 8;

    struct reject_entry {
        uint64_t    sig_hash  = 0;
        llama_token first_tok = LLAMA_TOKEN_NULL;
        uint64_t    expire_at = 0;
    };

    // Bounded flat hash-chain index (lazily allocated only when enabled; 0 bytes when disabled).
    std::vector<int32_t> head; // [win_size] most recent occurrence pos for hash bucket, -1 = empty
    std::vector<int32_t> prev; // [win_size] previous occurrence pos at (pos & win_mask), -1 = end

    int32_t win_size        = 0;
    int32_t win_mask        = 0;
    int32_t cached_n_min    = 0;
    int32_t indexed_pos_end = 0;

    // Lightweight O(1) prompt consistency check (detects new requests / rollbacks without scanning).
    size_t      last_prompt_len  = 0;
    llama_token check_tok_first  = LLAMA_TOKEN_NULL;
    llama_token check_tok_mid    = LLAMA_TOKEN_NULL;
    llama_token check_tok_last   = LLAMA_TOKEN_NULL;

    // Cooldown, online precision EWMA, and anti-loop state.
    uint64_t     step_counter        = 0;
    int32_t      cooldown_remaining  = 0;
    int32_t      consecutive_rejects = 0;
    float        acc_rate_ema        = 0.75f;
    float        p_geo_ema           = 0.75f;
    uint32_t     acc_ema_samples     = 0;
    bool         pending_verify      = false;
    int32_t      pending_draft_len   = 0;
    uint64_t     pending_sig_hash    = 0;
    llama_token  pending_first_tok   = LLAMA_TOKEN_NULL;
    reject_entry reject_ring[kRejectRingSize];
    int32_t      reject_ring_cursor  = 0;

    common_speculative_ngram_stats stats;

    static inline uint64_t mix_token(uint64_t h, llama_token tok) {
        uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(tok)) + 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        h ^= x;
        h *= 1099511628211ULL;
        return h;
    }

    static inline uint64_t hash_ngram(const llama_token * ptr, int32_t n) {
        uint64_t h = 14695981039346656037ULL;
        for (int32_t i = 0; i < n; ++i) {
            h = mix_token(h, ptr[i]);
        }
        return h ^ (h >> 33);
    }

    static inline uint64_t hash_suffix(const llama_token * prompt, size_t len, llama_token id_last, int32_t n) {
        uint64_t h = 14695981039346656037ULL;
        const size_t base = len - static_cast<size_t>(n - 1);
        for (int32_t i = 0; i < n - 1; ++i) {
            h = mix_token(h, prompt[base + static_cast<size_t>(i)]);
        }
        h = mix_token(h, id_last);
        return h ^ (h >> 33);
    }

    void clear_cooldown_and_pending() {
        cooldown_remaining  = 0;
        consecutive_rejects = 0;
        acc_rate_ema        = 0.75f;
        p_geo_ema           = 0.75f;
        acc_ema_samples     = 0;
        pending_verify      = false;
        pending_draft_len   = 0;
        pending_sig_hash    = 0;
        pending_first_tok   = LLAMA_TOKEN_NULL;
        reject_ring_cursor  = 0;
        for (int32_t i = 0; i < kRejectRingSize; ++i) {
            reject_ring[i] = reject_entry{};
        }
    }

    void ensure_tables(int32_t target_win) {
        if (win_size == target_win &&
            static_cast<int32_t>(head.size()) == target_win &&
            static_cast<int32_t>(prev.size()) == target_win) {
            return;
        }
        win_size = target_win;
        win_mask = target_win - 1;
        head.assign(static_cast<size_t>(target_win), -1);
        prev.assign(static_cast<size_t>(target_win), -1);
        indexed_pos_end = 0;
        last_prompt_len = 0;
    }

    void rebuild_index(const std::vector<llama_token> & prompt, int32_t n_min, int32_t target_win) {
        ensure_tables(target_win);
        std::fill(head.begin(), head.end(), -1);
        cached_n_min = n_min;
        stats.n_rebuilds++;

        const size_t len = prompt.size();
        const int32_t target_end = (len >= static_cast<size_t>(n_min))
            ? static_cast<int32_t>(len - static_cast<size_t>(n_min) + 1)
            : 0;
        const int32_t start_pos = std::max<int32_t>(0, target_end - win_size);

        for (int32_t pos = start_pos; pos < target_end; ++pos) {
            const uint64_t h = hash_ngram(prompt.data() + pos, n_min);
            const int32_t bucket = static_cast<int32_t>(h & static_cast<uint64_t>(win_mask));
            prev[pos & win_mask] = head[bucket];
            head[bucket] = pos;
        }
        if (target_end > start_pos) {
            stats.n_index_inserts += static_cast<uint64_t>(target_end - start_pos);
        }
        indexed_pos_end = target_end;
        update_prompt_checks(prompt);
    }

    void update_prompt_checks(const std::vector<llama_token> & prompt) {
        last_prompt_len = prompt.size();
        if (last_prompt_len > 0) {
            check_tok_first = prompt[0];
            check_tok_mid   = prompt[last_prompt_len / 2];
            check_tok_last  = prompt[last_prompt_len - 1];
        } else {
            check_tok_first = LLAMA_TOKEN_NULL;
            check_tok_mid   = LLAMA_TOKEN_NULL;
            check_tok_last  = LLAMA_TOKEN_NULL;
        }
    }

    void sync_index(const common_speculative_ngram_config & cfg, const std::vector<llama_token> & prompt) {
        const int32_t n_min = cfg.effective_n_min();
        const int32_t target_win = cfg.effective_window_pow2();
        const size_t len = prompt.size();

        const bool shape_changed = (win_size != target_win) || (cached_n_min != n_min) || head.empty();
        bool prefix_changed = (len < last_prompt_len);
        if (!prefix_changed && last_prompt_len > 0 && len >= last_prompt_len) {
            if (prompt[0] != check_tok_first ||
                prompt[last_prompt_len / 2] != check_tok_mid ||
                prompt[last_prompt_len - 1] != check_tok_last) {
                prefix_changed = true;
            }
        }

        const int32_t target_end = (len >= static_cast<size_t>(n_min))
            ? static_cast<int32_t>(len - static_cast<size_t>(n_min) + 1)
            : 0;

        if (shape_changed || prefix_changed || (target_end - indexed_pos_end) > win_size) {
            rebuild_index(prompt, n_min, target_win);
            return;
        }

        for (int32_t pos = indexed_pos_end; pos < target_end; ++pos) {
            const uint64_t h = hash_ngram(prompt.data() + pos, n_min);
            const int32_t bucket = static_cast<int32_t>(h & static_cast<uint64_t>(win_mask));
            prev[pos & win_mask] = head[bucket];
            head[bucket] = pos;
        }
        if (target_end > indexed_pos_end) {
            stats.n_index_inserts += static_cast<uint64_t>(target_end - indexed_pos_end);
        }
        indexed_pos_end = target_end;
        update_prompt_checks(prompt);
    }

    // Reset per-request state and pre-index the initial prompt once (O(min(L, win_size))).
    void reset(const common_speculative_ngram_config & cfg, const std::vector<llama_token> & prompt) {
        clear_cooldown_and_pending();
        if (!cfg.enabled) {
            return;
        }
        rebuild_index(prompt, cfg.effective_n_min(), cfg.effective_window_pow2());
    }

    void reset_all() {
        clear_cooldown_and_pending();
        step_counter    = 0;
        indexed_pos_end = 0;
        last_prompt_len = 0;
        check_tok_first = LLAMA_TOKEN_NULL;
        check_tok_mid   = LLAMA_TOKEN_NULL;
        check_tok_last  = LLAMA_TOKEN_NULL;
        if (!head.empty()) {
            std::fill(head.begin(), head.end(), -1);
        }
        stats = common_speculative_ngram_stats{};
    }

    bool is_rejected_signature(uint64_t sig_hash, llama_token first_tok) const {
        for (int32_t i = 0; i < kRejectRingSize; ++i) {
            const auto & e = reject_ring[i];
            if (e.expire_at > step_counter && e.sig_hash == sig_hash && e.first_tok == first_tok) {
                return true;
            }
        }
        return false;
    }

    // Attempt to generate a zero-cost draft from the prompt + generated history suffix.
    // Returns true and populates `out` (1..eff_max tokens) iff a high-confidence match fires.
    // Returns false and leaves `out` empty on miss / cooldown / ambiguity / EV-gate so caller falls back.
    bool try_draft(
            const common_speculative_ngram_config & cfg,
            const std::vector<llama_token> & prompt,
            llama_token id_last,
            int32_t caller_n_max,
            std::vector<llama_token> & out,
            const common_speculative_ngram_context & ctx) {
        out.clear();
        pending_verify    = false;
        pending_draft_len = 0;

        if (!cfg.enabled) {
            return false;
        }
        if (ctx.neural_bypassed_k0 && !cfg.fallback_on_k0) {
            return false;
        }

        const int32_t eff_max = cfg.effective_max_draft(caller_n_max);
        if (eff_max <= 0) {
            return false;
        }

        ++step_counter;
        stats.n_queries++;
        if (ctx.neural_bypassed_k0) {
            stats.n_k0_queries++;
        }

        // Keep incremental index synchronized even during cooldown (1..6 tokens = ~50 ns)
        // so the first post-cooldown step avoids catch-up latency.
        sync_index(cfg, prompt);

        if (cooldown_remaining > 0) {
            --cooldown_remaining;
            stats.n_cooldown_skips++;
            stats.n_misses++;
            return false;
        }

        const int32_t n_min           = cfg.effective_n_min();
        const int32_t n_max_gram      = cfg.effective_n_max_gram();
        const bool    long_ctx_active = (cfg.long_ctx_n_kv > 0 && ctx.n_kv >= cfg.long_ctx_n_kv) ||
                                        ctx.compute_inflated;
        const bool    neural_hot      = !ctx.neural_bypassed_k0 &&
                                        ctx.neural_k_cur > 0 &&
                                        cfg.neural_hi_p_geo > 0.0f &&
                                        std::isfinite(ctx.neural_p_geo) &&
                                        ctx.neural_p_geo >= cfg.neural_hi_p_geo;
        int32_t req_n_min       = long_ctx_active ? cfg.effective_long_ctx_n_min() : n_min;
        int32_t req_n_ambig_min = long_ctx_active ? cfg.effective_long_ctx_ambig_min() : cfg.effective_n_ambig_min();
        if (neural_hot) {
            req_n_min       = std::max<int32_t>(req_n_min, cfg.effective_neural_hi_n_min());
            req_n_ambig_min = std::max<int32_t>(req_n_ambig_min, cfg.effective_neural_hi_ambig_min());
        }
        const size_t  len             = prompt.size();

        if (len < static_cast<size_t>(req_n_min)) {
            stats.n_misses++;
            return false;
        }

        // Guard against stale ring entries: any pos >= win_start is guaranteed never overwritten
        // in prev[pos & win_mask] because max indexed pos < len <= win_start + win_size.
        const int32_t win_start = (len > static_cast<size_t>(win_size))
            ? static_cast<int32_t>(len - static_cast<size_t>(win_size))
            : 0;

        const uint64_t h_suffix = hash_suffix(prompt.data(), len, id_last, n_min);
        const int32_t  bucket   = static_cast<int32_t>(h_suffix & static_cast<uint64_t>(win_mask));

        int32_t     best_pos       = -1;
        int32_t     best_len       = 0;
        llama_token best_next      = LLAMA_TOKEN_NULL;
        bool        best_ambiguous = false;

        int32_t       p          = head[bucket];
        int32_t       probes     = 0;
        const int32_t max_probes = cfg.effective_max_chain_probe();
        const size_t  suffix_beg = len - static_cast<size_t>(n_min - 1);

        while (p >= win_start && probes < max_probes) {
            ++probes;
            // Require strictly earlier match with at least 1 real continuation token in prompt.
            if (p + n_min < static_cast<int32_t>(len)) {
                bool exact = (prompt[static_cast<size_t>(p + n_min - 1)] == id_last);
                if (exact) {
                    for (int32_t j = 0; j < n_min - 1; ++j) {
                        if (prompt[static_cast<size_t>(p + j)] != prompt[suffix_beg + static_cast<size_t>(j)]) {
                            exact = false;
                            break;
                        }
                    }
                }
                if (exact) {
                    int32_t mlen = n_min;
                    const int32_t max_ext = std::min<int32_t>(
                            n_max_gram,
                            std::min<int32_t>(p + n_min, static_cast<int32_t>(len) + 1));
                    while (mlen < max_ext) {
                        const int32_t hist_idx = p + n_min - 1 - mlen;
                        const int32_t curr_idx = static_cast<int32_t>(len) - mlen;
                        if (hist_idx < 0 || curr_idx < 0 ||
                            prompt[static_cast<size_t>(hist_idx)] != prompt[static_cast<size_t>(curr_idx)]) {
                            break;
                        }
                        ++mlen;
                    }
                    const llama_token cand_next = prompt[static_cast<size_t>(p + n_min)];
                    if (mlen > best_len) {
                        best_pos       = p;
                        best_len       = mlen;
                        best_next      = cand_next;
                        best_ambiguous = false;
                    } else if (mlen == best_len && cand_next != best_next) {
                        best_ambiguous = true;
                    }
                }
            }
            const int32_t next_p = prev[p & win_mask];
            if (next_p >= p) {
                break;
            }
            p = next_p;
        }

        stats.n_chain_probes += static_cast<uint64_t>(probes);
        if (static_cast<uint64_t>(probes) > stats.max_chain_probes) {
            stats.max_chain_probes = static_cast<uint64_t>(probes);
        }

        if (best_pos < 0) {
            stats.n_misses++;
            return false;
        }

        if (best_len < req_n_min) {
            if (neural_hot && (!long_ctx_active || best_len >= cfg.effective_long_ctx_n_min())) {
                stats.n_neural_preempt_skips++;
            } else {
                stats.n_long_ctx_skips++;
            }
            stats.n_misses++;
            return false;
        }

        if (cfg.require_unique && best_ambiguous && best_len < req_n_ambig_min) {
            stats.n_ambiguous_skips++;
            stats.n_misses++;
            return false;
        }

        int32_t k_cap = eff_max;
        const bool proven_high_acc = (acc_ema_samples >= 2u && p_geo_ema >= 0.70f);
        if (ctx.compute_inflated && best_len < req_n_ambig_min && !proven_high_acc && cfg.inflated_max_draft > 0) {
            k_cap = std::min<int32_t>(k_cap, cfg.inflated_max_draft);
        }

        const int32_t avail   = static_cast<int32_t>(len) - (best_pos + n_min);
        int32_t       k_emit  = std::min<int32_t>(k_cap, avail);
        const int32_t min_out = std::min<int32_t>(k_cap, cfg.effective_min_draft());
        if (k_emit < min_out) {
            stats.n_misses++;
            return false;
        }

        // Verify-cost expected-value optimization & live neural-drafter preemption gate:
        //   RelTPS_ng(k)     = (1 + sum_{j=1..k} p_est^j) / (1 + c_row * k)
        //   RelTPS_neural(kn)= (1 + sum_{j=1..kn} p_geo^j) / (1 + c_row * kn + d_frac)
        // Selects k* in [min_out, k_emit] maximizing RelTPS_ng(k).
        // - Under compute inflation: requires RelTPS_ng(k*) >= 1.02 (strictly beats nospec).
        // - Under high-AL neural drafter (neural_hot): requires RelTPS_ng(k*) > RelTPS_neural(kn)
        //   so noisy N-gram matches never preempt a high-acceptance DFlash2/DSpark drafter.
        const bool have_c_row = std::isfinite(ctx.verify_row_cost_frac) && ctx.verify_row_cost_frac > 0.0f;
        if ((long_ctx_active && have_c_row) || neural_hot) {
            const float c_row = have_c_row
                ? std::clamp<float>(ctx.verify_row_cost_frac, 0.0f, 0.65f)
                : 0.05f;
            const float p_len = (best_len >= req_n_ambig_min)
                ? (best_ambiguous ? 0.85f : 0.92f)
                : ((best_len >= req_n_min + 1) ? 0.80f : 0.70f);
            const bool strong_unique = (best_len >= req_n_ambig_min) && !best_ambiguous;
            // Under neural_hot (active high-AL neural drafter), apply Bayesian shrinkage to cold
            // unproven N-gram matches (samples == 0 -> emp_w = 0.50 toward conservative p_geo_ema=0.75,
            // so a cold 8-gram gets p_est = 0.835: beats p_geo <= 0.87 extract/QA, never gambles a
            // full verify step against a proven 0.90-0.96 code drafter; once empirically proven at
            // samples >= 2 with high p_geo_ema, empirical weight dominates at 0.75).
            const float emp_w = neural_hot
                ? std::min<float>(0.75f, 0.50f + 0.125f * static_cast<float>(acc_ema_samples))
                : (strong_unique
                    ? std::min<float>(0.35f, 0.15f * static_cast<float>(acc_ema_samples))
                    : std::min<float>(0.75f, 0.25f * static_cast<float>(acc_ema_samples)));
            const float p_est = std::clamp<float>((1.0f - emp_w) * p_len + emp_w * p_geo_ema, 0.05f, 0.98f);

            int32_t best_k       = min_out;
            float   best_rel_tps = -1.0f;
            float   surv         = 1.0f;
            float   eal          = 1.0f;
            for (int32_t k = 1; k <= k_emit; ++k) {
                surv *= p_est;
                eal  += surv;
                if (k < min_out) {
                    continue;
                }
                const float rel_tps = eal / (1.0f + c_row * static_cast<float>(k));
                if (best_rel_tps < 0.0f || rel_tps > best_rel_tps + 1e-6f) {
                    best_rel_tps = rel_tps;
                    best_k       = k;
                }
            }
            if (neural_hot) {
                const float p_geo  = std::clamp<float>(ctx.neural_p_geo, 0.05f, 0.98f);
                const float d_frac = (std::isfinite(ctx.neural_draft_frac) && ctx.neural_draft_frac > 0.0f)
                    ? std::clamp<float>(ctx.neural_draft_frac, 0.0f, 0.50f)
                    : 0.12f;
                const int32_t kn = std::clamp<int32_t>(ctx.neural_k_cur, 1, std::min<int32_t>(16, caller_n_max));
                float n_surv = 1.0f;
                float n_eal  = 1.0f;
                for (int32_t j = 1; j <= kn; ++j) {
                    n_surv *= p_geo;
                    n_eal  += n_surv;
                }
                const float neural_rel_tps = n_eal / (1.0f + c_row * static_cast<float>(kn) + d_frac);
                if (best_rel_tps <= neural_rel_tps) {
                    stats.n_neural_preempt_skips++;
                    stats.n_misses++;
                    return false;
                }
            }
            if (ctx.compute_inflated && best_rel_tps < 1.02f) {
                stats.n_ev_skips++;
                stats.n_misses++;
                return false;
            }
            k_emit = best_k;
        }

        if (is_rejected_signature(h_suffix, best_next)) {
            stats.n_reject_sig_skips++;
            stats.n_misses++;
            return false;
        }

        out.reserve(static_cast<size_t>(k_emit));
        for (int32_t i = 0; i < k_emit; ++i) {
            out.push_back(prompt[static_cast<size_t>(best_pos + n_min + i)]);
        }

        pending_verify    = true;
        pending_draft_len = k_emit;
        pending_sig_hash  = h_suffix;
        pending_first_tok = out[0];

        stats.n_hits++;
        if (ctx.neural_bypassed_k0) {
            stats.n_k0_hits++;
        }
        stats.n_draft_tokens += static_cast<uint64_t>(k_emit);
        return true;
    }

    // Backward-compatible overload (short-context / default context).
    bool try_draft(
            const common_speculative_ngram_config & cfg,
            const std::vector<llama_token> & prompt,
            llama_token id_last,
            int32_t caller_n_max,
            std::vector<llama_token> & out) {
        return try_draft(cfg, prompt, id_last, caller_n_max, out, common_speculative_ngram_context{});
    }

    // Update pending draft length after any caller-side truncation (e.g. context budget).
    void on_verified(int32_t n_verified) {
        if (!pending_verify) {
            return;
        }
        if (n_verified <= 0) {
            pending_verify    = false;
            pending_draft_len = 0;
            return;
        }
        pending_draft_len = std::min<int32_t>(pending_draft_len, n_verified);
    }

    // Feedback after target verification: updates online acceptance EWMA and applies
    // exponential cooldown + signature TTL on 0-accept.
    void on_accept(const common_speculative_ngram_config & cfg, int32_t n_accepted) {
        if (!pending_verify) {
            return;
        }
        const int32_t accepted = std::clamp<int32_t>(n_accepted, 0, pending_draft_len);
        stats.n_accepted_tokens += static_cast<uint64_t>(accepted);

        if (pending_draft_len > 0) {
            const float   step_acc   = static_cast<float>(accepted) / static_cast<float>(pending_draft_len);
            const int32_t trials     = std::min<int32_t>(accepted + 1, pending_draft_len);
            const float   step_p_geo = static_cast<float>(accepted) / static_cast<float>(trials);
            if (acc_ema_samples == 0) {
                acc_rate_ema = step_acc;
                p_geo_ema    = step_p_geo;
            } else {
                acc_rate_ema = 0.70f * acc_rate_ema + 0.30f * step_acc;
                p_geo_ema    = 0.70f * p_geo_ema    + 0.30f * step_p_geo;
            }
            ++acc_ema_samples;
        }

        if (accepted == 0 && pending_draft_len > 0) {
            stats.n_full_rejects++;
            ++consecutive_rejects;
            const int32_t base_cd = std::max<int32_t>(0, cfg.cooldown_steps);
            const int32_t max_cd  = std::max<int32_t>(base_cd, cfg.max_cooldown_steps);
            if (base_cd > 0) {
                const int32_t shift = std::min<int32_t>(consecutive_rejects - 1, 4);
                const int32_t cd    = base_cd << shift;
                cooldown_remaining  = std::min<int32_t>(max_cd, cd);
            }
            if (cfg.reject_ttl_steps > 0) {
                reject_ring[reject_ring_cursor] = reject_entry{
                    pending_sig_hash,
                    pending_first_tok,
                    step_counter + static_cast<uint64_t>(cfg.reject_ttl_steps),
                };
                reject_ring_cursor = (reject_ring_cursor + 1) % kRejectRingSize;
            }
        } else if (accepted > 0) {
            consecutive_rejects = 0;
        }

        pending_verify    = false;
        pending_draft_len = 0;
    }
};
