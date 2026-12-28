#include "llama-moe-lookahead-momentum.h"
#include "llama-moe-prefetch-schedule.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

#define TEST_CHECK(cond)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__,   \
                         #cond);                                                      \
            std::abort();                                                             \
        }                                                                             \
    } while (0)

namespace {

std::vector<int32_t> reference_topk(const std::vector<float> & scores, int32_t k) {
    struct item {
        float s;
        int32_t i;
    };
    std::vector<item> v;
    v.reserve(scores.size());
    for (int32_t i = 0; i < (int32_t) scores.size(); ++i) {
        const float s = std::isfinite(scores[(size_t) i]) ? scores[(size_t) i] : -FLT_MAX;
        v.push_back({ s, i });
    }
    std::sort(v.begin(), v.end(), [](const item & a, const item & b) {
        return a.s != b.s ? a.s > b.s : a.i < b.i;
    });
    const int32_t eff_k = std::min<int32_t>(k, (int32_t) v.size());
    std::vector<int32_t> out((size_t) eff_k);
    for (int32_t i = 0; i < eff_k; ++i) {
        out[(size_t) i] = v[(size_t) i].i;
    }
    return out;
}

void test_topk_parity_and_edge_cases() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);

    // 1. Standard 256-expert random vectors, k=1,4,8,16
    for (int trial = 0; trial < 32; ++trial) {
        std::vector<float> scores(256);
        for (float & x : scores) {
            x = dist(rng);
        }
        // Inject ties and non-finite values on odd trials
        if (trial & 1) {
            scores[5]   = 9.5f;
            scores[17]  = 9.5f;
            scores[100] = 9.5f;
            scores[3]   = std::numeric_limits<float>::quiet_NaN();
            scores[99]  = std::numeric_limits<float>::infinity();
            scores[200] = -std::numeric_limits<float>::infinity();
        }
        for (int32_t k : { 1, 4, 6, 8, 16, 20 }) {
            std::vector<int32_t> got((size_t) k, -1);
            llama_moe::extract_topk_indices_f32(scores.data(), 256, k, got.data());
            const auto ref = reference_topk(scores, k);
            TEST_CHECK(got == ref);
        }
    }

    // 2. Heap fallback path (n_expert > 512)
    std::vector<float> big(600);
    for (int i = 0; i < 600; ++i) {
        big[(size_t) i] = dist(rng);
    }
    std::vector<int32_t> got_big(8, -1);
    llama_moe::extract_topk_indices_f32(big.data(), 600, 8, got_big.data());
    TEST_CHECK(got_big == reference_topk(big, 8));

    // 3. Non-multiple-of-4 n_expert (SIMD tail), fused delta_z, all-non-finite prefix, and -FLT_MAX ties
    {
        constexpr int32_t E = 259;
        std::vector<float> scores(E), dz(E);
        for (int32_t i = 0; i < E; ++i) {
            scores[(size_t) i] = dist(rng);
            dz[(size_t) i]     = dist(rng) * 0.25f;
        }
        // Prefix of non-finite values so initial seeded min_val == -FLT_MAX
        for (int32_t i = 0; i < 12; ++i) {
            scores[(size_t) i] = (i % 3 == 0) ? std::numeric_limits<float>::quiet_NaN()
                               : (i % 3 == 1) ? std::numeric_limits<float>::infinity()
                                              : -std::numeric_limits<float>::infinity();
        }
        // Tail elements (indices 256..258) contain top values and exact ties
        scores[256] = 25.0f; dz[256] = 0.0f;
        scores[257] = 25.0f; dz[257] = 0.0f;
        scores[258] = 30.0f; dz[258] = 0.0f;
        scores[128] = 25.0f; dz[128] = 0.0f;
        scores[64]  = -FLT_MAX; dz[64] = 0.0f;

        std::vector<float> fused(E);
        const float gamma = 0.75f;
        for (int32_t i = 0; i < E; ++i) {
            fused[(size_t) i] = scores[(size_t) i] + gamma * dz[(size_t) i];
        }
        for (int32_t k : { 1, 3, 4, 6, 8, 16 }) {
            std::vector<int32_t> got((size_t) k, -1);
            llama_moe::extract_topk_fused_f32(scores.data(), dz.data(), gamma, E, k, got.data());
            const auto ref = reference_topk(fused, k);
            TEST_CHECK(got == ref);
        }

        // All non-finite / -FLT_MAX vector must break ties deterministically by lowest index 0..k-1
        std::vector<float> all_bad(259, std::numeric_limits<float>::quiet_NaN());
        all_bad[10] = -std::numeric_limits<float>::infinity();
        all_bad[20] = -FLT_MAX;
        std::vector<int32_t> got_bad(8, -1);
        llama_moe::extract_topk_fused_f32(all_bad.data(), nullptr, 0.0f, 259, 8, got_bad.data());
        for (int32_t i = 0; i < 8; ++i) {
            TEST_CHECK(got_bad[(size_t) i] == i);
        }
    }
}

void test_momentum_linearity_and_gamma_tiers() {
    // Verify mathematical identity:
    //   (h_{L-1}(t) + gamma * (h_L(t-1) - h_{L-1}(t-1))) @ W == z_pred(t) + gamma * (z_true(t-1) - z_pred(t-1))
    constexpr int32_t D = 32;
    constexpr int32_t E = 256;
    constexpr int32_t K = 8;

    std::mt19937 rng(1337);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> W((size_t) E * D);
    for (float & w : W) w = nd(rng);

    auto matvec = [&](const std::vector<float> & h) {
        std::vector<float> z(E, 0.0f);
        for (int32_t e = 0; e < E; ++e) {
            float acc = 0.0f;
            for (int32_t d = 0; d < D; ++d) {
                acc += h[(size_t) d] * W[(size_t) e * D + (size_t) d];
            }
            z[(size_t) e] = acc;
        }
        return z;
    };

    std::vector<float> h_prev_lo(D), h_prev_hi(D), h_cur_lo(D);
    for (int32_t d = 0; d < D; ++d) {
        h_prev_lo[(size_t) d] = nd(rng);
        h_prev_hi[(size_t) d] = h_prev_lo[(size_t) d] + 0.8f * nd(rng);
        h_cur_lo[(size_t) d]  = nd(rng);
    }

    const auto z_pred_prev = matvec(h_prev_lo);
    const auto z_true_prev = matvec(h_prev_hi);
    const auto z_pred_cur  = matvec(h_cur_lo);

    // Layers 0..3: layer 1 = GDN (0.50), layer 2 = Full-Attn (0.75)
    std::vector<uint8_t> is_full = { 0, 0, 1, 0 };
    llama_moe::lookahead_momentum_config cfg;
    cfg.enabled      = true;
    cfg.gamma_gdn    = 0.50f;
    cfg.gamma_full   = 0.75f;
    cfg.row_decay    = 0.75f;
    cfg.max_horizons = 2;
    cfg.max_rows     = 8;

    llama_moe::lookahead_residual_momentum mom;
    mom.init(4, E, is_full, cfg);
    TEST_CHECK(mom.enabled());
    TEST_CHECK(std::fabs(mom.gamma_for_layer(1, 0) - 0.50f) < 1e-6f);
    TEST_CHECK(std::fabs(mom.gamma_for_layer(2, 0) - 0.75f) < 1e-6f);
    TEST_CHECK(std::fabs(mom.gamma_for_layer(2, 1) - 0.75f * 0.75f) < 1e-6f);
    TEST_CHECK(std::fabs(mom.gamma_for_layer(2, 2) - 0.75f * 0.75f * 0.75f) < 1e-6f);

    // Step 1: pos = 0 -> ring miss, raw z_pred_prev used, pending_pred recorded
    int32_t pos0 = 0;
    mom.begin_ubatch(&pos0, 1, /*single_seq=*/true, /*seq_id=*/0);
    std::vector<int32_t> out_ids(K, -1);
    const bool hit_pos0 = mom.predict_topk(1, 0, /*epoch=*/1, z_pred_prev.data(), 1, K, out_ids.data(), K, K);
    TEST_CHECK(!hit_pos0);
    TEST_CHECK(out_ids == reference_topk(z_pred_prev, K));
    const bool hit_pos0_l2 = mom.predict_topk(2, 0, /*epoch=*/1, z_pred_prev.data(), 1, K, out_ids.data(), K, K);
    TEST_CHECK(!hit_pos0_l2);

    // Observe true logits at layer 1 and layer 2 for pos=0
    mom.observe_cur_logits(1, /*epoch=*/1, z_true_prev.data(), 1);
    mom.observe_cur_logits(2, /*epoch=*/1, z_true_prev.data(), 1);

    // Step 2: pos = 1 -> hits delta_z[pos=0]
    int32_t pos1 = 1;
    mom.begin_ubatch(&pos1, 1, true, 0);

    // Check GDN layer 1 (gamma = 0.50)
    std::vector<float> h_adj_gdn(D);
    for (int32_t d = 0; d < D; ++d) {
        h_adj_gdn[(size_t) d] = h_cur_lo[(size_t) d] + 0.50f * (h_prev_hi[(size_t) d] - h_prev_lo[(size_t) d]);
    }
    const auto expected_gdn = reference_topk(matvec(h_adj_gdn), K);
    const bool hit_gdn = mom.predict_topk(1, 0, /*epoch=*/2, z_pred_cur.data(), 1, K, out_ids.data(), K, K);
    TEST_CHECK(hit_gdn);
    TEST_CHECK(out_ids == expected_gdn);

    // Check Full-Attn layer 2 (gamma = 0.75)
    std::vector<float> h_adj_full(D);
    for (int32_t d = 0; d < D; ++d) {
        h_adj_full[(size_t) d] = h_cur_lo[(size_t) d] + 0.75f * (h_prev_hi[(size_t) d] - h_prev_lo[(size_t) d]);
    }
    const auto expected_full = reference_topk(matvec(h_adj_full), K);
    const bool hit_full = mom.predict_topk(2, 0, /*epoch=*/2, z_pred_cur.data(), 1, K, out_ids.data(), K, K);
    TEST_CHECK(hit_full);
    TEST_CHECK(out_ids == expected_full);
}

void test_speculative_partial_accept_rollback_and_horizons() {
    constexpr int32_t E = 16;
    constexpr int32_t K = 4;

    std::vector<uint8_t> is_full = { 0, 0, 1, 0 };
    llama_moe::lookahead_momentum_config cfg;
    cfg.enabled      = true;
    cfg.gamma_gdn    = 0.50f;
    cfg.gamma_full   = 0.75f;
    cfg.row_decay    = 0.75f;
    cfg.max_horizons = 2;
    cfg.max_rows     = 6;

    llama_moe::lookahead_residual_momentum mom;
    mom.init(4, E, is_full, cfg);

    // Step 10: speculative batch of 6 rows at pos = [100, 101, 102, 103, 104, 105]
    // Give each position r a distinct signature residual on expert (r + 1) for kb=0
    // and expert (r + 8) for kb=1 so we can verify exact position & horizon lookup!
    std::array<int32_t, 6> pos_step1 = { 100, 101, 102, 103, 104, 105 };
    mom.begin_ubatch(pos_step1.data(), 6, true, 0);

    std::vector<float> z_zero(6 * E, 0.0f);
    std::vector<float> z_pred_kb0(6 * E, 0.0f);
    std::vector<float> z_pred_kb1(6 * E, 0.0f);
    std::vector<float> z_true_L2(6 * E, 0.0f);
    for (int r = 0; r < 6; ++r) {
        // True logits have +10 on expert (r+1) and +10 on expert (r+8)
        z_true_L2[(size_t) r * E + (size_t) (r + 1)] = 10.0f;
        z_true_L2[(size_t) r * E + (size_t) (r + 8)] = 10.0f;
        // kb=0 already predicted expert (r+8) perfectly -> residual is ONLY +10 on (r+1)
        z_pred_kb0[(size_t) r * E + (size_t) (r + 8)] = 10.0f;
        // kb=1 already predicted expert (r+1) perfectly -> residual is ONLY +10 on (r+8)
        z_pred_kb1[(size_t) r * E + (size_t) (r + 1)] = 10.0f;
    }

    std::vector<int32_t> ids_tmp(6 * 2 * K, -1);
    mom.predict_topk(2, /*kb=*/0, /*epoch=*/10, z_pred_kb0.data(), 6, K, ids_tmp.data(), 2 * K, K);
    mom.predict_topk(2, /*kb=*/1, /*epoch=*/10, z_pred_kb1.data(), 6, K, ids_tmp.data(), 2 * K, K);
    mom.observe_cur_logits(2, /*epoch=*/10, z_true_L2.data(), 6);

    // Step 11: speculative partial accept k_acc = 2 (accepted 100, 101; rejected 102..105!)
    // Next verify batch rewinds to pos = [102, 103, 104, 105, 106, 107].
    // Must look up pos0 - 1 = 101 (which was r = 1 in step 10 -> expert 2 for kb=0, expert 9 for kb=1)!
    std::array<int32_t, 6> pos_step2 = { 102, 103, 104, 105, 106, 107 };
    mom.begin_ubatch(pos_step2.data(), 6, true, 0);

    // Base logits give expert 0 score = 5.0 for all rows.
    // Layer 2 is Full-Attn (gamma_base = 0.75):
    //   r=0: gamma_0 * 10 = 7.50 > 5.0  -> residual expert (2 for kb=0, 9 for kb=1) beats expert 0!
    //   r=1: gamma_1 * 10 = 5.625 > 5.0 -> residual expert still beats expert 0!
    //   r=2: gamma_2 * 10 = 4.219 < 5.0 -> decay causes expert 0 to win at rank 0, residual expert at rank 1!
    std::vector<float> z_probe(6 * E, 0.0f);
    for (int r = 0; r < 6; ++r) {
        z_probe[(size_t) r * E + 0] = 5.0f;
    }
    std::vector<int32_t> ids_step2(6 * 2 * K, -1);
    const bool hit_kb0 = mom.predict_topk(2, /*kb=*/0, /*epoch=*/11, z_probe.data(), 6, K, ids_step2.data(), 2 * K, K);
    const bool hit_kb1 = mom.predict_topk(2, /*kb=*/1, /*epoch=*/11, z_probe.data(), 6, K, ids_step2.data(), 2 * K, K);
    TEST_CHECK(hit_kb0);
    TEST_CHECK(hit_kb1);

    // Verify kb=0 picked residual from pos=101 (expert 2) with exact row decay!
    TEST_CHECK(ids_step2[0 * (2 * K) + 0] == 2); // r=0: 7.50 > 5.0
    TEST_CHECK(ids_step2[0 * (2 * K) + 1] == 0);
    TEST_CHECK(ids_step2[1 * (2 * K) + 0] == 2); // r=1: 5.625 > 5.0
    TEST_CHECK(ids_step2[1 * (2 * K) + 1] == 0);
    TEST_CHECK(ids_step2[2 * (2 * K) + 0] == 0); // r=2: 5.0 > 4.219
    TEST_CHECK(ids_step2[2 * (2 * K) + 1] == 2);

    // Verify kb=1 picked independent 2-layer residual from pos=101 (expert 9)!
    TEST_CHECK(ids_step2[0 * (2 * K) + K + 0] == 9);
    TEST_CHECK(ids_step2[1 * (2 * K) + K + 0] == 9);
    TEST_CHECK(ids_step2[2 * (2 * K) + K + 0] == 0);
    TEST_CHECK(ids_step2[2 * (2 * K) + K + 1] == 9);

    // Verify multi-sequence isolation: seq_id=1 at same pos=102 must NOT read seq_id=0's residual!
    mom.begin_ubatch(pos_step2.data(), 6, true, /*seq_id=*/1);
    const bool hit_seq1 = mom.predict_topk(2, /*kb=*/0, /*epoch=*/12, z_probe.data(), 6, K, ids_step2.data(), 2 * K, K);
    TEST_CHECK(!hit_seq1);
    TEST_CHECK(ids_step2[0] == 0);

    // Verify non-contiguous multi-slot batch bypasses momentum safely
    std::array<int32_t, 2> pos_multi = { 102, 250 };
    mom.begin_ubatch(pos_multi.data(), 2, true, 0);
    const bool hit_multi = mom.predict_topk(2, /*kb=*/0, /*epoch=*/13, z_probe.data(), 2, K, ids_step2.data(), 2 * K, K);
    TEST_CHECK(!hit_multi);

    // Verify prefill (> max_rows) resets the ring cleanly
    mom.begin_ubatch(nullptr, 64, true, 0);
    int32_t pos_after_pf = 102;
    mom.begin_ubatch(&pos_after_pf, 1, true, 0);
    const bool hit_after_pf = mom.predict_topk(2, /*kb=*/0, /*epoch=*/14, z_probe.data(), 1, K, ids_step2.data(), 2 * K, K);
    TEST_CHECK(!hit_after_pf);
}

void test_l0_token_lut_basic_and_prefill_warmup() {
    static_assert(llama_moe::l0_token_lut::table_bytes() == 49152, "L0 LUT must be exactly 48 KiB");

    llama_moe::l0_token_lut lut;
    lut.init(/*n_expert=*/256, /*n_expert_used=*/8, /*enabled=*/true);
    TEST_CHECK(lut.enabled());
    TEST_CHECK(lut.n_used() == 8);

    // 1. Prefill warm-up of 64 tokens
    std::vector<int32_t> pf_tokens(64);
    std::vector<int32_t> pf_experts(64 * 8);
    for (int r = 0; r < 64; ++r) {
        pf_tokens[(size_t) r] = 1000 + r;
        for (int k = 0; k < 8; ++k) {
            pf_experts[(size_t) r * 8 + (size_t) k] = (r * 3 + k) % 256;
        }
    }
    lut.update_batch(pf_tokens.data(), pf_experts.data(), 64, 8);
    TEST_CHECK(lut.snapshot().updates == 64);

    // 2. Decode lookup with mixed seen + unseen tokens -> skip unseen (zero pollution!)
    std::array<int32_t, 4> dec_toks = { 1005, 99999, 1010, -1 };
    std::vector<int32_t> hit_ids;
    const int32_t hit_rows = lut.lookup_batch(dec_toks.data(), 4, hit_ids);
    TEST_CHECK(hit_rows == 2);
    TEST_CHECK(hit_ids.size() == 16);
    for (int k = 0; k < 8; ++k) {
        TEST_CHECK(hit_ids[(size_t) k] == (5 * 3 + k) % 256);
        TEST_CHECK(hit_ids[(size_t) (8 + k)] == (10 * 3 + k) % 256);
    }

    // 3. Latest-overwrite semantics
    std::array<int32_t, 1> ov_tok = { 1005 };
    std::array<int32_t, 8> ov_exp = { 200, 201, 202, 203, 204, 205, 206, 207 };
    lut.update_batch(ov_tok.data(), ov_exp.data(), 1, 8);
    const int32_t ov_hits = lut.lookup_batch(ov_tok.data(), 1, hit_ids);
    TEST_CHECK(ov_hits == 1);
    TEST_CHECK(hit_ids.size() == 8);
    for (int k = 0; k < 8; ++k) {
        TEST_CHECK(hit_ids[(size_t) k] == 200 + k);
    }

    // 4. Precision filter integration on multi-row speculative hits
    std::array<int32_t, 3> spec_toks = { 5001, 5002, 5003 };
    std::array<int32_t, 24> spec_exp = {
        10, 20, 30, 40, 50, 60, 70, 80,
        20, 10, 90, 91, 92, 93, 94, 95,
        10, 20, 96, 97, 98, 99, 100, 101,
    };
    lut.update_batch(spec_toks.data(), spec_exp.data(), 3, 8);
    const int32_t spec_hits = lut.lookup_batch(spec_toks.data(), 3, hit_ids);
    TEST_CHECK(spec_hits == 3);
    TEST_CHECK(hit_ids.size() == 24);
    std::vector<int32_t> filtered;
    llama_moe::precision_filter_predicted_experts(
        hit_ids.data(), spec_hits, 8, 0, 8, 8, 256, /*far_horizon=*/false, filtered,
        /*max_candidates=*/0, hit_ids.size());
    TEST_CHECK(filtered.size() >= 2);
    // Experts 10 and 20 have 3 votes at rank 0..1 -> must be top-2!
    TEST_CHECK((filtered[0] == 10 && filtered[1] == 20) || (filtered[0] == 20 && filtered[1] == 10));

    // 5. Out-of-range expert rejection & reset()
    std::array<int32_t, 1> bad_tok = { 7777 };
    std::array<int32_t, 8> bad_exp = { 1, 2, 3, 256, 5, 6, 7, 8 };
    lut.update_batch(bad_tok.data(), bad_exp.data(), 1, 8);
    const int32_t bad_hits = lut.lookup_batch(bad_tok.data(), 1, hit_ids);
    TEST_CHECK(bad_hits == 0);
    TEST_CHECK(hit_ids.empty());

    lut.reset();
    const int32_t reset_hits = lut.lookup_batch(ov_tok.data(), 1, hit_ids);
    TEST_CHECK(reset_hits == 0);
    TEST_CHECK(hit_ids.empty());

    // 6. Graceful disable when n_expert > 256
    llama_moe::l0_token_lut lut_big;
    lut_big.init(512, 8, true);
    TEST_CHECK(!lut_big.enabled());
}

void test_precision_filter_bounds_and_edge_cases() {
    std::vector<int32_t> out;

    // 1. Truncated multi-row buffer (exact repro shape: 16 ints / 64 B passed as rows=3, ranks=8)
    //    must fail closed with zero out-of-bounds read.
    std::vector<int32_t> two_rows = {
        10, 20, 30, 40, 50, 60, 70, 80,
        20, 10, 90, 91, 92, 93, 94, 95,
    };
    out = { 123 };
    llama_moe::precision_filter_predicted_experts(
        two_rows.data(), /*rows=*/3, /*ranks_total=*/8, /*kb=*/0, /*block_stride=*/8,
        /*active_width=*/8, /*n_expert=*/256, /*far_horizon=*/false, out,
        /*max_candidates=*/0, two_rows.size());
    TEST_CHECK(out.empty());

    // 2. Exact-fit 2-row buffer succeeds.
    llama_moe::precision_filter_predicted_experts(
        two_rows.data(), /*rows=*/2, /*ranks_total=*/8, /*kb=*/0, /*block_stride=*/8,
        /*active_width=*/8, /*n_expert=*/256, /*far_horizon=*/false, out,
        /*max_candidates=*/0, two_rows.size());
    TEST_CHECK(out.size() >= 2);
    TEST_CHECK((out[0] == 10 && out[1] == 20) || (out[0] == 20 && out[1] == 10));

    // 3. Single-row truncated buffer and multi-block kb=1 boundary (1 element short vs exact fit).
    std::vector<int32_t> short_row = { 1, 2, 3 };
    llama_moe::precision_filter_predicted_experts(
        short_row.data(), /*rows=*/1, /*ranks_total=*/8, /*kb=*/0, /*block_stride=*/8,
        /*active_width=*/8, /*n_expert=*/256, /*far_horizon=*/false, out,
        /*max_candidates=*/0, short_row.size());
    TEST_CHECK(out.empty());

    // Multi-block: rows=2, ranks_total=16, kb=1, block_stride=8, far_horizon=true -> scan_w=6.
    // Max accessed index = 1*16 + 8 + 5 = 29 -> needs 30 elements.
    std::vector<int32_t> two_blk(30, -1);
    two_blk[8 + 0]  = 42; two_blk[8 + 1]  = 7;
    two_blk[24 + 0] = 42; two_blk[24 + 1] = 7;
    llama_moe::precision_filter_predicted_experts(
        two_blk.data(), /*rows=*/2, /*ranks_total=*/16, /*kb=*/1, /*block_stride=*/8,
        /*active_width=*/8, /*n_expert=*/256, /*far_horizon=*/true, out,
        /*max_candidates=*/0, two_blk.size() - 1);
    TEST_CHECK(out.empty());

    llama_moe::precision_filter_predicted_experts(
        two_blk.data(), /*rows=*/2, /*ranks_total=*/16, /*kb=*/1, /*block_stride=*/8,
        /*active_width=*/8, /*n_expert=*/256, /*far_horizon=*/true, out,
        /*max_candidates=*/0, two_blk.size());
    TEST_CHECK(out.size() == 2);
    TEST_CHECK(out[0] == 42);
    TEST_CHECK(out[1] == 7);

    // 4. Invalid / edge arguments and heap-fallback path (n_expert > 512).
    llama_moe::precision_filter_predicted_experts(
        nullptr, 2, 8, 0, 8, 8, 256, false, out, 0, 16);
    TEST_CHECK(out.empty());
    llama_moe::precision_filter_predicted_experts(
        two_rows.data(), 2, 8, /*kb=*/1, 8, 8, 256, false, out, 0, two_rows.size());
    TEST_CHECK(out.empty());

    std::vector<int32_t> big_exp = {
        -1, 600, 550, 520, 700, 1, 2, 3,
        550, 600, 520, 999, 4, 5, 6, 7,
    };
    llama_moe::precision_filter_predicted_experts(
        big_exp.data(), 2, 8, 0, 8, 8, /*n_expert=*/600, false, out, 0, big_exp.size());
    TEST_CHECK(out.size() >= 2);
    TEST_CHECK(out[0] == 550);
    TEST_CHECK(out[1] == 520);
}

void test_l0_token_lut_thread_safety() {
    llama_moe::l0_token_lut lut;
    lut.init(256, 8, true);

    std::atomic<bool> stop{false};
    std::thread writer([&]() {
        std::array<int32_t, 4> toks = { 11, 22, 33, 44 };
        std::array<int32_t, 32> exps{};
        for (int iter = 0; iter < 5000; ++iter) {
            for (int r = 0; r < 4; ++r) {
                for (int k = 0; k < 8; ++k) {
                    exps[(size_t) r * 8 + (size_t) k] = (iter + r + k) & 255;
                }
            }
            lut.update_batch(toks.data(), exps.data(), 4, 8);
            if ((iter % 1000) == 999) {
                lut.reset();
            }
        }
        stop.store(true, std::memory_order_release);
    });

    std::thread reader([&]() {
        std::array<int32_t, 4> toks = { 11, 22, 999, 44 };
        std::vector<int32_t> hit_ids;
        while (!stop.load(std::memory_order_acquire)) {
            const int32_t h = lut.lookup_batch(toks.data(), 4, hit_ids);
            TEST_CHECK(h >= 0 && h <= 3);
            TEST_CHECK((int32_t) hit_ids.size() == h * 8);
            for (int32_t e : hit_ids) {
                TEST_CHECK(e >= 0 && e < 256);
            }
        }
    });

    writer.join();
    reader.join();
}

} // namespace

int main() {
    test_topk_parity_and_edge_cases();
    test_momentum_linearity_and_gamma_tiers();
    test_speculative_partial_accept_rollback_and_horizons();
    test_l0_token_lut_basic_and_prefill_warmup();
    test_precision_filter_bounds_and_edge_cases();
    test_l0_token_lut_thread_safety();
    std::printf("test-moe-lookahead-momentum: ALL PASS\n");
    return 0;
}
