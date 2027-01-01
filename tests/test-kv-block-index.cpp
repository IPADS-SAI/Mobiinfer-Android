// Host ASan+UBSan unit, recall, rotated-domain invariance, rollback & microbench
// tests for the model-agnostic llama_kv_block_index (64-token blocks) and
// DFlashSpine Quest sparse modes (LLAMA_DSPINE_FALLBACK_MODE=4/5).
//
// Verifies:
//   1. Outward-rounded FP16 envelope soundness & Quest Upper-Bound Theorem across
//      both DTYPE_F16 and DTYPE_F32 (zero violations across random blocks/queries).
//   2. Needle-in-a-haystack recall (4096 tokens, 64-token blocks): proves Quest
//      (and Quest+Mean Hybrid) achieve 100% recall of a single hidden needle inside
//      a 64-token block where Block-Mean gets 0% recall due to sign cancellation.
//   3. Rotated-domain FWHT query alignment: exact match vs Sylvester Hadamard
//      matrix (ggml_gen_hadamard), inner-product invariance, Quest upper-bound
//      preservation, and 100% rotated-domain needle recall.
//   4. Incremental O(1) append_token + exact rollback/truncation (open tail block,
//      block boundary, mid-closed-block partial retention, truncate_to_pos, NaN guard).
//   5. Real llama_kv_cache + DFlashSpine integration (mode=4 ref-layer & mode=5
//      per-layer Quest):
//      - Unrotated KV single-needle recall (mode=4 wins where mode=2 fails)
//      - Per-layer specialization (mode=5 selects distinct layer needles)
//      - Hadamard-rotated Q8_0 KV (attn_rot_k_n=64) FWHT query alignment & recall
//      - edit_gen ring warm hit on tail rollback, partial-prefix retention on
//        mid-suffix truncation, full invalidation on seq_rm(-1,-1) & ring overflow.
//   6. 128K-context (2048 blocks, Qwen3.5/Qwen4 geometry) latency & RAM microbench.

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include "../src/llama-context.h"
#include "../src/llama-ext.h"
#include "../src/llama-kv-block-index.h"
#include "../src/llama-kv-cache.h"
#include "../src/llama-model-config.h"
#include "../src/llama-model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <string>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif
#include <utility>
#include <vector>

#define CHECK(cond)                                                                        \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond); \
            std::abort();                                                                  \
        }                                                                                  \
    } while (0)

namespace {

// ── Synthetic GGUF & Math Helpers ────────────────────────────────────────────

std::vector<float> make_rand(size_t n, uint32_t seed, float scale = 1.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (float & x : v) {
        x = dist(rng);
    }
    return v;
}

std::vector<float> build_sylvester_hadamard(int32_t n) {
    CHECK(n > 0 && (n & (n - 1)) == 0);
    std::vector<float> H((size_t) n * (size_t) n, 0.0f);
    H[0] = 1.0f / std::sqrt((float) n);
    for (int32_t s = 1; s < n; s <<= 1) {
        for (int32_t i = 0; i < s; ++i) {
            for (int32_t j = 0; j < s; ++j) {
                const float val = H[(size_t) i * (size_t) n + (size_t) j];
                H[(size_t) (i + s) * (size_t) n + (size_t) j]       =  val;
                H[(size_t) i       * (size_t) n + (size_t) (j + s)] =  val;
                H[(size_t) (i + s) * (size_t) n + (size_t) (j + s)] = -val;
            }
        }
    }
    return H;
}

std::vector<float> apply_dense_hadamard(const std::vector<float> & x, int32_t rot_n) {
    const int32_t n_dim = (int32_t) x.size();
    CHECK(rot_n > 0 && (n_dim % rot_n) == 0);
    const auto H = build_sylvester_hadamard(rot_n);
    std::vector<float> y((size_t) n_dim, 0.0f);
    for (int32_t base = 0; base < n_dim; base += rot_n) {
        for (int32_t r = 0; r < rot_n; ++r) {
            double acc = 0.0;
            for (int32_t c = 0; c < rot_n; ++c) {
                acc += (double) H[(size_t) r * (size_t) rot_n + (size_t) c] * (double) x[(size_t) (base + c)];
            }
            y[(size_t) (base + r)] = (float) acc;
        }
    }
    return y;
}

float dot_f32(const float * a, const float * b, int32_t n) {
    double s = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        s += (double) a[i] * (double) b[i];
    }
    return (float) s;
}

// ── Test 1: Outward-Rounded FP16 Soundness & Quest Upper-Bound Theorem ───────

void test_outward_fp16_envelope_soundness() {
    const float edge_vals[] = {
        0.0f, -0.0f, 1e-9f, -1e-9f, 5.96e-8f, -5.96e-8f, 1e-5f, -1e-5f,
        0.3333333f, -0.3333333f, 0.9999f, -0.9999f, 1.0001f, -1.0001f,
        3.14159265f, -3.14159265f, 123.4567f, -123.4567f, 65500.0f, -65500.0f,
        65504.0f, -65504.0f,
    };
    for (float x : edge_vals) {
        const float fl = ggml_fp16_to_fp32(llama_kv_block_index::fp32_to_fp16_floor(x));
        const float cl = ggml_fp16_to_fp32(llama_kv_block_index::fp32_to_fp16_ceil(x));
        CHECK(std::isfinite(fl) && std::isfinite(cl));
        CHECK(fl <= x);
        CHECK(cl >= x);
    }
    // Non-finite inputs clamp cleanly without producing NaN/Inf.
    CHECK(std::isfinite(ggml_fp16_to_fp32(llama_kv_block_index::fp32_to_fp16_floor(std::numeric_limits<float>::quiet_NaN()))));
    CHECK(std::isfinite(ggml_fp16_to_fp32(llama_kv_block_index::fp32_to_fp16_ceil(std::numeric_limits<float>::infinity()))));

    // Random values across wide dynamic range
    auto rvals = make_rand(4096, 101, 50.0f);
    for (float x : rvals) {
        const float fl = ggml_fp16_to_fp32(llama_kv_block_index::fp32_to_fp16_floor(x));
        const float cl = ggml_fp16_to_fp32(llama_kv_block_index::fp32_to_fp16_ceil(x));
        CHECK(fl <= x && cl >= x);
    }

    // Quest Upper-Bound Theorem verification across BOTH F16 and F32 storage:
    //   score_Quest(q, B) >= max_{t in B} <q, K_t>
    constexpr int32_t kBlkSize = 64;
    constexpr int32_t kNHeadKv = 2;
    constexpr int32_t kNHd     = 128;
    constexpr int32_t kNBlocks = 16;
    constexpr int32_t kNTokens = kNBlocks * kBlkSize;
    constexpr int32_t kKDim    = kNHeadKv * kNHd;

    const auto k_data = make_rand((size_t) kNTokens * (size_t) kKDim, 202, 1.5f);
    std::vector<int32_t> cells((size_t) kNTokens);
    for (int32_t i = 0; i < kNTokens; ++i) {
        cells[(size_t) i] = i;
    }

    for (auto dtype : { LLAMA_KV_BLOCK_DTYPE_F16, LLAMA_KV_BLOCK_DTYPE_F32 }) {
        llama_kv_block_index_config cfg;
        cfg.block_size = kBlkSize;
        cfg.n_head_kv  = kNHeadKv;
        cfg.n_hd       = kNHd;
        cfg.dtype      = dtype;
        cfg.score_mode = LLAMA_KV_BLOCK_SCORE_QUEST;

        llama_kv_block_index idx(cfg);
        CHECK(idx.append_tokens(cells.data(), k_data.data(), kNTokens) == kNTokens);
        CHECK(idx.n_full_blocks() == kNBlocks);
        CHECK(idx.open_tokens() == 0);

        for (int32_t qi = 0; qi < 32; ++qi) {
            const auto q = make_rand((size_t) kNHd, 300u + (uint32_t) qi, 1.2f);
            for (int32_t b = 0; b < kNBlocks; ++b) {
                for (int32_t kh = 0; kh < kNHeadKv; ++kh) {
                    const float ub = idx.score_block_head(b, kh, q.data(), LLAMA_KV_BLOCK_SCORE_QUEST);
                    float max_exact = -std::numeric_limits<float>::max();
                    for (int32_t t = 0; t < kBlkSize; ++t) {
                        const float * kt = k_data.data() + (size_t) (b * kBlkSize + t) * (size_t) kKDim + (size_t) kh * (size_t) kNHd;
                        const float d = dot_f32(q.data(), kt, kNHd);
                        if (d > max_exact) max_exact = d;
                    }
                    // Allow tiny float summation associativity tolerance (~1e-4 relative).
                    const float tol = 1e-4f * (1.0f + std::fabs(max_exact));
                    CHECK(ub + tol >= max_exact);
                }
            }
        }
    }

    std::printf("[PASS] test_outward_fp16_envelope_soundness\n");
}

// ── Test 2: Needle-in-a-Haystack Recall (Quest vs Block-Mean) ────────────────

void test_needle_in_haystack_recall() {
    constexpr int32_t kBlkSize  = 64;
    constexpr int32_t kNBlocks  = 64; // 4096 tokens
    constexpr int32_t kNTokens  = kNBlocks * kBlkSize;
    constexpr int32_t kNHeadKv  = 2;
    constexpr int32_t kNQHeads  = 8;  // GQA 4:1
    constexpr int32_t kNHd      = 128;
    constexpr int32_t kKDim     = kNHeadKv * kNHd;
    constexpr int32_t kSink     = 64;
    constexpr int32_t kLocal    = 64;
    constexpr int32_t kMid      = 128; // top-2 middle blocks out of 62
    constexpr int32_t kTrials   = 100;

    int32_t mean_hits   = 0;
    int32_t quest_hits  = 0;
    int32_t hybrid_hits = 0;

    std::mt19937 rng(20261228u);
    std::uniform_int_distribution<int32_t> blk_dist(1, kNBlocks - 2); // strictly inside middle region [1 .. 62]
    std::uniform_int_distribution<int32_t> pos_dist(0, kBlkSize - 1);
    std::normal_distribution<float>        ndist(0.0f, 1.0f);

    std::vector<int32_t> cells((size_t) kNTokens);
    for (int32_t i = 0; i < kNTokens; ++i) {
        cells[(size_t) i] = i;
    }

    for (int32_t trial = 0; trial < kTrials; ++trial) {
        // Construct unit-norm query across all GQA heads (with 1 retrieval KV head & 1 neutral KV head).
        std::vector<float> q((size_t) kNQHeads * (size_t) kNHd, 0.0f);
        std::vector<float> q_dir((size_t) kNHd);
        float qn = 0.0f;
        for (int32_t d = 0; d < kNHd; ++d) {
            q_dir[(size_t) d] = ndist(rng);
            qn += q_dir[(size_t) d] * q_dir[(size_t) d];
        }
        const float inv_qn = 1.0f / std::sqrt(qn + 1e-8f);
        for (int32_t d = 0; d < kNHd; ++d) {
            q_dir[(size_t) d] *= inv_qn;
        }
        // Heads 0..3 (KV head 0) are retrieval heads aligned with q_dir; heads 4..7 (KV head 1) are noisy.
        for (int32_t h = 0; h < kNQHeads; ++h) {
            float * qh = q.data() + (size_t) h * (size_t) kNHd;
            if (h < 4) {
                for (int32_t d = 0; d < kNHd; ++d) {
                    qh[d] = 8.0f * q_dir[(size_t) d];
                }
            } else {
                for (int32_t d = 0; d < kNHd; ++d) {
                    qh[d] = 0.25f * ndist(rng);
                }
            }
        }

        const int32_t needle_blk = blk_dist(rng);
        const int32_t needle_off = pos_dist(rng);

        // Build haystack:
        //   - Distractor blocks have small positive alignment (+0.35 * q_dir) + small noise -> positive mean!
        //   - Needle block has 1 strong needle token (+6.0 * q_dir) and 63 cancelling tokens (-6.0/63 * q_dir),
        //     so its block-mean is ~0.0 (strictly BELOW every distractor block's mean!).
        std::vector<float> k_all((size_t) kNTokens * (size_t) kKDim, 0.0f);
        for (int32_t b = 0; b < kNBlocks; ++b) {
            for (int32_t t = 0; t < kBlkSize; ++t) {
                float * kt = k_all.data() + (size_t) (b * kBlkSize + t) * (size_t) kKDim;
                if (b == needle_blk) {
                    const float coeff = (t == needle_off) ? 6.0f : (-6.0f / (float) (kBlkSize - 1));
                    for (int32_t d = 0; d < kNHd; ++d) {
                        kt[d] = coeff * q_dir[(size_t) d];
                    }
                } else {
                    for (int32_t d = 0; d < kNHd; ++d) {
                        kt[d] = 0.35f * q_dir[(size_t) d] + 0.05f * ndist(rng);
                    }
                }
                // KV head 1: uniform small noise
                for (int32_t d = 0; d < kNHd; ++d) {
                    kt[kNHd + d] = 0.05f * ndist(rng);
                }
            }
        }

        auto run_mode = [&](llama_kv_block_score_mode smode) -> bool {
            llama_kv_block_index_config cfg;
            cfg.block_size   = kBlkSize;
            cfg.n_head_kv    = kNHeadKv;
            cfg.n_hd         = kNHd;
            cfg.dtype        = LLAMA_KV_BLOCK_DTYPE_F16;
            cfg.score_mode   = smode;
            cfg.agg_mode     = LLAMA_KV_BLOCK_AGG_SOFTMAX;
            cfg.hybrid_alpha = 0.85f;

            llama_kv_block_index idx(cfg);
            CHECK(idx.append_tokens(cells.data(), k_all.data(), kNTokens) == kNTokens);

            std::vector<int32_t> out_slots;
            std::vector<int32_t> sel_blocks;
            CHECK(idx.select_top_blocks(q.data(), kNQHeads, 0, kSink, kLocal, kMid, out_slots, false, &sel_blocks));
            CHECK((int32_t) out_slots.size() == kSink + kMid + kLocal);
            // Verify strictly ascending slot order.
            for (size_t i = 1; i < out_slots.size(); ++i) {
                CHECK(out_slots[i] > out_slots[i - 1]);
            }
            return std::find(sel_blocks.begin(), sel_blocks.end(), needle_blk) != sel_blocks.end();
        };

        if (run_mode(LLAMA_KV_BLOCK_SCORE_MEAN))   mean_hits   += 1;
        if (run_mode(LLAMA_KV_BLOCK_SCORE_QUEST))  quest_hits  += 1;
        if (run_mode(LLAMA_KV_BLOCK_SCORE_HYBRID)) hybrid_hits += 1;
    }

    std::printf("[INFO] Needle-in-64-token-block Recall (4096 ctx, top-2/62 blocks, %d trials): "
                "Block-Mean=%d/%d (%.1f%%) | Quest-F16=%d/%d (%.1f%%) | Hybrid-F16=%d/%d (%.1f%%)\n",
                kTrials,
                mean_hits,   kTrials, 100.0 * (double) mean_hits   / (double) kTrials,
                quest_hits,  kTrials, 100.0 * (double) quest_hits  / (double) kTrials,
                hybrid_hits, kTrials, 100.0 * (double) hybrid_hits / (double) kTrials);

    CHECK(mean_hits == 0);
    CHECK(quest_hits == kTrials);
    CHECK(hybrid_hits == kTrials);
    std::printf("[PASS] test_needle_in_haystack_recall\n");
}

// ── Test 3: Rotated-Domain FWHT Invariance & Rotated Needle Recall ───────────

void test_fwht_rotated_domain_invariance() {
    // 1. Exact parity against Sylvester Hadamard matrix multiply + involution + inner product invariance.
    const std::pair<int32_t, int32_t> shapes[] = {
        { 64, 64 }, { 128, 64 }, { 128, 128 }, { 256, 64 }, { 256, 256 },
    };
    for (const auto & [n_hd, rot_n] : shapes) {
        CHECK(llama_kv_block_index::is_valid_rot_n(n_hd, rot_n));
        const auto q = make_rand((size_t) n_hd, (uint32_t) (700 + n_hd + rot_n), 1.0f);
        const auto k = make_rand((size_t) n_hd, (uint32_t) (900 + n_hd + rot_n), 1.0f);

        auto q_fwht = q;
        auto k_fwht = k;
        llama_kv_block_index::apply_fwht_inplace(q_fwht.data(), n_hd, rot_n);
        llama_kv_block_index::apply_fwht_inplace(k_fwht.data(), n_hd, rot_n);

        const auto q_ref = apply_dense_hadamard(q, rot_n);
        for (int32_t i = 0; i < n_hd; ++i) {
            CHECK(std::fabs(q_fwht[(size_t) i] - q_ref[(size_t) i]) < 1e-5f);
        }

        // Exact inner product invariance: <Hq, Hk> == <q, k>
        const float dot_orig = dot_f32(q.data(), k.data(), n_hd);
        const float dot_rot  = dot_f32(q_fwht.data(), k_fwht.data(), n_hd);
        CHECK(std::fabs(dot_orig - dot_rot) < 1e-4f * (1.0f + std::fabs(dot_orig)));

        // Involution: H(H(q)) == q
        auto q_roundtrip = q_fwht;
        llama_kv_block_index::apply_fwht_inplace(q_roundtrip.data(), n_hd, rot_n);
        for (int32_t i = 0; i < n_hd; ++i) {
            CHECK(std::fabs(q_roundtrip[(size_t) i] - q[(size_t) i]) < 1e-5f);
        }
    }

    // Invalid rot_n checks
    CHECK(!llama_kv_block_index::is_valid_rot_n(128, 0));
    CHECK(!llama_kv_block_index::is_valid_rot_n(128, 48));
    CHECK(!llama_kv_block_index::is_valid_rot_n(96, 64));

    // 2. Rotated-domain Quest upper-bound theorem & 100% needle recall
    //    Store H_64 * K in index (attn_rot_k_n = 64), query with UNROTATED q.
    constexpr int32_t kBlkSize = 64;
    constexpr int32_t kNBlocks = 32; // 2048 tokens
    constexpr int32_t kNTokens = kNBlocks * kBlkSize;
    constexpr int32_t kNHeadKv = 2;
    constexpr int32_t kNHd     = 128;
    constexpr int32_t kRotN    = 64;
    constexpr int32_t kKDim    = kNHeadKv * kNHd;

    llama_kv_block_index_config cfg;
    cfg.block_size   = kBlkSize;
    cfg.n_head_kv    = kNHeadKv;
    cfg.n_hd         = kNHd;
    cfg.attn_rot_k_n = kRotN;
    cfg.dtype        = LLAMA_KV_BLOCK_DTYPE_F16;
    cfg.score_mode   = LLAMA_KV_BLOCK_SCORE_QUEST;
    cfg.agg_mode     = LLAMA_KV_BLOCK_AGG_SOFTMAX;

    std::mt19937 rng(7777u);
    std::normal_distribution<float> ndist(0.0f, 1.0f);

    std::vector<float> q((size_t) kKDim, 0.0f);
    for (int32_t kh = 0; kh < kNHeadKv; ++kh) {
        float * qh = q.data() + (size_t) kh * (size_t) kNHd;
        // Highly sparse needle direction in standard basis (strong outlier on coord 0 & 7)
        // which Hadamard spreads across all 64 coordinates!
        qh[0] = 6.0f;
        qh[7] = -5.0f;
        qh[64] = 4.0f;
    }

    const int32_t needle_blk = 17;
    const int32_t needle_off = 41;
    std::vector<float> k_orig((size_t) kNTokens * (size_t) kKDim, 0.0f);
    std::vector<float> k_rot ((size_t) kNTokens * (size_t) kKDim, 0.0f);
    std::vector<int32_t> cells((size_t) kNTokens);

    for (int32_t b = 0; b < kNBlocks; ++b) {
        for (int32_t t = 0; t < kBlkSize; ++t) {
            const int32_t idx_t = b * kBlkSize + t;
            cells[(size_t) idx_t] = idx_t;
            float * ko = k_orig.data() + (size_t) idx_t * (size_t) kKDim;
            float * kr = k_rot.data()  + (size_t) idx_t * (size_t) kKDim;
            for (int32_t kh = 0; kh < kNHeadKv; ++kh) {
                const float * qh = q.data() + (size_t) kh * (size_t) kNHd;
                float * koh = ko + (size_t) kh * (size_t) kNHd;
                if (b == needle_blk) {
                    const float c = (t == needle_off) ? 1.5f : (-1.5f / (float) (kBlkSize - 1));
                    for (int32_t d = 0; d < kNHd; ++d) {
                        koh[d] = c * qh[d];
                    }
                } else {
                    for (int32_t d = 0; d < kNHd; ++d) {
                        koh[d] = 0.08f * qh[d] + 0.05f * ndist(rng);
                    }
                }
            }
            std::memcpy(kr, ko, (size_t) kKDim * sizeof(float));
            llama_kv_block_index::apply_fwht_inplace(kr, kKDim, kRotN);
        }
    }

    llama_kv_block_index idx(cfg);
    CHECK(idx.append_tokens(cells.data(), k_rot.data(), kNTokens) == kNTokens);

    // Verify rotated Quest upper-bound theorem: score_Quest(Hq, B_rot) >= max_{t in B} <q, K_orig_t>
    auto q_rot = q;
    llama_kv_block_index::apply_fwht_inplace(q_rot.data(), kKDim, kRotN);
    for (int32_t b = 0; b < kNBlocks; ++b) {
        for (int32_t kh = 0; kh < kNHeadKv; ++kh) {
            const float ub = idx.score_block_head(b, kh, q_rot.data() + (size_t) kh * (size_t) kNHd, LLAMA_KV_BLOCK_SCORE_QUEST);
            float max_orig = -std::numeric_limits<float>::max();
            for (int32_t t = 0; t < kBlkSize; ++t) {
                const float * kot = k_orig.data() + (size_t) (b * kBlkSize + t) * (size_t) kKDim + (size_t) kh * (size_t) kNHd;
                const float d = dot_f32(q.data() + (size_t) kh * (size_t) kNHd, kot, kNHd);
                if (d > max_orig) max_orig = d;
            }
            CHECK(ub + 1e-3f * (1.0f + std::fabs(max_orig)) >= max_orig);
        }
    }

    // Query with UNROTATED q (q_already_rotated = false) -> index auto-applies FWHT & recalls needle_blk!
    std::vector<int32_t> out_slots;
    std::vector<int32_t> sel_blocks;
    CHECK(idx.select_top_blocks(q.data(), kNHeadKv, 0, 64, 64, 64, out_slots, /*q_already_rotated=*/ false, &sel_blocks));
    CHECK(sel_blocks.size() == 1 && sel_blocks[0] == needle_blk);

    // Pre-rotated query (q_already_rotated = true) must produce the exact same selection!
    std::vector<int32_t> out_slots2;
    std::vector<int32_t> sel_blocks2;
    CHECK(idx.select_top_blocks(q_rot.data(), kNHeadKv, 0, 64, 64, 64, out_slots2, /*q_already_rotated=*/ true, &sel_blocks2));
    CHECK(out_slots2 == out_slots);
    CHECK(sel_blocks2 == sel_blocks);

    std::printf("[PASS] test_fwht_rotated_domain_invariance\n");
}

// ── Test 4: Incremental Append, Exact Rollback/Truncation & NaN Guard ────────

void test_incremental_append_and_exact_rollback() {
    constexpr int32_t kBlkSize = 64;
    constexpr int32_t kNHeadKv = 2;
    constexpr int32_t kNHd     = 32;
    constexpr int32_t kKDim    = kNHeadKv * kNHd;
    constexpr int32_t kNTotal  = 200; // 3 full blocks (192) + 8 open tail tokens

    llama_kv_block_index_config cfg;
    cfg.block_size = kBlkSize;
    cfg.n_head_kv  = kNHeadKv;
    cfg.n_hd       = kNHd;
    cfg.dtype      = LLAMA_KV_BLOCK_DTYPE_F32;
    cfg.score_mode = LLAMA_KV_BLOCK_SCORE_QUEST;

    auto k_all = make_rand((size_t) kNTotal * (size_t) kKDim, 404, 1.0f);
    // Inject extreme outliers in tail tokens [195..199] that should vanish cleanly after rollback to 195!
    for (int32_t t = 195; t < 200; ++t) {
        for (int32_t d = 0; d < kKDim; ++d) {
            k_all[(size_t) t * (size_t) kKDim + (size_t) d] = (t % 2 == 0) ? 500.0f : -500.0f;
        }
    }
    std::vector<int32_t>   cells((size_t) kNTotal);
    std::vector<llama_pos> pos((size_t) kNTotal);
    for (int32_t i = 0; i < kNTotal; ++i) {
        cells[(size_t) i] = 1000 + i; // non-zero physical cell base
        pos[(size_t) i]   = i;
    }

    llama_kv_block_index idx(cfg);
    for (int32_t i = 0; i < kNTotal; ++i) {
        CHECK(idx.append_token(cells[(size_t) i], k_all.data() + (size_t) i * (size_t) kKDim, pos[(size_t) i]));
    }
    CHECK(idx.n_tokens() == 200);
    CHECK(idx.n_full_blocks() == 3);
    CHECK(idx.open_tokens() == 8);
    CHECK(idx.n_blocks() == 4);

    // 1. Exact rollback inside the open tail block (200 -> 195): outliers must disappear completely!
    CHECK(idx.truncate(195) == 195);
    CHECK(idx.n_tokens() == 195);
    CHECK(idx.n_full_blocks() == 3);
    CHECK(idx.open_tokens() == 3);

    llama_kv_block_index ref195(cfg);
    CHECK(ref195.append_tokens(cells.data(), k_all.data(), 195, pos.data()) == 195);

    std::vector<float> mn_a, mx_a, me_a, mn_b, mx_b, me_b;
    for (int32_t b = 0; b < 4; ++b) {
        CHECK(idx.get_block_envelope_f32(b, mn_a, mx_a, me_a));
        CHECK(ref195.get_block_envelope_f32(b, mn_b, mx_b, me_b));
        for (int32_t d = 0; d < kKDim; ++d) {
            CHECK(std::fabs(mn_a[(size_t) d] - mn_b[(size_t) d]) < 1e-6f);
            CHECK(std::fabs(mx_a[(size_t) d] - mx_b[(size_t) d]) < 1e-6f);
            CHECK(std::fabs(me_a[(size_t) d] - me_b[(size_t) d]) < 1e-6f);
        }
    }

    // 2. Exact rollback to block boundary via truncate_to_pos(128)
    CHECK(idx.truncate_to_pos(128) == 128);
    CHECK(idx.n_tokens() == 128);
    CHECK(idx.n_full_blocks() == 2);
    CHECK(idx.open_tokens() == 0);
    CHECK(idx.n_blocks() == 2);

    // 3. Rollback strictly inside an already-closed block (128 -> 90):
    //    Retains intact block 0 (64 tokens), caller re-appends tokens [64..89].
    const int32_t retained = idx.truncate(90);
    CHECK(retained == 64);
    CHECK(idx.n_full_blocks() == 1);
    CHECK(idx.open_tokens() == 0);
    CHECK(idx.append_tokens(cells.data() + 64, k_all.data() + (size_t) 64 * (size_t) kKDim, 26, pos.data() + 64) == 26);
    CHECK(idx.n_tokens() == 90);

    llama_kv_block_index ref90(cfg);
    CHECK(ref90.append_tokens(cells.data(), k_all.data(), 90, pos.data()) == 90);
    for (int32_t b = 0; b < 2; ++b) {
        CHECK(idx.get_block_envelope_f32(b, mn_a, mx_a, me_a));
        CHECK(ref90.get_block_envelope_f32(b, mn_b, mx_b, me_b));
        for (int32_t d = 0; d < kKDim; ++d) {
            CHECK(std::fabs(mn_a[(size_t) d] - mn_b[(size_t) d]) < 1e-6f);
            CHECK(std::fabs(mx_a[(size_t) d] - mx_b[(size_t) d]) < 1e-6f);
            CHECK(std::fabs(me_a[(size_t) d] - me_b[(size_t) d]) < 1e-6f);
        }
    }

    // 4. NaN / Inf resilience
    std::vector<float> k_nan((size_t) kKDim, std::numeric_limits<float>::quiet_NaN());
    k_nan[0] = std::numeric_limits<float>::infinity();
    k_nan[1] = -std::numeric_limits<float>::infinity();
    CHECK(idx.append_token(9999, k_nan.data(), 90));
    std::vector<float> q_nan((size_t) kKDim, 1.0f);
    std::vector<float> scores;
    CHECK(idx.score_blocks(q_nan.data(), kNHeadKv, scores));
    for (float s : scores) {
        CHECK(std::isfinite(s));
    }

    std::printf("[PASS] test_incremental_append_and_exact_rollback\n");
}

// ── Test 5: Real llama_kv_cache + DFlashSpine mode=4 / mode=5 Integration ────

constexpr int32_t kNVocab   = 128;
constexpr int32_t kH        = 256;
constexpr int32_t kNHead    = 8;
constexpr int32_t kNHeadKv  = 2;
constexpr int32_t kNHd      = 32;
constexpr int32_t kNRot     = 32;
constexpr int32_t kNFf      = 64;
constexpr int32_t kTgtLayer = 6;
constexpr int32_t kDftLayer = 3;
constexpr float   kFreqBase = 5000000.0f;
constexpr float   kRmsEps   = 1e-6f;

std::string make_tmp_path(const std::string & tag) {
    const char * dir = std::getenv("TMPDIR");
    if (!dir || !*dir) {
        dir = "/tmp";
    }
#ifdef _WIN32
    const long pid = (long) _getpid();
#else
    const long pid = (long) getpid();
#endif
    return std::string(dir) + "/test_kv_block_index_" + std::to_string(pid) + "_" + tag + ".gguf";
}

std::vector<ggml_backend_dev_t> cpu_only_devs() {
    std::vector<ggml_backend_dev_t> devs;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            devs.push_back(dev);
            break;
        }
    }
    devs.push_back(nullptr);
    return devs;
}

struct gguf_builder {
    gguf_context * ctx  = nullptr;
    ggml_context * gctx = nullptr;
    std::vector<std::vector<uint8_t>> storage;

    gguf_builder() {
        ctx = gguf_init_empty();
        ggml_init_params p = { 64 * 1024 * 1024, nullptr, /*no_alloc=*/ true };
        gctx = ggml_init(p);
    }
    ~gguf_builder() {
        if (ctx)  gguf_free(ctx);
        if (gctx) ggml_free(gctx);
    }

    void add_f32_1d(const std::string & name, const std::vector<float> & vals) {
        ggml_tensor * t = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, (int64_t) vals.size());
        ggml_set_name(t, name.c_str());
        std::vector<uint8_t> buf(vals.size() * sizeof(float));
        std::memcpy(buf.data(), vals.data(), buf.size());
        storage.push_back(std::move(buf));
        t->data = storage.back().data();
        gguf_add_tensor(ctx, t);
    }

    void add_f32_2d(const std::string & name, int64_t ne0, int64_t ne1, const std::vector<float> & vals) {
        CHECK((int64_t) vals.size() == ne0 * ne1);
        ggml_tensor * t = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name.c_str());
        std::vector<uint8_t> buf(vals.size() * sizeof(float));
        std::memcpy(buf.data(), vals.data(), buf.size());
        storage.push_back(std::move(buf));
        t->data = storage.back().data();
        gguf_add_tensor(ctx, t);
    }

    void add_f32_3d(const std::string & name, int64_t ne0, int64_t ne1, int64_t ne2, const std::vector<float> & vals) {
        CHECK((int64_t) vals.size() == ne0 * ne1 * ne2);
        ggml_tensor * t = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, ne0, ne1, ne2);
        ggml_set_name(t, name.c_str());
        std::vector<uint8_t> buf(vals.size() * sizeof(float));
        std::memcpy(buf.data(), vals.data(), buf.size());
        storage.push_back(std::move(buf));
        t->data = storage.back().data();
        gguf_add_tensor(ctx, t);
    }

    void add_i32_1d(const std::string & name, const std::vector<int32_t> & vals) {
        ggml_tensor * t = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, (int64_t) vals.size());
        ggml_set_name(t, name.c_str());
        std::vector<uint8_t> buf(vals.size() * sizeof(int32_t));
        std::memcpy(buf.data(), vals.data(), buf.size());
        storage.push_back(std::move(buf));
        t->data = storage.back().data();
        gguf_add_tensor(ctx, t);
    }

    void add_quant_2d(const std::string & name, ggml_type qtype, int64_t ne0, int64_t ne1, const std::vector<float> & vals) {
        CHECK((int64_t) vals.size() == ne0 * ne1);
        if (qtype == GGML_TYPE_F32) {
            add_f32_2d(name, ne0, ne1, vals);
            return;
        }
        const auto * tc = ggml_get_type_traits_cpu(qtype);
        CHECK(tc != nullptr && tc->from_float != nullptr);
        ggml_tensor * t = ggml_new_tensor_2d(gctx, qtype, ne0, ne1);
        ggml_set_name(t, name.c_str());
        const size_t row_bytes = ggml_row_size(qtype, ne0);
        std::vector<uint8_t> buf(row_bytes * (size_t) ne1);
        for (int64_t r = 0; r < ne1; ++r) {
            tc->from_float(vals.data() + (size_t) r * (size_t) ne0, buf.data() + (size_t) r * row_bytes, ne0);
        }
        storage.push_back(std::move(buf));
        t->data = storage.back().data();
        gguf_add_tensor(ctx, t);
    }

    void add_vocab() {
        std::vector<std::string> toks(kNVocab);
        std::vector<const char *> ptrs(kNVocab);
        std::vector<float> scores(kNVocab, 0.0f);
        std::vector<int32_t> types(kNVocab, 1);
        for (int32_t i = 0; i < kNVocab; ++i) {
            toks[(size_t) i] = "t" + std::to_string(i);
            ptrs[(size_t) i] = toks[(size_t) i].c_str();
        }
        gguf_set_val_str(ctx, "tokenizer.ggml.model", "llama");
        gguf_set_arr_str(ctx, "tokenizer.ggml.tokens", ptrs.data(), kNVocab);
        gguf_set_arr_data(ctx, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), kNVocab);
        gguf_set_arr_data(ctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), kNVocab);
        gguf_set_val_u32(ctx, "tokenizer.ggml.bos_token_id", 1);
        gguf_set_val_u32(ctx, "tokenizer.ggml.eos_token_id", 2);
    }

    void write(const std::string & path) {
        CHECK(gguf_write_to_file(ctx, path.c_str(), false));
    }
};

void write_minicpm5_target_gguf(
        const std::string & path,
        ggml_type           wq_type,
        uint32_t            seed,
        int32_t             n_head = kNHead,
        int32_t             n_hd   = kNHd,
        int32_t             n_rot  = kNRot) {
    gguf_builder b;
    b.add_vocab();
    gguf_set_val_str(b.ctx, "general.architecture", "qwen3");
    gguf_set_val_str(b.ctx, "general.name", "synthetic-minicpm5-quest-test");
    gguf_set_val_u32(b.ctx, "qwen3.context_length", 1024);
    gguf_set_val_u32(b.ctx, "qwen3.embedding_length", kH);
    gguf_set_val_u32(b.ctx, "qwen3.block_count", kTgtLayer);
    gguf_set_val_u32(b.ctx, "qwen3.feed_forward_length", kNFf);
    gguf_set_val_u32(b.ctx, "qwen3.attention.head_count", (uint32_t) n_head);
    gguf_set_val_u32(b.ctx, "qwen3.attention.head_count_kv", kNHeadKv);
    gguf_set_val_u32(b.ctx, "qwen3.attention.key_length", (uint32_t) n_hd);
    gguf_set_val_u32(b.ctx, "qwen3.attention.value_length", (uint32_t) n_hd);
    gguf_set_val_u32(b.ctx, "qwen3.rope.dimension_count", (uint32_t) n_rot);
    gguf_set_val_f32(b.ctx, "qwen3.rope.freq_base", kFreqBase);
    gguf_set_val_f32(b.ctx, "qwen3.attention.layer_norm_rms_epsilon", kRmsEps);

    b.add_f32_2d("token_embd.weight", kH, kNVocab, make_rand((size_t) kH * kNVocab, seed + 1, 0.1f));
    b.add_f32_1d("output_norm.weight", std::vector<float>(kH, 1.0f));
    b.add_f32_2d("output.weight", kH, kNVocab, make_rand((size_t) kH * kNVocab, seed + 2, 0.08f));

    for (int32_t il = 0; il < kTgtLayer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const uint32_t ls   = seed + 100u * (uint32_t) (il + 1);
        std::vector<float> anorm(kH);
        for (int32_t i = 0; i < kH; ++i) anorm[(size_t) i] = 0.85f + 0.01f * (float) ((i + il) % 19);
        std::vector<float> qnorm((size_t) n_hd);
        for (int32_t i = 0; i < n_hd; ++i) qnorm[(size_t) i] = 0.90f + 0.01f * (float) ((i + il) % 11);

        b.add_f32_1d(p + "attn_norm.weight", anorm);
        b.add_f32_1d(p + "attn_q_norm.weight", qnorm);
        b.add_f32_1d(p + "attn_k_norm.weight", std::vector<float>((size_t) n_hd, 1.0f));
        b.add_quant_2d(p + "attn_q.weight", wq_type, kH, (int64_t) n_head * n_hd,
                       make_rand((size_t) kH * (size_t) n_head * (size_t) n_hd, ls + 1, 0.12f));
        b.add_f32_2d(p + "attn_k.weight", kH, (int64_t) kNHeadKv * n_hd,
                     make_rand((size_t) kH * kNHeadKv * (size_t) n_hd, ls + 2, 0.12f));
        b.add_f32_2d(p + "attn_v.weight", kH, (int64_t) kNHeadKv * n_hd,
                     make_rand((size_t) kH * kNHeadKv * (size_t) n_hd, ls + 3, 0.12f));
        b.add_f32_2d(p + "attn_output.weight", (int64_t) n_head * n_hd, kH,
                     make_rand((size_t) n_head * (size_t) n_hd * kH, ls + 4, 0.08f));
        b.add_f32_1d(p + "ffn_norm.weight", std::vector<float>(kH, 1.0f));
        b.add_f32_2d(p + "ffn_gate.weight", kH, kNFf, make_rand((size_t) kH * kNFf, ls + 5, 0.08f));
        b.add_f32_2d(p + "ffn_up.weight",   kH, kNFf, make_rand((size_t) kH * kNFf, ls + 6, 0.08f));
        b.add_f32_2d(p + "ffn_down.weight", kNFf, kH, make_rand((size_t) kNFf * kH, ls + 7, 0.08f));
    }
    b.write(path);
}

void write_0gdn_dspine_gguf(
        const std::string & path,
        int32_t             k_sel,
        int32_t             w_loc,
        uint32_t            seed,
        int32_t             n_head = kNHead,
        int32_t             n_hd   = kNHd,
        int32_t             n_rot  = kNRot) {
    constexpr int32_t B        = 4;
    constexpr int32_t n_sl     = 64;
    constexpr int32_t conv_d   = 2 * 2 * (kH / 16);
    constexpr int32_t aux_rank = 32;
    constexpr int32_t slot_rk  = 32;

    gguf_builder b;
    b.add_vocab();
    gguf_set_val_str(b.ctx, "general.architecture", "dspine");
    gguf_set_val_str(b.ctx, "general.name", "synthetic-0gdn-dspine-quest-test");
    gguf_set_val_u32(b.ctx, "dspine.context_length", 1024);
    gguf_set_val_u32(b.ctx, "dspine.embedding_length", kH);
    gguf_set_val_u32(b.ctx, "dspine.block_count", kDftLayer);
    gguf_set_val_u32(b.ctx, "dspine.feed_forward_length", kNFf);
    gguf_set_val_u32(b.ctx, "dspine.attention.head_count", (uint32_t) n_head);
    gguf_set_val_u32(b.ctx, "dspine.attention.head_count_kv", kNHeadKv);
    gguf_set_val_u32(b.ctx, "dspine.attention.key_length", (uint32_t) n_hd);
    gguf_set_val_u32(b.ctx, "dspine.attention.value_length", (uint32_t) n_hd);
    gguf_set_val_u32(b.ctx, "dspine.rope.dimension_count", (uint32_t) n_rot);
    gguf_set_val_f32(b.ctx, "dspine.rope.freq_base", kFreqBase);
    gguf_set_val_f32(b.ctx, "dspine.attention.layer_norm_rms_epsilon", kRmsEps);
    gguf_set_val_u32(b.ctx, "dspine.block_size", B + 1);
    gguf_set_val_u32(b.ctx, "dspine.conv_kernel_size", 2);
    gguf_set_val_u32(b.ctx, "dspine.conv_group_size", 16);
    gguf_set_val_u32(b.ctx, "dspine.bridge.hops", 0);
    gguf_set_val_u32(b.ctx, "dspine.tail.steps", 0);
    gguf_set_val_u32(b.ctx, "dspine.aux_fusion_rank", aux_rank);
    gguf_set_val_u32(b.ctx, "dspine.ctx_slot_rank", slot_rk);
    gguf_set_val_u32(b.ctx, "dspine.k_sel", (uint32_t) k_sel);
    gguf_set_val_u32(b.ctx, "dspine.w_loc", (uint32_t) w_loc);

    const int32_t tgt_lids[5]          = { 0, 1, 2, 3, 5 };
    const int32_t qsa_lids[kDftLayer]  = { 1, 3, 5 };
    const int32_t gdn_lids[kDftLayer]  = { -1, -1, -1 };
    const int32_t gdn_modes[kDftLayer] = { 0, 0, 0 };
    gguf_set_arr_data(b.ctx, "dspine.target_layers",     GGUF_TYPE_INT32, tgt_lids,  5);
    gguf_set_arr_data(b.ctx, "dspine.qsa_target_layers", GGUF_TYPE_INT32, qsa_lids,  kDftLayer);
    gguf_set_arr_data(b.ctx, "dspine.gdn_target_layers", GGUF_TYPE_INT32, gdn_lids,  kDftLayer);
    gguf_set_arr_data(b.ctx, "dspine.gdn_modes",         GGUF_TYPE_INT32, gdn_modes, kDftLayer);

    std::vector<int32_t> sl_ids(n_sl);
    for (int32_t i = 0; i < n_sl; ++i) sl_ids[(size_t) i] = i * 2;
    b.add_i32_1d("dspine_shortlist.ids", sl_ids);
    b.add_f32_2d("output.weight", kH, n_sl, make_rand((size_t) kH * n_sl, seed + 10, 0.08f));

    b.add_f32_2d("aux_fusion_norm.weight",   kH, 5,                     std::vector<float>(5 * kH, 1.0f));
    b.add_f32_2d("aux_fusion_down.weight",   5 * kH, aux_rank,          make_rand(5u * kH * aux_rank, seed + 11, 0.04f));
    b.add_f32_2d("aux_fusion_up.weight",     aux_rank, kH,              make_rand((size_t) aux_rank * kH, seed + 12, 0.04f));
    b.add_f32_1d("mtp_slot0_enorm.weight",                              std::vector<float>(kH, 1.0f));
    b.add_f32_1d("mtp_slot0_hnorm.weight",                              std::vector<float>(kH, 1.0f));
    b.add_f32_2d("mtp_slot0_eh_proj.weight", 2 * kH, kH,                make_rand(2u * kH * kH, seed + 13, 0.04f));
    b.add_f32_1d("mtp_slot0_gate",                                      std::vector<float>(kH, 0.5f));
    b.add_f32_1d("slot_init_enorm.weight",                              std::vector<float>(kH, 1.0f));
    b.add_f32_1d("slot_init_hnorm.weight",                              std::vector<float>(kH, 1.0f));
    b.add_f32_2d("slot_init_down.weight",    2 * kH, (B - 1) * slot_rk, make_rand(2u * kH * (B - 1) * slot_rk, seed + 14, 0.04f));
    b.add_f32_3d("slot_init_up.weight",      slot_rk, kH, B - 1,        make_rand((size_t) slot_rk * kH * (B - 1), seed + 15, 0.04f));
    b.add_f32_2d("slot_init_embed",          kH, B - 1,                 make_rand((size_t) kH * (B - 1), seed + 16, 0.08f));
    b.add_f32_2d("fc.weight",                6 * kH, kH,                make_rand(6u * kH * kH, seed + 17, 0.04f));
    b.add_f32_1d("enc.output_norm.weight",                              std::vector<float>(kH, 1.0f));
    b.add_f32_2d("layer_fusion_weights",     6, kDftLayer,              make_rand(6u * kDftLayer, seed + 18, 0.2f));
    b.add_f32_1d("output_norm.weight",                                  std::vector<float>(kH, 1.0f));

    for (int32_t i = 0; i < kDftLayer; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        const uint32_t ls   = seed + 200u + (uint32_t) i * 20u;
        b.add_f32_1d(p + "attn_norm.weight", std::vector<float>(kH, 1.0f));
        b.add_f32_1d(p + "ffn_norm.weight",  std::vector<float>(kH, 1.0f));
        b.add_f32_2d(p + "ctx_inject_proj.weight", kH, kH,      make_rand((size_t) kH * kH, ls + 0, 0.04f));
        b.add_f32_1d(p + "ctx_inject_gate",                     std::vector<float>(kH, 0.2f));
        b.add_f32_3d(p + "attn_conv_base",         kH, 2, 2,    make_rand(4u * kH, ls + 1, 0.3f));
        b.add_f32_2d(p + "attn_conv_proj.weight",  kH, conv_d,  make_rand((size_t) kH * conv_d, ls + 2, 0.04f));
        b.add_f32_3d(p + "ffn_conv_base",          kH, 2, 2,    make_rand(4u * kH, ls + 3, 0.3f));
        b.add_f32_2d(p + "ffn_conv_proj.weight",   kH, conv_d,  make_rand((size_t) kH * conv_d, ls + 4, 0.04f));

        b.add_f32_2d(p + "attn_q.weight",          kH, (int64_t) n_head * n_hd * 2, make_rand((size_t) kH * (size_t) n_head * (size_t) n_hd * 2, ls + 5, 0.03f));
        b.add_f32_2d(p + "attn_k.weight",          kH, (int64_t) kNHeadKv * n_hd,   make_rand((size_t) kH * kNHeadKv * (size_t) n_hd, ls + 6, 0.03f));
        b.add_f32_2d(p + "attn_v.weight",          kH, (int64_t) kNHeadKv * n_hd,   make_rand((size_t) kH * kNHeadKv * (size_t) n_hd, ls + 7, 0.03f));
        b.add_f32_2d(p + "attn_output.weight",     (int64_t) n_head * n_hd, kH,     make_rand((size_t) n_head * (size_t) n_hd * kH, ls + 8, 0.03f));
        b.add_f32_1d(p + "attn_q_norm.weight",     std::vector<float>((size_t) n_hd, 1.0f));
        b.add_f32_1d(p + "attn_k_norm.weight",     std::vector<float>((size_t) n_hd, 1.0f));
        b.add_f32_1d(p + "attn_sinks.weight",      std::vector<float>((size_t) n_head, -1.0f));
        b.add_f32_2d(p + "qsa_q_scale",            n_hd, n_head, std::vector<float>((size_t) n_hd * (size_t) n_head, 1.0f));
        b.add_f32_2d(p + "qsa_oadapt_down.weight", kH, 256, make_rand((size_t) kH * 256, ls + 9, 0.03f));
        b.add_f32_2d(p + "qsa_oadapt_up.weight",   256, kH, make_rand(256u * kH, ls + 10, 0.03f));

        b.add_f32_2d(p + "ffn_gate.weight",        kH, kNFf, make_rand((size_t) kH * kNFf, ls + 11, 0.04f));
        b.add_f32_2d(p + "ffn_up.weight",          kH, kNFf, make_rand((size_t) kH * kNFf, ls + 12, 0.04f));
        b.add_f32_2d(p + "ffn_down.weight",        kNFf, kH, make_rand((size_t) kNFf * kH, ls + 13, 0.04f));
    }
    b.write(path);
}

void decode_tokens(llama_context * ctx, int32_t pos0, int32_t n_tok) {
    int32_t done = 0;
    while (done < n_tok) {
        const int32_t chunk = std::min<int32_t>(32, n_tok - done);
        llama_batch batch = llama_batch_init(chunk, 0, 1);
        batch.n_tokens = chunk;
        for (int32_t i = 0; i < chunk; ++i) {
            batch.token[i]     = (llama_token) ((pos0 + done + i) % (kNVocab - 4) + 3);
            batch.pos[i]       = pos0 + done + i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = (done + i + 1 == n_tok) ? 1 : 0;
        }
        CHECK(llama_decode(ctx, batch) == 0);
        llama_batch_free(batch);
        done += chunk;
    }
}

std::vector<float> dequant_tensor_f32(const ggml_tensor * t) {
    CHECK(t != nullptr);
    const int64_t ne0 = t->ne[0];
    const int64_t ne1 = std::max<int64_t>(1, t->ne[1]);
    std::vector<float> out((size_t) (ne0 * ne1));
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out.data(), 0, out.size() * sizeof(float));
        return out;
    }
    const auto * traits = ggml_get_type_traits(t->type);
    CHECK(traits != nullptr && traits->to_float != nullptr);
    const size_t rb = ggml_row_size(t->type, ne0);
    std::vector<uint8_t> raw(rb * (size_t) ne1);
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    for (int64_t r = 0; r < ne1; ++r) {
        traits->to_float(raw.data() + (size_t) r * rb, out.data() + (size_t) r * (size_t) ne0, ne0);
    }
    return out;
}

std::vector<float> reference_target_q(
        const llama_model * model_tgt,
        int32_t             tgt_lid,
        const float       * x_in,
        int32_t             anc_pos,
        int32_t             rot_k_n = 0) {
    const auto & tl     = model_tgt->layers[(size_t) tgt_lid];
    const int32_t n_h   = (int32_t) model_tgt->hparams.n_head((uint32_t) tgt_lid);
    const int32_t n_hd  = (int32_t) model_tgt->hparams.n_embd_head_k();
    const int32_t n_rot = (int32_t) model_tgt->hparams.n_rot((uint32_t) tgt_lid);
    const auto anorm    = dequant_tensor_f32(tl.attn_norm);
    const auto qnorm    = dequant_tensor_f32(tl.attn_q_norm);
    const auto wq       = dequant_tensor_f32(tl.wq);

    double ss = 0.0;
    for (int32_t i = 0; i < kH; ++i) ss += (double) x_in[i] * (double) x_in[i];
    const float inv_rms = 1.0f / std::sqrt((float) (ss / (double) kH) + kRmsEps);
    std::vector<float> xn(kH);
    for (int32_t i = 0; i < kH; ++i) xn[(size_t) i] = x_in[i] * inv_rms * anorm[(size_t) i];

    std::vector<float> q((size_t) n_h * (size_t) n_hd, 0.0f);
    for (int32_t r = 0; r < n_h * n_hd; ++r) {
        q[(size_t) r] = dot_f32(wq.data() + (size_t) r * kH, xn.data(), kH);
    }
    const int32_t half_rot = n_rot / 2;
    for (int32_t h = 0; h < n_h; ++h) {
        float * qh = q.data() + (size_t) h * (size_t) n_hd;
        double hss = 0.0;
        for (int32_t d = 0; d < n_hd; ++d) hss += (double) qh[d] * (double) qh[d];
        const float hinv = 1.0f / std::sqrt((float) (hss / (double) n_hd) + kRmsEps);
        for (int32_t d = 0; d < n_hd; ++d) qh[d] = qh[d] * hinv * qnorm[(size_t) d];
        for (int32_t i = 0; i < half_rot; ++i) {
            const float ang = (float) anc_pos * std::pow(kFreqBase, -2.0f * (float) i / (float) n_rot);
            const float c = std::cos(ang), s = std::sin(ang);
            const float x0 = qh[i], x1 = qh[i + half_rot];
            qh[i]            = x0 * c - x1 * s;
            qh[i + half_rot] = x0 * s + x1 * c;
        }
        if (rot_k_n > 1) {
            llama_kv_block_index::apply_fwht_inplace(qh, n_hd, rot_k_n);
        }
    }
    return q;
}

void write_k_cell_f32(const llama_kv_cache * kv, int32_t il, int32_t cell, const std::vector<float> & vals) {
    ggml_tensor * k_raw = kv->get_k_raw(il);
    CHECK(k_raw != nullptr && k_raw->ne[0] == (int64_t) vals.size());
    if (k_raw->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(k_raw, vals.data(), (size_t) cell * k_raw->nb[1], vals.size() * sizeof(float));
    } else if (k_raw->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> hp(vals.size());
        for (size_t i = 0; i < vals.size(); ++i) hp[i] = ggml_fp32_to_fp16(vals[i]);
        ggml_backend_tensor_set(k_raw, hp.data(), (size_t) cell * k_raw->nb[1], hp.size() * sizeof(ggml_fp16_t));
    } else {
        const auto * tc = ggml_get_type_traits_cpu(k_raw->type);
        CHECK(tc != nullptr && tc->from_float != nullptr);
        const size_t rb = ggml_row_size(k_raw->type, (int64_t) vals.size());
        std::vector<uint8_t> raw(rb);
        tc->from_float(vals.data(), raw.data(), (int64_t) vals.size());
        ggml_backend_tensor_set(k_raw, raw.data(), (size_t) cell * k_raw->nb[1], rb);
    }
}

std::vector<float> read_k_cell_f32(const llama_kv_cache * kv, int32_t il, int32_t cell) {
    ggml_tensor * k_raw = kv->get_k_raw(il);
    CHECK(k_raw != nullptr && k_raw->type == GGML_TYPE_F32);
    std::vector<float> out((size_t) k_raw->ne[0]);
    ggml_backend_tensor_get(k_raw, out.data(), (size_t) cell * k_raw->nb[1], out.size() * sizeof(float));
    return out;
}

std::vector<float> make_q_aligned_k(
        const std::vector<float> & q_heads,
        int32_t                    n_head,
        int32_t                    n_head_kv,
        int32_t                    n_hd,
        float                      scale) {
    std::vector<float> k((size_t) n_head_kv * (size_t) n_hd, 0.0f);
    const int32_t gqa = n_head / n_head_kv;
    for (int32_t kh = 0; kh < n_head_kv; ++kh) {
        for (int32_t d = 0; d < n_hd; ++d) {
            float s = 0.0f;
            for (int32_t h = kh * gqa; h < (kh + 1) * gqa; ++h) {
                s += q_heads[(size_t) h * (size_t) n_hd + (size_t) d];
            }
            k[(size_t) kh * (size_t) n_hd + (size_t) d] = scale * s;
        }
    }
    return k;
}

void test_dspine_quest_mode4_mode5_and_edit_gen() {
    // Verify LLAMA_DSPINE_FALLBACK_MODE=4/5 parsing
    for (int m = 0; m <= 5; ++m) {
        const std::string ms = std::to_string(m);
        const auto cfg = llama_dspine_env_config::from_lookup([&](const char * name) -> const char * {
            if (std::strcmp(name, "LLAMA_DSPINE_FALLBACK_MODE") == 0) return ms.c_str();
            return nullptr;
        });
        CHECK(cfg.fallback_mode == m);
    }

    const std::string tgt_path = make_tmp_path("tgt_quest");
    const std::string dft_path = make_tmp_path("dft_quest");
    write_minicpm5_target_gguf(tgt_path, GGML_TYPE_Q8_0, 6101);
    write_0gdn_dspine_gguf(dft_path, /*k_sel=*/ 256, /*w_loc=*/ 64, 6102);

    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.devices = devs.data();
    llama_model * model_tgt = llama_model_load_from_file(tgt_path.c_str(), mp);
    llama_model * model_dft = llama_model_load_from_file(dft_path.c_str(), mp);
    CHECK(model_tgt != nullptr && model_dft != nullptr);

    llama_context_params cp_tgt = llama_context_default_params();
    cp_tgt.n_ctx   = 1024;
    cp_tgt.n_batch = 64;
    cp_tgt.n_threads = 2;
    cp_tgt.n_threads_batch = 2;
    cp_tgt.type_k  = GGML_TYPE_F32;
    cp_tgt.type_v  = GGML_TYPE_F32;
    llama_context * ctx_tgt = llama_init_from_model(model_tgt, cp_tgt);
    CHECK(ctx_tgt != nullptr);

    llama_context_params cp_dft = llama_context_default_params();
    cp_dft.n_ctx   = 1024;
    cp_dft.n_batch = 64;
    cp_dft.n_threads = 2;
    cp_dft.n_threads_batch = 2;
    cp_dft.ctx_other = ctx_tgt;
    llama_context * ctx_dft = llama_init_from_model(model_dft, cp_dft);
    CHECK(ctx_dft != nullptr);

    llama_memory_t mem = llama_get_memory(ctx_tgt);
    const auto * tgt_kv = dynamic_cast<const llama_kv_cache *>(ctx_tgt->get_memory());
    CHECK(tgt_kv != nullptr);

    const std::vector<float> h_prev   = make_rand(kH, 6201, 0.35f);
    const std::vector<float> aux_prev = make_rand(5 * kH, 6202, 0.35f);
    auto & st = ctx_dft->dspine_step();
    st.env_cfg.loaded        = true;
    st.env_cfg.fallback_wloc = 64;
    st.env_cfg.k_sel_ovr     = 192; // sink=64, mid=64 (top-1 block out of 5!), local=64

    auto run_step = [&](int32_t anc_pos, int32_t fmode) {
        st.env_cfg.fallback_mode = fmode;
        llama_dspine_step_input inp{};
        inp.anc_tok    = 7;
        inp.anc_pos    = anc_pos;
        inp.seq_id     = 0;
        inp.h_prev     = h_prev.data();
        inp.aux_prev   = aux_prev.data();
        inp.valid_prev = true;
        inp.qsa_n_kv   = -1;
        llama_token out_toks[4] = {};
        CHECK(llama_dspine_draft_step(ctx_dft, &inp, out_toks, 4) == 4);
    };

    // Decode 448 tokens: sink=[0..63], 5 mid blocks b=0..4 ([64..383]), local=[384..447]
    decode_tokens(ctx_tgt, 0, 448);

    // 1. Plant a SINGLE hidden needle inside block 2 ([192..255], cell 217) in layer 5
    //    with 63 cancelling tokens (mean == 0), while distractors have mild positive mean (+0.25).
    const auto q5 = reference_target_q(model_tgt, 5, aux_prev.data() + 4 * kH, 447);
    const auto k_needle  = make_q_aligned_k(q5, kNHead, kNHeadKv, kNHd,  4.0f);
    const auto k_cancel  = make_q_aligned_k(q5, kNHead, kNHeadKv, kNHd, -4.0f / 63.0f);
    const auto k_mildpos = make_q_aligned_k(q5, kNHead, kNHeadKv, kNHd,  0.25f);
    for (int32_t c = 0; c < 448; ++c) {
        if (c >= 192 && c < 256) {
            write_k_cell_f32(tgt_kv, 5, c, (c == 217) ? k_needle : k_cancel);
        } else {
            write_k_cell_f32(tgt_kv, 5, c, k_mildpos);
        }
    }

    // Legacy mode=2 (Block-Mean) MUST MISS block 2 due to sign cancellation!
    run_step(447, 2);
    CHECK(st.qsa_n_kv == 192);
    CHECK(st.qsa_sel_slots[0][64] != 192);

    // Quest mode=4 MUST 100% RECALL block 2 [192..255] across all draft layers!
    run_step(447, 4);
    CHECK(st.qsa_n_kv == 192);
    for (int li = 0; li < kDftLayer; ++li) {
        CHECK(st.qsa_sel_slots[li][64]  == 192);
        CHECK(st.qsa_sel_slots[li][127] == 255);
    }
    CHECK(st.bm_proxy.quest_index[0].n_full_blocks() == 5);
    CHECK(st.bm_proxy.quest_index[0].cached_mid_hi_pos() == 383);

    // 2. Per-layer mode=5 specialization: plant distinct single-needle blocks in target layers 1, 3, 5
    //    (layer 1 -> block 0 [64..127], layer 3 -> block 4 [320..383], layer 5 -> block 2 [192..255]).
    const int32_t qsa_lids[3] = { 1, 3, 5 };
    const int32_t aux_taps[3] = { 1, 3, 4 };
    const int32_t target_b[3] = { 0, 4, 2 };
    for (int li = 0; li < 3; ++li) {
        const auto ql   = reference_target_q(model_tgt, qsa_lids[li], aux_prev.data() + aux_taps[li] * kH, 447);
        const auto kn   = make_q_aligned_k(ql, kNHead, kNHeadKv, kNHd,  4.0f);
        const auto kc   = make_q_aligned_k(ql, kNHead, kNHeadKv, kNHd, -4.0f / 63.0f);
        const auto kmp  = make_q_aligned_k(ql, kNHead, kNHeadKv, kNHd,  0.25f);
        const int32_t b0 = 64 + target_b[li] * 64;
        for (int32_t c = 0; c < 448; ++c) {
            if (c >= b0 && c < b0 + 64) {
                write_k_cell_f32(tgt_kv, qsa_lids[li], c, (c == b0 + 13) ? kn : kc);
            } else {
                write_k_cell_f32(tgt_kv, qsa_lids[li], c, kmp);
            }
        }
    }
    st.bm_proxy.quest_index[0].reset();
    run_step(447, 5);
    CHECK(st.qsa_sel_slots[0][64] == 64);  // layer 1 -> block 0
    CHECK(st.qsa_sel_slots[1][64] == 320); // layer 3 -> block 4
    CHECK(st.qsa_sel_slots[2][64] == 192); // layer 5 -> block 2

    // 3. edit_gen warm hit on tail-only rollback (mode=4 on ref layer 5):
    st.bm_proxy.quest_index[0].reset();
    run_step(447, 4);
    CHECK(!st.bm_proxy.quest_index[0].last_sync_was_warm_hit());
    CHECK(st.bm_proxy.quest_index[0].n_full_blocks() == 5);
    const uint64_t gen_t1 = st.bm_proxy.quest_index[0].cached_edit_gen();

    // Decode +6 (448..453), roll back [451..453] -> p0=451 > cached_mid_hi_pos=383 -> WARM HIT!
    decode_tokens(ctx_tgt, 448, 6);
    CHECK(llama_memory_seq_rm(mem, 0, 451, -1));
    CHECK(tgt_kv->get_edit_gen() > gen_t1);
    CHECK(!tgt_kv->has_edit_since(gen_t1, 0, 383));

    const auto saved_cell70 = read_k_cell_f32(tgt_kv, 5, 70);
    write_k_cell_f32(tgt_kv, 5, 70, std::vector<float>(kNHeadKv * kNHd, 999.0f));
    run_step(450, 4);
    CHECK(st.bm_proxy.quest_index[0].last_sync_was_warm_hit());
    CHECK(st.bm_proxy.quest_index[0].last_sync_rebuilt_blocks() == 0);
    // Block 0 was NOT re-read, so needle block 2 still wins cleanly!
    CHECK(st.qsa_sel_slots[0][64] == 192);
    write_k_cell_f32(tgt_kv, 5, 70, saved_cell70);

    // 4. Mid-suffix truncation: remove positions >= 320 (cuts into block 4 [320..383]),
    //    decode new tokens back to 450 -> blocks 0..3 stay warm, ONLY block 4 rebuilt!
    CHECK(llama_memory_seq_rm(mem, 0, 320, -1));
    decode_tokens(ctx_tgt, 320, 130);
    run_step(449, 4);
    CHECK(st.bm_proxy.quest_index[0].last_sync_was_warm_hit());
    CHECK(st.bm_proxy.quest_index[0].last_sync_rebuilt_blocks() == 1);

    // 5. Full slot reset via seq_rm(0, -1, -1) + new prompt with needle in block 3 [256..319]
    CHECK(llama_memory_seq_rm(mem, 0, -1, -1));
    decode_tokens(ctx_tgt, 0, 455);
    const auto q5_new = reference_target_q(model_tgt, 5, aux_prev.data() + 4 * kH, 454);
    const auto kn_new = make_q_aligned_k(q5_new, kNHead, kNHeadKv, kNHd,  4.0f);
    const auto kc_new = make_q_aligned_k(q5_new, kNHead, kNHeadKv, kNHd, -4.0f / 63.0f);
    const auto km_new = make_q_aligned_k(q5_new, kNHead, kNHeadKv, kNHd,  0.25f);
    for (int32_t c = 0; c < 455; ++c) {
        if (c >= 256 && c < 320) {
            write_k_cell_f32(tgt_kv, 5, c, (c == 280) ? kn_new : kc_new);
        } else {
            write_k_cell_f32(tgt_kv, 5, c, km_new);
        }
    }
    run_step(454, 4);
    CHECK(!st.bm_proxy.quest_index[0].last_sync_was_warm_hit());
    CHECK(st.qsa_sel_slots[0][64] == 256);

    llama_free(ctx_dft);
    llama_free(ctx_tgt);
    llama_model_free(model_dft);
    llama_model_free(model_tgt);
    std::remove(tgt_path.c_str());
    std::remove(dft_path.c_str());
    std::printf("[PASS] test_dspine_quest_mode4_mode5_and_edit_gen\n");
}

void test_dspine_quest_hadamard_rotated_q8_kv() {
    // n_hd = 64 (% 64 == 0) + Q8_0 KV enables Hadamard rotation (attn_rot_k_n == 64).
    constexpr int32_t kRotNHead = 4;
    constexpr int32_t kRotNHd   = 64;
    constexpr int32_t kRotNRot  = 64;

    const std::string tgt_path = make_tmp_path("tgt_quest_rot");
    const std::string dft_path = make_tmp_path("dft_quest_rot");
    write_minicpm5_target_gguf(tgt_path, GGML_TYPE_Q8_0, 7101, kRotNHead, kRotNHd, kRotNRot);
    write_0gdn_dspine_gguf(dft_path, /*k_sel=*/ 192, /*w_loc=*/ 64, 7102, kRotNHead, kRotNHd, kRotNRot);

    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.devices = devs.data();
    llama_model * model_tgt = llama_model_load_from_file(tgt_path.c_str(), mp);
    llama_model * model_dft = llama_model_load_from_file(dft_path.c_str(), mp);
    CHECK(model_tgt != nullptr && model_dft != nullptr);

    llama_context_params cp_tgt = llama_context_default_params();
    cp_tgt.n_ctx   = 1024;
    cp_tgt.n_batch = 64;
    cp_tgt.n_threads = 2;
    cp_tgt.n_threads_batch = 2;
    cp_tgt.type_k  = GGML_TYPE_Q8_0;
    cp_tgt.type_v  = GGML_TYPE_Q8_0;
    llama_context * ctx_tgt = llama_init_from_model(model_tgt, cp_tgt);
    CHECK(ctx_tgt != nullptr);

    const auto * tgt_kv = dynamic_cast<const llama_kv_cache *>(ctx_tgt->get_memory());
    CHECK(tgt_kv != nullptr);
    CHECK(tgt_kv->get_attn_rot_k_n() == kRotNHd);

    llama_context_params cp_dft = llama_context_default_params();
    cp_dft.n_ctx   = 1024;
    cp_dft.n_batch = 64;
    cp_dft.n_threads = 2;
    cp_dft.n_threads_batch = 2;
    cp_dft.ctx_other = ctx_tgt;
    llama_context * ctx_dft = llama_init_from_model(model_dft, cp_dft);
    CHECK(ctx_dft != nullptr);

    constexpr int32_t N = 448;
    decode_tokens(ctx_tgt, 0, N);

    const std::vector<float> h_prev   = make_rand(kH, 7201, 0.35f);
    const std::vector<float> aux_prev = make_rand(5 * kH, 7202, 0.35f);

    // Compute rotated target Q (with FWHT applied) at anc_pos = N - 1, then plant a
    // SINGLE rotated needle in block 1 [128..191] (cell 155) with cancelling block mean!
    const auto q5_rot   = reference_target_q(model_tgt, 5, aux_prev.data() + 4 * kH, N - 1, kRotNHd);
    const auto k_needle = make_q_aligned_k(q5_rot, kRotNHead, kNHeadKv, kRotNHd,  4.0f);
    const auto k_cancel = make_q_aligned_k(q5_rot, kRotNHead, kNHeadKv, kRotNHd, -4.0f / 63.0f);
    const auto k_bg     = make_q_aligned_k(q5_rot, kRotNHead, kNHeadKv, kRotNHd,  0.20f);
    for (int32_t c = 0; c < N; ++c) {
        if (c >= 128 && c < 192) {
            write_k_cell_f32(tgt_kv, 5, c, (c == 155) ? k_needle : k_cancel);
        } else {
            write_k_cell_f32(tgt_kv, 5, c, k_bg);
        }
    }

    auto & st = ctx_dft->dspine_step();
    st.env_cfg.loaded        = true;
    st.env_cfg.fallback_mode = 4; // Quest + FWHT rotated-domain Q alignment!
    st.env_cfg.fallback_wloc = 64;
    st.env_cfg.k_sel_ovr     = 192;

    llama_dspine_step_input inp{};
    inp.anc_tok    = 5;
    inp.anc_pos    = N - 1;
    inp.seq_id     = 0;
    inp.h_prev     = h_prev.data();
    inp.aux_prev   = aux_prev.data();
    inp.valid_prev = true;
    inp.qsa_n_kv   = -1;

    llama_token out_toks[4] = {};
    CHECK(llama_dspine_draft_step(ctx_dft, &inp, out_toks, 4) == 4);

    // Quest mode=4 MUST keep q_cache active under Hadamard rotation and recall needle block 1 [128..191]!
    CHECK(st.bm_proxy.q_cache[0].valid);
    CHECK(st.bm_proxy.quest_index[0].config().attn_rot_k_n == kRotNHd);
    CHECK(st.qsa_n_kv == 192);
    CHECK(st.qsa_sel_slots[0][64]  == 128);
    CHECK(st.qsa_sel_slots[0][127] == 191);

    llama_free(ctx_dft);
    llama_free(ctx_tgt);
    llama_model_free(model_dft);
    llama_model_free(model_tgt);
    std::remove(tgt_path.c_str());
    std::remove(dft_path.c_str());
    std::printf("[PASS] test_dspine_quest_hadamard_rotated_q8_kv\n");
}

// ── Test 6: SIMD Tail Parity for Non-Multiple-of-4/8 Head Dims ───────────────

void test_simd_unaligned_head_dim_parity() {
    const int32_t dims[] = { 1, 3, 5, 7, 13, 15, 37, 63, 129 };
    for (int32_t n_hd : dims) {
        const auto q    = make_rand((size_t) n_hd, (uint32_t) (9000 + n_hd), 1.3f);
        const auto a    = make_rand((size_t) n_hd, (uint32_t) (9100 + n_hd), 1.5f);
        const auto b    = make_rand((size_t) n_hd, (uint32_t) (9200 + n_hd), 1.5f);
        std::vector<float>       k_min((size_t) n_hd), k_max((size_t) n_hd), k_mean((size_t) n_hd);
        std::vector<ggml_fp16_t> k_min_h((size_t) n_hd), k_max_h((size_t) n_hd), k_mean_h((size_t) n_hd);
        for (int32_t d = 0; d < n_hd; ++d) {
            k_min[(size_t) d]    = std::min(a[(size_t) d], b[(size_t) d]);
            k_max[(size_t) d]    = std::max(a[(size_t) d], b[(size_t) d]);
            k_mean[(size_t) d]   = 0.5f * (a[(size_t) d] + b[(size_t) d]);
            k_min_h[(size_t) d]  = llama_kv_block_index::fp32_to_fp16_floor(k_min[(size_t) d]);
            k_max_h[(size_t) d]  = llama_kv_block_index::fp32_to_fp16_ceil(k_max[(size_t) d]);
            k_mean_h[(size_t) d] = ggml_fp32_to_fp16(k_mean[(size_t) d]);
        }

        double ref_q_f32 = 0.0, ref_m_f32 = 0.0;
        double ref_q_f16 = 0.0, ref_m_f16 = 0.0;
        for (int32_t d = 0; d < n_hd; ++d) {
            const double qd = (double) q[(size_t) d];
            ref_q_f32 += std::max(qd * (double) k_min[(size_t) d], qd * (double) k_max[(size_t) d]);
            ref_m_f32 += qd * (double) k_mean[(size_t) d];
            ref_q_f16 += std::max(qd * (double) ggml_fp16_to_fp32(k_min_h[(size_t) d]),
                                  qd * (double) ggml_fp16_to_fp32(k_max_h[(size_t) d]));
            ref_m_f16 += qd * (double) ggml_fp16_to_fp32(k_mean_h[(size_t) d]);
        }

        const float got_q_f32 = llama_kv_block_index::score_quest_f32(q.data(), k_min.data(), k_max.data(), n_hd);
        const float got_m_f32 = llama_kv_block_index::score_mean_f32(q.data(), k_mean.data(), n_hd);
        const float got_q_f16 = llama_kv_block_index::score_quest_f16(q.data(), k_min_h.data(), k_max_h.data(), n_hd);
        const float got_m_f16 = llama_kv_block_index::score_mean_f16(q.data(), k_mean_h.data(), n_hd);

        CHECK(std::fabs(got_q_f32 - (float) ref_q_f32) < 1e-4f * (1.0f + std::fabs((float) ref_q_f32)));
        CHECK(std::fabs(got_m_f32 - (float) ref_m_f32) < 1e-4f * (1.0f + std::fabs((float) ref_m_f32)));
        CHECK(std::fabs(got_q_f16 - (float) ref_q_f16) < 1e-4f * (1.0f + std::fabs((float) ref_q_f16)));
        CHECK(std::fabs(got_m_f16 - (float) ref_m_f16) < 1e-4f * (1.0f + std::fabs((float) ref_m_f16)));
    }
    std::printf("[PASS] test_simd_unaligned_head_dim_parity\n");
}

// ── Test 7: KV-Cache Shift/Copy/Keep/Clear/Overflow/Shrink/Hash & Synced Clip

void test_kv_cache_edge_invalidation_and_synced_clip() {
    const std::string tgt_path = make_tmp_path("tgt_edge_inv");
    write_minicpm5_target_gguf(tgt_path, GGML_TYPE_F32, 9501);

    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.devices = devs.data();
    llama_model * model_tgt = llama_model_load_from_file(tgt_path.c_str(), mp);
    CHECK(model_tgt != nullptr);

    // Multi-sequence non-unified KV cache (n_seq_max = 2) exercises cross-stream seq_cp -> apply_stream_copies!
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 1024;
    cp.n_batch         = 64;
    cp.n_seq_max       = 2;
    cp.kv_unified      = false;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    cp.type_k          = GGML_TYPE_F32;
    cp.type_v          = GGML_TYPE_F32;
    llama_context * ctx = llama_init_from_model(model_tgt, cp);
    CHECK(ctx != nullptr);

    llama_memory_t mem = llama_get_memory(ctx);
    const auto * kv = dynamic_cast<const llama_kv_cache *>(ctx->get_memory());
    CHECK(kv != nullptr);
    CHECK(kv->get_can_shift());

    llama_kv_block_index_config cfg;
    cfg.block_size = 64;
    cfg.n_head_kv  = kNHeadKv;
    cfg.n_hd       = kNHd;
    cfg.dtype      = LLAMA_KV_BLOCK_DTYPE_F32;
    cfg.score_mode = LLAMA_KV_BLOCK_SCORE_QUEST;
    cfg.agg_mode   = LLAMA_KV_BLOCK_AGG_SUM;
    llama_kv_block_index qidx(cfg);

    // 1. Decode 512 tokens: sink=64 [0..63], 6 full mid blocks [64..447], local=64 [448..511]
    decode_tokens(ctx, 0, 512);
    std::vector<int32_t> cells;
    kv->get_seq_cells(0, cells);
    CHECK(cells.size() == 512);

    // Plant huge positive values in blocks 0 [64..127] and 5 [384..447], moderate in block 2 [192..255],
    // small elsewhere, to test synced_mode_ select_top_blocks() boundary clipping (P1-2)!
    const std::vector<float> k_huge(kNHeadKv * kNHd, 10.0f);
    const std::vector<float> k_mid_hi(kNHeadKv * kNHd, 3.0f);
    const std::vector<float> k_small(kNHeadKv * kNHd, 0.1f);
    for (int32_t c = 0; c < 512; ++c) {
        if ((c >= 64 && c < 128) || (c >= 384 && c < 448)) {
            write_k_cell_f32(kv, 5, c, k_huge);
        } else if (c >= 192 && c < 256) {
            write_k_cell_f32(kv, 5, c, k_mid_hi);
        } else {
            write_k_cell_f32(kv, 5, c, k_small);
        }
    }

    CHECK(qidx.sync_from_kv_cache(kv, 5, 0, 0, cells, /*k_sink=*/ 64, /*w_loc=*/ 64, 511));
    CHECK(!qidx.last_sync_was_warm_hit());
    CHECK(qidx.n_full_blocks() == 6);

    // P1-2: Request k_sink = 140 (> cached_n_sink_ = 64) and k_local = 140 (> cached_w_loc_ = 64),
    // which completely clip out the two highest-scoring blocks (0 and 5) and partially clip blocks 1 & 4!
    // select_top_blocks MUST still fill the full k_mid = 128 budget without underfilling.
    const std::vector<float> q_ones(kNHeadKv * kNHd, 1.0f);
    std::vector<int32_t> out_slots, sel_blks;
    CHECK(qidx.select_top_blocks(q_ones.data(), kNHeadKv, 0, /*k_sink=*/ 140, /*k_local=*/ 140, /*k_mid=*/ 128,
                                 out_slots, /*q_already_rotated=*/ false, &sel_blks));
    CHECK(out_slots.size() == 140u + 128u + 140u);
    for (size_t i = 1; i < out_slots.size(); ++i) {
        CHECK(out_slots[i] > out_slots[i - 1]);
    }
    // Block 2 (the highest-scoring non-clipped block) MUST be included!
    CHECK(std::find(sel_blks.begin(), sel_blks.end(), 2) != sel_blks.end());
    // Completely clipped-out blocks 0 and 5 MUST NOT appear!
    CHECK(std::find(sel_blks.begin(), sel_blks.end(), 0) == sel_blks.end());
    CHECK(std::find(sel_blks.begin(), sel_blks.end(), 5) == sel_blks.end());

    // 1b. Narrowed k_sink < cached_n_sink_ and k_local < cached_w_loc_:
    //     [32, 64) and [448, 480) MUST stay eligible instead of being silently dropped.
    //     Use k_mid = 447 (total budget 511 < N=512) so the synced_mode_ candidate path runs.
    {
        CHECK(qidx.sync_from_kv_cache(kv, 5, 0, 0, cells, /*k_sink=*/ 64, /*w_loc=*/ 64, 511));
        std::vector<int32_t> narrow_slots, narrow_blks;
        CHECK(qidx.select_top_blocks(q_ones.data(), kNHeadKv, 0,
                                     /*k_sink=*/ 32, /*k_local=*/ 32, /*k_mid=*/ 447,
                                     narrow_slots, /*q_already_rotated=*/ false, &narrow_blks));
        CHECK(narrow_slots.size() == 511u);
        for (size_t i = 1; i < narrow_slots.size(); ++i) {
            CHECK(narrow_slots[i] > narrow_slots[i - 1]);
        }
        // Only middle blocks [0..5] belong in out_selected_blocks (not virtual sink/local slices).
        for (int32_t b : narrow_blks) {
            CHECK(b >= 0 && b < 6);
        }
        // Verify cells inside [32, 64) and [448, 480) are actually present (never dropped).
        CHECK(std::find(narrow_slots.begin(), narrow_slots.end(), 40) != narrow_slots.end());
        CHECK(std::find(narrow_slots.begin(), narrow_slots.end(), 460) != narrow_slots.end());

        // Plant a dominant key inside [32, 64) and verify narrowed selection picks it over weak mid blocks.
        const std::vector<float> k_needle_sink(kNHeadKv * kNHd, 50.0f);
        write_k_cell_f32(kv, 5, 40, k_needle_sink);
        llama_kv_block_index sink_idx(cfg);
        CHECK(sink_idx.sync_from_kv_cache(kv, 5, 0, 0, cells, /*k_sink=*/ 64, /*w_loc=*/ 64, 511));
        std::vector<int32_t> pick_slots, pick_blks;
        CHECK(sink_idx.select_top_blocks(q_ones.data(), kNHeadKv, 0,
                                         /*k_sink=*/ 32, /*k_local=*/ 32, /*k_mid=*/ 32,
                                         pick_slots, /*q_already_rotated=*/ false, &pick_blks));
        CHECK(pick_slots.size() == 96u);
        CHECK(std::find(pick_slots.begin(), pick_slots.end(), 40) != pick_slots.end());
        CHECK(pick_blks.empty());
        // Restore cell 40 for downstream checks.
        write_k_cell_f32(kv, 5, 40, k_small);

        // Symmetrically plant a dominant key inside narrowed local [448, 480) and verify selection.
        write_k_cell_f32(kv, 5, 460, k_needle_sink);
        llama_kv_block_index loc_idx(cfg);
        CHECK(loc_idx.sync_from_kv_cache(kv, 5, 0, 0, cells, /*k_sink=*/ 64, /*w_loc=*/ 64, 511));
        CHECK(loc_idx.select_top_blocks(q_ones.data(), kNHeadKv, 0,
                                        /*k_sink=*/ 32, /*k_local=*/ 32, /*k_mid=*/ 32,
                                        pick_slots, /*q_already_rotated=*/ false, &pick_blks));
        CHECK(pick_slots.size() == 96u);
        CHECK(std::find(pick_slots.begin(), pick_slots.end(), 460) != pick_slots.end());
        CHECK(pick_blks.empty());
        write_k_cell_f32(kv, 5, 460, k_small);

        // Verify sync returns false when N <= k_sink + w_loc.
        std::vector<int32_t> cells128(cells.begin(), cells.begin() + 128);
        llama_kv_block_index edge_idx(cfg);
        CHECK(!edge_idx.sync_from_kv_cache(kv, 5, 0, 0, cells128, /*k_sink=*/ 64, /*w_loc=*/ 64, 127));

        // When cached_w_loc_ > block_size (production default w_loc=512 > 64), loc_min_/loc_max_
        // only covers the trailing block [N - 64, N). Narrowing k_local < cached_w_loc_ exposes
        // unindexed tokens in [N - cached_w_loc_, N - 64) and MUST return false rather than
        // silently dropping them or scoring them with the unrelated [N - 64, N) envelope.
        llama_kv_block_index wide_loc_idx(cfg);
        CHECK(wide_loc_idx.sync_from_kv_cache(kv, 5, 0, 0, cells, /*k_sink=*/ 64, /*w_loc=*/ 128, 511));
        CHECK(!wide_loc_idx.select_top_blocks(q_ones.data(), kNHeadKv, 0,
                                              /*k_sink=*/ 64, /*k_local=*/ 64, /*k_mid=*/ 64,
                                              pick_slots, /*q_already_rotated=*/ false, &pick_blks));
        CHECK(!wide_loc_idx.select_top_blocks(q_ones.data(), kNHeadKv, 0,
                                              /*k_sink=*/ 64, /*k_local=*/ 96, /*k_mid=*/ 64,
                                              pick_slots, /*q_already_rotated=*/ false, &pick_blks));
        // Sink narrowing remains sound (sink envelope covers full [0, cached_n_sink_)) when k_local >= cached_w_loc_.
        CHECK(wide_loc_idx.select_top_blocks(q_ones.data(), kNHeadKv, 0,
                                             /*k_sink=*/ 32, /*k_local=*/ 128, /*k_mid=*/ 64,
                                             pick_slots, /*q_already_rotated=*/ false, &pick_blks));
        CHECK(pick_slots.size() == 224u);
        // Normal k_local == cached_w_loc_ succeeds as expected.
        CHECK(wide_loc_idx.select_top_blocks(q_ones.data(), kNHeadKv, 0,
                                             /*k_sink=*/ 64, /*k_local=*/ 128, /*k_mid=*/ 64,
                                             pick_slots, /*q_already_rotated=*/ false, &pick_blks));
        CHECK(pick_slots.size() == 256u);
    }

    // 1c. Small fixture coalesced span + memory_bytes() accounting + reset() capacity release.
    {
        std::vector<int32_t> frag_cells;
        frag_cells.reserve(512);
        for (int32_t i = 0; i < 512; ++i) frag_cells.push_back(i);
        // Swap [0..31] into [448..479] so local window [448..511] spans [0..31] U [480..511] (span = 512).
        for (int32_t i = 0; i < 32; ++i) {
            std::swap(frag_cells[(size_t) i], frag_cells[(size_t) (448 + i)]);
        }
        llama_kv_block_index frag_idx(cfg);
        CHECK(frag_idx.sync_from_kv_cache(kv, 5, 0, 0, frag_cells, 64, 64, 511));
        CHECK(frag_idx.sync_from_kv_cache(kv, 5, 0, 0, frag_cells, 64, 64, 511)); // warm hit runs local-64 span
        CHECK(frag_idx.last_sync_was_warm_hit());
        const size_t row_nb = (size_t) kNHeadKv * (size_t) kNHd * sizeof(float);
        // memory_bytes() accurately includes raw_k_buf_.capacity() + deq_k_buf_.capacity() + synced_cells_.capacity().
        CHECK(frag_idx.memory_bytes() >= 512u * row_nb);
        CHECK(frag_idx.memory_bytes() <= LLAMA_KV_SPAN_MAX_BUF_BYTES + 256u * row_nb);
        // Verify envelope of block 1 ([128..191], untouched by swap) matches unfragmented qidx.
        std::vector<float> fm, fx, fe, rm, rx, re;
        CHECK(frag_idx.get_block_envelope_f32(1, fm, fx, fe));
        CHECK(qidx.get_block_envelope_f32(1, rm, rx, re));
        for (int32_t d = 0; d < kNHeadKv * kNHd; ++d) {
            CHECK(std::fabs(fm[(size_t) d] - rm[(size_t) d]) < 1e-6f);
            CHECK(std::fabs(fx[(size_t) d] - rx[(size_t) d]) < 1e-6f);
        }
        frag_idx.reset();
        CHECK(frag_idx.memory_bytes() == 0u);
    }

    // 2. P1-4: Intra-block cell substitution (same blk_cell0_[b], swapped inner cell at offset +17)
    //    MUST invalidate via blk_cells_hash_ and rebuild from block 1 onward!
    std::vector<int32_t> cells_swapped = cells;
    std::swap(cells_swapped[128 + 17], cells_swapped[192 + 17]); // keep blk_cell0_ identical, swap interior!
    CHECK(qidx.sync_from_kv_cache(kv, 5, 0, 0, cells_swapped, 64, 64, 511));
    CHECK(qidx.last_sync_rebuilt_blocks() == 5); // block 0 kept warm, blocks 1..5 rebuilt!

    // Restore normal cells and verify warm hit
    CHECK(qidx.sync_from_kv_cache(kv, 5, 0, 0, cells, 64, 64, 511));
    CHECK(qidx.sync_from_kv_cache(kv, 5, 0, 0, cells, 64, 64, 511));
    CHECK(qidx.last_sync_was_warm_hit());
    CHECK(qidx.last_sync_rebuilt_blocks() == 0);

    // 3. P1-1: Deferred K-shift via seq_rm + seq_add + sync BEFORE update + llama_decode (triggers update(do_shift=true))!
    CHECK(llama_memory_seq_rm(mem, 0, 64, 128));
    llama_memory_seq_add(mem, 0, 128, -1, -64);
    CHECK(kv->get_has_shift()); // shift is pending (k_raw not yet rotated in-place)

    kv->get_seq_cells(0, cells);
    CHECK(cells.size() == 448);
    // Sync while shift is pending: MUST disable warm reuse!
    CHECK(qidx.sync_from_kv_cache(kv, 5, 0, 0, cells, 64, 64, 447));
    CHECK(!qidx.last_sync_was_warm_hit());
    std::vector<float> pre_mn, pre_mx, pre_me;
    CHECK(qidx.get_block_envelope_f32(1, pre_mn, pre_mx, pre_me));

    const uint64_t edit_gen_before_update = kv->get_edit_gen();
    // Decode 1 token: llama_decode invokes llama_kv_cache::update(do_shift=true), shifting k_raw in-place!
    decode_tokens(ctx, 448, 1);
    CHECK(!kv->get_has_shift());
    CHECK(kv->get_edit_gen() > edit_gen_before_update);
    CHECK(kv->has_edit_since(edit_gen_before_update, 0, 0));

    kv->get_seq_cells(0, cells);
    CHECK(cells.size() == 449);
    // Next sync MUST NOT reuse pre-shift cached envelopes and MUST match freshly read shifted k_raw!
    CHECK(qidx.sync_from_kv_cache(kv, 5, 0, 0, cells, 64, 64, 448));
    CHECK(!qidx.last_sync_was_warm_hit());
    std::vector<float> post_mn, post_mx, post_me;
    CHECK(qidx.get_block_envelope_f32(1, post_mn, post_mx, post_me));

    llama_kv_block_index ref_after_shift(cfg);
    CHECK(ref_after_shift.sync_from_kv_cache(kv, 5, 0, 0, cells, 64, 64, 448));
    std::vector<float> ref_mn, ref_mx, ref_me;
    CHECK(ref_after_shift.get_block_envelope_f32(1, ref_mn, ref_mx, ref_me));
    for (int32_t d = 0; d < kNHeadKv * kNHd; ++d) {
        CHECK(std::fabs(post_mn[(size_t) d] - ref_mn[(size_t) d]) < 1e-6f);
        CHECK(std::fabs(post_mx[(size_t) d] - ref_mx[(size_t) d]) < 1e-6f);
        CHECK(std::fabs(post_me[(size_t) d] - ref_me[(size_t) d]) < 1e-6f);
    }

    // 4. P1-1: Cross-stream seq_cp -> deferred apply_stream_copies() on decode bumps edit_gen!
    const uint64_t gen_before_cp = kv->get_edit_gen();
    llama_memory_seq_cp(mem, 0, 1, -1, -1);
    CHECK(kv->get_edit_gen() > gen_before_cp);
    const uint64_t gen_after_cp = kv->get_edit_gen();
    // Decode 1 token on seq 1 to flush apply_stream_copies() in llama_kv_cache::update()
    {
        llama_batch batch = llama_batch_init(1, 0, 1);
        batch.n_tokens     = 1;
        batch.token[0]     = 5;
        batch.pos[0]       = 449;
        batch.n_seq_id[0]  = 1;
        batch.seq_id[0][0] = 1;
        batch.logits[0]    = 1;
        CHECK(llama_decode(ctx, batch) == 0);
        llama_batch_free(batch);
    }
    CHECK(kv->get_edit_gen() > gen_after_cp);
    CHECK(kv->has_edit_since(gen_after_cp, 1, 0));

    // 5. seq_keep() invalidation on unified KV cache (seq 0 & seq 1 share stream 0 -> rm_any_cell == true)
    {
        llama_context_params cp_uni = cp;
        cp_uni.kv_unified = true;
        llama_context * ctx_uni = llama_init_from_model(model_tgt, cp_uni);
        CHECK(ctx_uni != nullptr);
        llama_memory_t mem_uni = llama_get_memory(ctx_uni);
        const auto * kv_uni = dynamic_cast<const llama_kv_cache *>(ctx_uni->get_memory());
        CHECK(kv_uni != nullptr);

        decode_tokens(ctx_uni, 0, 256);
        llama_memory_seq_cp(mem_uni, 0, 1, -1, -1);
        // Add 1 token exclusively to seq 1 so seq_keep(0) frees a real cell on stream 0!
        {
            llama_batch batch = llama_batch_init(1, 0, 1);
            batch.n_tokens     = 1;
            batch.token[0]     = 7;
            batch.pos[0]       = 256;
            batch.n_seq_id[0]  = 1;
            batch.seq_id[0][0] = 1;
            batch.logits[0]    = 1;
            CHECK(llama_decode(ctx_uni, batch) == 0);
            llama_batch_free(batch);
        }
        std::vector<int32_t> uni_cells;
        kv_uni->get_seq_cells(0, uni_cells);
        llama_kv_block_index uni_idx(cfg);
        CHECK(uni_idx.sync_from_kv_cache(kv_uni, 5, 0, 0, uni_cells, 64, 64, 255));
        CHECK(uni_idx.sync_from_kv_cache(kv_uni, 5, 0, 0, uni_cells, 64, 64, 255));
        CHECK(uni_idx.last_sync_was_warm_hit());

        const uint64_t gen_before_keep = kv_uni->get_edit_gen();
        llama_memory_seq_keep(mem_uni, 0);
        CHECK(kv_uni->get_edit_gen() > gen_before_keep);
        CHECK(uni_idx.sync_from_kv_cache(kv_uni, 5, 0, 0, uni_cells, 64, 64, 255));
        CHECK(!uni_idx.last_sync_was_warm_hit());
        llama_free(ctx_uni);
    }

    // 6. >64 edit-ring overflow conservatively forces full rebuild
    //    First sync after Step 4's apply_stream_copies() must rebuild, then second sync is warm.
    CHECK(qidx.sync_from_kv_cache(kv, 5, 0, 0, cells, 64, 64, 448));
    CHECK(!qidx.last_sync_was_warm_hit());
    CHECK(qidx.sync_from_kv_cache(kv, 5, 0, 0, cells, 64, 64, 448));
    CHECK(qidx.last_sync_was_warm_hit());
    for (int i = 0; i < 70; ++i) {
        decode_tokens(ctx, 449, 1);
        CHECK(llama_memory_seq_rm(mem, 0, 449, -1));
    }
    CHECK(qidx.sync_from_kv_cache(kv, 5, 0, 0, cells, 64, 64, 448));
    CHECK(!qidx.last_sync_was_warm_hit());

    // 7. P1-3: seq_id < 0, shrink to < 64 tokens, clear() / 0 tokens MUST reset stale state cleanly!
    CHECK(qidx.n_full_blocks() > 0);
    CHECK(!qidx.sync_from_kv_cache(kv, 5, /*seq_id=*/ -1, 0, cells, 64, 64, 448));
    CHECK(qidx.n_full_blocks() == 0 && qidx.n_blocks() == 0 && qidx.n_tokens() == 0);

    // Re-populate then shrink to 32 tokens (< k_sink + w_loc)
    CHECK(qidx.sync_from_kv_cache(kv, 5, 0, 0, cells, 64, 64, 448));
    CHECK(qidx.n_full_blocks() > 0);
    CHECK(llama_memory_seq_rm(mem, 0, 32, -1));
    kv->get_seq_cells(0, cells);
    CHECK(cells.size() == 32);
    CHECK(!qidx.sync_from_kv_cache(kv, 5, 0, 0, cells, 64, 64, 31));
    CHECK(qidx.n_full_blocks() == 0 && qidx.n_blocks() == 0 && qidx.n_tokens() == 0);

    // Re-populate then llama_memory_clear -> 0 tokens
    decode_tokens(ctx, 32, 320);
    kv->get_seq_cells(0, cells);
    CHECK(qidx.sync_from_kv_cache(kv, 5, 0, 0, cells, 64, 64, 351));
    CHECK(qidx.n_full_blocks() > 0);
    llama_memory_clear(mem, true);
    kv->get_seq_cells(0, cells);
    CHECK(cells.empty());
    CHECK(!qidx.sync_from_kv_cache(kv, 5, 0, 0, cells, 64, 64, 0));
    CHECK(qidx.n_full_blocks() == 0 && qidx.n_blocks() == 0 && qidx.n_tokens() == 0);

    llama_free(ctx);
    llama_model_free(model_tgt);
    std::remove(tgt_path.c_str());
    std::printf("[PASS] test_kv_cache_edge_invalidation_and_synced_clip\n");
}

// ── Test 8: 128K-Context Latency & Memory Footprint Microbench ───────────────

void test_latency_microbench() {
    // Qwen3.5 / Qwen4 Full-Attn layer geometry at 128K context:
    //   n_tokens = 131072 (2048 blocks of 64), n_head_kv = 2, n_hd = 256, n_q_heads = 16, rot_n = 256.
    constexpr int32_t kBlkSize  = 64;
    constexpr int32_t kNBlocks  = 2048; // 128K tokens!
    constexpr int32_t kNTokens  = kNBlocks * kBlkSize;
    constexpr int32_t kNHeadKv  = 2;
    constexpr int32_t kNQHeads  = 16;
    constexpr int32_t kNHd      = 256;
    constexpr int32_t kKDim     = kNHeadKv * kNHd;

    llama_kv_block_index_config cfg;
    cfg.block_size   = kBlkSize;
    cfg.n_head_kv    = kNHeadKv;
    cfg.n_hd         = kNHd;
    cfg.attn_rot_k_n = kNHd;
    cfg.dtype        = LLAMA_KV_BLOCK_DTYPE_F16;
    cfg.score_mode   = LLAMA_KV_BLOCK_SCORE_QUEST;
    cfg.agg_mode     = LLAMA_KV_BLOCK_AGG_SOFTMAX;

    llama_kv_block_index idx(cfg);

    // Pre-generate 64 reusable K vectors and stream 128K tokens incrementally.
    const auto k_pool = make_rand((size_t) 64 * (size_t) kKDim, 8101, 1.0f);
    const auto t_app0 = std::chrono::steady_clock::now();
    for (int32_t i = 0; i < kNTokens; ++i) {
        CHECK(idx.append_token(i, k_pool.data() + (size_t) (i & 63) * (size_t) kKDim, i));
    }
    const auto t_app1 = std::chrono::steady_clock::now();
    const double append_us_per_tok =
            std::chrono::duration<double, std::micro>(t_app1 - t_app0).count() / (double) kNTokens;

    const auto q = make_rand((size_t) kNQHeads * (size_t) kNHd, 8102, 1.0f);
    std::vector<int32_t> out_slots;

    // Warmup
    CHECK(idx.select_top_blocks(q.data(), kNQHeads, 0, 64, 512, 1472, out_slots, /*q_already_rotated=*/ false));
    CHECK(out_slots.size() == 2048);

    constexpr int32_t kIters = 10;
    const auto t_sel0 = std::chrono::steady_clock::now();
    for (int32_t it = 0; it < kIters; ++it) {
        CHECK(idx.select_top_blocks(q.data(), kNQHeads, 0, 64, 512, 1472, out_slots, /*q_already_rotated=*/ false));
    }
    const auto t_sel1 = std::chrono::steady_clock::now();
    const double select_ms =
            std::chrono::duration<double, std::milli>(t_sel1 - t_sel0).count() / (double) kIters;
    const double mem_mib = (double) idx.memory_bytes() / (1024.0 * 1024.0);

    std::printf("[BENCH] 128K ctx (2048 blks x 64, nh_q=%d, nh_kv=%d, hd=%d, F16+FWHT): "
                "mem=%.2f MiB/layer | append=%.3f us/tok | select_top_blocks=%.3f ms/step\n",
                kNQHeads, kNHeadKv, kNHd, mem_mib, append_us_per_tok, select_ms);

    // Compact FP16 metadata for 128K context must stay well under 10 MiB/layer (~7.0 MiB expected).
    CHECK(mem_mib < 10.0);

#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_UNDEFINED__)
    // Generous non-ASan performance sanity ceiling (typical release ~1-4 ms on single CPU thread).
    CHECK(select_ms < 250.0);
#endif

    std::printf("[PASS] test_latency_microbench\n");
}

// ── Test 9: Fragmented Packed DMA Split, Cold-Start Chunking & Real KV Scenarios ──

void test_fragmented_dma_and_bounded_chunking() {
    // Use n_head=2, n_head_kv=2, n_hd=256 with F32 KV (row_nb = 2048 B):
    //   LLAMA_KV_SPAN_SPLIT_GAP_BYTES (128 KiB) => split_gap_rows = 64
    //   LLAMA_KV_SPAN_CHUNK_BYTES     (384 KiB) => chunk_rows     = 192 (3 blocks of 64)
    //   LLAMA_KV_SPAN_MAX_BUF_BYTES   (512 KiB) => max_buf_rows   = 256
    // This exercises every packed-split, gap-coalescing, dedup, and cold-chunking branch
    // on real llama_kv_cache states at n_ctx=1024 in milliseconds even under ASan+UBSan.
    constexpr int32_t kBigNHd   = 256;
    constexpr int32_t kBigNHead = 2;
    constexpr int32_t kBigKDim  = kNHeadKv * kBigNHd; // 512
    constexpr size_t  kRowNb    = (size_t) kBigKDim * sizeof(float); // 2048 B

    const std::string tgt_path = make_tmp_path("tgt_frag_chunk");
    write_minicpm5_target_gguf(tgt_path, GGML_TYPE_F32, 9301, kBigNHead, kBigNHd, kBigNHd);

    auto devs = cpu_only_devs();
    llama_model_params mp = llama_model_default_params();
    mp.devices = devs.data();
    llama_model * model = llama_model_load_from_file(tgt_path.c_str(), mp);
    CHECK(model != nullptr);

    auto decode_seq = [](llama_context * ctx, llama_seq_id sid, int32_t pos0, int32_t n_tok) {
        int32_t done = 0;
        while (done < n_tok) {
            const int32_t chunk = std::min<int32_t>(64, n_tok - done);
            llama_batch batch = llama_batch_init(chunk, 0, 1);
            batch.n_tokens = chunk;
            for (int32_t i = 0; i < chunk; ++i) {
                batch.token[i]     = (llama_token) ((pos0 + done + i) % (kNVocab - 4) + 3);
                batch.pos[i]       = pos0 + done + i;
                batch.n_seq_id[i]  = 1;
                batch.seq_id[i][0] = sid;
                batch.logits[i]    = (done + i + 1 == n_tok) ? 1 : 0;
            }
            CHECK(llama_decode(ctx, batch) == 0);
            llama_batch_free(batch);
            done += chunk;
        }
    };

    // Part A: Direct llama_kv_fetch_cell_span path-fingerprint checks + Context Shift wrap
    {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 1024;
        cp.n_batch         = 64;
        cp.n_threads       = 4;
        cp.n_threads_batch = 4;
        cp.type_k          = GGML_TYPE_F32;
        cp.type_v          = GGML_TYPE_F32;
        llama_context * ctx = llama_init_from_model(model, cp);
        CHECK(ctx != nullptr);

        llama_memory_t mem = llama_get_memory(ctx);
        const auto * kv = dynamic_cast<const llama_kv_cache *>(ctx->get_memory());
        CHECK(kv != nullptr);
        ggml_tensor * k_raw = kv->get_k_raw(5);
        CHECK(k_raw != nullptr && k_raw->nb[1] == kRowNb);

        // Decode 1023 tokens and stamp each cell c with deterministic marker value (float)(c + 1).
        decode_seq(ctx, 0, 0, 1023);
        for (int32_t c = 0; c < 1023; ++c) {
            std::vector<float> row((size_t) kBigKDim);
            for (int32_t d = 0; d < kBigKDim; ++d) {
                row[(size_t) d] = (float) (c + 1) + 0.001f * (float) d;
            }
            ggml_backend_tensor_set(k_raw, row.data(), (size_t) c * kRowNb, kRowNb);
        }

        // A1: Contiguous fast path -> packed=false, 1 call, exact bytes
        {
            std::vector<int32_t> c64(64);
            for (int32_t i = 0; i < 64; ++i) c64[(size_t) i] = 200 + i;
            std::vector<uint8_t> buf;
            const auto sp = llama_kv_fetch_cell_span(k_raw, 0, c64, 0, 64, kRowNb, buf);
            CHECK(!sp.packed);
            CHECK(sp.dma_calls == 1u);
            CHECK(sp.dma_bytes == 64u * kRowNb);
        }

        // A2: 2-run large gap (> 128 KiB) -> packed=true, 2 calls, exact 64*kRowNb bytes + parity
        {
            std::vector<int32_t> c_split;
            for (int32_t i = 960; i < 992; ++i) c_split.push_back(i);
            for (int32_t i = 10;  i < 42;  ++i) c_split.push_back(i);
            std::vector<uint8_t> buf;
            const auto sp = llama_kv_fetch_cell_span(k_raw, 0, c_split, 0, 64, kRowNb, buf);
            CHECK(sp.packed);
            CHECK(sp.dma_calls == 2u);
            CHECK(sp.dma_bytes == 64u * kRowNb);
            CHECK(buf.capacity() <= LLAMA_KV_SPAN_MAX_BUF_BYTES);
            for (int32_t i = 0; i < 64; ++i) {
                const float * got = reinterpret_cast<const float *>(sp.row_ptr(buf, c_split, i, kRowNb));
                CHECK(std::fabs(got[0] - (float) (c_split[(size_t) i] + 1)) < 1e-6f);
                CHECK(std::fabs(got[kBigKDim - 1] - ((float) (c_split[(size_t) i] + 1) + 0.001f * (float) (kBigKDim - 1))) < 1e-5f);
            }
        }

        // A3: Small gaps (<= 128 KiB) coalesce into 1 run inside packed mode without RPC blowup
        {
            std::vector<int32_t> c_small;
            for (int32_t i = 0; i < 16; ++i) c_small.push_back(i * 10); // span=151 > cnt+64=80, each gap=9 <= 64
            std::vector<uint8_t> buf;
            const auto sp = llama_kv_fetch_cell_span(k_raw, 0, c_small, 0, 16, kRowNb, buf);
            CHECK(sp.packed);
            CHECK(sp.dma_calls == 1u);
            CHECK(sp.dma_bytes == 151u * kRowNb);
            for (int32_t i = 0; i < 16; ++i) {
                const float * got = reinterpret_cast<const float *>(sp.row_ptr(buf, c_small, i, kRowNb));
                CHECK(std::fabs(got[0] - (float) (c_small[(size_t) i] + 1)) < 1e-6f);
            }
        }

        // A4: Duplicate cell IDs across a large split gap are deduplicated
        {
            std::vector<int32_t> c_dup = { 5, 900, 5, 900, 5, 900 };
            std::vector<uint8_t> buf;
            const auto sp = llama_kv_fetch_cell_span(k_raw, 0, c_dup, 0, (int32_t) c_dup.size(), kRowNb, buf);
            CHECK(sp.packed);
            CHECK(sp.dma_calls == 2u);
            CHECK(sp.dma_bytes == 2u * kRowNb);
            for (int32_t i = 0; i < (int32_t) c_dup.size(); ++i) {
                const float * got = reinterpret_cast<const float *>(sp.row_ptr(buf, c_dup, i, kRowNb));
                CHECK(std::fabs(got[0] - (float) (c_dup[(size_t) i] + 1)) < 1e-6f);
            }
        }

        // A5: Adversarial singletons spaced at exactly split_gap_rows (64 rows = 128 KiB):
        //     dead-row budget caps total raw_buf <= LLAMA_KV_SPAN_MAX_BUF_BYTES (512 KiB).
        {
            std::vector<int32_t> c_adv;
            for (int32_t i = 0; i < 15; ++i) c_adv.push_back(i * 65); // 0, 65, 130, ..., 910 (span=911 > 256)
            std::vector<uint8_t> buf;
            const auto sp = llama_kv_fetch_cell_span(k_raw, 0, c_adv, 0, (int32_t) c_adv.size(), kRowNb, buf);
            CHECK(sp.packed);
            CHECK(buf.capacity() <= LLAMA_KV_SPAN_MAX_BUF_BYTES);
            CHECK(sp.dma_bytes   <= LLAMA_KV_SPAN_MAX_BUF_BYTES);
            for (int32_t i = 0; i < (int32_t) c_adv.size(); ++i) {
                const float * got = reinterpret_cast<const float *>(sp.row_ptr(buf, c_adv, i, kRowNb));
                CHECK(std::fabs(got[0] - (float) (c_adv[(size_t) i] + 1)) < 1e-6f);
            }
        }

        // A6: Long cold start (N=1023, 2.0 MiB raw K > 512 KiB cap) streams in bounded chunks
        //     so memory_bytes() stays bounded instead of pinning 2.0 MiB in raw_k_buf_.
        llama_kv_block_index_config cfg;
        cfg.block_size = 64;
        cfg.n_head_kv  = kNHeadKv;
        cfg.n_hd       = kBigNHd;
        cfg.dtype      = LLAMA_KV_BLOCK_DTYPE_F32;
        llama_kv_block_index qidx(cfg);

        std::vector<int32_t> cells;
        kv->get_seq_cells(0, cells);
        CHECK(cells.size() == 1023u);
        CHECK(qidx.sync_from_kv_cache(kv, 5, 0, 0, cells, /*k_sink=*/ 64, /*w_loc=*/ 64, 1022));
        CHECK(!qidx.last_sync_was_warm_hit());
        // Raw KV is 1023 * 2048 B = 2046 KiB, but chunked scratch is <= 512 KiB (+ ~140 KiB F32 block metadata).
        CHECK(qidx.memory_bytes() < 750u * 1024u);
        // Verify chunked closed-block envelope matches exact analytical values for block 5 ([384..447]).
        std::vector<float> mn, mx, me;
        CHECK(qidx.get_block_envelope_f32(5, mn, mx, me));
        CHECK(std::fabs(mn[0] - 385.0f) < 1e-4f);
        CHECK(std::fabs(mx[0] - 448.0f) < 1e-4f);
        CHECK(std::fabs(me[0] - 416.5f) < 1e-3f);

        // A7: Real single-sequence Context Shift wrap -> find_slot wraps head to cell 64!
        CHECK(llama_memory_seq_rm(mem, 0, 64, 64 + 512));
        llama_memory_seq_add(mem, 0, 64 + 512, -1, -512);
        int32_t next_pos = 1023 - 512; // 511
        decode_seq(ctx, 0, next_pos++, 1);
        kv->get_seq_cells(0, cells);
        CHECK(cells.back() == 64); // real find_slot ring wrap!
        CHECK(cells[cells.size() - 2] == 1022);
        // Cold rebuild after shift, then 2 real WARM decode steps while loc64 straddles [960..1022, 64..66]
        CHECK(qidx.sync_from_kv_cache(kv, 5, 0, 0, cells, /*k_sink=*/ 64, /*w_loc=*/ 64, next_pos - 1));
        CHECK(!qidx.last_sync_was_warm_hit());
        for (int step = 0; step < 2; ++step) {
            decode_seq(ctx, 0, next_pos++, 1);
            kv->get_seq_cells(0, cells);
            CHECK(qidx.sync_from_kv_cache(kv, 5, 0, 0, cells, /*k_sink=*/ 64, /*w_loc=*/ 64, next_pos - 1));
            CHECK(qidx.last_sync_was_warm_hit());
            // Without split, loc64 span [64..1022] transfers 959 * kRowNb = 1918 KiB;
            // with split, mid (<64 rows) + loc (64 rows in 2 runs) stays <= 130 * kRowNb!
            CHECK(qidx.last_sync_dma_bytes() <= 130u * kRowNb);
            CHECK(qidx.last_sync_dma_calls() <= 4u);
        }
        qidx.reset();
        CHECK(qidx.memory_bytes() == 0u);
        llama_free(ctx);
    }

    // Part B: Real multi-slot kv_unified=true (llama-server default) across another slot's KV gap
    {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 1024;
        cp.n_batch         = 64;
        cp.n_seq_max       = 2;
        cp.kv_unified      = true;
        cp.n_threads       = 4;
        cp.n_threads_batch = 4;
        cp.type_k          = GGML_TYPE_F32;
        cp.type_v          = GGML_TYPE_F32;
        llama_context * ctx = llama_init_from_model(model, cp);
        CHECK(ctx != nullptr);

        const auto * kv = dynamic_cast<const llama_kv_cache *>(ctx->get_memory());
        CHECK(kv != nullptr);

        // Slot 0 prefills 256 cells [0..255], Slot 1 prefills 640 cells [256..895],
        // then Slot 0 decodes at cell 896 -> loc64 straddles a 640-cell (1.28 MiB) gap!
        decode_seq(ctx, 0, 0, 256);
        decode_seq(ctx, 1, 0, 640);
        int32_t s0_pos = 256;
        decode_seq(ctx, 0, s0_pos++, 1);

        std::vector<int32_t> cells0;
        kv->get_seq_cells(0, cells0);
        CHECK(cells0.size() == 257u);
        CHECK(cells0[255] == 255 && cells0[256] == 896);

        llama_kv_block_index_config cfg;
        cfg.block_size = 64;
        cfg.n_head_kv  = kNHeadKv;
        cfg.n_hd       = kBigNHd;
        cfg.dtype      = LLAMA_KV_BLOCK_DTYPE_F16;
        llama_kv_block_index qidx(cfg);

        CHECK(qidx.sync_from_kv_cache(kv, 5, 0, 0, cells0, /*k_sink=*/ 64, /*w_loc=*/ 64, s0_pos - 1));
        decode_seq(ctx, 0, s0_pos++, 1);
        kv->get_seq_cells(0, cells0);
        CHECK(qidx.sync_from_kv_cache(kv, 5, 0, 0, cells0, /*k_sink=*/ 64, /*w_loc=*/ 64, s0_pos - 1));
        CHECK(qidx.last_sync_was_warm_hit());
        // Without split, loc64 span [194..897] transfers 704 * kRowNb = 1408 KiB (all of Slot 1's KV!);
        // with split, mid + loc transfers <= 130 * kRowNb!
        CHECK(qidx.last_sync_dma_bytes() <= 130u * kRowNb);
        CHECK(qidx.last_sync_dma_calls() <= 4u);
        CHECK(qidx.memory_bytes() <= LLAMA_KV_SPAN_MAX_BUF_BYTES + 128u * 1024u);

        qidx.reset();
        CHECK(qidx.memory_bytes() == 0u);
        llama_free(ctx);
    }

    llama_model_free(model);
    std::remove(tgt_path.c_str());
    std::printf("[PASS] test_fragmented_dma_and_bounded_chunking\n");
}

} // namespace

int main() {
    llama_backend_init();

    test_outward_fp16_envelope_soundness();
    test_needle_in_haystack_recall();
    test_fwht_rotated_domain_invariance();
    test_incremental_append_and_exact_rollback();
    test_dspine_quest_mode4_mode5_and_edit_gen();
    test_dspine_quest_hadamard_rotated_q8_kv();
    test_simd_unaligned_head_dim_parity();
    test_kv_cache_edge_invalidation_and_synced_clip();
    test_latency_microbench();
    test_fragmented_dma_and_bounded_chunking();

    llama_backend_free();
    std::printf("ALL test-kv-block-index TESTS PASSED\n");
    return 0;
}
