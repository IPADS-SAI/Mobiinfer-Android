#include "moe-memory-fixture.h"
#include "moe_qwen3_static.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        ++g_fail; \
    } else { \
        ++g_pass; \
    } \
} while (0)

static constexpr int64_t kMiB = 1024LL * 1024LL;
static constexpr int64_t kGiB = 1024LL * kMiB;
static constexpr int64_t kDecMB = 1000000LL;

static MoeMemoryProbe make_qwen4_q2k(int budget_mb, int64_t ram_gb, bool elastic, bool eager_mm = false) {
    MoeMemoryProbe p{};
    p.budget_mb = budget_mb;
    p.phys_ram_bytes = ram_gb * kGiB;
    p.n_active_layers = 40;
    p.n_expert = 256;
    p.n_expert_used = 8;
    p.layer0_bytes = 264241152LL;           // 252 MiB
    p.total_expert_bytes = 40LL * p.layer0_bytes;
    p.dense_bytes = 13089000096LL;          // unstripped GGUF on disk (experts embedded)
    p.draft_bytes = 233599104LL;            // DFlash2 Q4_0
    p.mmproj_bytes = 899283168LL;           // f16 mmproj
    p.draft_n_max = 5;
    p.is_qwen4 = true;
    p.eager_mmproj = eager_mm;
    p.phase_reuse = true;
    p.chunk_paging = elastic;
    return p;
}

static MoeMemoryProbe make_qwen4_q3k(int budget_mb, int64_t ram_gb, bool elastic) {
    MoeMemoryProbe p = make_qwen4_q2k(budget_mb, ram_gb, elastic);
    p.layer0_bytes = 402653184LL;           // 384 MiB
    p.total_expert_bytes = 40LL * p.layer0_bytes;
    p.draft_bytes = 431124608LL;            // DFlash2 Q8_0
    p.draft_n_max = 3;
    return p;
}

static MoeMemoryProbe make_qwen35(int budget_mb, int64_t ram_gb, int64_t l0_bytes,
                                  int64_t dense_bytes, bool elastic, bool eager_mm = false) {
    MoeMemoryProbe p{};
    p.budget_mb = budget_mb;
    p.phys_ram_bytes = ram_gb * kGiB;
    p.n_active_layers = 40;                 // 41 files on disk; 40 active MoE blocks + 1 MTP
    p.n_expert = 256;
    p.n_expert_used = 8;
    p.layer0_bytes = l0_bytes;
    p.total_expert_bytes = 40LL * l0_bytes;
    p.dense_bytes = dense_bytes;
    p.draft_bytes = 421060064LL;            // DFlash Q8_0
    p.mmproj_bytes = 614194656LL;           // Q8_0 mmproj
    p.draft_n_max = 5;
    p.is_qwen4 = false;
    p.eager_mmproj = eager_mm;
    p.phase_reuse = true;
    p.chunk_paging = elastic;
    return p;
}

static MoeMemoryProbe make_minicpm_q2k(int budget_mb, int64_t ram_gb, bool elastic) {
    MoeMemoryProbe p{};
    p.budget_mb = budget_mb;
    p.phys_ram_bytes = ram_gb * kGiB;
    p.n_active_layers = 40;
    p.n_expert = 256;
    p.n_expert_used = 8;
    p.layer0_bytes = 264241152LL;
    p.total_expert_bytes = 40LL * p.layer0_bytes;
    p.dense_bytes = 1279001312LL;
    p.draft_bytes = 237005120LL;
    p.mmproj_bytes = 0;
    p.draft_n_max = 3;
    p.is_qwen4 = false;
    p.eager_mmproj = false;
    p.phase_reuse = true;
    p.chunk_paging = elastic;
    return p;
}

static MoeMemoryProbe make_minicpm_q3(int budget_mb, int64_t ram_gb, bool elastic, bool eager_mm = false) {
    MoeMemoryProbe p{};
    p.budget_mb = budget_mb;
    p.phys_ram_bytes = ram_gb * kGiB;
    p.n_active_layers = 40;
    p.n_expert = 256;
    p.n_expert_used = 8;
    p.layer0_bytes = 402653184LL;
    p.total_expert_bytes = 40LL * p.layer0_bytes;
    p.dense_bytes = 1662732800LL;
    p.draft_bytes = 424573248LL;
    p.mmproj_bytes = 1121568224LL;
    p.draft_n_max = 3;
    p.is_qwen4 = false;
    p.eager_mmproj = eager_mm;
    p.phase_reuse = true;
    p.chunk_paging = elastic;
    return p;
}

static void test_16g_verified_profiles() {
    // Qwen4 Q2_K non-elastic: account for u1024 within the same 10.2 GB budget.
    {
        const auto plan = moe_plan_memory(make_qwen4_q2k(10200, 16, /*elastic=*/false));
        CHECK(plan.total_slots == 160,
              "Qwen4 Q2_K 16G OOB total=%d", plan.total_slots);
        CHECK(plan.prefetch == 12 && plan.cache_slots == plan.total_slots - 12,
              "Qwen4 Q2_K 16G OOB cache=%d pf=%d", plan.cache_slots, plan.prefetch);
        CHECK(plan.ubatch == 1024 && plan.batch == 1024 && plan.prefill_banks == 2,
              "Qwen4 Q2_K 16G OOB ubatch=%d batch=%d banks=%d", plan.ubatch, plan.batch, plan.prefill_banks);
        CHECK(plan.estimated_bytes <= 10200LL * kDecMB,
              "Qwen4 Q2_K 16G OOB within decimal 10.2 GB");
    }

    // Qwen4 Q2_K elastic: unlocks u1024/b1024/pb2 with elastic compute buffer (256-tok
    // permanent reserve + temporary chunk borrow on >256-tok bursts) ->
    // decimal 10.2 GB yields W=172 (156+16), K=4x43, 2 base + 2 growth (3.39 GiB reclaimable)
    {
        const auto plan = moe_plan_memory(make_qwen4_q2k(10200, 16, /*elastic=*/true));
        CHECK(plan.total_slots >= 164 && plan.total_slots <= 176,
              "Qwen4 Q2_K 16G elastic total=%d", plan.total_slots);
        CHECK(plan.prefetch == 16 && plan.cache_slots == plan.total_slots - 16,
              "Qwen4 Q2_K 16G elastic cache=%d pf=%d", plan.cache_slots, plan.prefetch);
        CHECK(plan.ubatch == 1024 && plan.batch == 1024 && plan.prefill_banks == 2,
              "Qwen4 Q2_K elastic u=%d b=%d banks=%d", plan.ubatch, plan.batch, plan.prefill_banks);
        CHECK(plan.chunk.k == 4 && plan.chunk.base_chunks == 2 && plan.chunk.total_slots == plan.total_slots,
              "Qwen4 Q2_K elastic chunk K=%d cs=%d base=%d",
              plan.chunk.k, plan.chunk.chunk_slots, plan.chunk.base_chunks);
        CHECK(plan.estimated_bytes <= 10200LL * kDecMB,
              "Qwen4 Q2_K elastic within decimal 10.2 GB");
    }

    // Qwen3.5 Q2_K elastic: decimal 10.2 GB promotes to ubatch=256 (text) and yields W=144..160
    {
        const auto plan = moe_plan_memory(make_qwen35(10200, 16, 310378496LL, 1295504224LL, /*elastic=*/true));
        CHECK(plan.ubatch == 256 && plan.batch == 512 && plan.prefill_banks == 1,
              "Qwen3.5 Q2_K 16G elastic u=%d b=%d banks=%d", plan.ubatch, plan.batch, plan.prefill_banks);
        CHECK(plan.total_slots >= 144 && plan.total_slots <= 160,
              "Qwen3.5 Q2_K 16G elastic total=%d", plan.total_slots);
        CHECK(plan.prefetch == 12 && plan.cache_slots == plan.total_slots - 12,
              "Qwen3.5 Q2_K 16G elastic cache=%d pf=%d", plan.cache_slots, plan.prefetch);
        CHECK(plan.chunk.k == 4 && plan.chunk.base_chunks == 2 && plan.chunk.total_slots == plan.total_slots,
              "Qwen3.5 Q2_K elastic chunk K=%d cs=%d base=%d",
              plan.chunk.k, plan.chunk.chunk_slots, plan.chunk.base_chunks);
        CHECK(plan.estimated_bytes <= 10200LL * kDecMB,
              "Qwen3.5 Q2_K elastic within decimal 10.2 GB");
        // Tight budget (<8 GB) and eager vision stay at ubatch=128
        const auto tight = moe_plan_memory(make_qwen35(7200, 16, 310378496LL, 1295504224LL, true));
        const auto vis   = moe_plan_memory(make_qwen35(10200, 16, 310378496LL, 1295504224LL, true, /*eager_mm=*/true));
        CHECK(tight.ubatch == 128 && vis.ubatch == 128,
              "Qwen3.5 Q2_K tight/vision ubatch=%d/%d (expected 128/128)", tight.ubatch, vis.ubatch);
    }

    // Quantization ordering on 16 GB (Q2_K > Q3_K_M > Q4_K_M) for Qwen3.5
    {
        const auto q2 = moe_plan_memory(make_qwen35(10200, 16, 310378496LL, 1295504224LL, true));
        const auto q3 = moe_plan_memory(make_qwen35(10200, 16, 430000000LL, 1550000000LL, true));
        const auto q4 = moe_plan_memory(make_qwen35(10200, 16, 545000000LL, 1800000000LL, true));
        CHECK(q2.total_slots > q3.total_slots && q3.total_slots > q4.total_slots,
              "16G quant ordering: Q2=%d > Q3=%d > Q4=%d", q2.total_slots, q3.total_slots, q4.total_slots);
        CHECK(q3.chunk.k == 4 && q4.chunk.k == 4,
              "16G Q3/Q4 valid K=4 chunks (Q3 K=%d, Q4 K=%d)", q3.chunk.k, q4.chunk.k);
        CHECK(q4.estimated_bytes <= 10200LL * kDecMB,
              "16G Q4_K_M fits decimal 10.2 GB (est=%.2f GB)", q4.estimated_bytes / 1e9);
    }

    // MiniCPM-4.7 Q2_K & Q3
    {
        const auto q2 = moe_plan_memory(make_minicpm_q2k(10200, 16, true));
        const auto q3_txt = moe_plan_memory(make_minicpm_q3(10200, 16, true, false));
        const auto q3_vis = moe_plan_memory(make_minicpm_q3(10200, 16, true, true));
        CHECK(q2.total_slots >= 176 && q2.chunk.k == 4,
              "MiniCPM Q2_K 16G total=%d K=%d", q2.total_slots, q2.chunk.k);
        CHECK(q3_txt.total_slots > q3_vis.total_slots,
              "MiniCPM Q3 text (%d) > vision (%d)", q3_txt.total_slots, q3_vis.total_slots);
        CHECK(q3_vis.chunk.k == 4 && q3_vis.estimated_bytes <= 10200LL * kDecMB,
              "MiniCPM Q3 vision K=%d within decimal 10.2 GB", q3_vis.chunk.k);
    }

    // Qwen4 Q3_K 16G elastic: unlocks u512/b1024/pb2 with elastic compute -> K=4, ~3.0 GiB reclaimable
    {
        const auto q3 = moe_plan_memory(make_qwen4_q3k(10200, 16, true));
        CHECK(q3.ubatch == 512 && q3.batch == 1024 && q3.prefill_banks == 2 &&
              q3.total_slots >= 96 && q3.total_slots <= 112 && q3.chunk.k == 4 && q3.chunk.base_chunks == 2,
              "Qwen4 Q3_K 16G u=%d b=%d banks=%d total=%d K=%d base=%d",
              q3.ubatch, q3.batch, q3.prefill_banks, q3.total_slots, q3.chunk.k, q3.chunk.base_chunks);
        CHECK(q3.estimated_bytes <= 10200LL * kDecMB, "Qwen4 Q3_K 16G within decimal 10.2 GB");
    }
}

static void test_12g_and_low_budgets() {
    // 12 GB default (8500 MB) across Q2_K / Q3_K_M / Q4_K_M
    const auto q4_q2  = moe_plan_memory(make_qwen4_q2k(8500, 12, true));
    const auto q4_q3  = moe_plan_memory(make_qwen4_q3k(8500, 12, true));
    const auto q35_q2 = moe_plan_memory(make_qwen35(8500, 12, 310378496LL, 1295504224LL, true));
    const auto q35_q3 = moe_plan_memory(make_qwen35(8500, 12, 430000000LL, 1550000000LL, true));
    const auto q35_q4 = moe_plan_memory(make_qwen35(8500, 12, 545000000LL, 1800000000LL, true));

    CHECK(q4_q2.ubatch == 512 && q4_q2.batch == 1024 && q4_q2.prefill_banks == 2 &&
          q4_q2.total_slots >= 124 && q4_q2.chunk.k == 4,
          "12G Qwen4 Q2_K elastic u=%d b=%d banks=%d total=%d K=%d",
          q4_q2.ubatch, q4_q2.batch, q4_q2.prefill_banks, q4_q2.total_slots, q4_q2.chunk.k);
    CHECK(q4_q3.ubatch == 512 && q4_q3.batch == 1024 && q4_q3.prefill_banks == 2 &&
          q4_q3.total_slots >= 72 && q4_q3.chunk.k == 4,
          "12G Qwen4 Q3_K elastic u=%d b=%d banks=%d total=%d K=%d",
          q4_q3.ubatch, q4_q3.batch, q4_q3.prefill_banks, q4_q3.total_slots, q4_q3.chunk.k);

    // Mid-budget elastic Qwen4 (6000..9700 MB) keeps u512/b1024/2-bank floor while
    // < 6000 MB stays at u128/b256/1-bank and high-budget 16G stays at u1024.
    {
        for (int b_mid : { 6000, 7600, 9700 }) {
            const auto pm = moe_plan_memory(make_qwen4_q2k(b_mid, 16, /*elastic=*/true));
            CHECK(pm.ubatch == 512 && pm.batch == 1024 && pm.prefill_banks == 2 &&
                  pm.elastic_compute_cap == 256 && pm.estimated_bytes <= (int64_t) b_mid * kDecMB,
                  "mid-budget elastic %dMB keeps u512/b1024/pb2 (got u=%d b=%d banks=%d ec=%d est=%.2fGB)",
                  b_mid, pm.ubatch, pm.batch, pm.prefill_banks, pm.elastic_compute_cap, pm.estimated_bytes / 1e9);
        }
        const auto p_low = moe_plan_memory(make_qwen4_q2k(5800, 8, /*elastic=*/true));
        CHECK(p_low.ubatch == 128 && p_low.batch == 256 && p_low.prefill_banks == 1,
              "sub-6GB elastic 5800MB stays safe at u128/b256/pb1 (got u=%d b=%d banks=%d)",
              p_low.ubatch, p_low.batch, p_low.prefill_banks);
        const auto p_non_el = moe_plan_memory(make_qwen4_q2k(7600, 16, /*elastic=*/false));
        CHECK(p_non_el.ubatch == 128 && p_non_el.prefill_banks == 1,
              "non-elastic 7600MB keeps u128/pb1 (got u=%d banks=%d)", p_non_el.ubatch, p_non_el.prefill_banks);

        // 12 GB non-elastic phase_reuse=1 Qwen4 Q3_K (e.g. Hexagon v79, 8000..8500 MB)
        // unlocks u512/b1024/pb2 + pf=8 lookahead prefetch at W>=64 while staying within budget.
        for (int b12 : { 8000, 8500 }) {
            auto p_v79 = make_qwen4_q3k(b12, 12, /*elastic=*/false);
            p_v79.phase_reuse = true;
            p_v79.draft_n_max = 6;
            const auto plan_v79 = moe_plan_memory(p_v79);
            CHECK(plan_v79.ubatch == 512 && plan_v79.batch == 1024 && plan_v79.prefill_banks == 2,
                  "12G phase_reuse Q3_K %dMB unlocks u512/b1024/pb2 (got u=%d b=%d pb=%d)",
                  b12, plan_v79.ubatch, plan_v79.batch, plan_v79.prefill_banks);
            CHECK(plan_v79.total_slots >= 64 && plan_v79.prefetch == 8 &&
                  plan_v79.cache_slots == plan_v79.total_slots - 8,
                  "12G phase_reuse Q3_K %dMB enables pf=8 at W=%d (cache=%d pf=%d)",
                  b12, plan_v79.total_slots, plan_v79.cache_slots, plan_v79.prefetch);
            CHECK(plan_v79.estimated_bytes <= (int64_t) b12 * kDecMB,
                  "12G phase_reuse Q3_K %dMB fits budget (est=%.2fGB)",
                  b12, plan_v79.estimated_bytes / 1e9);
        }
        auto p_v79_vis = make_qwen4_q3k(8500, 12, /*elastic=*/false);
        p_v79_vis.phase_reuse = true;
        p_v79_vis.eager_mmproj = true;
        const auto plan_v79_vis = moe_plan_memory(p_v79_vis);
        CHECK(plan_v79_vis.ubatch == 128 && plan_v79_vis.prefill_banks == 1,
              "12G phase_reuse Q3_K eager vision stays safe at u128/pb1 (got u=%d pb=%d)",
              plan_v79_vis.ubatch, plan_v79_vis.prefill_banks);
    }
    CHECK(q35_q2.total_slots > q35_q3.total_slots && q35_q3.total_slots > q35_q4.total_slots,
          "12G Qwen3.5 ordering: Q2=%d > Q3=%d > Q4=%d",
          q35_q2.total_slots, q35_q3.total_slots, q35_q4.total_slots);
    CHECK(q35_q4.estimated_bytes <= 8500LL * kDecMB, "12G Qwen3.5 Q4_K_M within decimal 8.5 GB");

    // Low budget sweep (5200..7000 MB) must never throw or return invalid chunk geometry
    for (int b = 5200; b <= 7000; b += 300) {
        for (const auto & p : {
                make_qwen4_q2k(b, 8, true),
                make_qwen4_q3k(b, 8, true),
                make_qwen35(b, 8, 310378496LL, 1295504224LL, true),
                make_qwen35(b, 8, 545000000LL, 1800000000LL, true),
                make_minicpm_q2k(b, 8, true),
            }) {
            const auto plan = moe_plan_memory(p);
            CHECK(plan.cache_slots >= 8, "low budget %d cache_slots=%d >= 8", b, plan.cache_slots);
            CHECK(plan.total_slots == plan.cache_slots + plan.prefetch, "total == cache + pf");
            if (plan.chunk.k > 0) {
                CHECK(plan.chunk.base_chunks < plan.chunk.k,
                      "chunk base=%d < k=%d", plan.chunk.base_chunks, plan.chunk.k);
                CHECK(plan.chunk.total_slots == plan.total_slots,
                      "chunk total=%d == plan total=%d", plan.chunk.total_slots, plan.total_slots);
            }
        }
    }
}

static void test_vision_prewarm_headroom() {
    CHECK(moe_mmproj_low_watermark_mib(256, false) == 1856 &&
          moe_mmproj_low_watermark_mib(256, true) == 2048,
          "small projectors retain the initial and CPU retry floors");
    CHECK(moe_mmproj_low_watermark_mib(768, false) == 2176 &&
          moe_mmproj_low_watermark_mib(768, true) == 2560,
          "projector size increases the initial and CPU retry watermarks");

    // A 468 MiB projector needs 1876 MiB, above the routine shrink watermark.
    const int32_t low = moe_mmproj_low_watermark_mib(468, false);
    CHECK(low == 1876, "urgent demand low watermark");
    const auto attempt = [&](int before, int after, bool elastic, bool should_reclaim) {
        int reads = 0;
        int reclaims = 0;
        const bool allowed = moe_can_prewarm_mmproj(low, elastic,
            [&] { return ++reads == 1 ? before : after; },
            [&](int32_t target) {
                ++reclaims;
                CHECK(target == low, "reclaim to the actual projector watermark");
            });
        CHECK(reclaims == int(should_reclaim), "unexpected reclaim count for %d MiB", before);
        CHECK(reads == 1 + reclaims, "sample once and after each reclaim");
        return allowed;
    };
    CHECK(!attempt(-1, 1876, true, false), "unknown memory skips optional work");
    CHECK(!attempt(1023, 1876, true, false), "no reclaim below the picker floor");
    CHECK(!attempt(1272, 1876, false, false), "no reclaim on a fixed window");
    CHECK(!attempt(1272, 1272, true, true), "no growth available");
    CHECK(!attempt(1272, 1875, true, true), "partial reclaim leaves insufficient room");
    CHECK(!attempt(1272, -1, true, true), "unknown memory after reclaim");
    CHECK(attempt(1272, 1876, true, true), "safe growth reclaim meets the watermark");
    CHECK(attempt(1024, 2000, true, true), "exact picker floor permits a reclaim");
    CHECK(attempt(1876, -1, false, false), "enough headroom needs no reclaim");
}

static void test_vision_stepdown_and_context_scaling() {
    // Vision reload steps down cleanly and keeps chunk geometry aligned:
    // At 10.2 GB 16G, Qwen4 vision steps down u1024/pb2 -> u256/pb1 for mmproj headroom;
    // at 8.5 GB (fixed u256), vision strictly shrinks the decode window.
    const auto q4_txt = moe_plan_memory(make_qwen4_q2k(10200, 16, true, false));
    const auto q4_vis = moe_plan_memory(make_qwen4_q2k(10200, 16, true, true));
    CHECK(q4_txt.ubatch == 1024 && q4_txt.prefill_banks == 2 &&
          q4_vis.ubatch == 256 && q4_vis.prefill_banks == 1,
          "Qwen4 vision step-down u=%d->%d banks=%d->%d",
          q4_txt.ubatch, q4_vis.ubatch, q4_txt.prefill_banks, q4_vis.prefill_banks);
    CHECK(q4_vis.total_slots < q4_txt.total_slots &&
          q4_vis.chunk.k == 4 && q4_vis.chunk.total_slots == q4_vis.total_slots &&
          q4_vis.estimated_bytes <= 10200LL * kDecMB,
          "Qwen4 vision aligned K=%d total=%d < text=%d est=%.2f GB",
          q4_vis.chunk.k, q4_vis.total_slots, q4_txt.total_slots, q4_vis.estimated_bytes / 1e9);
    const auto q4_txt_85 = moe_plan_memory(make_qwen4_q2k(8500, 12, true, false));
    const auto q4_vis_85 = moe_plan_memory(make_qwen4_q2k(8500, 12, true, true));
    CHECK(q4_vis_85.total_slots < q4_txt_85.total_slots && q4_vis_85.chunk.k == 4,
          "Qwen4 8.5G vision (%d, K=%d) < text (%d)",
          q4_vis_85.total_slots, q4_vis_85.chunk.k, q4_txt_85.total_slots);

    const auto q35_txt = moe_plan_memory(make_qwen35(10200, 16, 310378496LL, 1295504224LL, true, false));
    const auto q35_vis = moe_plan_memory(make_qwen35(10200, 16, 310378496LL, 1295504224LL, true, true));
    CHECK(q35_vis.total_slots < q35_txt.total_slots && q35_vis.chunk.k == 4,
          "Qwen3.5 vision (%d, K=%d) < text (%d)", q35_vis.total_slots, q35_vis.chunk.k, q35_txt.total_slots);

    // Larger context (8192 / 16384 / 32768 vs 4096) shrinks window cleanly to cover extra KV cache
    {
        auto p4k  = make_qwen35(10200, 16, 310378496LL, 1295504224LL, true);
        auto p8k  = p4k;  p8k.context_size  = 8192;
        auto p16k_f16 = p4k; p16k_f16.context_size = 16384; p16k_f16.kv_q8_0 = false;
        auto p16k_q8  = p4k; p16k_q8.context_size  = 16384; p16k_q8.kv_q8_0  = true;
        auto p32k_q8  = p4k; p32k_q8.context_size  = 32768; p32k_q8.kv_q8_0  = true;

        const auto plan4k      = moe_plan_memory(p4k);
        const auto plan8k      = moe_plan_memory(p8k);
        const auto plan16k_f16 = moe_plan_memory(p16k_f16);
        const auto plan16k_q8  = moe_plan_memory(p16k_q8);
        const auto plan32k_q8  = moe_plan_memory(p32k_q8);

        CHECK(plan4k.extra_ctx_bytes == 0, "4k ctx has 0 extra_ctx_bytes");
        CHECK(plan8k.extra_ctx_bytes > 0 && plan8k.fixed_bytes > plan4k.fixed_bytes,
              "8k ctx reserves extra KV bytes (%.1f MiB)", plan8k.extra_ctx_bytes / (double) kMiB);
        CHECK(plan16k_f16.fixed_bytes > plan8k.fixed_bytes, "16k F16 reserves more than 8k");
        CHECK(plan16k_q8.extra_ctx_bytes < plan16k_f16.extra_ctx_bytes,
              "16k Q8_0 (%.1f MiB) < 16k F16 (%.1f MiB)",
              plan16k_q8.extra_ctx_bytes / (double) kMiB, plan16k_f16.extra_ctx_bytes / (double) kMiB);
        CHECK(plan16k_q8.total_slots >= plan16k_f16.total_slots,
              "16k Q8_0 slots (%d) >= 16k F16 slots (%d)", plan16k_q8.total_slots, plan16k_f16.total_slots);
        CHECK(plan16k_f16.total_slots < plan4k.total_slots,
              "16k ctx total=%d < 4k ctx total=%d", plan16k_f16.total_slots, plan4k.total_slots);
        CHECK(plan32k_q8.fixed_bytes > plan16k_q8.fixed_bytes && plan32k_q8.total_slots < plan4k.total_slots,
              "32k Q8_0 total=%d < 4k total=%d", plan32k_q8.total_slots, plan4k.total_slots);
        CHECK(plan32k_q8.chunk.k == 4 && plan32k_q8.total_slots >= 132 && plan32k_q8.estimated_bytes <= 10200LL * kDecMB,
              "Qwen3.5 Q2_K 16G 32k Q8_0 stays K=4 W=%d est=%.2fGB",
              plan32k_q8.total_slots, plan32k_q8.estimated_bytes / 1e9);
    }

    // Exact per-token KV math and auto Q8_0 KV policy
    {
        CHECK(!moe_should_use_q8_kv(4096, false),  "4k stays F16");
        CHECK(!moe_should_use_q8_kv(7168, false),  "sub-8k stays F16");
        CHECK(moe_should_use_q8_kv(8192, false),   "8k uses Q8_0 KV");
        CHECK(moe_should_use_q8_kv(16384, false),  "16k uses Q8_0 KV");
        CHECK(moe_should_use_q8_kv(32768, false),  "32k uses Q8_0 KV");
        CHECK(!moe_should_use_q8_kv(8192, true),   "low_vmem 8k stays F16");
        CHECK(!moe_should_use_q8_kv(16384, true),  "low_vmem never enables Q8_0 KV");
        CHECK(!moe_should_use_q8_kv(2048, false, /*is_minicpm5=*/true), "MiniCPM5 2k stays F16");
        CHECK(moe_should_use_q8_kv(4096, false, /*is_minicpm5=*/true),  "MiniCPM5 4k uses Q8_0 KV");
        CHECK(moe_should_use_q8_kv(8192, false, /*is_minicpm5=*/true),  "MiniCPM5 8k uses Q8_0 KV");
        CHECK(!moe_should_use_q8_kv(4096, true, /*is_minicpm5=*/true),  "MiniCPM5 low_vmem 4k stays F16");

        // Auto Q8_0 draft KV policy: ONLY non-SWA drafts at >=4K when target uses Q8_0 on !low_vmem
        CHECK(!moe_should_use_q8_draft_kv(2048,  /*draft_swa=*/false, /*low_vmem=*/false, /*target_kv_q8_0=*/true),
              "non-SWA draft <4k stays F16 even if target Q8_0");
        CHECK(!moe_should_use_q8_draft_kv(4096,  /*draft_swa=*/false, /*low_vmem=*/false, /*target_kv_q8_0=*/false),
              "non-SWA draft stays F16 when target is F16");
        CHECK( moe_should_use_q8_draft_kv(4096,  /*draft_swa=*/false, /*low_vmem=*/false, /*target_kv_q8_0=*/true),
              "MiniCPM5 non-SWA DSpark 4k enables Q8_0 draft KV");
        CHECK( moe_should_use_q8_draft_kv(8192,  /*draft_swa=*/false, /*low_vmem=*/false, /*target_kv_q8_0=*/true),
              "MiniCPM5 non-SWA DSpark 8k enables Q8_0 draft KV");
        CHECK( moe_should_use_q8_draft_kv(16384, /*draft_swa=*/false, /*low_vmem=*/false, /*target_kv_q8_0=*/true),
              "non-SWA DSpark 16k enables Q8_0 draft KV");
        CHECK( moe_should_use_q8_draft_kv(32768, /*draft_swa=*/false, /*low_vmem=*/false, /*target_kv_q8_0=*/true),
              "non-SWA DSpark 32k enables Q8_0 draft KV");
        CHECK(!moe_should_use_q8_draft_kv(16384, /*draft_swa=*/false, /*low_vmem=*/true,  /*target_kv_q8_0=*/true),
              "low_vmem never enables Q8_0 draft KV");
        CHECK(!moe_should_use_q8_draft_kv(4096,  /*draft_swa=*/true,  /*low_vmem=*/false, /*target_kv_q8_0=*/true),
              "Qwen4 DFlash2 legacy narrow SWA 4k stays F16");
        CHECK(!moe_should_use_q8_draft_kv(16384, /*draft_swa=*/true,  /*low_vmem=*/false, /*target_kv_q8_0=*/true),
              "Qwen4 DFlash2 legacy narrow SWA 16k stays F16");
        CHECK(!moe_should_use_q8_draft_kv(32768, /*draft_swa=*/true,  /*low_vmem=*/false, /*target_kv_q8_0=*/true),
              "Qwen4 DFlash2 legacy narrow SWA 32k stays F16");
        // Explicit narrow SWA (2048 / 4096) stays F16; wide SWA (>= 8192) auto-enables Q8_0 at >= 8K ctx!
        CHECK(!moe_should_use_q8_draft_kv(16384, /*draft_swa=*/true,  /*low_vmem=*/false, /*target_kv_q8_0=*/true, /*draft_n_swa=*/2048),
              "Qwen4 DFlash2 SWA=2048 16k stays F16");
        CHECK(!moe_should_use_q8_draft_kv(16384, /*draft_swa=*/true,  /*low_vmem=*/false, /*target_kv_q8_0=*/true, /*draft_n_swa=*/4096),
              "Qwen4 DFlash2 SWA=4096 16k stays F16");
        CHECK(!moe_should_use_q8_draft_kv(4096,  /*draft_swa=*/true,  /*low_vmem=*/false, /*target_kv_q8_0=*/true, /*draft_n_swa=*/8192),
              "Wide-SWA=8192 at 4k ctx (effective span <8192) stays F16");
        CHECK( moe_should_use_q8_draft_kv(8192,  /*draft_swa=*/true,  /*low_vmem=*/false, /*target_kv_q8_0=*/true, /*draft_n_swa=*/8192),
              "Wide-SWA=8192 at 8k ctx auto-enables Q8_0 draft KV");
        CHECK( moe_should_use_q8_draft_kv(16384, /*draft_swa=*/true,  /*low_vmem=*/false, /*target_kv_q8_0=*/true, /*draft_n_swa=*/8192),
              "Wide-SWA=8192 at 16k ctx auto-enables Q8_0 draft KV");
        CHECK( moe_should_use_q8_draft_kv(16384, /*draft_swa=*/true,  /*low_vmem=*/false, /*target_kv_q8_0=*/true, /*draft_n_swa=*/16384),
              "Wide-SWA=16384 at 16k ctx auto-enables Q8_0 draft KV");
        CHECK(!moe_should_use_q8_draft_kv(16384, /*draft_swa=*/true,  /*low_vmem=*/true,  /*target_kv_q8_0=*/true, /*draft_n_swa=*/8192),
              "Wide-SWA=8192 low_vmem stays F16");
        CHECK(!moe_should_use_q8_draft_kv(16384, /*draft_swa=*/true,  /*low_vmem=*/false, /*target_kv_q8_0=*/false, /*draft_n_swa=*/8192),
              "Wide-SWA=8192 with F16 target stays F16");

        // Auto on-demand paged KV policy (>4K auto-enabled with page=256, init=2; overridable via runtime.json & env)
        CHECK(!moe_should_use_paged_kv(2048),  "2k disables auto paged KV");
        CHECK(!moe_should_use_paged_kv(4096),  "4k disables auto paged KV");
        CHECK(moe_should_use_paged_kv(8192),   "8k enables auto paged KV");
        CHECK(moe_should_use_paged_kv(16384),  "16k enables auto paged KV");
        CHECK(moe_should_use_paged_kv(32768),  "32k enables auto paged KV");
        {
            const auto p4  = moe_resolve_kv_paged_policy(4096);
            const auto p8  = moe_resolve_kv_paged_policy(8192);
            const auto p32 = moe_resolve_kv_paged_policy(32768);
            CHECK(!p4.enabled && p4.page_size == 0 && p4.init_pages == 0,
                  "4k default paged KV off");
            CHECK(p8.enabled && p8.page_size == 256u && p8.init_pages == 2u,
                  "8k default paged KV on (256/2)");
            CHECK(p32.enabled && p32.page_size == 256u && p32.init_pages == 2u,
                  "32k default paged KV on (256/2)");

            // runtime.json overrides
            const auto cfg_off = moe_resolve_kv_paged_policy(32768, /*has_cfg=*/true, /*cfg=*/false);
            const auto cfg_on  = moe_resolve_kv_paged_policy(4096,  /*has_cfg=*/true, /*cfg=*/true, 512u, 4u);
            CHECK(!cfg_off.enabled && cfg_off.page_size == 0 && cfg_off.init_pages == 0,
                  "runtime.json kv_paged=false disables at 32k");
            CHECK(cfg_on.enabled && cfg_on.page_size == 512u && cfg_on.init_pages == 4u,
                  "runtime.json kv_paged=true with custom geometry (512/4) at 4k");

            // LLAMA_KV_PAGED env overrides both default and runtime.json
            const auto env_off = moe_resolve_kv_paged_policy(32768, true, true, 0, 0, "0");
            const auto env_off_str = moe_resolve_kv_paged_policy(16384, false, false, 0, 0, "false");
            const auto env_on  = moe_resolve_kv_paged_policy(4096, true, false, 0, 0, "1", "512", "3");
            const auto cfg_wins_geom = moe_resolve_kv_paged_policy(16384, true, true, 1024u, 1u, "1", "512", "3");
            CHECK(!env_off.enabled && !env_off_str.enabled,
                  "LLAMA_KV_PAGED=0/false disables paged KV");
            CHECK(env_on.enabled && env_on.page_size == 512u && env_on.init_pages == 3u,
                  "LLAMA_KV_PAGED=1 + block/init env applied");
            CHECK(cfg_wins_geom.enabled && cfg_wins_geom.page_size == 1024u && cfg_wins_geom.init_pages == 1u,
                  "explicit runtime.json page_size/init_pages respected");

            const auto overflow_env = moe_resolve_kv_paged_policy(16384, false, false, 0, 0, "1", "99999999999999", "99999999999999");
            CHECK(overflow_env.enabled && overflow_env.page_size == 256u && overflow_env.init_pages == 2u,
                  "overflowing env u32 values safely fall back to defaults (256/2)");
        }

        // Qwen3.5 + DSpark (10 full-attn layers x 2048 B + 5 draft layers x 2048 B)
        const auto q35 = make_qwen35(10200, 16, 310378496LL, 1295504224LL, true);
        CHECK(moe_kv_bytes_per_token(q35, false) == 30720LL,
              "Qwen3.5+DSpark F16 bpt=%lld (expected 30720)", (long long) moe_kv_bytes_per_token(q35, false));
        CHECK(moe_kv_bytes_per_token(q35, true) == 21120LL,
              "Qwen3.5+DSpark Q8_0 bpt=%lld (expected 21120)", (long long) moe_kv_bytes_per_token(q35, true));
        CHECK(moe_kv_bytes_per_token(q35, true, true) == 16320LL,
              "Qwen3.5+DSpark Q8_0+Q8_0 draft bpt=%lld (expected 16320)", (long long) moe_kv_bytes_per_token(q35, true, true));

        // Qwen4 + DFlash2 (10 attn + 10 idx + 5 draft)
        const auto q4 = make_qwen4_q2k(10200, 16, true);
        CHECK(moe_kv_bytes_per_token(q4, false) == 33280LL,
              "Qwen4+DFlash2 F16 bpt=%lld (expected 33280)", (long long) moe_kv_bytes_per_token(q4, false));
        CHECK(moe_kv_bytes_per_token(q4, true) == 22480LL,
              "Qwen4+DFlash2 Q8_0 bpt=%lld (expected 22480)", (long long) moe_kv_bytes_per_token(q4, true));

        // Qwen4 8K Q8_0 (Issue #379: >=8K enables Q8_0 KV) saves KV RAM vs F16 while preserving K=4 window.
        {
            auto q4_8k_f16 = make_qwen4_q2k(10200, 16, true);
            q4_8k_f16.context_size = 8192;
            q4_8k_f16.kv_paged     = true;
            q4_8k_f16.draft_swa    = true;
            q4_8k_f16.kv_q8_0      = false;

            auto q4_8k_q8 = q4_8k_f16;
            q4_8k_q8.kv_q8_0 = moe_should_use_q8_kv(8192, /*low_vmem=*/false);

            const auto p_8k_f16 = moe_plan_memory(q4_8k_f16);
            const auto p_8k_q8  = moe_plan_memory(q4_8k_q8);
            CHECK(p_8k_q8.kv_q8_0, "Qwen4 8K auto-enables Q8_0 KV");
            CHECK(p_8k_q8.extra_ctx_bytes < p_8k_f16.extra_ctx_bytes,
                  "Qwen4 8K Q8_0 extra_ctx (%.1f MiB) < F16 (%.1f MiB)",
                  p_8k_q8.extra_ctx_bytes / (double) kMiB, p_8k_f16.extra_ctx_bytes / (double) kMiB);
            CHECK(p_8k_q8.total_slots >= p_8k_f16.total_slots && p_8k_q8.chunk.k == 4 &&
                  p_8k_q8.estimated_bytes <= 10200LL * kDecMB,
                  "Qwen4 8K Q8_0 preserves/grows K=4 window (W=%d vs F16 %d, est=%.2fGB)",
                  p_8k_q8.total_slots, p_8k_f16.total_slots, p_8k_q8.estimated_bytes / 1e9);
        }

        // Wide-SWA (draft_n_swa=8192) on paged Qwen4 16K: draft_kv_q8_0=true vs false saves
        // 8192 * 5 * (2048 - 1088) = 39,321,600 B (37.5 MiB), and draft_n_swa > 0 implies SWA
        // even when caller leaves draft_swa=false.
        {
            const int64_t expected_saved = 8192LL * (5LL * (2048LL - 1088LL));
            for (const bool flag_swa : { true, false }) {
                auto p_f16 = make_qwen4_q2k(10200, 16, /*elastic=*/true);
                p_f16.context_size  = 16384;
                p_f16.kv_paged      = true;
                p_f16.kv_q8_0       = true;
                p_f16.draft_n_max   = 6;
                p_f16.draft_swa     = flag_swa;
                p_f16.draft_n_swa   = 8192;
                p_f16.draft_kv_q8_0 = false;

                auto p_q8 = p_f16;
                p_q8.draft_kv_q8_0 = true;

                const auto pl_f16 = moe_plan_memory(p_f16);
                const auto pl_q8  = moe_plan_memory(p_q8);
                CHECK(!pl_f16.draft_kv_q8_0 && pl_q8.draft_kv_q8_0,
                      "Qwen4 16K wide-SWA (draft_swa=%d) propagates draft_kv_q8_0", flag_swa ? 1 : 0);
                CHECK(pl_f16.extra_ctx_bytes - pl_q8.extra_ctx_bytes == expected_saved,
                      "Qwen4 16K wide-SWA (draft_swa=%d) Q8_0 draft KV delta=%lld B (expected %lld B)",
                      flag_swa ? 1 : 0,
                      (long long) (pl_f16.extra_ctx_bytes - pl_q8.extra_ctx_bytes),
                      (long long) expected_saved);
                CHECK(pl_q8.fixed_bytes < pl_f16.fixed_bytes && pl_q8.total_slots >= pl_f16.total_slots,
                      "Qwen4 16K wide-SWA (draft_swa=%d) Q8_0 lowers fixed (%.1f -> %.1f MiB, W %d -> %d)",
                      flag_swa ? 1 : 0,
                      pl_f16.fixed_bytes / (double) kMiB, pl_q8.fixed_bytes / (double) kMiB,
                      pl_f16.total_slots, pl_q8.total_slots);
            }
            // Also verify draft_swa=false + draft_n_swa=8192 matches draft_swa=true + draft_n_swa=8192 identically.
            auto p_true = make_qwen4_q2k(10200, 16, /*elastic=*/true);
            p_true.context_size = 16384; p_true.kv_paged = true; p_true.kv_q8_0 = true;
            p_true.draft_n_max = 6; p_true.draft_swa = true; p_true.draft_n_swa = 8192; p_true.draft_kv_q8_0 = true;
            auto p_inferred = p_true;
            p_inferred.draft_swa = false;
            CHECK(moe_plan_memory(p_true).extra_ctx_bytes == moe_plan_memory(p_inferred).extra_ctx_bytes,
                  "draft_n_swa=8192 infers SWA identically whether draft_swa is true or false");
            // Same SWA inference in the low_vmem branch:
            auto lv_true = make_qwen4_q2k(8000, 12, /*elastic=*/false);
            lv_true.low_vmem = true; lv_true.context_size = 16384;
            lv_true.draft_n_max = 6; lv_true.draft_swa = true; lv_true.draft_n_swa = 2048;
            auto lv_inferred = lv_true;
            lv_inferred.draft_swa = false;
            CHECK(moe_plan_memory(lv_true).extra_ctx_bytes == moe_plan_memory(lv_inferred).extra_ctx_bytes,
                  "low_vmem draft_n_swa=2048 infers SWA identically whether draft_swa is true or false");
        }

        // Qwen4 16K/32K on 16 GB & 12 GB (elastic + non-elastic ubatch cap at 32K)
        auto q4_16k = make_qwen4_q2k(10200, 16, true);
        q4_16k.context_size = 16384;
        q4_16k.kv_q8_0 = true;
        auto q4_32k = make_qwen4_q2k(10200, 16, true);
        q4_32k.context_size = 32768;
        q4_32k.kv_q8_0 = true;
        auto q4_32k_12g = make_qwen4_q2k(8500, 12, true);
        q4_32k_12g.context_size = 32768;
        q4_32k_12g.kv_q8_0 = true;
        auto q4_32k_oob = make_qwen4_q2k(10200, 16, false);
        q4_32k_oob.context_size = 32768;
        q4_32k_oob.kv_q8_0 = true;

        const auto p_q4_16k     = moe_plan_memory(q4_16k);
        const auto p_q4_32k     = moe_plan_memory(q4_32k);
        const auto p_q4_32k_12g = moe_plan_memory(q4_32k_12g);
        const auto p_q4_32k_oob = moe_plan_memory(q4_32k_oob);

        CHECK(p_q4_16k.kv_q8_0 && p_q4_16k.chunk.k == 4 && p_q4_16k.total_slots >= 164 &&
              p_q4_16k.estimated_bytes <= 10200LL * kDecMB,
              "Qwen4 Q2_K 16G 16K Q8_0: W=%d K=%d est=%.2fGB",
              p_q4_16k.total_slots, p_q4_16k.chunk.k, p_q4_16k.estimated_bytes / 1e9);
        CHECK(p_q4_32k.kv_q8_0 && p_q4_32k.chunk.k == 4 && p_q4_32k.total_slots >= 152 &&
              p_q4_32k.estimated_bytes <= 10200LL * kDecMB,
              "Qwen4 Q2_K 16G 32K Q8_0: W=%d K=%d est=%.2fGB",
              p_q4_32k.total_slots, p_q4_32k.chunk.k, p_q4_32k.estimated_bytes / 1e9);
        CHECK(p_q4_32k_12g.chunk.k == 4 && p_q4_32k_12g.total_slots >= 112 &&
              p_q4_32k_12g.estimated_bytes <= 8500LL * kDecMB,
              "Qwen4 Q2_K 12G 32K Q8_0: W=%d K=%d est=%.2fGB",
              p_q4_32k_12g.total_slots, p_q4_32k_12g.chunk.k, p_q4_32k_12g.estimated_bytes / 1e9);
        CHECK(p_q4_32k_oob.ubatch == 256 && p_q4_32k_oob.prefill_banks == 1 &&
              p_q4_32k_oob.estimated_bytes <= 10200LL * kDecMB,
              "Qwen4 Q2_K 16G 32K non-elastic caps ubatch=%d banks=%d (avoids u1024 QSA mask spike)",
              p_q4_32k_oob.ubatch, p_q4_32k_oob.prefill_banks);

        // Non-hybrid 48-layer Qwen3-30B-A3B accounts for all 48 full-attention layers at 16K
        MoeMemoryProbe q3_30b{};
        q3_30b.budget_mb = 10200;
        q3_30b.phys_ram_bytes = 16LL * kGiB;
        q3_30b.n_active_layers = 48;
        q3_30b.n_expert = 128;
        q3_30b.n_expert_used = 8;
        q3_30b.layer0_bytes = 402653184LL;
        q3_30b.total_expert_bytes = 48LL * q3_30b.layer0_bytes;
        q3_30b.dense_bytes = 1700000000LL;
        q3_30b.draft_n_max = 0;
        q3_30b.is_hybrid_gdn = false;
        q3_30b.phase_reuse = false;
        q3_30b.chunk_paging = false;
        q3_30b.context_size = 16384;
        q3_30b.kv_q8_0 = true;
        CHECK(moe_kv_bytes_per_token(q3_30b, false) == 98304LL,
              "Qwen3-30B 48L F16 bpt=%lld (expected 98304)", (long long) moe_kv_bytes_per_token(q3_30b, false));
        CHECK(moe_kv_bytes_per_token(q3_30b, true) == 52224LL,
              "Qwen3-30B 48L Q8_0 bpt=%lld (expected 52224)", (long long) moe_kv_bytes_per_token(q3_30b, true));
        const auto p_q3_16k = moe_plan_memory(q3_30b);
        CHECK(p_q3_16k.extra_ctx_bytes > 400LL * kMiB && p_q3_16k.estimated_bytes <= 10200LL * kDecMB,
              "Qwen3-30B 16K Q8_0 extra_ctx=%.1f MiB est=%.2f GB",
              p_q3_16k.extra_ctx_bytes / (double) kMiB, p_q3_16k.estimated_bytes / 1e9);
    }
}

static void test_monotonicity_and_special_models() {
    // Fixed-ubatch models must be strictly non-decreasing as slider increases 5200..13000
    int prev_q35 = 0;
    int prev_cpm = 0;
    for (int b = 5200; b <= 13000; b += 200) {
        const auto p1 = moe_plan_memory(make_qwen35(b, 16, 310378496LL, 1295504224LL, false));
        const auto p2 = moe_plan_memory(make_minicpm_q2k(b, 16, false));
        CHECK(p1.total_slots >= prev_q35, "Qwen3.5 monotonic at %d: %d >= %d", b, p1.total_slots, prev_q35);
        CHECK(p2.total_slots >= prev_cpm, "MiniCPM monotonic at %d: %d >= %d", b, p2.total_slots, prev_cpm);
        prev_q35 = p1.total_slots;
        prev_cpm = p2.total_slots;
    }

    // Qwen3-30B-A3B: 48 layers, 128 experts, no draft, Q4_K_M, no phase_reuse & no chunk_paging
    {
        MoeMemoryProbe p{};
        p.budget_mb = 10200;
        p.phys_ram_bytes = 16LL * kGiB;
        p.n_active_layers = 48;
        p.n_expert = 128;
        p.n_expert_used = 8;
        p.layer0_bytes = 402653184LL;
        p.total_expert_bytes = 48LL * p.layer0_bytes;
        p.dense_bytes = 1700000000LL;
        p.draft_n_max = 0;
        p.phase_reuse = false;
        p.chunk_paging = false;
        const auto plan = moe_plan_memory(p);
        CHECK(plan.total_slots <= 128 && plan.total_slots >= 36,
              "Qwen3-30B (128e, 48L) total=%d", plan.total_slots);
        CHECK(plan.chunk.k == 0 && plan.verify_rows == 1 && plan.estimated_bytes <= 10200LL * kDecMB,
              "Qwen3-30B non-elastic K=%d rows=%d est=%.2fGB",
              plan.chunk.k, plan.verify_rows, plan.estimated_bytes / 1e9);
    }

    // Low-VMEM (Hexagon v73)
    {
        auto p = make_minicpm_q3(8500, 12, false, false);
        p.low_vmem = true;
        const auto plan = moe_plan_memory(p);
        CHECK(plan.bank == 16 && plan.ubatch == 2 && plan.cache_slots == 8 && plan.prefetch == 0,
              "low_vmem bank=%d ubatch=%d cache=%d pf=%d",
              plan.bank, plan.ubatch, plan.cache_slots, plan.prefetch);
        p.context_size = 16384;
        const auto longer16k = moe_plan_memory(p);
        CHECK(longer16k.extra_ctx_bytes > 0 &&
              longer16k.estimated_bytes == plan.estimated_bytes + longer16k.extra_ctx_bytes,
              "low_vmem accounts for KV beyond 4K (16K)");
        p.context_size = 32768;
        const auto longer32k = moe_plan_memory(p);
        CHECK(longer32k.extra_ctx_bytes > longer16k.extra_ctx_bytes &&
              longer32k.estimated_bytes == plan.estimated_bytes + longer32k.extra_ctx_bytes,
              "low_vmem KV scales monotonically from 16K to 32K");
    }

    bool threw_lo = false;
    try { (void) moe_plan_memory(make_minicpm_q2k(5100, 16, true)); } catch (const std::invalid_argument &) { threw_lo = true; }
    CHECK(threw_lo, "below-minimum budget throws");

    // Android reports 24,000 MB: reserve 20% and pass 19,200 MB to the planner.
    const auto plan = moe_plan_memory(make_qwen4_q2k(19200, 24, false));
    CHECK(plan.budget_mb == 19200, "24 GB device budget preserved, got %d MB", plan.budget_mb);
    CHECK(plan.cache_slots + plan.prefetch <= plan.n_expert, "expert window must fit the model");
}

static void test_mixed_quant_bundle() {
    // mix12_hybrid: 12 sensitive layers (including layer 0) at Q3_K compact (~384 MiB),
    // 28 layers at Q2_K (~252 MiB). Average layer size = (12*384 + 28*252)/40 = 291.6 MiB < 300 MiB,
    // even though layer0_bytes = 384 MiB > 300 MiB.
    auto make_mix12 = [](int budget_mb, int64_t ram_gb, bool elastic) {
        MoeMemoryProbe p = make_qwen4_q2k(budget_mb, ram_gb, elastic);
        const int64_t q3k_layer = 402653184LL; // 384 MiB (layer 0 is Q3_K)
        const int64_t q2k_layer = 264241152LL; // 252 MiB
        p.layer0_bytes = q3k_layer;
        p.total_expert_bytes = 12LL * q3k_layer + 28LL * q2k_layer;
        return p;
    };

    // Elastic 16G & 12G: avg < 300 MiB unlocks Q2_K u1024/b1024/2-bank elastic tier on 16G
    // and u256/b512/1-bank on 12G, with valid K=4 chunks
    {
        const auto q2    = moe_plan_memory(make_qwen4_q2k(10200, 16, /*elastic=*/true));
        const auto mix12 = moe_plan_memory(make_mix12(10200, 16, /*elastic=*/true));
        const auto q3    = moe_plan_memory(make_qwen4_q3k(10200, 16, /*elastic=*/true));
        CHECK(mix12.ubatch == 1024 && mix12.batch == 1024 && mix12.prefill_banks == 2,
              "mix12 16G elastic u=%d b=%d banks=%d", mix12.ubatch, mix12.batch, mix12.prefill_banks);
        CHECK(mix12.chunk.k == 4 && mix12.chunk.total_slots == mix12.total_slots,
              "mix12 16G elastic K=%d total=%d", mix12.chunk.k, mix12.total_slots);
        CHECK(q2.total_slots > mix12.total_slots && mix12.total_slots > q3.total_slots,
              "mix12 16G ordering: Q2=%d > mix12=%d > Q3=%d",
              q2.total_slots, mix12.total_slots, q3.total_slots);
        CHECK(mix12.estimated_bytes <= 10200LL * kDecMB,
              "mix12 16G elastic within decimal 10.2 GB (est=%.2f GB)", mix12.estimated_bytes / 1e9);

        const auto mix12_12g = moe_plan_memory(make_mix12(8500, 12, /*elastic=*/true));
        CHECK(mix12_12g.ubatch == 512 && mix12_12g.prefill_banks == 2 &&
              mix12_12g.chunk.k == 4 && mix12_12g.estimated_bytes <= 8500LL * kDecMB,
              "mix12 12G elastic u=%d banks=%d K=%d total=%d est=%.2f GB",
              mix12_12g.ubatch, mix12_12g.prefill_banks, mix12_12g.chunk.k,
              mix12_12g.total_slots, mix12_12g.estimated_bytes / 1e9);
    }

    // Non-elastic 16G Qwen4: avg < 300 MiB still qualifies for u1024/b1024/2-bank tier
    {
        const auto mix12_oob = moe_plan_memory(make_mix12(10200, 16, /*elastic=*/false));
        CHECK(mix12_oob.ubatch == 1024 && mix12_oob.batch == 1024 && mix12_oob.prefill_banks == 2,
              "mix12 16G non-elastic u=%d b=%d banks=%d",
              mix12_oob.ubatch, mix12_oob.batch, mix12_oob.prefill_banks);
        CHECK(mix12_oob.estimated_bytes <= 10200LL * kDecMB,
              "mix12 16G non-elastic fits budget (est=%.2f GB)", mix12_oob.estimated_bytes / 1e9);
    }

    // Predominantly Q3_K mix (28 Q3_K + 12 Q2_K -> avg ~344 MiB >= 300 MiB) stays in Q3 u512 tier (not Q2 u1024)
    {
        MoeMemoryProbe p = make_qwen4_q2k(10200, 16, /*elastic=*/false);
        const int64_t q3k_layer = 402653184LL;
        const int64_t q2k_layer = 264241152LL;
        p.layer0_bytes = q2k_layer; // even if layer 0 happens to be Q2_K!
        p.total_expert_bytes = 28LL * q3k_layer + 12LL * q2k_layer;
        const auto plan = moe_plan_memory(p);
        CHECK(plan.ubatch == 512 && plan.batch == 1024 && plan.prefill_banks == 2,
              "heavy-Q3 mix stays in Q3 u512 tier (u=%d b=%d banks=%d)",
              plan.ubatch, plan.batch, plan.prefill_banks);
    }

    // Non-Qwen4 mixed-quant (e.g. MiniCPM mix12): avg < 300 MiB promotes to u256 on 8500 MB
    {
        MoeMemoryProbe p = make_minicpm_q2k(8500, 12, /*elastic=*/true);
        const int64_t q3k_layer = 402653184LL;
        const int64_t q2k_layer = 264241152LL;
        p.layer0_bytes = q3k_layer;
        p.total_expert_bytes = 12LL * q3k_layer + 28LL * q2k_layer;
        const auto plan = moe_plan_memory(p);
        CHECK(plan.ubatch == 256 && plan.batch == 512 && plan.chunk.k == 4,
              "MiniCPM mix12 elastic u=%d b=%d K=%d", plan.ubatch, plan.batch, plan.chunk.k);
    }
}

static void test_qwen4_64k_128k_paged() {
    CHECK(!moe_should_use_paged_kv(4096, false),  "4K does not require paged KV");
    CHECK(moe_should_use_paged_kv(8192, false),   "8K enables paged KV (aligned with PR #64 >4K)");
    CHECK(moe_should_use_paged_kv(16384, false),  "16K enables paged KV");
    CHECK(moe_should_use_paged_kv(65536, false),  "64K enables paged KV");
    CHECK(moe_should_use_paged_kv(131072, false), "128K enables paged KV");
    CHECK(!moe_should_use_paged_kv(65536, true),  "low_vmem never enables paged KV");

    // Hard safety gates in unified moe_resolve_kv_paged_policy:
    {
        const auto p64_cfg_off = moe_resolve_kv_paged_policy(65536, /*has_cfg=*/true, /*cfg=*/false);
        const auto p128_env_off = moe_resolve_kv_paged_policy(131072, true, false, 0, 0, "0");
        const auto p64_low_vmem = moe_resolve_kv_paged_policy(65536, true, true, 0, 0, "1", nullptr, nullptr, /*low_vmem=*/true);
        CHECK(p64_cfg_off.enabled && p64_cfg_off.page_size == 256u,
              "64K forces paged KV even if runtime.json sets kv_paged=false");
        CHECK(p128_env_off.enabled && p128_env_off.page_size == 256u,
              "128K forces paged KV even if LLAMA_KV_PAGED=0");
        CHECK(!p64_low_vmem.enabled && p64_low_vmem.page_size == 0u,
              "low_vmem forces paged KV off even if config/env requests it");
    }

    // 16 GB Qwen4 Q2_K elastic + paged KV + SWA DFlash2 @ 64K and 128K:
    // Keeps u1024 for fast 0-16K prefill (adaptive ubatch scales down >16K) and wide W >= 152.
    for (int ctx : { 65536, 131072 }) {
        auto p = make_qwen4_q2k(10200, 16, /*elastic=*/true);
        p.context_size = ctx;
        p.kv_q8_0 = true;
        p.kv_paged = true;
        p.draft_swa = true;
        const auto plan = moe_plan_memory(p);
        CHECK(plan.ubatch == 1024 && plan.chunk.k == 4 && plan.total_slots >= 152,
              "Qwen4 16G elastic paged %dK: u=%d K=%d W=%d", ctx / 1024, plan.ubatch, plan.chunk.k, plan.total_slots);
        CHECK(plan.estimated_bytes <= 10200LL * kDecMB,
              "Qwen4 16G elastic paged %dK within 10.2 GB (est=%.2f GB)", ctx / 1024, plan.estimated_bytes / 1e9);
    }

    // 12 GB Qwen4 Q2_K elastic + paged KV @ 64K / 128K: safe K=4 chunk geometry
    {
        auto p = make_qwen4_q2k(8500, 12, /*elastic=*/true);
        p.context_size = 131072;
        p.kv_q8_0 = true;
        p.kv_paged = true;
        p.draft_swa = true;
        const auto plan = moe_plan_memory(p);
        CHECK(plan.chunk.k == 4 && plan.total_slots >= 108 && plan.estimated_bytes <= 8500LL * kDecMB,
              "Qwen4 12G elastic paged 128K: K=%d W=%d est=%.2f GB",
              plan.chunk.k, plan.total_slots, plan.estimated_bytes / 1e9);
    }

    // Non-elastic 16 GB Qwen4 @ 128K paged KV reserves full 1.53 GiB Q8_0 KV+idx cleanly without throwing
    {
        auto p = make_qwen4_q2k(10200, 16, /*elastic=*/false);
        p.context_size = 131072;
        p.kv_q8_0 = true;
        p.kv_paged = true;
        p.draft_swa = true;
        const auto plan = moe_plan_memory(p);
        CHECK(plan.cache_slots >= 8 && plan.estimated_bytes <= 10200LL * kDecMB,
              "Qwen4 16G non-elastic paged 128K: cache=%d est=%.2f GB",
              plan.cache_slots, plan.estimated_bytes / 1e9);
    }
}

static void test_qwen35_64k_128k_paged() {
    // 16 GB Qwen3.5 Q2_K elastic + paged KV + Q8_0 KV @ 32K, 64K, 128K:
    // - 4K remains F16 non-paged with unchanged W (zero regression).
    // - 16K/32K/64K/128K use Q8_0 + paged KV; elastic chunk_paging caps working-set
    //   budget at 32K so short/medium turns keep a wide MoE decode window (W >= 132, K=4).
    const auto p4k_base = moe_plan_memory(make_qwen35(10200, 16, 310378496LL, 1295504224LL, /*elastic=*/true));
    for (int ctx : { 32768, 65536, 131072 }) {
        auto p = make_qwen35(10200, 16, 310378496LL, 1295504224LL, /*elastic=*/true);
        p.context_size = ctx;
        p.kv_q8_0 = true;
        p.kv_paged = true;
        p.draft_swa = false;
        const auto plan = moe_plan_memory(p);
        CHECK(plan.kv_q8_0 && plan.ubatch == 256 && plan.chunk.k == 4 && plan.total_slots >= 132,
              "Qwen3.5 Q2_K 16G elastic paged %dK: u=%d K=%d W=%d", ctx / 1024, plan.ubatch, plan.chunk.k, plan.total_slots);
        CHECK(plan.estimated_bytes <= 10200LL * kDecMB,
              "Qwen3.5 Q2_K 16G elastic paged %dK within 10.2 GB (est=%.2f GB)", ctx / 1024, plan.estimated_bytes / 1e9);
        // Elastic paged working set stays identical across 32K/64K/128K (554 MiB extra_ctx)
        CHECK(plan.extra_ctx_bytes == 554LL * kMiB,
              "Qwen3.5 Q2_K elastic paged %dK extra_ctx=%.1f MiB (expected 554.0 MiB)",
              ctx / 1024, plan.extra_ctx_bytes / (double) kMiB);
    }

    // 32K Q8_0 + paged vs F16 non-paged: Q8_0 saves exactly 300 MiB and preserves more MoE slots W
    {
        auto p_f16 = make_qwen35(10200, 16, 310378496LL, 1295504224LL, /*elastic=*/true);
        p_f16.context_size = 32768;
        p_f16.kv_q8_0 = false;
        p_f16.kv_paged = false;
        auto p_q8 = p_f16;
        p_q8.kv_q8_0 = true;
        p_q8.kv_paged = true;
        const auto plan_f16 = moe_plan_memory(p_f16);
        const auto plan_q8  = moe_plan_memory(p_q8);
        CHECK(plan_f16.extra_ctx_bytes - plan_q8.extra_ctx_bytes == 300LL * kMiB,
              "Qwen3.5 32K Q8_0 saves exact 300 MiB vs F16 (got %.1f MiB)",
              (plan_f16.extra_ctx_bytes - plan_q8.extra_ctx_bytes) / (double) kMiB);
        CHECK(plan_q8.total_slots > plan_f16.total_slots && plan_q8.total_slots <= p4k_base.total_slots,
              "Qwen3.5 32K Q8_0 W=%d > F16 W=%d (4K=%d)",
              plan_q8.total_slots, plan_f16.total_slots, p4k_base.total_slots);
    }

    // 12 GB Qwen3.5 Q2_K elastic + paged KV @ 64K / 128K: safe K=4 chunk geometry
    for (int ctx : { 65536, 131072 }) {
        auto p = make_qwen35(8500, 12, 310378496LL, 1295504224LL, /*elastic=*/true);
        p.context_size = ctx;
        p.kv_q8_0 = true;
        p.kv_paged = true;
        const auto plan = moe_plan_memory(p);
        CHECK(plan.chunk.k == 4 && plan.total_slots >= 100 && plan.estimated_bytes <= 8500LL * kDecMB,
              "Qwen3.5 Q2_K 12G elastic paged %dK: K=%d W=%d est=%.2f GB",
              ctx / 1024, plan.chunk.k, plan.total_slots, plan.estimated_bytes / 1e9);
    }

    // Non-elastic 16 GB Qwen3.5 Q2_K @ 64K / 128K paged KV:
    // server-context.cpp caps non-SWA DSpark draft at 32K (320 MiB max), so extra_ctx must
    // NOT over-reserve 640-1280 MiB for draft KV!
    {
        auto p64 = make_qwen35(10200, 16, 310378496LL, 1295504224LL, /*elastic=*/false);
        p64.context_size = 65536;
        p64.kv_q8_0 = true;
        p64.kv_paged = true;
        const auto plan64 = moe_plan_memory(p64);
        // Target 64K Q8_0 = 680 MiB + Draft 32K F16 = 320 MiB - Base 4K = 120 MiB -> 880 MiB KV + 30 MiB mask = 910 MiB
        CHECK(plan64.extra_ctx_bytes == 910LL * kMiB,
              "Qwen3.5 64K non-elastic Q8_0+paged extra_ctx=%.1f MiB (expected 910.0 MiB)",
              plan64.extra_ctx_bytes / (double) kMiB);
        CHECK(plan64.total_slots >= 136 && plan64.estimated_bytes <= 10200LL * kDecMB,
              "Qwen3.5 64K non-elastic Q8_0+paged W=%d est=%.2f GB",
              plan64.total_slots, plan64.estimated_bytes / 1e9);

        auto p128 = p64;
        p128.context_size = 131072;
        const auto plan128 = moe_plan_memory(p128);
        // Target 128K Q8_0 = 1360 MiB + Draft 32K F16 = 320 MiB - Base 4K = 120 MiB -> 1560 MiB KV + 62 MiB mask = 1622 MiB
        CHECK(plan128.extra_ctx_bytes == 1622LL * kMiB,
              "Qwen3.5 128K non-elastic Q8_0+paged extra_ctx=%.1f MiB (expected 1622.0 MiB)",
              plan128.extra_ctx_bytes / (double) kMiB);
        CHECK(plan128.total_slots >= 120 && plan128.estimated_bytes <= 10200LL * kDecMB,
              "Qwen3.5 128K non-elastic Q8_0+paged W=%d est=%.2f GB",
              plan128.total_slots, plan128.estimated_bytes / 1e9);
    }

    // Qwen3.5 Q3_K_M & Q4_K_M @ 64K/128K elastic Q8_0+paged stay valid within 16 GB budget
    {
        auto q3 = make_qwen35(10200, 16, 430000000LL, 1550000000LL, /*elastic=*/true);
        q3.context_size = 131072; q3.kv_q8_0 = true; q3.kv_paged = true;
        auto q4 = make_qwen35(10200, 16, 545000000LL, 1800000000LL, /*elastic=*/true);
        q4.context_size = 131072; q4.kv_q8_0 = true; q4.kv_paged = true;
        const auto pq3 = moe_plan_memory(q3);
        const auto pq4 = moe_plan_memory(q4);
        CHECK(pq3.chunk.k == 4 && pq3.cache_slots >= 8 && pq3.estimated_bytes <= 10200LL * kDecMB,
              "Qwen3.5 Q3_K_M 16G 128K elastic: K=%d W=%d est=%.2f GB",
              pq3.chunk.k, pq3.total_slots, pq3.estimated_bytes / 1e9);
        CHECK(pq4.chunk.k == 4 && pq4.cache_slots >= 8 && pq4.estimated_bytes <= 10200LL * kDecMB,
              "Qwen3.5 Q4_K_M 16G 128K elastic: K=%d W=%d est=%.2f GB",
              pq4.chunk.k, pq4.total_slots, pq4.estimated_bytes / 1e9);
    }
}

static void test_low_ram_base_slimming() {
    // Low-RAM budgets <= 7500 MB auto-enable lossless F16 paged KV at 4K context
    // while keeping high-budget 4K behavior untouched.
    CHECK(moe_should_use_paged_kv(4096, false, 6000),  "4K low-RAM (6GB) enables paged KV");
    CHECK(moe_should_use_paged_kv(4096, false, 4000),  "4K low-RAM (4GB) enables paged KV");
    CHECK(!moe_should_use_paged_kv(4096, false, 10200), "4K high-RAM (10.2GB) keeps non-paged KV");
    CHECK(!moe_should_use_paged_kv(4096, true, 6000),  "low_vmem disables paged KV even at 6GB");

    const auto p_low_policy = moe_resolve_kv_paged_policy(
            4096, false, false, 0, 0, nullptr, nullptr, nullptr, false, 6000);
    CHECK(p_low_policy.enabled && p_low_policy.page_size == 256u && p_low_policy.init_pages == 2u,
          "6GB 4K paged policy enabled=%d ps=%u ip=%u",
          (int) p_low_policy.enabled, p_low_policy.page_size, p_low_policy.init_pages);

    // 4.0 GB budget works cleanly with low_ram_slimming (and below 3800 MB still throws).
    {
        auto p4g = make_qwen4_q2k(4000, 8, /*elastic=*/true);
        p4g.shared_pf_dec_pool = true;
        p4g.kv_paged = true;
        p4g.low_ram_slimming = true;
        const auto plan4g = moe_plan_memory(p4g);
        CHECK(plan4g.elastic_compute_cap == kLowRamElasticComputeCap,
              "4GB slimming sets elastic_compute_cap=%d", plan4g.elastic_compute_cap);
        CHECK(plan4g.total_slots >= 28 && plan4g.estimated_bytes <= 4000LL * kDecMB,
              "4GB Qwen4 Q2_K slimming unlocks W=%d est=%.2f GB",
              plan4g.total_slots, plan4g.estimated_bytes / 1e9);

        auto p_too_low = p4g;
        p_too_low.budget_mb = 3700;
        bool threw = false;
        try { (void) moe_plan_memory(p_too_low); } catch (const std::invalid_argument &) { threw = true; }
        CHECK(threw, "below 3800 MB throws even with low_ram_slimming");
    }

    // Low-VMEM (Hexagon v73) on 6-8 GB phones accepts the 3800 MB UI floor even when
    // low_ram_slimming is false, returning the compact fixed cache plan (and 3700 MB throws).
    {
        auto p_lv = make_minicpm_q3(3800, 6, false, false);
        p_lv.low_vmem = true;
        p_lv.low_ram_slimming = false;
        const auto plan_lv = moe_plan_memory(p_lv);
        CHECK(plan_lv.budget_mb == 3800 && plan_lv.bank == 16 && plan_lv.ubatch == 2 &&
              plan_lv.cache_slots == 8 && plan_lv.prefetch == 0,
              "low_vmem @ 3800MB compact plan budget=%d bank=%d ubatch=%d cache=%d pf=%d",
              plan_lv.budget_mb, plan_lv.bank, plan_lv.ubatch, plan_lv.cache_slots, plan_lv.prefetch);

        auto p_lv_low = p_lv;
        p_lv_low.budget_mb = 3700;
        bool threw_lv = false;
        try { (void) moe_plan_memory(p_lv_low); } catch (const std::invalid_argument &) { threw_lv = true; }
        CHECK(threw_lv, "low_vmem below 3800 MB throws");
    }

    // Fixed-budget A/B: 5200 MB and 6000 MB Qwen4 Q2_K unlock >= +8 extra resident slots W
    // purely from 100%-lossless base RAM reclamation (same budget, zero quality loss).
    for (int b_mb : { 5200, 6000 }) {
        auto base = make_qwen4_q2k(b_mb, 8, /*elastic=*/true);
        base.shared_pf_dec_pool = true;
        const auto p_base = moe_plan_memory(base);

        auto slim = base;
        slim.kv_paged = true;
        slim.low_ram_slimming = true;
        const auto p_slim = moe_plan_memory(slim);

        CHECK(p_slim.elastic_compute_cap == kLowRamElasticComputeCap,
              "%dMB slimming sets elastic_compute_cap=%d", b_mb, p_slim.elastic_compute_cap);
        CHECK(p_slim.total_slots >= p_base.total_slots + 8,
              "%dMB fixed-budget slimming unlocks extra W: %d -> %d (+%d)",
              b_mb, p_base.total_slots, p_slim.total_slots, p_slim.total_slots - p_base.total_slots);
        CHECK(p_slim.estimated_bytes <= (int64_t) b_mb * kDecMB,
              "%dMB slimming stays within budget (est=%.2f GB)",
              b_mb, p_slim.estimated_bytes / 1e9);

        auto slim_dd = slim;
        slim_dd.ddtree_enabled = true;
        const auto p_slim_dd = moe_plan_memory(slim_dd);
        CHECK(p_slim_dd.fixed_bytes >= p_slim.fixed_bytes + 100LL * 1024LL * 1024LL,
              "%dMB ddtree_enabled reserves full RS bytes without deferred-commit credit (%lld vs %lld)",
              b_mb, (long long) p_slim_dd.fixed_bytes, (long long) p_slim.fixed_bytes);
    }
}

static void test_qwen4_1m_streaming_kv() {
    // 1. Streaming KV activation & clamping gates
    CHECK(!moe_should_use_streaming_kv(131072, /*is_qwen4=*/true,  false), "128K does not enable upfront streaming KV");
    CHECK(moe_should_use_streaming_kv(262144,  /*is_qwen4=*/true,  false), "256K enables streaming KV on Qwen4");
    CHECK(moe_should_use_streaming_kv(524288,  /*is_qwen4=*/true,  false), "512K enables streaming KV on Qwen4");
    CHECK(moe_should_use_streaming_kv(1048576, /*is_qwen4=*/true,  false), "1M enables streaming KV on Qwen4");
    CHECK(!moe_should_use_streaming_kv(1048576, /*is_qwen4=*/false, false), "non-Qwen4 never enables Qwen4 streaming KV");
    CHECK(!moe_should_use_streaming_kv(1048576, /*is_qwen4=*/true,  true),  "low_vmem never enables streaming KV");

    // Context size clamping across architectures & RAM tiers
    CHECK(moe_clamp_context_size(1048576, true,  false, false, 16LL * kGiB) == 1048576, "Qwen4 16GB unlocks 1M");
    CHECK(moe_clamp_context_size(2097152, true,  false, false, 16LL * kGiB) == 1048576, "Qwen4 16GB caps at 1M");
    CHECK(moe_clamp_context_size(1048576, true,  false, false, 12LL * kGiB) == 262144,  "Qwen4 12GB caps at 256K");
    CHECK(moe_clamp_context_size(1048576, true,  false, false, 8LL  * kGiB) == 131072,  "Qwen4 8GB caps at 128K");
    CHECK(moe_clamp_context_size(0,       true,  false, false, 16LL * kGiB) == 16384,   "Qwen4 default context is 16K");
    CHECK(moe_clamp_context_size(1048576, true,  false, true,  16LL * kGiB) == 32768,   "Qwen4 low_vmem caps at safe 32K ceiling (prevents 32-bit VMEM OOM)");
    CHECK(moe_clamp_context_size(32768,   true,  false, true,  16LL * kGiB) == 32768,   "Qwen4 low_vmem preserves 32K request");
    CHECK(moe_clamp_context_size(16384,   true,  false, true,  16LL * kGiB) == 16384,   "Qwen4 low_vmem preserves 16K request");
    CHECK(moe_clamp_context_size(0,       true,  false, true,  16LL * kGiB) == 16384,   "Qwen4 low_vmem defaults to 16K");
    CHECK(moe_clamp_context_size(1048576, false, true,  false, 16LL * kGiB) == 131072,  "Qwen3.5 stays capped at 128K");
    CHECK(moe_clamp_context_size(131072,  false, true,  true,  16LL * kGiB) == 32768,   "Qwen3.5 low_vmem caps at 32K");
    CHECK(moe_clamp_context_size(1048576, false, false, false, 16LL * kGiB) == 32768,   "Other hybrid models stay capped at 32K");
    CHECK(moe_clamp_context_size(32768,   false, false, true,  16LL * kGiB) == 16384,   "Non-hybrid low_vmem 16GB caps at 16K");
    CHECK(moe_clamp_context_size(32768,   false, false, true,  8LL  * kGiB) == 8192,    "Non-hybrid low_vmem 8GB caps at 8K");

    // 2. Paged KV policy above 128K uses 16K pages (<= 64 reallocs to 1M) + 1 init page,
    //    cannot be bypassed by runtime.json/env, and leaves <=128K untouched at 256/2.
    for (int ctx : { 262144, 524288, 1048576 }) {
        const auto pol = moe_resolve_kv_paged_policy(ctx, /*has_cfg=*/true, /*cfg=*/false, 0, 0, "0");
        CHECK(pol.enabled && pol.page_size == kStreamingKvPageSize && pol.init_pages == kStreamingKvInitPages,
              "ctx=%d forces paged KV with 16K/1 geometry (got en=%d ps=%u ip=%u)",
              ctx, (int) pol.enabled, pol.page_size, pol.init_pages);
        const auto custom = moe_resolve_kv_paged_policy(ctx, true, true, 32768u, 2u);
        CHECK(custom.enabled && custom.page_size == 32768u && custom.init_pages == 2u,
              "ctx=%d honors explicit page_size/init_pages override", ctx);
    }

    // 3. Elastic 16 GB Qwen4 Q2_K / Q3_K / Q4_0 @ 256K / 512K / 1M:
    //    Streaming KV (3/10 FA + 10/10 idx-K = 4,624 B/tok -> 4.52 GiB @ 1M) reserves 256K
    //    streaming working set upfront and keeps healthy K=4 decode windows within 10.2 GB.
    for (int ctx : { 262144, 524288, 1048576 }) {
        auto p_q2 = make_qwen4_q2k(10200, 16, /*elastic=*/true);
        p_q2.context_size = ctx;
        p_q2.kv_q8_0 = true;
        p_q2.kv_paged = true;
        p_q2.kv_streaming = true;
        p_q2.draft_swa = true;
        const auto plan_q2 = moe_plan_memory(p_q2);
        CHECK(plan_q2.kv_streaming && plan_q2.kv_q8_0, "Qwen4 Q2_K %dK streaming+Q8_0 flags set", ctx / 1024);
        CHECK(plan_q2.ubatch == 1024 && plan_q2.elastic_compute_cap == 256 && plan_q2.chunk.k == 4,
              "Qwen4 Q2_K 16G elastic %dK keeps u1024/ec256/K=4 (got u=%d ec=%d K=%d)",
              ctx / 1024, plan_q2.ubatch, plan_q2.elastic_compute_cap, plan_q2.chunk.k);
        // 512K-1M reserves 384K + 96 MiB QSA LRU headroom so 16 GB devices stay above OEM low-memory
        // watchers (e.g. ColorOS LOWMEM_WATCHER_EVENT) while keeping healthy K=4 decode windows.
        const int min_q2_w = (ctx >= 524288) ? 116 : 132;
        CHECK(plan_q2.total_slots >= min_q2_w && plan_q2.estimated_bytes <= 10200LL * kDecMB,
              "Qwen4 Q2_K 16G elastic %dK healthy W=%d (min=%d) est=%.2f GB",
              ctx / 1024, plan_q2.total_slots, min_q2_w, plan_q2.estimated_bytes / 1e9);

        auto p_q3 = make_qwen4_q3k(10200, 16, /*elastic=*/true);
        p_q3.context_size = ctx;
        p_q3.kv_q8_0 = true;
        p_q3.kv_paged = true;
        p_q3.kv_streaming = true;
        p_q3.draft_swa = true;
        const auto plan_q3 = moe_plan_memory(p_q3);
        const int min_q3_w = (ctx >= 524288) ? 56 : 68;
        CHECK(plan_q3.kv_streaming && plan_q3.chunk.k == 4 && plan_q3.total_slots >= min_q3_w &&
              plan_q3.estimated_bytes <= 10200LL * kDecMB,
              "Qwen4 Q3_K 16G elastic %dK healthy K=%d W=%d (min=%d) est=%.2f GB",
              ctx / 1024, plan_q3.chunk.k, plan_q3.total_slots, min_q3_w, plan_q3.estimated_bytes / 1e9);
    }

    // 3b. 512K/1M elastic streaming reserves strictly more extra_ctx headroom than 256K
    {
        auto p256 = make_qwen4_q2k(10200, 16, /*elastic=*/true);
        p256.context_size = 262144; p256.kv_q8_0 = true; p256.kv_paged = true; p256.kv_streaming = true; p256.draft_swa = true;
        auto p1m = p256; p1m.context_size = 1048576;
        const auto pl256 = moe_plan_memory(p256);
        const auto pl1m  = moe_plan_memory(p1m);
        CHECK(pl1m.extra_ctx_bytes >= pl256.extra_ctx_bytes + 500LL * kMiB,
              "1M elastic streaming reserves >= 500 MiB extra headroom over 256K (256K=%.1f MiB, 1M=%.1f MiB)",
              pl256.extra_ctx_bytes / (double) kMiB, pl1m.extra_ctx_bytes / (double) kMiB);
    }

    // 4. Elastic 12 GB Qwen4 Q2_K @ 256K fits cleanly within 8.5 GB with K=4 chunks
    {
        auto p12 = make_qwen4_q2k(8500, 12, /*elastic=*/true);
        p12.context_size = 262144;
        p12.kv_q8_0 = true;
        p12.kv_paged = true;
        p12.kv_streaming = true;
        p12.draft_swa = true;
        const auto plan12 = moe_plan_memory(p12);
        CHECK(plan12.kv_streaming && plan12.chunk.k == 4 && plan12.total_slots >= 80 &&
              plan12.estimated_bytes <= 8500LL * kDecMB,
              "Qwen4 Q2_K 12G elastic 256K: K=%d W=%d est=%.2f GB",
              plan12.chunk.k, plan12.total_slots, plan12.estimated_bytes / 1e9);
    }

    // 5. Non-elastic 16 GB Qwen4 Q2_K & Q3_K @ 1M:
    //    Must reserve full 4.52 GiB (4,624 MiB) streaming KV+idx minus 150 MiB base + 256 MiB
    //    capped QSA mask = 4,730 MiB extra_ctx_bytes, cap ubatch to 256 (avoiding u1024 permanent
    //    compute spike), and keep a healthy non-zero W within 10.2 GB!
    {
        auto p1m = make_qwen4_q2k(10200, 16, /*elastic=*/false);
        p1m.context_size = 1048576;
        p1m.kv_q8_0 = true;
        p1m.kv_paged = true;
        p1m.draft_swa = true;
        const auto plan1m = moe_plan_memory(p1m);
        // Exact math: 1,048,576 * (3*1088 + 10*136) = 4,624 MiB - 150 MiB base = 4,474 MiB + 256 MiB mask = 4,730 MiB
        CHECK(plan1m.kv_streaming, "non-elastic 1M auto-enables streaming KV accounting");
        CHECK(plan1m.extra_ctx_bytes == 4730LL * kMiB,
              "non-elastic 1M Qwen4 extra_ctx=%.1f MiB (expected 4730.0 MiB)",
              plan1m.extra_ctx_bytes / (double) kMiB);
        CHECK(plan1m.ubatch == 256 && plan1m.prefill_banks == 1,
              "non-elastic 1M caps ubatch=%d banks=%d", plan1m.ubatch, plan1m.prefill_banks);
        CHECK(plan1m.cache_slots >= 48 && plan1m.estimated_bytes <= 10200LL * kDecMB,
              "non-elastic 1M Qwen4 Q2_K healthy cache=%d est=%.2f GB",
              plan1m.cache_slots, plan1m.estimated_bytes / 1e9);

        auto p1m_q3 = make_qwen4_q3k(10200, 16, /*elastic=*/false);
        p1m_q3.context_size = 1048576;
        p1m_q3.kv_q8_0 = true;
        p1m_q3.kv_paged = true;
        p1m_q3.draft_swa = true;
        const auto plan1m_q3 = moe_plan_memory(p1m_q3);
        CHECK(plan1m_q3.kv_streaming && plan1m_q3.cache_slots >= 24 &&
              plan1m_q3.estimated_bytes <= 10200LL * kDecMB,
              "non-elastic 1M Qwen4 Q3_K healthy cache=%d est=%.2f GB",
              plan1m_q3.cache_slots, plan1m_q3.estimated_bytes / 1e9);
    }
}

static void test_physical_layout_grouping() {
    CHECK(kMoeMinBudgetMb == 5200 && kMoeDefaultBatch == 512 && kMoeDefaultDraft == 3,
          "unified MoE planner constants preserved");

    // 1. Homogeneous 40-layer physical layout must match scalar probe bit-for-bit.
    const size_t q2_mat = 344064; // 2048x512 Q2_K single family matrix
    const int64_t q2_exp = 3LL * (int64_t) q2_mat;
    const int64_t q2_layer = 256LL * q2_exp;

    auto scalar = make_qwen4_q2k(10200, 16, /*elastic=*/true);
    scalar.layer0_bytes = q2_layer;
    scalar.total_expert_bytes = 40LL * q2_layer;
    scalar.shared_pf_dec_pool = true;
    const auto plan_scalar = moe_plan_memory(scalar);

    auto grouped = scalar;
    grouped.layer0_bytes = 0;
    grouped.total_expert_bytes = 0;
    const llama_moe::expert_bank_key g_q2 { 1, nullptr, GGML_TYPE_Q2_K, 2048, 512, false, q2_mat, q2_mat, 1 };
    const llama_moe::expert_bank_key u_q2 { 2, nullptr, GGML_TYPE_Q2_K, 2048, 512, false, q2_mat, q2_mat, 1 };
    const llama_moe::expert_bank_key d_q2 { 3, nullptr, GGML_TYPE_Q2_K, 512, 2048, false, q2_mat, q2_mat, 1 };
    for (int32_t il = 0; il < 40; ++il) {
        grouped.layout.add(il, g_q2);
        grouped.layout.add(il, u_q2);
        grouped.layout.add(il, d_q2);
    }
    grouped.layout.finish();
    const auto plan_grouped = moe_plan_memory(grouped);

    CHECK(plan_grouped.slot_bytes == plan_scalar.slot_bytes &&
          plan_grouped.total_slots == plan_scalar.total_slots &&
          plan_grouped.cache_slots == plan_scalar.cache_slots &&
          plan_grouped.prefill_delta_slots == plan_scalar.prefill_delta_slots &&
          plan_grouped.prefill_delta_bytes == plan_scalar.prefill_delta_bytes &&
          plan_grouped.bank_bytes == plan_scalar.bank_bytes &&
          plan_grouped.estimated_bytes == plan_scalar.estimated_bytes &&
          plan_grouped.decode_estimated_bytes == plan_scalar.decode_estimated_bytes &&
          plan_grouped.shared_pf_dec_pool == plan_scalar.shared_pf_dec_pool,
          "homogeneous expert_layout matches scalar moe_plan_memory bit-for-bit");

    // 2. Heterogeneous per-layer quant (32 Q2_K layers + 8 Q4_0 layers) charges
    //    both physical pack groups in delta_stride and bank_bytes while preserving
    //    Design A+ delta_s = max(1, n_expert - cache_w).
    const size_t q4_mat = 589824; // 2048x512 Q4_0 single family matrix
    auto hetero = make_qwen4_q2k(12000, 16, /*elastic=*/true);
    hetero.layer0_bytes = 0;
    hetero.total_expert_bytes = 0;
    hetero.shared_pf_dec_pool = true;
    const llama_moe::expert_bank_key g_q4 { 1, nullptr, GGML_TYPE_Q4_0, 2048, 512, false, q4_mat, q4_mat, 1 };
    const llama_moe::expert_bank_key u_q4 { 2, nullptr, GGML_TYPE_Q4_0, 2048, 512, false, q4_mat, q4_mat, 1 };
    const llama_moe::expert_bank_key d_q4 { 3, nullptr, GGML_TYPE_Q4_0, 512, 2048, false, q4_mat, q4_mat, 1 };
    for (int32_t il = 0; il < 32; ++il) {
        hetero.layout.add(il, g_q2);
        hetero.layout.add(il, u_q2);
        hetero.layout.add(il, d_q2);
    }
    for (int32_t il = 32; il < 40; ++il) {
        hetero.layout.add(il, g_q4);
        hetero.layout.add(il, u_q4);
        hetero.layout.add(il, d_q4);
    }
    hetero.layout.finish();
    const auto plan_hetero = moe_plan_memory(hetero);
    CHECK(plan_hetero.slot_bytes == 32LL * 3LL * (int64_t) q2_mat + 8LL * 3LL * (int64_t) q4_mat,
          "heterogeneous layout exact slot_bytes=%lld", (long long) plan_hetero.slot_bytes);
    CHECK(plan_hetero.shared_pf_dec_pool &&
          plan_hetero.prefill_delta_slots == std::max(1, 256 - plan_hetero.cache_slots),
          "heterogeneous layout preserves Design A+ delta_s=%d (cache=%d)",
          plan_hetero.prefill_delta_slots, plan_hetero.cache_slots);
    CHECK(plan_hetero.bank_bytes > 0 && plan_hetero.decode_estimated_bytes < plan_hetero.estimated_bytes,
          "heterogeneous layout separates prefill peak from steady decode RAM");

    // 3. Unfinished expert_layout (groups populated without finish()) must throw cleanly.
    auto unfinished = hetero;
    unfinished.layout.delta_stride = 0;
    bool threw = false;
    try {
        (void) moe_plan_memory(unfinished);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    CHECK(threw, "unfinished expert_layout rejected with invalid_argument");

    // 4. Shared moe-memory-fixture.h helper constructs valid homogeneous and mixed layouts.
    auto via_fixture = make_qwen4_q2k(10200, 16, /*elastic=*/true);
    set_test_layout(via_fixture, {{20, 264241152LL}, {20, 402653184LL}});
    const auto plan_fixture = moe_plan_memory(via_fixture);
    CHECK(via_fixture.layout.groups.size() == 2 && via_fixture.layout.layer_bytes.size() == 40,
          "set_test_layout builds 2 distinct bank groups across 40 layers");
    CHECK(plan_fixture.bank_bytes > 0 && plan_fixture.cache_slots >= 32,
          "set_test_layout output plans cleanly (cache=%d, bank=%lld)",
          plan_fixture.cache_slots, (long long) plan_fixture.bank_bytes);
}

static void test_minicpm5_15b_moe() {
    auto make_mc5 = [](int budget_mb, int64_t ram_gb, int64_t layer_bytes, bool elastic, int ctx = 4096) {
        MoeMemoryProbe p{};
        p.budget_mb = budget_mb;
        p.context_size = ctx;
        p.phys_ram_bytes = ram_gb * kGiB;
        p.n_active_layers = 27;
        p.n_expert = 160;
        p.n_expert_used = 16;
        p.layer0_bytes = layer_bytes;
        p.total_expert_bytes = 27LL * layer_bytes;
        p.dense_bytes = 986587680LL;   // Q4_K mobile dense GGUF (~941 MiB)
        p.draft_bytes = 246325152LL;   // DSpark Q4_0 (~235 MiB)
        p.draft_n_max = 3;
        p.is_qwen4 = false;
        p.is_minicpm5 = true;
        p.is_hybrid_gdn = false;
        p.kv_q8_0 = moe_should_use_q8_kv(ctx, /*low_vmem=*/false, /*is_minicpm5=*/true);
        p.draft_kv_q8_0 = moe_should_use_q8_draft_kv(ctx, /*draft_swa=*/false, /*low_vmem=*/false, p.kv_q8_0);
        p.kv_paged = moe_should_use_paged_kv(ctx, /*low_vmem=*/false, budget_mb);
        p.phase_reuse = !elastic;
        p.chunk_paging = elastic;
        p.shared_pf_dec_pool = elastic;
        return p;
    };

    // 1. Attention layer count (1 leading dense + 27 MoE = 28) and exact 2x128=256 KV bytes/tok.
    {
        auto p = make_mc5(12400, 16, 216268800LL, /*elastic=*/true, 4096);
        CHECK(p.attention_layers() == 28, "MiniCPM5 attention_layers=%d (expected 28)", p.attention_layers());
        // Target 28*1024 + DSpark 5*1024 = 33,792 B/tok (F16); 28*544 + 5*1024 = 20,352 B/tok (Q8_0 target);
        // 28*544 + 5*544 = 17,952 B/tok (Q8_0 target + Q8_0 DSpark draft, saving 2,400 B/tok = -46.9% draft KV).
        CHECK(moe_kv_bytes_per_token(p, /*target_q8_0=*/false) == 33792LL,
              "MiniCPM5+DSpark F16 bpt=%lld (expected 33792)", (long long) moe_kv_bytes_per_token(p, false));
        CHECK(moe_kv_bytes_per_token(p, /*target_q8_0=*/true) == 20352LL,
              "MiniCPM5+DSpark Q8_0 bpt=%lld (expected 20352)", (long long) moe_kv_bytes_per_token(p, true));
        CHECK(moe_kv_bytes_per_token(p, /*target_q8_0=*/true, /*draft_q8_0=*/true) == 17952LL,
              "MiniCPM5+DSpark Q8_0+Q8_0 bpt=%lld (expected 17952)", (long long) moe_kv_bytes_per_token(p, true, true));
        p.draft_n_max = 0;
        CHECK(moe_kv_bytes_per_token(p, /*target_q8_0=*/true) == 15232LL,
              "MiniCPM5 target-only Q8_0 bpt=%lld (expected 15232)", (long long) moe_kv_bytes_per_token(p, true));
        auto p_fallback_layers = p;
        p_fallback_layers.n_active_layers = 0;
        p_fallback_layers.n_attention_layers = -1;
        CHECK(p_fallback_layers.attention_layers() == 28,
              "MiniCPM5 attention_layers with unset n_active_layers=%d (expected 28)",
              p_fallback_layers.attention_layers());
    }

    // 2. Context clamping: MiniCPM5 unlocks 128K on non-low_vmem, never 256K/1M,
    //    and caps at 16K (>=12 GB) / 8K (<12 GB) on low_vmem.
    {
        CHECK(moe_clamp_context_size(131072, false, false, false, 16LL * kGiB, /*is_minicpm5=*/true) == 131072,
              "MiniCPM5 16GB unlocks 128K");
        CHECK(moe_clamp_context_size(131072, false, false, false, 12LL * kGiB, /*is_minicpm5=*/true) == 131072,
              "MiniCPM5 12GB unlocks 128K");
        CHECK(moe_clamp_context_size(262144, false, false, false, 16LL * kGiB, /*is_minicpm5=*/true) == 131072,
              "MiniCPM5 caps at 128K (no 256K/1M streaming)");
        CHECK(moe_clamp_context_size(131072, false, false, true,  16LL * kGiB, /*is_minicpm5=*/true) == 16384,
              "MiniCPM5 low_vmem 16GB caps at 16K");
        CHECK(moe_clamp_context_size(131072, false, false, true,  12LL * kGiB, /*is_minicpm5=*/true) == 16384,
              "MiniCPM5 low_vmem 12GB caps at 16K");
        CHECK(moe_clamp_context_size(131072, false, false, true,  8LL  * kGiB, /*is_minicpm5=*/true) == 8192,
              "MiniCPM5 low_vmem 8GB caps at 8K");
        CHECK(moe_clamp_context_size(0,      false, false, false, 16LL * kGiB, /*is_minicpm5=*/true) == 16384,
              "Missing context defaults to 16K");
        CHECK(moe_clamp_context_size(0,      false, false, true,  8LL  * kGiB, /*is_minicpm5=*/true) == 8192,
              "Missing context on low_vmem 8GB all-attn clamps to 8K");
    }

    // 3. Q3_K Compact (216 MB/layer) on 16 GB (12,400 MB) and 12 GB (8,900 MB): full-resident W=160,
    //    prefetch=0 (100% cache hit), K=4x40, base=2 (2 chunks shrinkable), bank=160, ubatch=256.
    for (const auto & [budget_mb, ram_gb] : std::vector<std::pair<int, int64_t>>{{12400, 16}, {8900, 12}}) {
        const auto plan = moe_plan_memory(make_mc5(budget_mb, ram_gb, 216268800LL, /*elastic=*/true, 4096));
        CHECK(plan.n_expert == 160 && plan.n_expert_used == 16 && plan.n_active_layers == 27,
              "MiniCPM5 Q3_K %dMB dims (%d/%d/%d)", budget_mb, plan.n_expert, plan.n_expert_used, plan.n_active_layers);
        CHECK(plan.bank == 160 && plan.ubatch == 256,
              "MiniCPM5 Q3_K %dMB bank=%d ubatch=%d", budget_mb, plan.bank, plan.ubatch);
        CHECK(plan.total_slots == 160 && plan.cache_slots == 160 && plan.prefetch == 0,
              "MiniCPM5 Q3_K %dMB full-resident W=%d cache=%d pf=%d",
              budget_mb, plan.total_slots, plan.cache_slots, plan.prefetch);
        CHECK(plan.chunk.k == 4 && plan.chunk.chunk_slots == 40 && plan.chunk.base_chunks == 2,
              "MiniCPM5 Q3_K %dMB chunk K=%d cs=%d base=%d",
              budget_mb, plan.chunk.k, plan.chunk.chunk_slots, plan.chunk.base_chunks);
        CHECK(plan.estimated_bytes <= (int64_t) budget_mb * kDecMB,
              "MiniCPM5 Q3_K %dMB fits budget (est=%.2fGB)", budget_mb, plan.estimated_bytes / 1e9);
    }

    // 4. Q4_0 (283 MB/layer): full-resident W=160 on 16 GB (12,400 MB), elastic partial window on 12 GB (8,900 MB).
    {
        const auto p16 = moe_plan_memory(make_mc5(12400, 16, 283115520LL, /*elastic=*/true, 4096));
        CHECK(p16.total_slots == 160 && p16.cache_slots == 160 && p16.prefetch == 0 &&
              p16.chunk.k == 4 && p16.chunk.chunk_slots == 40 && p16.estimated_bytes <= 12400LL * kDecMB,
              "MiniCPM5 Q4_0 16G full-resident W=%d cache=%d pf=%d K=%d cs=%d est=%.2fGB",
              p16.total_slots, p16.cache_slots, p16.prefetch, p16.chunk.k, p16.chunk.chunk_slots,
              p16.estimated_bytes / 1e9);

        const auto p12 = moe_plan_memory(make_mc5(8900, 12, 283115520LL, /*elastic=*/true, 4096));
        CHECK(p12.total_slots < 160 && p12.cache_slots >= 16 && p12.chunk.k == 4 &&
              p12.chunk.chunk_slots >= 16 && p12.estimated_bytes <= 8900LL * kDecMB,
              "MiniCPM5 Q4_0 12G elastic partial W=%d cache=%d pf=%d K=%d cs=%d est=%.2fGB",
              p12.total_slots, p12.cache_slots, p12.prefetch, p12.chunk.k, p12.chunk.chunk_slots,
              p12.estimated_bytes / 1e9);
    }

    // 5. 128K Paged Q8_0 KV on 16 GB: stays full-resident W=160 with elastic chunk_paging for both Q3_K and Q4_0.
    for (int64_t layer_b : {216268800LL, 283115520LL}) {
        const auto p128k = moe_plan_memory(make_mc5(12400, 16, layer_b, /*elastic=*/true, 131072));
        CHECK(p128k.kv_q8_0 && !p128k.kv_streaming,
              "MiniCPM5 128K uses Q8_0 paged KV without 1M streamer");
        CHECK(p128k.total_slots == 160 && p128k.cache_slots == 160 && p128k.prefetch == 0 &&
              p128k.chunk.k == 4 && p128k.chunk.base_chunks == 2,
              "MiniCPM5 128K (layer=%lld) W=%d cache=%d K=%d base=%d",
              (long long) layer_b, p128k.total_slots, p128k.cache_slots, p128k.chunk.k, p128k.chunk.base_chunks);
        CHECK(p128k.estimated_bytes <= 12400LL * kDecMB,
              "MiniCPM5 128K fits 12.4 GB budget (est=%.2fGB)", p128k.estimated_bytes / 1e9);
    }

    // 6. Tight budget (5,200 MB) and low_vmem respect top-16 minimum cache slot floor (cache_slots >= 16).
    {
        const auto tight = moe_plan_memory(make_mc5(5200, 8, 283115520LL, /*elastic=*/true, 4096));
        CHECK(tight.cache_slots >= 16 && (tight.chunk.k == 0 || tight.chunk.chunk_slots >= 16),
              "MiniCPM5 tight 5.2GB respects top-16 floor (cache=%d K=%d cs=%d)",
              tight.cache_slots, tight.chunk.k, tight.chunk.chunk_slots);
        if (tight.chunk.k == 0) {
            CHECK(!tight.shared_pf_dec_pool && tight.prefill_delta_bytes == 0,
                  "chunk.k==0 disables shared_pf_dec_pool (shared=%d delta=%lld)",
                  tight.shared_pf_dec_pool ? 1 : 0, (long long) tight.prefill_delta_bytes);
        }

        auto lv = make_mc5(8500, 12, 216268800LL, /*elastic=*/false, 4096);
        lv.low_vmem = true;
        const auto plan_lv = moe_plan_memory(lv);
        CHECK(plan_lv.bank == 16 && plan_lv.ubatch == 1 && plan_lv.cache_slots == 16 && plan_lv.prefetch == 0,
              "MiniCPM5 low_vmem top-16 legal (bank=%d ubatch=%d cache=%d pf=%d)",
              plan_lv.bank, plan_lv.ubatch, plan_lv.cache_slots, plan_lv.prefetch);
    }

    // 7. Calibrated adaptive DSpark n_max_cap across all RAM tiers (16 GB: 7, 12 GB: 4, 8 GB / 5.2 GB: 3):
    //    verify base_chunks < K and K=4 fused SLAB_NX holds across Q3_K and Q4_0 (including 128K on 16 GB).
    {
        struct TierCase {
            int budget_mb;
            int64_t ram_gb;
            int64_t layer_bytes;
            int ctx;
            int draft_n_max;
            int expect_k;
            bool expect_full;
        };
        const TierCase cases[] = {
            // 16 GB Q3_K & Q4_0 (4K and 128K) with adaptive n_max_cap=7 (8-row FRID verify, base=3 < K=4)
            {12400, 16, 216268800LL,   4096, 7, 4, true},
            {12400, 16, 283115520LL,   4096, 7, 4, true},
            {10000, 16, 216268800LL,   4096, 7, 4, true},
            {10000, 16, 283115520LL,   4096, 7, 4, true},
            {12400, 16, 216268800LL, 131072, 7, 4, true},
            {12400, 16, 283115520LL, 131072, 7, 4, true},
            // Legacy n_max=6 also remains K=4, base=3 < 4
            {12400, 16, 216268800LL,   4096, 6, 4, true},
            {12400, 16, 283115520LL,   4096, 6, 4, true},
            // 12 GB Q3_K & Q4_0 with adaptive n_max_cap=4 (verify_rows=5, base <= 3 < K=4)
            { 8900, 12, 216268800LL,   4096, 4, 4, true},
            { 8900, 12, 283115520LL,   4096, 4, 4, false},
            { 8000, 12, 216268800LL,   4096, 4, 4, false},
            { 8000, 12, 283115520LL,   4096, 4, 4, false},
            // 8 GB (7,000 MB) and 5.2 GB (5,200 MB) with adaptive n_max_cap=3 (verify_rows=4)
            { 7000,  8, 216268800LL,   4096, 3, 4, false},
            { 7000,  8, 283115520LL,   4096, 3, 4, false},
            { 5200,  8, 216268800LL,   4096, 3, 4, false},
        };
        for (const auto & tc : cases) {
            auto p = make_mc5(tc.budget_mb, tc.ram_gb, tc.layer_bytes, /*elastic=*/true, tc.ctx);
            p.draft_n_max = tc.draft_n_max;
            const auto plan = moe_plan_memory(p);
            CHECK(plan.chunk.k == tc.expect_k,
                  "MiniCPM5 adaptive tier %dMB ctx=%d draft=%d: expected K=%d, got K=%d (W=%d cs=%d base=%d)",
                  tc.budget_mb, tc.ctx, tc.draft_n_max, tc.expect_k,
                  plan.chunk.k, plan.total_slots, plan.chunk.chunk_slots, plan.chunk.base_chunks);
            CHECK(plan.chunk.base_chunks > 0 && plan.chunk.base_chunks < plan.chunk.k,
                  "MiniCPM5 adaptive tier %dMB ctx=%d draft=%d: invalid base_chunks=%d >= K=%d",
                  tc.budget_mb, tc.ctx, tc.draft_n_max, plan.chunk.base_chunks, plan.chunk.k);
            if (tc.expect_full) {
                CHECK(plan.total_slots == 160 && plan.cache_slots == 160 && plan.prefetch == 0,
                      "MiniCPM5 adaptive tier %dMB ctx=%d expected full W=160 (got W=%d cache=%d pf=%d)",
                      tc.budget_mb, tc.ctx, plan.total_slots, plan.cache_slots, plan.prefetch);
            }
            CHECK(plan.estimated_bytes <= (int64_t) tc.budget_mb * kDecMB,
                  "MiniCPM5 adaptive tier %dMB ctx=%d exceeded budget (est=%.2fGB)",
                  tc.budget_mb, tc.ctx, plan.estimated_bytes / 1e9);
        }
    }

    // 8. Exact Q8_0 DSpark draft KV RAM savings at 8K / 16K / 32K (2,400 B/tok saved = 18.75 / 37.5 / 75 MiB)
    //    and resulting fixed_bytes / expert-window relief on 12 GB Q4_0.
    {
        for (const int ctx : {8192, 16384, 32768}) {
            auto p_f16 = make_mc5(8900, 12, 283115520LL, /*elastic=*/true, ctx);
            p_f16.draft_kv_q8_0 = false;
            auto p_q8 = p_f16;
            p_q8.draft_kv_q8_0 = true;

            const auto plan_f16 = moe_plan_memory(p_f16);
            const auto plan_q8  = moe_plan_memory(p_q8);
            const int64_t expected_saved = (int64_t) ctx * (5LL * (1024LL - 544LL));
            CHECK(!plan_f16.draft_kv_q8_0 && plan_q8.draft_kv_q8_0,
                  "MiniCPM5 %d ctx draft_kv_q8_0 flag propagated", ctx);
            CHECK(plan_f16.extra_ctx_bytes - plan_q8.extra_ctx_bytes == expected_saved,
                  "MiniCPM5 %d ctx Q8_0 DSpark extra_ctx saved=%lld B (expected %lld B)",
                  ctx, (long long) (plan_f16.extra_ctx_bytes - plan_q8.extra_ctx_bytes),
                  (long long) expected_saved);
            CHECK(plan_q8.total_slots >= plan_f16.total_slots,
                  "MiniCPM5 %d ctx Q8_0 DSpark preserves/grows W (%d vs %d)",
                  ctx, plan_q8.total_slots, plan_f16.total_slots);
        }
        // At 32K on a tight 12 GB Q4_0 budget (8,900 MB, slot=47.8 MiB), saving 75 MiB recovers >= 1 chunk step.
        auto p32_f16 = make_mc5(8900, 12, 283115520LL, /*elastic=*/true, 32768);
        p32_f16.draft_kv_q8_0 = false;
        auto p32_q8 = p32_f16;
        p32_q8.draft_kv_q8_0 = true;
        const auto pl32_f16 = moe_plan_memory(p32_f16);
        const auto pl32_q8  = moe_plan_memory(p32_q8);
        CHECK(pl32_q8.fixed_bytes < pl32_f16.fixed_bytes &&
              pl32_q8.total_slots >= pl32_f16.total_slots,
              "MiniCPM5 32K Q4_0 12G Q8_0 DSpark lowers fixed (%.1f -> %.1f MiB, W %d -> %d)",
              pl32_f16.fixed_bytes / (double) kMiB, pl32_q8.fixed_bytes / (double) kMiB,
              pl32_f16.total_slots, pl32_q8.total_slots);
    }
}

static void test_heavy_dense_mixed_quant_accounting() {
    // Tensor filter excludes demand-paged PLE, externalized *_exps.weight, and unused nextn layers.
    CHECK(moe_should_count_resident_dense_tensor("token_embd.weight", true, 40),
          "token_embd counted as resident dense");
    CHECK(moe_should_count_resident_dense_tensor("output.weight", true, 40),
          "output.weight counted as resident dense");
    CHECK(moe_should_count_resident_dense_tensor("blk.0.attn_q.weight", true, 40),
          "blk.0 dense attn counted");
    CHECK(moe_should_count_resident_dense_tensor("blk.39.ffn_gate_shexp.weight", true, 40),
          "blk.39 shared expert counted");
    CHECK(!moe_should_count_resident_dense_tensor("per_layer_token_embd.weight", true, 40),
          "PLE mmap table excluded from resident dense");
    CHECK(!moe_should_count_resident_dense_tensor("blk.12.ffn_gate_exps.weight", true, 40),
          "virtualized external expert tensor excluded when external experts attached");
    CHECK(moe_should_count_resident_dense_tensor("blk.12.ffn_gate_exps.weight", false, 40),
          "expert tensor counted when no external experts attached");
    CHECK(!moe_should_count_resident_dense_tensor("blk.40.attn_q.weight", true, 40),
          "unused nextn layer blk.40 excluded when effective_layers=40");
    CHECK(moe_should_count_resident_dense_tensor("blk.40.attn_q.weight", true, -1),
          "blk.40 counted when effective_layers unspecified");

    // Heavy-dense mixed-precision Qwen4 (e.g. Q8_0/BF16 dense = 3.24 GiB inside a 14.4 GB PLE GGUF):
    // exact resident_dense_bytes prevents the >= 4 GB heuristic from under-estimating dense RAM
    // by > 2 GiB and over-planning W=192 on 16 GB devices.
    auto p_legacy = make_qwen4_q3k(12600, 16, /*elastic=*/true);
    p_legacy.context_size = 16384;
    p_legacy.kv_q8_0 = true;
    p_legacy.kv_paged = true;
    p_legacy.draft_swa = true;
    p_legacy.shared_pf_dec_pool = true;
    p_legacy.dense_bytes = 15499644480LL; // 14.44 GB GGUF on disk
    p_legacy.total_expert_bytes = 12650000000LL;
    p_legacy.layer0_bytes = 316250000LL;

    auto p_probed = p_legacy;
    p_probed.resident_dense_bytes = 3481600000LL; // 3,320.3 MiB actual Q8_0/BF16 resident dense

    const auto plan_legacy = moe_plan_memory(p_legacy);
    const auto plan_probed = moe_plan_memory(p_probed);
    CHECK(plan_probed.fixed_bytes >= plan_legacy.fixed_bytes + 1800000000LL,
          "probed heavy dense adds >= 1.8 GB to fixed_bytes (probed=%.2f GiB vs legacy=%.2f GiB)",
          plan_probed.fixed_bytes / (double) (1024LL * 1024LL * 1024LL),
          plan_legacy.fixed_bytes / (double) (1024LL * 1024LL * 1024LL));
    CHECK(plan_probed.total_slots < plan_legacy.total_slots,
          "probed heavy dense shrinks planned window W=%d < legacy W=%d",
          plan_probed.total_slots, plan_legacy.total_slots);
    CHECK(plan_probed.chunk.k == 4 && plan_probed.estimated_bytes <= 12600LL * kDecMB,
          "probed heavy dense keeps valid K=%d W=%d est=%.2f GB <= 12.60 GB",
          plan_probed.chunk.k, plan_probed.total_slots, plan_probed.estimated_bytes / 1e9);
}

static void test_nonpaged_elastic_startup() {
    // Issue #350: 12 GB tier, 5.9 GiB available, 8.6 GB virtual ceiling.
    const int startup = moe_nonpaged_startup_budget_mb(8600, 6042);
    CHECK(startup == 3800, "5.9 GiB should select the low-RAM floor, got %d", startup);
    CHECK(moe_nonpaged_startup_budget_mb(3800, 6042) == 3800, "never increase a smaller budget");
    CHECK(moe_nonpaged_startup_budget_mb(8600, 0) == 3800, "respect low-RAM planner floor");
    CHECK(moe_nonpaged_startup_budget_mb(8600, -1) == 3800, "unreadable MemAvailable");
    CHECK(moe_nonpaged_startup_budget_mb(8600, 6656) == 4294, "convert MiB to decimal MB");
    CHECK(moe_nonpaged_startup_budget_mb(8600, 11000) == 8600, "ample headroom");
    CHECK(moe_nonpaged_startup_budget_mb(12600, 11585) == 9463, "legacy 2-arg dual-HTP startup");

    // 16 GB SM8750 nonpaged startup: target up to 8400 MB sweet spot (>= 8000 MB to unlock
    // ubatch=256/batch=512/banks=1 and W >= 128 on Q2_K/HQ2) with ~1.8 GiB MemAvailable reserve.
    const int s16_ample = moe_nonpaged_startup_budget_mb(12700, 11585, 16LL * kGiB);
    CHECK(s16_ample == 8400, "16 GB ample MemAvailable caps at 8400 MB sweet spot, got %d", s16_ample);
    const int s16_105g = moe_nonpaged_startup_budget_mb(12700, 10752, 16LL * kGiB);
    CHECK(s16_105g == 8400, "16 GB 10.5 GiB MemAvailable reaches 8400 MB sweet spot, got %d", s16_105g);
    const int s16_mid = moe_nonpaged_startup_budget_mb(12700, 9000, 16LL * kGiB);
    CHECK(s16_mid >= 7400 && s16_mid <= 7800, "16 GB tight 9000 MiB safely backs off to 7.4-7.8 GB, got %d", s16_mid);
    CHECK(moe_nonpaged_startup_budget_mb(6500, 11585, 16LL * kGiB) == 6500, "16 GB never exceeds requested_mb");
    CHECK(moe_nonpaged_startup_budget_mb(12700, -1, 16LL * kGiB) == 3800, "16 GB unreadable MemAvailable falls back to 3800");
    CHECK(moe_nonpaged_startup_budget_mb(12700, 2000, 16LL * kGiB) == 3800, "16 GB severe pressure falls back to 3800");
    // 24 GB+ devices must NOT be artificially capped at 8400 MB.
    CHECK(moe_nonpaged_startup_budget_mb(12700, 17000, 24LL * kGiB) == 12700, "24 GB ample MemAvailable stays uncapped");
    CHECK(moe_nonpaged_startup_budget_mb(12700, 12000, 24LL * kGiB) == 9898, "24 GB partial MemAvailable preserves full 2560 MiB reserve");
    // 12 GB and 8 GB devices keep the conservative 2560 MiB reserve.
    CHECK(moe_nonpaged_startup_budget_mb(8600, 6042, 12LL * kGiB) == 3800, "12 GB keeps conservative reserve");
    CHECK(moe_nonpaged_startup_budget_mb(8600, 6656, 8LL * kGiB) == 4294, "8 GB keeps conservative reserve");
    {
        // Healthy 16 GB SM8750 non-paged Q2_K (240 MiB/layer) and HQ2 (252 MiB/layer,
        // DFlashSpine zero-KV, 4K & 16K paged Q8 KV) at avail=10.5 GiB must unlock
        // ubatch >= 256, batch >= 512, banks=1, and W >= 128.
        auto p16_q2k = make_qwen4_q2k(s16_105g, 16, /*elastic=*/false);
        p16_q2k.layer0_bytes = 240LL * kMiB;
        p16_q2k.total_expert_bytes = 40LL * p16_q2k.layer0_bytes;
        p16_q2k.draft_n_max = 6;
        p16_q2k.phase_reuse = false;
        p16_q2k.kv_paged = true;
        const auto plan16_q2k = moe_plan_memory(p16_q2k);
        CHECK(plan16_q2k.ubatch >= 256 && plan16_q2k.batch >= 512 && plan16_q2k.prefill_banks == 1,
              "16 GB SM8750 nonpaged Q2_K unlocks ubatch>=256/batch>=512/banks=1 (got u=%d b=%d banks=%d)",
              plan16_q2k.ubatch, plan16_q2k.batch, plan16_q2k.prefill_banks);
        CHECK(plan16_q2k.total_slots >= 128 && plan16_q2k.prefetch >= 12,
              "16 GB SM8750 nonpaged Q2_K reaches W=%d >= 128 (pf=%d)",
              plan16_q2k.total_slots, plan16_q2k.prefetch);

        auto p16_hq2 = make_qwen4_q2k(s16_105g, 16, /*elastic=*/false); // 252 MiB/layer
        p16_hq2.draft_n_max = 6;
        p16_hq2.draft_zero_kv = true;
        p16_hq2.context_size = 16384;
        p16_hq2.kv_q8_0 = true;
        p16_hq2.kv_paged = true;
        p16_hq2.phase_reuse = false;
        const auto plan16_hq2 = moe_plan_memory(p16_hq2);
        CHECK(plan16_hq2.ubatch >= 256 && plan16_hq2.batch >= 512 && plan16_hq2.prefill_banks == 1,
              "16 GB SM8750 nonpaged HQ2 16K unlocks ubatch>=256/batch>=512/banks=1 (got u=%d b=%d banks=%d)",
              plan16_hq2.ubatch, plan16_hq2.batch, plan16_hq2.prefill_banks);
        CHECK(plan16_hq2.total_slots >= 128 && plan16_hq2.prefetch >= 12,
              "16 GB SM8750 nonpaged HQ2 16K reaches W=%d >= 128 (pf=%d)",
              plan16_hq2.total_slots, plan16_hq2.prefetch);
    }
    for (auto p : {make_qwen4_q2k(startup, 12, false), make_qwen4_q3k(startup, 12, false)}) {
        p.phase_reuse = false;  // standard dynamic window
        p.low_ram_slimming = true;
        p.kv_paged = true;
        const auto plan = moe_plan_memory(p);
        CHECK(plan.estimated_bytes <= startup * kDecMB, "fallback window fits physical budget");
        CHECK(plan.chunk.k == 0 && !plan.shared_pf_dec_pool, "no paged-only allocations");
    }
}

static void test_ram_tier_boundaries() {
    CHECK(mobiinfer::ram_tier_from_bytes(0) == mobiinfer::RamTier::UNKNOWN,
          "unknown RAM stays unknown");
    CHECK(mobiinfer::ram_tier_from_decimal_mb(8000) == mobiinfer::RamTier::RAM_8G,
          "8 GB RAM uses the 8 GB tier");
    CHECK(mobiinfer::ram_tier_from_decimal_mb(16000) == mobiinfer::RamTier::RAM_16G,
          "16 GB RAM uses the 16 GB tier");
    CHECK(mobiinfer::ram_tier_from_decimal_mb(24000) == mobiinfer::RamTier::RAM_24G_PLUS,
          "24 GB RAM uses the 24 GB+ tier");
    CHECK(mobiinfer::ram_tier_from_decimal_mb(24000) >= mobiinfer::RamTier::RAM_16G,
          "24 GB RAM retains the >=16 GB policy");
}

static void test_draft_zero_kv_and_mix23_alignment() {
    // P1-5: Zero-KV drafts (DRAFT_DSPINE / DRAFT_MTP) must NOT subtract phantom
    // 5-layer draft KV bytes (170-320 MiB at 32K) from the MoE decode pool budget.
    auto p_phantom = make_qwen4_q2k(10200, 16, /*elastic=*/true);
    p_phantom.context_size = 32768;
    p_phantom.kv_q8_0 = true;
    p_phantom.kv_paged = true;
    p_phantom.draft_n_max = 6;
    p_phantom.draft_swa = false;
    p_phantom.draft_kv_q8_0 = false;
    p_phantom.draft_zero_kv = false;

    auto p_zero = p_phantom;
    p_zero.draft_zero_kv = true;

    auto p_nodraft = p_phantom;
    p_nodraft.draft_n_max = 0;

    // moe_kv_bytes_per_token excludes 5 * 2048 = 10,240 B/tok when draft_zero_kv == true.
    const int64_t bpt_phantom = moe_kv_bytes_per_token(p_phantom, /*target_q8_0=*/false);
    const int64_t bpt_zero    = moe_kv_bytes_per_token(p_zero,    /*target_q8_0=*/false);
    const int64_t bpt_nodraft = moe_kv_bytes_per_token(p_nodraft, /*target_q8_0=*/false);
    CHECK(bpt_phantom == 33280LL && bpt_zero == 23040LL && bpt_zero == bpt_nodraft,
          "draft_zero_kv skips 10240 B/tok F16 draft KV (phantom=%lld zero=%lld nodraft=%lld)",
          (long long) bpt_phantom, (long long) bpt_zero, (long long) bpt_nodraft);

    const auto plan_phantom = moe_plan_memory(p_phantom);
    const auto plan_zero    = moe_plan_memory(p_zero);
    const auto plan_nodraft = moe_plan_memory(p_nodraft);
    const int64_t saved_bytes = plan_phantom.extra_ctx_bytes - plan_zero.extra_ctx_bytes;
    CHECK(plan_zero.extra_ctx_bytes == plan_nodraft.extra_ctx_bytes,
          "draft_zero_kv extra_ctx_bytes (%.1f MiB) matches no-draft (%.1f MiB)",
          plan_zero.extra_ctx_bytes / (double) kMiB, plan_nodraft.extra_ctx_bytes / (double) kMiB);
    // 32K F16 draft KV (320 MiB) minus 4K F16 baseline (40 MiB) = 280 MiB reclaimed!
    CHECK(saved_bytes == 280LL * kMiB,
          "draft_zero_kv reclaims 280 MiB at 32K F16 draft (saved=%.1f MiB)",
          saved_bytes / (double) kMiB);
    CHECK(plan_zero.verify_rows == 7,
          "draft_zero_kv keeps verify_rows=%d for n_max=6", plan_zero.verify_rows);
    CHECK(plan_zero.total_slots >= plan_phantom.total_slots + 4,
          "draft_zero_kv reclaims >= 4 decode slots/layer (zero W=%d vs phantom W=%d)",
          plan_zero.total_slots, plan_phantom.total_slots);

    // Also verify Q8_0 draft comparison (170 MiB - 40 MiB = 130 MiB) and low_vmem path.
    auto p_phantom_q8 = p_phantom;
    p_phantom_q8.draft_kv_q8_0 = true;
    const auto plan_phantom_q8 = moe_plan_memory(p_phantom_q8);
    CHECK(plan_phantom_q8.extra_ctx_bytes - plan_zero.extra_ctx_bytes == 130LL * kMiB,
          "draft_zero_kv reclaims 130 MiB vs Q8_0 32K draft (saved=%.1f MiB)",
          (plan_phantom_q8.extra_ctx_bytes - plan_zero.extra_ctx_bytes) / (double) kMiB);

    auto p_low = p_zero;
    p_low.low_vmem = true;
    p_low.context_size = 16384;
    p_low.kv_q8_0 = false;
    auto p_low_phantom = p_low;
    p_low_phantom.draft_zero_kv = false;
    const auto plan_low_zero    = moe_plan_memory(p_low);
    const auto plan_low_phantom = moe_plan_memory(p_low_phantom);
    CHECK(plan_low_phantom.extra_ctx_bytes - plan_low_zero.extra_ctx_bytes == 12288LL * 10240LL,
          "low_vmem draft_zero_kv skips 12K * 10240 B/tok draft KV");

    // P1-4 Mix23 alignment: L0 = IQ3 (333 MiB) but avg = 259 MiB -> Q2_K u1024/b1024/pb2
    auto p_mix23 = make_qwen4_q2k(10200, 16, /*elastic=*/true);
    p_mix23.layer0_bytes = 333LL * kMiB;
    p_mix23.total_expert_bytes = 40LL * 259LL * kMiB;
    p_mix23.draft_n_max = 6;
    p_mix23.draft_zero_kv = true;
    const auto plan_mix23 = moe_plan_memory(p_mix23);
    CHECK(plan_mix23.ubatch == 1024 && plan_mix23.batch == 1024 && plan_mix23.prefill_banks == 2,
          "Mix23 (L0=333MiB, avg=259MiB) plans Q2_K u1024/b1024/pb2 (got u=%d b=%d pb=%d)",
          plan_mix23.ubatch, plan_mix23.batch, plan_mix23.prefill_banks);
}

static void test_qwen3_static_banks() {
    using namespace mobiinfer;

    // The tiled Q4_K_M bundle has 24 Q6_K and 24 Q4_K down projections,
    // with both types occurring on each side of a two-session split.
    MoeMemoryProbe p{};
    p.budget_mb = 12600;
    p.context_size = 16384;
    p.phys_ram_bytes = 16LL * kGiB;
    p.n_active_layers = 48;
    p.n_expert = 128;
    p.n_expert_used = 8;
    p.is_hybrid_gdn = p.phase_reuse = p.chunk_paging = false;
    p.kv_q8_0 = true;
    p.resident_dense_bytes = 997554176;
    p.layer0_bytes = 408 * kMiB;
    p.total_expert_bytes = 24 * (408 + 360) * kMiB;
    nlohmann::json entries = nlohmann::json::array();
    for (int il = 0; il < 48; ++il) {
        for (const char * family : {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"}) {
            const bool down = std::string(family) == "ffn_down_exps";
            const bool q6 = down && il % 2 == 0;
            entries.push_back({{"layer", il}, {"tensor_family", family}, {"quant_type", q6 ? "Q6_K" : "Q4_K"},
                               {"shape", {down ? 768 : 2048, down ? 2048 : 768, 128}},
                               {"bytes_per_expert", q6 ? 1290240 : 884736}});
        }
    }
    const auto pack = [](void *, const void *, int type, int64_t ne0, int64_t ne1) -> size_t {
        if (ne0 * ne1 != 2048 * 768) return 0;
        return type == GGML_TYPE_Q6_K ? 1376256 : 983040;
    };
    int handles[2] = {};
    const auto a = reinterpret_cast<ggml_backend_dev_t>(&handles[0]);
    const auto b = reinterpret_cast<ggml_backend_dev_t>(&handles[1]);
    const auto legacy = moe_plan_memory(p);
    p.layout = qwen3_static_layout(p, entries, a, nullptr, pack);
    CHECK(p.layout.groups.size() == 4 && moe_plan_memory(p).bank_bytes == 528 * kMiB,
          "Qwen3 single HTP requires four prefill banks");
    p.layout = qwen3_static_layout(p, entries, a, b, pack);
    const auto dual = moe_plan_memory(p);
    CHECK(p.layout.groups.size() == 8 && dual.bank_bytes == 1056 * kMiB &&
          dual.bank_bytes - legacy.bank_bytes == 648 * kMiB && dual.slot_bytes == 144 * kMiB,
          "Qwen3 mixed down matrices and both HTP devices must be charged");
    CHECK(dual.total_slots < legacy.total_slots && dual.estimated_bytes <= p.budget_mb * kDecMB,
          "Qwen3 fixed pool must fit after accounting for all physical banks");
    CHECK(qwen3_static_budget_mb(12600, 10743, p.phys_ram_bytes) == 9377 &&
          qwen3_static_budget_mb(7800, 10743, p.phys_ram_bytes) == 7800 &&
          qwen3_static_budget_mb(12600, 1800, p.phys_ram_bytes) == 0 &&
          qwen3_static_budget_mb(12600, -1, p.phys_ram_bytes) == kMoeMinBudgetMb &&
          qwen3_static_budget_mb(15000, 19000, 24 * kGiB) == 15000,
          "Qwen3 respect both available memory and the requested upper bound");
    // On the P0110 dual HTP build, MemAvailable needed about 250 ms to
    // recover after unload. A real shortfall must still clamp at the deadline.
    const int transient = qwen3_static_budget_mb(7800, 5885, p.phys_ram_bytes);
    const int settled = qwen3_static_budget_mb(7800, 10681, p.phys_ram_bytes);
    CHECK(transient == 4283 && qwen3_release_poll_ms(42, 7800, transient) == 25 &&
          settled == 7800 && qwen3_release_poll_ms(250, 7800, settled) == 0,
          "re-read only while a recent unload limits the Qwen3 window");
    CHECK(qwen3_release_poll_ms(-1, 7800, transient) == 0 &&
          qwen3_release_poll_ms(499, 7800, transient) == 1 &&
          qwen3_release_poll_ms(500, 7800, transient) == 0 &&
          qwen3_release_poll_ms(900, 7800, transient) == 0,
          "Qwen3 release check must stop at its original deadline");
    p.budget_mb = qwen3_static_budget_mb(12600, 10743, p.phys_ram_bytes);
    const auto bounded = moe_plan_memory(p);
    CHECK(bounded.total_slots < dual.total_slots && bounded.estimated_bytes <= p.budget_mb * kDecMB &&
          qwen3_static_fits(p, bounded, bounded.total_slots, bounded.bank, bounded.prefill_banks),
          "Qwen3 static window must shrink before model allocation");
    CHECK(!qwen3_static_fits(p, bounded, 64, bounded.bank, bounded.prefill_banks) &&
          !qwen3_static_fits(p, bounded, bounded.total_slots, bounded.bank, 2),
          "Qwen3 explicit cache and bank overrides must respect the memory ceiling");
    p.low_ram_slimming = true;
    p.budget_mb = 3800;
    const auto floor = moe_plan_memory(p);
    CHECK(floor.total_slots == 8 && floor.estimated_bytes > p.budget_mb * kDecMB &&
          !qwen3_static_fits(p, floor, floor.total_slots, floor.bank, floor.prefill_banks),
          "a valid top-k window alone does not guarantee enough memory");
    auto invalid = entries;
    invalid[0]["layer"] = 1ULL << 32;
    CHECK(qwen3_static_layout(p, invalid, a, b, pack).groups.empty(),
          "oversize layer numbers must not wrap to a valid Qwen3 layer");
    invalid = entries;
    invalid[0]["shape"][1] = 768.25;
    CHECK(qwen3_static_layout(p, invalid, a, b, pack).groups.empty(),
          "fractional shapes must not reach the packer");
    invalid = entries;
    invalid[0].erase("tensor_family");
    CHECK(qwen3_static_layout(p, invalid, a, b, pack).groups.empty() &&
          qwen3_static_layout(p, entries, a, b, nullptr).groups.empty(),
          "incomplete manifests and a missing packer use legacy accounting");
    ++p.total_expert_bytes;
    CHECK(qwen3_static_layout(p, entries, a, b, pack).groups.empty(),
          "Qwen3 manifest must agree with the on-disk file lengths");
    --p.total_expert_bytes;
    p.layout = {};
    p.layer0_bytes = 0;
    const auto fallback = moe_plan_memory(p);
    p.budget_mb = int((fallback.estimated_bytes + kDecMB - 1) / kDecMB);
    CHECK(qwen3_static_fits(p, fallback, fallback.total_slots, fallback.bank, fallback.prefill_banks) &&
          !qwen3_static_fits(p, fallback, fallback.total_slots, fallback.bank * 2, fallback.prefill_banks),
          "Qwen3 legacy estimates can only cover the bank width used by the planner");
    --p.budget_mb;
    CHECK(!qwen3_static_fits(p, fallback, fallback.total_slots, fallback.bank, fallback.prefill_banks),
          "Qwen3 legacy estimates must still charge prefill when layer zero is absent");
    entries[0] = entries[1];
    CHECK(qwen3_static_layout(p, entries, a, b, pack).groups.empty(),
          "duplicate family must not publish a partial Qwen3 layout");
}

static void test_low_vmem_static_window_estimate() {
    auto probe = make_qwen4_q2k(8400, 16, false);
    probe.low_vmem = true;
    probe.context_size = 4096;
    probe.draft_n_max = 0;
    const auto plan = moe_plan_memory(probe);

    const auto baseline = moe_low_vmem_window_estimate(plan, 8, 0, 16);
    CHECK(baseline.pool_bytes == 315 * kMiB && baseline.estimated_bytes == plan.estimated_bytes &&
          baseline.decode_estimated_bytes == plan.decode_estimated_bytes,
          "explicit eight slots match the automatic low-VMEM estimate");
    const auto wide = moe_low_vmem_window_estimate(plan, 96, 0, 32);
    CHECK(wide.pool_bytes == 3780 * kMiB && wide.estimated_bytes == 8613617280LL &&
          wide.decode_estimated_bytes == wide.estimated_bytes && plan.cache_slots == 8,
          "report the wider window without changing the automatic plan");
    const auto fit = moe_low_vmem_window_estimate(plan, 96, 4, 16);
    const auto disabled = moe_low_vmem_window_estimate(plan, 96, 5, 16);
    CHECK(fit.prefetch == 4 && fit.pool_bytes == 100 * plan.slot_bytes &&
          disabled.prefetch == 0 && disabled.pool_bytes == wide.pool_bytes,
          "include only prefetch staging slots that fit the selected bank");
    const auto full = moe_low_vmem_window_estimate(plan, 240, 16, 64);
    CHECK(full.pool_bytes == probe.total_expert_bytes, "full window includes every slot exactly once");

    probe.context_size = 16384;
    const auto longer = moe_plan_memory(probe);
    CHECK(moe_low_vmem_window_estimate(longer, 96, 0, 16).estimated_bytes ==
              wide.estimated_bytes + longer.extra_ctx_bytes, "keep the extra context charge");
    auto large = plan;
    constexpr int64_t limit = std::numeric_limits<int64_t>::max();
    large.slot_bytes = limit / 96;
    const auto sum = moe_low_vmem_window_estimate(large, 96, 0, 16);
    CHECK(sum.pool_bytes < limit && sum.estimated_bytes == limit, "saturate the diagnostic sum");
    ++large.slot_bytes;
    const auto product = moe_low_vmem_window_estimate(large, 96, 0, 16);
    std::printf("  saturate the diagnostic product\n");
    CHECK(product.pool_bytes == limit && product.decode_estimated_bytes == limit,
          "saturate the diagnostic product");
}

static void test_tq4_tq3_kv_accounting_and_slots() {
    // 1. Exact block byte-rate helpers (ggml-common.h: block_tq4_0 = 66 B / 128 vals,
    //    block_tq3_0 = 50 B / 128 vals, block_q8_0 = 34 B / 32 vals = 136 B / 128 vals,
    //    F16 = 256 B / 128 vals).
    CHECK(moe_kv_bytes_per_128_elems(MoeKvType::F16)   == 256LL, "F16 256 B/128");
    CHECK(moe_kv_bytes_per_128_elems(MoeKvType::Q8_0)  == 136LL, "Q8_0 136 B/128");
    CHECK(moe_kv_bytes_per_128_elems(MoeKvType::TQ4_0) == 66LL,  "TQ4_0 66 B/128");
    CHECK(moe_kv_bytes_per_128_elems(MoeKvType::TQ3_0) == 50LL,  "TQ3_0 50 B/128");
    CHECK(moe_kv_attn_layer_bpt(false, MoeKvType::TQ4_0, MoeKvType::TQ4_0) == 528LL,
          "512-dim TQ4_0/TQ4_0 attn layer bpt=528");
    CHECK(moe_kv_attn_layer_bpt(false, MoeKvType::TQ3_0, MoeKvType::TQ3_0) == 400LL,
          "512-dim TQ3_0/TQ3_0 attn layer bpt=400");
    CHECK(moe_kv_attn_layer_bpt(false, MoeKvType::TQ4_0, MoeKvType::Q8_0) == 808LL,
          "512-dim mixed TQ4_0/Q8_0 attn layer bpt=808");
    CHECK(moe_kv_attn_layer_bpt(false, MoeKvType::TQ4_0, MoeKvType::F16) == 1288LL,
          "512-dim mixed TQ4_0/F16 attn layer bpt=1288");
    CHECK(moe_kv_attn_layer_bpt(true, MoeKvType::TQ4_0, MoeKvType::TQ4_0) == 264LL,
          "MiniCPM5 256-dim TQ4_0/TQ4_0 attn layer bpt=264");
    CHECK(moe_kv_qwen4_idx_layer_bpt(MoeKvType::TQ4_0) == 66LL,
          "Qwen4 K-only idx TQ4_0 bpt=66");

    // 2. 100% bit-identical F16 and Q8_0 parity between legacy bools and explicit MoeKvType.
    for (int ctx : { 4096, 16384, 32768 }) {
        for (bool use_q8 : { false, true }) {
            auto leg = make_qwen4_q2k(10200, 16, /*elastic=*/true);
            leg.context_size = ctx;
            leg.kv_paged = (ctx > 4096);
            leg.kv_q8_0 = use_q8;
            leg.draft_zero_kv = true;

            auto exp = leg;
            exp.kv_q8_0 = false;
            exp.kv_type_k = use_q8 ? MoeKvType::Q8_0 : MoeKvType::F16;
            exp.kv_type_v = use_q8 ? MoeKvType::Q8_0 : MoeKvType::F16;

            const auto p_leg = moe_plan_memory(leg);
            const auto p_exp = moe_plan_memory(exp);
            CHECK(p_leg.extra_ctx_bytes == p_exp.extra_ctx_bytes &&
                  p_leg.fixed_bytes == p_exp.fixed_bytes &&
                  p_leg.total_slots == p_exp.total_slots &&
                  p_leg.estimated_bytes == p_exp.estimated_bytes,
                  "Qwen4 ctx=%d q8=%d legacy vs explicit parity", ctx, use_q8 ? 1 : 0);
        }
    }

    // 3. Real-silicon nubia Qwen4 16K/32K KV footprint ratios:
    //    F16   = 360.00 MiB @ 16K / 720.00 MiB @ 32K
    //    Q8_0  = 191.25 MiB @ 16K / 382.50 MiB @ 32K (53.125% of F16)
    //    TQ4_0 =  92.8125 MiB @ 16K / 185.625 MiB @ 32K (25.78125% of F16, 196.875 MiB saved vs Q8_0 @ 32K)
    //    TQ3_0 =  70.3125 MiB @ 16K / 140.625 MiB @ 32K (19.53125% of F16)
    {
        const int64_t q4_f16_16k   = 16384LL * 10LL * (moe_kv_attn_layer_bpt(false, MoeKvType::F16,   MoeKvType::F16)   + moe_kv_qwen4_idx_layer_bpt(MoeKvType::F16));
        const int64_t q4_q8_16k    = 16384LL * 10LL * (moe_kv_attn_layer_bpt(false, MoeKvType::Q8_0,  MoeKvType::Q8_0)  + moe_kv_qwen4_idx_layer_bpt(MoeKvType::Q8_0));
        const int64_t q4_tq4_16k   = 16384LL * 10LL * (moe_kv_attn_layer_bpt(false, MoeKvType::TQ4_0, MoeKvType::TQ4_0) + moe_kv_qwen4_idx_layer_bpt(MoeKvType::TQ4_0));
        const int64_t q4_tq3_16k   = 16384LL * 10LL * (moe_kv_attn_layer_bpt(false, MoeKvType::TQ3_0, MoeKvType::TQ3_0) + moe_kv_qwen4_idx_layer_bpt(MoeKvType::TQ3_0));
        CHECK(q4_f16_16k == 360LL * kMiB,            "16K F16 = 360 MiB");
        CHECK(q4_q8_16k  == 191LL * kMiB + kMiB / 4, "16K Q8_0 = 191.25 MiB");
        CHECK(q4_tq4_16k * 256LL == q4_f16_16k * 66LL, "16K TQ4_0 = 25.78125%% of F16 (92.8125 MiB)");
        CHECK(q4_tq3_16k * 256LL == q4_f16_16k * 50LL, "16K TQ3_0 = 19.53125%% of F16 (70.3125 MiB)");
        CHECK(2LL * (q4_q8_16k - q4_tq4_16k) == 196LL * kMiB + (7LL * kMiB) / 8,
              "32K TQ4_0 vs Q8_0 exact savings = 196.875 MiB");
    }

    // 4. Qwen4 Q2_K 16G (both non-elastic phase-reuse and elastic chunk_paging) converts
    //    TQ4_0 16K/32K KV RAM savings into lower fixed_bytes and extra resident MoE slots W.
    for (const bool elastic : { false, true }) {
        for (const int ctx : { 16384, 32768 }) {
            auto p_q8 = make_qwen4_q2k(10200, 16, elastic);
            p_q8.context_size  = ctx;
            p_q8.kv_paged      = true;
            p_q8.draft_zero_kv = true;
            p_q8.kv_q8_0       = true;
            p_q8.kv_type_k     = MoeKvType::Q8_0;
            p_q8.kv_type_v     = MoeKvType::Q8_0;

            auto p_tq4 = p_q8;
            p_tq4.kv_type_k = MoeKvType::TQ4_0;
            p_tq4.kv_type_v = MoeKvType::TQ4_0;

            auto p_tq3 = p_q8;
            p_tq3.kv_type_k = MoeKvType::TQ3_0;
            p_tq3.kv_type_v = MoeKvType::TQ3_0;

            auto p_mix = p_q8;
            p_mix.kv_type_k = MoeKvType::TQ4_0;
            p_mix.kv_type_v = MoeKvType::Q8_0;

            const auto plan_q8  = moe_plan_memory(p_q8);
            const auto plan_tq4 = moe_plan_memory(p_tq4);
            const auto plan_tq3 = moe_plan_memory(p_tq3);
            const auto plan_mix = moe_plan_memory(p_mix);

            CHECK(plan_tq4.kv_type_k == MoeKvType::TQ4_0 && plan_tq4.kv_type_v == MoeKvType::TQ4_0,
                  "Qwen4 %dK elastic=%d propagates TQ4_0 types", ctx / 1024, elastic ? 1 : 0);
            if (ctx == 32768) {
                const int64_t saved_32k = plan_q8.extra_ctx_bytes - plan_tq4.extra_ctx_bytes;
                CHECK(saved_32k == 196LL * kMiB + (7LL * kMiB) / 8,
                      "Qwen4 32K elastic=%d TQ4_0 saves exact 196.875 MiB vs Q8_0 (got %.3f MiB)",
                      elastic ? 1 : 0, saved_32k / (double) kMiB);
                CHECK(plan_tq3.fixed_bytes < plan_tq4.fixed_bytes &&
                      plan_tq4.fixed_bytes < plan_mix.fixed_bytes &&
                      plan_mix.fixed_bytes < plan_q8.fixed_bytes,
                      "Qwen4 32K elastic=%d fixed ordering: TQ3 < TQ4 < TQ4/Q8 < Q8",
                      elastic ? 1 : 0);
                CHECK(plan_tq4.total_slots > plan_q8.total_slots,
                      "Qwen4 32K elastic=%d TQ4_0 gains extra W slots (%d > %d)",
                      elastic ? 1 : 0, plan_tq4.total_slots, plan_q8.total_slots);
            } else {
                // At 16K paged Qwen4 with zero-KV draft, both TQ3 (70.31 MiB) and TQ4 (92.81 MiB)
                // stay below the 110 MiB 4K F16 baseline (so extra_kv clamps to 0), while Q8_0 (191.25 MiB)
                // charges 81.25 MiB extra_kv.
                const int64_t saved_16k = plan_q8.extra_ctx_bytes - plan_tq4.extra_ctx_bytes;
                CHECK(saved_16k == 81LL * kMiB + kMiB / 4,
                      "Qwen4 16K elastic=%d TQ4_0 saves 81.25 MiB extra_ctx vs Q8_0 (got %.3f MiB)",
                      elastic ? 1 : 0, saved_16k / (double) kMiB);
                CHECK(plan_tq3.fixed_bytes == plan_tq4.fixed_bytes &&
                      plan_tq4.fixed_bytes < plan_mix.fixed_bytes &&
                      plan_mix.fixed_bytes < plan_q8.fixed_bytes,
                      "Qwen4 16K elastic=%d fixed ordering: TQ3 == TQ4 (clamped) < TQ4/Q8 < Q8",
                      elastic ? 1 : 0);
                CHECK(plan_tq4.total_slots >= plan_q8.total_slots,
                      "Qwen4 16K elastic=%d TQ4_0 preserves/gains W slots (%d >= %d)",
                      elastic ? 1 : 0, plan_tq4.total_slots, plan_q8.total_slots);
            }
        }
    }

    // 4b. Non-paged Qwen4 charges the same K-only indexer rate as paged Qwen4.
    //     Slot alignment can absorb the savings at this budget.
    {
        auto q4_16k_q8 = make_qwen4_q2k(10150, 16, /*elastic=*/false);
        q4_16k_q8.context_size  = 16384;
        q4_16k_q8.kv_paged      = false;
        q4_16k_q8.draft_zero_kv = true;
        q4_16k_q8.kv_q8_0       = true;
        q4_16k_q8.kv_type_k     = MoeKvType::Q8_0;
        q4_16k_q8.kv_type_v     = MoeKvType::Q8_0;

        auto q4_16k_tq4 = q4_16k_q8;
        q4_16k_tq4.kv_type_k = MoeKvType::TQ4_0;
        q4_16k_tq4.kv_type_v = MoeKvType::TQ4_0;

        const auto pl_q8  = moe_plan_memory(q4_16k_q8);
        const auto pl_tq4 = moe_plan_memory(q4_16k_tq4);
        CHECK(pl_tq4.extra_ctx_bytes < pl_q8.extra_ctx_bytes,
              "Qwen4 16K non-paged TQ4_0 charges fewer context bytes");
        CHECK(pl_tq4.total_slots >= pl_q8.total_slots,
              "Qwen4 16K non-paged TQ4_0 preserves or gains W slots (%d >= %d)",
              pl_tq4.total_slots, pl_q8.total_slots);
    }

    // 5. Qwen3.5 Q2_K 16G 16K/32K paged KV: TQ4_0 saves 87.5 MiB @ 16K and 175 MiB @ 32K vs Q8_0
    //    and yields extra resident MoE slots W.
    for (const int ctx : { 16384, 32768 }) {
        const int budget_mb = (ctx == 16384) ? 10150 : 10200;
        auto p_q8 = make_qwen35(budget_mb, 16, 310378496LL, 1295504224LL, /*elastic=*/true);
        p_q8.context_size = ctx;
        p_q8.kv_paged     = true;
        p_q8.kv_q8_0      = true;
        p_q8.kv_type_k    = MoeKvType::Q8_0;
        p_q8.kv_type_v    = MoeKvType::Q8_0;

        auto p_tq4 = p_q8;
        p_tq4.kv_type_k = MoeKvType::TQ4_0;
        p_tq4.kv_type_v = MoeKvType::TQ4_0;

        const auto plan_q8  = moe_plan_memory(p_q8);
        const auto plan_tq4 = moe_plan_memory(p_tq4);
        const int64_t expected_saved = (ctx == 16384) ? (87LL * kMiB + kMiB / 2) : (175LL * kMiB);
        CHECK(plan_q8.extra_ctx_bytes - plan_tq4.extra_ctx_bytes == expected_saved,
              "Qwen3.5 %dK TQ4_0 vs Q8_0 exact delta=%.2f MiB (expected %.2f MiB)",
              ctx / 1024, (plan_q8.extra_ctx_bytes - plan_tq4.extra_ctx_bytes) / (double) kMiB,
              expected_saved / (double) kMiB);
        CHECK(plan_tq4.total_slots > plan_q8.total_slots,
              "Qwen3.5 %dK TQ4_0 gains extra W slots (%d > %d)",
              ctx / 1024, plan_tq4.total_slots, plan_q8.total_slots);
    }

    // 6. low_vmem per-token accounting respects TQ4_0.
    {
        auto lv_q8 = make_qwen4_q2k(8000, 12, /*elastic=*/false);
        lv_q8.low_vmem = true;
        lv_q8.context_size = 16384;
        lv_q8.draft_n_max = 0;
        lv_q8.kv_q8_0 = true;
        lv_q8.kv_type_k = MoeKvType::Q8_0;
        lv_q8.kv_type_v = MoeKvType::Q8_0;

        auto lv_tq4 = lv_q8;
        lv_tq4.kv_type_k = MoeKvType::TQ4_0;
        lv_tq4.kv_type_v = MoeKvType::TQ4_0;

        const auto low_plan = moe_plan_memory(lv_tq4);
        CHECK(low_plan.extra_ctx_bytes < moe_plan_memory(lv_q8).extra_ctx_bytes,
              "low_vmem TQ4_0 extra_ctx_bytes < Q8_0");
        CHECK(low_plan.kv_type_k == MoeKvType::TQ4_0 && low_plan.kv_type_v == MoeKvType::TQ4_0,
              "low_vmem plan records resolved KV types");
    }
}

static void test_minicpm_o55_prefill_budget() {
    auto probe = make_qwen35(10200, 16, 310378496LL, 1295504224LL, /*elastic=*/true);
    probe.auto_minicpm_o55_prefill = true;
    probe.min_phase_reuse_group_layers = probe.n_active_layers; // One uniform expert group.
    probe.draft_n_max = 2;
    probe.shared_pf_dec_pool = true;
    const auto wide = moe_plan_memory(probe);
    CHECK(wide.ubatch == 512 && wide.elastic_compute_cap == 0,
          "MiniCPM-o 5.5 retains full u512 compute (u=%d, elastic=%d)", wide.ubatch, wide.elastic_compute_cap);
    CHECK(wide.estimated_bytes <= probe.budget_mb * kDecMB && wide.total_slots >= 64,
          "MiniCPM-o 5.5 u512 leaves decode headroom (W=%d, peak=%.2f GB)", wide.total_slots, wide.estimated_bytes / 1e9);

    // Tightening the budget must also constrain the final window, even when
    // the shared pool changes the bank footprint during planning.
    probe.budget_mb = 5200;
    const auto tight = moe_plan_memory(probe);
    CHECK(tight.estimated_bytes <= probe.budget_mb * kDecMB && tight.total_slots < wide.total_slots,
          "MiniCPM-o 5.5 narrows its window within the tighter budget (W=%d, peak=%.2f GB)",
          tight.total_slots, tight.estimated_bytes / 1e9);
}

static void test_lowbit_kv_q4_pair_parsing_and_resolution() {
    // 1. Exact Q4_0 storage math (72 B / 128 elems = 4 * sizeof(block_q4_0)) and
    //    4 KiB UFS single-page sweet spot (8-tok TQ4_0+TQ3_0 = 3712 B <= 4096 B).
    CHECK(moe_kv_bytes_per_128_elems(MoeKvType::F16)   == 256LL, "F16 = 256 B/128");
    CHECK(moe_kv_bytes_per_128_elems(MoeKvType::Q8_0)  == 136LL, "Q8_0 = 136 B/128");
    CHECK(moe_kv_bytes_per_128_elems(MoeKvType::Q4_0)  == 72LL,  "Q4_0 = 72 B/128");
    CHECK(moe_kv_bytes_per_128_elems(MoeKvType::TQ4_0) == 66LL,  "TQ4_0 = 66 B/128");
    CHECK(moe_kv_bytes_per_128_elems(MoeKvType::TQ3_0) == 50LL,  "TQ3_0 = 50 B/128");

    const int64_t q4_layer_bpt      = moe_kv_attn_layer_bpt(false, MoeKvType::Q4_0,  MoeKvType::Q4_0);
    const int64_t tq4_tq3_layer_bpt = moe_kv_attn_layer_bpt(false, MoeKvType::TQ4_0, MoeKvType::TQ3_0);
    const int64_t tq4_layer_bpt     = moe_kv_attn_layer_bpt(false, MoeKvType::TQ4_0, MoeKvType::TQ4_0);
    CHECK(q4_layer_bpt == 576LL, "512-dim Q4_0 K+V = 576 B/tok/layer");
    CHECK(tq4_tq3_layer_bpt == 464LL && 8LL * tq4_tq3_layer_bpt == 3712LL && 8LL * tq4_tq3_layer_bpt <= 4096LL,
          "8-tok TQ4_0+TQ3_0 fits in single 4 KiB UFS page (3712 B <= 4096 B)");
    CHECK(8LL * tq4_layer_bpt == 4224LL && 8LL * q4_layer_bpt == 4608LL,
          "8-tok TQ4_0+TQ4_0 (4224 B) and Q4_0+Q4_0 (4608 B) span 2 UFS pages");
    CHECK(moe_kv_qwen4_idx_layer_bpt(MoeKvType::Q4_0) == 72LL, "Qwen4 K-only indexer Q4_0 = 72 B/tok/layer");

    // 2. Token & mixed K/V pair parsing + transactional rollback on invalid input.
    {
        MoeKvType t = MoeKvType::F16;
        CHECK(moe_parse_kv_type_token(" q4_0 ", t) && t == MoeKvType::Q4_0, "parse trimmed q4_0");
        CHECK(moe_parse_kv_type_token("Q4", t) && t == MoeKvType::Q4_0, "parse Q4 alias");
        CHECK(moe_parse_kv_type_token("TQ3_0", t) && t == MoeKvType::TQ3_0, "parse TQ3_0");
        CHECK(moe_parse_kv_type_token("tq3", t) && t == MoeKvType::TQ3_0, "parse tq3 alias");
        t = MoeKvType::Q8_0;
        CHECK(!moe_parse_kv_type_token("q2_k", t) && t == MoeKvType::Q8_0, "invalid token leaves out untouched");
        CHECK(!moe_parse_kv_type_token("   ", t) && t == MoeKvType::Q8_0, "whitespace-only rejected");

        MoeKvType pk = MoeKvType::F16, pv = MoeKvType::F16;
        CHECK(moe_parse_kv_type_pair("tq4_0/tq3_0", pk, pv) && pk == MoeKvType::TQ4_0 && pv == MoeKvType::TQ3_0,
              "parse slash pair tq4_0/tq3_0");
        CHECK(moe_parse_kv_type_pair("TQ4+TQ3", pk, pv) && pk == MoeKvType::TQ4_0 && pv == MoeKvType::TQ3_0,
              "parse plus pair TQ4+TQ3");
        CHECK(moe_parse_kv_type_pair("q8_0, q4_0", pk, pv) && pk == MoeKvType::Q8_0 && pv == MoeKvType::Q4_0,
              "parse comma pair q8_0, q4_0");
        CHECK(moe_parse_kv_type_pair("k8v4", pk, pv) && pk == MoeKvType::Q8_0 && pv == MoeKvType::Q4_0,
              "parse compact alias k8v4");
        CHECK(moe_parse_kv_type_pair("tq4_tq3", pk, pv) && pk == MoeKvType::TQ4_0 && pv == MoeKvType::TQ3_0,
              "parse compact alias tq4_tq3");
        pk = MoeKvType::Q8_0; pv = MoeKvType::Q4_0;
        CHECK(!moe_parse_kv_type_pair("tq4_0/bogus", pk, pv) && pk == MoeKvType::Q8_0 && pv == MoeKvType::Q4_0,
              "partial invalid pair rolls back transactionally");
        CHECK(!moe_parse_kv_type_pair("tq4_0/tq3_0/q8_0", pk, pv) && pk == MoeKvType::Q8_0 && pv == MoeKvType::Q4_0,
              "extra delimiter rejected transactionally");
    }

    // 3. Unified moe_resolve_kv_types safety gates:
    //    - Lazy probe skipped when not requesting TQ or on Vulkan.
    //    - Both TQ4_0 and TQ3_0 gated on Vulkan and head_dim%128; mixed Q4_0/TQ3_0 falls back only V.
    //    - >32K upgrades F16 -> Q8_0 while preserving validated Q4_0 / TQ4_0 / TQ3_0 / mixed pairs.
    {
        int probe_calls = 0;
        auto probe_ok = [&]() { ++probe_calls; return true; };
        auto probe_no = [&]() { ++probe_calls; return false; };

        const auto r_default = moe_resolve_kv_types("", "", MoeKvType::Q8_0, 65536, false, false, true, probe_ok);
        CHECK(r_default.type_k == MoeKvType::Q8_0 && r_default.type_v == MoeKvType::Q8_0 &&
              !r_default.tq_fallback && !r_default.ultralong_upgraded_f16 && probe_calls == 0,
              "default Q8_0 remains unchanged without a TQ probe");

        const auto r_q4 = moe_resolve_kv_types("q4_0", "q4_0", MoeKvType::Q8_0, 131072, false, false, true, probe_ok);
        CHECK(r_q4.type_k == MoeKvType::Q4_0 && r_q4.type_v == MoeKvType::Q4_0 &&
              !r_q4.tq_fallback && !r_q4.ultralong_upgraded_f16 && probe_calls == 0,
              "Q4_0 preserved on >32K without invoking TQ probe");

        const auto r_mix = moe_resolve_kv_types("tq4_0", "tq3_0", MoeKvType::Q8_0, 262144, false, false, true, probe_ok);
        CHECK(r_mix.type_k == MoeKvType::TQ4_0 && r_mix.type_v == MoeKvType::TQ3_0 &&
              !r_mix.tq_fallback && !r_mix.ultralong_upgraded_f16 && probe_calls == 1,
              "TQ4_0/TQ3_0 preserved on 256K when head_dim%%128==0");

        probe_calls = 0;
        const auto r_vk = moe_resolve_kv_types("q4_0", "tq3_0", MoeKvType::F16, 16384, false, /*is_vulkan=*/true, true, probe_ok);
        CHECK(r_vk.type_k == MoeKvType::Q4_0 && r_vk.type_v == MoeKvType::Q8_0 &&
              r_vk.tq_fallback && probe_calls == 0,
              "Vulkan gates TQ3_0 -> Q8_0 lazily (0 probe calls) while preserving Q4_0 K");

        const auto r_hd = moe_resolve_kv_types("tq3_0", "tq3_0", MoeKvType::F16, 4096, /*low_vmem=*/true, false, true, probe_no);
        CHECK(r_hd.type_k == MoeKvType::F16 && r_hd.type_v == MoeKvType::F16 && r_hd.tq_fallback,
              "low_vmem unsupported TQ3_0 falls back cleanly to F16");

        const auto r_f16_long = moe_resolve_kv_types("f16", "q4_0", MoeKvType::Q8_0, 65536, false, false, true, probe_ok);
        CHECK(r_f16_long.type_k == MoeKvType::Q8_0 && r_f16_long.type_v == MoeKvType::Q4_0 &&
              r_f16_long.ultralong_upgraded_f16,
              ">32K upgrades only F16 K -> Q8_0 while preserving Q4_0 V");

        const auto r_inv = moe_resolve_kv_types("bad_k", "tq4_0", MoeKvType::Q8_0, 65536, false, false, true, probe_ok);
        CHECK(r_inv.invalid_k && !r_inv.invalid_v && r_inv.type_k == MoeKvType::Q8_0 && r_inv.type_v == MoeKvType::TQ4_0,
              "invalid K falls back to default while valid V is preserved");
    }

    // 4. Q4_0 memory planner accounting: strictly between Q8_0 and TQ4_0, never over-billed as F16.
    {
        auto p_f16 = make_qwen4_q2k(10200, 16, /*elastic=*/true);
        p_f16.context_size = 131072; p_f16.kv_paged = true; p_f16.draft_zero_kv = true;
        p_f16.kv_q8_0 = false; p_f16.kv_type_k = MoeKvType::F16; p_f16.kv_type_v = MoeKvType::F16;

        auto p_q8 = p_f16; p_q8.kv_q8_0 = true; p_q8.kv_type_k = MoeKvType::Q8_0; p_q8.kv_type_v = MoeKvType::Q8_0;
        auto p_q4 = p_q8;  p_q4.kv_type_k = MoeKvType::Q4_0;  p_q4.kv_type_v = MoeKvType::Q4_0;
        auto p_tq4 = p_q8; p_tq4.kv_type_k = MoeKvType::TQ4_0; p_tq4.kv_type_v = MoeKvType::TQ4_0;
        auto p_mix = p_q8; p_mix.kv_type_k = MoeKvType::TQ4_0; p_mix.kv_type_v = MoeKvType::TQ3_0;

        const auto pl_q8  = moe_plan_memory(p_q8);
        const auto pl_q4  = moe_plan_memory(p_q4);
        const auto pl_tq4 = moe_plan_memory(p_tq4);
        const auto pl_mix = moe_plan_memory(p_mix);
        // Qwen4 128K paged (elastic reserves 32K upfront): 10 * (1224 - 648) * 32K = 180 MiB!
        CHECK(pl_q8.extra_ctx_bytes - pl_q4.extra_ctx_bytes == 180LL * kMiB,
              "Qwen4 128K paged Q4_0 saves exact 180 MiB upfront vs Q8_0 (got %.1f MiB)",
              (pl_q8.extra_ctx_bytes - pl_q4.extra_ctx_bytes) / (double) kMiB);
        // Non-paged full 128K: 10 * (1224 - 648) * 128K = 720 MiB!
        auto np_q8 = p_q8; np_q8.kv_paged = false;
        auto np_q4 = p_q4; np_q4.kv_paged = false;
        const auto pl_np_q8 = moe_plan_memory(np_q8);
        const auto pl_np_q4 = moe_plan_memory(np_q4);
        CHECK(pl_np_q8.extra_ctx_bytes - pl_np_q4.extra_ctx_bytes == 720LL * kMiB,
              "Qwen4 128K non-paged Q4_0 saves exact 720 MiB vs Q8_0 (got %.1f MiB)",
              (pl_np_q8.extra_ctx_bytes - pl_np_q4.extra_ctx_bytes) / (double) kMiB);
        CHECK(pl_mix.extra_ctx_bytes < pl_tq4.extra_ctx_bytes &&
              pl_tq4.extra_ctx_bytes < pl_q4.extra_ctx_bytes &&
              pl_q4.extra_ctx_bytes < pl_q8.extra_ctx_bytes,
              "strict ordering at 128K: TQ4/TQ3 < TQ4 < Q4 < Q8");
        CHECK(pl_q4.total_slots > pl_q8.total_slots,
              "Qwen4 128K Q4_0 unlocks extra resident slots vs Q8_0 (%d > %d)",
              pl_q4.total_slots, pl_q8.total_slots);
    }
}

static void test_nonuniform_chunk_budget_and_128_expert_bank() {
    // Nonuniform chunk budget must charge the hottest possible assignment.
    MoeMemoryProbe mixed{};
    for (int il = 0; il < 40; ++il) {
        const size_t bytes = (size_t) (il < 2 ? 4 : 1) * 1024 * 1024;
        mixed.layout.add(il, {1, nullptr, GGML_TYPE_F32, 1, 1, false, bytes, bytes, 1});
    }
    mixed.layout.finish();
    int chunks = 0;
    const auto geom = mobiinfer::plan_moe_chunks(mixed, 160, 12, 4, true, chunks);
    CHECK(chunks >= 3 * 40 + 6 && chunks < 133, "nonuniform chunks bounded for mixed layers (got %d)", chunks);
    CHECK(moe_nonuniform_pool_bytes(mixed, geom, chunks) <= 160 * mixed.layout.slot_bytes,
          "nonuniform pool bytes fit within budget");
    CHECK(moe_nonuniform_pool_bytes(mixed, geom, chunks + 1) > 160 * mixed.layout.slot_bytes,
          "nonuniform pool bytes at chunks+1 exceed budget");

    // Strongly heterogeneous groups have no safe nonuniform count under minimum policy.
    for (auto & il : mixed.layout.layer_bytes) {
        il.second = il.first < 20 ? 1024 * 1024 : 4 * 1024 * 1024;
    }
    mixed.layout.slot_bytes = 100LL * 1024 * 1024;
    CHECK(mobiinfer::plan_moe_chunks(mixed, 160, 12, 4, true, chunks).k > 0 && chunks == 0,
          "strongly heterogeneous groups fall back to uniform (chunks=0)");

    // Uniform layers retain the full 133-chunk nonuniform budget.
    mixed.layout.layer_bytes.clear();
    mixed.layout.slot_bytes = 40LL * 1024 * 1024;
    for (int il = 0; il < 40; ++il) {
        mixed.layout.layer_bytes[il] = 1024 * 1024;
    }
    const auto uniform_geom = mobiinfer::plan_moe_chunks(mixed, 160, 12, 4, true, chunks);
    CHECK(uniform_geom.k == 4 && chunks == 133, "uniform 40-layer bundle gets k=4 chunks=133");

    // plan_moe_chunks uses layout.layer_bytes.size() (32 & 48 layers) even when
    // probe.n_active_layers stays at its default 40.
    for (int n_layers : {32, 48}) {
        MoeMemoryProbe non40{};
        CHECK(non40.n_active_layers == 40, "default n_active_layers is 40");
        for (int il = 0; il < n_layers; ++il) {
            const size_t bytes = (size_t) (il == 0 ? 2 : 1) * 1024 * 1024;
            non40.layout.add(il, {1, nullptr, GGML_TYPE_F32, 1, 1, false, bytes, bytes, 1});
        }
        non40.layout.finish();
        int non40_chunks = 0;
        const auto non40_geom = mobiinfer::plan_moe_chunks(non40, 160, 12, 4, true, non40_chunks);
        CHECK(non40_geom.k == 4, "non-40 layer count uses k=4");
        CHECK(non40_chunks >= 3 * n_layers + 6 && non40_chunks < 4 * n_layers,
              "non-%d layer chunks within bounds (got %d)", n_layers, non40_chunks);
        CHECK(moe_nonuniform_pool_bytes(non40, non40_geom, non40_chunks) <= 160 * non40.layout.slot_bytes,
              "non-%d layer nonuniform pool fits budget", n_layers);
    }

    // 128-expert models default bank to n_expert (128), not hardcoded 256.
    {
        MoeMemoryProbe e128{};
        e128.n_expert = 128;
        e128.n_expert_used = 8;
        e128.budget_mb = 10200;
        e128.phase_reuse = false;
        set_test_layout(e128, {{48, 128LL * kMiB}});
        const auto p128 = moe_plan_memory(e128);
        CHECK(p128.bank == 128, "128-expert model defaults bank to 128 (got %d)", p128.bank);
        CHECK(p128.bank_bytes == e128.layout.bank_bytes(128LL * p128.prefill_banks),
              "128-expert bank_bytes matches layout");
    }
}

static void test_pair_pref_resolution_for_dense_and_omni() {
    int probe_calls = 0;
    auto probe_ok = [&]() { ++probe_calls; return true; };
    auto probe_no = [&]() { ++probe_calls; return false; };

    // 1. Empty preference uses default_type and lazily skips GGUF probe.
    {
        probe_calls = 0;
        const auto r_def = moe_resolve_kv_type_pair_pref(
            "", MoeKvType::F16, 4096, /*low_vmem=*/false, /*is_vulkan=*/false, true, probe_ok);
        CHECK(!r_def.invalid_k && !r_def.invalid_v && !r_def.tq_fallback && !r_def.ultralong_upgraded_f16 &&
              r_def.type_k == MoeKvType::F16 && r_def.type_v == MoeKvType::F16 && probe_calls == 0,
              "empty pref keeps F16 default at 4K with 0 probe calls");

        const auto r_long = moe_resolve_kv_type_pair_pref(
            "", MoeKvType::F16, 65536, /*low_vmem=*/false, /*is_vulkan=*/false, true, probe_ok);
        CHECK(r_long.type_k == MoeKvType::Q8_0 && r_long.type_v == MoeKvType::Q8_0 &&
              r_long.ultralong_upgraded_f16 && probe_calls == 0,
              "empty pref upgrades F16 -> Q8_0 at >32K");
    }

    // 2. Single low-bit and mixed K/V preferences (Dense & Omni unified path).
    {
        probe_calls = 0;
        const auto r_q4 = moe_resolve_kv_type_pair_pref(
            "q4_0", MoeKvType::Q8_0, 65536, false, true, true, probe_ok);
        CHECK(!r_q4.invalid_k && !r_q4.invalid_v && !r_q4.tq_fallback &&
              r_q4.type_k == MoeKvType::Q4_0 && r_q4.type_v == MoeKvType::Q4_0 && probe_calls == 0,
              "Q4_0 works on Vulkan at 64K with 0 TQ probe calls");

        const auto r_k8v4 = moe_resolve_kv_type_pair_pref(
            "k8v4", MoeKvType::F16, 16384, false, false, true, probe_ok);
        CHECK(r_k8v4.type_k == MoeKvType::Q8_0 && r_k8v4.type_v == MoeKvType::Q4_0 && probe_calls == 0,
              "k8v4 alias resolves to Q8_0/Q4_0 with 0 TQ probe calls");

        const auto r_tq_mix = moe_resolve_kv_type_pair_pref(
            "tq4_0/tq3_0", MoeKvType::Q8_0, 16384, false, false, true, probe_ok);
        CHECK(r_tq_mix.type_k == MoeKvType::TQ4_0 && r_tq_mix.type_v == MoeKvType::TQ3_0 &&
              !r_tq_mix.tq_fallback && probe_calls == 1,
              "tq4_0/tq3_0 resolves cleanly when GGUF head_dim %% 128 == 0");

        probe_calls = 0;
        const auto r_vk_mix = moe_resolve_kv_type_pair_pref(
            "q4_0/tq3_0", MoeKvType::Q8_0, 16384, false, /*is_vulkan=*/true, true, probe_ok);
        CHECK(r_vk_mix.type_k == MoeKvType::Q4_0 && r_vk_mix.type_v == MoeKvType::Q8_0 &&
              r_vk_mix.tq_fallback && probe_calls == 0,
              "Vulkan falls back only TQ3_0 V -> Q8_0 while preserving Q4_0 K (0 probe calls)");
    }

    // 3. low_vmem safety gate: unsupported TQ4_0 / TQ3_0 falls back to F16, never Q8_0.
    {
        probe_calls = 0;
        const auto r_lv_tq4 = moe_resolve_kv_type_pair_pref(
            "tq4_0", MoeKvType::F16, 4096, /*low_vmem=*/true, false, true, probe_no);
        CHECK(r_lv_tq4.type_k == MoeKvType::F16 && r_lv_tq4.type_v == MoeKvType::F16 &&
              r_lv_tq4.tq_fallback && probe_calls == 1,
              "low_vmem unsupported TQ4_0 falls back to F16 (not Q8_0)");

        probe_calls = 0;
        const auto r_lv_mix = moe_resolve_kv_type_pair_pref(
            "tq4_0/tq3_0", MoeKvType::F16, 4096, /*low_vmem=*/true, false, true, probe_no);
        CHECK(r_lv_mix.type_k == MoeKvType::F16 && r_lv_mix.type_v == MoeKvType::F16 &&
              r_lv_mix.tq_fallback && probe_calls == 1,
              "low_vmem unsupported TQ4_0/TQ3_0 falls back to F16/F16");
    }

    // 4. Invalid preferences mark invalid_k && invalid_v and preserve default + >32K safety.
    {
        probe_calls = 0;
        const auto r_bad = moe_resolve_kv_type_pair_pref(
            "bogus_kv", MoeKvType::Q8_0, 8192, false, false, false, probe_ok);
        CHECK(r_bad.invalid_k && r_bad.invalid_v && !r_bad.tq_fallback &&
              r_bad.type_k == MoeKvType::Q8_0 && r_bad.type_v == MoeKvType::Q8_0 && probe_calls == 0,
              "invalid pair pref flags invalid_k/v and falls back to default Q8_0");

        const auto r_auto_long = moe_resolve_kv_type_pair_pref(
            "auto", MoeKvType::F16, 65536, false, false, true, probe_ok);
        CHECK(r_auto_long.invalid_k && r_auto_long.invalid_v && r_auto_long.ultralong_upgraded_f16 &&
              r_auto_long.type_k == MoeKvType::Q8_0 && r_auto_long.type_v == MoeKvType::Q8_0,
              "unparseable pref still respects >32K F16 -> Q8_0 upgrade");
    }

    // 5. Standalone Omni HTP behavior (default Q8_0, allow_ultralong_f16_upgrade=false).
    {
        probe_calls = 0;
        const auto r_omni_f16 = moe_resolve_kv_type_pair_pref(
            "f16", MoeKvType::Q8_0, 65536, false, false, /*allow_ultralong_f16_upgrade=*/false, probe_ok);
        CHECK(!r_omni_f16.ultralong_upgraded_f16 &&
              r_omni_f16.type_k == MoeKvType::F16 && r_omni_f16.type_v == MoeKvType::F16 && probe_calls == 0,
              "Omni explicit f16 stays F16 when allow_ultralong_f16_upgrade=false");

        const auto r_omni_no = moe_resolve_kv_type_pair_pref(
            "q4_0/tq3_0", MoeKvType::Q8_0, 8192, false, false, false, probe_no);
        CHECK(r_omni_no.type_k == MoeKvType::Q4_0 && r_omni_no.type_v == MoeKvType::Q8_0 &&
              r_omni_no.tq_fallback && probe_calls == 1,
              "Omni unsupported TQ3_0 V falls back to Q8_0 while preserving Q4_0 K");

        CHECK(!moe_kv_requires_flash_attn(r_omni_f16.type_v),
              "Omni F16 V does not force Flash Attention");
        CHECK(moe_kv_requires_flash_attn(r_omni_no.type_v),
              "Omni Q8_0 fallback V requires Flash Attention");
        const auto r_omni_q4 = moe_resolve_kv_type_pair_pref(
            "q4_0", MoeKvType::Q8_0, 8192, false, false, false, probe_ok);
        CHECK(moe_kv_requires_flash_attn(r_omni_q4.type_v),
              "Omni Q4_0 V requires Flash Attention");
        const auto r_omni_tq3 = moe_resolve_kv_type_pair_pref(
            "tq4_0/tq3_0", MoeKvType::Q8_0, 8192, false, false, false, probe_ok);
        CHECK(moe_kv_requires_flash_attn(r_omni_tq3.type_v),
              "Omni TQ3_0 V requires Flash Attention");
        const auto r_omni_k8vf16 = moe_resolve_kv_type_pair_pref(
            "q8_0/f16", MoeKvType::Q8_0, 8192, false, false, false, probe_ok);
        CHECK(!moe_kv_requires_flash_attn(r_omni_k8vf16.type_v),
              "Omni mixed Q8_0 K / F16 V does not force Flash Attention");
        const auto r_omni_kf16v4 = moe_resolve_kv_type_pair_pref(
            "f16/q4_0", MoeKvType::Q8_0, 8192, false, false, false, probe_ok);
        CHECK(moe_kv_requires_flash_attn(r_omni_kf16v4.type_v),
              "Omni mixed F16 K / Q4_0 V requires Flash Attention");
    }
}

int main() {
    test_minicpm_o55_prefill_budget();
    test_low_vmem_static_window_estimate();
    test_qwen3_static_banks();
    test_nonpaged_elastic_startup();
    test_ram_tier_boundaries();
    test_16g_verified_profiles();
    test_12g_and_low_budgets();
    test_vision_prewarm_headroom();
    test_vision_stepdown_and_context_scaling();
    test_monotonicity_and_special_models();
    test_mixed_quant_bundle();
    test_qwen4_64k_128k_paged();
    test_qwen35_64k_128k_paged();
    test_low_ram_base_slimming();
    test_qwen4_1m_streaming_kv();
    test_physical_layout_grouping();
    test_minicpm5_15b_moe();
    test_heavy_dense_mixed_quant_accounting();
    test_draft_zero_kv_and_mix23_alignment();
    test_tq4_tq3_kv_accounting_and_slots();
    test_lowbit_kv_q4_pair_parsing_and_resolution();
    test_nonuniform_chunk_budget_and_128_expert_bank();
    test_pair_pref_resolution_for_dense_and_omni();
    std::printf("test-moe-memory-plan: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
