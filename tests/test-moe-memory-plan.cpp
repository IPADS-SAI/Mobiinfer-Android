#include "minicpm47_memory.h"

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

    // Qwen4 Q2_K elastic: u256 saves ~302 MiB permanent HTP compute buffer ->
    // decimal 10.2 GB yields W=176 (160+16), K=4x44, 2 base + 2 growth, single bank
    {
        const auto plan = moe_plan_memory(make_qwen4_q2k(10200, 16, /*elastic=*/true));
        CHECK(plan.total_slots >= 172 && plan.total_slots <= 184,
              "Qwen4 Q2_K 16G elastic total=%d", plan.total_slots);
        CHECK(plan.prefetch == 16 && plan.cache_slots == plan.total_slots - 16,
              "Qwen4 Q2_K 16G elastic cache=%d pf=%d", plan.cache_slots, plan.prefetch);
        CHECK(plan.ubatch == 256 && plan.batch == 512 && plan.prefill_banks == 1,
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

    // Qwen4 Q3_K 16G elastic
    {
        const auto q3 = moe_plan_memory(make_qwen4_q3k(10200, 16, true));
        CHECK(q3.ubatch == 256 && q3.batch == 512 && q3.total_slots >= 100 && q3.total_slots <= 120 && q3.chunk.k == 4,
              "Qwen4 Q3_K 16G u=%d b=%d total=%d K=%d", q3.ubatch, q3.batch, q3.total_slots, q3.chunk.k);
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

    CHECK(q4_q2.ubatch == 256 && q4_q2.total_slots >= 124 && q4_q2.chunk.k == 4,
          "12G Qwen4 Q2_K u=%d total=%d K=%d", q4_q2.ubatch, q4_q2.total_slots, q4_q2.chunk.k);
    CHECK(q4_q3.total_slots >= 76 && q4_q3.chunk.k == 4,
          "12G Qwen4 Q3_K total=%d K=%d", q4_q3.total_slots, q4_q3.chunk.k);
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

static void test_vision_stepdown_and_context_scaling() {
    // Vision reload steps down cleanly and keeps chunk geometry aligned
    const auto q4_txt = moe_plan_memory(make_qwen4_q2k(10200, 16, true, false));
    const auto q4_vis = moe_plan_memory(make_qwen4_q2k(10200, 16, true, true));
    CHECK(q4_vis.total_slots < q4_txt.total_slots,
          "Qwen4 vision (%d) < text (%d)", q4_vis.total_slots, q4_txt.total_slots);
    CHECK(q4_vis.chunk.k == 4 && q4_vis.chunk.total_slots == q4_vis.total_slots,
          "Qwen4 vision aligned K=%d total=%d", q4_vis.chunk.k, q4_vis.total_slots);

    const auto q35_txt = moe_plan_memory(make_qwen35(10200, 16, 310378496LL, 1295504224LL, true, false));
    const auto q35_vis = moe_plan_memory(make_qwen35(10200, 16, 310378496LL, 1295504224LL, true, true));
    CHECK(q35_vis.total_slots < q35_txt.total_slots && q35_vis.chunk.k == 4,
          "Qwen3.5 vision (%d, K=%d) < text (%d)", q35_vis.total_slots, q35_vis.chunk.k, q35_txt.total_slots);

    // Larger context (16384 vs 4096) shrinks window to cover extra KV cache
    auto p4k  = make_qwen35(10200, 16, 310378496LL, 1295504224LL, true);
    auto p16k = p4k;
    p16k.context_size = 16384;
    const auto plan4k  = moe_plan_memory(p4k);
    const auto plan16k = moe_plan_memory(p16k);
    CHECK(plan16k.fixed_bytes > plan4k.fixed_bytes, "16k ctx reserves more fixed KV bytes");
    CHECK(plan16k.total_slots < plan4k.total_slots,
          "16k ctx total=%d < 4k ctx total=%d", plan16k.total_slots, plan4k.total_slots);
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
    }

    bool threw_lo = false;
    try { (void) moe_plan_memory(make_minicpm_q2k(5100, 16, true)); } catch (const std::invalid_argument &) { threw_lo = true; }
    CHECK(threw_lo, "below-minimum budget throws");

    // Android reports 24,000 MB: reserve 20% and pass 19,200 MB to the planner.
    const auto plan = moe_plan_memory(make_qwen4_q2k(19200, 24, false));
    CHECK(plan.budget_mb == 19200, "24 GB device budget preserved, got %d MB", plan.budget_mb);
    CHECK(plan.cache_slots + plan.prefetch <= plan.n_expert, "expert window must fit the model");
}

int main() {
    test_16g_verified_profiles();
    test_12g_and_low_budgets();
    test_vision_stepdown_and_context_scaling();
    test_monotonicity_and_special_models();
    std::printf("test-moe-memory-plan: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
