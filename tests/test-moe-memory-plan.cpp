#include "moe-memory-fixture.h"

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
    set_test_layout(p, {{40, 264241152LL}});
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
    set_test_layout(p, {{40, 402653184LL}});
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
    set_test_layout(p, {{40, l0_bytes}});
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
    set_test_layout(p, {{40, 264241152LL}});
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
    set_test_layout(p, {{40, 402653184LL}});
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
        CHECK(!moe_should_use_q8_kv(8192, false),  "8k stays F16");
        CHECK(moe_should_use_q8_kv(16384, false),  "16k uses Q8_0 KV");
        CHECK(moe_should_use_q8_kv(32768, false),  "32k uses Q8_0 KV");
        CHECK(!moe_should_use_q8_kv(16384, true),  "low_vmem never enables Q8_0 KV");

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

        // Qwen4 + DFlash2 (10 attn + 10 idx + 5 draft)
        const auto q4 = make_qwen4_q2k(10200, 16, true);
        CHECK(moe_kv_bytes_per_token(q4, false) == 38400LL,
              "Qwen4+DFlash2 F16 bpt=%lld (expected 38400)", (long long) moe_kv_bytes_per_token(q4, false));
        CHECK(moe_kv_bytes_per_token(q4, true) == 25200LL,
              "Qwen4+DFlash2 Q8_0 bpt=%lld (expected 25200)", (long long) moe_kv_bytes_per_token(q4, true));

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
        set_test_layout(q3_30b, {{48, 402653184LL}});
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
        set_test_layout(p, {{48, 402653184LL}});
        p.dense_bytes = 1700000000LL;
        p.draft_n_max = 0;
        p.phase_reuse = false;
        p.chunk_paging = false;
        const auto plan = moe_plan_memory(p);
        CHECK(plan.bank == 128, "native full bank matches 128 experts");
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

static void test_mixed_quant_bundle() {
    // mix12_hybrid: 12 sensitive layers (including layer 0) at Q3_K compact (~384 MiB),
    // 28 layers at Q2_K (~252 MiB). Average layer size = (12*384 + 28*252)/40 = 291.6 MiB < 300 MiB,
    // even though the first layer uses 384 MiB > 300 MiB.
    auto make_mix12 = [](int budget_mb, int64_t ram_gb, bool elastic) {
        MoeMemoryProbe p = make_qwen4_q2k(budget_mb, ram_gb, elastic);
        const int64_t q3k_layer = 402653184LL; // 384 MiB (layer 0 is Q3_K)
        const int64_t q2k_layer = 264241152LL; // 252 MiB
        set_test_layout(p, {{12, q3k_layer}, {28, q2k_layer}});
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

        auto reordered = make_mix12(10200, 16, true);
        set_test_layout(reordered, {{28, 264241152LL}, {12, 402653184LL}});
        CHECK(moe_plan_memory(reordered).fixed_bytes == mix12.fixed_bytes,
              "reordering identical groups must not change fixed bytes");

        const auto mix12_12g = moe_plan_memory(make_mix12(8500, 12, /*elastic=*/true));
        CHECK(mix12_12g.ubatch == 256 && mix12_12g.chunk.k == 4 && mix12_12g.estimated_bytes <= 8500LL * kDecMB,
              "mix12 12G elastic u=%d K=%d total=%d est=%.2f GB",
              mix12_12g.ubatch, mix12_12g.chunk.k, mix12_12g.total_slots, mix12_12g.estimated_bytes / 1e9);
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
        set_test_layout(p, {{12, q2k_layer}, {28, q3k_layer}});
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
        set_test_layout(p, {{12, q3k_layer}, {28, q2k_layer}});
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

        CHECK(plan_lv.estimated_bytes <= 3800LL * kDecMB, "compact plan passes final byte admission");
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

// Q3_K gate/up, Q5_K down on layers 0 and 1, Q4_K down elsewhere.
// Separate HTP devices cannot share a bank even for identical tensors.
static void test_physical_layout() {
    for (int sessions : {1, 2}) {
        auto p = make_qwen4_q3k(7500, 12, false);
        p.phase_reuse = false;
        p.low_ram_slimming = p.kv_paged = true;
        p.layout = {};
        auto & layout = p.layout;
        for (int il = 0; il < 40; ++il) {
            auto device = reinterpret_cast<ggml_backend_dev_t>(uintptr_t(sessions == 2 && il >= 21 ? 2 : 1));
            for (int family : {1, 2}) {
                layout.add(il, {family, device, GGML_TYPE_Q3_K, 2048, 512, false, 440*1024, 512*1024, 128});
            }
            if (il < 2) {
                layout.add(il, {3, device, GGML_TYPE_Q5_K, 512, 2048, false, 704*1024, 768*1024, 128});
            } else {
                layout.add(il, {3, device, GGML_TYPE_Q4_K, 512, 2048, false, 576*1024, 640*1024, 128});
            }
        }
        layout.finish();
        const int64_t bytes = (sessions == 2 ? 1024 : 608) * kMiB;
        CHECK(layout.groups.size() == (sessions == 2 ? 7 : 4), "per-device groups");
        CHECK(layout.bank_bytes(256) == bytes, "physical bank, not first-layer size");
        CHECK(layout.slot_bytes == 6525*kMiB/100, "mixed per-layer allocation strides");
        CHECK(layout.bank_bytes(256, 64) == 96*kMiB, "only the two-layer Q5 group needs extra slots");
        CHECK(layout.delta_stride == (sessions == 2 ? 5 : 3.375)*kMiB, "distinct staging groups");
        int64_t logical = 0;
        for (const auto & group : layout.groups) logical += group.first.raw * 256;
        CHECK(logical == (sessions == 2 ? 904 : 540)*kMiB, "source and packed sizes stay distinct");
        const auto full = moe_plan_memory(p);
        CHECK(full.bank_bytes == bytes && full.pool_bytes == full.total_slots*layout.slot_bytes, "budget consumed layout");
        CHECK(full.estimated_bytes <= p.budget_mb*kDecMB, "window must fit after real bank allocation");
        p.requested_batch = p.requested_ubatch = 512;
        const auto wide = moe_plan_memory(p);
        CHECK(wide.fixed_bytes - full.fixed_bytes == (512 - full.ubatch) * 1237320LL &&
              wide.total_slots < full.total_slots && wide.estimated_bytes <= p.budget_mb*kDecMB,
              "explicit microbatch is priced before solving the window");
        p.requested_batch = p.requested_ubatch = -1;
        p.phase_reuse = true;
        const auto reuse = moe_plan_memory(p);
        CHECK(reuse.bank_bytes == layout.bank_bytes(256, reuse.total_slots), "per-group phase overlap");
        CHECK(reuse.estimated_bytes <= p.budget_mb*kDecMB, "phase peak stays within budget");
        p.phase_reuse = false;
        p.chunk_paging = p.shared_pf_dec_pool = true;
        const auto shared = moe_plan_memory(p);
        CHECK(shared.shared_pf_dec_pool, "explicit shared pool remains available when its peak fits");
        CHECK(shared.prefill_delta_slots == p.n_expert, "cold/occupied Decode may leave every expert missing");
        const int cs = shared.chunk.chunk_slots;
        CHECK(cs > 0 && shared.prefill_delta_bytes == int64_t((p.n_expert + cs - 1) / cs) * cs *
              layout.delta_stride * shared.prefill_banks, "full grouped delta peak includes chunk rounding");
        CHECK(shared.estimated_bytes <= p.budget_mb*kDecMB, "shared peak fits the actual byte budget");
        p.chunk_paging = p.shared_pf_dec_pool = false;
        p.phase_reuse = false;
        p.requested_prefill_banks = 2;
        CHECK(moe_plan_memory(p).bank_bytes == 2*bytes, "explicit bank count charged before solving");
    }
    auto overflow = make_qwen4_q3k(7500, 12, false);
    overflow.draft_bytes = 16*kGiB;
    const auto over_budget = moe_plan_memory(overflow);
    CHECK(over_budget.estimated_bytes > int64_t(overflow.budget_mb)*kDecMB,
          "unaffordable minimum window remains visible to final admission");
    overflow.draft_bytes = 0;
    overflow.layout.slot_bytes = INT64_MAX / 256 + 1;
    bool threw = false;
    try { (void) moe_plan_memory(overflow); } catch (const std::overflow_error &) { threw = true; }
    CHECK(threw, "physical dimensions cannot overflow a signed byte budget");

}

int main() {
    test_physical_layout();
    test_16g_verified_profiles();
    test_12g_and_low_budgets();
    test_vision_stepdown_and_context_scaling();
    test_monotonicity_and_special_models();
    test_mixed_quant_bundle();
    test_qwen4_64k_128k_paged();
    test_qwen35_64k_128k_paged();
    test_low_ram_base_slimming();
    std::printf("test-moe-memory-plan: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
