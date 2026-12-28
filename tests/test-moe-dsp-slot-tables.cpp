#include "llama-moe-dsp-slot-plan.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); } \
} while (0)

static void test_single_and_multi_htp_grouping() {
    int dev0 = 0, dev1 = 1;
    std::vector<llama_moe::dsp_slot_layer_req> reqs = {
        {0, &dev0, true,  false},
        {1, &dev0, false, true },
        {2, &dev1, true,  true },
        {3, &dev1, false, true },
        {4, nullptr, true, true}, // ignored: null buft
        {5, &dev0, false, false}, // ignored: neither s1 nor s2
    };
    const auto groups = llama_moe::group_dsp_slot_layers_by_buft(reqs);
    CHECK(groups.size() == 2, "two distinct HTP devices form 2 groups");
    CHECK(groups[0].buft_key == &dev0 && groups[0].layer_indices.size() == 2, "dev0 has 2 layers");
    CHECK(groups[0].n_s1 == 1 && groups[0].n_s2 == 1, "dev0 s1/s2 counts match");
    CHECK(groups[1].buft_key == &dev1 && groups[1].layer_indices.size() == 2, "dev1 has 2 layers");
    CHECK(groups[1].n_s1 == 1 && groups[1].n_s2 == 2, "dev1 s1/s2 counts match");
}

static void test_second_device_oom_fail_closed_cleanup() {
    int dev0 = 0, dev1 = 1;
    std::vector<llama_moe::dsp_slot_layer_req> reqs = {
        {0, &dev0, true, true},
        {1, &dev0, true, true},
        {2, &dev1, true, true},
        {3, &dev1, true, true},
    };
    const auto groups = llama_moe::group_dsp_slot_layers_by_buft(reqs);
    std::vector<void *> live_bufs;
    std::vector<bool> layer_bound(4, false);
    int fail_closed_calls = 0;

    const bool ok = llama_moe::allocate_dsp_slot_groups_fail_closed(
        groups,
        [&](const llama_moe::dsp_slot_buft_group & g) -> bool {
            if (g.buft_key == &dev1) {
                return false; // simulate HTP1 allocation failure after HTP0 succeeded
            }
            live_bufs.push_back(g.buft_key);
            for (size_t il : g.layer_indices) {
                layer_bound[il] = true;
            }
            return true;
        },
        [&]() {
            ++fail_closed_calls;
            live_bufs.clear();
            std::fill(layer_bound.begin(), layer_bound.end(), false);
        });

    CHECK(!ok, "allocation returns false when second device fails");
    CHECK(fail_closed_calls == 1, "fail_closed invoked exactly once");
    CHECK(live_bufs.empty(), "dev0 buffer cleaned up on dev1 failure");
    CHECK(!layer_bound[0] && !layer_bound[1] && !layer_bound[2] && !layer_bound[3],
          "all layer bindings cleared on partial failure");
}

static void test_stage2_auto_policy() {
    using namespace llama_moe;

    // 0. Default policy (allow_auto=false) keeps automatic Stage-2 OFF even on 16G 75%
    {
        stage2_policy_input in{};
        in.n_expert       = 256;
        in.phys_avg_slots = 192;
        const auto r = resolve_stage2_policy(in);
        CHECK(!r.enabled && !r.auto_selected && r.max_rows == 0,
              "default allow_auto=false keeps automatic Stage-2 OFF even at 75% residency");
    }

    // 1. With allow_auto=true: 16 GB Qwen4 (phys_avg=192/256 = 75%, 0 decode_split, single HTP)
    {
        stage2_policy_input in{};
        in.allow_auto                 = true;
        in.backend_supports_custom_op = true;
        in.htp_buft_groups            = 1;
        in.n_expert                   = 256;
        in.phys_avg_slots             = 192;
        const auto r = resolve_stage2_policy(in);
        CHECK(r.enabled && r.auto_selected && r.streak == 0 && !r.warm_promote && r.max_rows == 1,
              "allow_auto 16G 75% enables single-row Stage-2 (streak=0, max_rows=1)");
    }

    // 2. Dual-HTP (htp_buft_groups=2 or backend_supports_custom_op=false) rejects auto Stage-2
    {
        stage2_policy_input in{};
        in.allow_auto                 = true;
        in.backend_supports_custom_op = false;
        in.htp_buft_groups            = 1;
        in.n_expert                   = 256;
        in.phys_avg_slots             = 192;
        const auto r = resolve_stage2_policy(in);
        CHECK(!r.enabled && !r.auto_selected,
              "backend rejecting GGML_OP_CUSTOM blocks auto Stage-2");
    }
    {
        stage2_policy_input in{};
        in.allow_auto                 = true;
        in.backend_supports_custom_op = true;
        in.htp_buft_groups            = 2;
        in.n_expert                   = 256;
        in.phys_avg_slots             = 192;
        const auto r = resolve_stage2_policy(in);
        CHECK(!r.enabled && !r.auto_selected,
              "multi-HTP (htp_buft_groups=2) blocks auto Stage-2");
    }

    // 3. 12 GB / 16G+mmproj (phys_avg=144/256 = 56.3% < 65%) -> auto OFF even with allow_auto=true
    {
        stage2_policy_input in{};
        in.allow_auto     = true;
        in.n_expert       = 256;
        in.phys_avg_slots = 144;
        const auto r = resolve_stage2_policy(in);
        CHECK(!r.enabled && !r.auto_selected && r.max_rows == 0,
              "12G 56% keeps Stage-2 auto OFF to preserve lookahead overlap");
    }

    // 4. DECODE_SPLIT active -> auto OFF even at >= 65%
    {
        stage2_policy_input in{};
        in.allow_auto          = true;
        in.n_expert            = 256;
        in.phys_avg_slots      = 192;
        in.decode_split_layers = 40;
        const auto r = resolve_stage2_policy(in);
        CHECK(!r.enabled && !r.auto_selected, "active DECODE_SPLIT suppresses auto Stage-2");
    }

    // 5. Full-resident (>= n_expert) -> auto OFF (Stage-1 / FRID owns full resident)
    {
        stage2_policy_input in{};
        in.allow_auto     = true;
        in.n_expert       = 256;
        in.phys_avg_slots = 256;
        const auto r = resolve_stage2_policy(in);
        CHECK(!r.enabled && !r.auto_selected, "full-resident keeps Stage-2 auto OFF");
    }

    // 6. Explicit kill-switch (=0) overrides allow_auto=true on 16G 75%
    {
        stage2_policy_input in{};
        in.allow_auto      = true;
        in.explicit_stage2 = true;
        in.env_stage2      = false;
        in.n_expert        = 256;
        in.phys_avg_slots  = 192;
        const auto r = resolve_stage2_policy(in);
        CHECK(!r.enabled && !r.auto_selected, "explicit STAGE2=0 kill-switch overrides auto");
    }

    // 7. Explicit =1 + custom streak honored regardless of allow_auto=false or low residency
    {
        stage2_policy_input in{};
        in.allow_auto      = false;
        in.explicit_stage2 = true;
        in.env_stage2      = true;
        in.explicit_streak = true;
        in.env_streak      = 4;
        in.n_expert        = 256;
        in.phys_avg_slots  = 64;
        const auto r = resolve_stage2_policy(in);
        CHECK(r.enabled && !r.auto_selected && r.streak == 4 && r.max_rows == 0,
              "explicit STAGE2=1 + streak=4 honored regardless of allow_auto or residency");
    }

    // 8. Explicit streak overrides auto streak when allow_auto=true on 16G 75%
    {
        stage2_policy_input in{};
        in.allow_auto      = true;
        in.explicit_streak = true;
        in.env_streak      = 3;
        in.n_expert        = 256;
        in.phys_avg_slots  = 192;
        const auto r = resolve_stage2_policy(in);
        CHECK(r.enabled && r.auto_selected && r.streak == 3 && r.max_rows == 1,
              "explicit streak honored alongside allow_auto Stage-2");
    }
}

static void test_stage2_residency_and_lookahead_bypass() {
    using namespace llama_moe;

    // 1. pager_budget_chunks == 0 means unlimited (full window), NOT 0 slots
    {
        stage2_residency_input in{};
        in.chunk_paging          = true;
        in.pager_budget_chunks   = 0;
        in.pager_resident_chunks = 160; // 4 chunks * 40 layers
        in.pager_slots_per_chunk = 60;
        in.pager_n_layers        = 40;
        in.sum_window_slots      = 40 * 240;
        in.n_enabled_layers      = 40;
        in.partial_res_num       = 40u * 240u;
        in.partial_res_den       = 40u * 256u;
        in.n_expert              = 256;
        CHECK(resolve_stage2_phys_avg_slots(in) == 240,
              "pager budget==0 resolves to full backed window (240), not 0");
    }

    // 2. Post-shrink residency divergence: configured budget=128 (192 avg) but shrunk to 80 chunks (120 avg)
    {
        stage2_residency_input in{};
        in.chunk_paging          = true;
        in.pager_budget_chunks   = 128;
        in.pager_resident_chunks = 80;
        in.pager_slots_per_chunk = 60;
        in.pager_n_layers        = 40;
        in.sum_window_slots      = 40 * 240;
        in.n_enabled_layers      = 40;
        in.partial_res_num       = 40u * 120u;
        in.partial_res_den       = 40u * 256u;
        in.n_expert              = 256;
        const int32_t avg = resolve_stage2_phys_avg_slots(in);
        CHECK(avg == 120, "shrunk residency caps configured budget (192 -> 120)");

        stage2_policy_input pol{};
        pol.allow_auto     = true;
        pol.n_expert       = 256;
        pol.phys_avg_slots = avg;
        CHECK(!resolve_stage2_policy(pol).enabled,
              "shrunk residency (120/256=46.9%) keeps auto Stage-2 OFF");
    }

    // 3. Multi-row lookahead I/O bypass respects effective_max_rows
    CHECK(stage2_bypasses_lookahead(true, true, false, 0, 1, 1) == true,
          "streak=0 single-row step bypasses lookahead I/O");
    CHECK(stage2_bypasses_lookahead(true, true, false, 0, 1, 6) == false,
          "streak=0 multi-row step (6 > max_rows=1) MUST NOT bypass lookahead I/O");
    CHECK(stage2_bypasses_lookahead(true, true, true, 2, 1, 6) == false,
          "hot layer on multi-row step (6 > max_rows=1) MUST NOT bypass lookahead I/O");
    CHECK(stage2_bypasses_lookahead(true, true, true, 2, 6, 6) == true,
          "hot layer on multi-row step (6 <= max_rows=6) bypasses lookahead I/O");
    CHECK(stage2_bypasses_lookahead(true, false, true, 0, 6, 1) == false,
          "no allocated Stage-2 tables (e.g. dual-HTP disabled) MUST NOT bypass lookahead");
    CHECK(stage2_bypasses_lookahead(false, true, true, 0, 6, 1) == false,
          "Stage-2 disabled MUST NOT bypass lookahead");
    CHECK(stage2_bypasses_lookahead(true, true, true, 0, 6, 0) == false,
          "invalid step_n_rows<=0 MUST NOT bypass lookahead");
}

int main() {
    test_single_and_multi_htp_grouping();
    test_second_device_oom_fail_closed_cleanup();
    test_stage2_auto_policy();
    test_stage2_residency_and_lookahead_bypass();
    std::printf("test-moe-dsp-slot-tables: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
