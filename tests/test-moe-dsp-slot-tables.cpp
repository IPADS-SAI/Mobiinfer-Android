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

    // 1. 16 GB Qwen4 chunk-paging (phys_avg=192/256 = 75%, 0 decode_split) -> auto ON, streak=0, max_rows=1
    {
        stage2_policy_input in{};
        in.n_expert       = 256;
        in.phys_avg_slots = 192;
        const auto r = resolve_stage2_policy(in);
        CHECK(r.enabled && r.auto_selected && r.streak == 0 && !r.warm_promote && r.max_rows == 1,
              "16G 75% auto-enables Stage-2 for single-row decode (streak=0, max_rows=1)");
    }

    // 2. 12 GB / 16G+mmproj (phys_avg=144/256 = 56.3% < 65%) -> auto OFF (preserves lookahead overlap)
    {
        stage2_policy_input in{};
        in.n_expert       = 256;
        in.phys_avg_slots = 144;
        const auto r = resolve_stage2_policy(in);
        CHECK(!r.enabled && !r.auto_selected && r.max_rows == 0,
              "12G 56% keeps Stage-2 auto OFF to preserve lookahead overlap");
    }

    // 3. Low residency (< 50%) -> auto OFF
    {
        stage2_policy_input in{};
        in.n_expert       = 256;
        in.phys_avg_slots = 96;
        const auto r = resolve_stage2_policy(in);
        CHECK(!r.enabled && !r.auto_selected, "low residency (<50%) keeps Stage-2 auto OFF");
    }

    // 4. DECODE_SPLIT active -> auto OFF even at >= 50% (never competes with Phase A/B overlap)
    {
        stage2_policy_input in{};
        in.n_expert            = 256;
        in.phys_avg_slots      = 192;
        in.decode_split_layers = 40;
        const auto r = resolve_stage2_policy(in);
        CHECK(!r.enabled && !r.auto_selected, "active DECODE_SPLIT suppresses auto Stage-2");
    }

    // 5. Full-resident (>= n_expert) -> auto OFF (Stage-1 / FRID owns full resident)
    {
        stage2_policy_input in{};
        in.n_expert       = 256;
        in.phys_avg_slots = 256;
        const auto r = resolve_stage2_policy(in);
        CHECK(!r.enabled && !r.auto_selected, "full-resident keeps Stage-2 auto OFF");
    }

    // 6. Explicit kill-switch (=0) overrides 16G 75%
    {
        stage2_policy_input in{};
        in.explicit_stage2 = true;
        in.env_stage2      = false;
        in.n_expert        = 256;
        in.phys_avg_slots  = 192;
        const auto r = resolve_stage2_policy(in);
        CHECK(!r.enabled && !r.auto_selected, "explicit STAGE2=0 kill-switch overrides auto");
    }

    // 7. Explicit =1 + custom streak overrides low residency
    {
        stage2_policy_input in{};
        in.explicit_stage2 = true;
        in.env_stage2      = true;
        in.explicit_streak = true;
        in.env_streak      = 4;
        in.n_expert        = 256;
        in.phys_avg_slots  = 64;
        const auto r = resolve_stage2_policy(in);
        CHECK(r.enabled && !r.auto_selected && r.streak == 4 && r.max_rows == 0,
              "explicit STAGE2=1 + streak=4 honored regardless of residency (full max_rows=0)");
    }

    // 8. Explicit streak overrides auto streak on 16G 75%
    {
        stage2_policy_input in{};
        in.explicit_streak = true;
        in.env_streak      = 3;
        in.n_expert        = 256;
        in.phys_avg_slots  = 192;
        const auto r = resolve_stage2_policy(in);
        CHECK(r.enabled && r.auto_selected && r.streak == 3,
              "explicit streak honored alongside auto Stage-2");
    }
}

int main() {
    test_single_and_multi_htp_grouping();
    test_second_device_oom_fail_closed_cleanup();
    test_stage2_auto_policy();
    std::printf("test-moe-dsp-slot-tables: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
