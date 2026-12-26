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

int main() {
    test_single_and_multi_htp_grouping();
    test_second_device_oom_fail_closed_cleanup();
    std::printf("test-moe-dsp-slot-tables: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
