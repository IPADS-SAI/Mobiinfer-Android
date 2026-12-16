// Host checks for graph-side routing topology and execution-path predicates.

#include "../src/llama-moe-route.h"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
int failures = 0;
#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "FAIL %s:%d: %s\n", __func__, __LINE__, #expr); ++failures; } } while (0)
using namespace llama_moe::route;

int collect(const int32_t * router, int n, int source, int end, int horizon, int32_t * out) {
    const auto t = build_lookahead_targets(source, end, horizon,
        [&](int32_t l) { return l >= 0 && l < n && router[l] != 0; });
    for (int i = 0; i < t.count; ++i) out[i] = t.layers[i];
    return t.count;
}
} // namespace

int main() {
    int32_t out[8];
    int n = 0;

    // Fourth fake adapter: dense/sparse interleaved with one MTP block:
    // 0 dense, 1/2 routed, 3 dense, 4/5 routed, 6 dense, 7/8/9 routed, 10 MTP.
    const int32_t fake[] = { 0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1 };
    CHECK(active_layer_count(11, 1) == 10);

    // First routed layer (after dense lead): targets 2, stops before dense 3.
    n = collect(fake, 11, 1, 10, 4, out);
    CHECK(n == 1 && out[0] == 2);
    // Dense gap stops instead of skipping to layer 4.
    n = collect(fake, 11, 2, 10, 4, out);
    CHECK(n == 0);
    n = collect(fake, 11, 4, 10, 4, out);
    CHECK(n == 1 && out[0] == 5);

    // Last trunk layers and MTP boundary: layer 10 is never a target.
    n = collect(fake, 11, 8, 10, 4, out);
    CHECK(n == 1 && out[0] == 9);
    n = collect(fake, 11, 9, 10, 4, out);
    CHECK(n == 0);

    // H1_FRONT needs a first routed layer with >=2 targets on a continuous chain.
    const int32_t lead[] = { 0, 1, 1, 1, 1, 1 };
    CHECK(active_layer_count(6, 1) == 5);
    n = collect(lead, 6, 1, active_layer_count(6, 1), 2, out);
    CHECK(n == 2 && out[0] == 2 && out[1] == 3);
    n = collect(lead, 6, 4, active_layer_count(6, 1), 2, out);
    CHECK(n == 0); // last trunk layer: no future target

    // Dense gaps require explicit model edges. The compact block for layer 6
    // must retain its original H2 history and policy when H1 is resident.
    const auto routed = [](int l) { return l == 2 || l == 4 || l == 6; };
    const std::vector<int32_t> edges = {4, 6};
    const auto explicit_targets = build_lookahead_targets(2, 7, 2, routed, &edges);
    CHECK(explicit_targets.count == 2 && explicit_targets.layers[0] == 4);
    const auto filtered = explicit_targets.select([](int l) { return l != 4; });
    CHECK(filtered.count == 1 && filtered.ordinal[0] == 1);
    CHECK(explicit_targets.layers[filtered.ordinal[0]] == 6);
    CHECK(filtered.matches(8, 2, 8, 2, false));
    CHECK(!filtered.matches(16, 2, 8, 2, false));
    CHECK(filtered.matches(256, 4, 256, 2, true));
    CHECK(!filtered.matches(256, 2, 256, 2, true));
    const auto none = explicit_targets.select([](int) { return false; });
    CHECK(none.count == 0 && none.matches(256, 2, 256, 2, true));
    CHECK(build_lookahead_targets(2, 7, 1, routed, &edges).count == 1);
    CHECK(build_lookahead_targets(2, 7, 2, routed).count == 0);
    CHECK(explicit_targets.prefill_target(2, 6) == -1); // same physical bank
    CHECK(build_lookahead_targets(1, 5, 2, [](int){return true;}).prefill_target(1, 4) == 2);
    for (const std::vector<int32_t> & bad : {std::vector<int32_t>{4, 4}, {4, 7}, {2}, {3}, {6, 4}}) {
        CHECK(build_lookahead_targets(2, 7, 2, routed, &bad).count == 0);
    }

    // Real row counts and window boundary.
    CHECK(is_decode_window(1, 64, 4) && is_decode_window(4, 64, 4));
    CHECK(!is_decode_window(5, 64, 4) && !is_decode_window(0, 64, 4) &&
          !is_decode_window(1, 0, 4) && !is_decode_window(1, 64, -1));
    CHECK(can_split_experts(true, true, 2, 8));
    CHECK(!can_split_experts(true, true, 2, 2));   // n_expert_used == matmul_split
    CHECK(!can_split_experts(false, true, 2, 8));  // non-window never splits
    CHECK(prefill_split_allowed(false, true, true, 5, 4));
    CHECK(!prefill_split_allowed(false, true, true, 4, 4));
    CHECK(!prefill_split_allowed(true, true, true, 5, 4));
    CHECK(!prefill_split_allowed(false, true, false, 5, 4));

    // Decode split keeps every existing restriction.
    CHECK(decode_split_allowed(true, false, true, false, false));
    CHECK(!decode_split_allowed(false, false, true, false, false));
    CHECK(!decode_split_allowed(true, true, true, false, false));
    CHECK(!decode_split_allowed(true, false, false, false, false));
    CHECK(!decode_split_allowed(true, false, true, true, false));
    CHECK(!decode_split_allowed(true, false, true, false, true));

    // Five-route priority; no slots keeps original path; split suppresses DSP/decode split.
    CHECK(decide_layer_exec(false, true, true, true, true, true) == exec_path::EXEC_PATH_NONE);
    CHECK(decide_layer_exec(true, true, true, true, true, true) == exec_path::EXEC_PATH_PREFILL_SPLIT);
    CHECK(decide_layer_exec(true, false, false, true, true, true) == exec_path::EXEC_PATH_DSP_ALL_RESIDENT);
    CHECK(decide_layer_exec(true, false, false, false, true, true) == exec_path::EXEC_PATH_DSP_STAGE2);
    CHECK(decide_layer_exec(true, false, false, false, false, true) == exec_path::EXEC_PATH_DECODE_SPLIT);
    CHECK(decide_layer_exec(true, false, false, false, false, false) == exec_path::EXEC_PATH_SLOT_MAP);
    CHECK(decide_layer_exec(true, false, true, true, true, true) == exec_path::EXEC_PATH_SLOT_MAP);

    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("test-moe-route: all checks passed\n");
    return 0;
}
