// Host unit tests for graph-side MoE routing topology, lookahead target
// selection, and execution-path priority predicates (src/llama-moe-route.h).

#include "../src/llama-moe-route.h"

#include <cstdint>
#include <cstdio>
#include <vector>

using namespace llama_moe::route;

namespace {

int failures = 0;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); ++failures; } } while (0)

int32_t collect(const int32_t * routed, int32_t n_total, int32_t source,
                int32_t end_layer, int32_t horizon, int32_t * out) {
    const auto targets = build_lookahead_targets(source, end_layer, horizon, [&](int32_t il) {
        return il >= 0 && il < n_total && routed[il] != 0;
    });
    for (int32_t i = 0; i < targets.count; ++i) {
        out[i] = targets.layers[i];
    }
    return targets.count;
}

} // namespace

int main() {
    int32_t out[max_lookahead_horizon] = {};

    // Active layer counts with and without MTP.
    CHECK(active_layer_count(40, 0) == 40);
    CHECK(active_layer_count(41, 1) == 40);
    CHECK(active_layer_count(48, 0) == 48);
    CHECK(active_layer_count(0, 0) == 0);
    CHECK(active_layer_count(4, 4) == 4);

    // Dense/sparse interleaved trunk with trailing MTP block:
    // 0 dense, 1/2 routed, 3 dense, 4/5 routed, 6 dense, 7/8/9 routed, 10 MTP.
    const int32_t fake[] = { 0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1 };
    CHECK(active_layer_count(11, 1) == 10);

    // Source without a router produces zero targets.
    CHECK(collect(fake, 11, 0, 10, 4, out) == 0);

    // First routed layer (after dense lead): targets 2, stops before dense 3.
    int32_t n = collect(fake, 11, 1, 10, 4, out);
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

    // Continuous chain after dense lead.
    const int32_t lead[] = { 0, 1, 1, 1, 1, 1 };
    CHECK(active_layer_count(6, 1) == 5);
    n = collect(lead, 6, 1, active_layer_count(6, 1), 2, out);
    CHECK(n == 2 && out[0] == 2 && out[1] == 3);
    n = collect(lead, 6, 4, active_layer_count(6, 1), 2, out);
    CHECK(n == 0);

    // Dense gaps require explicit model edges. The compact block for layer 6
    // retains its original H2 ordinal when H1 is filtered out.
    const auto routed = [](int l) { return l == 2 || l == 4 || l == 6; };
    const std::vector<int32_t> edges = { 4, 6 };
    const auto explicit_targets = build_lookahead_targets(2, 7, 2, routed, &edges);
    CHECK(explicit_targets.count == 2 && explicit_targets.layers[0] == 4 && explicit_targets.layers[1] == 6);
    const auto filtered = explicit_targets.select([](int l) { return l != 4; });
    CHECK(filtered.count == 1 && filtered.ordinal[0] == 1 && filtered.mask() == (1u << 1));
    CHECK(explicit_targets.layers[filtered.ordinal[0]] == 6);
    CHECK(filtered.matches(8, 2, 8, 2, false));
    CHECK(!filtered.matches(16, 2, 8, 2, false));
    CHECK(filtered.matches(256, 4, 256, 2, true));
    CHECK(!filtered.matches(256, 2, 256, 2, true));
    const auto none = explicit_targets.select([](int) { return false; });
    CHECK(none.count == 0 && none.matches(256, 2, 256, 2, true));
    CHECK(build_lookahead_targets(2, 7, 1, routed, &edges).count == 1);
    CHECK(build_lookahead_targets(2, 7, 2, routed).count == 0);
    CHECK(explicit_targets.prefill_target(2, 6) == -1); // same physical bank (parity)
    CHECK(build_lookahead_targets(1, 5, 2, [](int) { return true; }).prefill_target(1, 4) == 2);
    for (const std::vector<int32_t> & bad : {
            std::vector<int32_t>{ 4, 4 },
            std::vector<int32_t>{ 4, 7 },
            std::vector<int32_t>{ 2 },
            std::vector<int32_t>{ 3 },
            std::vector<int32_t>{ 6, 4 } }) {
        CHECK(build_lookahead_targets(2, 7, 2, routed, &bad).count == 0);
    }

    // Window boundary and split predicates.
    CHECK(is_decode_window(1, 64, 4) && is_decode_window(4, 64, 4));
    CHECK(!is_decode_window(5, 64, 4) && !is_decode_window(0, 64, 4) &&
          !is_decode_window(1, 0, 4) && !is_decode_window(1, 64, -1));
    CHECK(can_split_experts(true, true, 2, 8));
    CHECK(!can_split_experts(true, true, 2, 2));
    CHECK(!can_split_experts(false, true, 2, 8));
    CHECK(prefill_split_allowed(false, true, true, 5, 4));
    CHECK(!prefill_split_allowed(false, true, true, 4, 4));
    CHECK(!prefill_split_allowed(true, true, true, 5, 4));
    CHECK(!prefill_split_allowed(false, true, false, 5, 4));

    // Decode split restrictions.
    CHECK(decode_split_allowed(true, false, true, false, false));
    CHECK(!decode_split_allowed(false, false, true, false, false));
    CHECK(!decode_split_allowed(true, true, true, false, false));
    CHECK(!decode_split_allowed(true, false, false, false, false));
    CHECK(!decode_split_allowed(true, false, true, true, false));
    CHECK(!decode_split_allowed(true, false, true, false, true));

    // Five-route priority order.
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
    std::printf("test-moe-route: PASS\n");
    return 0;
}
