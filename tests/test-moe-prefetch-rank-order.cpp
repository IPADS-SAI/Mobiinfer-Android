// Standalone host regression test for MoE predicted-expert candidate ordering.
//
// Build + run (from repository root; host g++ >= C++17, no model/device needed):
//   g++ -std=c++17 -O2 -Wall -Wextra -o /tmp/test-moe-prefetch-rank-order tests/test-moe-prefetch-rank-order.cpp
//   /tmp/test-moe-prefetch-rank-order
//
// Covers B08 (C03/C09/C17 policy): single-row duplicate retention, multi-row
// rank-interleaved first-occurrence deduplication, invalid expert IDs, bounded
// rank budget truncation, block slicing, out-of-slice rejection and steady-state
// scratch reuse. It calls the production helper in src/llama-moe-config.h; no
// expansion logic is reimplemented here. The standalone test exercises the pure
// policy only and does NOT hit llama_moe_slot_runtime::process() (see evidence
// REPORT for the production-branch coverage gap).

#include "../src/llama-moe-config.h"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int failures = 0;

const char * vec_str(const std::vector<int32_t> & v) {
    static char bufs[8][256];
    static int next = 0;
    char * buf = bufs[next++ % 8];
    int pos = 0;
    pos += std::snprintf(buf + pos, sizeof(bufs[0]) - (size_t) pos, "{");
    for (size_t i = 0; i < v.size(); ++i) {
        pos += std::snprintf(buf + pos, sizeof(bufs[0]) - (size_t) pos,
                             "%s%d", i ? "," : "", (int) v[i]);
    }
    std::snprintf(buf + pos, sizeof(bufs[0]) - (size_t) pos, "}");
    return buf;
}

void check_vec(const char * name, const std::vector<int32_t> & got,
               const std::vector<int32_t> & want, int line) {
    if (got == want) {
        return;
    }
    ++failures;
    std::printf("FAIL %s:%d: %s got %s want %s\n",
                __FILE__, line, name, vec_str(got), vec_str(want));
}

void check_true(const char * expr, bool ok, int line) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s:%d: %s\n", __FILE__, line, expr);
    }
}

#define CHECK_VEC(got, want) check_vec(#got, (got), (want), __LINE__)
#define CHECK_TRUE(expr)     check_true(#expr, (bool) (expr), __LINE__)

// Existing #42 single-row policy: keep rank order and duplicates, drop invalid
// IDs, and do not touch the multi-row seen scratch.
void test_single_row_policy() {
    using llama_moe::config::expand_predicted_experts;

    std::vector<int32_t> pred = { 111, 222 };
    std::vector<uint8_t> seen;

    const std::vector<int32_t> single_row = { 99, 5, 3, 5, -1, 16, 3, 7 };
    expand_predicted_experts(single_row.data(), /*rows=*/1, /*ranks_total=*/8,
                             /*kb=*/0, /*block_stride=*/8, /*active_width=*/8,
                             /*n_expert=*/16, pred, seen);
    CHECK_VEC(pred, (std::vector<int32_t>{ 5, 3, 5, 3, 7 }));
    CHECK_TRUE(seen.empty());

    // Small active budget truncates single-row ranks too, while retaining dupes.
    const std::vector<int32_t> budget_row = { 4, 4, -1, 16, 2, 9, 9, 9 };
    expand_predicted_experts(budget_row.data(), 1, 8, 0, 8, /*active_width=*/5,
                             16, pred, seen);
    CHECK_VEC(pred, (std::vector<int32_t>{ 4, 4, 2 }));
    CHECK_TRUE(seen.empty());

    // Block slice kb=1 with block_stride=4 uses only columns 4..7.
    const std::vector<int32_t> slice_row = { 1, 2, 3, 4, 5, 5, -1, 16 };
    expand_predicted_experts(slice_row.data(), 1, 8, /*kb=*/1, 4, 4, 16, pred, seen);
    CHECK_VEC(pred, (std::vector<int32_t>{ 5, 5 }));
}

// Existing #43 multi-row policy: interleave by rank across rows, deduplicate
// on first appearance, preserve order, slice by kb, and reuse scratch.
void test_multi_row_existing_policy() {
    using llama_moe::config::expand_predicted_experts;

    std::vector<int32_t> pred;
    std::vector<uint8_t> seen;

    // Layout: [ranks_total=6, rows=3], kb=1 uses ranks 3..5 for each row.
    //   row 0: [10, 2, 7]
    //   row 1: [ 2,10,-1]
    //   row 2: [ 5,16, 7]
    // Rank-major order: 10,2,5 | 2(dup),10(dup),16(oob) | 7,-1(oob),7(dup)
    const std::vector<int32_t> multi_row = {
        0, 0, 0,  10,  2,  7,
        0, 0, 0,   2, 10, -1,
        0, 0, 0,   5, 16,  7,
    };
    expand_predicted_experts(multi_row.data(), /*rows=*/3, /*ranks_total=*/6,
                             /*kb=*/1, /*width=*/3, /*n_expert=*/16, pred, seen);
    CHECK_VEC(pred, (std::vector<int32_t>{ 10, 2, 5, 7 }));

    const size_t pred_cap_0 = pred.capacity();
    const size_t seen_cap_0 = seen.capacity();
    for (int step = 0; step < 100; ++step) {
        expand_predicted_experts(multi_row.data(), 3, 6, 1, 3, 16, pred, seen);
        CHECK_VEC(pred, (std::vector<int32_t>{ 10, 2, 5, 7 }));
        CHECK_TRUE(pred.capacity() == pred_cap_0);
        CHECK_TRUE(seen.capacity() == seen_cap_0);
    }

    // Existing rank-cap policy: 2 rows, horizon=2, block_stride=8, budget=2.
    // kb=1 must slice only top-2 ranks (columns 8,9) and interleave rows.
    std::vector<int32_t> ids(32);
    for (int row = 0; row < 2; ++row) {
        for (int kb = 0; kb < 2; ++kb) {
            for (int rank = 0; rank < 8; ++rank) {
                ids[(size_t) row * 16 + (size_t) kb * 8 + (size_t) rank] =
                    kb * 100 + row * 10 + rank;
            }
        }
    }
    expand_predicted_experts(ids.data(), 2, 16, /*kb=*/1, /*block_stride=*/8,
                             /*active_width=*/2, 256, pred, seen);
    CHECK_VEC(pred, (std::vector<int32_t>{ 100, 110, 101, 111 }));
}

// New multi-row coverage: cross-row duplicates, invalid IDs, first-occurrence
// dedup, block isolation and truncated submission under a small rank budget.
void test_multi_row_cross_duplicates_and_budget() {
    using llama_moe::config::expand_predicted_experts;

    // 4 rows x ranks_total=8, block_stride=4, kb=0, active_width=4, n_expert=16.
    // Columns 4..7 hold large sentinels that must never be read/emitted when
    // kb=0 / block_stride=4, even if active_width is larger than block_stride.
    const std::vector<int32_t> rows = {
        // cols 0, 1, -1, 3 | cols 4..7 (sentinels)
        7, -1, 3,  7,   90, 91, 92, 93,
        5,  7, 8, 16,   94, 95, 96, 97,
        7,  5, 3, -2,   98, 99,100,101,
        0,  1, 7,  9,  102,103,104,105,
    };
    std::vector<int32_t> pred = { 777 };
    std::vector<uint8_t> seen;

    // Rank-major first occurrence:
    // rank 0: 7(r0), 5(r1), 7(dup r2), 0(r3)      -> 7,5,0
    // rank 1: -1(invalid), 7(dup), 5(dup), 1(r3)  -> 1
    // rank 2: 3(r0), 8(r1), 3(dup), 7(dup)        -> 3,8
    // rank 3: 7(dup), 16(invalid), -2(invalid), 9(r3) -> 9
    expand_predicted_experts(rows.data(), /*rows=*/4, /*ranks_total=*/8,
                             /*kb=*/0, /*block_stride=*/4, /*active_width=*/4,
                             /*n_expert=*/16, pred, seen);
    CHECK_VEC(pred, (std::vector<int32_t>{ 7, 5, 0, 1, 3, 8, 9 }));

    // Truncated submission sequences under small budgets: only ranks < budget
    // contribute, preserving the same rank-major first-occurrence order.
    expand_predicted_experts(rows.data(), 4, 8, 0, 4, /*active_width=*/1, 16, pred, seen);
    CHECK_VEC(pred, (std::vector<int32_t>{ 7, 5, 0 }));
    expand_predicted_experts(rows.data(), 4, 8, 0, 4, /*active_width=*/2, 16, pred, seen);
    CHECK_VEC(pred, (std::vector<int32_t>{ 7, 5, 0, 1 }));
    expand_predicted_experts(rows.data(), 4, 8, 0, 4, /*active_width=*/3, 16, pred, seen);
    CHECK_VEC(pred, (std::vector<int32_t>{ 7, 5, 0, 1, 3, 8 }));

    // active_width > block_stride clamps to block_stride and cannot spill into
    // the next block's columns (sentinels 90..105 must remain absent).
    expand_predicted_experts(rows.data(), 4, 8, 0, 4, /*active_width=*/7, 16, pred, seen);
    CHECK_VEC(pred, (std::vector<int32_t>{ 7, 5, 0, 1, 3, 8, 9 }));

    // Slice kb=1 uses columns 4..7; budget=2 keeps only columns 4,5.
    const std::vector<int32_t> slice_rows = {
        90, 91, 92, 93,   6,  7, 2, 3,
        94, 95, 96, 97,   6, -1, 4, 5,
    };
    expand_predicted_experts(slice_rows.data(), /*rows=*/2, /*ranks_total=*/8,
                             /*kb=*/1, /*block_stride=*/4, /*active_width=*/2,
                             /*n_expert=*/16, pred, seen);
    CHECK_VEC(pred, (std::vector<int32_t>{ 6, 7 }));

    // Full kb=1 slice (budget=4) includes ranks 2,3 and still deduplicates.
    expand_predicted_experts(slice_rows.data(), 2, 8, 1, 4, 4, 16, pred, seen);
    CHECK_VEC(pred, (std::vector<int32_t>{ 6, 7, 2, 4, 3, 5 }));
}

void test_invalid_inputs_clear_prediction() {
    using llama_moe::config::expand_predicted_experts;

    std::vector<int32_t> pred;
    std::vector<uint8_t> seen;
    const std::vector<int32_t> data = { 1, 2, 3, 4, 5, 6 };

    auto expect_empty = [&](const char * name, const int32_t * ids, int32_t rows,
                            int32_t ranks_total, int32_t kb, int32_t block_stride,
                            int32_t active_width, int32_t n_expert) {
        pred = { 42, 43 };
        expand_predicted_experts(ids, rows, ranks_total, kb, block_stride,
                                 active_width, n_expert, pred, seen);
        if (!pred.empty()) {
            ++failures;
            std::printf("FAIL %s:%d: %s did not clear pred (%s)\n",
                        __FILE__, __LINE__, name, vec_str(pred));
        }
    };

    expect_empty("nullptr", nullptr, 1, 4, 0, 4, 4, 16);
    expect_empty("rows=0", data.data(), 0, 4, 0, 4, 4, 16);
    expect_empty("ranks_total=0", data.data(), 1, 0, 0, 4, 4, 16);
    expect_empty("kb<0", data.data(), 1, 4, -1, 4, 4, 16);
    expect_empty("block_stride=0", data.data(), 1, 4, 0, 0, 4, 16);
    expect_empty("active_width=0", data.data(), 1, 4, 0, 4, 0, 16);
    expect_empty("active_width<0", data.data(), 1, 4, 0, 4, -1, 16);
    expect_empty("n_expert=0", data.data(), 1, 4, 0, 4, 4, 0);
    // ranks_total/block_stride == 2, so kb=2 is out of slice.
    expect_empty("kb out of slice", data.data(), 1, 6, 2, 3, 3, 16);
    // Incomplete final block (6/4 == 1) rejects kb=1.
    expect_empty("partial final block", data.data(), 1, 6, 1, 4, 4, 16);
    // block_stride > ranks_total yields zero full blocks.
    expect_empty("block_stride>ranks_total", data.data(), 1, 6, 0, 7, 7, 16);
}

} // namespace

int main() {
    test_single_row_policy();
    test_multi_row_existing_policy();
    test_multi_row_cross_duplicates_and_budget();
    test_invalid_inputs_clear_prediction();

    if (failures != 0) {
        std::printf("FAILED: %d check(s) failed\n", failures);
        return 1;
    }
    std::printf("PASS: test-moe-prefetch-rank-order "
                "(single-row dupes, multi-row rank dedup, invalid IDs, small budget truncation)\n");
    return 0;
}
