#include "moe_config.h"

#include <climits>
#include <cstdio>
#include <cstdlib>

static int g_failures = 0;

static void check(bool cond, const char * expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

int main() {
    using mobiinfer::DraftDefaultsInput;
    using mobiinfer::default_spec_ddtree_enabled;
    using mobiinfer::resolve_spec_ddtree_max_rows;

    // 1. DDTree stays opt-in by default across all model/quant/vmem combinations
    //    (enabled explicitly via runtime.json "spec_ddtree" or debug.mobiinfer.spec_ddtree=1).
    {
        DraftDefaultsInput in{};
        in.is_dflash = true;
        in.qwen4 = true;
        in.is_q2k_layer = true;
        CHECK(!default_spec_ddtree_enabled(in, /*low_vmem=*/false));
        CHECK(!default_spec_ddtree_enabled(in, /*low_vmem=*/true));
    }

    // 2. Qwen4 Q3_K/Q4_K DFlash2 also stays opt-in by default.
    {
        DraftDefaultsInput in{};
        in.is_dflash = true;
        in.qwen4 = true;
        in.is_q2k_layer = false;
        CHECK(!default_spec_ddtree_enabled(in, /*low_vmem=*/false));
    }

    // 3. Non-Qwen4 / DSpark drafts stay off by default.
    {
        DraftDefaultsInput q35{};
        q35.is_dspark = true;
        q35.qwen35 = true;
        CHECK(!default_spec_ddtree_enabled(q35, /*low_vmem=*/false));

        DraftDefaultsInput sage{};
        sage.is_dspark = true;
        sage.sage = true;
        CHECK(!default_spec_ddtree_enabled(sage, /*low_vmem=*/false));

        DraftDefaultsInput other_df{};
        other_df.is_dflash = true;
        other_df.qwen4 = false;
        CHECK(!default_spec_ddtree_enabled(other_df, /*low_vmem=*/false));
    }

    // 4. resolve_spec_ddtree_max_rows binds cleanly to draft_n_max + 1 unless overridden.
    CHECK(resolve_spec_ddtree_max_rows(-1, 5) == 6);
    CHECK(resolve_spec_ddtree_max_rows(-1, 3) == 4);
    CHECK(resolve_spec_ddtree_max_rows(-1, 6) == 6);
    CHECK(resolve_spec_ddtree_max_rows(-1, 0) == 6);
    CHECK(resolve_spec_ddtree_max_rows(-1, 1) == 2);
    CHECK(resolve_spec_ddtree_max_rows(-1, -1) == 6);
    CHECK(resolve_spec_ddtree_max_rows(-1, INT_MIN) == 6);
    CHECK(resolve_spec_ddtree_max_rows(-1, INT_MAX) == 6);

    // Explicit valid overrides in [2, 8] win; out-of-range overrides fall back to auto.
    CHECK(resolve_spec_ddtree_max_rows(8, 5) == 8);
    CHECK(resolve_spec_ddtree_max_rows(4, 5) == 4);
    CHECK(resolve_spec_ddtree_max_rows(2, 5) == 2);
    CHECK(resolve_spec_ddtree_max_rows(1, 5) == 6);
    CHECK(resolve_spec_ddtree_max_rows(9, 5) == 6);

    // 5. P1-7: resolve_effective_verify_rows accounts for DDTree effective_max_rows so
    //    chunk_geometry and LLAMA_MOE_WINDOW_MAX_ROWS never spill DDTree verify into cold bank.
    using mobiinfer::resolve_effective_verify_rows;
    CHECK(resolve_effective_verify_rows(0, false, 6) == 1);
    CHECK(resolve_effective_verify_rows(0, true,  8) == 1);
    CHECK(resolve_effective_verify_rows(3, false, 8) == 4);
    CHECK(resolve_effective_verify_rows(3, true,  6) == 6);
    CHECK(resolve_effective_verify_rows(3, true,  8) == 8);
    CHECK(resolve_effective_verify_rows(6, false, 6) == 7);
    CHECK(resolve_effective_verify_rows(6, true,  6) == 7);
    CHECK(resolve_effective_verify_rows(6, true,  8) == 8);
    CHECK(resolve_effective_verify_rows(7, false, 6) == 8);
    CHECK(resolve_effective_verify_rows(10, true, 12) == 8);

    if (g_failures != 0) {
        std::fprintf(stderr, "test-ddtree-config: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test-ddtree-config: all checks passed\n");
    return 0;
}
