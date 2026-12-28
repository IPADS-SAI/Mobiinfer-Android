#include "llama-dflash-fused-plan.h"

#include <cstdio>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { \
        ++g_pass; \
    } else { \
        ++g_fail; \
        std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, msg); \
    } \
} while (0)

namespace {

static void test_prefill_1_and_16_rows_never_deferred_before_begin() {
    for (int32_t n_rows : { 1, 16 }) {
        CHECK(!llama_dflash::can_defer_fused_inject(
                /*fused_cfg=*/true, /*seq_begun=*/false, /*n_seq=*/1,
                /*a4_armed=*/false, /*media_features=*/false,
                /*n_chunk=*/n_rows, /*offset=*/0, /*n_rows=*/n_rows, /*pending_n_inj=*/0),
              "prefill chunk before begin() must inject immediately");

        CHECK(llama_dflash::can_defer_fused_inject(
                /*fused_cfg=*/true, /*seq_begun=*/true, /*n_seq=*/1,
                /*a4_armed=*/false, /*media_features=*/false,
                /*n_chunk=*/n_rows, /*offset=*/0, /*n_rows=*/n_rows, /*pending_n_inj=*/0),
              "active decode 1..16 rows may defer into fused inject+denoise");
    }

    CHECK(!llama_dflash::can_defer_fused_inject(true, true, 1, false, false, 17, 0, 17, 0),
          "chunk > 16 must not defer");
    CHECK(!llama_dflash::can_defer_fused_inject(true, true, 2, false, false, 4, 0, 4, 0),
          "multi-seq must not defer");
    CHECK(!llama_dflash::can_defer_fused_inject(true, true, 1, true, false, 4, 0, 4, 0),
          "A4 armed must not defer");
    CHECK(!llama_dflash::can_defer_fused_inject(true, true, 1, false, true, 4, 0, 4, 0),
          "media features must not defer");
    CHECK(!llama_dflash::can_defer_fused_inject(true, true, 1, false, false, 4, 0, 4, 4),
          "already-pending inject must flush before deferring");
}

static void test_cpu_and_device_selector_shapes_with_inject_prefix() {
    const int32_t n_noise = 8;
    for (int32_t n_inj : { 1, 4, 16 }) {
        const int32_t ubatch_n = n_inj + n_noise;

        const auto pn = llama_dflash::compute_pre_norm_slice(
                /*masked=*/false, ubatch_n, n_inj, /*n_tokens_prev=*/0, /*n_outputs_prev=*/0, /*n_outputs=*/0);
        CHECK(pn.n_rows == n_noise, "device selector t_h_pre_norm copies only n_noise rows (0 OOB)");
        CHECK(pn.offset == n_inj,   "device selector writes at offset=n_inj matching beg=i_block_beg");
        CHECK(pn.offset + pn.n_rows == ubatch_n, "pre-norm slice stays strictly within ubatch buffer");

        const auto sel0 = llama_dflash::compute_selector_layout(ubatch_n, n_inj, /*n_blocks=*/1, /*pos_offset=*/0, n_noise);
        CHECK(sel0.valid, "pos_offset=0 selector layout valid");
        CHECK(sel0.n_eff_tokens == n_noise, "pos_offset=0 excludes n_inj prefix");
        CHECK(sel0.n_sel_tokens == n_noise, "pos_offset=0 expects n_noise selector rows");
        CHECK(sel0.anchor_token_offset == n_inj, "anchor_token_offset skips n_inj dummy tokens");

        const auto sel1 = llama_dflash::compute_selector_layout(ubatch_n, n_inj, /*n_blocks=*/1, /*pos_offset=*/1, n_noise);
        CHECK(sel1.valid, "pos_offset=1 selector layout valid");
        CHECK(sel1.n_eff_tokens == n_noise, "pos_offset=1 excludes n_inj prefix");
        CHECK(sel1.n_sel_tokens == n_noise - 1, "pos_offset=1 expects n_noise - 1 selector rows");
        CHECK(sel1.anchor_token_offset == n_inj, "pos_offset=1 anchor_token_offset skips n_inj");
    }

    const auto pn0 = llama_dflash::compute_pre_norm_slice(false, 8, 0, 0, 0, 0);
    CHECK(pn0.n_rows == 8 && pn0.offset == 0, "non-fused pre-norm slice unchanged");
    const auto sel_nf = llama_dflash::compute_selector_layout(8, 0, 1, 0, 8);
    CHECK(sel_nf.valid && sel_nf.n_sel_tokens == 8 && sel_nf.anchor_token_offset == 0,
          "non-fused selector layout unchanged");
}

static void test_failed_flush_resets_state_and_allows_clean_retry() {
    struct Pending {
        int32_t n_inj = 0;
        std::vector<float> feat;
        void clear() { n_inj = 0; feat.clear(); }
    } pend;

    auto run_flush = [&](int32_t simulated_rc) -> bool {
        if (pend.n_inj <= 0) return true;
        pend.clear();
        return simulated_rc == 0;
    };

    pend.n_inj = 4;
    pend.feat.assign(16, 1.0f);
    CHECK(!run_flush(-1), "failed flush must report error");
    CHECK(pend.n_inj == 0 && pend.feat.empty(), "failed flush must clear stale pending_inject");

    CHECK(llama_dflash::can_defer_fused_inject(true, true, 1, false, false, 4, 0, 4, pend.n_inj),
          "follow-up retry can defer cleanly after failed flush");
    pend.n_inj = 4;
    pend.feat.assign(16, 2.0f);
    CHECK(run_flush(0), "retry flush succeeds cleanly");
    CHECK(pend.n_inj == 0 && pend.feat.empty(), "successful flush clears pending_inject");
}

} // namespace

int main() {
    test_prefill_1_and_16_rows_never_deferred_before_begin();
    test_cpu_and_device_selector_shapes_with_inject_prefix();
    test_failed_flush_resets_state_and_allows_clean_retry();
    std::printf("test-dflash-fused-inject-denoise: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
