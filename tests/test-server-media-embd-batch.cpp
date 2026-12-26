// Host unit tests for server-media-embd-batch guards, position layout bounds,
// and atomic commit/rollback guarantees (prevents DeepStack n_embd_inp != n_embd
// silent image drops and non-causal / 1D buffer overflow regressions).

#include "server-media-embd-batch.h"

#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char * expr, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

server_media_embd_batch_eligibility make_valid_1d() {
    server_media_embd_batch_eligibility e;
    e.enabled            = true;
    e.batch_n_tokens     = 0;
    e.has_mtmd_tokens    = true;
    e.has_mctx           = true;
    e.has_batch_embd     = true;
    e.n_embd             = 2560;
    e.n_embd_inp         = 2560;
    e.use_mrope          = false;
    e.use_non_causal     = false;
    e.batch_pos_cap_mult = 1;
    e.has_active_lora    = false;
    e.has_token_draft    = false;
    return e;
}

void test_eligibility_guards() {
    // Valid 1D case (pos_mult == 1)
    {
        auto e = make_valid_1d();
        CHECK(server_media_embd_batch_check(e) == server_media_embd_batch_reject_reason::NONE);
    }

    // Valid M-RoPE case (n_embd_inp == n_embd, causal, pos_mult == 4, e.g. MiniCPM-V 4.7)
    {
        auto e = make_valid_1d();
        e.use_mrope          = true;
        e.batch_pos_cap_mult = 4;
        CHECK(server_media_embd_batch_check(e) == server_media_embd_batch_reject_reason::NONE);
    }

    // Qwen3-VL DeepStack: n_embd_inp (10240) != n_embd (2560) MUST reject upfront
    {
        auto e = make_valid_1d();
        e.n_embd             = 2560;
        e.n_embd_inp         = 10240;
        e.use_mrope          = true;
        e.batch_pos_cap_mult = 4;
        CHECK(server_media_embd_batch_check(e) == server_media_embd_batch_reject_reason::EMBD_INP_MISMATCH);
        CHECK(std::strcmp(server_media_embd_batch_reason_str(
            server_media_embd_batch_reject_reason::EMBD_INP_MISMATCH), "n_embd_inp_mismatch") == 0);
    }

    // Gemma 3 / Gemma 4V non-causal vision attention MUST reject upfront
    {
        auto e = make_valid_1d();
        e.use_non_causal = true;
        CHECK(server_media_embd_batch_check(e) == server_media_embd_batch_reject_reason::NON_CAUSAL_ATTENTION);
    }

    // M-RoPE with insufficient batch.pos capacity (pos_mult < 4) MUST reject upfront
    {
        auto e = make_valid_1d();
        e.use_mrope          = true;
        e.batch_pos_cap_mult = 1;
        CHECK(server_media_embd_batch_check(e) == server_media_embd_batch_reject_reason::POS_CAPACITY_TOO_SMALL);
    }

    // Disabled / non-empty batch / missing mtmd / invalid embd / active LoRA / token draft
    {
        auto e = make_valid_1d();
        e.enabled = false;
        CHECK(server_media_embd_batch_check(e) == server_media_embd_batch_reject_reason::DISABLED);
    }
    {
        auto e = make_valid_1d();
        e.batch_n_tokens = 3;
        CHECK(server_media_embd_batch_check(e) == server_media_embd_batch_reject_reason::BATCH_NOT_EMPTY);
    }
    {
        auto e = make_valid_1d();
        e.has_mctx = false;
        CHECK(server_media_embd_batch_check(e) == server_media_embd_batch_reject_reason::NO_MEDIA_CONTEXT);
    }
    {
        auto e = make_valid_1d();
        e.has_batch_embd = false;
        CHECK(server_media_embd_batch_check(e) == server_media_embd_batch_reject_reason::INVALID_EMBD_BUFFER);
    }
    {
        auto e = make_valid_1d();
        e.has_active_lora = true;
        CHECK(server_media_embd_batch_check(e) == server_media_embd_batch_reject_reason::ACTIVE_LORA);
    }
    {
        auto e = make_valid_1d();
        e.has_token_draft = true;
        CHECK(server_media_embd_batch_check(e) == server_media_embd_batch_reject_reason::TOKEN_DRAFT_MODEL);
    }
}

void test_write_positions_bounds() {
    // 1D mode: must ONLY write first n_added elements and leave canary intact
    {
        constexpr int32_t kCanary = 0x13572468;
        std::vector<int32_t> dst(4, kCanary);
        const int32_t pos_t[3] = {10, 11, 12};
        CHECK(server_media_embd_batch_write_positions(
            dst.data(), 3, pos_t, nullptr, nullptr, nullptr, 3, 1));
        CHECK(dst[0] == 10 && dst[1] == 11 && dst[2] == 12);
        CHECK(dst[3] == kCanary);
    }

    // 4D M-RoPE mode: section-major layout [t | y | x | z]
    {
        std::vector<int32_t> dst(12, -1);
        const int32_t pos_t[3] = {1, 2, 3};
        const int32_t pos_y[3] = {10, 20, 30};
        const int32_t pos_x[3] = {100, 200, 300};
        const int32_t pos_z[3] = {0, 0, 0};
        CHECK(server_media_embd_batch_write_positions(
            dst.data(), dst.size(), pos_t, pos_y, pos_x, pos_z, 3, 4));
        CHECK(dst[0] == 1 && dst[1] == 2 && dst[2] == 3);
        CHECK(dst[3] == 10 && dst[4] == 20 && dst[5] == 30);
        CHECK(dst[6] == 100 && dst[7] == 200 && dst[8] == 300);
        CHECK(dst[9] == 0 && dst[10] == 0 && dst[11] == 0);
    }

    // Reject insufficient capacity for 4D M-RoPE
    {
        std::vector<int32_t> dst(4, -1);
        const int32_t p[2] = {1, 2};
        CHECK(!server_media_embd_batch_write_positions(
            dst.data(), dst.size(), p, p, p, p, 2, 4));
    }
}

void test_atomic_commit_and_rollback() {
    // Case 1: Image succeeds, trailing text fails (reproduces Qwen3-VL DeepStack bug pattern).
    // Slot state MUST remain completely unmutated!
    {
        const std::vector<server_media_embd_batch_segment> plan = {
            { /*is_image=*/true,  /*start_idx=*/0,  /*n_tokens=*/64, /*chunk_ptr=*/reinterpret_cast<const void *>(0x1) },
            { /*is_image=*/false, /*start_idx=*/64, /*n_tokens=*/12, /*chunk_ptr=*/nullptr },
        };
        size_t slot_prompt_tokens = 15;
        int commit_calls = 0;
        int encode_calls = 0;
        int embed_calls  = 0;

        const size_t n = server_media_embd_batch_execute_atomic(
            plan,
            [&](const server_media_embd_batch_segment &) {
                ++encode_calls;
                return true;
            },
            [&](const server_media_embd_batch_segment &) {
                ++embed_calls;
                return false; // simulated llama_model_token_embd failure
            },
            [&]() {
                ++commit_calls;
                slot_prompt_tokens += 76;
                return true;
            });

        CHECK(n == 0);
        CHECK(encode_calls == 1);
        CHECK(embed_calls == 1);
        CHECK(commit_calls == 0);
        CHECK(slot_prompt_tokens == 15);
    }

    // Case 2: Pure text plan (zero image chunks) MUST NOT run media-embd-batch at all.
    {
        const std::vector<server_media_embd_batch_segment> plan = {
            { /*is_image=*/false, /*start_idx=*/0, /*n_tokens=*/32, /*chunk_ptr=*/nullptr },
        };
        int embed_calls  = 0;
        int commit_calls = 0;

        const size_t n = server_media_embd_batch_execute_atomic(
            plan,
            [&](const server_media_embd_batch_segment &) { return true; },
            [&](const server_media_embd_batch_segment &) { ++embed_calls; return true; },
            [&]() { ++commit_calls; return true; });

        CHECK(n == 0);
        CHECK(embed_calls == 0);
        CHECK(commit_calls == 0);
    }

    // Case 3: Image + text both succeed -> atomic commit runs once and returns total tokens.
    {
        const std::vector<server_media_embd_batch_segment> plan = {
            { /*is_image=*/false, /*start_idx=*/0,  /*n_tokens=*/10, /*chunk_ptr=*/nullptr },
            { /*is_image=*/true,  /*start_idx=*/10, /*n_tokens=*/64, /*chunk_ptr=*/reinterpret_cast<const void *>(0x2) },
            { /*is_image=*/false, /*start_idx=*/74, /*n_tokens=*/8,  /*chunk_ptr=*/nullptr },
        };
        size_t slot_prompt_tokens = 0;
        int commit_calls = 0;

        const size_t n = server_media_embd_batch_execute_atomic(
            plan,
            [&](const server_media_embd_batch_segment &) { return true; },
            [&](const server_media_embd_batch_segment &) { return true; },
            [&]() {
                ++commit_calls;
                slot_prompt_tokens += 82;
                return true;
            });

        CHECK(n == 82);
        CHECK(commit_calls == 1);
        CHECK(slot_prompt_tokens == 82);
    }
}

void test_multi_slot_batch_stop_condition() {
    // Token-mode batch with remaining capacity keeps batching subsequent slots.
    CHECK(!server_media_embd_batch_should_stop_batching(0,   512, false));
    CHECK(!server_media_embd_batch_should_stop_batching(128, 512, false));

    // Token-mode batch stops once batch.n_tokens reaches or exceeds n_batch.
    CHECK(server_media_embd_batch_should_stop_batching(512, 512, false));
    CHECK(server_media_embd_batch_should_stop_batching(600, 512, false));

    // Embedding-mode batch (batch_is_embd == true) MUST stop immediately even when
    // 0 < batch_n_tokens < n_batch, so subsequent slots cannot mix token-mode rows
    // into an M-RoPE / embedding batch when n_parallel >= 2.
    CHECK(server_media_embd_batch_should_stop_batching(1,   512, true));
    CHECK(server_media_embd_batch_should_stop_batching(256, 512, true));
    CHECK(server_media_embd_batch_should_stop_batching(512, 512, true));
}

} // namespace

int main() {
    test_eligibility_guards();
    test_write_positions_bounds();
    test_atomic_commit_and_rollback();
    test_multi_slot_batch_stop_condition();

    std::printf("test-server-media-embd-batch: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
