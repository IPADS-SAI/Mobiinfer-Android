// Host unit tests for per-submission MoE step transactions and FIFO settlement
// (src/llama-moe-step.h).

#include "../src/llama-moe-step.h"

#include <cstdio>
#include <vector>

using namespace llama_moe;

static int g_failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #cond); \
        ++g_failures; \
    } \
} while (0)

static void test_delayed_completion() {
    step_result s;
    s.begin(7);
    CHECK(s.issued && !s.submitted && s.epoch == 7);
    s.note_submitted(GGML_STATUS_SUCCESS);
    CHECK(!s.settle()); // not completed yet: no settlement
    CHECK(!s.settled);
    s.note_completed();
    CHECK(s.settle());
    CHECK(s.committed && s.settled);
    CHECK(!s.settle()); // settles at most once
    CHECK(s.committed); // prior committed result preserved
}

static void test_submit_and_kv_failure_not_cleared() {
    step_result s;
    s.begin(1);
    s.note_submitted(GGML_STATUS_FAILED);
    s.note_completed();
    CHECK(s.settle());
    CHECK(!s.committed);
    CHECK(s.failed() && s.failure == step_failure::STEP_FAILURE_SUBMIT);

    s.begin(2);
    s.note_submitted(GGML_STATUS_SUCCESS);
    s.fail(step_failure::STEP_FAILURE_KV_STREAM);
    s.note_completed();
    CHECK(!s.can_commit());
    CHECK(s.settle());
    CHECK(!s.committed);
    CHECK(s.failure == step_failure::STEP_FAILURE_KV_STREAM);
}

static void test_eval_callback_semantics() {
    step_result s;
    s.begin(3);
    s.note_submitted(GGML_STATUS_SUCCESS);
    CHECK(!s.note_eval(true, false)); // normal: ask=true returning false means no observation needed
    CHECK(!s.cancelled() && !s.failed());
    CHECK(s.note_eval(false, true));
    CHECK(!s.cancelled());
    CHECK(!s.note_eval(false, false)); // scheduler returns SUCCESS after callback break: latch cancel
    CHECK(s.cancelled() && s.cancel_reason == step_cancel::STEP_CANCEL_CALLBACK);
    s.note_eval(true, true);
    s.note_completed();
    CHECK(s.settle());
    CHECK(!s.committed);
}

static void test_backend_abort_and_required_io() {
    step_result s;
    s.begin(3);
    s.note_submitted(GGML_STATUS_ABORTED);
    s.note_completed();
    CHECK(s.settle() && !s.committed && !s.failed());
    CHECK(s.cancelled() && s.cancel_reason == step_cancel::STEP_CANCEL_EXTERNAL);

    s.begin(4);
    s.note_submitted(GGML_STATUS_SUCCESS);
    s.fail(step_failure::STEP_FAILURE_REQUIRED_IO);
    s.note_completed();
    CHECK(s.settle());
    CHECK(!s.committed && s.failure == step_failure::STEP_FAILURE_REQUIRED_IO);

    s.begin(5);
    s.note_submitted(GGML_STATUS_SUCCESS);
    CHECK(!s.note_eval(false, false, /*kv_failure=*/true));
    CHECK(!s.cancelled());
    s.cancel(step_cancel::STEP_CANCEL_EXTERNAL);
    s.note_completed();
    CHECK(!s.can_commit());
    CHECK(s.settle());
    CHECK(!s.committed);
    CHECK(s.failure == step_failure::STEP_FAILURE_KV_STREAM);
    CHECK(s.cancelled() && s.cancel_reason == step_cancel::STEP_CANCEL_EXTERNAL);
}

static void test_fifo_settlement_and_drain() {
    step_ledger<3> q;
    CHECK(q.capacity() == 3 && q.empty());
    step_result * a = q.begin();
    step_result * b = q.begin();
    step_result * c = q.begin();
    CHECK(a && b && c && q.begin() == nullptr);
    CHECK(q.size() == 3);

    a->note_submitted(GGML_STATUS_SUCCESS);
    a->runtime.history.tokens = { 101 };
    a->runtime.history.experts = { 1, 2, 3, 4 };
    a->runtime.history.l0_stride = 4;

    b->note_submitted(GGML_STATUS_SUCCESS);
    b->runtime.history.tokens = { 202 };
    b->runtime.history.experts = { 5, 6, 7, 8 };
    b->runtime.history.l0_stride = 4;

    c->note_submitted(GGML_STATUS_FAILED);

    std::vector<uint64_t> order;
    std::vector<bool> commits;
    std::vector<int32_t> committed_tokens;
    auto finish = [&](step_result & r) {
        order.push_back(r.epoch);
        commits.push_back(r.committed);
        if (r.committed && !r.runtime.history.tokens.empty()) {
            committed_tokens.push_back(r.runtime.history.tokens[0]);
        }
    };

    // b completes before a: nothing settles out of submission order.
    b->note_completed();
    CHECK(q.settle_ready(false, finish) == 0);
    CHECK(order.empty());

    // a completes with callback interruption: a (discarded) then b (committed) settle in FIFO order.
    a->note_eval(false, false);
    a->note_completed();
    CHECK(q.settle_ready(false, finish) == 2);
    CHECK(order.size() == 2 && order[0] < order[1]);
    CHECK(!commits[0] && commits[1]);
    CHECK(committed_tokens.size() == 1 && committed_tokens[0] == 202);
    CHECK(q.size() == 1);

    // c failed at submit; draining settles it without commit and resets head to 0.
    CHECK(q.settle_ready(true, finish) == 1);
    CHECK(order.size() == 3 && !commits[2]);
    CHECK(q.empty());

    // Reusing the warmed ledger after drain clears old history contents while keeping monotonic epochs.
    step_result * d = q.begin();
    CHECK(d != nullptr && d->epoch > order.back());
    CHECK(d->runtime.history.tokens.empty() && d->runtime.history.experts.empty());
    CHECK(d->runtime.history.l0_stride == 0 && d->runtime.history.rows == 0);
}

int main() {
    test_delayed_completion();
    test_submit_and_kv_failure_not_cleared();
    test_eval_callback_semantics();
    test_backend_abort_and_required_io();
    test_fifo_settlement_and_drain();
    if (g_failures) {
        std::fprintf(stderr, "test-moe-step: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test-moe-step: PASS\n");
    return 0;
}
