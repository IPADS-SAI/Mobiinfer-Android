// Pure state test for MoE step transactions (no backend, no source parsing).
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
    CHECK(s.issued && !s.submitted);
    s.note_submitted(GGML_STATUS_SUCCESS);
    CHECK(!s.settle()); // not completed yet: no settlement
    CHECK(!s.settled);
    s.note_completed();
    CHECK(s.settle());
    CHECK(s.committed && s.settled);
    CHECK(!s.settle()); // exactly once
    CHECK(s.committed); // prior committed result preserved
}

static void test_submit_failure_not_cleared() {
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
    CHECK(!s.note_eval(true, false)); // normal: no observation requested
    CHECK(!s.cancelled() && !s.failed());
    CHECK(s.note_eval(false, true));
    CHECK(!s.cancelled());
    CHECK(!s.note_eval(false, false)); // scheduler returns SUCCESS after break: latch it
    CHECK(s.cancelled() && s.cancel_reason == step_cancel::STEP_CANCEL_CALLBACK);
    s.note_eval(true, true);
    s.note_completed();
    CHECK(s.settle());
    CHECK(!s.committed);
}

static void test_backend_abort() {
    step_result s;
    s.begin(3);
    s.note_submitted(GGML_STATUS_ABORTED);
    s.note_completed();
    CHECK(s.settle() && !s.committed && !s.failed());
    CHECK(s.cancelled() && s.cancel_reason == step_cancel::STEP_CANCEL_EXTERNAL);
}

static void test_kv_and_required_io_errors() {
    step_result s;
    s.begin(4);
    s.note_submitted(GGML_STATUS_SUCCESS);
    s.fail(step_failure::STEP_FAILURE_REQUIRED_IO);
    s.note_completed();
    CHECK(s.settle());
    CHECK(!s.committed && s.failure == step_failure::STEP_FAILURE_REQUIRED_IO);

    s.begin(5);
    s.note_submitted(GGML_STATUS_SUCCESS);
    CHECK(!s.note_eval(false, false, true));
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
    step_result * a = q.begin();
    step_result * b = q.begin();
    step_result * c = q.begin();
    CHECK(a && b && c && q.begin() == nullptr);
    CHECK(q.size() == 3);

    a->note_submitted(GGML_STATUS_SUCCESS);
    b->note_submitted(GGML_STATUS_SUCCESS);
    c->note_submitted(GGML_STATUS_FAILED);

    std::vector<uint64_t> order;
    std::vector<bool> commits;
    auto finish = [&](step_result & r) {
        order.push_back(r.epoch);
        commits.push_back(r.committed);
    };

    // b completes before a: nothing settles out of order.
    b->note_completed();
    CHECK(q.settle_ready(false, finish) == 0);
    CHECK(order.empty());

    // a completes with an interruption: a+b settle in submission order.
    a->note_eval(false, false);
    a->note_completed();
    CHECK(q.settle_ready(false, finish) == 2);
    CHECK(order.size() == 2 && order[0] < order[1]);
    CHECK(!commits[0] && commits[1]);
    CHECK(q.size() == 1);

    // c failed at submit; draining settles it without commit.
    CHECK(q.settle_ready(true, finish) == 1);
    CHECK(order.size() == 3 && !commits[2]);
    CHECK(q.empty());
}

int main() {
    test_delayed_completion();
    test_submit_failure_not_cleared();
    test_eval_callback_semantics();
    test_backend_abort();
    test_kv_and_required_io_errors();
    test_fifo_settlement_and_drain();
    if (g_failures) {
        std::fprintf(stderr, "test-moe-step: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test-moe-step: PASS\n");
    return 0;
}
