#include "sampling.h"
#include "llama-ext.h"
#include "server-greedy-argmax.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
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

struct MockContext {
    bool greedy_argmax_enabled = false;
    void set(bool v) { greedy_argmax_enabled = v; }
    bool get() const { return greedy_argmax_enabled; }
};

struct MockGreedyGuard {
    MockContext & ctx;
    bool active;
    ~MockGreedyGuard() {
        if (active) {
            ctx.set(false);
        }
    }
};

struct BatchFixture {
    std::vector<llama_token>   tokens;
    std::vector<int32_t>       n_seq_id;
    std::vector<llama_seq_id>  seq_storage;
    std::vector<llama_seq_id*> seq_ptrs;
    std::vector<int8_t>        logits;
    llama_batch                batch{};

    void build(const std::vector<llama_seq_id> & seqs, const std::vector<int8_t> & logit_flags, bool null_logits = false) {
        const size_t n = seqs.size();
        tokens.assign(n, 1);
        n_seq_id.assign(n, 1);
        seq_storage = seqs;
        seq_ptrs.resize(n);
        for (size_t i = 0; i < n; ++i) {
            seq_ptrs[i] = &seq_storage[i];
        }
        logits = logit_flags;
        batch = {};
        batch.n_tokens = (int32_t) n;
        batch.token    = tokens.data();
        batch.n_seq_id = n_seq_id.data();
        batch.seq_id   = seq_ptrs.data();
        batch.logits   = null_logits ? nullptr : logits.data();
    }
};

static void test_sampler_null_safety() {
    CHECK(!common_sampler_is_greedy_argmax_eligible(nullptr),
          "nullptr sampler must never be eligible");
}

static void test_sequential_same_context_gating() {
    // Same shared context serving sequential requests:
    //   1. greedy (temp=0, no penalties, no grammar, no rbudget, n_probs=0) -> ON
    //   2. sampled (temp=0.7 / repeat_penalty=1.1)                         -> OFF
    //   3. grammar constrained request                                     -> OFF
    //   4. reasoning budget constrained request                            -> OFF
    //   5. greedy again                                                    -> ON
    MockContext shared_ctx;
    CHECK(!shared_ctx.get(), "default greedy_argmax_enabled must be false");

    enum ReqKind { REQ_GREEDY, REQ_SAMPLED, REQ_GRAMMAR, REQ_RBUDGET };
    auto is_eligible = [](ReqKind k) -> bool {
        return k == REQ_GREEDY;
    };

    const ReqKind sequence[] = { REQ_GREEDY, REQ_SAMPLED, REQ_GRAMMAR, REQ_RBUDGET, REQ_GREEDY };
    const bool expected[]    = { true,       false,       false,       false,       true       };

    for (size_t i = 0; i < 5; ++i) {
        BatchFixture bf;
        bf.build({ 0 }, { 1 });
        const bool ok = server_batch_greedy_argmax_eligible(
            /*env_enabled=*/true,
            /*batch_is_embd=*/false,
            bf.batch,
            [&](llama_seq_id sid) { return sid == 0 && is_eligible(sequence[i]); });
        CHECK(ok == expected[i], "sequential request eligibility matches expected");

        {
            MockGreedyGuard guard{ shared_ctx, ok };
            if (ok) {
                shared_ctx.set(true);
            }
            CHECK(shared_ctx.get() == expected[i], "in-decode context state matches request eligibility");
        }
        CHECK(!shared_ctx.get(), "RAII guard must reset greedy_argmax_enabled to false after decode");
    }
}

static void test_mixed_batch_falls_back_to_full_logits() {
    auto slot_ok = [](llama_seq_id sid) -> bool {
        return sid == 0;
    };

    {
        BatchFixture bf;
        bf.build({ 0, 1 }, { 1, 1 });
        CHECK(!server_batch_greedy_argmax_eligible(true, false, bf.batch, slot_ok),
              "mixed [greedy, sampled] batch must fall back to full logits");
    }

    {
        BatchFixture bf;
        bf.build({ 0, 2 }, { 1, 1 });
        CHECK(!server_batch_greedy_argmax_eligible(true, false, bf.batch, slot_ok),
              "mixed [greedy, grammar/rbudget] batch must fall back to full logits");
    }

    {
        BatchFixture bf;
        bf.build({ 0, 0, 0, 0, 0, 0, 0, 0 }, { 1, 1, 1, 1, 1, 1, 1, 1 });
        CHECK(server_batch_greedy_argmax_eligible(true, false, bf.batch, slot_ok),
              "8-row greedy speculative verify batch must be eligible");
    }

    {
        BatchFixture bf;
        bf.build({ 1, 1, 0 }, { 0, 0, 1 });
        CHECK(server_batch_greedy_argmax_eligible(true, false, bf.batch, slot_ok),
              "only output rows (logits!=0) determine eligibility");
    }
}

static void test_edge_cases() {
    auto always_ok = [](llama_seq_id) -> bool { return true; };
    BatchFixture bf;
    bf.build({ 0 }, { 1 });

    CHECK(!server_batch_greedy_argmax_eligible(false, false, bf.batch, always_ok),
          "env_enabled=false must disable greedy_argmax");
    CHECK(!server_batch_greedy_argmax_eligible(true, true, bf.batch, always_ok),
          "batch_is_embd=true must disable greedy_argmax");

    bf.build({ 0, 0 }, { 0, 0 });
    CHECK(!server_batch_greedy_argmax_eligible(true, false, bf.batch, always_ok),
          "zero output rows must disable greedy_argmax");

    bf.build({ 1, 0 }, {}, /*null_logits=*/true);
    CHECK(server_batch_greedy_argmax_eligible(true, false, bf.batch, [](llama_seq_id sid) { return sid == 0; }),
          "null logits checks implicit last row (eligible)");
    CHECK(!server_batch_greedy_argmax_eligible(true, false, bf.batch, [](llama_seq_id sid) { return sid == 1; }),
          "null logits checks implicit last row (ineligible)");

    llama_set_greedy_argmax(nullptr, true);
    CHECK(!llama_get_greedy_argmax(nullptr), "llama_get_greedy_argmax(nullptr) must return false");
}

} // namespace

int main() {
    test_sampler_null_safety();
    test_sequential_same_context_gating();
    test_mixed_batch_falls_back_to_full_logits();
    test_edge_cases();
    std::printf("test-greedy-argmax-gating: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
