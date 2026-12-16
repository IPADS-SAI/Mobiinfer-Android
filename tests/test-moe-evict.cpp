#include "../src/llama-moe-config.h"
#include "../src/llama-moe-evict.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <initializer_list>
#include <mutex>
#include <string_view>
#include <thread>
#include <utility>

using llama_moe::evict_spec;
using llama_moe::parse_evict_layers;
using llama_moe::parse_evict_spec;
using llama_moe::slot_manager;

static int failures = 0;

static void expect_spec(std::string_view text, slot_manager::evict_policy policy, uint32_t decay,
                        bool empty_is_default = false) {
    try {
        const evict_spec got = parse_evict_spec(text, "TEST_EVICT", empty_is_default);
        if (got.policy != policy || got.decay_period != decay) {
            std::printf("FAIL parse_evict_spec(\"%.*s\") = policy=%d decay=%u, want policy=%d decay=%u\n",
                        (int) text.size(), text.data(), (int) got.policy, got.decay_period,
                        (int) policy, decay);
            ++failures;
        }
    } catch (const std::exception & e) {
        std::printf("FAIL parse_evict_spec(\"%.*s\") threw: %s\n",
                    (int) text.size(), text.data(), e.what());
        ++failures;
    }
}

static void expect_spec_error(std::string_view text, bool empty_is_default = false) {
    try {
        const evict_spec got = parse_evict_spec(text, "TEST_EVICT", empty_is_default);
        std::printf("FAIL parse_evict_spec(\"%.*s\") accepted policy=%d decay=%u\n",
                    (int) text.size(), text.data(), (int) got.policy, got.decay_period);
        ++failures;
    } catch (const std::exception &) {
    }
}

static void expect_layers_ok(std::string_view text,
                             const std::initializer_list<std::pair<int32_t, evict_spec>> & want) {
    try {
        const auto got = parse_evict_layers(text, "TEST_LAYERS");
        bool ok = got.size() == want.size();
        for (const auto & item : want) {
            const auto it = got.find(item.first);
            ok = ok && it != got.end() &&
                it->second.policy == item.second.policy &&
                it->second.decay_period == item.second.decay_period;
        }
        if (!ok) {
            std::printf("FAIL parse_evict_layers(\"%.*s\") returned an unexpected map\n",
                        (int) text.size(), text.data());
            ++failures;
        }
    } catch (const std::exception & e) {
        std::printf("FAIL parse_evict_layers(\"%.*s\") threw: %s\n",
                    (int) text.size(), text.data(), e.what());
        ++failures;
    }
}

static void expect_layers_error(std::string_view text) {
    try {
        const auto got = parse_evict_layers(text, "TEST_LAYERS");
        std::printf("FAIL parse_evict_layers(\"%.*s\") accepted %zu entries\n",
                    (int) text.size(), text.data(), got.size());
        ++failures;
    } catch (const std::exception &) {
    }
}

static void test_one_shot_log_does_not_wait_for_callback() {
    std::atomic<bool> logged{false};
    std::atomic<int> log_calls{0};
    std::atomic<int> returns{0};
    std::atomic<bool> first_in_callback{false};
    std::atomic<bool> second_returned{false};
    std::atomic<bool> second_returned_while_winner_waiting{false};
    std::mutex mutex;
    std::condition_variable cv;

    // The winner simulates moe_log() invoking a user callback that waits for another
    // runtime's initialization to finish. That other runtime calls log_once below.
    // A regression to std::call_once blocks the second caller until the callback
    // returns; the callback's bounded wait detects that and fails the test.
    std::thread winner([&] {
        llama_moe::detail::invoke_log_once(logged, [&] {
            ++log_calls;
            {
                std::lock_guard<std::mutex> lock(mutex);
                first_in_callback.store(true);
            }
            cv.notify_all();

            std::unique_lock<std::mutex> lock(mutex);
            const bool returned = cv.wait_for(lock, std::chrono::seconds(5),
                [&] { return second_returned.load(); });
            second_returned_while_winner_waiting.store(returned && second_returned.load());
        });
        ++returns;
    });

    {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] { return first_in_callback.load(); });
    }

    std::thread second([&] {
        llama_moe::detail::invoke_log_once(logged, [&] {
            ++log_calls;
        });
        second_returned.store(true);
        ++returns;
        cv.notify_all();
    });

    winner.join();
    second.join();

    if (log_calls.load() != 1 || returns.load() != 2 ||
        !second_returned_while_winner_waiting.load() || !logged.load()) {
        std::printf("FAIL one-shot log claim: log_calls=%d returns=%d "
                    "second_returned_while_winner_waiting=%d logged=%d\n",
                    log_calls.load(), returns.load(),
                    (int) second_returned_while_winner_waiting.load(), (int) logged.load());
        ++failures;
    }
}

static void expect_true(bool cond, const char * msg) {
    if (!cond) {
        std::printf("FAIL %s\n", msg);
        ++failures;
    }
}

static void test_lrfu_eviction_and_invariants() {
    using policy = slot_manager::evict_policy;
    std::mutex mtx;

    // 1. One-hit wonder eviction vs warm working set (W=4, 16 experts)
    {
        slot_manager m(mtx, 16, 4, 4, true, 0, false, policy::lrfu, 24);
        expect_true(std::string_view(m.evict_policy_name()) == "lrfu", "lrfu policy name");
        expect_true(m.evict_decay_period() == 24, "lrfu default half-life");

        auto load_and_touch = [&](int32_t exp, int32_t rank) {
            auto r = m.acquire(exp, {1, 0});
            if (r.owner) {
                expect_true(m.complete(r.request), "complete demand load");
            }
            m.touch(exp, nullptr, rank);
            return r;
        };

        // Warm experts 0, 1, 2 across 3 steps
        for (int step = 0; step < 3; ++step) {
            m.begin_step(1);
            load_and_touch(0, 0);
            load_and_touch(1, 1);
            load_and_touch(2, 2);
        }
        // Cold one-hit wonder expert 10 enters slot 3 at step 4
        m.begin_step(1);
        load_and_touch(10, 7);

        // Next cold miss (expert 11) must evict one-hit wonder 10, NOT older warm experts 0/1/2
        m.begin_step(1);
        auto r = m.acquire(11, {1, 0});
        expect_true(r.owner && r.victim && r.victim.expert == 10,
                    "lrfu evicts one-hit wonder before warm working-set experts");
        expect_true(m.complete(r.request), "complete expert 11");
        expect_true(m.resident_slot(0) >= 0 && m.resident_slot(1) >= 0 && m.resident_slot(2) >= 0,
                    "warm experts remain resident after cold miss");
    }

    // 2. Step deduplication & best-rank invariance regardless of touch order
    {
        slot_manager m_fwd(mtx, 16, 4, 4, true, 0, false, policy::lrfu, 24);
        slot_manager m_rev(mtx, 16, 4, 4, true, 0, false, policy::lrfu, 24);
        auto load_one = [](slot_manager & m, int32_t e) {
            auto r = m.acquire(e, {1, 0});
            if (r.owner) m.complete(r.request);
        };
        load_one(m_fwd, 5); load_one(m_rev, 5);
        m_fwd.begin_step(6);
        m_fwd.touch(5, nullptr, 0);
        m_fwd.touch(5, nullptr, 6);
        m_fwd.touch(5, nullptr, 3);

        m_rev.begin_step(6);
        m_rev.touch(5, nullptr, 3);
        m_rev.touch(5, nullptr, 6);
        m_rev.touch(5, nullptr, 0);

        expect_true(m_fwd.evict_touches() == 1 && m_rev.evict_touches() == 1,
                    "lrfu deduplicates multiple touches of same expert in one step");
        expect_true(m_fwd.lrfu_score(5) == m_rev.lrfu_score(5),
                    "lrfu best-rank score is invariant to touch iteration order");
    }

    // 3. Prefetch complete() does NOT inflate score; unselected prefetch evicted first
    {
        slot_manager m(mtx, 16, 4, 3, true, 1, false, policy::lrfu, 24);
        m.begin_step(1);
        for (int32_t e = 0; e < 3; ++e) {
            auto r = m.acquire(e, {1, 0}, slot_manager::origin::demand);
            m.complete(r.request);
            m.touch(e, nullptr, e);
        }
        // Speculative prefetch loads expert 9 into the 4th slot, never touched
        auto pf = m.acquire(9, {1, 1}, slot_manager::origin::prefetch);
        expect_true(pf.owner && m.complete(pf.request), "prefetch completes");
        expect_true(std::isinf(m.lrfu_score(9)) && m.lrfu_score(9) < 0,
                    "prefetch complete() leaves lrfu_score at -inf until touched");

        // Demand miss for expert 12 must evict untouched prefetch 9 (not older demand 0/1/2)
        m.begin_step(1);
        auto r = m.acquire(12, {1, 0}, slot_manager::origin::demand);
        expect_true(r.owner && r.victim && r.victim.expert == 9,
                    "unselected prefetch evicted before warmed demand residents");
        m.complete(r.request);
    }

    // 3b. Sibling prefetches in the same job must NOT cannibalize each other under LRFU + pf_probation
    {
        slot_manager m(mtx, 16, 6, 4, true, 2, true /* pf_probation */, policy::lrfu, 24);
        m.begin_step(1);
        for (int32_t e = 0; e < 6; ++e) {
            auto r = m.acquire(e, {1, 0}, slot_manager::origin::demand);
            m.complete(r.request);
            m.touch(e, nullptr, e);
        }
        // Now submit 2 sibling prefetches (10, 11): 11 MUST NOT evict just-completed 10!
        auto pf0 = m.acquire(10, {2, 1}, slot_manager::origin::prefetch);
        expect_true(pf0.owner && m.complete(pf0.request), "pf0 completes");
        auto pf1 = m.acquire(11, {2, 1}, slot_manager::origin::prefetch);
        expect_true(pf1.owner && pf1.victim && pf1.victim.expert != 10,
                    "sibling prefetch must not cannibalize just-completed prefetch");
        expect_true(m.complete(pf1.request), "pf1 completes");
        expect_true(m.resident_slot(10) >= 0 && m.resident_slot(11) >= 0,
                    "both sibling prefetches stay resident for upcoming demand");
    }

    // 4. demote() overrides LRFU priority without corrupting score history; pins & hints honored
    {
        slot_manager m(mtx, 16, 4, 4, true, 0, false, policy::lrfu, 24);
        for (int step = 0; step < 3; ++step) {
            m.begin_step(1);
            for (int32_t e = 0; e < 4; ++e) {
                auto r = m.acquire(e, {1, 0});
                if (r.owner) m.complete(r.request);
                m.touch(e, nullptr, e);
            }
        }
        const double pre_demote_score = m.lrfu_score(0);
        // Expert 0 is hottest (rank 0), demote it -> must become immediate victim
        expect_true(m.demote(0), "demote hot expert 0");
        expect_true(m.lrfu_score(0) == pre_demote_score, "demote preserves historical lrfu score");

        // Pin expert 1 and hint expert 2; next miss evicts demoted 0
        int32_t sel[1] = {1};
        m.pin_selected(sel, 1);
        m.set_hints({2});
        auto r = m.acquire(14, {1, 0});
        expect_true(r.owner && r.victim && r.victim.expert == 0,
                    "demoted expert evicted ahead of non-demoted colder experts");
        m.complete(r.request);
        m.release_selected();
        expect_true(m.pins() == 0, "selected pins cleanly released");
    }

    // 5. Asymmetric W_l chunk shrink/grow (set_slot_backed_range) preserves LRFU history & invariants
    {
        slot_manager m(mtx, 16, 8, 8, true, 0, false, policy::lrfu, 24);
        for (int step = 0; step < 4; ++step) {
            m.begin_step(1);
            for (int32_t e = 0; e < 4; ++e) {
                auto r = m.acquire(e, {1, 0});
                if (r.owner) m.complete(r.request);
                m.touch(e, nullptr, e);
            }
        }
        // Shrink upper 4 slots [4..8) (simulating PR #139 donor chunk donation)
        m.set_slot_backed_range(4, 8, false);
        expect_true(m.backed_slots() == 4, "shrunk backed_slots == 4");
        expect_true(std::isfinite(m.lrfu_score(0)), "lrfu_score preserved after shrink");

        // Grow slots [4..8) back (simulating PR #139 receiver chunk allocation)
        m.set_slot_backed_range(4, 8, true);
        expect_true(m.backed_slots() == 8, "regrown backed_slots == 8");
        m.begin_step(1);
        auto r = m.acquire(15, {1, 0});
        expect_true(r.owner && !r.victim && r.request.slot >= 4,
                    "regrown free slot used before evicting existing residents");
        m.complete(r.request);
    }

    // 6. Scan-resistance & long-horizon numerical stability (no overflow at 1,000,000 tokens)
    {
        slot_manager m_lru(mtx, 64, 8, 8, true, 0, false, policy::lru, 0);
        slot_manager m_lrfu(mtx, 64, 8, 8, true, 0, false, policy::lrfu, 24);
        int miss_lru = 0, miss_lrfu = 0;
        auto run_step = [](slot_manager & m, const int32_t * ids, int n, int & misses) {
            m.pin_selected(ids, (size_t) n);
            m.begin_step(1);
            for (int i = 0; i < n; ++i) {
                auto r = m.acquire(ids[i], {1, 0});
                if (r.owner) { ++misses; m.complete(r.request); }
            }
            for (int i = 0; i < n; ++i) m.touch(ids[i], nullptr, i);
            m.release_selected();
        };
        // Hot working set {0..5} interleaved with cold scan bursts {10..63}
        int cold = 10;
        for (int s = 0; s < 60; ++s) {
            int32_t batch[4];
            if ((s % 3) != 2) {
                // Working set access: alternate {0,1,2,3} and {3,4,5,0} so the half
                // evicted during the scan burst is immediately requested first.
                const bool first_half = (s % 3 == 0);
                batch[0] = first_half ? 0 : 3;
                batch[1] = first_half ? 1 : 4;
                batch[2] = first_half ? 2 : 5;
                batch[3] = first_half ? 3 : 0;
            } else {
                // One-hit-wonder cold scan burst
                for (int k = 0; k < 4; ++k) {
                    batch[k] = cold++;
                    if (cold >= 64) cold = 10;
                }
            }
            run_step(m_lru, batch, 4, miss_lru);
            run_step(m_lrfu, batch, 4, miss_lrfu);
        }
        expect_true(miss_lrfu < miss_lru, "lrfu strictly beats lru on scan+working-set workload");

        // Long-horizon numerical stability check (1,000,000 tokens)
        llama_moe::lrfu_tracker tr;
        tr.init(16, 24);
        for (int s = 0; s < 200000; ++s) {
            tr.begin_step(5); // 1,000,000 tokens
            tr.touch(s & 7, s & 7);
        }
        for (int e = 0; e < 8; ++e) {
            expect_true(std::isfinite(tr.score(e)), "lrfu_tracker finite after 1M tokens");
        }
    }
}

int main() {
    using policy = slot_manager::evict_policy;

    test_one_shot_log_does_not_wait_for_callback();
    test_lrfu_eviction_and_invariants();

    expect_spec("", policy::lru, 0, true);
    expect_spec("lru", policy::lru, 0);
    expect_spec("lfu", policy::lfu, 0);
    expect_spec("lfu0", policy::lfu, 0);
    expect_spec("lfu1", policy::lfu, 1);
    expect_spec("lfu512", policy::lfu, 512);
    expect_spec("lfu4294967295", policy::lfu, UINT32_MAX);
    expect_spec("lrfu", policy::lrfu, slot_manager::kDefaultLrfuHalfLife);
    expect_spec("lrfu1", policy::lrfu, 1);
    expect_spec("lrfu24", policy::lrfu, 24);
    expect_spec("lrfu64", policy::lrfu, 64);

    expect_spec_error("");
    expect_spec_error("lru0");
    expect_spec_error("lr j");
    expect_spec_error("LFU");
    expect_spec_error("LRFU");
    expect_spec_error("lfugarbage");
    expect_spec_error("lfu512junk");
    expect_spec_error("lfu-1");
    expect_spec_error("lfu+1");
    expect_spec_error("lfu 1");
    expect_spec_error("lfu1.5");
    expect_spec_error("lfu4294967296");
    expect_spec_error("lfu999999999999999999999");
    expect_spec_error("lrfu0");
    expect_spec_error("lrfugarbage");
    expect_spec_error("lrfu24junk");
    expect_spec_error("lrfu-1");

    expect_layers_ok("", {});
    expect_layers_ok("0:lru", {{0, {policy::lru, 0}}});
    expect_layers_ok("0:lfu,39:lfu512", {
        {0, {policy::lfu, 0}},
        {39, {policy::lfu, 512}},
    });
    expect_layers_ok("0:lrfu,15:lrfu32,39:lru", {
        {0, {policy::lrfu, slot_manager::kDefaultLrfuHalfLife}},
        {15, {policy::lrfu, 32}},
        {39, {policy::lru, 0}},
    });
    expect_layers_ok("2147483647:lfu", {{2147483647, {policy::lfu, 0}}});
    expect_layers_ok("0:lru,0:lfu512", {{0, {policy::lfu, 512}}});

    expect_layers_error(",");
    expect_layers_error("0:lfu,");
    expect_layers_error(",0:lfu");
    expect_layers_error("0:lfu,,1:lru");
    expect_layers_error("0");
    expect_layers_error(":lfu");
    expect_layers_error("-1:lfu");
    expect_layers_error("+1:lfu");
    expect_layers_error("bogus:lfu512");
    expect_layers_error("4294967296:lfu");
    expect_layers_error("2147483648:lfu");
    expect_layers_error("0:");
    expect_layers_error("0:lfugarbage");
    expect_layers_error("0:lfu512junk");
    expect_layers_error("0:lfu:extra");
    expect_layers_error("0:lrfu0");
    expect_layers_error("0:lrfu24junk");

    // 7. Auto-enable pf_probation policy: ON for LRFU/LFU when unset, OFF for LRU, explicit overrides win
    {
        using llama_moe::config::effective_pf_probation;
        expect_true(effective_pf_probation(false, false, true),  "unset + LRFU/LFU -> auto pf_probation ON");
        expect_true(!effective_pf_probation(false, false, false), "unset + LRU -> auto pf_probation OFF");
        expect_true(!effective_pf_probation(true, false, true),  "explicit 0 + LRFU -> pf_probation OFF");
        expect_true(effective_pf_probation(true, true, false),   "explicit 1 + LRU -> pf_probation ON");
    }

    // 8. Auto-LRFU threshold evaluates cache_slots (window_width - prefetch_slots), not total slots
    {
        using llama_moe::config::should_auto_enable_lrfu;
        expect_true(should_auto_enable_lrfu(140, 12, 256),  "Q3_K W=128+pf12 (140) -> auto LRFU ON");
        expect_true(should_auto_enable_lrfu(104, 8,  256),  "Q4_0 W=96+pf8 (104) -> auto LRFU ON");
        expect_true(should_auto_enable_lrfu(64,  8,  256),  "Q3_K W=56+pf8 (64) -> auto LRFU ON");
        expect_true(!should_auto_enable_lrfu(192, 16, 256), "Q2_K W=176+pf16 (192) -> auto LRFU OFF (LRU)");
        expect_true(!should_auto_enable_lrfu(172, 16, 256), "Q2_K W=156+pf16 (172) -> auto LRFU OFF (LRU)");
        expect_true(!should_auto_enable_lrfu(141, 12, 256), "cache=129 (141-12) -> auto LRFU OFF");
        expect_true(!should_auto_enable_lrfu(256, 16, 256), "all-resident W=256 -> auto LRFU OFF");
        expect_true(!should_auto_enable_lrfu(128, 0,  128), "small all-resident W=E=128 -> auto LRFU OFF");
        expect_true(!should_auto_enable_lrfu(0,   0,  256), "W=0 -> auto LRFU OFF");
    }

    if (failures) {
        std::printf("%d FAILURE(S)\n", failures);
        return 1;
    }
    std::printf("all MoE eviction parser & LRFU cases passed\n");
    return 0;
}
