#include "server-thermal-guard.h"
#include "server-queue.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

static void test_disabled_and_min_tokens() {
    int64_t fake_now = 10000;
    int poll_calls = 0;

    server_thermal_guard_config cfg;
    cfg.enabled = false;
    cfg.min_prompt_tokens = 8192;

    server_thermal_guard guard_off(
            cfg,
            [&]() { ++poll_calls; return SERVER_THERMAL_STATUS_CRITICAL; },
            [&]() { return fake_now; });

    auto r0 = guard_off.maybe_pace(65536, [&](int64_t) { return false; });
    CHECK(!r0.polled && !r0.paused && poll_calls == 0);

    cfg.enabled = true;
    server_thermal_guard guard_on(
            cfg,
            [&]() { ++poll_calls; return SERVER_THERMAL_STATUS_CRITICAL; },
            [&]() { return fake_now; });

    // Below min_prompt_tokens: zero polling, zero sleep.
    auto r1 = guard_on.maybe_pace(4096, [&](int64_t) { return false; });
    CHECK(!r1.polled && !r1.paused && poll_calls == 0);
    auto r2 = guard_on.maybe_pace(8191, [&](int64_t) { return false; });
    CHECK(!r2.polled && !r2.paused && poll_calls == 0);
}

static void test_cool_and_poll_interval() {
    int64_t fake_now = 10000;
    int status = SERVER_THERMAL_STATUS_NONE;
    int poll_calls = 0;
    int wait_calls = 0;

    server_thermal_guard_config cfg;
    cfg.enabled = true;
    cfg.min_prompt_tokens = 8192;
    cfg.poll_interval_ms = 2000;

    server_thermal_guard guard(
            cfg,
            [&]() { ++poll_calls; return status; },
            [&]() { return fake_now; });

    // NONE, LIGHT, MODERATE, ERROR must all sleep 0ms.
    for (int st : { SERVER_THERMAL_STATUS_NONE, SERVER_THERMAL_STATUS_LIGHT,
                    SERVER_THERMAL_STATUS_MODERATE, SERVER_THERMAL_STATUS_ERROR }) {
        status = st;
        auto r = guard.maybe_pace(16384, [&](int64_t) { ++wait_calls; return false; });
        CHECK(r.polled && !r.paused && r.paused_ms == 0 && r.severe_streak == 0);
        // Immediate re-call within poll_interval_ms must not re-poll.
        fake_now += 1500;
        auto r_skip = guard.maybe_pace(17408, [&](int64_t) { ++wait_calls; return false; });
        CHECK(!r_skip.polled && !r_skip.paused);
        fake_now += 600;
    }
    CHECK(poll_calls == 4);
    CHECK(wait_calls == 0);
}

static void test_severe_escalation_critical_and_recovery() {
    int64_t fake_now = 50000;
    int status = SERVER_THERMAL_STATUS_SEVERE;
    int pre_pause_calls = 0;

    server_thermal_guard_config cfg;
    cfg.enabled              = true;
    cfg.min_prompt_tokens    = 8192;
    cfg.poll_interval_ms     = 2000;
    cfg.severe_base_pause_ms = 2000;
    cfg.severe_step_pause_ms = 1000;
    cfg.severe_max_pause_ms  = 6000;
    cfg.critical_pause_ms    = 6000;
    cfg.critical_max_pause_ms = 8000;
    cfg.slice_ms             = 100;

    server_thermal_guard guard(
            cfg,
            [&]() { return status; },
            [&]() { return fake_now; });

    auto wait_fn = [&](int64_t step_ms) -> bool {
        fake_now += step_ms;
        return false;
    };
    auto pre_fn = [&]() { ++pre_pause_calls; };

    // Consecutive SEVERE chunks ramp: 2000 -> 3000 -> 4000 -> 5000 -> 6000 -> 6000 (capped).
    const int64_t expected_severe[] = { 2000, 3000, 4000, 5000, 6000, 6000 };
    for (int i = 0; i < 6; ++i) {
        auto r = guard.maybe_pace(32768 + i * 1024, wait_fn, pre_fn);
        CHECK(r.polled && r.paused && !r.interrupted);
        CHECK(r.status == SERVER_THERMAL_STATUS_SEVERE);
        CHECK(r.severe_streak == i + 1);
        CHECK(r.paused_ms == expected_severe[i]);
        fake_now += 2500; // simulate next prefill chunk
    }
    CHECK(pre_pause_calls == 6);

    // Cooling back to MODERATE resets streak to 0 and pauses 0ms.
    status = SERVER_THERMAL_STATUS_MODERATE;
    auto r_cool = guard.maybe_pace(40960, wait_fn, pre_fn);
    CHECK(r_cool.polled && !r_cool.paused && r_cool.severe_streak == 0);
    CHECK(pre_pause_calls == 6);

    // Returning to SEVERE restarts at base 2000ms.
    fake_now += 2500;
    status = SERVER_THERMAL_STATUS_SEVERE;
    auto r_re = guard.maybe_pace(41984, wait_fn, pre_fn);
    CHECK(r_re.paused && r_re.severe_streak == 1 && r_re.paused_ms == 2000);

    // CRITICAL (4) -> 6000ms, EMERGENCY (5) -> 7000ms, SHUTDOWN (6) -> 8000ms.
    fake_now += 2500;
    status = SERVER_THERMAL_STATUS_CRITICAL;
    auto r_crit = guard.maybe_pace(43008, wait_fn, pre_fn);
    CHECK(r_crit.paused && r_crit.paused_ms == 6000);

    fake_now += 2500;
    status = SERVER_THERMAL_STATUS_EMERGENCY;
    auto r_emg = guard.maybe_pace(44032, wait_fn, pre_fn);
    CHECK(r_emg.paused && r_emg.paused_ms == 7000);

    fake_now += 2500;
    status = SERVER_THERMAL_STATUS_SHUTDOWN;
    auto r_sd = guard.maybe_pace(45056, wait_fn, pre_fn);
    CHECK(r_sd.paused && r_sd.paused_ms == 8000);

    CHECK(guard.total_pauses() == 10);
    CHECK(guard.total_paused_ms() == (2000 + 3000 + 4000 + 5000 + 6000 + 6000 + 2000 + 6000 + 7000 + 8000));
}

static void test_cancel_interruptibility() {
    int64_t fake_now = 100000;
    int slices = 0;

    server_thermal_guard_config cfg;
    cfg.enabled = true;
    cfg.min_prompt_tokens = 8192;
    cfg.critical_pause_ms = 6000;
    cfg.slice_ms = 100;

    server_thermal_guard guard(
            cfg,
            []() { return SERVER_THERMAL_STATUS_CRITICAL; },
            [&]() { return fake_now; });

    // Cancel arrives on the 3rd 100ms slice -> must abort immediately (~300ms, not 6000ms).
    auto r = guard.maybe_pace(65536, [&](int64_t step_ms) -> bool {
        ++slices;
        fake_now += step_ms;
        return slices >= 3;
    });
    CHECK(r.polled && r.paused && r.interrupted);
    CHECK(slices == 3);
    CHECK(r.paused_ms == 300);
}

static void test_server_queue_wait_interruptible() {
    // 1. Cancel task wakes wait_interruptible immediately when called from update_slots().
    {
        server_queue q;
        std::atomic<bool> entered{false};
        std::atomic<bool> got_interrupted{false};
        std::atomic<int64_t> wait_elapsed_ms{-1};
        q.on_new_task([](server_task &&) {});
        q.on_update_slots([&]() {
            if (!entered.exchange(true)) {
                const auto t0 = std::chrono::steady_clock::now();
                const bool interrupted = q.wait_interruptible(2000);
                const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0).count();
                got_interrupted.store(interrupted);
                wait_elapsed_ms.store(elapsed_ms);
            }
        });
        std::thread loop_thr([&]() { q.start_loop(-1); });

        // Kick off update_slots() via a dummy wakeup, then post CANCEL while paused inside update_slots().
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        q.wakeup();
        while (!entered.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        server_task cancel_task(SERVER_TASK_TYPE_CANCEL);
        cancel_task.id = q.get_new_id();
        cancel_task.id_target = 999;
        q.post(std::move(cancel_task), true);

        while (wait_elapsed_ms.load() < 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        q.terminate();
        loop_thr.join();

        CHECK(got_interrupted.load());
        CHECK(wait_elapsed_ms.load() < 800);
    }

    // 2. terminate() wakes wait_interruptible immediately when called from update_slots().
    {
        server_queue q;
        std::atomic<bool> entered{false};
        std::atomic<bool> got_interrupted{false};
        std::atomic<int64_t> wait_elapsed_ms{-1};
        q.on_new_task([](server_task &&) {});
        q.on_update_slots([&]() {
            if (!entered.exchange(true)) {
                const auto t0 = std::chrono::steady_clock::now();
                const bool interrupted = q.wait_interruptible(2000);
                const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - t0).count();
                got_interrupted.store(interrupted);
                wait_elapsed_ms.store(elapsed_ms);
            }
        });
        std::thread loop_thr([&]() { q.start_loop(-1); });

        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        q.wakeup();
        while (!entered.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        q.terminate();
        loop_thr.join();

        CHECK(got_interrupted.load());
        CHECK(wait_elapsed_ms.load() < 800);
    }
}

int main() {
    test_disabled_and_min_tokens();
    test_cool_and_poll_interval();
    test_severe_escalation_critical_and_recovery();
    test_cancel_interruptibility();
    test_server_queue_wait_interruptible();
    std::printf("test-server-thermal-guard: ALL PASS\n");
    return 0;
}
