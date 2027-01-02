#include "../tools/omni/omni_async_pipeline.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <thread>
#include <vector>

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "%s:%d: %s\n", __func__, __LINE__, #c); std::abort(); } } while (false)

using namespace std::chrono_literals;
using clock_type = std::chrono::steady_clock;
using queue_type = OmniStageQueue<int>;

template <typename Predicate>
static void await(Predicate ready) {
    const auto deadline = clock_type::now() + 5s;
    while (!ready()) {
        CHECK(clock_type::now() < deadline);
        std::this_thread::yield();
    }
}

static queue_type::Item item(uint64_t generation, int value, bool final = false) {
    return { generation, final, std::make_unique<int>(value) };
}

static void test_backpressure_and_waits() {
    queue_type queue(1);
    CHECK(queue.try_push(item(0, 10)));
    auto pending = item(0, 20, true);
    CHECK(queue.telemetry().depth == 1);
    CHECK(!queue.try_push(std::move(pending)));
    CHECK(pending.payload && *pending.payload == 20);

    std::thread producer([&] { CHECK(queue.push(std::move(pending))); });
    await([&] { return queue.telemetry().waiting_pushers == 1; });
    const auto push_start = clock_type::now();
    std::this_thread::sleep_for(5ms);
    CHECK(*queue.pop()->payload == 10);
    producer.join();

    const auto push_wait = queue.telemetry().push_wait_us;
    CHECK(std::chrono::microseconds(push_wait) >= 5ms);
    CHECK(std::chrono::microseconds(push_wait) <= clock_type::now() - push_start + 1s);
    const auto final = queue.pop();
    CHECK(final && final->is_final && *final->payload == 20);

    std::thread consumer([&] {
        const auto next = queue.pop();
        CHECK(next && !next->is_final && *next->payload == 30);
    });
    await([&] { return queue.telemetry().waiting_poppers == 1; });
    std::this_thread::sleep_for(5ms);
    CHECK(queue.push(item(0, 30)));
    consumer.join();
    const auto timing = queue.telemetry();
    CHECK(timing.push_wait_us == push_wait);
    CHECK(std::chrono::microseconds(timing.pop_wait_us) >= 5ms);
    CHECK(timing.wait_us >= timing.push_wait_us + timing.pop_wait_us);
    CHECK(timing.wait_us <= timing.push_wait_us + timing.pop_wait_us + 1);
    CHECK(timing.waiting_pushers == 0 && timing.waiting_poppers == 0);
}

static void test_rapid_barge_in() {
    constexpr uint64_t turns = 1000;
    queue_type queue;
    std::atomic<uint64_t> bumped{0};
    std::atomic<uint64_t> popped{0};

    std::thread producer([&] {
        for (uint64_t gen = 0; gen < turns; ++gen) {
            CHECK(queue.push(item(gen, 0)));
            CHECK(queue.push(item(gen, 1)));
            CHECK(queue.push(item(gen, 2, true)));
            auto stale = item(gen, 3);
            CHECK(!queue.push(std::move(stale)));
            CHECK(stale.payload && *stale.payload == 3);
            // Wait for the post-bump checks before any new push, including the final item.
            await([&] { return bumped.load() == gen + 1; });
        }
        // The last EOS must wait for the same post-bump depth check as every other generation.
        await([&] { return bumped.load() == turns; });
        CHECK(queue.push(item(turns, 4, true)));
    });

    std::thread consumer([&] {
        for (uint64_t gen = 0; gen < turns; ++gen) {
            const auto in_flight = queue.pop();
            CHECK(in_flight && in_flight->generation == gen && *in_flight->payload == 0);
            popped.store(gen + 1);
            await([&] { return bumped.load() > gen; });
            CHECK(in_flight->generation != queue.generation());
        }
        const auto final = queue.pop();
        CHECK(final && final->generation == turns && final->is_final && *final->payload == 4);
    });

    std::vector<clock_type::duration> latencies;
    latencies.reserve(turns);
    for (uint64_t gen = 0; gen < turns; ++gen) {
        // A held micro-chunk, two queued chunks (including EOS), a blocked push.
        await([&] {
            if (popped.load() != gen + 1) {
                return false;
            }
            const auto state = queue.telemetry();
            return state.depth == 2 && state.waiting_pushers == 1;
        });
        const auto start = clock_type::now();
        CHECK(queue.bump_generation() == gen + 1);
        const auto elapsed = clock_type::now() - start;
        latencies.push_back(elapsed);
        CHECK(queue.telemetry().depth == 0);
        CHECK(!queue.try_push(item(gen, 9)));
        bumped.store(gen + 1);
    }
    producer.join();
    consumer.join();

    std::sort(latencies.begin(), latencies.end());
    using microseconds = std::chrono::duration<double, std::micro>;
    const auto count = latencies.size();
    const auto p50 = (microseconds(latencies[(count - 1) / 2]) + microseconds(latencies[count / 2])) / 2;
    const auto p99 = latencies[(count * 99 + 99) / 100 - 1]; // Nearest rank, rounded up.
    const auto slowest = latencies.back();
    std::printf("1000 barge-ins, p50 %.3f us, p99 %.3f us, slowest %.3f us\n",
                p50.count(), microseconds(p99).count(), microseconds(slowest).count());
    // Allow occasional scheduler preemption while checking typical and tail latency.
    CHECK(p50 < 1ms);
    CHECK(p99 < 10ms);
    CHECK(slowest < 250ms);
}

static void test_mpsc_eos() {
    queue_type queue(2, 10);
    for (uint64_t gen = 10; gen < 26; ++gen) {
        std::thread first([&] {
            for (int i = 0; i < 16; ++i) {
                CHECK(queue.push(item(gen, i)));
            }
        });
        std::thread second([&] {
            for (int i = 16; i < 32; ++i) {
                CHECK(queue.push(item(gen, i)));
            }
        });
        std::thread consumer([&] {
            int expected[] = { 0, 16 };
            for (int i = 0; i < 32; ++i) {
                const auto next = queue.pop();
                CHECK(next && next->generation == gen && !next->is_final);
                const int value = *next->payload;
                CHECK(value >= 0 && value < 32);
                CHECK(value == expected[value / 16]++);
            }
            const auto eos = queue.pop();
            CHECK(eos && eos->generation == gen && eos->is_final && !eos->payload);
        });
        first.join();
        second.join();
        CHECK(queue.push({gen, true, nullptr}));
        consumer.join();
        CHECK(queue.bump_generation() == gen + 1);
    }
}

static void test_close_and_destruction() {
    {
        queue_type queue(1);
        CHECK(queue.push(item(0, 1, true)));
        auto blocked = [&] {
            auto pending = item(0, 2);
            CHECK(!queue.push(std::move(pending)));
            CHECK(pending.payload);
        };
        std::thread first(blocked);
        std::thread second(blocked);
        await([&] { return queue.telemetry().waiting_pushers == 2; });
        queue.close();
        queue.close();
        first.join();
        second.join();
        CHECK(!queue.try_push(item(0, 3)));
        const auto eos = queue.pop();
        CHECK(eos && eos->is_final && *eos->payload == 1);
        CHECK(!queue.pop());
    }
    {
        queue_type queue;
        std::thread consumer([&] { CHECK(!queue.pop()); });
        await([&] { return queue.telemetry().waiting_poppers == 1; });
        queue.close();
        consumer.join();
    }
    for (int i = 0; i < 64; ++i) {
        queue_type queue;
        std::atomic<int> accepted{0};
        std::thread producer([&] {
            while (queue.push(item(0, accepted.load()))) {
                ++accepted;
            }
        });
        int drained = 0;
        std::thread consumer([&] {
            while (auto next = queue.pop()) {
                CHECK(*next->payload == drained++);
            }
        });
        if (i % 2 == 0) {
            await([&] { return accepted.load() > 0; });
        }
        queue.close();
        producer.join();
        consumer.join();
        CHECK(drained == accepted.load());
    }

    struct payload {
        int & destroyed;
        ~payload() { ++destroyed; }
    };
    int destroyed = 0;
    {
        OmniStageQueue<payload> queue;
        CHECK(queue.push({0, false, std::unique_ptr<payload>(new payload{destroyed})}));
        CHECK(queue.push({0, false, std::unique_ptr<payload>(new payload{destroyed})}));
        queue.bump_generation();
        CHECK(destroyed == 0);
        CHECK(queue.push({1, true, std::unique_ptr<payload>(new payload{destroyed})}));
        CHECK(destroyed == 1);
        queue.close();
    }
    CHECK(destroyed == 3);
}

static void test_overlap() {
    queue_type queue;
    CHECK(queue.telemetry().overlap_ratio == 0.0);
    std::atomic<bool> consumer_active{false};
    std::atomic<bool> finish{false};
    double live_ratio;
    {
        auto producer = queue.measure_work(queue_type::Stage::producer);
        std::this_thread::sleep_for(10ms);
        CHECK(queue.telemetry().overlap_ratio == 0.0);
        std::thread consumer([&] {
            auto work = queue.measure_work(queue_type::Stage::consumer);
            consumer_active = true;
            await([&] { return finish.load(); });
        });
        await([&] { return consumer_active.load(); });
        std::this_thread::sleep_for(10ms);
        live_ratio = queue.telemetry().overlap_ratio;
        finish = true;
        consumer.join();
    }
    const auto final = queue.telemetry();
    CHECK(live_ratio > 0.1 && live_ratio < 0.9);
    CHECK(final.overlap_ratio > 0.1 && final.overlap_ratio < 0.9);
    CHECK(queue.telemetry().overlap_ratio == final.overlap_ratio);
    CHECK(final.wait_us == 0);
}

static void test_two_stage_mid_chunk_barge_in_zero_stale_bleed() {
    constexpr uint64_t turns = 200;
    queue_type tts_stage(2);
    queue_type t2w_stage(2);
    std::atomic<uint64_t> active_gen{0};
    std::atomic<uint64_t> delivered_chunk0{0};
    std::atomic<bool> stale_delivered{false};

    // Stage-1 -> Stage-2 bridge (mirrors TTS -> T2W forwarding).
    std::thread bridge([&] {
        while (auto item_in = tts_stage.pop()) {
            const uint64_t g = item_in->generation;
            if (g < active_gen.load(std::memory_order_acquire)) {
                continue;
            }
            // Forwarding drops automatically if generation was bumped mid-flight.
            t2w_stage.push({g, item_in->is_final, std::move(item_in->payload)});
        }
    });

    // Consumer (mirrors playback sink enforcing monotonic generation & clean turn recovery).
    std::atomic<uint64_t> last_playback_gen{0};
    std::atomic<bool> final_turn_complete{false};
    std::thread playback([&] {
        int expected_chunk_in_final = 0;
        while (auto pkt = t2w_stage.pop()) {
            const uint64_t cur = active_gen.load(std::memory_order_acquire);
            if (pkt->generation < last_playback_gen.load(std::memory_order_relaxed)) {
                stale_delivered.store(true, std::memory_order_release);
            }
            if (pkt->generation < cur) {
                continue;
            }
            last_playback_gen.store(pkt->generation, std::memory_order_relaxed);
            if (*pkt->payload == 0) {
                delivered_chunk0.store(pkt->generation + 1, std::memory_order_release);
            }
            if (pkt->generation == turns) {
                CHECK(*pkt->payload == expected_chunk_in_final++);
                if (pkt->is_final) {
                    CHECK(expected_chunk_in_final == 4);
                    final_turn_complete.store(true, std::memory_order_release);
                }
            }
        }
    });

    for (uint64_t gen = 0; gen < turns; ++gen) {
        // Feed chunk 0 and wait until playback receives chunk 0 of this turn.
        CHECK(tts_stage.push(item(gen, 0, false)));
        await([&] { return delivered_chunk0.load(std::memory_order_acquire) == gen + 1; });

        // Queue chunks 1..3 (including final marker) mid-turn, then interrupt immediately.
        tts_stage.try_push(item(gen, 1, false));
        tts_stage.try_push(item(gen, 2, false));
        tts_stage.try_push(item(gen, 3, true));

        active_gen.store(gen + 1, std::memory_order_release);
        CHECK(tts_stage.bump_generation() == gen + 1);
        CHECK(t2w_stage.bump_generation() == gen + 1);

        // Zero stale pushes accepted after generation bump.
        CHECK(!tts_stage.try_push(item(gen, 99, true)));
        CHECK(!t2w_stage.try_push(item(gen, 99, true)));
    }

    // Recovery turn (gen == turns): must deliver chunks 0, 1, 2, 3 (final) cleanly in order.
    for (int k = 0; k < 4; ++k) {
        CHECK(tts_stage.push(item(turns, k, k == 3)));
    }
    await([&] { return final_turn_complete.load(std::memory_order_acquire); });

    tts_stage.close();
    bridge.join();
    t2w_stage.close();
    playback.join();
    CHECK(!stale_delivered.load(std::memory_order_acquire));
}

int main() {
    test_backpressure_and_waits();
    test_rapid_barge_in();
    test_two_stage_mid_chunk_barge_in_zero_stale_bleed();
    test_mpsc_eos();
    test_close_and_destruction();
    test_overlap();
}
