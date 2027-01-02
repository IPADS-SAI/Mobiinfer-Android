#include "jni_concurrency.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#define REQUIRE(cond)                                                                        \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "FAIL: %s:%d: %s\n", __FILE__, __LINE__, #cond);            \
            std::abort();                                                                    \
        }                                                                                    \
    } while (0)

namespace {

// ============================================================================
// Part 1: SharedHandleSlot tests (leased concurrent access, synchronous
//         drained teardown, transaction boundaries, out-of-lock destruction,
//         Omni exclusive borrow + bounded-wait deferred teardown FSM, and
//         adversarial unload/shutdown/reload interleavings)
// ============================================================================

struct TrackedRuntime {
    static std::atomic<int> live_count;
    static std::atomic<int> constructed_count;
    static std::atomic<int> destroyed_count;

    uint64_t              generation = 0;
    std::vector<uint64_t> payload;
    std::atomic<bool>     destroyed{false};

    explicit TrackedRuntime(uint64_t gen, size_t words = 32)
        : generation(gen), payload(words) {
        for (size_t i = 0; i < words; ++i) {
            payload[i] = (gen << 16) ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL);
        }
        live_count.fetch_add(1, std::memory_order_relaxed);
        constructed_count.fetch_add(1, std::memory_order_relaxed);
    }

    ~TrackedRuntime() {
        destroyed.store(true, std::memory_order_release);
        live_count.fetch_sub(1, std::memory_order_relaxed);
        destroyed_count.fetch_add(1, std::memory_order_relaxed);
    }

    bool verify() const {
        if (destroyed.load(std::memory_order_acquire)) {
            return false;
        }
        for (size_t i = 0; i < payload.size(); ++i) {
            const uint64_t expected =
                (generation << 16) ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ULL);
            if (payload[i] != expected) {
                return false;
            }
        }
        return true;
    }
};

std::atomic<int> TrackedRuntime::live_count{0};
std::atomic<int> TrackedRuntime::constructed_count{0};
std::atomic<int> TrackedRuntime::destroyed_count{0};

struct ReentrantDestructorRuntime {
    jni_guard::SharedHandleSlot<ReentrantDestructorRuntime> * slot = nullptr;
    int id = 0;
    bool * observed_null_or_different = nullptr;
    int * destructor_runs = nullptr;

    ~ReentrantDestructorRuntime() {
        if (destructor_runs) {
            ++(*destructor_runs);
        }
        if (slot && observed_null_or_different) {
            // Re-entering the slot from ~T() would deadlock immediately if the
            // slot mutex were held during destruction.
            const bool has = slot->has_value();
            auto cur = slot->acquire();
            *observed_null_or_different = (!has && !cur) || (cur && cur->id != id);
        }
    }
};

static void test_shared_handle_slot_lifecycle_and_transactions() {
    TrackedRuntime::live_count.store(0);
    TrackedRuntime::constructed_count.store(0);
    TrackedRuntime::destroyed_count.store(0);

    jni_guard::SharedHandleSlot<TrackedRuntime> slot;
    REQUIRE(!slot.has_value());
    REQUIRE(!slot.is_borrowed());
    REQUIRE(!slot.acquire());
    REQUIRE(!slot.reset_and_drain());

    // Publish first instance, inspect via move-only Lease, then drain cleanly.
    slot.store(std::make_unique<TrackedRuntime>(1));
    REQUIRE(slot.has_value());
    REQUIRE(TrackedRuntime::live_count.load() == 1);

    {
        auto lease = slot.acquire();
        REQUIRE(static_cast<bool>(lease));
        REQUIRE(lease->generation == 1);
        REQUIRE(lease->verify());

        // Move construction and move assignment transfer lease ownership cleanly.
        auto moved = std::move(lease);
        REQUIRE(!lease);
        REQUIRE(static_cast<bool>(moved));
        REQUIRE(moved->generation == 1);
        moved.reset();
        REQUIRE(!moved);
    }

    REQUIRE(slot.reset_and_drain());
    REQUIRE(!slot.has_value());
    REQUIRE(!slot.acquire());
    REQUIRE(TrackedRuntime::live_count.load() == 0);
    REQUIRE(TrackedRuntime::destroyed_count.load() == 1);

    // Second reset_and_drain is a clean no-op.
    REQUIRE(!slot.reset_and_drain());

    // Transaction boundary: failed initialization before store() does not
    // publish half-initialized state or clobber an existing live instance.
    slot.store(std::make_unique<TrackedRuntime>(2));
    bool init_failed = false;
    try {
        auto candidate = std::make_unique<TrackedRuntime>(3);
        (void) candidate;
        throw std::runtime_error("simulated runtime init failure");
    } catch (const std::runtime_error &) {
        init_failed = true;
    }
    REQUIRE(init_failed);
    {
        auto still_live = slot.acquire();
        REQUIRE(static_cast<bool>(still_live));
        REQUIRE(still_live->generation == 2);
        REQUIRE(still_live->verify());
    }
    REQUIRE(TrackedRuntime::live_count.load() == 1);

    // Replacing via store() destroys the previous instance synchronously and
    // publishes the new instance.
    slot.store(std::make_unique<TrackedRuntime>(4));
    REQUIRE(TrackedRuntime::live_count.load() == 1);
    {
        auto new_caller = slot.acquire();
        REQUIRE(new_caller && new_caller->generation == 4 && new_caller->verify());
    }
    slot.store(nullptr);
    REQUIRE(!slot.has_value());
    REQUIRE(TrackedRuntime::live_count.load() == 0);
    REQUIRE(TrackedRuntime::constructed_count.load() == TrackedRuntime::destroyed_count.load());

    // Prove out-of-lock destruction: re-entering slot.has_value() / acquire()
    // from inside ~T() during both store(replacement) and reset_and_drain()
    // must not deadlock and must never observe the dying instance.
    jni_guard::SharedHandleSlot<ReentrantDestructorRuntime> reentrant_slot;
    bool obs1 = false;
    bool obs2 = false;
    int dtor_runs = 0;

    auto r1 = std::make_unique<ReentrantDestructorRuntime>();
    r1->slot = &reentrant_slot;
    r1->id = 10;
    r1->observed_null_or_different = &obs1;
    r1->destructor_runs = &dtor_runs;
    reentrant_slot.store(std::move(r1));

    auto r2 = std::make_unique<ReentrantDestructorRuntime>();
    r2->slot = &reentrant_slot;
    r2->id = 20;
    r2->observed_null_or_different = &obs2;
    r2->destructor_runs = &dtor_runs;
    reentrant_slot.store(std::move(r2));
    REQUIRE(dtor_runs == 1);
    REQUIRE(obs1);

    REQUIRE(reentrant_slot.reset_and_drain());
    REQUIRE(dtor_runs == 2);
    REQUIRE(obs2);
}

// Adversarial teardown boundary tests:
// - 2A: Reader (simulated UI thread) holds a Lease while unload thread calls
//   reset_and_drain() followed by backend_free(). Must guarantee:
//     (1) new readers arriving during drain see empty immediately without blocking,
//     (2) ~T() runs strictly on the unload thread (never hijacked onto UI thread),
//     (3) ~T() completes strictly BEFORE backend_free().
// - 2B: Reload (unload -> construct model #2) while reader holds Lease on model #1.
//   Must guarantee zero dual-HTP overlap and zero stale env/pressure clobber.
// - 2C: Concurrent second reset_and_drain() / shutdown() racing an in-progress ~T()
//   must block in wait_until_drained() until ~T() finishes before backend_free().
static void test_shared_handle_slot_drained_teardown_invariants() {
    // --- 2A: unload() + shutdown() while UI thread holds an active lease ---
    {
        struct BackendGuardRuntime {
            std::atomic<bool> * backend_freed;
            std::atomic<bool> * dtor_after_backend_free;
            std::atomic<bool> * dtor_on_ui_thread;
            std::thread::id     ui_tid;
            std::atomic<bool> * dtor_done;

            BackendGuardRuntime(
                std::atomic<bool> * bf,
                std::atomic<bool> * dabf,
                std::atomic<bool> * dout,
                std::thread::id     tid,
                std::atomic<bool> * dd)
                : backend_freed(bf),
                  dtor_after_backend_free(dabf),
                  dtor_on_ui_thread(dout),
                  ui_tid(tid),
                  dtor_done(dd) {}

            BackendGuardRuntime(const BackendGuardRuntime &) = delete;
            BackendGuardRuntime & operator=(const BackendGuardRuntime &) = delete;

            ~BackendGuardRuntime() {
                if (std::this_thread::get_id() == ui_tid) {
                    dtor_on_ui_thread->store(true, std::memory_order_release);
                }
                if (backend_freed->load(std::memory_order_acquire)) {
                    dtor_after_backend_free->store(true, std::memory_order_release);
                }
                dtor_done->store(true, std::memory_order_release);
            }
        };

        jni_guard::SharedHandleSlot<BackendGuardRuntime> slot;
        std::atomic<bool> backend_freed{false};
        std::atomic<bool> dtor_after_backend_free{false};
        std::atomic<bool> dtor_on_ui_thread{false};
        std::atomic<bool> dtor_done{false};

        std::atomic<bool> ui_acquired{false};
        std::atomic<bool> unload_detached_slot{false};
        std::atomic<bool> probe_saw_empty_nonblocking{false};
        std::atomic<bool> release_ui_lease{false};

        std::thread::id ui_tid;
        std::atomic<bool> ui_tid_ready{false};

        std::thread ui_thread([&]() {
            ui_tid = std::this_thread::get_id();
            ui_tid_ready.store(true, std::memory_order_release);
            while (!slot.has_value()) {
                std::this_thread::yield();
            }
            auto lease = slot.acquire();
            REQUIRE(static_cast<bool>(lease));
            ui_acquired.store(true, std::memory_order_release);
            while (!release_ui_lease.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            // Drop lease on UI thread: must NOT execute ~BackendGuardRuntime() here.
            lease.reset();
        });

        while (!ui_tid_ready.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        slot.store(std::make_unique<BackendGuardRuntime>(
            &backend_freed, &dtor_after_backend_free, &dtor_on_ui_thread, ui_tid, &dtor_done));

        while (!ui_acquired.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }

        std::thread unload_thread([&]() {
            REQUIRE(slot.reset_and_drain());
            // Immediately emulate llama_backend_free() right after unload().
            REQUIRE(dtor_done.load(std::memory_order_acquire));
            backend_freed.store(true, std::memory_order_release);
        });

        // Wait until unload_thread has detached the slot; verify new readers
        // see empty immediately without blocking while ui_thread still holds lease.
        while (slot.has_value()) {
            std::this_thread::yield();
        }
        unload_detached_slot.store(true, std::memory_order_release);
        {
            auto probe = slot.acquire();
            REQUIRE(!probe);
            probe_saw_empty_nonblocking.store(true, std::memory_order_release);
        }
        // Destructor must NOT have run yet while UI thread still holds its lease.
        REQUIRE(!dtor_done.load(std::memory_order_acquire));
        REQUIRE(!backend_freed.load(std::memory_order_acquire));

        release_ui_lease.store(true, std::memory_order_release);
        ui_thread.join();
        unload_thread.join();

        REQUIRE(unload_detached_slot.load());
        REQUIRE(probe_saw_empty_nonblocking.load());
        REQUIRE(dtor_done.load());
        REQUIRE(backend_freed.load());
        REQUIRE(!dtor_after_backend_free.load());
        REQUIRE(!dtor_on_ui_thread.load());
    }

    // --- 2B: Model reload while telemetry thread holds lease on model #1 ---
    {
        struct GlobalState {
            std::atomic<int>  active_htp{0};
            std::atomic<bool> dual_htp_overlap{false};
            std::atomic<int>  env_owner{0};
            std::atomic<bool> stale_dtor_clobbered_env{false};
            std::atomic<int>  pressure_enabled{0};
        };

        struct ModelRuntimeSim {
            GlobalState * g;
            int           id;

            ModelRuntimeSim(GlobalState * gs, int model_id) : g(gs), id(model_id) {
                const int now = g->active_htp.fetch_add(1, std::memory_order_acq_rel) + 1;
                if (now > 1) {
                    g->dual_htp_overlap.store(true, std::memory_order_release);
                }
                g->env_owner.store(id, std::memory_order_release);
                g->pressure_enabled.store(1, std::memory_order_release);
            }

            ~ModelRuntimeSim() {
                if (g->env_owner.load(std::memory_order_acquire) != id) {
                    g->stale_dtor_clobbered_env.store(true, std::memory_order_release);
                }
                g->env_owner.store(0, std::memory_order_release);
                g->pressure_enabled.store(0, std::memory_order_release);
                g->active_htp.fetch_sub(1, std::memory_order_acq_rel);
            }
        };

        GlobalState gs;
        jni_guard::SharedHandleSlot<ModelRuntimeSim> slot;
        slot.store(std::make_unique<ModelRuntimeSim>(&gs, 1));

        std::atomic<bool> reader_holding{false};
        std::thread telemetry_reader([&]() {
            auto lease = slot.acquire();
            REQUIRE(lease && lease->id == 1);
            reader_holding.store(true, std::memory_order_release);
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            REQUIRE(lease->id == 1);
        });

        while (!reader_holding.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }

        // Exact llama_jni.cpp::load() sequence: unload_native_state() -> wait_until_drained()
        // -> construct model #2 -> store().
        REQUIRE(slot.reset_and_drain());
        slot.wait_until_drained();
        auto model2 = std::make_unique<ModelRuntimeSim>(&gs, 2);
        slot.store(std::move(model2));

        telemetry_reader.join();

        REQUIRE(!gs.dual_htp_overlap.load());
        REQUIRE(!gs.stale_dtor_clobbered_env.load());
        REQUIRE(gs.env_owner.load() == 2);
        REQUIRE(gs.pressure_enabled.load() == 1);

        REQUIRE(slot.reset_and_drain());
        REQUIRE(gs.active_htp.load() == 0);
        REQUIRE(gs.env_owner.load() == 0);
    }

    // --- 2C: Concurrent shutdown() racing an in-flight slow ~T() in unload() ---
    {
        struct SlowDestructorRuntime {
            std::atomic<bool> * dtor_entered;
            std::atomic<bool> * dtor_finished;
            std::atomic<bool> * backend_freed;
            std::atomic<bool> * dtor_after_backend_free;

            SlowDestructorRuntime(
                std::atomic<bool> * de,
                std::atomic<bool> * df,
                std::atomic<bool> * bf,
                std::atomic<bool> * dabf)
                : dtor_entered(de),
                  dtor_finished(df),
                  backend_freed(bf),
                  dtor_after_backend_free(dabf) {}

            SlowDestructorRuntime(const SlowDestructorRuntime &) = delete;
            SlowDestructorRuntime & operator=(const SlowDestructorRuntime &) = delete;

            ~SlowDestructorRuntime() {
                dtor_entered->store(true, std::memory_order_release);
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
                if (backend_freed->load(std::memory_order_acquire)) {
                    dtor_after_backend_free->store(true, std::memory_order_release);
                }
                dtor_finished->store(true, std::memory_order_release);
            }
        };

        jni_guard::SharedHandleSlot<SlowDestructorRuntime> slot;
        std::atomic<bool> dtor_entered{false};
        std::atomic<bool> dtor_finished{false};
        std::atomic<bool> backend_freed{false};
        std::atomic<bool> dtor_after_backend_free{false};

        slot.store(std::make_unique<SlowDestructorRuntime>(
            &dtor_entered, &dtor_finished, &backend_freed, &dtor_after_backend_free));

        std::thread t_unload([&]() {
            REQUIRE(slot.reset_and_drain());
        });

        while (!dtor_entered.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }

        // Emulate shutdown() arriving while t_unload is mid-~T(): slot is already
        // empty, so reset_and_drain() returns false ONLY AFTER t_unload finishes ~T().
        std::thread t_shutdown([&]() {
            const bool detached = slot.reset_and_drain();
            REQUIRE(!detached);
            REQUIRE(dtor_finished.load(std::memory_order_acquire));
            backend_freed.store(true, std::memory_order_release);
        });

        t_unload.join();
        t_shutdown.join();

        REQUIRE(dtor_finished.load());
        REQUIRE(backend_freed.load());
        REQUIRE(!dtor_after_backend_free.load());
    }
}

// ============================================================================
// Part 1B: Omni exclusive borrow + bounded-wait deferred unload state machine
// ============================================================================

static void test_omni_borrow_and_deferred_unload_fsm() {
    using Slot = jni_guard::SharedHandleSlot<TrackedRuntime>;
    using UnloadResult = Slot::UnloadResult;

    TrackedRuntime::live_count.store(0);
    TrackedRuntime::constructed_count.store(0);
    TrackedRuntime::destroyed_count.store(0);

    // 1. Basic borrow/release lifecycle (including empty-slot rejection,
    //    double-borrow rejection, lock-free callbacks, and idempotent release).
    {
        Slot slot;
        REQUIRE(!slot.try_borrow([](TrackedRuntime &) { REQUIRE(false); return true; }));
        REQUIRE(!slot.is_borrowed());

        slot.store(std::make_unique<TrackedRuntime>(10));
        bool acquire_saw_slot = false;
        const bool borrowed = slot.try_borrow([&](TrackedRuntime & rt) {
            REQUIRE(rt.verify());
            // Re-entering slot.has_value() proves on_acquire runs outside slot mutex.
            acquire_saw_slot = slot.has_value() && slot.is_borrowed();
            return true;
        });
        REQUIRE(borrowed);
        REQUIRE(acquire_saw_slot);
        REQUIRE(slot.is_borrowed());

        // Second borrow while already borrowed is rejected without invoking callback.
        REQUIRE(!slot.try_borrow([](TrackedRuntime &) { REQUIRE(false); return true; }));

        // Regular reader leases still work cleanly while Omni holds the borrow.
        {
            auto reader = slot.acquire();
            REQUIRE(reader && reader->generation == 10 && reader->verify());
        }

        int release_calls = 0;
        int deferred_cleanups = 0;
        const bool was_deferred = slot.release_borrow(
            [&](TrackedRuntime & rt) {
                REQUIRE(rt.verify());
                // Re-entering slot.has_value() proves on_release runs outside slot mutex.
                REQUIRE(slot.has_value() && slot.is_borrowed());
                ++release_calls;
            },
            [&]() { ++deferred_cleanups; });
        REQUIRE(!was_deferred);
        REQUIRE(release_calls == 1);
        REQUIRE(deferred_cleanups == 0);
        REQUIRE(!slot.is_borrowed());
        REQUIRE(slot.has_value());
        REQUIRE(TrackedRuntime::live_count.load() == 1);

        // Idempotent second release is a no-op.
        REQUIRE(!slot.release_borrow(
            [&](TrackedRuntime &) { REQUIRE(false); },
            [&]() { REQUIRE(false); }));

        REQUIRE(slot.reset_and_drain_or_defer(std::chrono::milliseconds(50)) == UnloadResult::kUnloaded);
        REQUIRE(TrackedRuntime::live_count.load() == 0);
    }

    // 2. Borrow released WITHIN unload timeout -> normal synchronous kUnloaded.
    {
        Slot slot;
        slot.store(std::make_unique<TrackedRuntime>(20));
        REQUIRE(slot.try_borrow([](TrackedRuntime & rt) { return rt.verify(); }));

        std::atomic<int> on_release_calls{0};
        std::atomic<int> deferred_cleanups{0};
        std::thread omni_releaser([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            const bool deferred = slot.release_borrow(
                [&](TrackedRuntime & rt) {
                    REQUIRE(rt.verify());
                    on_release_calls.fetch_add(1, std::memory_order_relaxed);
                },
                [&]() { deferred_cleanups.fetch_add(1, std::memory_order_relaxed); });
            REQUIRE(!deferred);
        });

        const auto res = slot.reset_and_drain_or_defer(std::chrono::milliseconds(500));
        omni_releaser.join();

        REQUIRE(res == UnloadResult::kUnloaded);
        REQUIRE(on_release_calls.load() == 1);
        REQUIRE(deferred_cleanups.load() == 0);
        REQUIRE(!slot.is_borrowed());
        REQUIRE(!slot.has_value());
        REQUIRE(TrackedRuntime::live_count.load() == 0);
    }

    // 3. Borrow held PAST timeout -> kDeferred, concurrent regular Lease held
    //    across release_borrow(), is_borrowed() stays true throughout ~T() and
    //    on_deferred_cleanup() so shutdown()/load() cannot race teardown.
    {
        struct DeferredCheckRuntime {
            jni_guard::SharedHandleSlot<DeferredCheckRuntime> * slot;
            std::atomic<bool> * dtor_saw_borrowed_true;
            std::atomic<bool> * dtor_on_reader_thread;
            std::atomic<bool> * dtor_done;
            std::thread::id     reader_tid;

            DeferredCheckRuntime(
                jni_guard::SharedHandleSlot<DeferredCheckRuntime> * s,
                std::atomic<bool> * sb,
                std::atomic<bool> * dr,
                std::atomic<bool> * dd,
                std::thread::id     rtid)
                : slot(s),
                  dtor_saw_borrowed_true(sb),
                  dtor_on_reader_thread(dr),
                  dtor_done(dd),
                  reader_tid(rtid) {}

            DeferredCheckRuntime(const DeferredCheckRuntime &) = delete;
            DeferredCheckRuntime & operator=(const DeferredCheckRuntime &) = delete;

            ~DeferredCheckRuntime() {
                // Re-entering has_value()/is_borrowed() verifies ~T() runs outside mutex
                // while keeping is_borrowed()==true so shutdown()/load() cannot race it.
                dtor_saw_borrowed_true->store(
                    slot->is_borrowed() && !slot->has_value(),
                    std::memory_order_release);
                if (std::this_thread::get_id() == reader_tid) {
                    dtor_on_reader_thread->store(true, std::memory_order_release);
                }
                dtor_done->store(true, std::memory_order_release);
            }
        };

        jni_guard::SharedHandleSlot<DeferredCheckRuntime> slot;
        std::atomic<bool> dtor_saw_borrowed_true{false};
        std::atomic<bool> dtor_on_reader_thread{false};
        std::atomic<bool> dtor_done{false};
        std::atomic<bool> reader_holding{false};
        std::atomic<bool> release_reader{false};
        std::atomic<bool> reader_tid_ready{false};
        std::thread::id reader_tid;

        std::thread reader_thread([&]() {
            reader_tid = std::this_thread::get_id();
            reader_tid_ready.store(true, std::memory_order_release);
            while (!slot.has_value()) {
                std::this_thread::yield();
            }
            auto lease = slot.acquire();
            REQUIRE(static_cast<bool>(lease));
            reader_holding.store(true, std::memory_order_release);
            while (!release_reader.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            // Must still be alive right until we release our lease.
            REQUIRE(!dtor_done.load(std::memory_order_acquire));
            lease.reset();
        });

        while (!reader_tid_ready.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        slot.store(std::make_unique<DeferredCheckRuntime>(
            &slot, &dtor_saw_borrowed_true, &dtor_on_reader_thread, &dtor_done, reader_tid));
        while (!reader_holding.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }

        REQUIRE(slot.try_borrow([](DeferredCheckRuntime &) { return true; }));

        // Unload times out after 15ms and arms deferred teardown.
        const auto unload_res = slot.reset_and_drain_or_defer(std::chrono::milliseconds(15));
        REQUIRE(unload_res == jni_guard::SharedHandleSlot<DeferredCheckRuntime>::UnloadResult::kDeferred);
        REQUIRE(slot.is_borrowed());
        REQUIRE(!dtor_done.load(std::memory_order_acquire));

        // New borrows and new regular leases must be refused while deferred unload is armed.
        REQUIRE(!slot.try_borrow([](DeferredCheckRuntime &) { REQUIRE(false); return true; }));
        REQUIRE(!slot.acquire());

        // Start Omni release while reader_thread STILL holds its regular lease.
        std::atomic<bool> cleanup_saw_borrowed_true{false};
        std::atomic<int>  cleanup_count{0};
        std::thread omni_release_thread([&]() {
            const bool was_deferred = slot.release_borrow(
                [](DeferredCheckRuntime &) {
                    // Must NOT call releaseBorrowedLlm() on deferred teardown path.
                    REQUIRE(false);
                },
                [&]() {
                    // Cleanup also runs while is_borrowed() is still true and ~T() is done.
                    REQUIRE(dtor_done.load(std::memory_order_acquire));
                    cleanup_saw_borrowed_true.store(slot.is_borrowed(), std::memory_order_release);
                    cleanup_count.fetch_add(1, std::memory_order_relaxed);
                });
            REQUIRE(was_deferred);
        });

        // Wait until release_borrow() detaches the slot and blocks waiting for reader_thread.
        while (slot.has_value()) {
            std::this_thread::yield();
        }
        REQUIRE(slot.is_borrowed());
        REQUIRE(!dtor_done.load(std::memory_order_acquire));

        release_reader.store(true, std::memory_order_release);
        reader_thread.join();
        omni_release_thread.join();

        REQUIRE(dtor_done.load());
        REQUIRE(dtor_saw_borrowed_true.load());
        REQUIRE(!dtor_on_reader_thread.load());
        REQUIRE(cleanup_saw_borrowed_true.load());
        REQUIRE(cleanup_count.load() == 1);
        REQUIRE(!slot.is_borrowed());
        REQUIRE(!slot.has_value());
    }

    // 4. Unload times out while try_borrow() on_acquire is running and then fails
    //    (or throws) -> try_borrow() must still execute deferred teardown with zero leak.
    {
        Slot slot;
        slot.store(std::make_unique<TrackedRuntime>(40));
        std::atomic<bool> in_acquire{false};
        std::atomic<bool> finish_acquire{false};
        std::atomic<int>  deferred_cleanups{0};

        std::thread t_borrow([&]() {
            const bool ok = slot.try_borrow(
                [&](TrackedRuntime & rt) -> bool {
                    REQUIRE(rt.verify());
                    in_acquire.store(true, std::memory_order_release);
                    while (!finish_acquire.load(std::memory_order_acquire)) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                    throw std::runtime_error("simulated acquireBorrowedLlm failure");
                },
                [&]() { deferred_cleanups.fetch_add(1, std::memory_order_relaxed); });
            REQUIRE(!ok);
        });

        while (!in_acquire.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        const auto res = slot.reset_and_drain_or_defer(std::chrono::milliseconds(10));
        REQUIRE(res == UnloadResult::kDeferred);
        finish_acquire.store(true, std::memory_order_release);
        t_borrow.join();

        REQUIRE(deferred_cleanups.load() == 1);
        REQUIRE(!slot.is_borrowed());
        REQUIRE(!slot.has_value());
        REQUIRE(TrackedRuntime::live_count.load() == 0);
    }

    // 5. Unload times out while release_borrow() on_release is running (kReleasing ->
    //    kDeferredUnload) -> release_borrow() must execute deferred teardown cleanly.
    {
        Slot slot;
        slot.store(std::make_unique<TrackedRuntime>(50));
        REQUIRE(slot.try_borrow([](TrackedRuntime & rt) { return rt.verify(); }));

        std::atomic<bool> in_release{false};
        std::atomic<bool> finish_release{false};
        std::atomic<int>  deferred_cleanups{0};

        std::thread t_release([&]() {
            const bool was_deferred = slot.release_borrow(
                [&](TrackedRuntime & rt) {
                    REQUIRE(rt.verify());
                    in_release.store(true, std::memory_order_release);
                    while (!finish_release.load(std::memory_order_acquire)) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                },
                [&]() { deferred_cleanups.fetch_add(1, std::memory_order_relaxed); });
            REQUIRE(was_deferred);
        });

        while (!in_release.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        const auto res = slot.reset_and_drain_or_defer(std::chrono::milliseconds(10));
        REQUIRE(res == UnloadResult::kDeferred);
        // A stray concurrent release_borrow() during kReleasing with deferred
        // unload armed must be rejected without racing the active releaser.
        REQUIRE(!slot.release_borrow(
            [](TrackedRuntime &) { REQUIRE(false); },
            []() { REQUIRE(false); }));
        finish_release.store(true, std::memory_order_release);
        t_release.join();

        REQUIRE(deferred_cleanups.load() == 1);
        REQUIRE(!slot.is_borrowed());
        REQUIRE(!slot.has_value());
        REQUIRE(TrackedRuntime::live_count.load() == 0);
    }

    // 6. Unload times out while try_borrow() on_acquire is running AND on_acquire
    //    succeeds: a stray release_borrow() mid-acquire must be rejected, and the
    //    subsequent real release_borrow() must execute deferred teardown cleanly.
    {
        Slot slot;
        slot.store(std::make_unique<TrackedRuntime>(60));
        std::atomic<bool> in_acquire{false};
        std::atomic<bool> finish_acquire{false};
        std::atomic<int>  deferred_cleanups{0};

        std::thread t_borrow([&]() {
            const bool ok = slot.try_borrow(
                [&](TrackedRuntime & rt) -> bool {
                    REQUIRE(rt.verify());
                    in_acquire.store(true, std::memory_order_release);
                    while (!finish_acquire.load(std::memory_order_acquire)) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                    return true;
                },
                [&]() { deferred_cleanups.fetch_add(1, std::memory_order_relaxed); });
            REQUIRE(ok);
        });

        while (!in_acquire.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        REQUIRE(slot.reset_and_drain_or_defer(std::chrono::milliseconds(10)) == UnloadResult::kDeferred);
        // Stray release_borrow() while kAcquiring + deferred_unload_ must NOT steal teardown.
        REQUIRE(!slot.release_borrow(
            [](TrackedRuntime &) { REQUIRE(false); },
            []() { REQUIRE(false); }));
        finish_acquire.store(true, std::memory_order_release);
        t_borrow.join();

        REQUIRE(slot.is_borrowed());
        REQUIRE(!slot.acquire());
        REQUIRE(deferred_cleanups.load() == 0);
        REQUIRE(TrackedRuntime::live_count.load() == 1);

        const bool was_deferred = slot.release_borrow(
            [](TrackedRuntime &) { REQUIRE(false); },
            [&]() { deferred_cleanups.fetch_add(1, std::memory_order_relaxed); });
        REQUIRE(was_deferred);
        REQUIRE(deferred_cleanups.load() == 1);
        REQUIRE(!slot.is_borrowed());
        REQUIRE(!slot.has_value());
        REQUIRE(TrackedRuntime::live_count.load() == 0);
    }

    // 7. Synchronous reset_and_drain_or_defer(..., on_teardown_cleanup) must
    //    complete `on_teardown_cleanup()` strictly BEFORE waking concurrent
    //    `wait_until_drained()` / `store()` loaders so post-teardown cleanup of
    //    non-atomic loader globals (g_moe / g_experts_path) has a happens-before
    //    edge and never races or clobbers the newly loaded model state.
    {
        Slot slot;
        bool shared_is_moe = false;
        std::string shared_experts_path;

        for (int iter = 0; iter < 50; ++iter) {
            shared_is_moe = true;
            shared_experts_path = "/old/experts_" + std::to_string(iter);
            slot.store(std::make_unique<TrackedRuntime>(700 + static_cast<uint64_t>(iter)));

            auto reader_lease = slot.acquire();
            REQUIRE(reader_lease);

            std::atomic<bool> unloader_started{false};
            std::atomic<bool> loader_waiting{false};
            std::atomic<bool> cleanup_saw_empty_slot{false};

            std::thread t_unload([&]() {
                unloader_started.store(true, std::memory_order_release);
                const auto res = slot.reset_and_drain_or_defer(
                    std::chrono::milliseconds(500),
                    [&]() {
                        // Re-entering has_value()/acquire() proves cleanup runs
                        // strictly outside the slot mutex.
                        cleanup_saw_empty_slot.store(
                            !slot.has_value() && !slot.acquire(),
                            std::memory_order_release);
                        // Deliberately slow cleanup window to expose any premature wakeup.
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                        shared_is_moe = false;
                        shared_experts_path.clear();
                    });
                REQUIRE(res == UnloadResult::kUnloaded);
            });

            while (!unloader_started.load(std::memory_order_acquire) || slot.has_value()) {
                std::this_thread::yield();
            }

            const std::string expected_path = "/new/experts/model_" + std::to_string(iter);
            std::thread t_load([&]() {
                loader_waiting.store(true, std::memory_order_release);
                slot.wait_until_drained();
                // Must strictly happen-after on_teardown_cleanup().
                REQUIRE(!shared_is_moe);
                REQUIRE(shared_experts_path.empty());
                shared_is_moe = true;
                shared_experts_path = expected_path;
            });

            while (!loader_waiting.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            reader_lease.reset();

            t_load.join();
            t_unload.join();

            REQUIRE(cleanup_saw_empty_slot.load());
            REQUIRE(shared_is_moe);
            REQUIRE(shared_experts_path == expected_path);
            REQUIRE(TrackedRuntime::live_count.load() == 0);
        }
    }

    // 8. Throwing on_teardown_cleanup() in both reset_and_drain_or_defer() and
    //    reset_and_drain() must be contained (noexcept) and still decrement
    //    active_drains_ and wake wait_until_drained() / store() without hanging.
    {
        Slot slot;
        // 8a: std::runtime_error in reset_and_drain_or_defer cleanup.
        slot.store(std::make_unique<TrackedRuntime>(800));
        auto lease1 = slot.acquire();
        std::atomic<bool> cleanup1_ran{false};
        std::thread t_u1([&]() {
            const auto res = slot.reset_and_drain_or_defer(
                std::chrono::milliseconds(500),
                [&]() {
                    cleanup1_ran.store(true, std::memory_order_release);
                    throw std::runtime_error("simulated cleanup failure");
                });
            REQUIRE(res == UnloadResult::kUnloaded);
        });
        while (slot.has_value()) {
            std::this_thread::yield();
        }
        std::thread t_w1([&]() {
            slot.wait_until_drained();
            REQUIRE(cleanup1_ran.load(std::memory_order_acquire));
        });
        lease1.reset();
        t_u1.join();
        t_w1.join();
        REQUIRE(TrackedRuntime::live_count.load() == 0);

        // 8b: unknown non-std exception in reset_and_drain cleanup + concurrent store().
        slot.store(std::make_unique<TrackedRuntime>(801));
        auto lease2 = slot.acquire();
        std::atomic<bool> cleanup2_ran{false};
        std::thread t_u2([&]() {
            const bool detached = slot.reset_and_drain([&]() {
                cleanup2_ran.store(true, std::memory_order_release);
                throw 0xdeadbeef;
            });
            REQUIRE(detached);
        });
        while (slot.has_value()) {
            std::this_thread::yield();
        }
        std::thread t_s2([&]() {
            slot.store(std::make_unique<TrackedRuntime>(802));
            REQUIRE(cleanup2_ran.load(std::memory_order_acquire));
        });
        lease2.reset();
        t_u2.join();
        t_s2.join();

        {
            auto l = slot.acquire();
            REQUIRE(l && l->generation == 802 && l->verify());
        }
        REQUIRE(slot.reset_and_drain());
        REQUIRE(TrackedRuntime::live_count.load() == 0);
    }
}

// High-concurrency TSan stress combining regular JNI readers, Omni exclusive
// borrow/release workers, bounded-wait unload/defer, and guarded reload/shutdown.
static void test_omni_borrow_concurrent_stress() {
    using Slot = jni_guard::SharedHandleSlot<TrackedRuntime>;
    using UnloadResult = Slot::UnloadResult;

    TrackedRuntime::live_count.store(0);
    TrackedRuntime::constructed_count.store(0);
    TrackedRuntime::destroyed_count.store(0);

    Slot slot;
    slot.store(std::make_unique<TrackedRuntime>(1));

    std::atomic<bool>     stop{false};
    std::atomic<uint64_t> next_gen{2};
    std::atomic<uint64_t> reader_hits{0};
    std::atomic<uint64_t> borrow_ok{0};
    std::atomic<uint64_t> normal_releases{0};
    std::atomic<uint64_t> deferred_teardowns{0};
    std::atomic<uint64_t> reload_skips_borrowed{0};

    // 4 regular JNI reader threads hammering acquire() continuously.
    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t) {
        readers.emplace_back([&]() {
            while (!stop.load(std::memory_order_acquire)) {
                auto lease = slot.acquire();
                if (lease) {
                    REQUIRE(lease->verify());
                    reader_hits.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }

    // 2 Omni borrow/release worker threads competing for exclusive borrows.
    std::vector<std::thread> omni_workers;
    for (int o = 0; o < 2; ++o) {
        omni_workers.emplace_back([&, o]() {
            for (int iter = 0; iter < 80; ++iter) {
                TrackedRuntime * borrowed_ptr = nullptr;
                const bool acquired = slot.try_borrow(
                    [&](TrackedRuntime & rt) -> bool {
                        REQUIRE(rt.verify());
                        borrowed_ptr = &rt;
                        return true;
                    },
                    []() {});
                if (!acquired) {
                    std::this_thread::yield();
                    continue;
                }
                borrow_ok.fetch_add(1, std::memory_order_relaxed);
                // Hold the raw borrowed pointer across brief work: must NEVER be destroyed!
                if ((iter + o) % 3 == 0) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(3));
                }
                REQUIRE(borrowed_ptr->verify());
                const bool was_deferred = slot.release_borrow(
                    [&](TrackedRuntime & rt) {
                        REQUIRE(&rt == borrowed_ptr);
                        REQUIRE(rt.verify());
                    },
                    [&]() {
                        deferred_teardowns.fetch_add(1, std::memory_order_relaxed);
                    });
                if (!was_deferred) {
                    normal_releases.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }

    // Lifecycle thread alternating bounded-wait unload (1ms) and guarded reload.
    std::thread lifecycle([&]() {
        for (int i = 0; i < 120; ++i) {
            const auto res = slot.reset_and_drain_or_defer(std::chrono::milliseconds(1));
            if (res == UnloadResult::kDeferred || slot.is_borrowed()) {
                reload_skips_borrowed.fetch_add(1, std::memory_order_relaxed);
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                continue;
            }
            slot.wait_until_drained();
            if (!slot.is_borrowed()) {
                const uint64_t gen = next_gen.fetch_add(1, std::memory_order_relaxed);
                slot.store(std::make_unique<TrackedRuntime>(gen));
            }
        }
    });

    for (auto & th : omni_workers) {
        th.join();
    }
    lifecycle.join();
    stop.store(true, std::memory_order_release);
    for (auto & th : readers) {
        th.join();
    }

    slot.reset_and_drain();
    REQUIRE(!slot.is_borrowed());
    REQUIRE(!slot.has_value());
    REQUIRE(reader_hits.load() > 0);
    REQUIRE(borrow_ok.load() > 0);
    REQUIRE(normal_releases.load() + deferred_teardowns.load() == borrow_ok.load());
    REQUIRE(TrackedRuntime::live_count.load() == 0);
    REQUIRE(TrackedRuntime::constructed_count.load() == TrackedRuntime::destroyed_count.load());
}

static void test_shared_handle_slot_multithreaded_stress() {
    TrackedRuntime::live_count.store(0);
    TrackedRuntime::constructed_count.store(0);
    TrackedRuntime::destroyed_count.store(0);

    jni_guard::SharedHandleSlot<TrackedRuntime> slot;
    slot.store(std::make_unique<TrackedRuntime>(1));

    constexpr int kReaderThreads = 6;
    constexpr int kWriterThreads = 2;
    constexpr int kWriterIters   = 600;

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> next_gen{2};
    std::atomic<uint64_t> reader_hits{0};
    std::atomic<uint64_t> reader_misses{0};

    std::vector<std::thread> readers;
    readers.reserve(kReaderThreads);
    for (int t = 0; t < kReaderThreads; ++t) {
        readers.emplace_back([&]() {
            while (!stop.load(std::memory_order_acquire)) {
                auto rt = slot.acquire();
                if (rt) {
                    REQUIRE(rt->verify());
                    reader_hits.fetch_add(1, std::memory_order_relaxed);
                } else {
                    reader_misses.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }

    std::vector<std::thread> writers;
    writers.reserve(kWriterThreads);
    for (int w = 0; w < kWriterThreads; ++w) {
        writers.emplace_back([&, w]() {
            for (int i = 0; i < kWriterIters; ++i) {
                const uint64_t gen = next_gen.fetch_add(1, std::memory_order_relaxed);
                slot.store(std::make_unique<TrackedRuntime>(gen));
                if ((i + w) % 3 == 0) {
                    slot.reset_and_drain();
                }
            }
        });
    }

    for (auto & th : writers) {
        th.join();
    }
    stop.store(true, std::memory_order_release);
    for (auto & th : readers) {
        th.join();
    }

    slot.reset_and_drain();
    REQUIRE(!slot.has_value());
    REQUIRE(reader_hits.load() > 0);
    REQUIRE(TrackedRuntime::live_count.load() == 0);
    REQUIRE(TrackedRuntime::constructed_count.load() == TrackedRuntime::destroyed_count.load());
}

// ============================================================================
// Part 2: BasicScopedJvmAttach tests (JNI_OK, JNI_EDETACHED, failures, nested,
//         move ownership, non-standard GetEnv codes, NDK vs JDK signatures)
// ============================================================================

struct SimpleFakeEnv {
    int id = 1;
};

struct NdkStyleFakeVm {
    static constexpr int32_t kJniOk        = 0;
    static constexpr int32_t kJniErr       = -1;
    static constexpr int32_t kJniEDetached = -2;
    static constexpr int32_t kJniEVersion  = -3;

    SimpleFakeEnv env_obj{42};
    bool          attached              = false;
    int32_t       forced_get_env_rc     = 0; // non-zero overrides state-based GetEnv
    int32_t       attach_rc             = kJniOk;
    bool          return_null_on_ok     = false;
    bool          return_null_on_attach = false;

    int get_env_calls = 0;
    int attach_calls  = 0;
    int detach_calls  = 0;

    int32_t GetEnv(void ** out_env, int32_t version) {
        REQUIRE(version == 0x00010006);
        ++get_env_calls;
        if (forced_get_env_rc != 0) {
            *out_env = nullptr;
            return forced_get_env_rc;
        }
        if (attached) {
            *out_env = return_null_on_ok ? nullptr : static_cast<void *>(&env_obj);
            return kJniOk;
        }
        *out_env = nullptr;
        return kJniEDetached;
    }

    int32_t AttachCurrentThread(SimpleFakeEnv ** out_env, void * args) {
        REQUIRE(args == nullptr);
        ++attach_calls;
        if (attach_rc != kJniOk) {
            *out_env = nullptr;
            return attach_rc;
        }
        attached = true;
        *out_env = return_null_on_attach ? nullptr : &env_obj;
        return kJniOk;
    }

    int32_t DetachCurrentThread() {
        REQUIRE(attached);
        ++detach_calls;
        attached = false;
        return kJniOk;
    }
};

struct JdkStyleFakeVm {
    SimpleFakeEnv env_obj{99};
    bool          attached     = false;
    int           attach_calls = 0;
    int           detach_calls = 0;

    int32_t GetEnv(void ** out_env, int32_t) {
        if (attached) {
            *out_env = &env_obj;
            return 0;
        }
        *out_env = nullptr;
        return -2;
    }

    int32_t AttachCurrentThread(void ** out_env, void *) {
        ++attach_calls;
        attached = true;
        *out_env = &env_obj;
        return 0;
    }

    int32_t DetachCurrentThread() {
        REQUIRE(attached);
        ++detach_calls;
        attached = false;
        return 0;
    }
};

static void test_scoped_jvm_attach_matrix() {
    using Attach = jni_guard::BasicScopedJvmAttach<NdkStyleFakeVm, SimpleFakeEnv>;

    // 1. Null VM is a safe no-op.
    {
        Attach a(nullptr);
        REQUIRE(!a);
        REQUIRE(a.env() == nullptr);
        REQUIRE(!a.attached_by_scope());
    }

    // 2. Already-attached thread (JNI_OK): borrows env and NEVER detaches.
    {
        NdkStyleFakeVm vm;
        vm.attached = true;
        {
            Attach a(&vm);
            REQUIRE(static_cast<bool>(a));
            REQUIRE(a.env() == &vm.env_obj);
            REQUIRE(!a.attached_by_scope());
            REQUIRE(vm.attach_calls == 0);
            REQUIRE(vm.detach_calls == 0);
        }
        REQUIRE(vm.attached);
        REQUIRE(vm.attach_calls == 0);
        REQUIRE(vm.detach_calls == 0);
    }

    // 3. JNI_OK returning null env defensively yields !attach and no detach.
    {
        NdkStyleFakeVm vm;
        vm.attached = true;
        vm.return_null_on_ok = true;
        {
            Attach a(&vm);
            REQUIRE(!a);
            REQUIRE(a.env() == nullptr);
            REQUIRE(!a.attached_by_scope());
        }
        REQUIRE(vm.attach_calls == 0);
        REQUIRE(vm.detach_calls == 0);
    }

    // 4. Detached thread (JNI_EDETACHED): attaches and auto-detaches on exit.
    {
        NdkStyleFakeVm vm;
        vm.attached = false;
        {
            Attach a(&vm);
            REQUIRE(static_cast<bool>(a));
            REQUIRE(a.env() == &vm.env_obj);
            REQUIRE(a.attached_by_scope());
            REQUIRE(vm.attached);
            REQUIRE(vm.attach_calls == 1);
            REQUIRE(vm.detach_calls == 0);

            // Nested scope on the same thread sees JNI_OK and does NOT detach.
            {
                Attach inner(&vm);
                REQUIRE(static_cast<bool>(inner));
                REQUIRE(inner.env() == &vm.env_obj);
                REQUIRE(!inner.attached_by_scope());
            }
            REQUIRE(vm.attached);
            REQUIRE(vm.attach_calls == 1);
            REQUIRE(vm.detach_calls == 0);
        }
        REQUIRE(!vm.attached);
        REQUIRE(vm.attach_calls == 1);
        REQUIRE(vm.detach_calls == 1);
    }

    // 5. JNI_EDETACHED + AttachCurrentThread returns JNI_OK with null env:
    //    defensively detaches immediately and exposes !attach.
    {
        NdkStyleFakeVm vm;
        vm.attached = false;
        vm.return_null_on_attach = true;
        {
            Attach a(&vm);
            REQUIRE(!a);
            REQUIRE(a.env() == nullptr);
            REQUIRE(!a.attached_by_scope());
            REQUIRE(!vm.attached);
            REQUIRE(vm.attach_calls == 1);
            REQUIRE(vm.detach_calls == 1);
        }
        REQUIRE(vm.detach_calls == 1);
    }

    // 6. JNI_EDETACHED + AttachCurrentThread failure: graceful null, no detach.
    {
        NdkStyleFakeVm vm;
        vm.attached = false;
        vm.attach_rc = NdkStyleFakeVm::kJniErr;
        {
            Attach a(&vm);
            REQUIRE(!a);
            REQUIRE(a.env() == nullptr);
            REQUIRE(!a.attached_by_scope());
        }
        REQUIRE(!vm.attached);
        REQUIRE(vm.attach_calls == 1);
        REQUIRE(vm.detach_calls == 0);
    }

    // 7. Non-standard / error GetEnv return codes: must NOT attempt attach or detach.
    const int32_t bad_get_env_codes[] = {
        1, NdkStyleFakeVm::kJniErr, NdkStyleFakeVm::kJniEVersion, -4, -5, -6,
        std::numeric_limits<int32_t>::min(),
        std::numeric_limits<int32_t>::max(),
    };
    for (int32_t err_rc : bad_get_env_codes) {
        NdkStyleFakeVm vm;
        vm.forced_get_env_rc = err_rc;
        {
            Attach a(&vm);
            REQUIRE(!a);
            REQUIRE(a.env() == nullptr);
            REQUIRE(!a.attached_by_scope());
        }
        REQUIRE(vm.attach_calls == 0);
        REQUIRE(vm.detach_calls == 0);
    }

    // 8. Explicit detach() is idempotent and move transfers ownership cleanly.
    {
        NdkStyleFakeVm vm;
        Attach a(&vm);
        REQUIRE(a && a.attached_by_scope());
        Attach b(std::move(a));
        REQUIRE(!a && !a.attached_by_scope());
        REQUIRE(b && b.attached_by_scope());
        b.detach();
        REQUIRE(!b && !b.attached_by_scope());
        REQUIRE(vm.detach_calls == 1);
        b.detach();
        REQUIRE(vm.detach_calls == 1);
    }

    // 9. Desktop JDK void** AttachCurrentThread signature also compiles & works.
    {
        JdkStyleFakeVm jvm;
        {
            jni_guard::BasicScopedJvmAttach<JdkStyleFakeVm, SimpleFakeEnv> guard(&jvm);
            REQUIRE(guard && guard.env() == &jvm.env_obj && guard.attached_by_scope());
        }
        REQUIRE(!jvm.attached);
        REQUIRE(jvm.attach_calls == 1);
        REQUIRE(jvm.detach_calls == 1);
    }
}

// ============================================================================
// Part 3: BasicJniGlobalRefSlot + with_attached_listener_snapshot tests
//         (strict ART CheckJNI pending-exception enforcement, deadlock-free
//          re-entrant updates, strict local-ref-before-detach ordering, OOM
//          transaction boundaries, exception containment, and multithreaded
//          ref-table stress)
// ============================================================================

struct FakeListenerObj {
    int tag = 0;
};

struct FakeJniRef {
    FakeListenerObj * target    = nullptr;
    bool              is_global = false;
    uint64_t          ref_id    = 0;
};

struct TrackedFakeEnv;

struct TrackedFakeVm {
    std::mutex                             mtx;
    uint64_t                               next_ref_id = 1;
    std::unordered_map<uint64_t, std::unique_ptr<FakeJniRef>> live_globals;
    std::unordered_map<uint64_t, std::unique_ptr<FakeJniRef>> live_locals;
    std::unordered_map<std::thread::id, bool>                 thread_attached;
    std::unordered_map<std::thread::id, std::unique_ptr<TrackedFakeEnv>> thread_envs;
    std::vector<std::string>                                  events;

    bool record_events             = false;
    bool fail_attach               = false;
    bool fail_next_new_global_ref  = false;
    bool fail_next_new_local_ref   = false;
    int  get_env_calls             = 0;
    int  attach_calls              = 0;
    int  detach_calls              = 0;

    void log(const std::string & ev) {
        if (record_events) {
            events.push_back(ev);
        }
    }

    TrackedFakeEnv * env_for_current_thread_locked();

    int32_t GetEnv(void ** out_env, int32_t version);
    int32_t AttachCurrentThread(TrackedFakeEnv ** out_env, void * args);
    int32_t DetachCurrentThread();
};

struct TrackedFakeEnv {
    TrackedFakeVm * vm                = nullptr;
    bool            pending_exception = false;

    explicit TrackedFakeEnv(TrackedFakeVm * owner) : vm(owner) {}

    bool ExceptionCheck() const { return pending_exception; }
    void ExceptionClear() { pending_exception = false; }

    FakeJniRef * NewGlobalRef(FakeJniRef * obj) {
        // Strict ART CheckJNI contract: NewGlobalRef must NEVER be called with
        // a pending Java exception.
        REQUIRE(!pending_exception);
        std::lock_guard<std::mutex> lk(vm->mtx);
        if (obj == nullptr) {
            return nullptr;
        }
        if (vm->fail_next_new_global_ref) {
            vm->fail_next_new_global_ref = false;
            pending_exception = true;
            vm->log("NewGlobalRef:FAIL");
            return nullptr;
        }
        auto ref = std::make_unique<FakeJniRef>();
        ref->target    = obj->target;
        ref->is_global = true;
        ref->ref_id    = vm->next_ref_id++;
        FakeJniRef * raw = ref.get();
        vm->log("NewGlobalRef:" + std::to_string(ref->target ? ref->target->tag : -1));
        vm->live_globals.emplace(ref->ref_id, std::move(ref));
        return raw;
    }

    // DeleteGlobalRef IS JNI exception-safe (whitelisted in ART check_jni.cc).
    void DeleteGlobalRef(FakeJniRef * gref) {
        std::lock_guard<std::mutex> lk(vm->mtx);
        REQUIRE(gref != nullptr && gref->is_global);
        auto it = vm->live_globals.find(gref->ref_id);
        REQUIRE(it != vm->live_globals.end()); // catches double-delete / invalid ref
        vm->log("DeleteGlobalRef:" + std::to_string(gref->target ? gref->target->tag : -1));
        vm->live_globals.erase(it);
    }

    FakeJniRef * NewLocalRef(FakeJniRef * ref_in) {
        // Strict ART CheckJNI contract: NewLocalRef must NEVER be called with
        // a pending Java exception.
        REQUIRE(!pending_exception);
        std::lock_guard<std::mutex> lk(vm->mtx);
        REQUIRE(vm->thread_attached[std::this_thread::get_id()]);
        if (ref_in == nullptr) {
            return nullptr;
        }
        if (ref_in->is_global) {
            // Hard UAF check: global ref MUST still be live during NewLocalRef.
            REQUIRE(vm->live_globals.find(ref_in->ref_id) != vm->live_globals.end());
        }
        if (vm->fail_next_new_local_ref) {
            vm->fail_next_new_local_ref = false;
            pending_exception = true;
            vm->log("NewLocalRef:FAIL");
            return nullptr;
        }
        auto local = std::make_unique<FakeJniRef>();
        local->target    = ref_in->target;
        local->is_global = false;
        local->ref_id    = vm->next_ref_id++;
        FakeJniRef * raw = local.get();
        vm->log("NewLocalRef:" + std::to_string(local->target ? local->target->tag : -1));
        vm->live_locals.emplace(local->ref_id, std::move(local));
        return raw;
    }

    // DeleteLocalRef IS JNI exception-safe, and must run while attached.
    void DeleteLocalRef(FakeJniRef * lref) {
        std::lock_guard<std::mutex> lk(vm->mtx);
        REQUIRE(vm->thread_attached[std::this_thread::get_id()]); // must delete BEFORE detach
        REQUIRE(lref != nullptr && !lref->is_global);
        auto it = vm->live_locals.find(lref->ref_id);
        REQUIRE(it != vm->live_locals.end());
        vm->log("DeleteLocalRef:" + std::to_string(lref->target ? lref->target->tag : -1));
        vm->live_locals.erase(it);
    }

    int assert_local_alive_and_read_tag(FakeJniRef * lref) {
        std::lock_guard<std::mutex> lk(vm->mtx);
        REQUIRE(vm->thread_attached[std::this_thread::get_id()]);
        REQUIRE(lref != nullptr && !lref->is_global);
        auto it = vm->live_locals.find(lref->ref_id);
        REQUIRE(it != vm->live_locals.end());
        REQUIRE(it->second->target != nullptr);
        return it->second->target->tag;
    }
};

TrackedFakeEnv * TrackedFakeVm::env_for_current_thread_locked() {
    const auto tid = std::this_thread::get_id();
    auto & ptr = thread_envs[tid];
    if (!ptr) {
        ptr = std::make_unique<TrackedFakeEnv>(this);
    }
    return ptr.get();
}

int32_t TrackedFakeVm::GetEnv(void ** out_env, int32_t version) {
    REQUIRE(version == 0x00010006);
    std::lock_guard<std::mutex> lk(mtx);
    ++get_env_calls;
    const auto tid = std::this_thread::get_id();
    if (thread_attached[tid]) {
        log("GetEnv:OK");
        *out_env = env_for_current_thread_locked();
        return 0;
    }
    log("GetEnv:EDETACHED");
    *out_env = nullptr;
    return -2;
}

int32_t TrackedFakeVm::AttachCurrentThread(TrackedFakeEnv ** out_env, void * args) {
    REQUIRE(args == nullptr);
    std::lock_guard<std::mutex> lk(mtx);
    ++attach_calls;
    if (fail_attach) {
        log("Attach:FAIL");
        *out_env = nullptr;
        return -1;
    }
    const auto tid = std::this_thread::get_id();
    REQUIRE(!thread_attached[tid]);
    thread_attached[tid] = true;
    log("Attach:OK");
    *out_env = env_for_current_thread_locked();
    return 0;
}

int32_t TrackedFakeVm::DetachCurrentThread() {
    std::lock_guard<std::mutex> lk(mtx);
    const auto tid = std::this_thread::get_id();
    REQUIRE(thread_attached[tid]);
    TrackedFakeEnv * env = env_for_current_thread_locked();
    // Pending Java exceptions must be cleared before detaching the thread.
    REQUIRE(!env->ExceptionCheck());
    ++detach_calls;
    thread_attached[tid] = false;
    log("Detach");
    return 0;
}

static void test_listener_slot_reentrancy_and_order() {
    using Slot = jni_guard::BasicJniGlobalRefSlot<TrackedFakeEnv, FakeJniRef *>;

    TrackedFakeVm vm;
    Slot slot;

    FakeListenerObj objA{101};
    FakeListenerObj objB{202};
    FakeJniRef paramA{&objA, false, 0};
    FakeJniRef paramB{&objB, false, 0};

    // 1. Empty slot fast-path must NOT touch JavaVM at all.
    bool cb_invoked = false;
    const bool empty_rc = jni_guard::with_attached_listener_snapshot(
        &vm, slot, true,
        [&](TrackedFakeEnv *, FakeJniRef *) -> bool {
            cb_invoked = true;
            return false;
        },
        [](const char *) { REQUIRE(false); });
    REQUIRE(empty_rc == true);
    REQUIRE(!cb_invoked);
    REQUIRE(vm.get_env_calls == 0);
    REQUIRE(vm.attach_calls == 0);

    jni_guard::with_attached_listener_snapshot_void(
        &vm, slot,
        [&](TrackedFakeEnv *, FakeJniRef *) { cb_invoked = true; },
        [](const char *) { REQUIRE(false); });
    REQUIRE(!cb_invoked);
    REQUIRE(vm.get_env_calls == 0);

    // 2. Null env replace fails safely without modifying slot.
    REQUIRE(!slot.replace(nullptr, &paramA));
    REQUIRE(!slot.has_value());

    // Simulate an attached Java thread installing listenerA.
    TrackedFakeEnv * java_env = nullptr;
    {
        std::lock_guard<std::mutex> lk(vm.mtx);
        vm.thread_attached[std::this_thread::get_id()] = true;
        java_env = vm.env_for_current_thread_locked();
    }
    REQUIRE(slot.replace(java_env, &paramA));
    REQUIRE(slot.has_value());
    REQUIRE(vm.live_globals.size() == 1);

    // 3. Transaction boundary: NewGlobalRef OOM failure preserves listenerA.
    vm.fail_next_new_global_ref = true;
    REQUIRE(!slot.replace(java_env, &paramB));
    REQUIRE(!java_env->ExceptionCheck());
    REQUIRE(slot.has_value());
    REQUIRE(vm.live_globals.size() == 1);

    // 4. Strict ART CheckJNI pending-exception contract on already-attached thread.
    {
        const int detaches_before = vm.detach_calls;
        java_env->pending_exception = true;

        REQUIRE(!slot.replace(java_env, &paramB));
        REQUIRE(java_env->ExceptionCheck());
        REQUIRE(slot.has_value());
        REQUIRE(vm.live_globals.size() == 1);

        {
            auto snap = slot.snapshot_local(java_env);
            REQUIRE(!snap);
            REQUIRE(java_env->ExceptionCheck());
        }

        bool called = false;
        const bool rc = jni_guard::with_attached_listener_snapshot(
            &vm, slot, true,
            [&](TrackedFakeEnv *, FakeJniRef *) -> bool {
                called = true;
                return false;
            },
            [](const char *) { REQUIRE(false); });
        REQUIRE(rc == true);
        REQUIRE(!called);
        REQUIRE(java_env->ExceptionCheck());

        jni_guard::with_attached_listener_snapshot_void(
            &vm, slot,
            [&](TrackedFakeEnv *, FakeJniRef *) { called = true; },
            [](const char *) { REQUIRE(false); });
        REQUIRE(!called);
        REQUIRE(java_env->ExceptionCheck());
        REQUIRE(vm.detach_calls == detaches_before);

        REQUIRE(slot.replace(java_env, nullptr));
        REQUIRE(!slot.has_value());
        REQUIRE(vm.live_globals.empty());
        REQUIRE(java_env->ExceptionCheck());

        java_env->ExceptionClear();
        REQUIRE(slot.replace(java_env, &paramA));
        REQUIRE(vm.live_globals.size() == 1);
    }

    // 5. Same-thread re-entrant replace() from inside callback on a DETACHED
    //    worker thread, verifying exact lock-free & DeleteLocalRef-before-Detach order.
    vm.record_events = true;
    vm.events.clear();

    std::thread detached_worker([&]() {
        const bool keep = jni_guard::with_attached_listener_snapshot(
            &vm, slot, true,
            [&](TrackedFakeEnv * env, FakeJniRef * local_listener) -> bool {
                REQUIRE(env->assert_local_alive_and_read_tag(local_listener) == 101);
                {
                    std::lock_guard<std::mutex> lk(vm.mtx);
                    vm.log("callback_begin");
                }
                REQUIRE(slot.replace(env, &paramB));
                REQUIRE(env->assert_local_alive_and_read_tag(local_listener) == 101);
                REQUIRE(slot.replace(env, nullptr));
                REQUIRE(env->assert_local_alive_and_read_tag(local_listener) == 101);
                {
                    std::lock_guard<std::mutex> lk(vm.mtx);
                    vm.log("callback_end");
                }
                return false;
            },
            [](const char *) { REQUIRE(false); });
        REQUIRE(keep == false);
    });
    detached_worker.join();

    const std::vector<std::string> expected_events = {
        "GetEnv:EDETACHED",
        "Attach:OK",
        "NewLocalRef:101",
        "callback_begin",
        "NewGlobalRef:202",
        "DeleteGlobalRef:101",
        "DeleteGlobalRef:202",
        "callback_end",
        "DeleteLocalRef:101",
        "Detach",
    };
    REQUIRE(vm.events == expected_events);
    REQUIRE(vm.live_globals.empty());
    REQUIRE(vm.live_locals.empty());

    // 6. Cross-thread re-entrant replace() while callback is running (must not deadlock).
    vm.record_events = false;
    REQUIRE(slot.replace(java_env, &paramA));
    std::thread cross_worker([&]() {
        jni_guard::with_attached_listener_snapshot_void(
            &vm, slot,
            [&](TrackedFakeEnv * env, FakeJniRef * local_listener) {
                REQUIRE(env->assert_local_alive_and_read_tag(local_listener) == 101);
                std::thread updater([&]() {
                    jni_guard::BasicScopedJvmAttach<TrackedFakeVm, TrackedFakeEnv> attach(&vm);
                    REQUIRE(attach);
                    REQUIRE(slot.replace(attach.env(), &paramB));
                });
                updater.join();
                REQUIRE(env->assert_local_alive_and_read_tag(local_listener) == 101);
            },
            [](const char *) { REQUIRE(false); });
    });
    cross_worker.join();
    REQUIRE(vm.live_globals.size() == 1);
    REQUIRE(vm.live_locals.empty());

    // 7. Error paths: NewLocalRef OOM, pending Java exception, dual Java+C++
    //    exception + throwing on_err, and AttachCurrentThread failure.
    {
        vm.fail_next_new_local_ref = true;
        std::thread t([&]() {
            const bool rc = jni_guard::with_attached_listener_snapshot(
                &vm, slot, true,
                [](TrackedFakeEnv *, FakeJniRef *) -> bool {
                    REQUIRE(false);
                    return false;
                },
                [](const char *) { REQUIRE(false); });
            REQUIRE(rc == true);
        });
        t.join();
        REQUIRE(vm.live_locals.empty());
    }
    {
        std::thread t([&]() {
            const bool rc = jni_guard::with_attached_listener_snapshot(
                &vm, slot, true,
                [](TrackedFakeEnv * env, FakeJniRef *) -> bool {
                    env->pending_exception = true;
                    return false;
                },
                [](const char *) { REQUIRE(false); });
            REQUIRE(rc == false);
        });
        t.join();
        REQUIRE(vm.live_locals.empty());
    }
    {
        std::string err1;
        std::string err2;
        std::thread t([&]() {
            const bool rc1 = jni_guard::with_attached_listener_snapshot(
                &vm, slot, true,
                [](TrackedFakeEnv * env, FakeJniRef *) -> bool {
                    env->pending_exception = true;
                    throw std::runtime_error("step boom");
                },
                [&](const char * msg) {
                    err1 = msg;
                    throw std::runtime_error("logger boom");
                });
            REQUIRE(rc1 == true);

            jni_guard::with_attached_listener_snapshot_void(
                &vm, slot,
                [](TrackedFakeEnv * env, FakeJniRef *) {
                    env->pending_exception = true;
                    throw 0xdeadbeef;
                },
                [&](const char * msg) {
                    err2 = msg;
                    throw 99;
                });
        });
        t.join();
        REQUIRE(err1 == "step boom");
        REQUIRE(err2 == "unknown C++ exception");
        REQUIRE(vm.live_locals.empty());
    }
    {
        vm.fail_attach = true;
        std::thread t([&]() {
            const bool rc = jni_guard::with_attached_listener_snapshot(
                &vm, slot, true,
                [](TrackedFakeEnv *, FakeJniRef *) -> bool {
                    REQUIRE(false);
                    return false;
                },
                [](const char *) { REQUIRE(false); });
            REQUIRE(rc == true);
        });
        t.join();
        vm.fail_attach = false;
    }

    // Clear listener (and verify double-clear is a clean no-op).
    REQUIRE(slot.replace(java_env, nullptr));
    REQUIRE(slot.replace(java_env, nullptr));
    REQUIRE(!slot.has_value());
    REQUIRE(vm.live_globals.empty());
    REQUIRE(vm.live_locals.empty());
}

static void test_listener_slot_multithreaded_stress() {
    using Slot = jni_guard::BasicJniGlobalRefSlot<TrackedFakeEnv, FakeJniRef *>;

    TrackedFakeVm vm;
    Slot slot;

    FakeListenerObj listeners[4] = {{1}, {2}, {3}, {4}};
    FakeJniRef params[4] = {
        {&listeners[0], false, 0},
        {&listeners[1], false, 0},
        {&listeners[2], false, 0},
        {&listeners[3], false, 0},
    };

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> callbacks_ok{0};
    std::atomic<uint64_t> replacements{0};

    // 2 attached Java threads + 2 detached native worker threads firing callbacks.
    std::vector<std::thread> callers;
    for (int i = 0; i < 4; ++i) {
        const bool pre_attached = (i < 2);
        callers.emplace_back([&, pre_attached]() {
            if (pre_attached) {
                std::lock_guard<std::mutex> lk(vm.mtx);
                vm.thread_attached[std::this_thread::get_id()] = true;
            }
            while (!stop.load(std::memory_order_acquire)) {
                const bool keep = jni_guard::with_attached_listener_snapshot(
                    &vm, slot, true,
                    [&](TrackedFakeEnv * env, FakeJniRef * local_listener) -> bool {
                        const int tag = env->assert_local_alive_and_read_tag(local_listener);
                        REQUIRE(tag >= 1 && tag <= 4);
                        callbacks_ok.fetch_add(1, std::memory_order_relaxed);
                        return true;
                    },
                    [](const char *) { REQUIRE(false); });
                REQUIRE(keep);
            }
            std::lock_guard<std::mutex> lk(vm.mtx);
            REQUIRE(vm.thread_attached[std::this_thread::get_id()] == pre_attached);
            if (pre_attached) {
                vm.thread_attached[std::this_thread::get_id()] = false;
            }
        });
    }

    // 2 mutator threads rapidly swapping and clearing the global listener ref.
    std::vector<std::thread> mutators;
    for (int m = 0; m < 2; ++m) {
        mutators.emplace_back([&, m]() {
            TrackedFakeEnv * env = nullptr;
            {
                std::lock_guard<std::mutex> lk(vm.mtx);
                vm.thread_attached[std::this_thread::get_id()] = true;
                env = vm.env_for_current_thread_locked();
            }
            for (int iter = 0; iter < 800; ++iter) {
                FakeJniRef * next = ((iter + m) % 5 == 0) ? nullptr : &params[(iter + m) % 4];
                REQUIRE(slot.replace(env, next));
                replacements.fetch_add(1, std::memory_order_relaxed);
            }
            std::lock_guard<std::mutex> lk(vm.mtx);
            vm.thread_attached[std::this_thread::get_id()] = false;
        });
    }

    for (auto & th : mutators) {
        th.join();
    }
    stop.store(true, std::memory_order_release);
    for (auto & th : callers) {
        th.join();
    }

    {
        TrackedFakeEnv * env = nullptr;
        {
            std::lock_guard<std::mutex> lk(vm.mtx);
            vm.thread_attached[std::this_thread::get_id()] = true;
            env = vm.env_for_current_thread_locked();
        }
        REQUIRE(slot.replace(env, nullptr));
        std::lock_guard<std::mutex> lk(vm.mtx);
        vm.thread_attached[std::this_thread::get_id()] = false;
    }

    REQUIRE(replacements.load() == 1600);
    REQUIRE(callbacks_ok.load() > 0);
    REQUIRE(vm.live_globals.empty());
    REQUIRE(vm.live_locals.empty());
    for (const auto & kv : vm.thread_attached) {
        REQUIRE(!kv.second);
    }
}

} // namespace

int main() {
    test_shared_handle_slot_lifecycle_and_transactions();
    test_shared_handle_slot_drained_teardown_invariants();
    test_omni_borrow_and_deferred_unload_fsm();
    test_omni_borrow_concurrent_stress();
    test_shared_handle_slot_multithreaded_stress();
    test_scoped_jvm_attach_matrix();
    test_listener_slot_reentrancy_and_order();
    test_listener_slot_multithreaded_stress();
    std::printf("PASS: test-jni-concurrency\n");
    return 0;
}
