#pragma once

#include "jni_guard.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>

namespace jni_guard {

// Thread-safe owner for a native runtime instance (such as MoeRuntime) with:
// 1. Leased cross-thread access: acquire() returns a move-only Lease pinning T
//    alive strictly outside the slot mutex (preventing UAF). Dropping a Lease
//    on a reader/UI thread never executes ~T(); it only decrements the lease
//    counter and notifies any draining teardown thread.
// 2. Synchronous drained teardown: reset_and_drain() detaches the slot under
//    the mutex, waits outside the mutex for all in-flight leases to end,
//    destroys T synchronously on the teardown thread strictly outside all
//    mutexes, and waits until concurrent teardowns complete.
// 3. Exclusive long-lived borrow with bounded-wait deferred teardown (for
//    shared LLM handoff to an Omni voice session): try_borrow() runs the
//    borrow callback outside the slot mutex while keeping the slot pinned;
//    reset_and_drain_or_defer(timeout) waits up to `timeout` for the borrow to
//    release and otherwise arms deferred teardown so release_borrow() detaches,
//    drains all remaining regular leases, destroys T outside all mutexes, and
//    runs post-teardown cleanup before clearing is_borrowed().
template <typename T>
class SharedHandleSlot {
private:
    enum class BorrowPhase : uint8_t {
        kIdle,
        kAcquiring,
        kBorrowed,
        kReleasing,
        kDeferredDraining,
    };

    struct Entry {
        std::unique_ptr<T>      value;
        std::mutex              lease_mtx;
        std::condition_variable lease_cv;
        size_t                  active_leases = 0;

        explicit Entry(std::unique_ptr<T> v) noexcept : value(std::move(v)) {}

        void add_lease() noexcept {
            std::lock_guard<std::mutex> lk(lease_mtx);
            ++active_leases;
        }

        void release_lease() noexcept {
            std::lock_guard<std::mutex> lk(lease_mtx);
            if (--active_leases == 0) {
                lease_cv.notify_all();
            }
        }

        // Waits strictly outside the slot mutex until every lease taken before
        // this entry was detached has ended, then destroys `value` on the
        // calling teardown thread strictly outside all mutexes.
        void drain_and_destroy() noexcept {
            std::unique_ptr<T> doomed;
            {
                std::unique_lock<std::mutex> lk(lease_mtx);
                lease_cv.wait(lk, [this]() { return active_leases == 0; });
                doomed = std::move(value);
            }
            doomed.reset();
        }
    };

public:
    enum class UnloadResult : uint8_t {
        kEmpty,    // Slot was already empty (any concurrent drains finished).
        kUnloaded, // Detached active entry and synchronously drained/destroyed T.
        kDeferred, // Exclusive borrow still active after timeout; teardown deferred.
    };

    // Move-only scoped lease pinning the active T alive without taking
    // destruction ownership on the caller thread.
    class Lease {
    public:
        Lease() noexcept = default;
        ~Lease() { reset(); }

        Lease(const Lease &) = delete;
        Lease & operator=(const Lease &) = delete;

        Lease(Lease && other) noexcept : entry_(std::move(other.entry_)) {}

        Lease & operator=(Lease && other) noexcept {
            if (this != &other) {
                reset();
                entry_ = std::move(other.entry_);
            }
            return *this;
        }

        explicit operator bool() const noexcept { return entry_ != nullptr; }
        T * get() const noexcept { return entry_ ? entry_->value.get() : nullptr; }
        T * operator->() const noexcept { return get(); }
        T & operator*() const noexcept { return *get(); }

        void reset() noexcept {
            if (entry_) {
                auto e = std::move(entry_);
                e->release_lease();
            }
        }

    private:
        friend class SharedHandleSlot<T>;
        explicit Lease(std::shared_ptr<Entry> entry) noexcept : entry_(std::move(entry)) {}
        std::shared_ptr<Entry> entry_;
    };

    SharedHandleSlot() = default;
    ~SharedHandleSlot() {
        reset_and_drain();
    }

    SharedHandleSlot(const SharedHandleSlot &) = delete;
    SharedHandleSlot & operator=(const SharedHandleSlot &) = delete;

    Lease acquire() const noexcept {
        std::lock_guard<std::mutex> slot_lk(mtx_);
        if (!entry_ || deferred_unload_ || borrow_phase_ == BorrowPhase::kDeferredDraining) {
            return Lease();
        }
        entry_->add_lease();
        return Lease(entry_);
    }

    bool has_value() const noexcept {
        std::lock_guard<std::mutex> slot_lk(mtx_);
        return entry_ != nullptr;
    }

    bool is_borrowed() const noexcept {
        return borrowed_atomic_.load(std::memory_order_acquire);
    }

    // Blocks until every in-flight drained teardown has completed. Readers
    // calling acquire() / has_value() never block on this condition variable.
    void wait_until_drained() const noexcept {
        std::unique_lock<std::mutex> slot_lk(mtx_);
        state_cv_.wait(slot_lk, [this]() { return active_drains_ == 0; });
    }

    // Exclusively borrows the active instance for a long-lived consumer (e.g.,
    // Omni voice session). Runs `on_acquire(T &)` outside the slot mutex while
    // keeping the entry pinned and `is_borrowed() == true` so concurrent unload
    // / load / shutdown cannot race the acquisition. If an unload timed out
    // into deferred teardown while `on_acquire` ran and `on_acquire` returned
    // false, completes the deferred teardown and invokes `on_deferred_cleanup`.
    template <typename AcquireFn, typename DeferredCleanupFn>
    bool try_borrow(AcquireFn && on_acquire, DeferredCleanupFn && on_deferred_cleanup) noexcept {
        std::shared_ptr<Entry> target;
        Lease acquire_lease;
        {
            std::lock_guard<std::mutex> slot_lk(mtx_);
            if (!entry_ || borrow_phase_ != BorrowPhase::kIdle || deferred_unload_) {
                return false;
            }
            target = entry_;
            target->add_lease();
            acquire_lease = Lease(target);
            borrow_phase_ = BorrowPhase::kAcquiring;
            borrowed_entry_ = target;
            borrowed_atomic_.store(true, std::memory_order_release);
        }

        bool ok = false;
        try {
            ok = on_acquire(*acquire_lease);
        } catch (...) {
            ok = false;
        }

        if (ok) {
            std::lock_guard<std::mutex> slot_lk(mtx_);
            borrowed_lease_ = std::move(acquire_lease);
            borrow_phase_ = BorrowPhase::kBorrowed;
            return true;
        }

        // Acquire failed: drop our lease outside the slot mutex before updating
        // state (target cannot be detached while borrow_phase_ != kIdle).
        acquire_lease.reset();

        std::shared_ptr<Entry> deferred_destroy;
        {
            std::lock_guard<std::mutex> slot_lk(mtx_);
            borrowed_entry_.reset();
            if (deferred_unload_) {
                deferred_unload_ = false;
                if (entry_ == target) {
                    deferred_destroy = std::move(entry_);
                }
                if (deferred_destroy) {
                    borrow_phase_ = BorrowPhase::kDeferredDraining;
                    ++active_drains_;
                } else {
                    borrow_phase_ = BorrowPhase::kIdle;
                    borrowed_atomic_.store(false, std::memory_order_release);
                    state_cv_.notify_all();
                }
            } else {
                borrow_phase_ = BorrowPhase::kIdle;
                borrowed_atomic_.store(false, std::memory_order_release);
                state_cv_.notify_all();
            }
        }
        if (deferred_destroy) {
            finish_deferred_teardown(std::move(deferred_destroy), std::forward<DeferredCleanupFn>(on_deferred_cleanup));
        }
        return false;
    }

    template <typename AcquireFn>
    bool try_borrow(AcquireFn && on_acquire) noexcept {
        return try_borrow(std::forward<AcquireFn>(on_acquire), []() {});
    }

    // Releases an active exclusive borrow.
    // - If no deferred unload was armed, invokes `on_release(T &)` outside the
    //   slot mutex (keeping `is_borrowed() == true` while resuming the runtime)
    //   and returns false (runtime remains alive unless an unload timed out
    //   during `on_release`, in which case deferred teardown runs and returns true).
    // - If a deferred unload was armed, detaches the entry, releases the borrow
    //   lease, drains all remaining regular leases outside the slot mutex,
    //   destroys T synchronously on the calling thread, invokes
    //   `on_deferred_cleanup()`, clears `is_borrowed()`, and returns true.
    template <typename ReleaseFn, typename DeferredCleanupFn>
    bool release_borrow(ReleaseFn && on_release, DeferredCleanupFn && on_deferred_cleanup) noexcept {
        std::shared_ptr<Entry> target;
        Lease omni_lease;
        std::shared_ptr<Entry> deferred_destroy;
        {
            std::lock_guard<std::mutex> slot_lk(mtx_);
            if (borrow_phase_ != BorrowPhase::kBorrowed) {
                return false;
            }
            omni_lease = std::move(borrowed_lease_);
            target = borrowed_entry_;
            if (deferred_unload_) {
                deferred_unload_ = false;
                borrowed_entry_.reset();
                if (entry_ == target) {
                    deferred_destroy = std::move(entry_);
                }
                if (deferred_destroy) {
                    borrow_phase_ = BorrowPhase::kDeferredDraining;
                    ++active_drains_;
                } else {
                    borrow_phase_ = BorrowPhase::kIdle;
                    borrowed_atomic_.store(false, std::memory_order_release);
                    state_cv_.notify_all();
                }
            } else {
                borrow_phase_ = BorrowPhase::kReleasing;
            }
        }

        if (deferred_destroy) {
            omni_lease.reset();
            finish_deferred_teardown(std::move(deferred_destroy), std::forward<DeferredCleanupFn>(on_deferred_cleanup));
            return true;
        }

        // Normal release: call on_release outside the slot mutex while
        // borrow_phase_ == kReleasing keeps unload/shutdown/load serialized.
        if (omni_lease) {
            try {
                on_release(*omni_lease);
            } catch (...) {
            }
            omni_lease.reset();
        }

        {
            std::lock_guard<std::mutex> slot_lk(mtx_);
            borrowed_entry_.reset();
            if (deferred_unload_) {
                deferred_unload_ = false;
                if (entry_ == target) {
                    deferred_destroy = std::move(entry_);
                }
                if (deferred_destroy) {
                    borrow_phase_ = BorrowPhase::kDeferredDraining;
                    ++active_drains_;
                } else {
                    borrow_phase_ = BorrowPhase::kIdle;
                    borrowed_atomic_.store(false, std::memory_order_release);
                    state_cv_.notify_all();
                }
            } else {
                borrow_phase_ = BorrowPhase::kIdle;
                borrowed_atomic_.store(false, std::memory_order_release);
                state_cv_.notify_all();
            }
        }

        if (deferred_destroy) {
            finish_deferred_teardown(std::move(deferred_destroy), std::forward<DeferredCleanupFn>(on_deferred_cleanup));
            return true;
        }
        return false;
    }

    // Waits up to `borrow_wait_timeout` for any active exclusive borrow to
    // release. If still active after the timeout, arms deferred unload (so
    // release_borrow() will drain and destroy T on release) and returns
    // UnloadResult::kDeferred. Otherwise detaches the active entry, drains all
    // in-flight regular leases outside the slot mutex, destroys T synchronously
    // on this thread, executes `on_teardown_cleanup()` strictly outside the
    // slot mutex BEFORE decrementing `active_drains_` and waking
    // `wait_until_drained()` / `store()` waiters (matching
    // finish_deferred_teardown()), and waits for all concurrent teardowns to
    // complete.
    template <typename Rep, typename Period, typename TeardownCleanupFn>
    UnloadResult reset_and_drain_or_defer(
            std::chrono::duration<Rep, Period> borrow_wait_timeout,
            TeardownCleanupFn && on_teardown_cleanup) noexcept {
        std::shared_ptr<Entry> prev;
        {
            std::unique_lock<std::mutex> slot_lk(mtx_);
            if (borrow_phase_ != BorrowPhase::kIdle) {
                const bool released = state_cv_.wait_for(
                    slot_lk,
                    borrow_wait_timeout,
                    [this]() { return borrow_phase_ == BorrowPhase::kIdle; });
                if (!released) {
                    if (borrow_phase_ == BorrowPhase::kAcquiring ||
                        borrow_phase_ == BorrowPhase::kBorrowed ||
                        borrow_phase_ == BorrowPhase::kReleasing) {
                        deferred_unload_ = true;
                    }
                    return UnloadResult::kDeferred;
                }
            }
            prev = std::move(entry_);
            if (prev) {
                ++active_drains_;
            }
        }
        if (prev) {
            prev->drain_and_destroy();
            try {
                on_teardown_cleanup();
            } catch (...) {
            }
            std::unique_lock<std::mutex> slot_lk(mtx_);
            --active_drains_;
            state_cv_.notify_all();
            state_cv_.wait(slot_lk, [this]() { return active_drains_ == 0; });
            return UnloadResult::kUnloaded;
        }
        wait_until_drained();
        return UnloadResult::kEmpty;
    }

    template <typename Rep, typename Period>
    UnloadResult reset_and_drain_or_defer(std::chrono::duration<Rep, Period> borrow_wait_timeout) noexcept {
        return reset_and_drain_or_defer(borrow_wait_timeout, []() {});
    }

    // Unbounded synchronous drain (waits for any active borrow and all regular
    // leases to end, destroys T synchronously on the calling thread, and runs
    // `on_teardown_cleanup()` outside the slot mutex before waking drain
    // waiters). Returns true if this call detached an active entry.
    template <typename TeardownCleanupFn>
    bool reset_and_drain(TeardownCleanupFn && on_teardown_cleanup) noexcept {
        std::shared_ptr<Entry> prev;
        {
            std::unique_lock<std::mutex> slot_lk(mtx_);
            state_cv_.wait(slot_lk, [this]() { return borrow_phase_ == BorrowPhase::kIdle; });
            prev = std::move(entry_);
            if (prev) {
                ++active_drains_;
            }
        }
        if (prev) {
            prev->drain_and_destroy();
            try {
                on_teardown_cleanup();
            } catch (...) {
            }
            std::unique_lock<std::mutex> slot_lk(mtx_);
            --active_drains_;
            state_cv_.notify_all();
            state_cv_.wait(slot_lk, [this]() { return active_drains_ == 0; });
            return true;
        }
        wait_until_drained();
        return false;
    }

    bool reset_and_drain() noexcept {
        return reset_and_drain([]() {});
    }

    // Publishes `next` (or drains and clears when `next` is null). Waits for
    // any active borrow and in-flight teardowns to finish before publishing,
    // and synchronously drains/destroys any replaced entry outside the slot
    // mutex on the calling thread.
    // Not marked noexcept because creating the Entry wrapper allocates; if
    // allocation throws std::bad_alloc, the slot remains unchanged.
    void store(std::unique_ptr<T> next) {
        if (!next) {
            reset_and_drain();
            return;
        }
        auto next_entry = std::make_shared<Entry>(std::move(next));
        std::shared_ptr<Entry> prev;
        {
            std::unique_lock<std::mutex> slot_lk(mtx_);
            state_cv_.wait(slot_lk, [this]() {
                return borrow_phase_ == BorrowPhase::kIdle && active_drains_ == 0;
            });
            prev = std::move(entry_);
            entry_ = std::move(next_entry);
            if (prev) {
                ++active_drains_;
            }
        }
        if (prev) {
            prev->drain_and_destroy();
            std::unique_lock<std::mutex> slot_lk(mtx_);
            --active_drains_;
            state_cv_.notify_all();
            state_cv_.wait(slot_lk, [this]() { return active_drains_ == 0; });
        }
    }

private:
    template <typename DeferredCleanupFn>
    void finish_deferred_teardown(
            std::shared_ptr<Entry> doomed_entry,
            DeferredCleanupFn && on_deferred_cleanup) noexcept {
        doomed_entry->drain_and_destroy();
        try {
            on_deferred_cleanup();
        } catch (...) {
        }
        {
            std::lock_guard<std::mutex> slot_lk(mtx_);
            --active_drains_;
            borrow_phase_ = BorrowPhase::kIdle;
            deferred_unload_ = false;
            borrowed_atomic_.store(false, std::memory_order_release);
        }
        state_cv_.notify_all();
    }

    mutable std::mutex              mtx_;
    mutable std::condition_variable state_cv_;
    std::shared_ptr<Entry>          entry_;
    size_t                          active_drains_   = 0;
    BorrowPhase                     borrow_phase_    = BorrowPhase::kIdle;
    bool                            deferred_unload_ = false;
    std::shared_ptr<Entry>          borrowed_entry_;
    Lease                           borrowed_lease_;
    std::atomic<bool>               borrowed_atomic_{false};
};

namespace detail {

// Android NDK JavaVM::AttachCurrentThread takes (JNIEnv **, void *), whereas
// desktop JDK JNI headers take (void **, void *). Dispatch cleanly to either.
template <typename Vm, typename Env>
auto call_attach_current_thread(Vm * vm, Env ** env_out, int) noexcept
    -> decltype(vm->AttachCurrentThread(env_out, nullptr)) {
    return vm->AttachCurrentThread(env_out, nullptr);
}

template <typename Vm, typename Env>
auto call_attach_current_thread(Vm * vm, Env ** env_out, long) noexcept
    -> decltype(vm->AttachCurrentThread(static_cast<void **>(nullptr), nullptr)) {
    void * raw = nullptr;
    const auto rc = vm->AttachCurrentThread(&raw, nullptr);
    *env_out = static_cast<Env *>(raw);
    return rc;
}

} // namespace detail

// RAII JVM thread attachment guard.
// - If the current thread is already attached (GetEnv == JNI_OK), borrows the
//   existing Env and never calls DetachCurrentThread() on destruction.
// - If the current thread is detached (GetEnv == JNI_EDETACHED), calls
//   AttachCurrentThread() and detaches automatically when leaving scope.
// - For any other GetEnv error (e.g., JNI_EVERSION / JNI_ERR) or a failed
//   AttachCurrentThread(), yields a null env without calling DetachCurrentThread().
template <
    typename Vm,
    typename Env,
    int32_t kJniOk        = 0,
    int32_t kJniEDetached = -2,
    int32_t kJniVersion   = 0x00010006>
class BasicScopedJvmAttach {
public:
    explicit BasicScopedJvmAttach(Vm * vm) noexcept : vm_(vm) {
        if (vm_ == nullptr) {
            return;
        }
        void * raw_env = nullptr;
        const auto get_rc = vm_->GetEnv(&raw_env, kJniVersion);
        if (get_rc == kJniOk) {
            env_ = static_cast<Env *>(raw_env);
            return;
        }
        if (get_rc != kJniEDetached) {
            return;
        }
        Env * attached_env = nullptr;
        const auto attach_rc = detail::call_attach_current_thread(vm_, &attached_env, 0);
        if (attach_rc == kJniOk) {
            if (attached_env != nullptr) {
                env_ = attached_env;
                attached_by_scope_ = true;
            } else {
                // Defensive cleanup: if a JVM reports JNI_OK with a null env,
                // detach immediately so the thread is not left silently attached.
                vm_->DetachCurrentThread();
            }
        }
    }

    ~BasicScopedJvmAttach() {
        detach();
    }

    BasicScopedJvmAttach(const BasicScopedJvmAttach &) = delete;
    BasicScopedJvmAttach & operator=(const BasicScopedJvmAttach &) = delete;

    BasicScopedJvmAttach(BasicScopedJvmAttach && other) noexcept
        : vm_(other.vm_),
          env_(other.env_),
          attached_by_scope_(other.attached_by_scope_) {
        other.vm_ = nullptr;
        other.env_ = nullptr;
        other.attached_by_scope_ = false;
    }

    BasicScopedJvmAttach & operator=(BasicScopedJvmAttach &&) = delete;

    explicit operator bool() const noexcept { return env_ != nullptr; }
    Env * env() const noexcept { return env_; }
    bool attached_by_scope() const noexcept { return attached_by_scope_; }

    void detach() noexcept {
        if (attached_by_scope_ && vm_ != nullptr) {
            vm_->DetachCurrentThread();
            attached_by_scope_ = false;
            env_ = nullptr;
        }
    }

private:
    Vm *  vm_                = nullptr;
    Env * env_               = nullptr;
    bool  attached_by_scope_ = false;
};

// Thread-safe holder for a JNI global reference (such as a progress listener).
// - replace() checks ExceptionCheck() before calling NewGlobalRef (obeying JNI /
//   ART CheckJNI exception-safety rules without clearing a caller's pending
//   exception), allocates the replacement before locking, and deletes the
//   previous global reference after unlocking.
// - snapshot_local() checks ExceptionCheck() before calling NewLocalRef,
//   promotes the global reference to a short-lived local reference under the
//   mutex, and releases the mutex before returning so Java callbacks can safely
//   re-enter replace() without deadlocking.
template <typename Env, typename JObject>
class BasicJniGlobalRefSlot {
public:
    BasicJniGlobalRefSlot() = default;
    ~BasicJniGlobalRefSlot() = default;

    BasicJniGlobalRefSlot(const BasicJniGlobalRefSlot &) = delete;
    BasicJniGlobalRefSlot & operator=(const BasicJniGlobalRefSlot &) = delete;

    bool has_value() const noexcept {
        std::lock_guard<std::mutex> lock(mtx_);
        return global_ref_ != nullptr;
    }

    bool replace(Env * env, JObject obj) noexcept {
        if (env == nullptr) {
            return false;
        }
        JObject next_global = nullptr;
        if (obj != nullptr) {
            // NewGlobalRef is NOT JNI exception-safe; refuse cleanly while
            // preserving both the caller's pending exception and the existing
            // listener reference.
            if (env->ExceptionCheck()) {
                return false;
            }
            next_global = env->NewGlobalRef(obj);
            if (next_global == nullptr) {
                if (env->ExceptionCheck()) {
                    env->ExceptionClear();
                }
                return false;
            }
        }
        JObject prev_global = nullptr;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            prev_global = global_ref_;
            global_ref_ = next_global;
        }
        if (prev_global != nullptr) {
            // DeleteGlobalRef is explicitly JNI exception-safe.
            env->DeleteGlobalRef(prev_global);
        }
        return true;
    }

    ScopedJniLocalRef<Env, JObject> snapshot_local(Env * env) const noexcept {
        if (env == nullptr || env->ExceptionCheck()) {
            return ScopedJniLocalRef<Env, JObject>(nullptr, nullptr);
        }
        JObject local = nullptr;
        bool attempted = false;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            if (global_ref_ != nullptr) {
                attempted = true;
                local = env->NewLocalRef(global_ref_);
            }
        }
        if (attempted && local == nullptr && env->ExceptionCheck()) {
            env->ExceptionClear();
        }
        return ScopedJniLocalRef<Env, JObject>(env, local);
    }

private:
    mutable std::mutex mtx_;
    JObject            global_ref_ = nullptr;
};

// Attaches the current thread if needed, takes a local-ref snapshot of `slot`
// under the mutex, unlocks, and runs `fn(env, listener_local)`. Guarantees:
// - Fast-paths without attaching if no listener is installed.
// - If an already-attached thread enters with a pending JVM exception, returns
//   `default_return` immediately without violating CheckJNI or clearing the
//   caller's pending exception.
// - Pending JVM exceptions raised inside `fn` are cleared before deleting local
//   refs or detaching.
// - Any C++ exception from `fn` is contained and returns `default_return`.
// - Local refs are always destroyed before DetachCurrentThread().
template <
    typename Vm,
    typename Env,
    typename JObject,
    typename Ret,
    typename Fn,
    typename OnErr>
inline Ret with_attached_listener_snapshot(
        Vm * vm,
        const BasicJniGlobalRefSlot<Env, JObject> & slot,
        Ret default_return,
        Fn && fn,
        OnErr && on_err) noexcept {
    if (!slot.has_value()) {
        return default_return;
    }
    BasicScopedJvmAttach<Vm, Env> jvm_attach(vm);
    if (!jvm_attach) {
        return default_return;
    }
    Env * env = jvm_attach.env();
    if (env->ExceptionCheck()) {
        return default_return;
    }
    auto listener = slot.snapshot_local(env);
    if (!listener) {
        return default_return;
    }
    Ret result = jni_catch_all(
        [&]() -> Ret { return fn(env, listener.get()); },
        std::move(default_return),
        std::forward<OnErr>(on_err));
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
    }
    return result;
}

template <
    typename Vm,
    typename Env,
    typename JObject,
    typename Fn,
    typename OnErr>
inline void with_attached_listener_snapshot_void(
        Vm * vm,
        const BasicJniGlobalRefSlot<Env, JObject> & slot,
        Fn && fn,
        OnErr && on_err) noexcept {
    if (!slot.has_value()) {
        return;
    }
    BasicScopedJvmAttach<Vm, Env> jvm_attach(vm);
    if (!jvm_attach) {
        return;
    }
    Env * env = jvm_attach.env();
    if (env->ExceptionCheck()) {
        return;
    }
    auto listener = slot.snapshot_local(env);
    if (!listener) {
        return;
    }
    jni_catch_all_void(
        [&]() { fn(env, listener.get()); },
        std::forward<OnErr>(on_err));
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
    }
}

#if defined(JNI_VERSION_1_1) || defined(JNIEXPORT)
#if defined(JNI_VERSION_1_6)
static_assert(JNI_OK == 0, "JNI_OK constant mismatch");
static_assert(JNI_EDETACHED == -2, "JNI_EDETACHED constant mismatch");
static_assert(JNI_VERSION_1_6 == 0x00010006, "JNI_VERSION_1_6 constant mismatch");
#endif
using ScopedJvmAttach  = BasicScopedJvmAttach<JavaVM, JNIEnv, JNI_OK, JNI_EDETACHED, JNI_VERSION_1_6>;
using JniGlobalRefSlot = BasicJniGlobalRefSlot<JNIEnv, jobject>;
#endif

} // namespace jni_guard
