#pragma once

#include "llama-moe-yield.h"

#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>

// Parses OMNI_HTP_BUBBLE_YIELD strictly without atoi().
// Empty/null defaults to enabled (true). Only exact "0"/"false"/"off" disable.
inline bool omni_parse_htp_bubble_yield_env(const char * raw) noexcept {
    if (raw == nullptr) {
        return true;
    }
    while (*raw != '\0' && std::isspace(static_cast<unsigned char>(*raw))) {
        ++raw;
    }
    if (*raw == '\0') {
        return true;
    }
    const char * end = raw + std::strlen(raw);
    while (end > raw && std::isspace(static_cast<unsigned char>(*(end - 1)))) {
        --end;
    }
    const size_t len = static_cast<size_t>(end - raw);
    if (len == 1 && raw[0] == '0') {
        return false;
    }
    if (len == 1 && raw[0] == '1') {
        return true;
    }
    auto eq_ci = [&](const char * lit) {
        if (std::strlen(lit) != len) {
            return false;
        }
        for (size_t i = 0; i < len; ++i) {
            if (std::tolower(static_cast<unsigned char>(raw[i])) != lit[i]) {
                return false;
            }
        }
        return true;
    };
    if (eq_ci("false") || eq_ci("off") || eq_ci("no")) {
        return false;
    }
    if (eq_ci("true") || eq_ci("on") || eq_ci("yes")) {
        return true;
    }
    return true;
}

inline bool omni_htp_bubble_yield_enabled_from_env() noexcept {
    return omni_parse_htp_bubble_yield_env(std::getenv("OMNI_HTP_BUBBLE_YIELD"));
}

struct OmniHtpArbiterStats {
    uint64_t vit_acquires = 0;
    uint64_t vit_wait_ns_sum = 0;
    uint64_t vit_wait_ns_max = 0;
    uint64_t llm_acquires = 0;
    uint64_t llm_wait_ns_sum = 0;
    uint64_t llm_wait_ns_max = 0;
    uint64_t llm_bubble_yields = 0;
    uint64_t llm_bubble_reacquire_ns_sum = 0;
    uint64_t llm_bubble_reacquire_ns_max = 0;
    uint64_t vit_stage_yields = 0;
    uint64_t vit_stage_wait_ns_sum = 0;
    uint64_t vit_stage_wait_ns_max = 0;
};

// Fair, single-session accelerator baton shared between the LLM/Draft thread
// and the Vision encoder thread on a shared HTP0 session.
//
// Lock ordering invariant (strictly acyclic):
//   omni_context::llama_mtx  ->  MoE layer/prefill locks  ->  OmniHtpArbiter::mtx_
//   vision_ctx::encode_mtx   ->  OmniHtpArbiter::mtx_
// Vision NEVER acquires llama_mtx or any MoE lock while holding or waiting on
// OmniHtpArbiter. LLM holds llama_mtx across llama_decode() while temporarily
// releasing ONLY the inner HTP baton across synchronized host-RAM UFS bubbles.
class OmniHtpArbiter {
public:
    enum class Owner : uint8_t {
        NONE   = 0,
        LLM    = 1,
        VISION = 2,
    };

    void acquire_llm() {
        const auto tid = std::this_thread::get_id();
        std::unique_lock<std::mutex> lk(mtx_);
        if (owner_ == Owner::LLM && llm_owner_tid_ == tid && llm_bubble_depth_ == 0) {
            ++llm_depth_;
            return;
        }
        const auto t0 = std::chrono::steady_clock::now();
        ++llm_waiters_;
        update_llm_waiters_fast_locked();
        cv_.wait(lk, [&]() {
            return owner_ == Owner::NONE && llm_bubble_depth_ == 0 &&
                   (vit_waiters_ == 0 || next_turn_ != Owner::VISION);
        });
        --llm_waiters_;

        owner_ = Owner::LLM;
        llm_owner_tid_ = tid;
        llm_depth_ = 1;
        llm_bubble_depth_ = 0;
        if (next_turn_ == Owner::LLM) {
            next_turn_ = Owner::NONE;
        }
        update_llm_waiters_fast_locked();
        const uint64_t wait_ns = elapsed_ns(t0);
        ++stats_.llm_acquires;
        stats_.llm_wait_ns_sum += wait_ns;
        if (wait_ns > stats_.llm_wait_ns_max) {
            stats_.llm_wait_ns_max = wait_ns;
        }
    }

    // Releases one LLM ownership level. When releasing the outermost level,
    // invokes sync_before_release (if non-empty) while still owning HTP0 and
    // without holding mtx_, ensuring all async LLM/Draft graphs have drained
    // before handing off to Vision.
    template <typename SyncFn>
    void release_llm(const SyncFn & sync_before_release) noexcept {
        const auto tid = std::this_thread::get_id();
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (owner_ != Owner::LLM || llm_owner_tid_ != tid || llm_depth_ <= 0) {
                return;
            }
            if (llm_depth_ > 1) {
                --llm_depth_;
                return;
            }
            // Keep owner_ == Owner::LLM across sync_before_release so no Vision
            // thread can enter HTP0 until the device queue is completely drained.
        }
        try {
            sync_before_release();
        } catch (...) {
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (owner_ == Owner::LLM && llm_owner_tid_ == tid && llm_depth_ == 1) {
                llm_depth_ = 0;
                llm_bubble_depth_ = 0;
                llm_owner_tid_ = std::thread::id{};
                owner_ = Owner::NONE;
                if (vit_waiters_ > 0) {
                    next_turn_ = Owner::VISION;
                } else {
                    next_turn_ = Owner::NONE;
                }
                update_llm_waiters_fast_locked();
            }
        }
        cv_.notify_all();
    }

    void release_llm() noexcept {
        release_llm([]() noexcept {});
    }

    bool wants_bubble_yield() const noexcept {
        return vit_waiters_fast_.load(std::memory_order_acquire) > 0;
    }

    // Yields HTP0 from the owning LLM thread during a synchronized MoE prefill UFS wait.
    // Decode UFS bubbles (<1 ms on decode-split) cannot hide a ~20 ms Vision stage and
    // already release the HTP baton between every token/verify step, so decode steps do
    // not yield mid-graph.
    // Invokes sync_before_yield() while STILL holding Owner::LLM (outside mtx_) so HTP0
    // is guaranteed idle with zero in-flight requests before handing off to Vision.
    // Returns a non-zero token iff HTP0 ownership was actually yielded.
    template <typename SyncFn>
    uint64_t begin_llm_bubble(
            int32_t /*layer*/,
            int32_t /*n_experts*/,
            bool is_prefill,
            const SyncFn & sync_before_yield) noexcept {
        if (!is_prefill || vit_waiters_fast_.load(std::memory_order_acquire) == 0) {
            return 0;
        }
        const auto tid = std::this_thread::get_id();
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (owner_ != Owner::LLM || llm_owner_tid_ != tid || llm_bubble_depth_ != 0 || vit_waiters_ <= 0) {
                return 0;
            }
            // Keep owner_ == Owner::LLM across sync_before_yield so neither Vision
            // nor another LLM thread can touch HTP0 until it is confirmed idle.
        }
        try {
            sync_before_yield();
        } catch (...) {
            // Fail closed: keep Owner::LLM if HTP drain threw instead of handing
            // an unsynchronized session to Vision.
            return 0;
        }
        uint64_t token = 0;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (owner_ != Owner::LLM || llm_owner_tid_ != tid || llm_bubble_depth_ != 0 || vit_waiters_ <= 0) {
                return 0;
            }
            owner_ = Owner::NONE;
            llm_bubble_depth_ = 1;
            next_turn_ = Owner::VISION;
            ++stats_.llm_bubble_yields;
            token = ++bubble_token_seq_;
            if (token == 0) {
                token = ++bubble_token_seq_;
            }
            active_bubble_token_ = token;
            update_llm_waiters_fast_locked();
        }
        cv_.notify_all();
        return token;
    }

    uint64_t begin_llm_bubble(int32_t layer, int32_t n_experts, bool is_prefill) noexcept {
        return begin_llm_bubble(layer, n_experts, is_prefill, []() noexcept {});
    }

    void end_llm_bubble(uint64_t token) noexcept {
        if (token == 0) {
            return;
        }
        const auto tid = std::this_thread::get_id();
        const auto t0 = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lk(mtx_);
        if (llm_bubble_depth_ == 0 || active_bubble_token_ != token || llm_owner_tid_ != tid) {
            return;
        }
        ++llm_bubble_waiters_;
        update_llm_waiters_fast_locked();
        cv_.wait(lk, [&]() {
            return owner_ == Owner::NONE && (vit_waiters_ == 0 || next_turn_ != Owner::VISION);
        });
        --llm_bubble_waiters_;

        owner_ = Owner::LLM;
        llm_bubble_depth_ = 0;
        active_bubble_token_ = 0;
        if (next_turn_ == Owner::LLM) {
            next_turn_ = Owner::NONE;
        }
        update_llm_waiters_fast_locked();
        const uint64_t wait_ns = elapsed_ns(t0);
        stats_.llm_bubble_reacquire_ns_sum += wait_ns;
        if (wait_ns > stats_.llm_bubble_reacquire_ns_max) {
            stats_.llm_bubble_reacquire_ns_max = wait_ns;
        }
    }

    // Cooperative yield between independent LLM/Draft phases (e.g., between
    // DSpark draft and target verify) when Vision is actively waiting.
    template <typename SyncFn>
    void yield_llm_if_contended(const SyncFn & sync_before_yield) {
        const uint64_t tok = begin_llm_bubble(-1, 1, /*is_prefill=*/true, sync_before_yield);
        if (tok != 0) {
            end_llm_bubble(tok);
        }
    }

    void acquire_vision() {
        const auto t0 = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lk(mtx_);
        ++vit_waiters_;
        vit_waiters_fast_.store(vit_waiters_, std::memory_order_release);
        cv_.wait(lk, [&]() {
            return owner_ == Owner::NONE && (!has_runnable_llm_waiter_locked() || next_turn_ != Owner::LLM);
        });
        --vit_waiters_;
        vit_waiters_fast_.store(vit_waiters_, std::memory_order_release);

        owner_ = Owner::VISION;
        if (next_turn_ == Owner::VISION) {
            next_turn_ = Owner::NONE;
        }
        const uint64_t wait_ns = elapsed_ns(t0);
        ++stats_.vit_acquires;
        stats_.vit_wait_ns_sum += wait_ns;
        if (wait_ns > stats_.vit_wait_ns_max) {
            stats_.vit_wait_ns_max = wait_ns;
        }
    }

    bool should_yield_vision() const noexcept {
        return llm_waiters_fast_.load(std::memory_order_acquire) > 0;
    }

    // Yields HTP0 between synchronized Vision graph stages so a waiting LLM
    // thread can execute its next HTP layer immediately without waiting for the
    // remainder of the Vision graph.
    void yield_vision() {
        if (!should_yield_vision()) {
            return;
        }
        const auto t0 = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lk(mtx_);
        if (owner_ != Owner::VISION || !has_runnable_llm_waiter_locked()) {
            return;
        }
        owner_ = Owner::NONE;
        next_turn_ = Owner::LLM;
        ++stats_.vit_stage_yields;
        ++vit_waiters_;
        vit_waiters_fast_.store(vit_waiters_, std::memory_order_release);
        cv_.notify_all();

        cv_.wait(lk, [&]() {
            return owner_ == Owner::NONE && (!has_runnable_llm_waiter_locked() || next_turn_ != Owner::LLM);
        });
        --vit_waiters_;
        vit_waiters_fast_.store(vit_waiters_, std::memory_order_release);
        owner_ = Owner::VISION;
        if (next_turn_ == Owner::VISION) {
            next_turn_ = Owner::NONE;
        }
        const uint64_t wait_ns = elapsed_ns(t0);
        stats_.vit_stage_wait_ns_sum += wait_ns;
        if (wait_ns > stats_.vit_stage_wait_ns_max) {
            stats_.vit_stage_wait_ns_max = wait_ns;
        }
    }

    void release_vision() noexcept {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (owner_ == Owner::VISION) {
                owner_ = Owner::NONE;
                if (has_runnable_llm_waiter_locked()) {
                    next_turn_ = Owner::LLM;
                } else {
                    next_turn_ = Owner::NONE;
                }
            }
        }
        cv_.notify_all();
    }

    bool has_vision_waiter() const noexcept {
        return vit_waiters_fast_.load(std::memory_order_acquire) > 0;
    }

    bool has_llm_waiter() const noexcept {
        return llm_waiters_fast_.load(std::memory_order_acquire) > 0;
    }

    Owner current_owner() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return owner_;
    }

    OmniHtpArbiterStats stats() const noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        return stats_;
    }

    void reset_stats() noexcept {
        std::lock_guard<std::mutex> lk(mtx_);
        stats_ = {};
    }

    llama_moe_bubble_yield_hooks make_moe_yield_hooks() noexcept {
        llama_moe_bubble_yield_hooks hooks{};
        hooks.user_data    = this;
        hooks.wants_yield  = &moe_wants_yield_cb;
        hooks.begin_bubble = &moe_begin_bubble_cb;
        hooks.end_bubble   = &moe_end_bubble_cb;
        return hooks;
    }

private:
    bool has_runnable_llm_waiter_locked() const noexcept {
        return llm_bubble_waiters_ > 0 || (llm_bubble_depth_ == 0 && llm_waiters_ > 0);
    }

    void update_llm_waiters_fast_locked() noexcept {
        const int runnable = (llm_bubble_depth_ > 0)
            ? llm_bubble_waiters_
            : (llm_waiters_ + llm_bubble_waiters_);
        llm_waiters_fast_.store(runnable, std::memory_order_release);
    }

    static uint64_t elapsed_ns(std::chrono::steady_clock::time_point t0) noexcept {
        const auto dt = std::chrono::steady_clock::now() - t0;
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(dt).count();
        return ns > 0 ? static_cast<uint64_t>(ns) : 0ULL;
    }

    static bool moe_wants_yield_cb(void * ud) noexcept {
        auto * self = static_cast<OmniHtpArbiter *>(ud);
        return self != nullptr && self->wants_bubble_yield();
    }

    static uint64_t moe_begin_bubble_cb(void * ud, int32_t layer, int32_t n_experts, bool is_prefill) noexcept {
        auto * self = static_cast<OmniHtpArbiter *>(ud);
        return self != nullptr ? self->begin_llm_bubble(layer, n_experts, is_prefill) : 0;
    }

    static void moe_end_bubble_cb(void * ud, uint64_t token) noexcept {
        auto * self = static_cast<OmniHtpArbiter *>(ud);
        if (self != nullptr) {
            self->end_llm_bubble(token);
        }
    }

    mutable std::mutex mtx_;
    std::condition_variable cv_;
    Owner owner_ = Owner::NONE;
    Owner next_turn_ = Owner::NONE;
    std::thread::id llm_owner_tid_{};
    int llm_depth_ = 0;
    int llm_bubble_depth_ = 0;
    int llm_waiters_ = 0;
    int llm_bubble_waiters_ = 0;
    int vit_waiters_ = 0;
    uint64_t bubble_token_seq_ = 0;
    uint64_t active_bubble_token_ = 0;
    std::atomic<int> vit_waiters_fast_{0};
    std::atomic<int> llm_waiters_fast_{0};
    OmniHtpArbiterStats stats_{};
};

// RAII guard for LLM/Draft HTP0 operations. Reentrant on the same thread;
// always pushes a thread-local MoE bubble-yield scope (installing empty hooks
// when enable_bubble_yield is false so inner non-yieldable guards suppress any
// outer yield hooks) and drains sync_fn before the outermost release.
class OmniHtpLlmGuard {
public:
    OmniHtpLlmGuard(
            OmniHtpArbiter * arbiter,
            bool enabled,
            bool enable_bubble_yield,
            std::function<void()> sync_fn,
            std::function<void()> bubble_sync_fn = {})
        : arbiter_(arbiter)
        , sync_fn_(std::move(sync_fn))
        , moe_hook_ctx_{ arbiter, std::move(bubble_sync_fn) } {
        if (!enabled || arbiter_ == nullptr) {
            return;
        }
        arbiter_->acquire_llm();
        active_ = true;
        llama_moe_bubble_yield_hooks next_hooks{};
        if (enable_bubble_yield) {
            next_hooks.user_data    = &moe_hook_ctx_;
            next_hooks.wants_yield  = &guard_wants_yield_cb;
            next_hooks.begin_bubble = &guard_begin_bubble_cb;
            next_hooks.end_bubble   = &guard_end_bubble_cb;
        }
        prev_hooks_ = llama_moe_set_thread_bubble_yield_hooks(next_hooks);
        hooks_installed_ = true;
    }

    ~OmniHtpLlmGuard() noexcept {
        release();
    }

    void yield_if_contended() {
        if (active_ && arbiter_ != nullptr) {
            arbiter_->yield_llm_if_contended([&]() {
                if (sync_fn_) {
                    sync_fn_();
                }
            });
        }
    }

    void release() noexcept {
        if (hooks_installed_) {
            llama_moe_set_thread_bubble_yield_hooks(prev_hooks_);
            hooks_installed_ = false;
        }
        if (active_ && arbiter_ != nullptr) {
            active_ = false;
            arbiter_->release_llm([&]() {
                if (sync_fn_) {
                    sync_fn_();
                }
            });
        }
    }

    OmniHtpLlmGuard(const OmniHtpLlmGuard &) = delete;
    OmniHtpLlmGuard & operator=(const OmniHtpLlmGuard &) = delete;
    OmniHtpLlmGuard(OmniHtpLlmGuard &&) = delete;
    OmniHtpLlmGuard & operator=(OmniHtpLlmGuard &&) = delete;

private:
    struct MoEHookCtx {
        OmniHtpArbiter * arbiter = nullptr;
        std::function<void()> bubble_sync_fn;
    };

    static bool guard_wants_yield_cb(void * ud) noexcept {
        auto * ctx = static_cast<MoEHookCtx *>(ud);
        return ctx != nullptr && ctx->arbiter != nullptr && ctx->arbiter->wants_bubble_yield();
    }

    static uint64_t guard_begin_bubble_cb(
            void * ud, int32_t layer, int32_t n_experts, bool is_prefill) noexcept {
        auto * ctx = static_cast<MoEHookCtx *>(ud);
        if (ctx == nullptr || ctx->arbiter == nullptr) {
            return 0;
        }
        return ctx->arbiter->begin_llm_bubble(layer, n_experts, is_prefill, [&]() {
            if (ctx->bubble_sync_fn) {
                ctx->bubble_sync_fn();
            }
        });
    }

    static void guard_end_bubble_cb(void * ud, uint64_t token) noexcept {
        auto * ctx = static_cast<MoEHookCtx *>(ud);
        if (ctx != nullptr && ctx->arbiter != nullptr) {
            ctx->arbiter->end_llm_bubble(token);
        }
    }

    OmniHtpArbiter * arbiter_ = nullptr;
    std::function<void()> sync_fn_;
    MoEHookCtx moe_hook_ctx_{};
    llama_moe_bubble_yield_hooks prev_hooks_{};
    bool active_ = false;
    bool hooks_installed_ = false;
};
