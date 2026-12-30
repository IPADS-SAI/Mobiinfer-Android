#pragma once

#include "llama-moe-yield.h"
#include "ggml-backend.h"

#include <cstdint>

namespace llama_moe_detail {

// Defined in src/llama-moe-slot-process.cpp so all MoE runtime translation units
// share one thread-local hook slot and Stage-2 suppression flag.
LLAMA_API llama_moe_bubble_yield_hooks get_thread_bubble_yield_hooks() noexcept;
LLAMA_API bool is_stage2_miss_active() noexcept;
LLAMA_API bool set_stage2_miss_active(bool active) noexcept;

// Suppresses cooperative bubble yield while executing inside Stage-2 on_miss,
// where the backend session holds live in-graph state on the calling thread.
class scoped_stage2_miss_suppress {
public:
    scoped_stage2_miss_suppress() noexcept
        : prev_(set_stage2_miss_active(true)) {}

    ~scoped_stage2_miss_suppress() noexcept {
        set_stage2_miss_active(prev_);
    }

    scoped_stage2_miss_suppress(const scoped_stage2_miss_suppress &) = delete;
    scoped_stage2_miss_suppress & operator=(const scoped_stage2_miss_suppress &) = delete;

private:
    bool prev_ = false;
};

inline bool bubble_yield_wanted() noexcept {
    if (is_stage2_miss_active()) {
        return false;
    }
    const auto hooks = get_thread_bubble_yield_hooks();
    return hooks.wants_yield != nullptr &&
           hooks.begin_bubble != nullptr &&
           hooks.end_bubble != nullptr &&
           hooks.wants_yield(hooks.user_data);
}

// RAII scope that yields the shared accelerator baton across a host-only MoE
// I/O bubble and unconditionally re-acquires it before returning or unwinding.
class moe_bubble_yield_guard {
public:
    moe_bubble_yield_guard(int32_t layer, int32_t n_experts, bool is_prefill, bool allow = true) noexcept {
        if (!allow || n_experts <= 0 || is_stage2_miss_active()) {
            return;
        }
        const auto h = get_thread_bubble_yield_hooks();
        if (!h.wants_yield || !h.begin_bubble || !h.end_bubble) {
            return;
        }
        if (!h.wants_yield(h.user_data)) {
            return;
        }
        const uint64_t tok = h.begin_bubble(h.user_data, layer, n_experts, is_prefill);
        if (tok != 0) {
            hooks_ = h;
            token_ = tok;
        }
    }

    ~moe_bubble_yield_guard() noexcept {
        end();
    }

    void end() noexcept {
        if (token_ != 0 && hooks_.end_bubble != nullptr) {
            const uint64_t tok = token_;
            token_ = 0;
            hooks_.end_bubble(hooks_.user_data, tok);
        }
    }

    bool yielded() const noexcept {
        return token_ != 0;
    }

    moe_bubble_yield_guard(const moe_bubble_yield_guard &) = delete;
    moe_bubble_yield_guard & operator=(const moe_bubble_yield_guard &) = delete;

private:
    llama_moe_bubble_yield_hooks hooks_{};
    uint64_t token_ = 0;
};

// Returns true iff install_pending() for (state, window_mode) performs pure
// storage/host-RAM writes without invoking backend upload or DSP sync calls.
template <typename Impl, typename LayerState>
inline bool can_yield_during_install(
        const Impl & rt,
        const LayerState & state,
        int layer,
        bool window_mode) noexcept {
    if (rt.direct_buft != nullptr) {
        return false;
    }
    if (!window_mode && rt.pf_shared_routes_active) {
        return false;
    }
    if (window_mode && const_cast<Impl &>(rt).k8_view_live((size_t) layer)) {
        return false;
    }
    const auto & tiled = window_mode ? state.dec_tiled : state.tiled;
    if (tiled.stride > 0) {
        return true;
    }
    const auto & bindings = (window_mode && !state.dec_bindings.empty())
        ? state.dec_bindings
        : state.bindings;
    if (bindings.empty()) {
        return false;
    }
    for (const auto & b : bindings) {
        if (!b.tensor || !b.tensor->buffer || !b.tensor->data) {
            return false;
        }
        if (!ggml_backend_buffer_is_host_addressable(b.tensor->buffer)) {
            return false;
        }
        auto * buft = ggml_backend_buffer_get_type(b.tensor->buffer);
        auto * dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
        auto * reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg && ggml_backend_reg_get_proc_address(reg, "ggml_backend_upload_moe_expert") != nullptr) {
            return false;
        }
    }
    return true;
}

} // namespace llama_moe_detail
