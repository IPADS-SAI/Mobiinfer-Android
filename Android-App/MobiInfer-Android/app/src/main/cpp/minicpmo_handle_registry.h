#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace mobiinfer {

// Thread-safe handle registry pinning live native MiniCPM-o handles via
// std::shared_ptr so concurrent JNI calls (pushUnit, pollResult, bargeIn,
// peekLiveText, requestStop, cancelTranscribe, perfStats) can never dereference
// freed handle memory even when racing nativeFree.
//
// Lock ordering (strictly acyclic):
//   1. registry.mtx_ (leaf lookup/insert/erase; never calls into handle locks)
//   2. handle->mtx (outer exclusive operation lock)
//   3. handle->ctx_rw_mtx (shared for concurrent duplex ops including bargeIn,
//      pushUnit, pollResult, peekLiveText, enableVision, perfStats; unique for
//      lifecycle transitions: duplexBegin, duplexEnd, reset, decode, free)
//   4. handle->stop_signal_mtx / handle->peek_mtx / handle->duplex_stage_mtx (leaf locks)
template <typename HandleT>
class MiniCpmOHandleRegistry {
public:
    int64_t publish(std::shared_ptr<HandleT> handle) {
        if (!handle) {
            return 0;
        }
        const int64_t id = reinterpret_cast<int64_t>(handle.get());
        std::lock_guard<std::mutex> lock(mtx_);
        live_.emplace(id, std::move(handle));
        return id;
    }

    std::shared_ptr<HandleT> acquire(int64_t id) const {
        if (id == 0) {
            return nullptr;
        }
        std::lock_guard<std::mutex> lock(mtx_);
        const auto it = live_.find(id);
        return (it != live_.end()) ? it->second : nullptr;
    }

    // Atomically unpublishes `id` so no new caller can acquire it, returning
    // the sole registry reference (or nullptr if already retired).
    std::shared_ptr<HandleT> retire(int64_t id) {
        if (id == 0) {
            return nullptr;
        }
        std::lock_guard<std::mutex> lock(mtx_);
        const auto it = live_.find(id);
        if (it == live_.end()) {
            return nullptr;
        }
        std::shared_ptr<HandleT> removed = std::move(it->second);
        live_.erase(it);
        return removed;
    }

    size_t size() const {
        std::lock_guard<std::mutex> lock(mtx_);
        return live_.size();
    }

private:
    mutable std::mutex mtx_;
    std::unordered_map<int64_t, std::shared_ptr<HandleT>> live_;
};

} // namespace mobiinfer
