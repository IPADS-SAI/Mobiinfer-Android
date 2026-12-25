#pragma once

#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

// Synchronization primitives for WebSocket transport lifetime and async audio
// output callbacks in the Omni backend server.
//
// Invariant:
//   - A WebSocket object lives on the handler's stack and is destroyed when
//     handle_ws_backend returns.
//   - Async callers (T2W audio_output_cb threads and HTTP /sessions/:id/close
//     request_transport_close) acquire a short-lived Lease::Guard before
//     touching the WebSocket.
//   - Before the WebSocket goes out of scope (on normal disconnect, fail_fast,
//     early return, or exception unwind), the handler calls detach_and_wait()
//     WITHOUT holding octx_mutex. Any subsequent acquire() returns null, and
//     detach_and_wait() blocks until all in-flight Lease::Guards finish.
template <typename Transport>
class WsTransportLease {
public:
    explicit WsTransportLease(Transport * ws) : ws_(ws) {}

    WsTransportLease(const WsTransportLease &) = delete;
    WsTransportLease & operator=(const WsTransportLease &) = delete;

    class Guard {
    public:
        Guard() = default;
        Guard(WsTransportLease * lease, Transport * ws) : lease_(lease), ws_(ws) {}
        Guard(const Guard &) = delete;
        Guard & operator=(const Guard &) = delete;

        Guard(Guard && other) noexcept : lease_(other.lease_), ws_(other.ws_) {
            other.lease_ = nullptr;
            other.ws_ = nullptr;
        }

        Guard & operator=(Guard && other) noexcept {
            if (this != &other) {
                release();
                lease_ = other.lease_;
                ws_ = other.ws_;
                other.lease_ = nullptr;
                other.ws_ = nullptr;
            }
            return *this;
        }

        ~Guard() { release(); }

        Transport * get() const { return ws_; }
        explicit operator bool() const { return ws_ != nullptr; }

    private:
        void release() {
            if (lease_) {
                std::lock_guard<std::mutex> lk(lease_->mtx_);
                if (--lease_->in_flight_ == 0 && lease_->detached_) {
                    lease_->cv_.notify_all();
                }
                lease_ = nullptr;
                ws_ = nullptr;
            }
        }

        WsTransportLease * lease_ = nullptr;
        Transport * ws_ = nullptr;
    };

    Guard acquire() {
        std::lock_guard<std::mutex> lk(mtx_);
        if (detached_ || ws_ == nullptr) {
            return Guard{};
        }
        ++in_flight_;
        return Guard{this, ws_};
    }

    // Prevent any new callers from obtaining the WebSocket and wait for all
    // active callers to release their guards. Safe to call multiple times.
    void detach_and_wait() {
        std::unique_lock<std::mutex> lk(mtx_);
        detached_ = true;
        ws_ = nullptr;
        cv_.wait(lk, [&]() { return in_flight_ == 0; });
    }

    bool is_detached() const {
        std::lock_guard<std::mutex> lk(mtx_);
        return detached_;
    }

private:
    mutable std::mutex mtx_;
    std::condition_variable cv_;
    Transport * ws_ = nullptr;
    bool detached_ = false;
    int in_flight_ = 0;
};

template <typename Transport>
struct WsAudioCallbackState {
    std::string session_id;
    std::string response_id;
    std::shared_ptr<WsTransportLease<Transport>> ws_lease;
    std::mutex mtx;
    std::chrono::steady_clock::time_point response_start = std::chrono::steady_clock::now();
    bool accumulate = false;
    std::vector<float> accum;
    bool emitted_audio = false;
    bool detached = false;

    void detach() {
        std::lock_guard<std::mutex> lk(mtx);
        detached = true;
        accumulate = false;
        accum.clear();
    }

    // Handle an audio chunk from a T2W thread. If accumulating (non-streaming),
    // appends PCM to `accum`. Otherwise acquires a transport lease and invokes
    // `send_fn(ws, session_id, response_id, response_start)` if still open.
    template <typename SendFn>
    void on_audio_chunk(const float * samples, int n_samples, SendFn && send_fn) {
        if (samples == nullptr || n_samples <= 0) {
            return;
        }

        std::string resp_id;
        std::chrono::steady_clock::time_point resp_start;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (detached) {
                return;
            }
            if (accumulate) {
                accum.insert(accum.end(), samples, samples + n_samples);
                return;
            }
            resp_id = response_id;
            resp_start = response_start;
        }

        if (!ws_lease) {
            return;
        }
        auto guard = ws_lease->acquire();
        if (!guard || !guard.get()->is_open()) {
            return;
        }

        {
            std::lock_guard<std::mutex> lk(mtx);
            if (detached) {
                return;
            }
            emitted_audio = true;
        }

        send_fn(*guard.get(), session_id, resp_id, resp_start);
    }
};
