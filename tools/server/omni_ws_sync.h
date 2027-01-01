#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

// RAII scope guard that unconditionally marks a text-stream queue as done and
// wakes all waiters on scope exit (normal return, early false return, or
// exception unwind), preventing consumer loops holding octx_mutex from hanging.
struct OmniTextDoneGuard {
    std::mutex & mtx;
    std::condition_variable & cv;
    bool & done_flag;

    OmniTextDoneGuard(std::mutex & m, std::condition_variable & c, bool & done)
        : mtx(m), cv(c), done_flag(done) {}

    OmniTextDoneGuard(const OmniTextDoneGuard &) = delete;
    OmniTextDoneGuard & operator=(const OmniTextDoneGuard &) = delete;

    ~OmniTextDoneGuard() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            done_flag = true;
        }
        cv.notify_all();
    }
};

// Shared SSE/text-queue pump loop used by /v1/stream/decode and unit tests.
// Drains fragments until text_done_flag is set; checks is_writable() both when
// emitting fragments and on idle wakeups so a client disconnecting before the
// first token promptly triggers break_event instead of deadlocking octx_mutex.
template <typename EmitFn, typename IsWritableFn>
inline bool pump_omni_text_stream(
        std::mutex & text_mtx,
        std::condition_variable & text_cv,
        std::deque<std::string> & text_queue,
        bool & text_done_flag,
        std::atomic<bool> & break_event,
        EmitFn && emit_fragment,
        IsWritableFn && is_writable,
        std::chrono::milliseconds poll_interval = std::chrono::milliseconds(200)) {
    while (true) {
        std::unique_lock<std::mutex> lk(text_mtx);
        text_cv.wait_for(lk, poll_interval, [&]() {
            return !text_queue.empty() || text_done_flag;
        });

        while (!text_queue.empty()) {
            std::string frag = std::move(text_queue.front());
            text_queue.pop_front();
            lk.unlock();

            if (!emit_fragment(frag)) {
                break_event.store(true);
                return false;
            }
            lk.lock();
        }

        if (text_done_flag) {
            return true;
        }

        lk.unlock();
        if (!is_writable()) {
            break_event.store(true);
            return false;
        }
    }
}

// A timeout lets the WebSocket handler poll for cancellation. Return false
// only when the producer is done and no fragment remains to be delivered.
inline bool poll_omni_ws_fragment(
        std::mutex & mtx, std::condition_variable & cv,
        std::deque<std::string> & queue, const bool & done, std::string & frag) {
    std::unique_lock<std::mutex> lock(mtx);
    cv.wait_for(lock, std::chrono::milliseconds(200), [&]() {
        return !queue.empty() || done;
    });
    if (queue.empty()) {
        frag.clear();
        return !done;
    }
    frag = std::move(queue.front());
    queue.pop_front();
    return true;
}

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
    uint64_t response_generation = 0;
    std::shared_ptr<WsTransportLease<Transport>> ws_lease;
    std::mutex mtx;
    std::chrono::steady_clock::time_point response_start = std::chrono::steady_clock::now();
    bool accumulate = false;
    std::vector<float> accum;
    bool emitted_audio = false;
    bool detached = false;

    void begin_response(std::string id, uint64_t generation, std::chrono::steady_clock::time_point start) {
        std::lock_guard<std::mutex> lk(mtx);
        response_id = std::move(id);
        response_generation = generation;
        response_start = start;
        accumulate = false;
        accum.clear();
        emitted_audio = false;
    }

    template <typename AdvanceGeneration>
    void transition_response(Transport & transport, std::string id,
                             std::chrono::steady_clock::time_point start, AdvanceGeneration advance) {
        transport.with_write_lock([&] { begin_response(std::move(id), advance(), start); });
    }

    void detach() {
        std::lock_guard<std::mutex> lk(mtx);
        detached = true;
        accumulate = false;
        accum.clear();
    }

    // Handle an audio chunk from a T2W thread. If accumulating (non-streaming),
    // appends PCM to `accum`. Otherwise acquires a transport lease and invokes
    // send_fn with a predicate to run at the transport's serialized write boundary.
    template <typename IsCurrent, typename SendFn>
    void on_audio_chunk(const float * samples, int n_samples, uint64_t generation,
                        IsCurrent && is_current, SendFn && send_fn) {
        if (samples == nullptr || n_samples <= 0) {
            return;
        }

        std::string resp_id;
        std::chrono::steady_clock::time_point resp_start;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (detached || generation != response_generation || !is_current(generation)) {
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

        const auto accept_write = [&] {
            std::lock_guard<std::mutex> lk(mtx);
            // A full-duplex tick changes response_id but keeps the generation of
            // continuing speech, so PCM already in flight stays deliverable. It is
            // still sent under its original id and does not mark the new response.
            // Replacement turns, barge-in and stop advance the generation.
            if (detached || generation != response_generation || !is_current(generation)) {
                return false;
            }
            emitted_audio = emitted_audio || response_id == resp_id;
            return true;
        };
        send_fn(*guard.get(), session_id, resp_id, resp_start, accept_write);
    }
};
