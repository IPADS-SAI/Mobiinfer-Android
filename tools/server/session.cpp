#include "session.h"
#include "omni.h"

#include <random>
#include <sstream>
#include <iomanip>
#include <chrono>

std::shared_ptr<omni_context> wrap_omni_context(omni_context * raw) {
    return std::shared_ptr<omni_context>(raw, [](omni_context * p) {
        if (p) {
            omni_free(p);
        }
    });
}

SessionManager::~SessionManager() {
    shutdown();
}

static double now_seconds() {
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()
    ).count();
}

std::string SessionManager::generate_uuid() {
    thread_local std::mt19937_64 gen([]() {
        std::random_device rd;
        return (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    }());
    std::uniform_int_distribution<uint64_t> dist;

    uint64_t a = dist(gen);
    uint64_t b = dist(gen);

    std::ostringstream oss;
    oss << std::hex << std::setfill('0')
        << std::setw(16) << a
        << std::setw(16) << b;
    return oss.str();
}

std::string SessionManager::allocate() {
    std::lock_guard<std::mutex> lock(mtx_);

    if (active_ && active_->state != SessionState::CLOSED) {
        return ""; // fail-fast: only one active session
    }

    auto session = std::make_unique<OmniSession>();
    session->session_id = generate_uuid();
    session->state = SessionState::UNINITIALIZED;
    session->created_at = now_seconds();

    std::string id = session->session_id;
    active_ = std::move(session);
    return id;
}

bool SessionManager::activate(const std::string & session_id, std::shared_ptr<omni_context> octx,
                              std::function<void()> close_ws) {
    std::lock_guard<std::mutex> lock(mtx_);

    if (!active_ || active_->session_id != session_id) {
        return false;
    }
    if (active_->state != SessionState::UNINITIALIZED) {
        return false; // already active or closed
    }

    active_->close_ws = std::move(close_ws);
    active_->octx = std::move(octx);
    active_->state = SessionState::ACTIVE;
    return true;
}

bool SessionManager::has_session(const std::string & session_id) const {
    std::lock_guard<std::mutex> lock(mtx_);
    return active_ && active_->session_id == session_id && active_->state != SessionState::CLOSED;
}

bool SessionManager::is_active(const std::string & session_id) const {
    std::lock_guard<std::mutex> lock(mtx_);
    return active_ && active_->session_id == session_id && active_->state == SessionState::ACTIVE;
}

std::shared_ptr<omni_context> SessionManager::get_active_octx(const std::string & session_id) const {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!active_ || active_->session_id != session_id || active_->state != SessionState::ACTIVE) {
        return nullptr;
    }
    return active_->octx;
}

void SessionManager::set_close_callback(const std::string & session_id, std::function<void()> cb) {
    std::function<void()> old_cb;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        if (!active_ || active_->session_id != session_id) {
            return;
        }
        old_cb = std::move(active_->close_ws);
        active_->close_ws = std::move(cb);
    }
}

void SessionManager::clear_close_callback(const std::string & session_id) {
    set_close_callback(session_id, nullptr);
}

void SessionManager::request_transport_close(const std::string & session_id) {
    std::function<void()> close_ws;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        if (!active_ || active_->session_id != session_id) {
            return;
        }
        close_ws = active_->close_ws;
    }

    if (close_ws) {
        close_ws();
    }
}

bool SessionManager::request_stop(const std::string & session_id) {
    {
        std::lock_guard<std::mutex> lock(mtx_);
        if (!active_ || active_->session_id != session_id || !active_->octx) {
            return false;
        }
        if (active_->state == SessionState::CLOSING) {
            return true;
        }
        if (active_->state != SessionState::ACTIVE) {
            return false;
        }
        // A shared_ptr preserves lifetime, but the same context can later
        // back a different session. Publish cancellation with the id check.
        active_->state = SessionState::CLOSING;
        active_->octx->session_stop_event.store(true);
        active_->octx->break_event.store(true);
    }
    request_transport_close(session_id);
    return true;
}

bool SessionManager::wait_closed(const std::string & session_id, std::chrono::milliseconds timeout) {
    std::unique_lock<std::mutex> lock(mtx_);
    return closed_cv_.wait_for(lock, timeout, [&]() {
        return !active_ || active_->session_id != session_id;
    });
}

void SessionManager::close(const std::string & session_id) {
    std::unique_ptr<OmniSession> to_free;
    {
        std::lock_guard<std::mutex> lock(mtx_);

        if (!active_ || active_->session_id != session_id) {
            return; // not found — caller gets 404
        }

        if (active_->state == SessionState::ACTIVE) {
            active_->state = SessionState::CLOSED;
        }

        to_free = std::move(active_);
    }

    closed_cv_.notify_all();
    // Drop to_free (and any final omni_context ownership) outside mtx_.
    to_free.reset();
}

void SessionManager::on_disconnect() {
    std::unique_ptr<OmniSession> to_free;
    {
        std::lock_guard<std::mutex> lock(mtx_);

        if (!active_ || active_->state == SessionState::CLOSED) {
            return;
        }

        active_->state = SessionState::CLOSED;
        to_free = std::move(active_);
    }

    closed_cv_.notify_all();
    to_free.reset();
}

bool SessionManager::has_active() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return active_ && active_->state == SessionState::ACTIVE;
}

bool SessionManager::has_live_session() const {
    std::lock_guard<std::mutex> lock(mtx_);
    return active_ && active_->state != SessionState::CLOSED;
}

void SessionManager::shutdown() {
    std::unique_ptr<OmniSession> to_free;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        to_free = std::move(active_);
    }

    closed_cv_.notify_all();
    to_free.reset();
}
