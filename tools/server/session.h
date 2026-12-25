#pragma once

#include <string>
#include <string_view>
#include <memory>
#include <mutex>
#include <functional>

struct omni_context;

// Wrap a heap-allocated omni_context returned by omni_init() in a shared_ptr
// whose custom deleter invokes omni_free().
std::shared_ptr<omni_context> wrap_omni_context(omni_context * raw);

enum class SessionMode {
    FULL_DUPLEX,
    TURN_BASED,
};

enum class SessionState {
    UNINITIALIZED,
    ACTIVE,
    CLOSED,
};

struct OmniSession {
    std::string session_id;
    SessionState state = SessionState::UNINITIALIZED;
    SessionMode mode = SessionMode::FULL_DUPLEX;
    std::shared_ptr<omni_context> octx;
    double created_at = 0.0;
    std::function<void()> close_ws;
};

// SessionManager — manages the single active backend session.
// Protocol constraint: at most one active session per backend.
class SessionManager {
public:
    ~SessionManager();

    // Allocate a new session (UNINITIALIZED state). Returns session_id.
    // Fails if an active session already exists.
    std::string allocate();

    // Activate a session after successful init. Retains a shared reference to octx.
    bool activate(const std::string & session_id, std::shared_ptr<omni_context> octx);

    // Thread-safe session queries (never expose raw OmniSession * past mtx_).
    bool has_session(const std::string & session_id) const;
    bool is_active(const std::string & session_id) const;
    std::shared_ptr<omni_context> get_active_octx(const std::string & session_id) const;

    // Register/clear/trigger transport close without holding the manager lock
    // while invoking the callback.
    void set_close_callback(const std::string & session_id, std::function<void()> cb);
    void clear_close_callback(const std::string & session_id);
    void request_transport_close(const std::string & session_id);

    // Close and forget a session. Drops session's shared_ptr<omni_context>
    // outside mtx_.
    void close(const std::string & session_id);

    // Handle WS disconnect — auto-close active session.
    void on_disconnect();

    // Check if an ACTIVE session exists (already activated).
    bool has_active() const;

    // Check if any non-CLOSED session exists (UNINITIALIZED or ACTIVE),
    // closing the race window between allocate() and activate().
    bool has_live_session() const;

    // Close all sessions (shutdown cleanup).
    void shutdown();

private:
    mutable std::mutex mtx_;
    std::unique_ptr<OmniSession> active_;
    std::string generate_uuid();
};
