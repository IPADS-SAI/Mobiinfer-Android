// Host regression test for P1-4: verifies server_http_context::stop() +
// server_response::wakeup() promptly unblock and join the HTTP listener thread
// even when external clients stall on TCP reads, TCP writes, or long polling
// waits inside server_response_reader::next().

#include "common.h"
#include "server-context-impl.h"
#include "server-http.h"
#include "server-queue.h"
#include "server-task.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <thread>

namespace {

int g_passed = 0;
int g_failed = 0;

#define CHECK(cond) do { \
    if (cond) { \
        ++g_passed; \
    } else { \
        ++g_failed; \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
    } \
} while (0)

int connect_loopback(int port) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        return -1;
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

bool send_all(int fd, const std::string & data) {
#ifdef MSG_NOSIGNAL
    constexpr int send_flags = MSG_NOSIGNAL;
#else
    constexpr int send_flags = 0;
#endif
    size_t sent = 0;
    while (sent < data.size()) {
        const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, send_flags);
        if (n <= 0) {
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool wait_for_flag(const std::atomic<bool> & flag, int timeout_ms) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (!flag.load(std::memory_order_acquire)) {
        if (std::chrono::steady_clock::now() >= deadline) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return true;
}

// 1. Stalled TCP request body (client announces Content-Length: 1MB and sends
// nothing while timeout_read=30s): stop()+join() must complete in < 1s.
void test_stop_unblocks_stalled_request_body_client() {
    common_params params;
    params.hostname = "127.0.0.1";
    params.port = 0;
    params.ui = false;
    params.n_threads_http = 2;
    params.timeout_read = 30;
    params.timeout_write = 60;

    server_http_context http;
    CHECK(http.init(params, /*loopback_only=*/true, /*mobile_embedded=*/true));
    http.post("/v1/chat/completions", [](const server_http_req &) -> server_http_res_ptr {
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = "{}";
        return res;
    });
    http.is_ready.store(true);
    CHECK(http.start());

    const int client_fd = connect_loopback(http.port);
    CHECK(client_fd >= 0);
    if (client_fd >= 0) {
        const std::string partial_req =
            "POST /v1/chat/completions HTTP/1.1\r\n"
            "Host: 127.0.0.1:" + std::to_string(http.port) + "\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: 1048576\r\n\r\n";
        CHECK(send_all(client_fd, partial_req));
        // Give httplib worker thread time to enter read_content() on client_fd.
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    const auto t0 = std::chrono::steady_clock::now();
    http.stop();
    if (http.thread.joinable()) {
        http.thread.join();
    }
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    if (client_fd >= 0) {
        ::close(client_fd);
    }
    CHECK(elapsed_ms < 1500);
}

// 2. Streaming handler blocked in server_response_reader::next(req.should_stop)
// with a 10s polling interval: http.stop() + queue_results.wakeup() must wake
// the handler, post SERVER_TASK_TYPE_CANCEL via ~server_response_reader(), and
// finish thread.join() in < 1s.
void test_stop_and_wakeup_unblock_streaming_reader_and_cancel_task() {
    server_queue queue_tasks;
    server_response queue_results;

    std::atomic<int> cancelled_task_id{-1};
    queue_tasks.on_new_task([&](server_task && task) {
        if (task.type == SERVER_TASK_TYPE_CANCEL) {
            cancelled_task_id.store(task.id_target, std::memory_order_release);
        }
    });
    queue_tasks.on_update_slots([]() {});
    std::thread worker([&]() {
        queue_tasks.start_loop(-1);
    });

    common_params params;
    params.hostname = "127.0.0.1";
    params.port = 0;
    params.ui = false;
    params.n_threads_http = 2;
    params.timeout_read = 30;
    params.timeout_write = 60;

    std::atomic<bool> in_stream_wait{false};
    std::atomic<int> posted_task_id{-1};

    server_http_context http;
    CHECK(http.init(params, /*loopback_only=*/true, /*mobile_embedded=*/true));
    http.post("/v1/chat/completions", [&](const server_http_req & req) -> server_http_res_ptr {
        auto rd = std::make_shared<server_response_reader>(queue_tasks, queue_results, /*polling_interval_seconds=*/10);
        server_task task(SERVER_TASK_TYPE_COMPLETION);
        task.id = rd->get_new_id();
        posted_task_id.store(task.id, std::memory_order_release);
        rd->post_task(std::move(task));

        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->content_type = "text/event-stream";
        res->next = [rd, should_stop = req.should_stop, &in_stream_wait](std::string & output) mutable -> bool {
            in_stream_wait.store(true, std::memory_order_release);
            auto next_res = rd->next(should_stop);
            if (!next_res) {
                return false;
            }
            output = "data: {}\n\n";
            return true;
        };
        return res;
    });
    http.is_ready.store(true);
    CHECK(http.start());

    const int client_fd = connect_loopback(http.port);
    CHECK(client_fd >= 0);
    if (client_fd >= 0) {
        const std::string req_str =
            "POST /v1/chat/completions HTTP/1.1\r\n"
            "Host: 127.0.0.1:" + std::to_string(http.port) + "\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: 2\r\n\r\n{}";
        CHECK(send_all(client_fd, req_str));
    }

    CHECK(wait_for_flag(in_stream_wait, 2000));
    std::this_thread::sleep_for(std::chrono::milliseconds(20));

    const auto t0 = std::chrono::steady_clock::now();
    http.stop();
    queue_results.wakeup();
    if (http.thread.joinable()) {
        http.thread.join();
    }
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();

    if (client_fd >= 0) {
        ::close(client_fd);
    }

    // Wait briefly for worker loop to process the posted SERVER_TASK_TYPE_CANCEL.
    const auto cancel_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1000);
    while (cancelled_task_id.load(std::memory_order_acquire) < 0 &&
           std::chrono::steady_clock::now() < cancel_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    queue_tasks.terminate();
    if (worker.joinable()) {
        worker.join();
    }

    CHECK(elapsed_ms < 1500);
    CHECK(posted_task_id.load(std::memory_order_acquire) >= 0);
    CHECK(cancelled_task_id.load(std::memory_order_acquire) == posted_task_id.load(std::memory_order_acquire));
}

// 3. Stalled slow-reader streaming client (stops reading while server pushes
// large SSE chunks with timeout_write=60s): stop()+join() must finish in < 1s.
void test_stop_unblocks_stalled_slow_reader_stream() {
    common_params params;
    params.hostname = "127.0.0.1";
    params.port = 0;
    params.ui = false;
    params.n_threads_http = 2;
    params.timeout_read = 30;
    params.timeout_write = 60;

    std::atomic<int> chunks_written{0};
    server_http_context http;
    CHECK(http.init(params, /*loopback_only=*/true, /*mobile_embedded=*/true));
    http.post("/v1/chat/completions", [&](const server_http_req & req) -> server_http_res_ptr {
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->content_type = "text/event-stream";
        res->next = [should_stop = req.should_stop, &chunks_written](std::string & output) -> bool {
            if (should_stop && should_stop()) {
                return false;
            }
            chunks_written.fetch_add(1, std::memory_order_acq_rel);
            output.assign(65536, 'x');
            return true;
        };
        return res;
    });
    http.is_ready.store(true);
    CHECK(http.start());

    const int client_fd = connect_loopback(http.port);
    CHECK(client_fd >= 0);
    if (client_fd >= 0) {
        // Shrink client receive buffer so server fills TCP send buffer rapidly and blocks in write/wait_writable.
        int rcvbuf = 4096;
        ::setsockopt(client_fd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof(rcvbuf));
        const std::string req_str =
            "POST /v1/chat/completions HTTP/1.1\r\n"
            "Host: 127.0.0.1:" + std::to_string(http.port) + "\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: 2\r\n\r\n{}";
        CHECK(send_all(client_fd, req_str));
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
    while (chunks_written.load(std::memory_order_acquire) < 1 &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    // Let the server saturate the peer receive/send TCP buffers and enter blocking write.
    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    const auto t0 = std::chrono::steady_clock::now();
    http.stop();
    if (http.thread.joinable()) {
        http.thread.join();
    }
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    if (client_fd >= 0) {
        ::close(client_fd);
    }

    CHECK(chunks_written.load(std::memory_order_acquire) >= 1);
    CHECK(elapsed_ms < 1500);
}

// 4. Lost-wakeup regression: wakeup() occurring after get_wakeup_gen() and
// before recv_with_timeout() must return nullptr immediately instead of
// sleeping for the full timeout window.
void test_recv_with_timeout_handles_wakeup_before_wait() {
    server_response queue_results;
    const std::unordered_set<int> id_tasks = { 77 };
    const uint64_t gen = queue_results.get_wakeup_gen();
    queue_results.wakeup();

    const auto t0 = std::chrono::steady_clock::now();
    auto res = queue_results.recv_with_timeout(id_tasks, /*timeout=*/10, &gen);
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();

    CHECK(res == nullptr);
    CHECK(elapsed_ms < 500);
}

void test_reader_idle_timeout_keeps_waiting_task() {
    server_queue tasks;
    server_response results;
    server_response_reader reader(tasks, results, /*polling_interval_seconds=*/10);
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    const int task_id = reader.get_new_id();
    task.id = task_id;
    reader.post_task(std::move(task));

    const auto start = std::chrono::steady_clock::now();
    CHECK(reader.next([] { return false; }, /*max_wait_seconds=*/1) == nullptr);
    const auto wait = std::chrono::steady_clock::now() - start;
    CHECK(wait >= std::chrono::milliseconds(900) && wait < std::chrono::seconds(5));
    CHECK(reader.has_next());

    auto result = std::make_unique<server_task_result_error>();
    result->id = task_id;
    results.send(std::move(result));
    const auto next = reader.next([] { return false; }, /*max_wait_seconds=*/1);
    CHECK(next && next->id == task_id && next->is_error());
}

// An unrelated result must not restart the inner condition-variable timer.
// An explicit wakeup without cancellation must not restart next()'s outer timer.
void test_reader_deadline_survives_notification(bool explicit_wakeup) {
    server_queue tasks;
    server_response results;
    server_response_reader reader(tasks, results, /*polling_interval_seconds=*/1);
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    const int task_id = reader.get_new_id();
    const int other_id = reader.get_new_id();
    task.id = task_id;
    reader.post_task(std::move(task));
    results.add_waiting_task_id(other_id);

    std::thread producer([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(700));
        if (explicit_wakeup) {
            results.wakeup();
        } else {
            auto other = std::make_unique<server_task_result_error>();
            other->id = other_id;
            results.send(std::move(other));
        }
        // A real result arrives after the original deadline, before a restarted one.
        std::this_thread::sleep_for(std::chrono::milliseconds(650));
        auto own = std::make_unique<server_task_result_error>();
        own->id = task_id;
        results.send(std::move(own));
    });
    const auto first = reader.next([] { return false; }, /*max_wait_seconds=*/1);
    producer.join();
    CHECK(first == nullptr);
    CHECK(reader.has_next());
    if (reader.has_next()) {
        const auto late = reader.next([] { return false; }, /*max_wait_seconds=*/1);
        CHECK(late && late->id == task_id && late->is_error());
    }
    if (!explicit_wakeup) {
        const auto other = results.recv_with_timeout({other_id}, /*timeout=*/1);
        CHECK(other && other->id == other_id);
    }
    results.remove_waiting_task_id(other_id);
}

// Calling terminate_locked() from inside on_sleeping_state(false) (where start_loop()
// already holds mutex_tasks) must not self-deadlock, must wake wait_until_no_sleep(),
// and must exit start_loop() without invoking on_new_task/on_update_slots.
void test_terminate_locked_from_sleep_exit_callback() {
    server_queue queue_tasks;
    server_response queue_results;

    std::atomic<bool> entered_sleep{false};
    std::atomic<bool> sleep_exit_failed{false};
    std::atomic<int>  new_task_after_fail{0};
    std::atomic<int>  update_slots_after_fail{0};

    queue_tasks.on_new_task([&](server_task &&) {
        if (sleep_exit_failed.load(std::memory_order_acquire)) {
            new_task_after_fail.fetch_add(1, std::memory_order_relaxed);
        }
    });
    queue_tasks.on_update_slots([&]() {
        if (sleep_exit_failed.load(std::memory_order_acquire)) {
            update_slots_after_fail.fetch_add(1, std::memory_order_relaxed);
        }
    });
    queue_tasks.on_sleeping_state([&](bool is_sleeping) {
        if (is_sleeping) {
            entered_sleep.store(true, std::memory_order_release);
        } else {
            sleep_exit_failed.store(true, std::memory_order_release);
            queue_tasks.terminate_locked();
            queue_results.wakeup();
        }
    });

    std::thread worker([&]() {
        queue_tasks.start_loop(/*idle_sleep_ms=*/10);
    });

    CHECK(wait_for_flag(entered_sleep, 2000));

    const auto t0 = std::chrono::steady_clock::now();
    queue_tasks.wait_until_no_sleep();
    if (worker.joinable()) {
        worker.join();
    }
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();

    CHECK(sleep_exit_failed.load(std::memory_order_acquire));
    CHECK(queue_tasks.is_terminated());
    CHECK(new_task_after_fail.load(std::memory_order_relaxed) == 0);
    CHECK(update_slots_after_fail.load(std::memory_order_relaxed) == 0);
    CHECK(elapsed_ms < 1500);
}

// A handler that has passed the sleep gate (server_res_generator constructed)
// may still render the chat template and tokenize with ctx_server's vocab
// before it posts a task. start_loop() must not enter the idle sleep state
// (which frees the model and vocab) while such a handler is in flight.
void test_idle_sleep_waits_for_admitted_handler() {
    server_queue queue_tasks;
    server_response queue_results;

    std::atomic<bool> in_handler{false};
    std::atomic<int>  sleeps{0};
    std::atomic<int>  sleeps_during_handler{0};

    queue_tasks.on_new_task([](server_task &&) {});
    queue_tasks.on_update_slots([]() {});
    queue_tasks.on_sleeping_state([&](bool is_sleeping) {
        if (is_sleeping) {
            if (in_handler.load(std::memory_order_acquire)) {
                sleeps_during_handler.fetch_add(1, std::memory_order_relaxed);
            }
            sleeps.fetch_add(1, std::memory_order_release);
        }
    });

    std::thread worker;
    {
        // What every non-bypass route does first (server_routes::create_response()).
        // Admit the handler before the loop starts so the whole idle interval
        // elapses while it is in flight.
        server_res_generator res(queue_tasks, queue_results, /*sleep_idle_seconds=*/1);
        in_handler.store(true, std::memory_order_release);
        worker = std::thread([&]() {
            queue_tasks.start_loop(/*idle_sleep_ms=*/100);
        });
        // Simulated template rendering + tokenization that outlasts the idle
        // timeout and at least two of the loop's one-second sleep checks.
        std::this_thread::sleep_for(std::chrono::milliseconds(2500));
        in_handler.store(false, std::memory_order_release);
    }
    CHECK(sleeps_during_handler.load(std::memory_order_relaxed) == 0);

    // Once the handler is gone the server must still go idle.
    const int64_t t0 = ggml_time_ms();
    while (sleeps.load(std::memory_order_acquire) == 0 && ggml_time_ms() - t0 < 3000) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(sleeps.load(std::memory_order_acquire) > 0);

    queue_tasks.terminate();
    worker.join();
}

} // namespace

int main() {
    std::signal(SIGPIPE, SIG_IGN);
    test_stop_unblocks_stalled_request_body_client();
    test_stop_and_wakeup_unblock_streaming_reader_and_cancel_task();
    test_stop_unblocks_stalled_slow_reader_stream();
    test_recv_with_timeout_handles_wakeup_before_wait();
    test_reader_idle_timeout_keeps_waiting_task();
    test_reader_deadline_survives_notification(false);
    test_reader_deadline_survives_notification(true);
    test_terminate_locked_from_sleep_exit_callback();
    test_idle_sleep_waits_for_admitted_handler();

    std::printf("test-server-http-stop: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
