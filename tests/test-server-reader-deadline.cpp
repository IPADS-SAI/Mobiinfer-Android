// server_response_reader::next(should_stop, deadline) bounds how long it waits. It must never
// drop a result it has already taken off the response queue, even if the deadline passes
// while it is receiving. The streaming route reads media chats that request progress with a
// 15 s keepalive deadline; a received final result that was dropped left has_next() true, so
// the stream only sent ": keepalive" until the client gave up.
//
// The reader's clock_now hook places the deadline between the checks before and after the
// receive, so every case is deterministic.

#include "server-queue.h"
#include "server-task.h"

#include <chrono>
#include <cstdio>
#include <memory>
#include <string>

using clk = std::chrono::steady_clock;

static int g_failures = 0;

#define CHECK_MSG(cond, ...)                              \
    do {                                                  \
        if (!(cond)) {                                    \
            std::fprintf(stderr, "FAIL: " __VA_ARGS__);   \
            std::fprintf(stderr, "\n");                   \
            ++g_failures;                                 \
        }                                                 \
    } while (0)

// Reports a time just before `deadline` on the first read (the check before the receive)
// and `deadline` itself afterwards, i.e. the deadline expires during the receive.
static void expire_during_receive(server_response_reader & reader, clk::time_point deadline) {
    auto reads = std::make_shared<int>(0);
    reader.clock_now = [reads, deadline]() {
        return ++*reads == 1 ? deadline - std::chrono::milliseconds(1) : deadline;
    };
}

enum class result_kind { partial, final, error };

static const char * kind_name(result_kind k) {
    return k == result_kind::partial ? "partial" : k == result_kind::final ? "final" : "error";
}

static void test_received_result_survives_deadline(result_kind kind) {
    server_queue           tasks;
    server_response        results;
    server_response_reader reader(tasks, results, /*polling_interval_seconds=*/10);
    server_task            task(SERVER_TASK_TYPE_COMPLETION);
    const int              id = task.id = reader.get_new_id();
    reader.post_task(std::move(task));

    server_task_result_ptr reply;
    if (kind == result_kind::partial) {
        auto p     = std::make_unique<server_task_result_cmpl_partial>();
        p->content = "kept";
        reply      = std::move(p);
    } else if (kind == result_kind::final) {
        reply = std::make_unique<server_task_result_cmpl_final>();
    } else {
        reply = std::make_unique<server_task_result_error>();
    }
    reply->id = id;
    results.send(std::move(reply));

    const auto deadline = clk::now() + std::chrono::seconds(1);
    expire_during_receive(reader, deadline);
    auto res          = reader.next([]() { return false; }, deadline);
    auto still_queued = results.recv_with_timeout({ id }, 0);

    const char * name = kind_name(kind);
    CHECK_MSG(res != nullptr, "%s: a result received as the deadline expired was dropped", name);
    CHECK_MSG(still_queued == nullptr, "%s: result was not taken off the queue", name);
    if (kind == result_kind::partial) {
        CHECK_MSG(reader.states[0].generated_text == "kept", "%s: reader state missed the delta", name);
        CHECK_MSG(reader.received_count == 0 && reader.has_next(), "%s: a partial must keep the task pending", name);
    } else if (kind == result_kind::final) {
        CHECK_MSG(reader.received_count == 1 && !reader.has_next(), "%s: a final must complete the task", name);
    } else {
        CHECK_MSG(res && res->is_error(), "%s: the error must be returned", name);
        CHECK_MSG(reader.cancelled && !reader.has_next(), "%s: an error must stop outstanding work", name);
    }
}

// A deadline that has already expired before the receive still returns nullptr and leaves
// the result queued for the next read (Scenario 14E relies on this).
static void test_expired_before_receive_keeps_result() {
    server_queue           tasks;
    server_response        results;
    server_response_reader reader(tasks, results, /*polling_interval_seconds=*/10);
    server_task            task(SERVER_TASK_TYPE_COMPLETION);
    const int              id = task.id = reader.get_new_id();
    reader.post_task(std::move(task));
    auto reply = std::make_unique<server_task_result_cmpl_final>();
    reply->id  = id;
    results.send(std::move(reply));

    const auto deadline = clk::now() + std::chrono::seconds(1);
    reader.clock_now    = [deadline]() { return deadline; };
    auto res            = reader.next([]() { return false; }, deadline);
    CHECK_MSG(res == nullptr, "expired-before-receive: next() must not receive after its deadline");
    reader.clock_now = []() { return clk::now(); };
    auto again       = reader.next([]() { return false; });
    CHECK_MSG(again != nullptr && reader.received_count == 1, "expired-before-receive: result must stay queued");
}

// With nothing queued, next() still returns after its deadline and keeps the task pending.
static void test_empty_wait_honours_deadline() {
    server_queue           tasks;
    server_response        results;
    server_response_reader reader(tasks, results, /*polling_interval_seconds=*/10);
    server_task            task(SERVER_TASK_TYPE_COMPLETION);
    task.id = reader.get_new_id();
    reader.post_task(std::move(task));
    const auto t0  = clk::now();
    auto       res = reader.next([]() { return false; }, t0 + std::chrono::milliseconds(50));
    const auto ms  = std::chrono::duration_cast<std::chrono::milliseconds>(clk::now() - t0).count();
    CHECK_MSG(res == nullptr, "empty wait: next() returned a result although none was sent");
    CHECK_MSG(ms >= 45 && ms < 5000, "empty wait: next() returned after %lld ms for a 50 ms deadline", (long long) ms);
    CHECK_MSG(reader.has_next(), "empty wait: a timed-out read must keep the task pending");
}

int main() {
    test_received_result_survives_deadline(result_kind::partial);
    test_received_result_survives_deadline(result_kind::final);
    test_received_result_survives_deadline(result_kind::error);
    test_expired_before_receive_keeps_result();
    test_empty_wait_honours_deadline();

    if (g_failures) {
        std::printf("test-server-reader-deadline: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test-server-reader-deadline: OK\n");
    return 0;
}
