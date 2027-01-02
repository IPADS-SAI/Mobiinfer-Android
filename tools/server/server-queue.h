#pragma once

#include "server-task.h"

#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <vector>
#include <unordered_set>

// struct for managing server tasks
// in most cases, use server_response_reader to post new tasks and retrieve results
struct server_queue {
private:
    int id = 0;
    bool running  = false;
    bool terminated = false;
    bool sleeping = false;
    bool req_stop_sleeping = false;
    bool req_wakeup = false;
    int  n_sleep_holds = 0; // admitted HTTP handlers that may still use ctx_server
    int64_t time_last_task = 0;

    // queues
    std::deque<server_task> queue_tasks;
    std::deque<server_task> queue_tasks_deferred;

    std::mutex mutex_tasks;
    std::condition_variable condition_tasks;

    // callback functions
    std::function<void(server_task &&)> callback_new_task;
    std::function<void(void)>           callback_update_slots;
    std::function<void(bool)>           callback_sleeping_state;

public:
    // Add a new task to the end of the queue
    int post(server_task && task, bool front = false);

    // multi-task version of post()
    int post(std::vector<server_task> && tasks, bool front = false);

    // Add a new task, but defer until one slot is available
    void defer(server_task && task);

    // Get the next id for creating a new task
    int get_new_id();

    // Call when the state of one slot is changed, it will move one task from deferred to main queue
    // prioritize tasks that use the specified slot (otherwise, pop the first deferred task)
    void pop_deferred_task(int id_slot);

    // if sleeping, request exiting sleep state and wait until it is done
    // returns immediately if not sleeping
    // with hold = true, the server will not re-enter sleep until release_sleep_hold()
    void wait_until_no_sleep(bool hold = false);

    // drop a hold taken by wait_until_no_sleep(true); restarts the idle timer
    void release_sleep_hold();

    bool is_sleeping() {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        return sleeping;
    }

    bool is_terminated() {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        return terminated;
    }

    // end the start_loop routine
    void terminate();

    // end the start_loop routine when the caller already holds mutex_tasks
    // (e.g., inside on_sleeping_state callbacks invoked by start_loop)
    void terminate_locked();

    // Reset queue state after start_loop() has terminated and its owner thread
    // has been joined so a fresh start_loop() worker can be spawned on the same
    // resident server_context without reloading model weights.
    void restart_after_park();

    // wake an idle start_loop iteration so update_slots() runs on the worker thread
    void wakeup();

    // Sleep up to duration_ms on condition_tasks, returning true immediately if the
    // server is terminating or a cancel task has been queued.
    bool wait_interruptible(int64_t duration_ms);

    /**
     * Main loop consists of these steps:
     * - Wait until a new task arrives
     * - Process the task (i.e. maybe copy data into slot)
     * - Check if multitask is finished
     * - Update all slots
     *
     * Sleeping procedure (disabled if idle_sleep_ms < 0):
     * - If there is no task after idle_sleep_ms, enter sleeping state
     * - Call callback_sleeping_state(true)
     * - Wait until req_stop_sleeping is set to true
     * - Call callback_sleeping_state(false)
     * - Exit sleeping state
     */
    void start_loop(int64_t idle_sleep_ms = -1);

    // for metrics
    size_t queue_tasks_deferred_size() {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        return queue_tasks_deferred.size();
    }

    bool has_pending_tasks() {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        return !queue_tasks.empty() || !queue_tasks_deferred.empty();
    }

    // Returns true if any non-internal task is queued or deferred (ignoring
    // internal SERVER_TASK_TYPE_NEXT_RESPONSE wakeups posted by update_slots()).
    bool has_pending_work_tasks() {
        std::unique_lock<std::mutex> lock(mutex_tasks);
        if (!queue_tasks_deferred.empty()) {
            return true;
        }
        for (const auto & task : queue_tasks) {
            if (task.type != SERVER_TASK_TYPE_NEXT_RESPONSE) {
                return true;
            }
        }
        return false;
    }

    //
    // Functions below are not thread-safe, must only be used before start_loop() is called
    //

    // Register function to process a new task
    void on_new_task(std::function<void(server_task &&)> callback) {
        callback_new_task = std::move(callback);
    }

    // Register the function to be called when all slots data is ready to be processed
    void on_update_slots(std::function<void(void)> callback) {
        callback_update_slots = std::move(callback);
    }

    // Register callback for sleeping state change; multiple callbacks are allowed
    // note: when entering sleeping state, the callback is called AFTER sleeping is set to true
    //       when leaving sleeping state, the callback is called BEFORE sleeping is set to false
    void on_sleeping_state(std::function<void(bool)> callback) {
        if (callback_sleeping_state) {
            auto prev_callback = std::move(callback_sleeping_state);
            callback_sleeping_state = [prev_callback, callback](bool sleeping) {
                prev_callback(sleeping);
                callback(sleeping);
            };
        } else {
            callback_sleeping_state = std::move(callback);
        }
    }

private:
    void cleanup_pending_task(int id_target);
};

// struct for managing server responses
// in most cases, use server_response_reader to retrieve results
struct server_response {
private:
    bool running = true;
    uint64_t wakeup_gen = 0;

    // for keeping track of all tasks waiting for the result
    std::unordered_set<int> waiting_task_ids;

    // the main result queue (using ptr for polymorphism)
    std::vector<server_task_result_ptr> queue_results;

    std::mutex mutex_results;
    std::condition_variable condition_results;

public:
    // add the id_task to the list of tasks waiting for response
    void add_waiting_task_id(int id_task);

    void add_waiting_task_ids(const std::unordered_set<int> & id_tasks);

    // when the request is finished, we can remove task associated with it
    void remove_waiting_task_id(int id_task);

    // remove multiple tasks from waiting list
    void remove_waiting_task_ids(const std::unordered_set<int> & id_tasks);

    // This function blocks the thread until there is a response for one of the id_tasks
    server_task_result_ptr recv(const std::unordered_set<int> & id_tasks);

    // same as recv(), but have timeout in seconds
    // if timeout is reached or wakeup_gen advances past *expected_wakeup_gen, nullptr is returned
    server_task_result_ptr recv_with_timeout(
        const std::unordered_set<int> & id_tasks,
        int timeout,
        const uint64_t * expected_wakeup_gen = nullptr);

    // Keep one deadline across notifications for other requests and stop polls.
    server_task_result_ptr recv_until(
        const std::unordered_set<int> & id_tasks,
        std::chrono::steady_clock::time_point deadline,
        const uint64_t * expected_wakeup_gen);

    // single-task version of recv()
    server_task_result_ptr recv(int id_task);

    // Send a new result to a waiting id_task
    void send(server_task_result_ptr && result);

    // snapshot current wakeup generation before evaluating should_stop() to avoid lost wakeups
    uint64_t get_wakeup_gen();

    // wake all waiting recv_with_timeout() callers so they can re-check should_stop() immediately
    void wakeup();

    // terminate the waiting loop
    void terminate();

    // Reset response queue state after start_loop() has been parked and joined.
    void restart_after_park();
};

// utility class to make working with server_queue and server_response easier
// it provides a generator-like API for server responses
// support pooling connection state and aggregating multiple results
struct server_response_reader {
    std::unordered_set<int> id_tasks;
    server_queue & queue_tasks;
    server_response & queue_results;
    size_t received_count = 0;
    bool cancelled = false;
    int polling_interval_seconds;

    const int64_t time_start_ms = ggml_time_ms();

    // Time source for the wait limit in next(). Tests replace it to place the
    // limit deterministically around the receive.
    std::function<std::chrono::steady_clock::time_point()> clock_now = [] { return std::chrono::steady_clock::now(); };

    // tracking generation state and partial tool calls
    // only used by streaming completions
    std::vector<task_result_state> states;

    // should_stop function will be called each polling_interval_seconds
    server_response_reader(server_queue & queue_tasks, server_response & queue_results, int polling_interval_seconds)
        : queue_tasks(queue_tasks), queue_results(queue_results), polling_interval_seconds(polling_interval_seconds) {}
    ~server_response_reader() {
        stop();
    }

    int get_new_id() {
        return queue_tasks.get_new_id();
    }

    // if front = true, the task will be posted to the front of the queue (high priority)
    void post_task(server_task && task, bool front = false);
    void post_tasks(std::vector<server_task> && tasks, bool front = false);
    bool has_next() const;

    // Return nullptr if should_stop() is true or the wait limit expires before a
    // result is received. The limit only bounds waiting: a result that has been
    // received is always processed and returned, so callers that need a strict
    // acceptance deadline must check it themselves.
    // note: if one error is received, it will stop further processing and return error result
    server_task_result_ptr next(const std::function<bool()> & should_stop, int max_wait_seconds = 0);
    server_task_result_ptr next(const std::function<bool()> & should_stop, std::chrono::steady_clock::time_point deadline);

    struct batch_response {
        bool is_terminated = false; // if true, indicates that processing was stopped before all results were received
        std::vector<server_task_result_ptr> results;
        server_task_result_ptr error; // nullptr if no error
    };
    // aggregate multiple results
    batch_response wait_for_all(const std::function<bool()> & should_stop);

    void stop();
};
