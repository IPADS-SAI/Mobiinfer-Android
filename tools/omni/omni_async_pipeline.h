#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

// Bounded FIFO for one or multiple producers and one stage worker. Producers
// stamp the generation when work starts and enqueue EOS after that turn's data.
// close() rejects new pushes and allows queued items to drain. The owner must
// close and join callers (including work scopes) before destroying the queue.
template <typename T>
class OmniStageQueue {
    using clock = std::chrono::steady_clock;

public:
    struct Item {
        uint64_t generation;
        bool is_final;
        std::unique_ptr<T> payload;
    };

    enum class Stage { producer, consumer };

    struct Telemetry {
        uint64_t wait_us;
        uint64_t push_wait_us;
        uint64_t pop_wait_us;
        size_t depth;
        size_t waiting_pushers;
        size_t waiting_poppers;
        double overlap_ratio;
    };

    class WorkScope {
    public:
        ~WorkScope() { finish(); }
        void finish() {
            if (queue_) {
                queue_->change_work(stage_, false);
                queue_ = nullptr;
            }
        }
        WorkScope(const WorkScope &) = delete;
        WorkScope & operator=(const WorkScope &) = delete;

    private:
        friend class OmniStageQueue;
        WorkScope(OmniStageQueue * queue, Stage stage) : queue_(queue), stage_(stage) {
            if (queue_) {
                queue_->change_work(stage_, true);
            }
        }

        OmniStageQueue * queue_;
        Stage stage_;
    };

    explicit OmniStageQueue(size_t max_depth = 2, uint64_t generation = 0) :
        slots_(max_depth), generation_(generation) {
        if (max_depth == 0) {
            throw std::invalid_argument("OmniStageQueue requires positive capacity");
        }
    }

    // On failure both push methods leave item owned by the caller.
    // try_push also returns false on mutex contention and never waits for space.
    bool try_push(Item && item) {
        std::optional<Item> retired;
        {
            std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
            if (!lock || closed_ || item.generation != generation_ || size_ == slots_.size()) {
                return false;
            }
            enqueue(item, retired);
        }
        readable_.notify_one();
        return true;
    }

    bool push(Item && item, clock::time_point deadline = clock::time_point::max()) {
        std::optional<Item> retired;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            const auto ready = [&] {
                return closed_ || item.generation != generation_ || size_ < slots_.size();
            };
            if (!ready()) {
                const auto start = clock::now();
                ++waiting_pushers_;
                if (deadline == clock::time_point::max()) {
                    writable_.wait(lock, ready);
                } else {
                    writable_.wait_until(lock, deadline, ready);
                }
                --waiting_pushers_;
                push_wait_ += clock::now() - start;
            }
            if (closed_ || item.generation != generation_ || size_ == slots_.size()) {
                return false;
            }
            enqueue(item, retired);
        }
        readable_.notify_one();
        return true;
    }

    std::optional<Item> pop() {
        std::optional<Item> result;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            if (!closed_ && size_ == 0) {
                const auto start = clock::now();
                ++waiting_poppers_;
                readable_.wait(lock, [&] { return closed_ || size_ != 0; });
                --waiting_poppers_;
                pop_wait_ += clock::now() - start;
            }
            if (size_ == 0) {
                return std::nullopt;
            }
            result.swap(slots_[head_]);
            head_ = (head_ + 1) % slots_.size();
            --size_;
        }
        writable_.notify_one();
        return result;
    }

    uint64_t generation() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return generation_;
    }

    // O(1) logical discard. Stale payloads occupy at most the preallocated
    // slots and are destroyed outside the lock on reuse or with the queue.
    // In-flight items stay with their worker, which must revalidate at the
    // output boundary. Serialize that boundary with cancellation if needed.
    uint64_t bump_generation() {
        uint64_t next;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            next = ++generation_;
            head_ = 0;
            size_ = 0;
        }
        writable_.notify_all();
        return next;
    }

    void close() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            closed_ = true;
        }
        readable_.notify_all();
        writable_.notify_all();
    }

    // Scope compute only, outside push/pop or other waits. Overlap is the
    // fraction of active wall time when both stages have an open work scope.
    WorkScope measure_work(Stage stage) { return WorkScope(this, stage); }

    static WorkScope measure_work(OmniStageQueue * queue, Stage stage) {
        return WorkScope(queue, stage);
    }

    // Wait totals include completed condition-variable waits, including
    // cancellation/shutdown, and exclude time acquiring the initial mutex.
    Telemetry telemetry() const {
        std::lock_guard<std::mutex> lock(mutex_);
        auto active = active_time_;
        auto overlap = overlap_time_;
        add_work_time(clock::now() - work_updated_, active, overlap);
        return { to_us(push_wait_ + pop_wait_), to_us(push_wait_), to_us(pop_wait_),
                 size_, waiting_pushers_, waiting_poppers_,
                 active == clock::duration::zero() ? 0.0 :
                     std::chrono::duration<double>(overlap) / std::chrono::duration<double>(active) };
    }

private:
    void enqueue(Item & item, std::optional<Item> & retired) {
        auto & slot = slots_[(head_ + size_) % slots_.size()];
        retired.swap(slot);
        slot.emplace(std::move(item));
        ++size_;
    }

    static uint64_t to_us(clock::duration elapsed) {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count());
    }

    void add_work_time(clock::duration elapsed, clock::duration & active, clock::duration & overlap) const {
        if (active_producers_ || active_consumers_) {
            active += elapsed;
        }
        if (active_producers_ && active_consumers_) {
            overlap += elapsed;
        }
    }

    void change_work(Stage stage, bool entering) {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto now = clock::now();
        add_work_time(now - work_updated_, active_time_, overlap_time_);
        work_updated_ = now;
        auto & count = stage == Stage::producer ? active_producers_ : active_consumers_;
        if (entering) {
            ++count;
        } else {
            --count;
        }
    }

    mutable std::mutex mutex_;
    std::condition_variable readable_;
    std::condition_variable writable_;
    std::vector<std::optional<Item>> slots_;
    uint64_t generation_;
    size_t head_ = 0;
    size_t size_ = 0;
    bool closed_ = false;
    size_t waiting_pushers_ = 0;
    size_t waiting_poppers_ = 0;
    clock::duration push_wait_{};
    clock::duration pop_wait_{};
    size_t active_producers_ = 0;
    size_t active_consumers_ = 0;
    clock::time_point work_updated_ = clock::now();
    clock::duration active_time_{};
    clock::duration overlap_time_{};
};
