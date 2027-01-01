#pragma once

#include "provider.hpp"
#include "llama-moe-adaptive-prefetch.h"
#include "llama-moe-prefill-io.h"
#include "llama-moe-shared-cache.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

namespace portable_moe {

// Access contract: one prepare per routed layer, concurrent get() until
// the next prepare. The CPU backend serializes operators sharing a provider.
class Cache {
    enum class State { empty, queued, reading, ready, failed };
    struct Release {
        void operator()(uint8_t * p) const noexcept { ::operator delete(p, std::align_val_t(64)); }
    };
    struct Block {
        std::unique_ptr<uint8_t, Release> bytes;
        std::atomic<State> state{State::empty};
        size_t layer = 0, expert = 0;
        bool predicted = false, prefilled = false;
        bool pending() const noexcept {
            const auto s = state.load(std::memory_order_acquire);
            return s == State::queued || s == State::reading;
        }
    };
    struct Job {
        std::array<Block *, 8> blocks{};
        size_t count = 1;
    };

    const ExpertIndex & index_;
    const ProviderOptions options_;
    const size_t hints_count_, capacity_;
    size_t last_layer_;
    llama_moe::shared_slot_cache policy_;
    llama_moe::adaptive_lookahead_controller depth_;
    llama_moe::adaptive_lookahead_sample sample_{};
    std::unique_ptr<Block[]> blocks_;
    std::vector<Block *> slots_, scratch_, hints_, selected_;
    std::vector<uint8_t> mask_;
    std::vector<size_t> warmed_;
    std::vector<uint32_t> hot_;
    size_t used_ = 0;

    mutable std::mutex mu_;
    std::condition_variable work_, done_;
    std::vector<Job> jobs_;
    std::vector<std::thread> workers_;
    bool stopping_ = false;
    Counters stats_;
    std::chrono::steady_clock::time_point wait_start_;
    size_t waiting_ = 0;

    static size_t capacity(const ExpertIndex & index, const ProviderOptions & opt, size_t hints) {
        constexpr size_t MiB = 1024 * 1024;
        if (opt.readers > 64 || opt.cache_mib > SIZE_MAX / MiB ||
            index.max_experts > INT32_MAX / index.layers.size()) {
            throw std::invalid_argument("invalid portable expert cache dimensions");
        }
        const size_t n = opt.cache_mib * MiB / index.max_expert_bytes;
        // Even a full prefill union and all outstanding predictions must fit.
        if (n <= index.max_experts + hints) {
            throw std::invalid_argument("cache smaller than one expert layer plus lookahead");
        }
        return std::min(n - index.max_experts - hints, index.max_experts * index.layers.size());
    }

    uint8_t * storage(Block & block) noexcept {
        if (!block.bytes) {
            block.bytes.reset(static_cast<uint8_t *>(::operator new(
                index_.max_expert_bytes, std::align_val_t(64), std::nothrow)));
        }
        return block.bytes.get();
    }

    // Only publishes after the entire run has been read. A short vectored
    // read can leave every destination partial, so retry every member.
    void execute(const Job & job) {
        std::array<uint8_t *, 8> dst{};
        std::array<bool, 8> ok{};
        for (size_t i = 0; i < job.count; ++i) {
            dst[i] = storage(*job.blocks[i]);
        }
        const auto & first = *job.blocks[0];
        const bool merged = job.count > 1 &&
            index_.read_run(first.layer, first.expert, dst.data(), job.count);
        for (size_t i = 0; i < job.count; ++i) {
            const auto & b = *job.blocks[i];
            ok[i] = merged || index_.read_expert(b.layer, b.expert, dst[i], index_.max_expert_bytes);
        }

        std::lock_guard<std::mutex> guard(mu_);
        if (merged) {
            ++stats_.merged_runs;
            stats_.merged_experts += job.count;
        }
        stats_.reads += job.count;
        for (size_t i = 0; i < job.count; ++i) {
            if (!ok[i]) ++stats_.errors;
            job.blocks[i]->state.store(ok[i] ? State::ready : State::failed, std::memory_order_release);
        }
        done_.notify_all();
    }

    void worker() {
        std::unique_lock<std::mutex> lock(mu_);
        while (true) {
            work_.wait(lock, [this] { return stopping_ || !jobs_.empty(); });
            if (stopping_) return;
            Job job = jobs_.back();
            jobs_.pop_back();
            for (size_t i = 0; i < job.count; ++i) {
                job.blocks[i]->state.store(State::reading, std::memory_order_relaxed);
            }
            lock.unlock();
            execute(job);
            lock.lock();
        }
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stopping_ = true;
        }
        work_.notify_all();
        for (auto & thread : workers_) thread.join();
    }

    // Jobs in this phase are all singleton demand misses on the same layer.
    // GGUF stores expert IDs in physical order independently per projection.
    void coalesce() noexcept {
        if (jobs_.size() <= std::max<size_t>(1, options_.readers)) return;
        namespace io = llama_moe::prefill_io;
        try {
            std::vector<io::read_item> items;
            items.reserve(jobs_.size());
            for (const auto & job : jobs_) {
                const auto id = job.blocks[0]->expert;
                items.push_back({uint32_t(id), int32_t(id), int32_t(id), false});
            }
            io::coalesce_config cfg;
            cfg.max_run_experts = int32_t(Job{}.blocks.size());
            cfg.n_threads = int32_t(std::max<size_t>(1, options_.readers));
            cfg.stride = cfg.fam_bytes_sum = index_.max_expert_bytes;
            cfg.n_fam = 1; // one vectored read per projection
            const auto plan = io::plan_coalesced_runs(std::move(items), cfg);
            if (!plan.coalesced_experts) return;
            size_t n = 0;
            for (const auto & run : plan.runs) {
                Job & job = jobs_[n++];
                job.count = run.count;
                for (size_t i = 0; i < run.count; ++i) {
                    job.blocks[i] = selected_[plan.sorted_items[run.first + i].job_index];
                }
            }
            jobs_.resize(n);
        } catch (const std::bad_alloc &) { /* original singleton jobs remain valid */ }
    }

    // Preserve decode locality: prefill only warms empty slots and only
    // repeated experts up to one fair layer quota across all prompt chunks.
    void mark_hot(size_t layer, const std::vector<uint32_t> & ids, const int64_t * usage) {
        const size_t quota = capacity_ / index_.layers.size();
        if (used_ == capacity_ || warmed_[layer] >= quota) return;
        hot_.clear();
        for (const auto id : ids) {
            if (usage[id] > 1 && policy_.slot(int32_t(layer), int32_t(id)) < 0) hot_.push_back(id);
        }
        const size_t n = std::min({hot_.size(), quota - warmed_[layer], capacity_ - used_});
        std::partial_sort(hot_.begin(), hot_.begin() + n, hot_.end(), [usage](auto a, auto b) {
            return usage[a] == usage[b] ? a < b : usage[a] > usage[b];
        });
        for (size_t i = 0; i < n; ++i) mask_[hot_[i]] = 2;
    }

    void observe(size_t layer, size_t selected, size_t hits, size_t used, size_t proposed) {
        if (!depth_.enabled()) return;
        sample_.unique_experts += uint32_t(selected);
        sample_.demand_misses += uint32_t(selected - hits - used);
        sample_.pf_published += uint32_t(proposed);
        sample_.pf_used += uint32_t(used);
        sample_.pf_wasted_evict += uint32_t(proposed - used);
        if (layer == last_layer_) {
            sample_.residency_num = uint32_t(used_);
            sample_.residency_den = uint32_t(index_.max_experts * index_.layers.size());
            depth_.observe_decode_step(sample_);
            sample_ = {};
        }
    }

public:
    Cache(const ExpertIndex & index, const ProviderOptions & opt)
        : index_(index), options_(opt),
          hints_count_(opt.readers ? std::min(opt.prefetch_limit, index.max_experts) : 0),
          capacity_(capacity(index, opt, hints_count_)),
          last_layer_(index.layers.size() - 1),
          policy_(int32_t(index.layers.size()), int32_t(index.max_experts), int32_t(capacity_)),
          blocks_(new Block[capacity_ + index.max_experts + hints_count_]),
          slots_(capacity_), scratch_(index.max_experts), hints_(hints_count_),
          selected_(index.max_experts), mask_(index.max_experts), warmed_(index.layers.size()) {
        Block * next = blocks_.get();
        for (auto * list : {&slots_, &scratch_, &hints_}) {
            for (auto & ptr : *list) ptr = next++;
        }
        llama_moe::adaptive_lookahead_config cfg;
        cfg.enabled = opt.adaptive;
        cfg.pack_bytes_per_expert = index.max_expert_bytes;
        depth_.configure(int32_t(hints_count_), cfg);
        jobs_.reserve(index.max_experts + hints_count_);
        hot_.reserve(index.max_experts);
        workers_.reserve(opt.readers);
        try {
            for (size_t i = 0; i < opt.readers; ++i) workers_.emplace_back([this] { worker(); });
        } catch (...) {
            stop();
            throw;
        }
    }
    ~Cache() { stop(); }
    void set_last_layer(size_t layer) { last_layer_ = layer; }

    // ids are the unique non-zero positions of the ggml usage histogram.
    void prepare(size_t layer, const std::vector<uint32_t> & ids, const int64_t * usage, bool decode) {
        std::unique_lock<std::mutex> lock(mu_);
        done_.wait(lock, [this] {
            for (auto * b : selected_) if (b && b->pending()) return false;
            return true;
        });
        // Only predictions can remain queued. Discard stale ones, promote
        // selected ones below, and never recycle an in-flight destination.
        for (auto & job : jobs_) job.blocks[0]->state.store(State::empty);
        jobs_.clear();
        size_t proposed = 0;
        for (auto * h : hints_) {
            if (h->predicted && h->layer == layer) ++proposed;
        }
        std::fill(selected_.begin(), selected_.end(), nullptr);
        std::fill(mask_.begin(), mask_.end(), 0);
        for (auto id : ids) mask_[id] = 1;
        if (decode) policy_.advance(int32_t(layer));
        else mark_hot(layer, ids, usage);

        size_t hits = 0, used = 0, spill = 0;
        for (auto id : ids) {
            int32_t slot = policy_.slot(int32_t(layer), int32_t(id));
            if (decode) policy_.touch(int32_t(layer), int32_t(id));
            if (slot >= 0 && slots_[slot]->state.load() == State::ready) {
                auto * b = slots_[slot];
                if (decode && b->prefilled) {
                    ++stats_.prefill_hits;
                    b->prefilled = false;
                }
                selected_[id] = b;
                ++hits;
                continue;
            }
            if (slot < 0 && ((decode && ids.size() <= capacity_) || mask_[id] == 2)) {
                if (!decode) policy_.touch(int32_t(layer), int32_t(id));
                slot = policy_.claim(int32_t(layer), int32_t(id), mask_);
                if (used_ < capacity_) ++used_;
                if (!decode) {
                    ++warmed_[layer];
                    ++stats_.prefill_admitted;
                }
            }
            Block *& dst = slot >= 0 ? slots_[slot] : scratch_[spill++];
            bool promoted = false;
            for (auto & h : hints_) {
                if (!h->predicted || h->layer != layer || h->expert != id) continue;
                if (h->state.load() == State::reading || h->state.load() == State::ready) {
                    std::swap(h, dst);
                    dst->predicted = false;
                    promoted = true;
                    ++used;
                }
                break;
            }
            dst->prefilled = !decode && slot >= 0;
            if (!promoted) {
                dst->layer = layer;
                dst->expert = id;
                dst->state.store(State::queued);
                jobs_.push_back({{dst}, 1});
            }
            selected_[id] = dst;
        }
        for (auto * h : hints_) h->predicted = false;
        ++stats_.groups;
        stats_.selected += ids.size();
        stats_.hits += hits;
        stats_.useful += used;
        stats_.demand += ids.size() - hits - used;
        if (decode) observe(layer, ids.size(), hits, used, proposed);

        coalesce();
        std::reverse(jobs_.begin(), jobs_.end());
        if (!workers_.empty()) {
            work_.notify_all();
            return;
        }
        while (!jobs_.empty()) {
            auto job = jobs_.back();
            jobs_.pop_back();
            lock.unlock();
            execute(job);
            lock.lock();
        }
    }

    // Only the provider holding the current operator lease may take this
    // snapshot. Publication is monotonic until the next prepare().
    bool ready(size_t expert) const {
        auto * block = expert < selected_.size() ? selected_[expert] : nullptr;
        return block && block->state.load(std::memory_order_acquire) == State::ready;
    }

    const uint8_t * get(size_t expert) {
        auto * block = expert < selected_.size() ? selected_[expert] : nullptr;
        if (!block) return nullptr;
        if (block->pending()) {
            using Clock = std::chrono::steady_clock;
            std::unique_lock<std::mutex> lock(mu_);
            if (waiting_++ == 0) wait_start_ = Clock::now();
            done_.wait(lock, [block] { return !block->pending(); });
            if (--waiting_ == 0) {
                stats_.wait_us += std::chrono::duration<double, std::micro>(Clock::now() - wait_start_).count();
            }
        }
        return block->state.load(std::memory_order_acquire) == State::ready ? block->bytes.get() : nullptr;
    }

    size_t depth() const {
        return options_.adaptive ? size_t(depth_.effective_uncached_cap(false)) : hints_count_;
    }

    void prefetch(size_t target, const std::vector<int32_t> & ranked) {
        std::lock_guard<std::mutex> lock(mu_);
        const size_t limit = depth();
        if (!limit) return;
        const auto offset = jobs_.size();
        size_t count = 0;
        for (int32_t id : ranked) {
            if (policy_.slot(int32_t(target), id) >= 0) continue;
            auto it = std::find_if(hints_.begin(), hints_.end(), [](const Block * b) {
                return !b->predicted && !b->pending();
            });
            if (it == hints_.end()) break;
            Block * h = *it;
            h->predicted = true;
            h->layer = target;
            h->expert = size_t(id);
            h->state.store(State::queued);
            jobs_.push_back({{h}, 1});
            if (++count == limit) break;
        }
        stats_.predictions += count;
        // pop_back() serves existing demand first, then the strongest hint.
        std::reverse(jobs_.begin() + offset, jobs_.end());
        std::rotate(jobs_.begin(), jobs_.begin() + offset, jobs_.end());
        if (count) work_.notify_all();
    }

    Counters counters() const {
        std::lock_guard<std::mutex> lock(mu_);
        return stats_;
    }
};

} // namespace portable_moe
