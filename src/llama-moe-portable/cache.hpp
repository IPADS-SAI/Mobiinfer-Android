#pragma once

#include "block_pool.hpp"
#include "provider.hpp"
#include "llama-moe-adaptive-prefetch.h"
#include "llama-moe-prefill-io.h"
#include "llama-moe-shared-cache.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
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
    struct Block {
        BlockAllocation alloc;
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
    const size_t hints_count_, capacity_, total_blocks_;
    size_t last_layer_;
    llama_moe::shared_slot_cache policy_;
    llama_moe::adaptive_lookahead_controller depth_;
    llama_moe::adaptive_lookahead_sample sample_{};
    std::unique_ptr<Block[]> blocks_;
    std::vector<Block *> slots_, scratch_, hints_, selected_;
    std::vector<uint8_t> mask_;
    std::vector<size_t> warmed_;
    std::vector<uint32_t> hot_;
    std::vector<uint8_t> trim_selected_mark_;
    std::vector<uint8_t> trim_protected_slots_;
    std::vector<int32_t> trim_evicted_;
    size_t used_ = 0;
    std::shared_ptr<BlockAllocator> allocator_;

    mutable std::mutex mu_;
    std::condition_variable work_, done_;
    std::vector<Job> jobs_;
    std::vector<std::thread> workers_;
    bool stopping_ = false;
    bool preparing_ = false;
    size_t active_pins_ = 0;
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

    // All Block::bytes mutations happen strictly under `mu_`. Allocate any
    // missing backing buffers outside `mu_`, publish them under `mu_`, and only
    // read immutable snapshotted (layer, expert, dst) metadata during disk I/O.
    struct ActiveJob {
        Job job{};
        std::array<uint8_t *, 8> dst{};
        std::array<size_t, 8> layer{};
        std::array<size_t, 8> expert{};
    };

    BlockAllocation allocate_block(const std::shared_ptr<BlockAllocator> & alloc_ref) const noexcept {
        if (alloc_ref) {
            BlockAllocation a = alloc_ref->allocate(index_.max_expert_bytes);
            if (a) return a;
        }
        auto * raw = static_cast<uint8_t *>(
            ::operator new(index_.max_expert_bytes, std::align_val_t(64), std::nothrow));
        if (!raw) return {};
        try {
            BlockAllocation a{};
            a.data = raw;
            a.owner = std::shared_ptr<void>(raw, [](void * p) noexcept {
                ::operator delete(p, std::align_val_t(64));
            });
            return a;
        } catch (...) {
            ::operator delete(raw, std::align_val_t(64));
            return {};
        }
    }

    ActiveJob begin_job_locked(Job job) noexcept {
        ActiveJob active{};
        active.job = job;
        for (size_t i = 0; i < job.count; ++i) {
            Block * b = job.blocks[i];
            b->state.store(State::reading, std::memory_order_release);
            active.dst[i] = b->alloc.data;
            active.layer[i] = b->layer;
            active.expert[i] = b->expert;
        }
        return active;
    }

    // Only publishes after the entire run has been read. A short vectored
    // read can leave every destination partial, so retry every member.
    void execute(ActiveJob active) noexcept {
        const size_t count = active.job.count;
        std::array<BlockAllocation, 8> fresh{};
        bool need_alloc = false;
        for (size_t i = 0; i < count; ++i) {
            if (!active.dst[i]) {
                need_alloc = true;
                break;
            }
        }
        bool need_publish = false;
        if (need_alloc) {
            std::shared_ptr<BlockAllocator> alloc_ref;
            {
                std::lock_guard<std::mutex> guard(mu_);
                alloc_ref = allocator_;
            }
            for (size_t i = 0; i < count; ++i) {
                if (!active.dst[i]) {
                    fresh[i] = allocate_block(alloc_ref);
                    if (fresh[i]) need_publish = true;
                }
            }
        }
        if (need_publish) {
            std::lock_guard<std::mutex> guard(mu_);
            for (size_t i = 0; i < count; ++i) {
                if (fresh[i]) {
                    Block * b = active.job.blocks[i];
                    if (!b->alloc) {
                        b->alloc = std::move(fresh[i]);
                    }
                    active.dst[i] = b->alloc.data;
                }
            }
        }

        std::array<bool, 8> ok{};
        bool merged = false;
        try {
            merged = count > 1 &&
                index_.read_run(active.layer[0], active.expert[0], active.dst.data(), count);
            for (size_t i = 0; i < count; ++i) {
                ok[i] = merged || index_.read_expert(
                    active.layer[i], active.expert[i], active.dst[i], index_.max_expert_bytes);
            }
        } catch (...) {
            merged = false;
            ok.fill(false);
        }

        std::lock_guard<std::mutex> guard(mu_);
        if (merged) {
            ++stats_.merged_runs;
            stats_.merged_experts += count;
        }
        stats_.reads += count;
        for (size_t i = 0; i < count; ++i) {
            if (!ok[i]) ++stats_.errors;
            active.job.blocks[i]->state.store(ok[i] ? State::ready : State::failed, std::memory_order_release);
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
            ActiveJob active = begin_job_locked(job);
            lock.unlock();
            execute(std::move(active));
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

    size_t block_index(const Block * b) const noexcept {
        return size_t(b - blocks_.get());
    }

    size_t count_allocated_blocks_locked() const noexcept {
        size_t n = 0;
        for (size_t i = 0; i < total_blocks_; ++i) {
            if (blocks_[i].alloc) ++n;
        }
        return n;
    }

    size_t count_allocated_slots_locked() const noexcept {
        size_t n = 0;
        for (size_t i = 0; i < capacity_; ++i) {
            if (slots_[i]->alloc && policy_.slot_occupied(int32_t(i))) ++n;
        }
        return n;
    }

    void refresh_selected_marks_locked() noexcept {
        std::fill(trim_selected_mark_.begin(), trim_selected_mark_.end(), 0);
        for (const Block * b : selected_) {
            if (b) trim_selected_mark_[block_index(b)] = 1;
        }
    }

    void clear_selected_block_locked(const Block * b) noexcept {
        for (auto & s : selected_) {
            if (s == b) s = nullptr;
        }
        trim_selected_mark_[block_index(b)] = 0;
    }

    bool any_reading_locked() const noexcept {
        for (size_t i = 0; i < total_blocks_; ++i) {
            if (blocks_[i].state.load(std::memory_order_acquire) == State::reading) {
                return true;
            }
        }
        return false;
    }

    size_t depth_locked() const noexcept {
        return options_.adaptive ? size_t(depth_.effective_uncached_cap(false)) : hints_count_;
    }

    void evict_empty_slot_block_locked(Block * b) noexcept {
        for (size_t i = 0; i < capacity_; ++i) {
            if (slots_[i] != b) continue;
            if (policy_.evict_slot(int32_t(i))) {
                if (b->prefilled && b->layer < warmed_.size() && warmed_[b->layer] > 0) {
                    --warmed_[b->layer];
                }
                if (used_ > 0) --used_;
                b->prefilled = false;
            }
            break;
        }
    }

    TrimStats trim_to_bytes_locked(std::unique_lock<std::mutex> & lock, size_t target_bytes, bool release_all) noexcept {
        TrimStats result{};
        if (stopping_) return result;

        const size_t block_bytes = index_.max_expert_bytes;
        const auto cancel_eligible_jobs = [&](bool allow_selected) {
            size_t keep = 0;
            for (size_t i = 0; i < jobs_.size(); ++i) {
                auto & job = jobs_[i];
                bool blocked = false;
                for (size_t j = 0; j < job.count; ++j) {
                    const Block * b = job.blocks[j];
                    if (b->state.load(std::memory_order_acquire) == State::reading ||
                        (!allow_selected && trim_selected_mark_[block_index(b)])) {
                        blocked = true;
                        break;
                    }
                }
                if (blocked) {
                    if (keep != i) jobs_[keep] = job;
                    ++keep;
                } else {
                    for (size_t j = 0; j < job.count; ++j) {
                        Block * b = job.blocks[j];
                        if (trim_selected_mark_[block_index(b)]) {
                            clear_selected_block_locked(b);
                        }
                        evict_empty_slot_block_locked(b);
                        b->predicted = false;
                        b->prefilled = false;
                        b->state.store(State::empty, std::memory_order_release);
                    }
                }
            }
            jobs_.resize(keep);
        };

        refresh_selected_marks_locked();
        bool protect_selected = active_pins_ > 0 || preparing_ || waiting_ > 0;
        // When quiescent (!protect_selected), cancel ALL unstarted queued jobs
        // regardless of `release_all` so background readers never wake up after
        // trim() returns and allocate past `target_bytes`.
        cancel_eligible_jobs(!protect_selected);

        while (!protect_selected) {
            if (any_reading_locked()) {
                done_.wait(lock, [this] {
                    return stopping_ || !any_reading_locked();
                });
                if (stopping_) return result;
            }
            refresh_selected_marks_locked();
            protect_selected = active_pins_ > 0 || preparing_ || waiting_ > 0;
            if (protect_selected) break;
            cancel_eligible_jobs(true);
            if (!any_reading_locked() && jobs_.empty()) break;
        }

        // Reconcile any unbacked / failed occupied slots so policy occupancy
        // and allocated slot counts remain consistent even when returning early.
        for (size_t i = 0; i < capacity_; ++i) {
            Block * b = slots_[i];
            if (b->pending() || b->alloc) continue;
            if (protect_selected && trim_selected_mark_[block_index(b)]) continue;
            if (policy_.evict_slot(int32_t(i))) {
                if (trim_selected_mark_[block_index(b)]) clear_selected_block_locked(b);
                if (b->prefilled && b->layer < warmed_.size() && warmed_[b->layer] > 0) {
                    --warmed_[b->layer];
                }
                if (used_ > 0) --used_;
                b->prefilled = false;
                b->state.store(State::empty, std::memory_order_release);
            }
        }

        size_t cur_bytes = count_allocated_blocks_locked() * block_bytes;
        result.bytes_before = cur_bytes;
        result.bytes_after = cur_bytes;
        if (cur_bytes == 0 || (!release_all && cur_bytes <= target_bytes)) {
            result.slots_remaining = count_allocated_slots_locked();
            return result;
        }

        size_t freed_blocks = 0;
        auto release_non_slot_pool = [&](std::vector<Block *> & pool) {
            for (Block * b : pool) {
                if (!release_all && cur_bytes <= target_bytes) break;
                if (b->pending()) continue;
                const bool sel = trim_selected_mark_[block_index(b)] != 0;
                if (protect_selected && sel) continue;
                if (sel) clear_selected_block_locked(b);
                b->predicted = false;
                b->prefilled = false;
                b->state.store(State::empty, std::memory_order_release);
                if (b->alloc) {
                    b->alloc.reset();
                    cur_bytes -= block_bytes;
                    ++freed_blocks;
                    ++result.scratch_released;
                }
            }
        };

        // 1. Release idle lookahead hints first (zero cache hit penalty).
        release_non_slot_pool(hints_);
        // 2. Release idle prefill/overflow scratch next.
        release_non_slot_pool(scratch_);
        // 3. Release any unowned slot buffers left from earlier failures/evictions.
        if (release_all || cur_bytes > target_bytes) {
            for (size_t i = 0; i < capacity_; ++i) {
                if (!release_all && cur_bytes <= target_bytes) break;
                if (policy_.slot_occupied(int32_t(i))) continue;
                Block * b = slots_[i];
                if (b->pending()) continue;
                const bool sel = trim_selected_mark_[block_index(b)] != 0;
                if (protect_selected && sel) continue;
                if (sel) clear_selected_block_locked(b);
                b->predicted = false;
                b->prefilled = false;
                b->state.store(State::empty, std::memory_order_release);
                if (b->alloc) {
                    b->alloc.reset();
                    cur_bytes -= block_bytes;
                    ++freed_blocks;
                    ++result.scratch_released;
                }
            }
        }

        // 4. Evict resident cache slots.
        if (release_all && !protect_selected && !any_reading_locked() && jobs_.empty()) {
            for (size_t i = 0; i < capacity_; ++i) {
                Block * b = slots_[i];
                if (policy_.slot_occupied(int32_t(i))) ++result.slots_evicted;
                b->predicted = false;
                b->prefilled = false;
                b->state.store(State::empty, std::memory_order_release);
                if (b->alloc) {
                    b->alloc.reset();
                    cur_bytes -= block_bytes;
                    ++freed_blocks;
                }
            }
            std::fill(selected_.begin(), selected_.end(), nullptr);
            std::fill(trim_selected_mark_.begin(), trim_selected_mark_.end(), 0);
            policy_.clear();
            used_ = 0;
            std::fill(warmed_.begin(), warmed_.end(), 0);
        } else {
            auto evict_pass = [&](bool skip_selected) {
                while (release_all || cur_bytes > target_bytes) {
                    for (size_t i = 0; i < capacity_; ++i) {
                        const Block * b = slots_[i];
                        trim_protected_slots_[i] =
                            (b->pending() || (skip_selected && trim_selected_mark_[block_index(b)])) ? 1 : 0;
                    }
                    const size_t need = release_all
                        ? capacity_
                        : (cur_bytes - target_bytes + block_bytes - 1) / block_bytes;
                    if (!policy_.evict_coldest_batch(need, trim_protected_slots_, trim_evicted_)) {
                        break;
                    }
                    for (const int32_t s : trim_evicted_) {
                        Block * b = slots_[size_t(s)];
                        if (trim_selected_mark_[block_index(b)]) {
                            clear_selected_block_locked(b);
                        }
                        if (b->prefilled && b->layer < warmed_.size() && warmed_[b->layer] > 0) {
                            --warmed_[b->layer];
                        }
                        if (used_ > 0) --used_;
                        b->prefilled = false;
                        b->state.store(State::empty, std::memory_order_release);
                        ++result.slots_evicted;
                        if (b->alloc) {
                            b->alloc.reset();
                            cur_bytes -= block_bytes;
                            ++freed_blocks;
                        }
                    }
                }
            };
            // Always prefer evicting non-selected cold slots first.
            evict_pass(/*skip_selected=*/true);
            // If quiescent and still above target, allow evicting idle selected slots.
            if (!protect_selected && (release_all || cur_bytes > target_bytes)) {
                evict_pass(/*skip_selected=*/false);
            }
        }

        result.bytes_after = cur_bytes;
        result.cpu_reclaimed = freed_blocks * block_bytes;
        result.reclaimed_bytes = result.cpu_reclaimed;
        result.bytes_before = result.bytes_after + result.cpu_reclaimed;
        result.slots_remaining = count_allocated_slots_locked();
        return result;
    }

public:
    class ScopedPin {
        Cache * cache_ = nullptr;
    public:
        ScopedPin() = default;
        explicit ScopedPin(Cache * c) noexcept : cache_(c) {}
        ScopedPin(const ScopedPin &) = delete;
        ScopedPin & operator=(const ScopedPin &) = delete;
        ScopedPin(ScopedPin && other) noexcept : cache_(other.cache_) { other.cache_ = nullptr; }
        ScopedPin & operator=(ScopedPin && other) noexcept {
            if (this != &other) {
                release();
                cache_ = other.cache_;
                other.cache_ = nullptr;
            }
            return *this;
        }
        ~ScopedPin() { release(); }
        void release() noexcept {
            if (!cache_) return;
            std::lock_guard<std::mutex> lock(cache_->mu_);
            if (cache_->active_pins_ > 0) --cache_->active_pins_;
            cache_ = nullptr;
        }
    };

    ScopedPin pin() noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        ++active_pins_;
        return ScopedPin(this);
    }

    struct BlockView {
        const uint8_t * bytes = nullptr;
        uint64_t gpu_addr = 0;
        uint64_t device_gen = 0;
    };

    Cache(const ExpertIndex & index, const ProviderOptions & opt,
          std::shared_ptr<BlockAllocator> allocator = nullptr)
        : index_(index), options_(opt),
          hints_count_(opt.readers ? std::min(opt.prefetch_limit, index.max_experts) : 0),
          capacity_(capacity(index, opt, hints_count_)),
          total_blocks_(capacity_ + index.max_experts + hints_count_),
          last_layer_(index.layers.size() - 1),
          policy_(int32_t(index.layers.size()), int32_t(index.max_experts), int32_t(capacity_)),
          blocks_(new Block[total_blocks_]),
          slots_(capacity_), scratch_(index.max_experts), hints_(hints_count_),
          selected_(index.max_experts), mask_(index.max_experts), warmed_(index.layers.size()),
          trim_selected_mark_(total_blocks_), trim_protected_slots_(capacity_),
          allocator_(std::move(allocator)) {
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
        trim_evicted_.reserve(capacity_);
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
        for (auto & job : jobs_) {
            for (size_t j = 0; j < job.count; ++j) {
                job.blocks[j]->state.store(State::empty, std::memory_order_release);
            }
        }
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
        preparing_ = true;
        struct PrepareGuard {
            Cache * self;
            ~PrepareGuard() {
                self->preparing_ = false;
                self->done_.notify_all();
            }
        } guard{this};
        while (!jobs_.empty()) {
            auto job = jobs_.back();
            jobs_.pop_back();
            ActiveJob active = begin_job_locked(job);
            lock.unlock();
            execute(std::move(active));
            lock.lock();
        }
    }

    // Only the provider holding the current operator lease may take this
    // snapshot. Publication is monotonic until the next prepare().
    bool ready(size_t expert) const {
        std::lock_guard<std::mutex> lock(mu_);
        auto * block = expert < selected_.size() ? selected_[expert] : nullptr;
        return block && block->state.load(std::memory_order_acquire) == State::ready;
    }

    BlockView get_view(size_t expert) {
        std::unique_lock<std::mutex> lock(mu_);
        auto * block = expert < selected_.size() ? selected_[expert] : nullptr;
        if (!block) return {};
        if (block->pending()) {
            using Clock = std::chrono::steady_clock;
            if (waiting_++ == 0) wait_start_ = Clock::now();
            done_.wait(lock, [block] { return !block->pending(); });
            if (--waiting_ == 0) {
                stats_.wait_us += std::chrono::duration<double, std::micro>(Clock::now() - wait_start_).count();
            }
        }
        if (block->state.load(std::memory_order_acquire) != State::ready || !block->alloc.data) {
            return {};
        }
        return {block->alloc.data, block->alloc.gpu_addr, block->alloc.device_gen};
    }

    const uint8_t * get(size_t expert) {
        return get_view(expert).bytes;
    }

    size_t depth() const {
        std::lock_guard<std::mutex> lock(mu_);
        return depth_locked();
    }

    void prefetch(size_t target, const std::vector<int32_t> & ranked) {
        std::lock_guard<std::mutex> lock(mu_);
        const size_t limit = depth_locked();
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

    size_t allocated_bytes() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return count_allocated_blocks_locked() * index_.max_expert_bytes;
    }

    size_t occupied_slots() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return used_;
    }

    size_t allocated_slots() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return count_allocated_slots_locked();
    }

    TrimStats trim_to_bytes(size_t target_bytes) noexcept {
        try {
            std::unique_lock<std::mutex> lock(mu_);
            return trim_to_bytes_locked(lock, target_bytes, target_bytes == 0);
        } catch (...) {
            return {};
        }
    }

    TrimStats trim_ratio(double keep_ratio) noexcept {
        try {
            std::unique_lock<std::mutex> lock(mu_);
            if (stopping_) return {};
            if (!(keep_ratio > 0.0)) {
                return trim_to_bytes_locked(lock, 0, true);
            }
            const size_t cur = count_allocated_blocks_locked() * index_.max_expert_bytes;
            if (keep_ratio >= 1.0) {
                TrimStats s{};
                s.bytes_before = cur;
                s.bytes_after = cur;
                s.slots_remaining = count_allocated_slots_locked();
                return s;
            }
            const size_t target = static_cast<size_t>(std::floor(static_cast<double>(cur) * keep_ratio));
            return trim_to_bytes_locked(lock, target, false);
        } catch (...) {
            return {};
        }
    }

    TrimStats trim(TrimLevel level) noexcept {
        switch (level) {
            case TrimLevel::moderate: return trim_ratio(0.5);
            case TrimLevel::low:      return trim_ratio(0.25);
            case TrimLevel::critical: return reclaim();
        }
        return reclaim();
    }

    TrimStats reclaim() noexcept {
        return trim_to_bytes(0);
    }

    Counters counters() const {
        std::lock_guard<std::mutex> lock(mu_);
        return stats_;
    }
};

} // namespace portable_moe
