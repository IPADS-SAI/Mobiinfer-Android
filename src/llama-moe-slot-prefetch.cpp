// MoE slot runtime: background lookahead expert prefetcher (lookahead_expert_prefetch).

#include "llama-moe-slot-impl.h"

namespace llama_moe_detail {

void lookahead_expert_prefetch::init(int32_t slots, int32_t experts, int32_t last_moe,
          const llama_moe_env_config & env,
          std::function<read_result(int, int, int, bool, llama_moe::slot_manager::ticket)> fn, moe_handoff_trace * trace_sink) {
#if defined(__linux__)
    moe_install_segv_backtrace(env.sigsegv_bt);
#endif
    io_pool.configure(env);
    cancel_stale = env.prefetch_cancel_stale;
    moe_set_io_demand_priority(env.io_demand_priority);
    pin_non_prime_cfg   = env.pin_non_prime;
    io_nice_cfg         = env.io_nice;
    merge_prefetch_mode = env.merge_prefetch;
    handoff = trace_sink;
    n_slots = slots;
    n_expert = experts;
    last_moe_layer = last_moe;
    refresh = env.prefetch_refresh();
    refresh_schedule.resize((size_t) last_moe + 1);
    static_assert(kMaxDepth == llama_moe::prefetch_schedule::max_reads, "prefetch budget width changed");
    read_fn = std::move(fn);
    timing_enabled = env.prefetch_timing;
    trace_enabled  = env.prefetch_trace;
    timings.resize((size_t) last_moe + 1);
    ready = true;

    int want = 0;
    if (env.lookahead_prefetch) {
        want = env.lookahead_depth_present ? env.lookahead_depth : 8;
    } else {
        moe_log("lookahead-prefetch: off (LLAMA_MOE_LOOKAHEAD_PREFETCH=%s)",
                env.lookahead_prefetch_raw.empty() ? "unset" : env.lookahead_prefetch_raw.c_str());
    }
    read_n    = env.prefetch_read;
    queue_cap = env.prefetch_queue;
    n_worker  = env.prefetch_workers > 0 ? env.prefetch_workers : env.io_threads;
    set_depth(want);
    if (read_n < 0 || read_n > depth) {
        read_n = depth;                     // 默认与 depth 一致（旧行为）
    }
}


void lookahead_expert_prefetch::set_depth(int32_t want) {
    if (!ready) {
        return;
    }
    const int32_t configured = want;
    want = llama_moe_slot_runtime::normalize_prefetch_depth(n_slots, want);
    if (configured > 0 && want == 0) {
        moe_log("lookahead-prefetch: off, bank %d too small for depth %d", (int) n_slots, (int) configured);
    }
    const int32_t cur = enabled ? depth : 0;
    if (want == cur && (want == 0 || !workers.empty())) {
        return;
    }

    {
        std::unique_lock<std::mutex> lk(mtx);
        cv_done.wait(lk, [this]() { return !queue.empty() ? false : jobs.empty(); });
        arm_layer = -1;
        arm_n = 0;
        if (want > 0) {
            depth = want;
            enabled = true;
        } else {
            enabled = false;
        }
    }

    if (enabled && workers.empty()) {
        quit = false;
        const int32_t n = std::max(1, n_worker);
        try {
            for (int32_t i = 0; i < n; ++i) workers.emplace_back([this]() {
                moe_configure_io_worker_thread("moe-prefetch", pin_non_prime_cfg, io_nice_cfg);
                worker_loop();
            });
        } catch (...) { stop(); throw; }
    }

    if (enabled) {
        moe_log("lookahead-prefetch: on depth=%d reserved=[%d,%d) workers=%d queue_cap=%d",
                (int) depth, (int) slot_floor(), (int) n_slots,
                (int) workers.size(), (int) queue_cap);
    } else {
        moe_log("lookahead-prefetch: off (depth=0)");
    }
}


void lookahead_expert_prefetch::stop() {
    {
        std::lock_guard<std::mutex> lk(mtx);
        quit = true;
    }
    cv_go.notify_all();
    for (auto & t : workers) {
        if (t.joinable()) {
            t.join();
        }
    }
    workers.clear();
    enabled = false;
}


void lookahead_expert_prefetch::drain() {
    if (!enabled) {
        return;
    }
    std::unique_lock<std::mutex> lk(mtx);
    cv_done.wait(lk, [this]() { return queue.empty() && jobs.empty(); });
    arm_layer = -1;
    arm_n = 0;
}


void lookahead_expert_prefetch::report() const {
    if (n_armed.load(std::memory_order_relaxed) == 0) {
        return;
    }
    const uint64_t armed = n_armed.load(std::memory_order_relaxed);
    const uint64_t hits = n_hits.load(std::memory_order_relaxed);
    const uint64_t preds = armed * (uint64_t) depth;
    if (window_mode) {
        // 窗口模式下命中由窗口 LRU 负责统计（cache-summary 的 window_hit），
        // `n_hits` 在这里**结构性恒为 0**（老实现也如此）。打「0.0%」会误导，
        // 所以明确写 n/a 并指向真正的计数器。
        moe_log("lookahead-prefetch: armed=%llu hits=n/a（窗口模式，命中看 cache-summary 的 window_hit）"
                " read=%llu published=%llu",
            (unsigned long long) armed,
            (unsigned long long) n_pred_read.load(),
            (unsigned long long) n_pred_published.load());
        return;
    }
    moe_log("lookahead-prefetch: armed=%llu hits=%llu (%.1f%% of predictions)",
        (unsigned long long) armed,
        (unsigned long long) hits,
        preds ? 100.0 * (double) hits / (double) preds : 0.0);
}


void lookahead_expert_prefetch::observe_demand(int layer, uint64_t epoch, int rows) {
    if (refresh) {
        cancel_refresh_tasks([&](const task & t) {
            return llama_moe::prefetch_schedule::due(t.epoch, t.layer, epoch, layer);
        }, true);
    } else if (enabled && cancel_stale &&
               queued_count.load(std::memory_order_acquire) > 0) {
        // Even when refresh=0 (default), cancel queued FIFO prefetch tasks that are
        // already due/expired once demand reaches (epoch, layer). Prevents wasted
        // UFS reads and st.mutex contention for layers that have already arrived.
        std::vector<task> removed_managed;
        {
            std::lock_guard<std::mutex> lock(mtx);
            if (!queue.empty()) {
                size_t managed_stale = 0;
                for (const auto & t : queue) {
                    const bool stale = t.to_window
                        ? llama_moe::prefetch_schedule::due(t.epoch, t.layer, epoch, layer)
                        : llama_moe::prefetch_schedule::earlier(t.epoch, t.layer, epoch, layer);
                    if (stale && t.request && cancel_fn) {
                        ++managed_stale;
                    }
                }
                if (managed_stale > 0) {
                    removed_managed.reserve(managed_stale);
                }
                for (auto it = queue.begin(); it != queue.end(); ) {
                    const bool stale = it->to_window
                        ? llama_moe::prefetch_schedule::due(it->epoch, it->layer, epoch, layer)
                        : llama_moe::prefetch_schedule::earlier(it->epoch, it->layer, epoch, layer);
                    if (!stale) {
                        ++it;
                        continue;
                    }
                    const task t = *it;
                    it = queue.erase(it);
                    if (t.request && cancel_fn) {
                        removed_managed.push_back(t);
                    } else {
                        ++refresh_cancelled;
                        ++refresh_expired;
                        n_pred_skipped.fetch_add(1, std::memory_order_relaxed);
                        if (handoff) {
                            handoff->emit("PREFETCH_EXPIRE",
                                handoff_request({t.job, t.epoch, t.layer, t.rows, "prefetch", 0,
                                                 t.to_window ? "window" : "bank"}, t.request),
                                t.expert, t.slot, 0);
                        }
                        auto jit = jobs.find(t.job);
                        if (jit != jobs.end() && --jit->second.remaining == 0) {
                            const auto done = jit->second;
                            jobs.erase(jit);
                            --pending_jobs;
                            if (timing_enabled && done.layer >= 0 && (size_t) done.layer < timings.size()) {
                                ++timings[(size_t) done.layer].jobs;
                            }
                            if (handoff) {
                                handoff->emit("JOB_DONE", {done.id, done.epoch, done.layer, done.rows, "prefetch", 0,
                                                           done.to_window ? "window" : "bank"});
                            }
                            cv_done.notify_all();
                        }
                    }
                }
                sync_queued_count_locked();
            }
        }
        if (!removed_managed.empty()) {
            std::exception_ptr error;
            for (const auto & t : removed_managed) {
                bool cancelled = false;
                try { cancelled = cancel_fn(t.layer, t.request); }
                catch (...) { if (!error) error = std::current_exception(); }
                std::lock_guard<std::mutex> lock(mtx);
                if (cancelled) {
                    ++refresh_cancelled;
                    ++refresh_expired;
                }
                n_pred_skipped.fetch_add(1, std::memory_order_relaxed);
                if (handoff) {
                    handoff->emit("PREFETCH_EXPIRE",
                        handoff_request({t.job, t.epoch, t.layer, t.rows, "prefetch", 0, "window"}, t.request),
                        t.expert, t.request.slot, cancelled ? 0 : -1);
                }
                finish_refresh_task_locked(t);
            }
            if (error) std::rethrow_exception(error);
        }
    }
    if (!timing_enabled || layer < 0 || layer >= (int) timings.size()) return;
    const int64_t demand_ns = now_ns();
    std::lock_guard<std::mutex> lk(mtx);
    auto & t = timings[(size_t) layer];
    if (t.arm_ns > 0 && t.epoch == epoch) {
        // 本层还有 task 没读完 = 迟到（老的判定是「唯一的那个 job 还在跑」，
        // 现在队列里可能有多个 job，所以按**本层**是否还有剩余任务判）。
        bool still_pending = false;
        for (const auto & kv : jobs) {
            if (kv.second.layer == layer) { still_pending = true; break; }
        }
        if (trace_enabled) {
            moe_log("prefetch-demand: layer=%d epoch=%llu rows=%d window_us=%.3f late=%d",
                    layer, (unsigned long long) epoch, rows, (demand_ns - t.arm_ns) / 1000.0,
                    (int) still_pending);
        }
        t.overlap_ns += std::max<int64_t>(0, demand_ns - t.arm_ns);
        t.overlap_n++;
        if (still_pending) t.late_n++;
        t.arm_ns = 0;
    }
}


void lookahead_expert_prefetch::report_completed() const {
    moe_log("prefetch-refresh-summary: enabled=%d plans=%llu near_updates=%llu far_created=%llu near_created=%llu cancelled=%llu expired=%llu queued_reprioritized=%llu",
            (int) refresh, (unsigned long long) refresh_plans, (unsigned long long) refresh_near_updates,
            (unsigned long long) refresh_far_created, (unsigned long long) refresh_near_created,
            (unsigned long long) refresh_cancelled, (unsigned long long) refresh_expired,
            (unsigned long long) refresh_reprioritized);
    moe_log("prefetch-summary: read=%llu published=%llu discarded=%llu skipped=%llu errors=%llu",
            (unsigned long long) n_pred_read.load(),
            (unsigned long long) n_pred_published.load(),
            (unsigned long long) n_pred_discarded.load(),
            (unsigned long long) n_pred_skipped.load(),
            (unsigned long long) n_pred_errors.load());
    if (!timing_enabled) return;
    for (size_t layer = 0; layer < timings.size(); ++layer) {
        const auto & t = timings[layer];
        if (!t.jobs && !t.overlap_n) continue;
        // 口径（老版本没写清，容易被误读）：
        //   overlap_samples = 需求观测次数（**per-hop**，一层一次）
        //   late_demands    = 其中「需求到达时本层还有 task 没读完」的次数（per-hop，
        //                     老实现叫 late_jobs，是 per-job，口径已变）
        //   jobs            = 完成的任务组数（per-job）  read_experts = 实际读的专家数（per-task）
        moe_log("prefetch-timing: layer=%zu overlap_samples=%llu overlap_mean_us=%.3f "
                "late_demands=%llu read_jobs=%llu read_experts=%llu read_us_per_expert=%.3f",
                layer, (unsigned long long) t.overlap_n,
                t.overlap_n ? t.overlap_ns / (1000.0 * t.overlap_n) : 0.0,
                (unsigned long long) t.late_n, (unsigned long long) t.jobs,
                (unsigned long long) t.reads,
                t.reads ? t.read_wall_ns / (1000.0 * t.reads) : 0.0);
    }
}


void lookahead_expert_prefetch::take(int32_t layer, std::vector<hit> & out) {
    if (!enabled || window_mode) {
        // In window_mode, workers publish directly into target layer windows and
        // arm_layer/arm_n are never read, so skip locking lookahead.mtx completely.
        return;
    }
    std::unique_lock<std::mutex> lk(mtx);

    // 乒乓模式：worker 写尾部专用区 [slot_floor, n_slots)，主路径只用
    // [0, slot_floor)（见 process() 里 alloc_hi = slot_floor），两者**不重叠**，
    // 所以不需要等 worker。
    //
    // 以前这里无条件 cv_done.wait()，等的是**整批 K 个专家**（含主路径根本
    // 不需要的那些）。实测代价很大：K=8 时每 token 白等 54.6ms、K=16 时 259ms
    // —— 比整步还长，直接把预读的收益吃光。
    // 现在改成：**只接受已经完成、且正是本层**的预读结果；没好的就跳过，
    // 主路径按未命中正常读（本来也要读）。
    if (!jobs.empty()) {
        // 结果还没好。arm_layer 仍是上一次的值，下面的一致性检查会拦住它。
        return;
    }
    if (arm_layer != layer || arm_n <= 0) {
        arm_layer = -1;
        arm_n = 0;
        return;
    }
    const int32_t base = bank_base(arm_bank);
    for (int k = 0; k < arm_n; ++k) {
        if (arm_expert[k] >= 0) {
            out.push_back({ arm_expert[k], base + k });
        }
    }
    arm_layer = -1;
    arm_n = 0;
}


void lookahead_expert_prefetch::finish_refresh_task_locked(const task & t) {
    auto it = jobs.find(t.job);
    if (it == jobs.end() || it->second.remaining <= 0) throw std::logic_error("unbalanced refreshed prefetch job");
    if (--it->second.remaining) return;
    const auto done = it->second;
    jobs.erase(it); --pending_jobs;
    if (timing_enabled) ++timings[(size_t) done.layer].jobs;
    if (handoff) handoff->emit("JOB_DONE", {t.job, done.epoch, done.layer, done.rows, "prefetch", 0, "window"});
    cv_done.notify_all();
}


void lookahead_expert_prefetch::refreshed_predictions_into(int32_t layer, uint64_t epoch, std::vector<int32_t> & out) {
    std::lock_guard<std::mutex> lock(mtx);
    const auto * p = refresh_schedule.find(layer, epoch);
    if (p) {
        out.assign(p->experts.begin(), p->experts.begin() + p->spent);
    } else {
        out.clear();
    }
}


bool lookahead_expert_prefetch::arm_refreshed(int32_t layer, const std::vector<int32_t> & pred, uint64_t epoch, int rows, bool near,
                                              std::vector<int32_t> * out_armed) {
    auto context = moe_handoff_context{0, epoch, layer, rows, "prefetch", 0, "window"};
    moe_handoff_arm_span arm_span(handoff, context);
    auto fill_out_armed_locked = [&]() {
        if (!out_armed) return;
        const auto * p = refresh_schedule.find(layer, epoch);
        if (p) {
            out_armed->assign(p->experts.begin(), p->experts.begin() + p->spent);
        } else {
            out_armed->clear();
        }
    };
    std::unique_lock<std::mutex> lock(mtx);
    if (near) {
        if (!refresh_schedule.refine(layer, epoch)) return false;
        ++refresh_near_updates;
    } else {
        if (!refresh_schedule.begin(layer, epoch, read_n)) return false;
        ++refresh_plans;
    }
    if (handoff) handoff->emit(near ? "REFRESH_NEAR" : "REFRESH_PLAN", context, -1, -1,
        refresh_schedule.allowance(layer, epoch, near));
    if (near && !queue.empty()) {
        // Check under the existing lock whether any queued task for (layer, epoch) is obsolete;
        // only drop mtx and run cancel_refresh_tasks when an actual cancellation is needed.
        const bool need_cancel = std::any_of(queue.begin(), queue.end(), [&](const task & t) {
            return t.request && t.epoch == epoch && t.layer == layer &&
                   std::find(pred.begin(), pred.end(), t.expert) == pred.end();
        });
        if (need_cancel) {
            lock.unlock();
            cancel_refresh_tasks([&](const task & t) {
                return t.epoch == epoch && t.layer == layer && std::find(pred.begin(), pred.end(), t.expert) == pred.end();
            }, false);
            lock.lock();
        }
    }

    const int32_t limit = refresh_schedule.allowance(layer, epoch, near);
    if (!enabled || quit || !limit || pred.empty()) {
        fill_out_armed_locked();
        return true;
    }
    if (handoff) handoff->emit("ARM_ATTEMPT", context);
    auto existing = std::find_if(jobs.begin(), jobs.end(), [&](const auto & entry) {
        return entry.second.to_window && entry.second.layer == layer && entry.second.epoch == epoch;
    });
    const bool new_job = existing == jobs.end();
    if (new_job && pending_jobs >= std::max(1, queue_cap)) {
        ++n_arm_skipped;
        if (handoff) handoff->emit("ARM_SKIP", context, -1, -1, pending_jobs);
        fill_out_armed_locked();
        return true;
    }
    const uint64_t id = new_job ? next_job++ : existing->first;
    context.job_id = id;
    arm_span.accept();
    const int64_t submitted_ns = timing_enabled || (handoff && handoff->enabled()) ? now_ns() : 0;
    if (new_job) {
        job_meta job; job.layer = layer; job.epoch = epoch; job.rows = rows;
        job.arm_ns = submitted_ns; job.to_window = true;
        job.id = id;
        jobs.emplace(id, job); ++pending_jobs;
        // In refresh mode these two markers carry the admission upper
        // bound, not a byte/task count. REFRESH_ENQUEUE is the actual ledger.
        if (handoff) {
            handoff->emit("ARM_ACCEPT", context, -1, -1, limit);
            handoff->emit("JOB_BEGIN", context, -1, -1, limit);
        }
    }
    // This submission guard prevents a far worker from erasing a job while
    // near registration temporarily releases mtx to enter the layer mutex.
    ++jobs.at(id).remaining;
    const auto * plan = refresh_schedule.find(layer, epoch);
    const auto prior = *plan;
    lock.unlock();

    std::array<task, kMaxDepth> tasks;
    int32_t count = 0;
    try {
        std::array<int32_t, kMaxDepth> seen{};
        int32_t seen_count = 0;
        std::mutex * tgt_mtx = (layer_mutex_fn && enqueue_unlocked_fn) ? layer_mutex_fn(layer) : nullptr;
        std::unique_lock<std::mutex> layer_lk;
        if (tgt_mtx) {
            layer_lk = std::unique_lock<std::mutex>(*tgt_mtx);
        }
        for (int32_t expert : pred) {
            if (count >= limit) break;
            if (expert < 0 || expert >= n_expert ||
                std::find(prior.experts.begin(), prior.experts.begin() + prior.spent, expert) != prior.experts.begin() + prior.spent) continue;
            // The prediction is already deduplicated by the caller; retain
            // this bounded check for direct callers without heap allocation.
            if (std::find(seen.begin(), seen.begin() + seen_count, expert) != seen.begin() + seen_count) continue;
            const auto registered = tgt_mtx
                ? enqueue_unlocked_fn(layer, expert, epoch, id, rows)
                : enqueue_fn(layer, expert, epoch, id, rows);
            if (registered.action != llama_moe::slot_manager::outcome::created) continue;
            seen[(size_t) seen_count++] = expert;
            tasks[(size_t) count++] = task{layer, -1, true, expert, id, submitted_ns, epoch, rows, registered.request};
        }
        if (layer_lk.owns_lock()) {
            layer_lk.unlock();
        }
        lock.lock();
        if (quit) throw std::runtime_error("MoE prefetch stopped during refresh");
        auto & job = jobs.at(id);
        if (job.n + count > kMaxDepth) throw std::logic_error("refreshed prefetch job exceeds its read budget");
        size_t pushed = 0;
        try {
            for (int i = 0; i < count; ++i) {
                queue.push_back(tasks[(size_t) i]); ++pushed;
                if (handoff && handoff->enabled()) {
                    const auto & t = tasks[(size_t) i];
                    handoff->emit("QUEUE_ENQUEUE", handoff_request(context, t.request),
                        t.expert, t.request.slot, (int32_t) queue.size());
                }
            }
        } catch (...) {
            while (pushed) { queue.pop_back(); --pushed; }
            sync_queued_count_locked();
            throw;
        }
        sync_queued_count_locked();
        for (int i = 0; i < count; ++i) {
            const auto & t = tasks[(size_t) i];
            refresh_schedule.created(layer, epoch, t.expert);
            job.expert[job.n++] = t.expert;
            if (handoff) handoff->emit("REFRESH_ENQUEUE", handoff_request(context, t.request),
                t.expert, t.request.slot, near ? 1 : 0);
        }
        job.remaining += count;
        if (near) refresh_near_created += count; else refresh_far_created += count;
        if (timing_enabled) { timings[(size_t) layer].epoch = epoch; timings[(size_t) layer].arm_ns = submitted_ns; }
        ++n_armed;
        finish_refresh_task_locked(task{layer, -1, true, -1, id, submitted_ns, epoch, rows, {}});
        fill_out_armed_locked();
        lock.unlock();
        if (count == 1) {
            cv_go.notify_one();
        } else if (count > 1) {
            cv_go.notify_all();
        }
    } catch (...) {
        const auto error = std::current_exception();
        if (lock.owns_lock()) lock.unlock();
        for (int i = 0; i < count; ++i) {
            try { cancel_fn(layer, tasks[(size_t) i].request); } catch (...) {}
        }
        lock.lock();
        if (handoff) handoff->emit("REFRESH_SUBMIT_FAILED", context, -1, -1, -1);
        finish_refresh_task_locked(task{layer, -1, true, -1, id, submitted_ns, epoch, rows, {}});
        lock.unlock(); cv_done.notify_all();
        std::rethrow_exception(error);
    }
    return true;
}


bool lookahead_expert_prefetch::arm_managed(int32_t layer, const std::vector<int32_t> & pred, uint64_t epoch, int rows) {
    moe_handoff_context context = {0, epoch, layer, rows, "prefetch", 0, "window"};
    if (!enabled || layer < 1 || layer > last_moe_layer || pred.empty()) {
        if (handoff) handoff->emit("ARM_SKIP_INVALID", context);
        return false;
    }
    if (read_n <= 0) {
        ++n_predict_only;
        if (handoff) handoff->emit("ARM_SKIP_PREDICT_ONLY", context);
        return false;
    }
    job_meta job;
    std::unique_lock<std::mutex> lock(mtx);
    if (pending_jobs >= std::max(1, queue_cap)) {
        ++n_arm_skipped;
        if (handoff) handoff->emit("ARM_SKIP", context, -1, -1, pending_jobs);
        return false;
    }
    if (arm_seen.size() != (size_t) n_expert) {
        arm_seen.resize((size_t) n_expert);
    }
    if (!arm_seen.empty()) {
        std::memset(arm_seen.data(), 0, arm_seen.size());
    }
    for (int32_t expert : pred) {
        if (job.n >= read_n) break;
        if (expert < 0 || expert >= n_expert || arm_seen[(size_t) expert]) continue;
        arm_seen[(size_t) expert] = 1; job.expert[job.n++] = expert;
    }
    if (!job.n) return false;
    for (int k = job.n; k < kMaxDepth; ++k) job.expert[k] = -1;
    job.layer = layer; job.epoch = epoch; job.rows = rows; job.to_window = true;
    job.arm_ns = timing_enabled || (handoff && handoff->enabled()) ? now_ns() : 0;
    const uint64_t id = next_job++;
    job.id = id;
    context.job_id = id;
    jobs.emplace(id, job); ++pending_jobs;
    if (handoff) { handoff->emit("ARM_ACCEPT", context, -1, -1, job.n); handoff->emit("JOB_BEGIN", context, -1, -1, job.n); }
    lock.unlock();

    std::array<task, kMaxDepth> tasks;
    int count = 0;
    try {
        // No queue mutex is held while the layer authority registers or
        // coalesces requests. Queued entries reserve no physical memory.
        std::mutex * tgt_mtx = (layer_mutex_fn && enqueue_unlocked_fn) ? layer_mutex_fn(layer) : nullptr;
        std::unique_lock<std::mutex> layer_lk;
        if (tgt_mtx) {
            layer_lk = std::unique_lock<std::mutex>(*tgt_mtx);
        }
        for (int k = 0; k < job.n; ++k) {
            const auto registered = tgt_mtx
                ? enqueue_unlocked_fn(layer, job.expert[k], epoch, id, rows)
                : enqueue_fn(layer, job.expert[k], epoch, id, rows);
            if (registered.action != llama_moe::slot_manager::outcome::created) continue;
            tasks[(size_t) count++] = task{layer, -1, true, job.expert[k], id, job.arm_ns, epoch, rows, registered.request};
        }
        if (layer_lk.owns_lock()) {
            layer_lk.unlock();
        }
        lock.lock();
        if (quit) throw std::runtime_error("MoE prefetch stopped during submission");
        size_t pushed = 0;
        try {
            for (int i = 0; i < count; ++i) {
                queue.push_back(tasks[(size_t) i]); ++pushed;
                if (handoff && handoff->enabled()) {
                    const auto & t = tasks[(size_t) i];
                    handoff->emit("QUEUE_ENQUEUE", handoff_request(context, t.request),
                        t.expert, t.request.slot, (int32_t) queue.size());
                }
            }
        } catch (...) {
            while (pushed) { queue.pop_back(); --pushed; }
            sync_queued_count_locked();
            throw;
        }
        sync_queued_count_locked();
        jobs.at(id).remaining = count;
        if (!count) {
            jobs.erase(id); --pending_jobs;
            if (handoff) handoff->emit("JOB_DONE", context);
            cv_done.notify_all();
        }
        if (timing_enabled) { timings[(size_t) layer].epoch = epoch; timings[(size_t) layer].arm_ns = job.arm_ns; }
        ++n_armed;
        lock.unlock();
        if (count == 1) {
            cv_go.notify_one();
        } else if (count > 1) {
            cv_go.notify_all();
        }
    } catch (...) {
        if (lock.owns_lock()) lock.unlock();
        for (int i = 0; i < count; ++i) cancel_fn(layer, tasks[(size_t) i].request);
        lock.lock();
        if (jobs.erase(id)) --pending_jobs;
        if (handoff) handoff->emit("JOB_CANCEL", context, -1, -1, -1);
        lock.unlock(); cv_done.notify_all();
        throw;
    }
    return true;
}


void lookahead_expert_prefetch::arm(int32_t layer_next, const std::vector<int32_t> & pred, uint64_t epoch, int rows) {
    const moe_handoff_context context = {0, epoch, layer_next, rows, "prefetch", 0, window_mode ? "window" : "bank"};
    moe_handoff_arm_span arm_span(handoff, context);
    if (handoff) handoff->emit("ARM_ATTEMPT", context);
    if (enqueue_fn && window_mode) {
        if (arm_managed(layer_next, pred, epoch, rows)) arm_span.accept();
        return;
    }
    // rows 只用于日志；队列化之后 job 里不再记它（完成时按层聚合）。
    GGML_UNUSED(rows);
    if (!enabled || layer_next < 1 || layer_next > last_moe_layer || pred.empty()) {
        if (handoff) handoff->emit("ARM_SKIP_INVALID", context);
        return;
    }

    // read_n == 0：只要预测、不读盘。这是「缓存 + 预测」的轻量组合形态。
    // 预测本身由调用方（impl::process）存下来供淘汰参考。
    if (read_n <= 0) {
        n_predict_only.fetch_add(1, std::memory_order_relaxed);
        if (handoff) handoff->emit("ARM_SKIP_PREDICT_ONLY", context);
        return;
    }

    job_meta job;
    std::unique_lock<std::mutex> lk(mtx);
    // 队列深度按**job 数**算：窗口模式下允许多层同时在飞（跨层流水的前提），
    // 乒乓模式下只能有 1 个（slot 是 [base, base+depth) 的固定区，两层同奇偶会撞）。
    const int32_t cap = window_mode ? std::max(1, queue_cap) : 1;
    if (pending_jobs >= cap) {
        // 队列满 = 读真的跟不上算。这个计数就是「流水不够深」的直接度量。
        n_arm_skipped.fetch_add(1, std::memory_order_relaxed);
        if (handoff) handoff->emit("ARM_SKIP", context, -1, -1, pending_jobs);
        return;
    }
    std::vector<uint8_t> seen((size_t) n_expert, 0);
    for (int32_t e : pred) {
        if (job.n >= read_n) {   // 只读 read_n 个（<= depth）；read_n==0 已在上面返回
            break;
        }
        if (e < 0 || e >= n_expert || seen[(size_t) e]) {
            continue;
        }
        seen[(size_t) e] = 1;
        job.expert[job.n++] = e;
    }
    if (job.n <= 0) {
        return;
    }
    for (int k = job.n; k < kMaxDepth; ++k) {
        job.expert[k] = -1;
    }
    job.layer     = layer_next;
    job.remaining = job.n;
    job.to_window = window_mode;
    job.arm_ns    = timing_enabled || (handoff && handoff->enabled()) ? now_ns() : 0;
    job.epoch = epoch; job.rows = rows;
    const uint64_t id = next_job++;
    job.id = id;
    jobs.emplace(id, job);
    pending_jobs++;
    arm_span.accept();
    if (handoff) { auto c = context; c.job_id = id; handoff->emit("ARM_ACCEPT", c, -1, -1, job.n); handoff->emit("JOB_BEGIN", c, -1, -1, job.n); }

    // 语义在这里固化：worker 只认 task::to_window，不再回头看全局的 window_mode。
    const int32_t base = bank_base(layer_next & 1);
    auto qctx = context; qctx.job_id = id;
    for (int k = 0; k < job.n; ++k) {
        queue.push_back(task{ layer_next, base + k, window_mode, job.expert[k], id, job.arm_ns, epoch, rows, {} });
        if (handoff && handoff->enabled()) {
            handoff->emit("QUEUE_ENQUEUE", qctx, job.expert[k], -1, (int32_t) queue.size());
        }
    }
    sync_queued_count_locked();
    if (timing_enabled) {
        auto & t = timings[(size_t) layer_next];
        t.epoch = epoch;
        t.arm_ns = job.arm_ns;
    }
    n_armed.fetch_add(1, std::memory_order_relaxed);
    lk.unlock();
    if (job.n == 1) {
        cv_go.notify_one();
    } else if (job.n > 1) {
        cv_go.notify_all();
    }
}


void lookahead_expert_prefetch::finish_task(const task & t, read_result result, bool failed, int64_t start_ns) {
    bool cancelled = false;
    if ((failed || result == read_result::skipped) && t.request && cancel_fn) {
        // A worker can skip before start_queued (stage transition or byte cap).
        // Retire that exact queued generation so a future prediction can retry.
        try { cancelled = cancel_fn(t.layer, t.request); } catch (...) { failed = true; }
    }
    if (failed) {
        n_pred_errors.fetch_add(1, std::memory_order_relaxed);
    } else if (result == read_result::skipped) {
        n_pred_skipped.fetch_add(1, std::memory_order_relaxed);
    } else {
        n_pred_read.fetch_add(1, std::memory_order_relaxed);
        if (result == read_result::published) {
            n_pred_published.fetch_add(1, std::memory_order_relaxed);
        } else {
            n_pred_discarded.fetch_add(1, std::memory_order_relaxed);
        }
    }
    std::lock_guard<std::mutex> lk(mtx);
    if (cancelled && refresh) {
        refresh_schedule.refund(t.layer, t.epoch, t.expert);
    }
    if (timing_enabled) {
        auto & tm = timings[(size_t) t.layer];
        tm.read_wall_ns += now_ns() - start_ns;
        tm.reads++;
        tm.overlap_ns += std::max<int64_t>(0, start_ns - t.arm_ns);
        tm.overlap_n++;
    }
    auto it = jobs.find(t.job);
    if (it == jobs.end()) {
        return;
    }
    auto & job = it->second;
    if (!job.to_window && (failed || result != read_result::published)) {
        const int k = t.slot - bank_base(job.layer & 1);
        if (k >= 0 && k < job.n && job.expert[k] == t.expert) {
            job.expert[k] = -1;
        }
    }
    if (--job.remaining != 0) {
        return;
    }
    const auto done_job = job;
    jobs.erase(it);
    pending_jobs--;
    if (trace_enabled) {
        moe_log("prefetch-job: layer=%d n=%d", done_job.layer, done_job.n);
    }
    if (timing_enabled) {
        timings[(size_t) done_job.layer].jobs++;
    }
    arm_layer = done_job.layer;
    arm_bank = done_job.layer & 1;
    arm_n = done_job.n;
    memcpy(arm_expert, done_job.expert, sizeof(arm_expert));
    if (handoff) handoff->emit("JOB_DONE", {done_job.id, done_job.epoch, done_job.layer, done_job.rows, "prefetch", 0, done_job.to_window ? "window" : "bank"});
    cv_done.notify_all();
}


void lookahead_expert_prefetch::run_single(const task & t) {
    scoped_wave_units pf_wave_hint(std::max(1, n_worker));
    const moe_handoff_context task_context = handoff_request({t.job, t.epoch, t.layer, t.rows, "prefetch", 0, t.to_window ? "window" : "bank"}, t.request);
    moe_handoff_scope task_scope(handoff, task_context, t.expert, t.slot);
    if (handoff) handoff->emit("TASK_BEGIN", task_context, t.expert, t.slot);
    const int64_t start_ns = timing_enabled ? now_ns() : 0;
    read_result result = read_result::skipped;
    bool failed = false;
    try {
        result = read_fn(t.layer, t.expert, t.slot, t.to_window, t.request);
        if (handoff) handoff->emit("PF_RESULT", task_context, t.expert, t.slot, (int32_t) result);
    } catch (...) {
        if (handoff) handoff->emit("PF_ERROR", task_context, t.expert, t.slot, -1);
        failed = true;
    }
    if (handoff) handoff->emit("TASK_DONE", task_context, t.expert, t.slot);
    finish_task(t, result, failed, start_ns);
}


void lookahead_expert_prefetch::worker_loop() {
    for (;;) {
        // 默认开关（MERGE_PREFETCH=0）：完全走旧单专家路径，不建 batch。
        if (merge_prefetch_mode == 0 || !read_batch_fn) {
            task t;
            {
                std::unique_lock<std::mutex> lk(mtx);
                const bool wake_trace = handoff && handoff->enabled();
                const int64_t wake_begin_ns = wake_trace ? now_ns() : 0;
                cv_go.wait(lk, [this]() { return quit || !queue.empty(); });
                if (wake_trace) {
                    const int32_t depth = (int32_t) queue.size();
                    moe_handoff_context wake_context = {0, 0, -1, 0, "worker", 0, "prefetch"};
                    if (!queue.empty()) {
                        const task & head = queue.front();
                        wake_context = {head.job, head.epoch, head.layer, head.rows, "worker", 0,
                                        head.to_window ? "window" : "bank"};
                    }
                    handoff->emit("WORKER_WAKE", wake_context,
                        -1, -1, depth, (uint64_t) (now_ns() - wake_begin_ns));
                }
                if (quit && queue.empty()) {
                    return;
                }
                if (refresh) {
                    const auto next = std::min_element(queue.begin(), queue.end(), [](const task & a, const task & b) {
                        return llama_moe::prefetch_schedule::earlier(a.epoch, a.layer, b.epoch, b.layer);
                    });
                    if (next != queue.begin()) ++refresh_reprioritized;
                    t = *next; queue.erase(next);
                } else {
                    t = queue.front(); queue.pop_front();
                }
                sync_queued_count_locked();
            }
            run_single(t);
            continue;
        }
        std::vector<task> batch;
        {
            std::unique_lock<std::mutex> lk(mtx);
            const bool wake_trace = handoff && handoff->enabled();
            const int64_t wake_begin_ns = wake_trace ? now_ns() : 0;
            cv_go.wait(lk, [this]() { return quit || !queue.empty(); });
            if (wake_trace) {
                const int32_t depth = (int32_t) queue.size();
                moe_handoff_context wake_context = {0, 0, -1, 0, "worker", 0, "prefetch"};
                if (!queue.empty()) {
                    const task & head = queue.front();
                    wake_context = {head.job, head.epoch, head.layer, head.rows, "worker", 0,
                                    head.to_window ? "window" : "bank"};
                }
                handoff->emit("WORKER_WAKE", wake_context,
                    -1, -1, depth, (uint64_t) (now_ns() - wake_begin_ns));
            }
            if (quit && queue.empty()) {
                return;
            }
            auto first = queue.begin();
            if (refresh) {
                first = std::min_element(queue.begin(), queue.end(), [](const task & a, const task & b) {
                    return llama_moe::prefetch_schedule::earlier(a.epoch, a.layer, b.epoch, b.layer);
                });
                if (first != queue.begin()) ++refresh_reprioritized;
            }
            const task head = *first;
            batch.push_back(head);
            queue.erase(first);
            // 只收同层同 epoch 的 task：mode=1 只多用它算投影，实际仍逐专家读；
            // mode=0 不进入这个分支（read_batch_fn 为空/模式为 0）。
            {
                for (auto it = queue.begin(); it != queue.end();) {
                    if (it->layer == head.layer && it->epoch == head.epoch &&
                        it->to_window == head.to_window) {
                        batch.push_back(*it);
                        it = queue.erase(it);
                    } else {
                        ++it;
                    }
                }
            }
            sync_queued_count_locked();
        }

        const int64_t start_ns = timing_enabled ? now_ns() : 0;
        scoped_wave_units pf_wave_hint(std::max(1, n_worker));
        std::vector<read_result> results(batch.size(), read_result::skipped);
        bool failed = false;
        if (batch.size() > 1 && read_batch_fn) {
            try {
                results = read_batch_fn(batch);
                if (results.size() != batch.size()) {
                    failed = true;
                }
            } catch (...) {
                failed = true;
            }
        } else {
            const task & t = batch.front();
            const moe_handoff_context task_context = handoff_request({t.job, t.epoch, t.layer, t.rows, "prefetch", 0, t.to_window ? "window" : "bank"}, t.request);
            moe_handoff_scope task_scope(handoff, task_context, t.expert, t.slot);
            if (handoff) handoff->emit("TASK_BEGIN", task_context, t.expert, t.slot);
            try {
                results[0] = read_fn(t.layer, t.expert, t.slot, t.to_window, t.request);
                if (handoff) handoff->emit("PF_RESULT", task_context, t.expert, t.slot, (int32_t) results[0]);
            } catch (...) {
                if (handoff) handoff->emit("PF_ERROR", task_context, t.expert, t.slot, -1);
                failed = true;
            }
            if (handoff) handoff->emit("TASK_DONE", task_context, t.expert, t.slot);
        }

        // 记账 / 结果计数与 job 收尾（与 run_single 共用 finish_task，保证 skip/error
        // 清理 queued ticket 且 bank 模式不发布失败槽位）。
        for (size_t i = 0; i < batch.size(); ++i) {
            const task & t = batch[i];
            if (batch.size() > 1) {
                const moe_handoff_context task_context = handoff_request({t.job, t.epoch, t.layer, t.rows, "prefetch", 0, t.to_window ? "window" : "bank"}, t.request);
                if (handoff) handoff->emit("TASK_BEGIN", task_context, t.expert, t.slot);
                if (handoff) handoff->emit(failed ? "PF_ERROR" : "PF_RESULT", task_context, t.expert, t.slot,
                    failed ? -1 : (int32_t) results[i]);
                if (handoff) handoff->emit("TASK_DONE", task_context, t.expert, t.slot);
            }
            finish_task(t, failed ? read_result::skipped : results[i], failed, start_ns);
        }
    }
}


} // namespace llama_moe_detail
