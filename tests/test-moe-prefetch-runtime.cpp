#include "llama-moe-slot-impl.h"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

using llama_moe_detail::lookahead_expert_prefetch;
using manager = llama_moe::slot_manager;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "%s:%d: %s\n", __func__, __LINE__, #c); std::abort(); } } while (false)

static void complete_worker_task(lookahead_expert_prefetch & pf, manager & table, int expert,
                                 lookahead_expert_prefetch::read_result result, bool fail) {
    const auto queued = table.enqueue(expert, {1, 1});
    CHECK(queued.action == manager::outcome::created);
    lookahead_expert_prefetch::task task{0, -1, true, expert, 1, 0, 1, 1, queued.request};
    lookahead_expert_prefetch::job_meta job;
    job.id = 1; job.layer = 0; job.n = 1; job.remaining = 1; job.expert[0] = expert;
    pf.jobs.emplace(1, job);
    ++pf.pending_jobs;
    pf.read_fn = [&](int, int, int, bool, manager::ticket request) {
        CHECK(request.generation == queued.request.generation);
        if (fail) throw std::runtime_error("failed before slot claim");
        if (result == lookahead_expert_prefetch::read_result::published) {
            const auto loading = table.start_queued(request);
            CHECK(loading.owner && table.complete(loading.request));
        }
        return result;
    };
    pf.run_single(task);
    CHECK(pf.jobs.empty() && pf.pending_jobs == 0 && table.writers() == 0);
}

static void bank_partial_job(lookahead_expert_prefetch::read_result failed_result, bool throw_read) {
    lookahead_expert_prefetch pf;
    pf.enabled = true; pf.depth = 2; pf.n_slots = 16; pf.window_mode = false;
    for (uint64_t id = 1; id <= 3; ++id) {
        lookahead_expert_prefetch::job_meta job;
        job.id = id; job.layer = 1; job.n = 2; job.remaining = 2; job.to_window = false;
        job.expert[0] = 3; job.expert[1] = 5;
        pf.jobs.emplace(id, job); ++pf.pending_jobs;
        pf.read_fn = [&](int, int expert, int, bool, manager::ticket) {
            if (expert == 5 && id < 3) return lookahead_expert_prefetch::read_result::published;
            if (throw_read) throw std::runtime_error("bank read EIO");
            return failed_result;
        };
        const int base = pf.bank_base(1);
        // Complete the good slot first, so the final worker is a failed read.
        pf.run_single({1, base + 1, false, 5, id, 0, id, 1, {}});
        pf.run_single({1, base, false, 3, id, 0, id, 1, {}});
        std::vector<lookahead_expert_prefetch::hit> hits;
        pf.take(1, hits);
        CHECK(pf.jobs.empty() && pf.pending_jobs == 0);
        if (id < 3) CHECK(hits.size() == 1 && hits[0].expert == 5 && hits[0].slot == base + 1);
        else CHECK(hits.empty());
        hits.clear();
        pf.take(1, hits);
        CHECK(hits.empty());
    }
    if (throw_read) {
        CHECK(pf.n_pred_errors == 4 && pf.n_pred_published == 2);
    } else if (failed_result == lookahead_expert_prefetch::read_result::skipped) {
        CHECK(pf.n_pred_skipped == 4 && pf.n_pred_published == 2);
    } else {
        CHECK(pf.n_pred_discarded == 4 && pf.n_pred_published == 2);
    }
}

static void independent_cancel_policies() {
    lookahead_expert_prefetch keep, cancel;
    llama_moe_env_config keep_cfg{}, cancel_cfg{};
    keep_cfg.lookahead_prefetch = cancel_cfg.lookahead_prefetch = false;
    keep_cfg.prefetch_cancel_stale = false;
    cancel_cfg.prefetch_cancel_stale = true;
    keep.init(32, 32, 1, keep_cfg, {}, nullptr);
    cancel.init(32, 32, 1, cancel_cfg, {}, nullptr);
    keep.enabled = cancel.enabled = true; // queue without running a worker
    keep.queue.push_back({0, -1, true, 1, 0, 0, 1, 1, {}});
    keep.queued_count.store(1, std::memory_order_release);
    cancel.queue.push_back({0, -1, true, 1, 0, 0, 1, 1, {}});
    cancel.queued_count.store(1, std::memory_order_release);
    keep.observe_demand(0, 1, 1);
    cancel.observe_demand(0, 1, 1);
    CHECK(keep.queue.size() == 1 && cancel.queue.empty());
    keep.queue.clear();
    keep.queued_count.store(0, std::memory_order_release);
}

int main() {
    independent_cancel_policies();
    bank_partial_job(lookahead_expert_prefetch::read_result::skipped, false);
    bank_partial_job(lookahead_expert_prefetch::read_result::discarded, false);
    bank_partial_job(lookahead_expert_prefetch::read_result::skipped, true);
    std::mutex mutex;
    manager table(mutex, 8, 4, 2, true, 2);
    lookahead_expert_prefetch pf;
    pf.cancel_fn = [&](int layer, manager::ticket request) {
        CHECK(layer == 0);
        return table.cancel_queued(request);
    };
    complete_worker_task(pf, table, 1, lookahead_expert_prefetch::read_result::skipped, false);
    CHECK(table.lookup(1).state == manager::phase::cancelled && pf.n_pred_skipped == 1);
    // A skipped worker must not leave a coalescible orphan: a new prediction
    // gets a fresh generation and the same expert can become resident.
    complete_worker_task(pf, table, 1, lookahead_expert_prefetch::read_result::published, false);
    CHECK(table.lookup(1).state == manager::phase::resident && pf.n_pred_published == 1);
    complete_worker_task(pf, table, 2, lookahead_expert_prefetch::read_result::skipped, true);
    CHECK(table.lookup(2).state == manager::phase::cancelled && pf.n_pred_errors == 1);
    complete_worker_task(pf, table, 2, lookahead_expert_prefetch::read_result::published, false);
    CHECK(table.lookup(2).state == manager::phase::resident && pf.n_pred_read == 2);
    const auto stale = table.enqueue(6, {2, 1}).request;
    CHECK(table.cancel_queued(stale));
    const auto current = table.enqueue(6, {3, 1}).request;
    lookahead_expert_prefetch::job_meta job;
    job.id = 9; job.layer = 0; job.n = 1; job.remaining = 1; job.expert[0] = 6;
    pf.jobs.emplace(job.id, job); ++pf.pending_jobs;
    pf.read_fn = [](int, int, int, bool, manager::ticket) { return lookahead_expert_prefetch::read_result::skipped; };
    pf.run_single({0, -1, true, 6, job.id, 0, 2, 1, stale});
    CHECK(table.lookup(6).state == manager::phase::queued);
    CHECK(table.lookup(6).request.generation == current.generation && table.cancel_queued(current));
    std::puts("prefetch skip, retry, failure, bank offsets and publication passed");
}
