// Offline host unit test for SegmentWeightPipeline cross-call prefetch.
// Compiles the production segment_weight_pipeline.cpp against a fake
// DeviceResidencyManager that models the 4 GiB HTP budget, segment-sized
// parameter sets, pinning, background prefetch and eviction protection.

#include <cassert>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/ggml_graph_cut.h"
#include "core/segment_weight_pipeline.h"
#include "device_residency_manager.h"
#include "stable-diffusion.h"

extern "C" int64_t ggml_time_us(void) { return 0; }
extern "C" ggml_tensor* ggml_set_name(ggml_tensor* tensor, const char* name) {
    snprintf(tensor->name, sizeof(tensor->name), "%s", name);
    return tensor;
}
extern "C" void ggml_abort(const char* file, int line, const char* fmt, ...) {
    fprintf(stderr, "GGML_ABORT %s:%d ", file, line);
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fprintf(stderr, "\n");
    abort();
}
void log_printf(sd_log_level_t, const char*, int, const char* format, ...) {
    static int debug_lines = 0;
    char buf[512];
    va_list ap;
    va_start(ap, format);
    vsnprintf(buf, sizeof(buf), format, ap);
    va_end(ap);
    if (strstr(buf, "next graph call") != nullptr) {
        ++debug_lines;
    }
}
int scratch_v6_debug_lines() { return 0; }

namespace {
    struct State {
        std::string name;
        size_t bytes   = 0;
        bool resident  = false;
        int pin        = 0;
        uint64_t epoch = 0;
    };

    struct FakeManager : public DeviceResidencyManager {
        struct BgBlock {
            std::vector<ggml_tensor*> tensors;
            bool ok        = true;
            bool joined    = false;
            bool committed = false;
        };

        bool background_supported = true;
        bool async_supported      = true;
        bool bg_worker_ok         = true;
        size_t budget_bytes       = 4096;
        size_t device_margin      = 64;

        std::unordered_map<ggml_tensor*, State> states;
        std::vector<ggml_tensor*> order;
        std::unordered_map<uintptr_t, BgBlock> bg_blocks;
        std::vector<ggml_tensor*> staged_pending;

        uint64_t epoch_counter = 0;

        // counters
        size_t sync_load_tensors      = 0;
        size_t sync_load_events       = 0;
        size_t staged_load_tensors    = 0;
        size_t bg_scheduled_events    = 0;
        size_t bg_committed_events    = 0;
        size_t bg_failed_events       = 0;
        size_t bg_rollback_events     = 0;
        size_t evicted_tensors        = 0;
        size_t capacity_calls         = 0;
        std::vector<std::string> sync_load_names;
        std::vector<std::string> bg_targets;

        static size_t round_up_mb(size_t bytes) { return bytes; }
        static size_t add_sat(size_t a, size_t b) { return a + b; }

        size_t resident_bytes() const {
            size_t total = 0;
            for (const auto& entry : states) {
                if (entry.second.resident) {
                    total += entry.second.bytes;
                }
            }
            return total;
        }

        size_t missing_bytes_for(const std::vector<ggml_tensor*>& tensors) const {
            size_t total = 0;
            std::unordered_set<ggml_tensor*> seen;
            for (ggml_tensor* t : tensors) {
                if (t == nullptr || !seen.insert(t).second) {
                    continue;
                }
                auto it = states.find(t);
                assert(it != states.end());
                if (!it->second.resident) {
                    total += it->second.bytes;
                }
            }
            return total;
        }

        bool fits_request(const DeviceMemoryRequest& request,
                          const std::vector<ggml_tensor*>& required) const {
            const size_t resident = resident_bytes();
            const size_t missing  = missing_bytes_for(required);
            const size_t runtime  = request.runtime_resident_bytes + request.pending_allocation_bytes;
            const size_t total    = add_sat(add_sat(resident, missing), runtime);
            return total + device_margin <= request.max_backend_bytes;
        }

        // DeviceResidencyManager interface
        bool segmented_compute_enabled() const override { return true; }
        bool prefetch_enabled() const override { return true; }
        void set_workspace_reclaimer(uintptr_t, std::function<bool()>) override {}
        void remove_runtime_owner(uintptr_t) override {}
        void update_runtime_residency(uintptr_t, ggml_backend_t, size_t) override {}

        bool fits_compute_backend_capacity(const DeviceMemoryRequest& request,
                                           const std::vector<ggml_tensor*>& required_params) const override {
            return fits_request(request, required_params);
        }

        bool assign_compute_backend(const std::vector<ggml_tensor*>&, ggml_backend_t) override { return true; }
        ggml_tensor* resolve_param_tensor(ggml_tensor* tensor) const override { return tensor; }

        bool prepare_params(const std::vector<ggml_tensor*>& tensors) override {
            for (ggml_tensor* t : tensors) {
                auto it = states.find(t);
                assert(it != states.end());
                if (!it->second.resident) {
                    it->second.resident = true;
                    ++sync_load_tensors;
                    sync_load_names.push_back(it->second.name);
                }
                ++it->second.pin;
                it->second.epoch = ++epoch_counter;
            }
            ++sync_load_events;
            return true;
        }

        void release_compute_backend_params(const std::vector<ggml_tensor*>& tensors) override {
            for (ggml_tensor* t : tensors) {
                auto it = states.find(t);
                assert(it != states.end());
                assert(it->second.pin > 0);
                --it->second.pin;
            }
        }

        void evict_compute_backend_params(const std::vector<ggml_tensor*>& tensors) override {
            for (ggml_tensor* t : tensors) {
                auto it = states.find(t);
                assert(it != states.end());
                assert(it->second.pin == 0);
                if (it->second.resident) {
                    it->second.resident = false;
                    ++evicted_tensors;
                }
            }
        }

        WeightResidencyInfo inspect_compute_backend_params(
            const std::vector<ggml_tensor*>& tensors) const override {
            WeightResidencyInfo info;
            info.missing_bytes               = missing_bytes_for(tensors);
            info.background_prefetch_supported = background_supported && info.missing_bytes > 0;
            info.async_prefetch_supported      = async_supported;
            return info;
        }

        bool ensure_compute_backend_capacity(
            const DeviceMemoryRequest& request,
            const std::vector<ggml_tensor*>& required_params,
            const std::vector<std::vector<ggml_tensor*>>& preferred_eviction_order,
            const std::vector<ggml_tensor*>& protected_params) override {
            ++capacity_calls;
            if (fits_request(request, required_params)) {
                return true;
            }
            std::unordered_set<ggml_tensor*> required(required_params.begin(), required_params.end());
            std::unordered_set<ggml_tensor*> protected_set(protected_params.begin(), protected_params.end());
            for (const auto& entry : bg_blocks) {
                protected_set.insert(entry.second.tensors.begin(), entry.second.tensors.end());
            }
            auto try_evict = [&](ggml_tensor* t) -> bool {
                auto it = states.find(t);
                if (it == states.end() || !it->second.resident) {
                    return false;
                }
                if (it->second.pin > 0 || required.count(t) != 0 || protected_set.count(t) != 0) {
                    return false;
                }
                it->second.resident = false;
                ++evicted_tensors;
                return true;
            };
            for (const auto& candidates : preferred_eviction_order) {
                for (ggml_tensor* t : candidates) {
                    if (try_evict(t) && fits_request(request, required_params)) {
                        return true;
                    }
                }
            }
            for (ggml_tensor* t : order) {
                if (try_evict(t) && fits_request(request, required_params)) {
                    return true;
                }
            }
            return fits_request(request, required_params);
        }

        WeightPrefetchResult prefetch_params(uintptr_t, const std::vector<ggml_tensor*>& tensors) override {
            if (!async_supported) {
                return WeightPrefetchResult::Unsupported;
            }
            bool any_missing = false;
            for (ggml_tensor* t : tensors) {
                auto it = states.find(t);
                assert(it != states.end());
                if (!it->second.resident) {
                    it->second.resident = true;
                    ++staged_load_tensors;
                    any_missing = true;
                }
            }
            if (!any_missing) {
                return WeightPrefetchResult::AlreadyResident;
            }
            staged_pending = tensors;
            return WeightPrefetchResult::Scheduled;
        }

        bool activate_prefetched_params(uintptr_t, const std::vector<ggml_tensor*>&) override {
            staged_pending.clear();
            return true;
        }

        void clear_prefetched_params(uintptr_t owner_id) override {
            wait_background_prefetch(owner_id);
            auto it = bg_blocks.find(owner_id);
            if (it != bg_blocks.end()) {
                if (it->second.committed) {
                    for (ggml_tensor* t : it->second.tensors) {
                        states[t].resident = false;
                    }
                    ++bg_rollback_events;
                }
                bg_blocks.erase(it);
            }
            for (ggml_tensor* t : staged_pending) {
                states[t].resident = false;
            }
            staged_pending.clear();
        }

        WeightPrefetchResult prefetch_params_in_background(
            uintptr_t owner_id,
            const std::vector<ggml_tensor*>& tensors,
            WeightPrefetchTimings*,
            bool) override {
            if (!background_supported) {
                return WeightPrefetchResult::Unsupported;
            }
            if (missing_bytes_for(tensors) == 0) {
                return WeightPrefetchResult::AlreadyResident;
            }
            assert(bg_blocks.find(owner_id) == bg_blocks.end());
            BgBlock block;
            block.tensors = tensors;
            block.ok      = bg_worker_ok;
            bg_blocks[owner_id] = std::move(block);
            ++bg_scheduled_events;
            bg_targets.push_back(states[tensors.front()].name);
            return WeightPrefetchResult::Scheduled;
        }

        void wait_background_prefetch(uintptr_t owner_id) override {
            auto it = bg_blocks.find(owner_id);
            if (it == bg_blocks.end() || it->second.joined) {
                return;
            }
            BgBlock& block = it->second;
            block.joined   = true;
            if (block.ok) {
                for (ggml_tensor* t : block.tensors) {
                    states[t].resident = true;
                }
                block.committed = true;
                ++bg_committed_events;
            } else {
                for (ggml_tensor* t : block.tensors) {
                    states[t].resident = false;
                }
                ++bg_failed_events;
            }
        }

        bool activate_background_prefetch(uintptr_t owner_id) override {
            wait_background_prefetch(owner_id);
            auto it = bg_blocks.find(owner_id);
            if (it == bg_blocks.end()) {
                return false;
            }
            const bool ok = it->second.ok;
            bg_blocks.erase(it);
            return ok;
        }

        // test helpers
        ggml_tensor* make_tensor(const std::string& name, size_t bytes) {
            auto* holder = new ggml_tensor();
            memset(holder, 0, sizeof(ggml_tensor));
            ggml_set_name(holder, name.c_str());
            states[holder] = State{name, bytes, false, 0, 0};
            order.push_back(holder);
            return holder;
        }

        bool all_resident(const std::vector<ggml_tensor*>& tensors) const {
            for (ggml_tensor* t : tensors) {
                if (!states.at(t).resident) {
                    return false;
                }
            }
            return true;
        }

        bool any_resident(const std::vector<ggml_tensor*>& tensors) const {
            for (ggml_tensor* t : tensors) {
                if (states.at(t).resident) {
                    return true;
                }
            }
            return false;
        }

        size_t pinned_total() const {
            size_t total = 0;
            for (const auto& entry : states) {
                total += static_cast<size_t>(entry.second.pin);
            }
            return total;
        }
    };

    std::unordered_map<std::string, std::vector<ggml_tensor*>> g_segment_params;
}

namespace sd::ggml_graph_cut {
    std::vector<ggml_tensor*> param_tensors(ggml_cgraph*, const Segment& segment) {
        auto it = g_segment_params.find(segment.group_name);
        if (it == g_segment_params.end()) {
            return {};
        }
        return it->second;
    }
}

namespace {
    constexpr uintptr_t kOwner = 0x1234;

    struct SegmentPlan {
        sd::ggml_graph_cut::Plan plan;
        std::unordered_set<const ggml_tensor*> params_set;
    };

    SegmentPlan make_plan(FakeManager& mgr,
                          const std::vector<std::pair<std::string, std::vector<std::pair<std::string, size_t>>>>& specs) {
        SegmentPlan sp;
        g_segment_params.clear();
        for (const auto& spec : specs) {
            sp.plan.segments.emplace_back();
            sp.plan.segments.back().group_name = spec.first;
            std::vector<ggml_tensor*> tensors;
            for (const auto& t : spec.second) {
                ggml_tensor* tensor = mgr.make_tensor(spec.first + "." + t.first, t.second);
                tensors.push_back(tensor);
                sp.params_set.insert(tensor);
            }
            g_segment_params[spec.first] = tensors;
        }
        return sp;
    }

    DeviceMemoryRequest make_request(size_t runtime = 330, size_t pending = 20, size_t max_backend = 4096) {
        DeviceMemoryRequest req;
        req.compute_backend          = nullptr;
        req.owner_id                 = kOwner;
        req.pending_allocation_bytes = pending;
        req.runtime_resident_bytes   = runtime;
        req.max_backend_bytes        = max_backend;
        return req;
    }

    // Mirrors the runner segment loop: segment_start/enqueue_next/wait/segment_end
    // per segment, with the pipeline destroyed at the end of the graph call.
    bool run_call(FakeManager& mgr, const SegmentPlan& sp, bool cross_call_allowed = true) {
        std::shared_ptr<DeviceResidencyManager> base = std::static_pointer_cast<DeviceResidencyManager>(
            std::shared_ptr<FakeManager>(&mgr, [](FakeManager*) {}));
        const DeviceMemoryRequest req = make_request();
        sd::SegmentWeightPipeline pipeline(base, nullptr, kOwner, nullptr, sp.plan, sp.params_set, true);
        (void) cross_call_allowed;
        const size_t n = sp.plan.segments.size();
        for (size_t i = 0; i < n; ++i) {
            auto ensure = [&]() {
                return pipeline.ensure_segment_capacity(i, {req});
            };
            if (!pipeline.segment_start(i, ensure)) {
                return false;
            }
            // runner's post-allocate capacity check
            if (!pipeline.ensure_segment_capacity(i, {req})) {
                return false;
            }
            pipeline.enqueue_next(i, req);
            pipeline.wait_prefetch();
            pipeline.segment_end();
            if (mgr.pinned_total() != 0) {
                return false;
            }
        }
        return true;
    }

    SegmentPlan standard_plan(FakeManager& mgr) {
        return make_plan(mgr,
                         {{"S0", {{"a", 512}, {"b", 512}, {"c", 513}}},
                          {"S1", {{"a", 768}, {"b", 769}}},
                          {"S2", {{"a", 390}, {"b", 390}, {"c", 390}, {"d", 391}}}});
    }

    void expect(bool cond, const char* msg) {
        if (!cond) {
            fprintf(stderr, "FAIL: %s\n", msg);
            exit(1);
        }
    }

    void test_rotation_normal() {
        FakeManager mgr;
        SegmentPlan sp = standard_plan(mgr);

        expect(run_call(mgr, sp), "tile1 ok");
        expect(mgr.sync_load_tensors == 3, "tile1 loads only S0 synchronously");
        expect(mgr.bg_scheduled_events == 3, "tile1 schedules S1, S2 and next-call S0");
        expect(mgr.bg_targets.size() == 3 && mgr.bg_targets[2] == "S0.a", "last prefetch targets first segment");
        expect(mgr.bg_blocks.empty(), "no pending bg entry after call");
        expect(mgr.all_resident(g_segment_params["S0"]), "S0 stays resident after call");
        expect(mgr.pinned_total() == 0, "no pins after call");

        for (int tile = 2; tile <= 5; ++tile) {
            const size_t loads_before = mgr.sync_load_tensors;
            const size_t bg_before    = mgr.bg_scheduled_events;
            expect(run_call(mgr, sp), "steady tile ok");
            expect(mgr.sync_load_tensors == loads_before, "steady tile has no synchronous weight load");
            expect(mgr.bg_scheduled_events == bg_before + 3, "steady tile prefetches all three segments");
            expect(mgr.bg_blocks.empty(), "steady tile leaves no bg entry");
            expect(mgr.all_resident(g_segment_params["S0"]), "S0 resident after steady tile");
            expect(mgr.pinned_total() == 0, "steady tile pins balanced");
        }
        expect(mgr.bg_rollback_events == 0, "no committed prefetch rolled back");
        for (const auto& name : mgr.sync_load_names) {
            expect(name.rfind("S0.", 0) == 0, "only S0 tensors ever loaded synchronously");
        }
        printf("[PASS] rotation_normal: sync_loads=%zu bg_scheduled=%zu bg_committed=%zu evicted=%zu\n",
               mgr.sync_load_tensors, mgr.bg_scheduled_events, mgr.bg_committed_events, mgr.evicted_tensors);
    }

    void test_cross_call_disabled() {
        FakeManager mgr;
        SegmentPlan sp = standard_plan(mgr);
        expect(run_call(mgr, sp), "tile1 ok");
        expect(mgr.sync_load_tensors == 3, "tile1 sync S0");
        mgr.bg_targets.clear();
        const size_t loads_after_tile1 = mgr.sync_load_tensors;
        expect(run_call(mgr, sp), "tile2 ok");
        expect(mgr.sync_load_tensors > loads_after_tile1, "env=0 reloads S0 synchronously on tile2");
        for (const auto& name : mgr.sync_load_names) {
            expect(name.rfind("S0.", 0) == 0, "env=0 only S0 is reloaded");
        }
        expect(mgr.bg_blocks.empty(), "env=0 leaves no bg entry");
        printf("[PASS] cross_call_disabled: sync_loads=%zu\n", mgr.sync_load_tensors);
    }

    void test_bg_unsupported() {
        FakeManager mgr;
        mgr.background_supported = false;
        mgr.async_supported      = true;
        SegmentPlan sp = standard_plan(mgr);
        expect(run_call(mgr, sp), "tile1 ok with staging fallback");
        expect(mgr.bg_scheduled_events == 0, "no background prefetch when unsupported");
        expect(mgr.sync_load_tensors == 3, "tile1 still loads only S0 synchronously");
        expect(mgr.staged_load_tensors > 0, "intra-call staging fallback used");
        const size_t loads_after_tile1 = mgr.sync_load_tensors;
        expect(run_call(mgr, sp), "tile2 ok");
        expect(mgr.sync_load_tensors > loads_after_tile1, "no cross-call prefetch when bg unsupported");
        for (const auto& name : mgr.sync_load_names) {
            expect(name.rfind("S0.", 0) == 0, "bg unsupported only S0 reloads");
        }
        expect(mgr.bg_blocks.empty(), "no bg entry leaked");
        expect(mgr.bg_blocks.empty(), "no bg entry leaked");
        printf("[PASS] bg_unsupported: staged=%zu sync_loads=%zu\n",
               mgr.staged_load_tensors, mgr.sync_load_tensors);
    }

    void test_worker_failure() {
        FakeManager mgr;
        mgr.bg_worker_ok = false;
        SegmentPlan sp = standard_plan(mgr);
        const bool ok1 = run_call(mgr, sp);
        expect(ok1, "tile1 ok after failed prefetch");
        expect(mgr.bg_blocks.empty(), "failed prefetch entry erased");
        expect(mgr.bg_failed_events >= 1, "worker failure observed");
        expect(mgr.all_resident(g_segment_params["S0"]), "S0 loaded synchronously at tile1");
        const size_t loads_after_tile1 = mgr.sync_load_tensors;
        expect(run_call(mgr, sp), "tile2 ok");
        expect(mgr.sync_load_tensors > loads_after_tile1, "tile2 falls back to synchronous loads");
        expect(mgr.bg_blocks.empty(), "tile2 leaves no bg entry");
        printf("[PASS] worker_failure: sync_loads=%zu bg_failed=%zu\n",
               mgr.sync_load_tensors, mgr.bg_failed_events);
    }

    void test_mismatch_layout() {
        FakeManager mgr;
        SegmentPlan plan_a = standard_plan(mgr);
        expect(run_call(mgr, plan_a), "plan A tile ok");
        expect(mgr.all_resident(g_segment_params["S0"]), "A0 resident");
        const size_t loads_after_a = mgr.sync_load_tensors;
        mgr.sync_load_names.clear();

        // Different graph layout: segment 0 params are a different tensor set.
        SegmentPlan plan_b = make_plan(mgr,
                                       {{"B0", {{"a", 512}, {"b", 512}, {"c", 513}}},
                                        {"B1", {{"a", 768}, {"b", 769}}},
                                        {"B2", {{"a", 390}, {"b", 390}, {"c", 390}, {"d", 391}}}});
        expect(run_call(mgr, plan_b), "plan B tile ok");
        expect(mgr.sync_load_tensors > loads_after_a, "plan B loads its own first segment");
        expect(mgr.bg_blocks.empty(), "no stale bg entry after layout change");
        expect(mgr.pinned_total() == 0, "pins balanced after layout change");

        const size_t loads_after_b = mgr.sync_load_tensors;
        expect(run_call(mgr, plan_b), "plan B steady tile ok");
        expect(mgr.sync_load_tensors == loads_after_b, "plan B steady tile has no sync loads");
        expect(mgr.bg_blocks.empty(), "plan B leaves no bg entry");

        // Back to plan A: evicted weights reload, rotation resumes.
        expect(run_call(mgr, plan_a), "plan A returns");
        const size_t loads_after_a2 = mgr.sync_load_tensors;
        expect(run_call(mgr, plan_a), "plan A steady tile after return");
        expect(mgr.sync_load_tensors == loads_after_a2, "plan A steady tile has no sync loads");
        printf("[PASS] mismatch_layout: sync_loads=%zu\n", mgr.sync_load_tensors);
    }

    void test_single_segment() {
        FakeManager mgr;
        SegmentPlan sp = make_plan(mgr, {{"ONLY", {{"a", 700}, {"b", 800}}}});
        expect(run_call(mgr, sp), "single-segment tile1 ok");
        expect(run_call(mgr, sp), "single-segment tile2 ok");
        // No other segment to prefetch; the lone segment is never evicted and
        // stays resident, and no cross-call prefetch is scheduled.
        expect(mgr.sync_load_tensors == 2, "single-segment plan loads once and stays resident");
        expect(mgr.bg_scheduled_events == 0, "single-segment plan never schedules prefetch");
        printf("[PASS] single_segment: sync_loads=%zu\n", mgr.sync_load_tensors);
    }

    void test_trailing_empty_segment() {
        FakeManager mgr;
        SegmentPlan sp = make_plan(mgr,
                                   {{"S0", {{"a", 512}, {"b", 512}, {"c", 513}}},
                                    {"S1", {{"a", 768}, {"b", 769}}},
                                    {"S2", {{"a", 390}, {"b", 390}, {"c", 390}, {"d", 391}}},
                                    {"EMPTY", {}}});
        expect(run_call(mgr, sp), "trailing-empty tile1 ok");
        expect(mgr.all_resident(g_segment_params["S0"]), "S0 prefetched during last parameter segment");
        expect(mgr.bg_blocks.empty(), "trailing-empty leaves no bg entry");
        const size_t loads_after_tile1 = mgr.sync_load_tensors;
        expect(run_call(mgr, sp), "trailing-empty tile2 ok");
        expect(mgr.sync_load_tensors == loads_after_tile1, "trailing-empty steady tile has no sync load");
        expect(mgr.bg_blocks.empty(), "trailing-empty steady tile leaves no bg entry");
        expect(mgr.pinned_total() == 0, "trailing-empty pins balanced");
        printf("[PASS] trailing_empty_segment: sync_loads=%zu\n", mgr.sync_load_tensors);
    }

    void test_no_fit_graceful() {
        // Current + next segment weights do not fit the budget together: the
        // cross-call prefetch capacity check fails and must degrade without
        // corrupting pins/pending state.
        FakeManager mgr;
        SegmentPlan sp = make_plan(mgr,
                                   {{"S0", {{"a", 1400}, {"b", 1400}}},
                                    {"S1", {{"a", 1400}, {"b", 1400}}},
                                    {"S2", {{"a", 1400}, {"b", 1400}}}});
        expect(run_call(mgr, sp), "oversized tile1 ok");
        expect(run_call(mgr, sp), "oversized tile2 ok");
        expect(mgr.bg_blocks.empty(), "oversized plan leaves no bg entry");
        expect(mgr.pinned_total() == 0, "oversized plan pins balanced");
        printf("[PASS] no_fit_graceful: sync_loads=%zu bg_scheduled=%zu evicted=%zu\n",
               mgr.sync_load_tensors, mgr.bg_scheduled_events, mgr.evicted_tensors);
    }

    void test_blocks_like_video_vae() {
        // Block granularity mirroring the exp_003 trace: three ~1.5 GiB
        // segments per 12-block tile, 4 weight blocks each, 4 GiB budget with
        // the 64 MiB capacity margin. Two segments fit; three do not.
        FakeManager mgr;
        SegmentPlan sp = make_plan(mgr,
                                   {{"S0", {{"b0", 481}, {"b1", 449}, {"b2", 488}, {"b3", 120}}},
                                    {"S1", {{"b0", 467}, {"b1", 467}, {"b2", 467}, {"b3", 137}}},
                                    {"S2", {{"b0", 481}, {"b1", 449}, {"b2", 488}, {"b3", 144}}}});
        expect(run_call(mgr, sp), "block-sim tile1 ok");
        expect(mgr.sync_load_tensors == 4, "block-sim tile1 loads only S0");
        expect(mgr.resident_bytes() + 330 + mgr.device_margin <= mgr.budget_bytes,
               "block-sim resident fits budget after tile1");
        for (int tile = 2; tile <= 6; ++tile) {
            const size_t loads_before = mgr.sync_load_tensors;
            expect(run_call(mgr, sp), "block-sim steady tile ok");
            expect(mgr.sync_load_tensors == loads_before, "block-sim steady tile has no sync load");
            expect(mgr.resident_bytes() + 330 + mgr.device_margin <= mgr.budget_bytes,
                   "block-sim resident fits budget");
            expect(mgr.bg_blocks.empty(), "block-sim leaves no bg entry");
            expect(mgr.pinned_total() == 0, "block-sim pins balanced");
        }
        expect(mgr.all_resident(g_segment_params["S0"]), "block-sim S0 resident at end");
        printf("[PASS] blocks_like_video_vae: sync_loads=%zu bg_scheduled=%zu evicted=%zu resident=%zu\n",
               mgr.sync_load_tensors, mgr.bg_scheduled_events, mgr.evicted_tensors, mgr.resident_bytes());
    }
}

int main(int argc, char** argv) {
    const char* env = getenv("SD_SEGMENT_CROSS_CALL_PREFETCH");
    const bool disabled = env != nullptr && env[0] == '0';
    if (disabled || (argc > 1 && strcmp(argv[1], "--expect-disabled") == 0)) {
        test_cross_call_disabled();
        return 0;
    }
    test_rotation_normal();
    test_bg_unsupported();
    test_worker_failure();
    test_mismatch_layout();
    test_single_segment();
    test_trailing_empty_segment();
    test_no_fit_graceful();
    test_blocks_like_video_vae();
    printf("ALL TESTS PASSED\n");
    return 0;
}
