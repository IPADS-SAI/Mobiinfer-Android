// WT-3 host regression tests for layer geometry, scratch reuse and MoE configuration.
// Keep the checks (including slot-manager operations) active in Release builds.
#ifdef NDEBUG
#undef NDEBUG
#endif

#include "moe_config.h"
#include "../common/speculative-adaptive.h"
#include "../src/llama-moe-config.h"
#include "../src/llama-moe-slot-manager.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

// Pin the exact profile in addition to the total and bank-boundary invariants.
static const char * kExpectedQwen4LayerWindows =
    "0:204,1:204,2:204,3:204,"
    "4:196,5:196,6:196,7:196,8:196,9:196,10:196,11:196,"
    "12:192,13:192,14:192,15:192,16:192,17:192,18:192,19:192,"
    "20:184,21:184,22:164,23:164,"
    "24:148,25:148,26:148,27:148,"
    "28:136,29:136,30:136,31:136,32:136,"
    "33:132,34:132,35:132,36:132,"
    "37:156,38:156,39:152";

static void test_nonuniform_windows_and_phase_reuse_geometry() {
    constexpr int32_t kLayers = 40;
    constexpr int32_t kUniformBase = 172;
    constexpr int32_t kPrefetch = 16;
    constexpr int32_t kExperts = 256;
    constexpr int32_t kTopK = 8;
    constexpr int32_t kWindowMaxRows = 8;

    const auto parsed = llama_moe::config::parse_layer_windows(
            mobiinfer::kQwen4Q2k16gDefaultLayerWindows, kLayers, kUniformBase, kTopK, 1024);
    assert(parsed.ignored.empty());
    assert((int32_t) parsed.widths.size() == kLayers);

    int64_t cache_sum = 0;
    int32_t min_c = 1024;
    int32_t max_c = 0;
    for (int32_t il = 0; il < kLayers; ++il) {
        const int32_t c = parsed.widths[(size_t) il];
        assert(c >= 112 && c <= kExperts);
        assert(c + kPrefetch <= 1024);
        cache_sum += c;
        min_c = std::min(min_c, c);
        max_c = std::max(max_c, c);
    }
    // Exact zero extra RAM invariant
    assert(cache_sum == (int64_t) kLayers * kUniformBase);
    assert(cache_sum == 6880);
    // Dispersed early/mid layers boosted, late layers trimmed, worst-case 8-row union fits easily
    assert(min_c == 132);
    assert(max_c == 204);
    assert(min_c >= kWindowMaxRows * kTopK); // 132 >= 64
    for (int32_t il = 0; il <= 21; ++il) {
        assert(parsed.widths[(size_t) il] >= 184);
    }
    for (int32_t il = 24; il <= 39; ++il) {
        assert(parsed.widths[(size_t) il] <= 156);
    }

    // Exact tail phase_reuse geometry check (mirrors src/llama-model.cpp:3371-3420
    // and src/llama-moe-slot.cpp:2241-2273) for 2 prefill banks (512 slots).
    {
        constexpr int64_t prefill_cap = kExperts;
        constexpr int64_t n_pf_banks = 2;
        constexpr int64_t prefill_total = prefill_cap * n_pf_banks; // 512

        int64_t group_total = 0;
        for (int32_t il = 0; il < kLayers; ++il) {
            group_total += (int64_t) parsed.widths[(size_t) il] + kPrefetch;
        }
        assert(group_total == (int64_t) kLayers * (kUniformBase + kPrefetch)); // 7520
        const int64_t pf_base_slot = group_total - prefill_total;
        assert(pf_base_slot == 7008);

        const std::pair<int64_t, int64_t> bank0 = { pf_base_slot, pf_base_slot + prefill_cap };
        const std::pair<int64_t, int64_t> bank1 = { pf_base_slot + prefill_cap, pf_base_slot + 2 * prefill_cap };
        assert(bank0.first == 7008 && bank0.second == 7264);
        assert(bank1.first == 7264 && bank1.second == 7520);

        int64_t off = 0;
        int n_overlap = 0;
        for (int32_t il = 0; il < kLayers; ++il) {
            const int64_t w = (int64_t) parsed.widths[(size_t) il] + kPrefetch;
            const int64_t lo = off;
            const int64_t hi = off + w;
            assert(lo >= 0 && hi <= group_total);
            const bool ov0 = (lo < bank0.second && hi > bank0.first);
            const bool ov1 = (lo < bank1.second && hi > bank1.first);
            const bool overlaps = ov0 || ov1;
            if (il <= 36) {
                assert(!overlaps && "layers 0..36 must stay 100% disjoint from tail phase_reuse banks");
            } else {
                assert(overlaps && "tail layers 37..39 must cleanly cover the 512-slot prefill banks");
                n_overlap++;
            }
            if (il == 36) {
                // Exact boundary alignment: zero wasted partial overlap on layer 36!
                assert(hi == pf_base_slot);
            }
            off = hi;
        }
        assert(off == group_total);
        assert(n_overlap == 3); // Exact same 37/40 disjoint layers as uniform W172/P16!
    }

    // Single prefill bank (256 slots) compatibility check
    {
        constexpr int64_t prefill_total = kExperts; // 256
        constexpr int64_t group_total = 7520;
        const int64_t pf_base_slot = group_total - prefill_total; // 7264
        int64_t off = 0;
        int n_overlap = 0;
        for (int32_t il = 0; il < kLayers; ++il) {
            const int64_t w = (int64_t) parsed.widths[(size_t) il] + kPrefetch;
            if (off < group_total && (off + w) > pf_base_slot) {
                n_overlap++;
            }
            off += w;
        }
        assert(n_overlap == 2); // Only layers 38..39 overlap under 1-bank mode
    }

    std::printf("[PASS] test_nonuniform_windows_and_phase_reuse_geometry (sum=%lld, min=%d, max=%d, disjoint=37/40)\n",
                (long long) cache_sum, min_c, max_c);
}

// Reference vs scratch-reusing decode path equivalence + zero-realloc check
struct sim_layer_state {
    int32_t n_expert = 256;
    int32_t alloc_hi = 188;
    std::vector<int32_t> slot_to_expert;
    std::vector<int32_t> expert_to_slot;
    std::vector<uint64_t> slot_age;
    uint64_t age = 0;

    // Hoisted scratch buffers (mirrors llama_moe_slot_runtime::impl::layer_state)
    std::vector<int32_t> scratch_experts;
    std::vector<int32_t> scratch_slots;
    std::vector<uint8_t> scratch_requested;
    std::vector<uint8_t> scratch_keep;
    std::vector<int32_t> scratch_pred_in;
    std::vector<std::pair<int32_t, int32_t>> scratch_pending;
    std::vector<int32_t> scratch_pred_out;
    std::vector<uint8_t> scratch_pred_seen;

    void init(int32_t ne, int32_t width) {
        n_expert = ne;
        alloc_hi = width;
        slot_to_expert.assign((size_t) width, -1);
        expert_to_slot.assign((size_t) ne, -1);
        slot_age.assign((size_t) width, 0);
        age = 0;
    }
};

static void run_step_fresh(
        sim_layer_state & st,
        const std::vector<int32_t> & in_experts,
        const std::vector<int32_t> & armed_pred,
        const std::vector<int32_t> & hint_pred,
        std::vector<int32_t> & out_slots,
        std::vector<std::pair<int32_t, int32_t>> & out_pending) {
    std::vector<int32_t> experts = in_experts;
    const size_t count = experts.size();
    std::vector<int32_t> slots(count, -1);
    std::vector<uint8_t> requested((size_t) st.n_expert, 0);
    for (int32_t e : experts) requested[(size_t) e] = 1;

    std::vector<int32_t> pred = armed_pred;
    for (int32_t e : hint_pred) pred.push_back(e);
    std::vector<uint8_t> keep;
    if (!pred.empty()) {
        keep.assign((size_t) st.n_expert, 0);
        for (int32_t e : pred) keep[(size_t) e] = 1;
    }
    std::vector<std::pair<int32_t, int32_t>> pending;
    pending.reserve((size_t) std::min(st.alloc_hi, st.n_expert));

    for (size_t pos = 0; pos < count; ++pos) {
        const int32_t e = experts[pos];
        if (st.expert_to_slot[(size_t) e] >= 0) {
            slots[pos] = st.expert_to_slot[(size_t) e];
            continue;
        }
        int32_t slot = -1;
        for (int32_t c = 0; c < st.alloc_hi; ++c) {
            if (st.slot_to_expert[(size_t) c] == -1) { slot = c; break; }
        }
        if (slot < 0) {
            for (int pass = 0; pass < 2 && slot < 0; ++pass) {
                uint64_t oldest = UINT64_MAX;
                for (int32_t c = 0; c < st.alloc_hi; ++c) {
                    const int32_t res = st.slot_to_expert[(size_t) c];
                    if (pass == 0 && !keep.empty() && keep[(size_t) res]) continue;
                    if (!requested[(size_t) res] && st.slot_age[(size_t) c] < oldest) {
                        oldest = st.slot_age[(size_t) c];
                        slot = c;
                    }
                }
            }
        }
        assert(slot >= 0);
        const int32_t evicted = st.slot_to_expert[(size_t) slot];
        if (evicted >= 0) st.expert_to_slot[(size_t) evicted] = -1;
        st.slot_age[(size_t) slot] = ++st.age;
        st.slot_to_expert[(size_t) slot] = e;
        st.expert_to_slot[(size_t) e] = slot;
        slots[pos] = slot;
        pending.emplace_back(e, slot);
    }
    for (size_t i = 0; i < count; ++i) {
        st.slot_age[(size_t) slots[i]] = ++st.age;
    }
    out_slots = slots;
    out_pending = pending;
}

static void run_step_scratch(
        sim_layer_state & st,
        const std::vector<int32_t> & in_experts,
        std::vector<int32_t> & armed_pred,
        std::vector<int32_t> & hint_pred,
        std::vector<int32_t> & out_slots,
        std::vector<std::pair<int32_t, int32_t>> & out_pending) {
    auto & experts = st.scratch_experts;
    experts.assign(in_experts.begin(), in_experts.end());
    const size_t count = experts.size();
    auto & slots = st.scratch_slots;
    slots.resize(count);
    auto & requested = st.scratch_requested;
    if (requested.size() != (size_t) st.n_expert) requested.resize((size_t) st.n_expert);
    std::memset(requested.data(), 0, requested.size());
    for (int32_t e : experts) requested[(size_t) e] = 1;

    auto & pred = st.scratch_pred_in;
    pred.clear();
    if (!armed_pred.empty()) {
        pred.insert(pred.end(), armed_pred.begin(), armed_pred.end());
        armed_pred.clear();
    }
    if (!hint_pred.empty()) {
        pred.insert(pred.end(), hint_pred.begin(), hint_pred.end());
        hint_pred.clear();
    }
    auto & keep = st.scratch_keep;
    bool has_keep = false;
    if (!pred.empty()) {
        if (keep.size() != (size_t) st.n_expert) keep.resize((size_t) st.n_expert);
        std::memset(keep.data(), 0, keep.size());
        for (int32_t e : pred) keep[(size_t) e] = 1;
        has_keep = true;
    }

    auto & pending = st.scratch_pending;
    pending.clear();
    const size_t cap = (size_t) std::min(st.alloc_hi, st.n_expert);
    if (pending.capacity() < cap) pending.reserve(cap);

    for (size_t pos = 0; pos < count; ++pos) {
        const int32_t e = experts[pos];
        if (st.expert_to_slot[(size_t) e] >= 0) {
            slots[pos] = st.expert_to_slot[(size_t) e];
            continue;
        }
        int32_t slot = -1;
        for (int32_t c = 0; c < st.alloc_hi; ++c) {
            if (st.slot_to_expert[(size_t) c] == -1) { slot = c; break; }
        }
        if (slot < 0) {
            for (int pass = 0; pass < 2 && slot < 0; ++pass) {
                uint64_t oldest = UINT64_MAX;
                for (int32_t c = 0; c < st.alloc_hi; ++c) {
                    const int32_t res = st.slot_to_expert[(size_t) c];
                    if (pass == 0 && has_keep && keep[(size_t) res]) continue;
                    if (!requested[(size_t) res] && st.slot_age[(size_t) c] < oldest) {
                        oldest = st.slot_age[(size_t) c];
                        slot = c;
                    }
                }
            }
        }
        assert(slot >= 0);
        const int32_t evicted = st.slot_to_expert[(size_t) slot];
        if (evicted >= 0) st.expert_to_slot[(size_t) evicted] = -1;
        st.slot_age[(size_t) slot] = ++st.age;
        st.slot_to_expert[(size_t) slot] = e;
        st.expert_to_slot[(size_t) e] = slot;
        slots[pos] = slot;
        pending.emplace_back(e, slot);
    }
    for (size_t i = 0; i < count; ++i) {
        st.slot_age[(size_t) slots[i]] = ++st.age;
    }
    out_slots = slots;
    out_pending = pending;
}

static void test_scratch_reuse_and_slot_manager() {
    const auto parsed = llama_moe::config::parse_layer_windows(
            mobiinfer::kQwen4Q2k16gDefaultLayerWindows, 40, 172, 8, 1024);
    constexpr int kLayers = 40;
    constexpr int kExperts = 256;
    constexpr int kPrefetch = 16;

    std::mt19937 rng(42);
    std::uniform_int_distribution<int32_t> dist_exp(0, kExperts - 1);

    std::vector<sim_layer_state> ref(kLayers), opt(kLayers);
    for (int il = 0; il < kLayers; ++il) {
        const int32_t w = parsed.widths[(size_t) il] + kPrefetch;
        ref[(size_t) il].init(kExperts, w);
        opt[(size_t) il].init(kExperts, w);
    }

    // Track pointer stability after step 1 warmup (step 0 uses 7 rows = max verify size)
    std::vector<const int32_t *> ptr_experts(kLayers, nullptr);
    std::vector<const int32_t *> ptr_slots(kLayers, nullptr);
    std::vector<const uint8_t *> ptr_req(kLayers, nullptr);
    std::vector<const void *>    ptr_pending(kLayers, nullptr);

    // Also verify pred_hist / pred_hist_len capacity reuse
    std::vector<std::vector<std::pair<int32_t, std::vector<int32_t>>>> hist_opt(kLayers);
    std::vector<size_t> hist_len(kLayers, 0);
    std::vector<std::vector<int32_t>> armed_buf(kLayers), hint_buf(kLayers);

    for (int step = 0; step < 100; ++step) {
        // Alternate 7-row DFlash2 verify (step 0 first so max capacity is established) and 1-row decode
        const int n_rows = (step % 3 == 0) ? 7 : 1;
        const size_t count = (size_t) n_rows * 8;

        for (int il = 0; il < kLayers; ++il) {
            std::vector<int32_t> exps(count);
            for (size_t i = 0; i < count; ++i) exps[i] = dist_exp(rng);

            std::vector<int32_t> armed_copy(16), hint_copy(16);
            for (size_t i = 0; i < 16; ++i) {
                armed_copy[i] = dist_exp(rng);
                hint_copy[i] = dist_exp(rng);
            }
            armed_buf[(size_t) il].assign(armed_copy.begin(), armed_copy.end());
            hint_buf[(size_t) il].assign(hint_copy.begin(), hint_copy.end());

            // Test pred_hist reuse (horizon = 2)
            for (int kb = 0; kb < 2; ++kb) {
                const int tgt = il + kb + 1;
                if (tgt >= kLayers) break;
                auto & h = hist_opt[(size_t) tgt];
                size_t & hl = hist_len[(size_t) tgt];
                if (hl < h.size()) {
                    h[hl].first = il;
                    h[hl].second.assign(armed_copy.begin(), armed_copy.end());
                } else {
                    h.emplace_back(il, armed_copy);
                }
                ++hl;
            }
            // Consume pred_hist at layer il
            assert(hist_len[(size_t) il] <= 2);
            hist_len[(size_t) il] = 0;

            std::vector<int32_t> ref_slots, opt_slots;
            std::vector<std::pair<int32_t, int32_t>> ref_pending, opt_pending;
            run_step_fresh(ref[(size_t) il], exps, armed_copy, hint_copy, ref_slots, ref_pending);
            run_step_scratch(opt[(size_t) il], exps, armed_buf[(size_t) il], hint_buf[(size_t) il], opt_slots, opt_pending);

            // Bit-exact equivalence on every layer & step!
            assert(ref_slots == opt_slots);
            assert(ref_pending == opt_pending);
            assert(ref[(size_t) il].slot_to_expert == opt[(size_t) il].slot_to_expert);
            assert(ref[(size_t) il].expert_to_slot == opt[(size_t) il].expert_to_slot);
            assert(ref[(size_t) il].slot_age == opt[(size_t) il].slot_age);

            if (step == 0) {
                ptr_experts[(size_t) il] = opt[(size_t) il].scratch_experts.data();
                ptr_slots[(size_t) il]   = opt[(size_t) il].scratch_slots.data();
                ptr_req[(size_t) il]     = opt[(size_t) il].scratch_requested.data();
                ptr_pending[(size_t) il] = opt[(size_t) il].scratch_pending.data();
            } else {
                // Zero reallocations after step 0 across all 99 subsequent steps!
                assert(opt[(size_t) il].scratch_experts.data()   == ptr_experts[(size_t) il]);
                assert(opt[(size_t) il].scratch_slots.data()     == ptr_slots[(size_t) il]);
                assert(opt[(size_t) il].scratch_requested.data() == ptr_req[(size_t) il]);
                assert(opt[(size_t) il].scratch_pending.data()   == ptr_pending[(size_t) il]);
            }
        }
    }

    // Verify real llama_moe::slot_manager with non-uniform widths (min=132, max=204, tail=152)
    // and batched enqueue under a single layer mutex lock.
    for (int32_t test_c : { 204, 132, 152 }) {
        std::mutex mtx;
        llama_moe::slot_manager mgr(mtx, kExperts, test_c + kPrefetch, test_c,
                                    /*unified=*/true, kPrefetch, /*probation=*/false);
        // Batched prefetch enqueue under one lock (mirrors arm_refreshed optimization)
        std::vector<llama_moe::slot_manager::ticket> queued;
        {
            std::lock_guard<std::mutex> lk(mtx);
            for (int32_t e = 0; e < 16; ++e) {
                const auto r = mgr.enqueue(e, {1, 1});
                assert(r.action == llama_moe::slot_manager::outcome::created);
                queued.push_back(r.request);
            }
            // Re-enqueuing same experts coalesces cleanly
            for (int32_t e = 0; e < 8; ++e) {
                const auto r = mgr.enqueue(e, {1, 2});
                assert(r.action == llama_moe::slot_manager::outcome::coalesced);
            }
        }
        // Claim, load, publish queued prefetch slots
        for (const auto & q : queued) {
            std::lock_guard<std::mutex> lk(mtx);
            const auto claim = mgr.start_queued(q);
            assert(claim.owner);
            assert(claim.request.slot >= 0 && claim.request.slot < test_c + kPrefetch);
            const bool completed = mgr.complete(claim.request);
            assert(completed);
        }
        // Demand step with 7 rows x 8 experts (56 experts) overlapping prefetched set
        std::vector<int32_t> demand(56);
        for (int i = 0; i < 56; ++i) demand[(size_t) i] = i;
        {
            std::lock_guard<std::mutex> lk(mtx);
            mgr.pin_selected(demand.data(), demand.size());
            std::vector<llama_moe::slot_manager::ticket> to_load;
            for (int32_t e : demand) {
                const auto r = mgr.acquire(e, {2, 0});
                assert(r.request);
                if (e < 16) {
                    assert(!r.owner && r.action == llama_moe::slot_manager::outcome::reused);
                } else if (r.owner) {
                    to_load.push_back(r.request);
                }
            }
            for (const auto & req : to_load) {
                const bool completed = mgr.complete(req);
                assert(completed);
            }
            for (int32_t e : demand) {
                const auto obs = mgr.lookup(e);
                assert(obs.state == llama_moe::slot_manager::phase::resident);
                assert(obs.request.slot >= 0 && obs.request.slot < test_c + kPrefetch);
                mgr.touch(e);
            }
            mgr.release_selected();
        }
    }

    std::printf("[PASS] test_scratch_reuse_and_slot_manager (40 layers x 100 steps bit-exact, 0 reallocs)\n");
}

static void test_warm_threads_policy() {
    using llama_moe::config::resolve_prefill_warm_threads;

    // Automatic selection is bounded by the IO pool, four workers and available jobs.
    assert(resolve_prefill_warm_threads( 0, 8, 172) == 4);
    assert(resolve_prefill_warm_threads(-1, 8, 172) == 4);
    assert(resolve_prefill_warm_threads( 0, 2, 172) == 2);
    assert(resolve_prefill_warm_threads( 0, 1, 120) == 1);
    assert(resolve_prefill_warm_threads( 0, 0, 120) == 1);
    assert(resolve_prefill_warm_threads( 0, 8,   1) == 1);
    assert(resolve_prefill_warm_threads( 0, 8,   0) == 0);
    assert(resolve_prefill_warm_threads( 2, 8, 172) == 2);
    assert(resolve_prefill_warm_threads( 8, 8, 172) == 4);
    assert(resolve_prefill_warm_threads( 3, 2, 172) == 2);
    assert(resolve_prefill_warm_threads( 4, 8,   2) == 2);
    assert(resolve_prefill_warm_threads( 4, 8,   0) == 0);
}

static void test_model_config_isolation() {
    using mobiinfer::LayerWindows;
    using mobiinfer::prefill_prefetch_all_rows;
    using nlohmann::json;

    const json defaults = json::object();
    const json custom = {{"prefill_prefetch_all_rows", 256}, {"layer_windows", "0:180,39:140"}};
    const json uniform = {{"prefill_prefetch_all_rows", 0}, {"layer_windows", ""}};
    assert(prefill_prefetch_all_rows(defaults) == 512);
    assert(prefill_prefetch_all_rows(custom) == 256);
    assert(prefill_prefetch_all_rows(uniform) == 0);

    // Only the opt-in Qwen4 Q2_K 16 GB single-HTP text profile gets built-in windows.
    const auto automatic = LayerWindows::from_config(defaults);
    assert(automatic.resolve(true, -1, false, 172, 16, 1, true) == kExpectedQwen4LayerWindows);
    assert(automatic.resolve(true, -1, false, 172, 16, 2, true).empty());
    assert(automatic.resolve(true, -1, false, 156, 12, 1, true).empty());
    assert(automatic.resolve(true, 160, false, 160, 16, 1, true).empty());
    assert(automatic.resolve(true, -1, true, 172, 16, 1, true).empty());
    assert(automatic.resolve(true, -1, false, 172, 16, 1, false).empty());
    assert(automatic.resolve(false, -1, false, 112, 8, 1, true).empty());
    assert(automatic.resolve(false, -1, false, 80, 8, 1, true).empty());
    assert(automatic.resolve(false, -1, false, 172, 16, 1, true).empty());
    assert(LayerWindows::from_config(uniform).resolve(true, -1, false, 172, 16, 1, true).empty());
    assert(LayerWindows::from_config(custom).resolve(true, -1, false, 172, 16, 1, true) == "0:180,39:140");

    // Sequential model loads in this process must replace both environment values.
    auto load = [](const json & config, bool qwen4, bool paging = false) {
        const auto windows = LayerWindows::from_config(config);
        const auto widths = windows.resolve(qwen4, -1, false, 172, 16, 1, true);
        mobiinfer::apply_layer_windows(widths, paging);
        mobiinfer::apply_prefetch_all_rows(prefill_prefetch_all_rows(config));
        return windows.custom();
    };
    auto expect = [](const char * rows, const char * widths) {
        const char * actual_rows = std::getenv("LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS");
        const char * actual_widths = std::getenv("LLAMA_MOE_LAYER_WINDOWS");
        assert(actual_rows && std::strcmp(actual_rows, rows) == 0);
        assert(widths ? actual_widths && std::strcmp(actual_widths, widths) == 0 : !actual_widths);
    };

    const bool builtin_is_custom = load(defaults, true);
    assert(!builtin_is_custom);
    expect("512", kExpectedQwen4LayerWindows);
    mobiinfer::reset_vision_layer_windows(builtin_is_custom);
    expect("512", nullptr);
    const bool overridden = load(custom, true);
    assert(overridden);
    expect("256", "0:180,39:140");
    mobiinfer::reset_vision_layer_windows(overridden);
    expect("256", "0:180,39:140");
    const bool explicit_uniform = load(uniform, true);
    assert(!explicit_uniform);
    expect("0", nullptr);
    load(custom, true);
    load(defaults, false);
    expect("512", nullptr);
    load(custom, true);
    expect("256", "0:180,39:140");
    load(custom, true, true);
    expect("256", nullptr);
    load(defaults, true);
    expect("512", kExpectedQwen4LayerWindows);
}

static void test_prefill_prefetch_all_rows_policy() {
    using llama_moe::config::default_prefill_prefetch_all_rows;
    using llama_moe::config::parse_prefill_prefetch_all_rows;
    using llama_moe::config::prefill_prefetch_all_rows_threshold;
    using llama_moe::config::should_prefill_prefetch_all;

    static_assert(mobiinfer::default_prefill_prefetch_all_rows == default_prefill_prefetch_all_rows,
                  "app and runtime prefill_prefetch_all_rows defaults must stay in sync");

    assert(parse_prefill_prefetch_all_rows(nullptr) == 512);
    assert(parse_prefill_prefetch_all_rows("") == 512);
    assert(parse_prefill_prefetch_all_rows("512") == 512);
    assert(parse_prefill_prefetch_all_rows("256") == 256);
    assert(parse_prefill_prefetch_all_rows("0") == 0);
    assert(parse_prefill_prefetch_all_rows("-1") == -1);
    assert(parse_prefill_prefetch_all_rows("abc") == 0);

    // Default 512 boundary: 511 stays router-guided, 512 and 513 prefetch all experts.
    assert(!should_prefill_prefetch_all(511, 512));
    assert(should_prefill_prefetch_all(512, 512));
    assert(should_prefill_prefetch_all(513, 512));
    // Non-positive thresholds or row counts disable prefetch-all.
    assert(!should_prefill_prefetch_all(512, 0));
    assert(!should_prefill_prefetch_all(1024, 0));
    assert(!should_prefill_prefetch_all(1024, -1));
    assert(!should_prefill_prefetch_all(0, 512));
    assert(!should_prefill_prefetch_all(-1, 512));

    // Round-trip through the Android runtime env setter.
    unsetenv("LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS");
    assert(prefill_prefetch_all_rows_threshold() == 512);
    mobiinfer::apply_prefetch_all_rows(256);
    assert(prefill_prefetch_all_rows_threshold() == 256);
    assert(!should_prefill_prefetch_all(255, prefill_prefetch_all_rows_threshold()));
    assert(should_prefill_prefetch_all(256, prefill_prefetch_all_rows_threshold()));
    mobiinfer::apply_prefetch_all_rows(0);
    assert(prefill_prefetch_all_rows_threshold() == 0);
    assert(!should_prefill_prefetch_all(512, prefill_prefetch_all_rows_threshold()));
    mobiinfer::apply_prefetch_all_rows(512);
    assert(prefill_prefetch_all_rows_threshold() == 512);

    std::printf("[PASS] test_prefill_prefetch_all_rows_policy (511/512/513 & disable boundaries)\n");
}

static void test_expand_predicted_experts_b08() {
    using llama_moe::config::expand_predicted_experts;

    std::vector<int32_t> pred;
    std::vector<uint8_t> seen;

    // Single-row input MUST retain duplicates in rank order and drop out-of-range ids,
    // without touching/allocating `seen`.
    const std::vector<int32_t> single_row = { 99, 5, 3, 5, -1, 16, 3, 7 };
    expand_predicted_experts(single_row.data(), /*rows=*/1, /*ranks_total=*/8,
                             /*kb=*/0, /*width=*/8, /*n_expert=*/16, pred, seen);
    assert((pred == std::vector<int32_t>{ 5, 3, 5, 3, 7 }));
    assert(seen.empty());

    // Multi-row input interleaves by rank across rows, deduplicates, preserves order,
    // and respects `kb` slice offset.
    // Layout: [ranks_total=6, rows=3], horizon=2 -> width=3.
    // kb=1 uses columns 3, 4, 5 for each row:
    //   row 0: [10, 2, 7]
    //   row 1: [2, 10, -1]
    //   row 2: [5, 16, 7]
    // Expected rank-major deduplicated order:
    //   rank 0: 10 (r0), 2 (r1), 5 (r2)
    //   rank 1: 2 (dup), 10 (dup), 16 (oob)
    //   rank 2: 7 (r0), -1 (oob), 7 (dup)
    // -> { 10, 2, 5, 7 }
    const std::vector<int32_t> multi_row = {
        0, 0, 0,  10,  2,  7,
        0, 0, 0,   2, 10, -1,
        0, 0, 0,   5, 16,  7,
    };
    expand_predicted_experts(multi_row.data(), /*rows=*/3, /*ranks_total=*/6,
                             /*kb=*/1, /*width=*/3, /*n_expert=*/16, pred, seen);
    assert((pred == std::vector<int32_t>{ 10, 2, 5, 7 }));

    // Steady-state zero-reallocation invariant across repeated calls.
    const size_t pred_cap_0 = pred.capacity();
    const size_t seen_cap_0 = seen.capacity();
    for (int step = 0; step < 100; ++step) {
        expand_predicted_experts(multi_row.data(), 3, 6, 1, 3, 16, pred, seen);
        assert((pred == std::vector<int32_t>{ 10, 2, 5, 7 }));
        assert(pred.capacity() == pred_cap_0);
        assert(seen.capacity() == seen_cap_0);
    }

    // Empty / invalid / out-of-slice inputs clear pred cleanly without OOB reads.
    expand_predicted_experts(nullptr, 1, 4, 0, 4, 16, pred, seen);
    assert(pred.empty());
    expand_predicted_experts(multi_row.data(), 3, 6, /*kb=*/2, /*width=*/3, 16, pred, seen);
    assert(pred.empty());
    expand_predicted_experts(multi_row.data(), 1, 6, /*kb=*/0, /*width=*/7, 16, pred, seen);
    assert(pred.empty());

    std::printf("[PASS] test_expand_predicted_experts_b08 (single-row dupes, multi-row dedup, 0 steady-state allocs)\n");
}

static void test_layer_resize_validation_b09() {
    using llama_moe::config::classify_resize_failure_recovery;
    using llama_moe::config::layer_resize_status;
    using llama_moe::config::resize_failure_recovery;
    using llama_moe::config::validate_layer_resize_widths;

    const std::vector<uint8_t> enabled = { 1, 0, 1, 1 };

    // Size mismatch rejected.
    {
        const auto p = validate_layer_resize_widths({ 16, 16 }, enabled, 8, 1024);
        assert(p.status == layer_resize_status::err_size_mismatch);
    }
    // Negative width on enabled layer rejected; negative/zero on disabled layer ignored.
    {
        const auto p = validate_layer_resize_widths({ 16, -99, -4, 32 }, enabled, 8, 1024);
        assert(p.status == layer_resize_status::err_negative);
        assert(p.bad_layer == 2 && p.bad_width == -4);
    }
    // Mixed zero and non-zero on enabled layers rejected.
    {
        const auto p = validate_layer_resize_widths({ 16, 0, 0, 32 }, enabled, 8, 1024);
        assert(p.status == layer_resize_status::err_mixed_zero);
    }
    // All-zero enabled layers -> ok_bank_only (disabled layer value ignored).
    {
        const auto p = validate_layer_resize_widths({ 0, 999, 0, 0 }, enabled, 8, 1024);
        assert(p.status == layer_resize_status::ok_bank_only);
    }
    // Positive widths clamped to [min_width, max_width] with exact max_w; disabled stays 0.
    {
        const auto p = validate_layer_resize_widths({ 3, -5, 160, 2048 }, enabled, 8, 1024);
        assert(p.status == layer_resize_status::ok_positive);
        assert((p.clamped == std::vector<int32_t>{ 8, 0, 160, 1024 }));
        assert(p.max_w == 1024);
    }
    // Failure recovery policy: atomic local replacement keeps old window; full rebuild falls back to bank.
    assert(classify_resize_failure_recovery(/*allow_atomic=*/true) == resize_failure_recovery::keep_old_window);
    assert(classify_resize_failure_recovery(/*allow_atomic=*/false) == resize_failure_recovery::fallback_shared_bank);

    std::printf("[PASS] test_layer_resize_validation_b09 (validation, clamping, atomic/bank recovery)\n");
}

static void test_speculative_defaults_policy() {
    using mobiinfer::DraftDefaultsInput;
    using mobiinfer::default_draft_n_max;
    using mobiinfer::default_draft_p_min;
    using mobiinfer::resolve_draft_p_min;

    const bool gsq = mobiinfer::is_qwen4_gsq_q3k("/models/qwen4-35b-a3b-gsq-rco-q3k/models/qwen4-les-hexagon.gguf");
    assert(gsq && !mobiinfer::use_q2k_layer_defaults(266338304, gsq));
    assert(!mobiinfer::is_qwen4_gsq_q3k("/models/qwen4-35b-a3b-gsq-rco-q3k-copy/models/model.gguf"));
    assert(mobiinfer::use_q2k_layer_defaults(266338304, false));
    assert(!mobiinfer::use_q2k_layer_defaults(0, false));
    assert(!mobiinfer::use_q2k_layer_defaults(300LL * 1024 * 1024, false));

    // P1-4 Mix23 unified avg_layer_bytes check: L0=IQ3 (~333 MiB) but avg=259 MiB (< 300 MiB)
    // must enable Q2_K layer defaults, matching moe_memory.h (no split-brain).
    constexpr int64_t kMiB = 1024LL * 1024LL;
    assert(mobiinfer::use_q2k_layer_defaults(333LL * kMiB, false, 40LL * 259LL * kMiB, 40));
    assert(!mobiinfer::use_q2k_layer_defaults(333LL * kMiB, true, 40LL * 259LL * kMiB, 40));
    assert(!mobiinfer::use_q2k_layer_defaults(333LL * kMiB, false, 40LL * 333LL * kMiB, 40));
    assert(!mobiinfer::use_q2k_layer_defaults(333LL * kMiB, false, 0, 40));
    assert(mobiinfer::use_q2k_layer_defaults(259LL * kMiB, false, 0, 40));
    assert(mobiinfer::use_q2k_layer_defaults(259LL * kMiB, false, 40LL * 333LL * kMiB, 0));

    // DSpine (CLSM-DFlash): default n_max = min(block_size - 1, 6), never forces p_min,
    // never enables DFlash2/DSpark adaptive controller.
    {
        DraftDefaultsInput ds{};
        ds.is_dspine = true;
        ds.qwen4 = true;
        ds.is_q2k_layer = true;
        ds.cache_slots = 40;
        assert(default_draft_n_max(ds) == 6); // default block_size=8 -> min(7, 6) = 6
        ds.dspine_block_size = 8;
        assert(default_draft_n_max(ds) == 6);
        ds.dspine_block_size = 16;
        assert(default_draft_n_max(ds) == 6);
        ds.dspine_block_size = 6;
        assert(default_draft_n_max(ds) == 5);
        ds.dspine_block_size = 4;
        assert(default_draft_n_max(ds) == 3);
        ds.dspine_block_size = 2;
        assert(default_draft_n_max(ds) == 1);
        assert(default_draft_p_min(ds) == 0.0f);
        assert(!mobiinfer::default_adaptive_draft_enabled(ds, false));
        assert(mobiinfer::default_hc_group_norm(ds) == 1);
        ds.is_q2k_layer = false;
        assert(default_draft_p_min(ds) == 0.0f);
        assert(!mobiinfer::default_adaptive_draft_enabled(ds, false));
        assert(mobiinfer::default_hc_group_norm(ds) == 2);
    }

    // Qwen4 DFlash2: Q2_K -> n_max=6 (wide window >= 128 restores 0.0, mid 65..127 -> 0.10,
    // narrow 1..64 -> 0.20); Q3_K/Q4_K -> n_max=3 (partial cache 1..140 enables cum_p_sel 0.30).
    {
        DraftDefaultsInput in{};
        in.is_dflash = true;
        in.qwen4 = true;
        in.is_q2k_layer = true;
        assert(default_draft_n_max(in) == 6);
        assert(mobiinfer::default_hc_group_norm(in) == 1);
        auto other = in;
        other.is_dflash = false;
        assert(mobiinfer::default_hc_group_norm(other) == 2);
        other = in;
        other.qwen4 = false;
        assert(mobiinfer::default_hc_group_norm(other) == 2);
        assert(default_draft_n_max(other) == 5);
        in.cache_slots = 172;
        assert(default_draft_p_min(in) == 0.0f);
        in.cache_slots = 128;
        assert(default_draft_p_min(in) == 0.0f);
        in.cache_slots = 127;
        assert(default_draft_p_min(in) == 0.10f);
        in.cache_slots = 65;
        assert(default_draft_p_min(in) == 0.10f);
        in.cache_slots = 64;
        assert(default_draft_p_min(in) == 0.20f);
        in.cache_slots = 40;
        assert(default_draft_p_min(in) == 0.20f);
        in.cache_slots = 0;
        assert(default_draft_p_min(in) == 0.0f);
        in.cache_slots = -1;
        assert(default_draft_p_min(in) == 0.0f);

        in.is_q2k_layer = false;
        assert(mobiinfer::default_hc_group_norm(in) == 2);
        assert(default_draft_n_max(in) == 3);
        in.cache_slots = 141;
        assert(default_draft_p_min(in) == 0.0f);
        in.cache_slots = 140;
        assert(default_draft_p_min(in) == 0.30f);
        in.cache_slots = 120;
        assert(default_draft_p_min(in) == 0.30f);
        in.cache_slots = 40;
        assert(default_draft_p_min(in) == 0.30f);
        in.cache_slots = 0;
        assert(default_draft_p_min(in) == 0.0f);
    }

    // Qwen3.5 DSpark (qwen35-les-hexagon.gguf): n_max=5 + p_min=0.35 on both full and narrow windows.
    {
        DraftDefaultsInput in{};
        in.is_dspark = true;
        in.qwen35 = true;
        in.cache_slots = 160;
        assert(default_draft_n_max(in) == 5);
        assert(default_draft_p_min(in) == 0.35f);
        in.cache_slots = 40;
        assert(default_draft_p_min(in) == 0.35f);
    }

    // Qwen3.5 legacy DFlash: n_max=5, p_min=0.0.
    {
        DraftDefaultsInput in{};
        in.is_dflash = true;
        in.qwen35 = true;
        in.cache_slots = 40;
        assert(default_draft_n_max(in) == 5);
        assert(default_draft_p_min(in) == 0.0f);
    }

    // Sage-A1.5 DSpark: n_max=5, p_min=0.0.
    {
        DraftDefaultsInput in{};
        in.is_dspark = true;
        in.sage = true;
        in.cache_slots = 160;
        assert(default_draft_n_max(in) == 5);
        assert(default_draft_p_min(in) == 0.0f);
    }

    // MiniCPM-V-4.7 DSpark (even though its expert arch is qwen35moe, filename is neither
    // qwen35-les-hexagon.gguf nor sage-a1.5-les-hexagon.gguf): retains fallback n_max=3 and p_min=0.0.
    {
        DraftDefaultsInput in{};
        in.is_dspark = true;
        in.cache_slots = 40;
        assert(default_draft_n_max(in) == 3);
        assert(default_draft_p_min(in) == 0.0f);
    }

    // Non-DFlash / non-DSpark spec types (EAGLE3 / MTP): fallback n_max and p_min=0.0.
    {
        DraftDefaultsInput in{};
        in.qwen35 = true;
        in.cache_slots = 40;
        assert(default_draft_n_max(in) == 3);
        assert(default_draft_p_min(in) == 0.0f);
    }

    // Explicit cfg_draft_p_min (including 0.0f) overrides auto_p_min; negative falls back to auto.
    assert(resolve_draft_p_min(-1.0f, 0.35f) == 0.35f);
    assert(resolve_draft_p_min(0.0f, 0.35f) == 0.0f);
    assert(resolve_draft_p_min(0.45f, 0.35f) == 0.45f);
    assert(resolve_draft_p_min(1.5f, 0.20f) == 0.20f);

    std::printf("[PASS] test_speculative_defaults_policy (Qwen4/Qwen3.5/Sage/MiniCPM n_max & p_min)\n");
}

static void test_chunk_paging_htp_policy() {
    using mobiinfer::supports_chunk_paging;

    assert(supports_chunk_paging(true, 1));
    assert(supports_chunk_paging(true, 0));
    assert(!supports_chunk_paging(true, 2));
    assert(!supports_chunk_paging(false, 1));
    assert(!supports_chunk_paging(false, 2));

    std::printf("[PASS] test_chunk_paging_htp_policy (single vs dual HTP chunk_paging guard)\n");
}

static void test_select_preferred_draft_policy() {
    using mobiinfer::select_preferred_draft;

    // Empty / non-draft files return empty
    assert(select_preferred_draft({}).empty());
    assert(select_preferred_draft({"qwen4-les-hexagon.gguf", "mmproj-Qwen4-f16.gguf", "dflash.txt"}).empty());

    // DFlash2 Q8_0 vs Q4_0 (including selQ8-Q4_0 containing both Q8 and Q4_0): Q4_0 wins regardless of order
    const std::string q8 = "Qwen4-35B-A3B-Dflash2-Q8_0.gguf";
    const std::string q4 = "Qwen4-35B-A3B-Dflash2-Q4_0.gguf";
    const std::string q4_selq8 = "Qwen4-35B-A3B-Dflash2-m2v14-q2k-selQ8-Q4_0.gguf";
    assert(select_preferred_draft({q8, q4}) == q4);
    assert(select_preferred_draft({q4, q8}) == q4);
    assert(select_preferred_draft({q8, q4_selq8}) == q4_selq8);
    assert(select_preferred_draft({q4_selq8, q8}) == q4_selq8);
    assert(select_preferred_draft({q8}) == q8);

    // DSpark beats DFlash regardless of quant or order; q4km beats q8_0 within DSpark
    const std::string ds_q8 = "dspark-Qwen3.5-35B-A3B-Q8_0.gguf";
    const std::string ds_q4 = "dspark-Qwen3.5-35B-A3B-Q4_0.gguf";
    const std::string ds_q4km = "dspark-MiniCPM-V-4_7-q2k-q4km.gguf";
    const std::string ds_mc_q8 = "dspark-MiniCPM-V-4_7-q8_0.gguf";
    const std::string df_q4 = "Qwen3.5-35B-A3B-DFlash-Q4_0.gguf";
    assert(select_preferred_draft({df_q4, ds_q8}) == ds_q8);
    assert(select_preferred_draft({ds_q8, df_q4}) == ds_q8);
    assert(select_preferred_draft({ds_q8, ds_q4, df_q4}) == ds_q4);
    assert(select_preferred_draft({df_q4, ds_q4, ds_q8}) == ds_q4);
    assert(select_preferred_draft({ds_mc_q8, ds_q4km}) == ds_q4km);
    assert(select_preferred_draft({ds_q4km, ds_mc_q8}) == ds_q4km);

    // Lexicographical tie-breaker within equal rank
    assert(select_preferred_draft({"b-Dflash2-Q4_0.gguf", "a-Dflash2-Q4_0.gguf"}) == "a-Dflash2-Q4_0.gguf");
    assert(select_preferred_draft({"a-Dflash2-Q4_0.gguf", "b-Dflash2-Q4_0.gguf"}) == "a-Dflash2-Q4_0.gguf");

    // P0-2 DSpine / DFlashSpine / CLSM takes highest priority over DSpark & DFlash
    // even when filename contains "DFlash" substring (e.g. Qwen4-35B-A3B-DFlashSpine-IQ2.gguf).
    const std::string dspine_iq2 = "Qwen4-35B-A3B-DFlashSpine-IQ2.gguf";
    const std::string dspine_clsm = "qwen4-clsm-iq2.gguf";
    assert(mobiinfer::is_draft_gguf_filename(dspine_iq2));
    assert(mobiinfer::is_draft_gguf_filename(dspine_clsm));
    assert(!mobiinfer::is_draft_gguf_filename("qwen4-les-hexagon.gguf"));
    assert(select_preferred_draft({q4, dspine_iq2}) == dspine_iq2);
    assert(select_preferred_draft({dspine_iq2, q4}) == dspine_iq2);
    assert(select_preferred_draft({ds_q4, q4, dspine_iq2}) == dspine_iq2);
    assert(select_preferred_draft({dspine_iq2, ds_q4, q4}) == dspine_iq2);
    assert(select_preferred_draft({ds_q4, dspine_clsm}) == dspine_clsm);

    // Spec classification: DFlashSpine filename & GGUF arch=="dspine" resolve to DSPINE, not DFLASH.
    using mobiinfer::DraftSpecKind;
    using mobiinfer::classify_draft_spec_kind;
    assert(classify_draft_spec_kind("", "", dspine_iq2) == DraftSpecKind::DSPINE);
    assert(classify_draft_spec_kind("", "dspine", q4) == DraftSpecKind::DSPINE);
    assert(classify_draft_spec_kind("draft-dspine", "", "custom.gguf") == DraftSpecKind::DSPINE);
    assert(classify_draft_spec_kind("dspine", "", "custom.gguf") == DraftSpecKind::DSPINE);
    assert(classify_draft_spec_kind("clsm", "", "custom.gguf") == DraftSpecKind::DSPINE);
    assert(classify_draft_spec_kind("", "dflash", q4) == DraftSpecKind::DFLASH);
    assert(classify_draft_spec_kind("", "dflash", ds_q4) == DraftSpecKind::DSPARK);
    assert(classify_draft_spec_kind("draft-dflash", "", "custom.gguf") == DraftSpecKind::DFLASH);
    assert(classify_draft_spec_kind("draft-mtp", "", "custom.gguf") == DraftSpecKind::MTP);
    assert(classify_draft_spec_kind("", "", "custom.gguf") == DraftSpecKind::UNKNOWN);

    using mobiinfer::active_draft_family;
    assert(active_draft_family(false, true, 6, "draft-dspark", ds_q4).empty());
    assert(active_draft_family(true, false, 6, "draft-dspark", ds_q4).empty());
    assert(active_draft_family(true, true, 0, "draft-dspark", ds_q4).empty());
    assert(active_draft_family(true, true, 6, "", ds_q4).empty());
    assert(active_draft_family(true, true, 6, "draft-dspark", ds_q4) == "draft-dspark");
    assert(active_draft_family(true, true, 6, "draft-mtp", "") == "draft-mtp");
    assert(active_draft_family(true, true, 6, "draft-dspine", dspine_iq2) == "draft-dflashspine");
    assert(active_draft_family(true, true, 6, "draft-dspine", "DFlashSpine/DSpine2-b8.gguf") == "draft-dspine");
    assert(active_draft_family(true, true, 6, "draft-dflash", dspine_iq2) == "draft-dflash");

    std::printf("[PASS] test_select_preferred_draft_policy (deterministic DSpine > DSpark > DFlash, Q4_0 > Q8_0)\n");
}

static void test_adaptive_speculative_controller() {
    // 1. Disabled mode passes through static cap and p_min without extension gating.
    {
        common_speculative_adaptive_config cfg{};
        cfg.enabled = false;
        cfg.n_base = 5;
        cfg.n_max_cap = 5;
        cfg.p_min_base = 0.20f;
        common_speculative_adaptive_state st{};
        st.reset(cfg);
        auto p = st.plan_step(cfg, -1, -1.0f, 160);
        assert(p.n_max == 5);
        assert(p.p_min == 0.20f);
        assert(p.p_min_ext == 0.0f);
        auto p2 = st.plan_step(cfg, 2, 0.35f, 48);
        assert(p2.n_max == 2);
        assert(p2.p_min == 0.35f);
    }

    // 2. Qwen4 Q3_K adaptive expansion on high-confidence streaks (3 -> 4 -> 5 -> 6)
    //    and contraction on prose (6 -> ... -> 2) with low-conf p_min activation.
    {
        common_speculative_adaptive_config cfg{};
        cfg.enabled = true;
        cfg.n_base = 3;
        cfg.n_min_adapt = 2;
        cfg.n_max_cap = 6;
        cfg.p_min_base = 0.30f;
        cfg.p_min_low = 0.35f;
        cfg.p_min_ext = 0.30f;
        common_speculative_adaptive_state st{};
        st.reset(cfg);
        assert(st.n_cur == 3);

        // High-confidence full-accept streak expands smoothly up to cap=6
        for (int step = 0; step < 8; ++step) {
            auto p = st.plan_step(cfg, -1, -1.0f, 160);
            st.on_verified(p.n_max);
            st.on_accept(cfg, p.n_max, p.n_max);
        }
        assert(st.n_cur == 6);
        auto expanded = st.plan_step(cfg, -1, -1.0f, 160);
        assert(expanded.n_max == 6);
        assert(expanded.n_base_pos == 3);
        assert(expanded.p_min_ext == 0.30f);

        // Full-budget Q3_K window W=92 (not pressure-shrunk) stays uncapped at n_max=6
        auto full92 = st.plan_step(cfg, -1, -1.0f, 92, /*window_pressure_shrunk=*/false);
        assert(full92.n_max == 6);

        // Shrunk elastic window W <= 96 under pressure caps step to <= 3 (and tight W <= 64 always caps to <= 2)
        auto shrunk96 = st.plan_step(cfg, -1, -1.0f, 96, /*window_pressure_shrunk=*/true);
        assert(shrunk96.n_max == 3);
        assert(shrunk96.p_min >= 0.30f);
        auto shrunk64 = st.plan_step(cfg, -1, -1.0f, 64, /*window_pressure_shrunk=*/false);
        assert(shrunk64.n_max == 2);
        assert(shrunk64.p_min >= 0.35f);

        // Caller truncation near context/EOS limit is always respected
        auto eof_cap = st.plan_step(cfg, 1, -1.0f, 160);
        assert(eof_cap.n_max == 1);

        // Single isolated miss during a high-acceptance code streak must NOT contract n_cur
        st.on_accept(cfg, 6, 1);
        assert(st.n_cur == 6);

        // Low-acceptance prose streak contracts to floor and activates p_min_low
        for (int step = 0; step < 12; ++step) {
            auto p = st.plan_step(cfg, -1, -1.0f, 160);
            st.on_verified(p.n_max);
            st.on_accept(cfg, p.n_max, 0);
        }
        assert(st.n_cur == cfg.n_min_adapt);
        auto contracted = st.plan_step(cfg, -1, -1.0f, 160);
        assert(contracted.n_max == cfg.n_min_adapt);
        assert(contracted.p_min == 0.35f);
        assert(contracted.p_min_ext == 0.0f);

        // Reset restores initial state cleanly across requests
        st.reset(cfg);
        assert(st.n_cur == 3);
        assert(st.hi_streak == 0 && st.lo_streak == 0);
    }

    // 3. Qwen4 Q2_K extension threshold p_min_ext only activates above n_base=5
    {
        common_speculative_adaptive_config cfg{};
        cfg.enabled = true;
        cfg.n_base = 5;
        cfg.n_min_adapt = 2;
        cfg.n_max_cap = 6;
        cfg.p_min_base = 0.0f;
        cfg.p_min_low = 0.25f;
        cfg.p_min_ext = 0.40f;
        common_speculative_adaptive_state st{};
        st.reset(cfg);
        auto base_p = st.plan_step(cfg, -1, -1.0f, 172);
        assert(base_p.n_max == 5);
        assert(base_p.p_min == 0.0f);
        assert(base_p.p_min_ext == 0.0f);

        // 2 consecutive high-acceptance steps expand 5 -> 6 with p_min_ext = 0.40
        st.on_accept(cfg, 5, 5);
        st.on_accept(cfg, 5, 5);
        assert(st.n_cur == 6);
        auto ext_p = st.plan_step(cfg, -1, -1.0f, 172);
        assert(ext_p.n_max == 6);
        assert(ext_p.n_base_pos == 5);
        assert(ext_p.p_min == 0.0f);
        assert(ext_p.p_min_ext == 0.40f);
    }

    // 4. Adaptive defaults policy helper in moe_config.h
    {
        using namespace mobiinfer;
        DraftDefaultsInput q4q2{};
        q4q2.is_dflash = true; q4q2.qwen4 = true; q4q2.is_q2k_layer = true;
        assert(!default_adaptive_draft_enabled(q4q2));
        assert(default_adaptive_draft_n_max_cap(q4q2, 10200) == 6);
        assert(default_adaptive_draft_n_max_cap(q4q2, 7200) == 6);
        assert(default_adaptive_draft_p_min_ext(q4q2) == 0.55f);

        DraftDefaultsInput q4q3{};
        q4q3.is_dflash = true; q4q3.qwen4 = true; q4q3.is_q2k_layer = false;
        assert(default_adaptive_draft_enabled(q4q3));
        assert(!default_adaptive_draft_enabled(q4q3, /*gsq_sm8850=*/true));
        assert(default_draft_n_max(q4q3) == 3);
        assert(default_adaptive_draft_n_base(q4q3, 10200) == 5);
        assert(default_adaptive_draft_n_base(q4q3, 7200) == 5);
        assert(default_adaptive_draft_n_base(q4q3, 6500) == 3);
        assert(default_adaptive_draft_n_max_cap(q4q3, 10200) == 6);
        assert(default_adaptive_draft_n_max_cap(q4q3, 7200) == 6);
        assert(default_adaptive_draft_n_max_cap(q4q3, 6500) == 3);
        assert(default_adaptive_draft_p_min_ext(q4q3) == 0.25f);

        DraftDefaultsInput q35{};
        q35.is_dspark = true; q35.qwen35 = true;
        assert(default_adaptive_draft_enabled(q35));
        assert(default_adaptive_draft_n_max_cap(q35, 10200) == 7);
        assert(default_adaptive_draft_n_max_cap(q35, 7200) == 5);
        assert(default_adaptive_draft_p_min_ext(q35) == 0.45f);

        DraftDefaultsInput mc{};
        mc.is_dspark = true;
        assert(!default_adaptive_draft_enabled(mc));
        assert(default_adaptive_draft_n_max_cap(mc, 10200) == 3);

        // MiniCPM5-15B-A2.5B DSpark calibrated defaults: n_max=5, p_min=0.30, adaptive ON,
        // n_base/n_max_cap tiered (5/7 >= 10GB, 4/4 8-9.9GB, 3/3 < 8GB), p_min_ext=0.45, DDTree OFF.
        DraftDefaultsInput mc5{};
        mc5.is_dspark = true; mc5.minicpm5 = true;
        assert(default_draft_n_max(mc5) == 5);
        assert(default_draft_p_min(mc5) == 0.30f);
        assert(default_adaptive_draft_enabled(mc5));
        assert(default_adaptive_draft_n_base(mc5, 12400) == 5);
        assert(default_adaptive_draft_n_max_cap(mc5, 12400) == 7);
        assert(default_adaptive_draft_n_base(mc5, 10000) == 5);
        assert(default_adaptive_draft_n_max_cap(mc5, 10000) == 7);
        assert(default_adaptive_draft_n_base(mc5, 8900) == 4);
        assert(default_adaptive_draft_n_max_cap(mc5, 8900) == 4);
        assert(default_adaptive_draft_n_base(mc5, 8000) == 4);
        assert(default_adaptive_draft_n_max_cap(mc5, 8000) == 4);
        assert(default_adaptive_draft_n_base(mc5, 7000) == 3);
        assert(default_adaptive_draft_n_max_cap(mc5, 7000) == 3);
        assert(default_adaptive_draft_n_base(mc5, 5200) == 3);
        assert(default_adaptive_draft_n_max_cap(mc5, 5200) == 3);
        assert(default_adaptive_draft_p_min_ext(mc5) == 0.45f);
        assert(!default_spec_ddtree_enabled(mc5, /*low_vmem=*/false));

        // Shared Prefill/Decode pool eligibility gate (Design A+)
        assert(supports_shared_pf_dec_pool(/*chunk_paging=*/true, /*low_vmem=*/false,
                                           /*baseless_pool=*/false, /*arch_elastic=*/true, /*n_htp=*/1));
        assert(!supports_shared_pf_dec_pool(/*chunk_paging=*/false, false, false, true, 1));
        assert(!supports_shared_pf_dec_pool(true, /*low_vmem=*/true, false, true, 1));
        assert(!supports_shared_pf_dec_pool(true, false, /*baseless_pool=*/true, true, 1));
        assert(!supports_shared_pf_dec_pool(true, false, false, /*arch_elastic=*/false, 1));
        assert(!supports_shared_pf_dec_pool(true, false, false, true, /*n_htp=*/2));

        // RAM-tiered default chunk_paging watermarks (ZRAM swap-storm & lmkd protection)
        constexpr int64_t kGiB = 1024LL * 1024LL * 1024LL;
        const auto wm16 = resolve_default_chunk_watermarks(15LL * kGiB, /*kv_streaming=*/false);
        assert(wm16.shrink_low_mb == 1200 && wm16.grow_high_mb == 1550 && wm16.shrink_low_mb < wm16.grow_high_mb);
        assert(prompt_checkpoint_budget_bytes(-1, 950) == SIZE_MAX);
        assert(prompt_checkpoint_budget_bytes(619, 950) == 0);
        assert(prompt_checkpoint_budget_bytes(950, 950) == 0);
        assert(prompt_checkpoint_budget_bytes(951, 950) == 1024 * 1024);
        assert(prompt_checkpoint_budget_bytes(1051, 1024) == 27 * 1024 * 1024);
        assert(prompt_checkpoint_budget_bytes(INT64_MAX, 950) == SIZE_MAX);
        const auto q3k16 = resolve_default_chunk_watermarks(15LL * kGiB, false, true);
        assert(q3k16.shrink_low_mb == 1600 && q3k16.grow_high_mb == 1950);
        assert(resolve_default_chunk_watermarks(15LL * kGiB, true, true).grow_high_mb == 2400);
        assert(resolve_default_chunk_watermarks(11LL * kGiB, false, true).shrink_low_mb == 950);
        assert(resolve_default_chunk_watermarks(23LL * kGiB, false, true).shrink_low_mb == 1200);
        const auto wm16_stream = resolve_default_chunk_watermarks(15LL * kGiB, /*kv_streaming=*/true);
        assert(wm16_stream.shrink_low_mb == 1600 && wm16_stream.grow_high_mb == 2400);

        const auto wm12 = resolve_default_chunk_watermarks(11LL * kGiB, /*kv_streaming=*/false);
        assert(wm12.shrink_low_mb == 950 && wm12.grow_high_mb == 1450 && wm12.shrink_low_mb < wm12.grow_high_mb);
        const auto wm12_stream = resolve_default_chunk_watermarks(11LL * kGiB, /*kv_streaming=*/true);
        assert(wm12_stream.shrink_low_mb == 1600 && wm12_stream.grow_high_mb == 2400);

        const auto wm8 = resolve_default_chunk_watermarks(8LL * kGiB, /*kv_streaming=*/false);
        assert(wm8.shrink_low_mb == 600 && wm8.grow_high_mb == 1000 && wm8.shrink_low_mb < wm8.grow_high_mb);
        const auto wm8_stream = resolve_default_chunk_watermarks(8LL * kGiB, /*kv_streaming=*/true);
        assert(wm8_stream.shrink_low_mb == 1600 && wm8_stream.grow_high_mb == 2400);
    }

    std::printf("[PASS] test_adaptive_speculative_controller (expansion, contraction, shrunk W<=96, p_min_ext)\n");
}

static void test_slot_manager_spec_demote() {
    for (bool pf_probation : {false, true}) {
        std::mutex mtx;
        llama_moe::slot_manager mgr(mtx, /*experts=*/16, /*count=*/3, /*cache=*/3,
                                    /*unified=*/true, /*pf_limit=*/3, pf_probation);
        std::unique_lock<std::mutex> lk(mtx);

        // Load hot experts 1 and 2, then speculative-rejected expert 9 (newest by age!)
        for (int32_t e : {1, 2, 9}) {
            auto r = mgr.acquire(e, {1, 0});
            assert(r.owner);
            assert(mgr.complete(r.request));
        }
        // Expert 9 is newest (age=3), expert 1 is oldest (age=1).
        // Demote rejected expert 9: next demand miss MUST evict 9, NOT hot expert 1!
        assert(mgr.demote(9));
        auto r4 = mgr.acquire(4, {2, 0});
        assert(r4.owner);
        assert(r4.victim.expert == 9);
        assert(mgr.complete(r4.request));
        assert(mgr.resident_slot(1) >= 0);
        assert(mgr.resident_slot(2) >= 0);
        assert(mgr.resident_slot(9) < 0);

        // Pinned and persistent experts must NOT be demoted.
        mgr.pin(1);
        assert(!mgr.demote(1));
        mgr.unpin(1);
        mgr.set_persistent(2, true);
        assert(!mgr.demote(2));
        mgr.set_persistent(2, false);

        // Re-touching a demoted expert promotes it back ahead of older entries.
        assert(mgr.demote(4));
        mgr.touch(4);
        auto r5 = mgr.acquire(5, {3, 0});
        assert(r5.owner);
        assert(r5.victim.expert == 1); // oldest hot expert, NOT re-touched 4
        assert(mgr.complete(r5.request));
    }
    std::printf("[PASS] test_slot_manager_spec_demote (probation & LRU demotion, pin/persistent guards)\n");
}

static void test_prefill_dec_ram_hit_unmanaged_p0() {
    constexpr int32_t kExperts    = 32;
    constexpr int32_t kChunks     = 4;
    constexpr int32_t kChunkSlots = 4;
    constexpr int32_t kWindow     = kChunks * kChunkSlots; // 16
    constexpr size_t  kBytesPerEx = 64;

    // Ground-truth SSD weights: distinct non-poison byte pattern per expert.
    std::vector<uint8_t> ssd_weights((size_t) kExperts * kBytesPerEx);
    for (int32_t e = 0; e < kExperts; ++e) {
        std::memset(ssd_weights.data() + (size_t) e * kBytesPerEx,
                    (int) (0x10 + (e & 0x7F)), kBytesPerEx);
    }

    auto make_base_ctx = [](const llama_moe::slot_manager * mgr) {
        llama_moe::prefill_dec_ram_hit_context ctx;
        ctx.enabled              = true;
        ctx.window_mode          = false;
        ctx.dec_overlaps_prefill = false;
        ctx.slab_released        = false;
        ctx.has_dec_bindings     = true;
        ctx.bindings_match       = true;
        ctx.shared_binding_base  = false;
        ctx.has_k8_split         = false;
        ctx.feature_enabled      = true;
        ctx.manager              = mgr;
        return ctx;
    };

    // 1. Unmanaged cold-start sync prefill + chunk_paging=1 (`manager == nullptr`,
    //    e.g. LLAMA_MOE_EXPERT_READY=0 or LLAMA_MOE_GLOBAL_POOL=1).
    //    Sync prefill populates `expert_to_slot[e] = bank_slot` BEFORE calling
    //    `install_pending()`. With `manager == nullptr`, the old fallback read
    //    `expert_to_slot` as a decode slot and copied uninitialized poison bytes.
    {
        std::vector<uint8_t> dec_window((size_t) kWindow * kBytesPerEx, 0xDE); // uninitialized poison
        std::vector<uint8_t> prefill_bank((size_t) kExperts * kBytesPerEx, 0x00);
        std::vector<int32_t> expert_to_slot((size_t) kExperts, -1);

        const std::vector<int32_t> batch_experts = { 3, 7, 12, 19, 25, 30 };
        struct pending_item { int32_t expert; int32_t bank_slot; };
        std::vector<pending_item> pending;
        for (size_t i = 0; i < batch_experts.size(); ++i) {
            const int32_t e = batch_experts[i];
            const int32_t bank_slot = (int32_t) i; // 0..5, all < kWindow!
            // Exact sync-prefill ordering in llama-moe-slot.cpp: expert_to_slot is
            // written with the prefill bank slot BEFORE install_pending() runs.
            expert_to_slot[(size_t) e] = bank_slot;
            pending.push_back({ e, bank_slot });
        }

        // Confirm the legacy bug condition: every pending expert has a non-negative
        // `expert_to_slot[e]` that falls inside [0, kWindow) despite cold decode RAM.
        for (const auto & item : pending) {
            assert(expert_to_slot[(size_t) item.expert] >= 0);
            assert(expert_to_slot[(size_t) item.expert] < kWindow);
        }

        const auto unmanaged_ctx = make_base_ctx(nullptr);
        assert(!llama_moe::prefill_dec_ram_hit_eligible(unmanaged_ctx));

        int dec_ram_hits = 0;
        int ssd_reads = 0;
        for (const auto & item : pending) {
            const int32_t src_slot = llama_moe::resolve_prefill_dec_ram_hit_slot(
                unmanaged_ctx, item.expert, [](int32_t) { return true; });
            if (src_slot >= 0) {
                ++dec_ram_hits;
                std::memcpy(prefill_bank.data() + (size_t) item.bank_slot * kBytesPerEx,
                            dec_window.data() + (size_t) src_slot * kBytesPerEx,
                            kBytesPerEx);
            } else {
                ++ssd_reads;
                std::memcpy(prefill_bank.data() + (size_t) item.bank_slot * kBytesPerEx,
                            ssd_weights.data() + (size_t) item.expert * kBytesPerEx,
                            kBytesPerEx);
            }
        }
        assert(dec_ram_hits == 0);
        assert(ssd_reads == (int) pending.size());
        for (const auto & item : pending) {
            assert(std::memcmp(prefill_bank.data() + (size_t) item.bank_slot * kBytesPerEx,
                               ssd_weights.data() + (size_t) item.expert * kBytesPerEx,
                               kBytesPerEx) == 0);
        }
    }

    // 2. Managed decode window (`manager != nullptr`, LLAMA_MOE_EXPERT_READY=1):
    //    Resident decode experts MUST still hit `dec_ram_hit` at 100% speed even
    //    when `expert_to_slot` holds unrelated prefill bank indices, while loading,
    //    queued, absent, out-of-range, unbacked, and reset slots MUST miss cleanly.
    {
        std::mutex mtx;
        llama_moe::slot_manager mgr(mtx, kExperts, kWindow, kWindow, /*unified=*/true);
        std::unique_lock<std::mutex> lk(mtx);

        // Simulate chunk_paging: chunks 0..2 backed (slots 0..11), chunk 3 unbacked (12..15).
        uint8_t k8_missing = (uint8_t) (1u << 3);
        mgr.set_slot_backed_range(3 * kChunkSlots, 4 * kChunkSlots, false);
        auto window_slot_backed = [&](int32_t slot) {
            const int32_t g = slot / kChunkSlots;
            return slot >= 0 && g >= 0 && g < kChunks && !(k8_missing & (1u << g));
        };

        std::vector<uint8_t> dec_window((size_t) kWindow * kBytesPerEx, 0xDE);
        std::vector<uint8_t> prefill_bank((size_t) kExperts * kBytesPerEx, 0x00);

        // Install 3 resident experts into the managed decode window (and copy their true weights).
        const std::vector<int32_t> resident_experts = { 5, 11, 23 };
        std::vector<int32_t> expected_dec_slot((size_t) kExperts, -1);
        for (int32_t e : resident_experts) {
            auto r = mgr.acquire(e, {1, 0}, llama_moe::slot_manager::origin::prewarm, true);
            assert(r.owner && r.request.slot >= 0);
            std::memcpy(dec_window.data() + (size_t) r.request.slot * kBytesPerEx,
                        ssd_weights.data() + (size_t) e * kBytesPerEx,
                        kBytesPerEx);
            assert(mgr.complete(r.request));
            expected_dec_slot[(size_t) e] = r.request.slot;
        }
        // Expert 7 is still loading (not ready!), expert 9 is only queued.
        auto r_loading = mgr.acquire(7, {2, 0});
        assert(r_loading.owner);
        auto r_queued = mgr.enqueue(9, {2, 0});
        assert(r_queued.action == llama_moe::slot_manager::outcome::created);

        const auto managed_ctx = make_base_ctx(&mgr);
        assert(llama_moe::prefill_dec_ram_hit_eligible(managed_ctx));

        // Guard flags must each disable eligibility independently.
        {
            auto c = managed_ctx; c.enabled = false;
            assert(!llama_moe::prefill_dec_ram_hit_eligible(c));
            c = managed_ctx; c.window_mode = true;
            assert(!llama_moe::prefill_dec_ram_hit_eligible(c));
            c = managed_ctx; c.dec_overlaps_prefill = true;
            assert(!llama_moe::prefill_dec_ram_hit_eligible(c));
            c = managed_ctx; c.slab_released = true;
            assert(!llama_moe::prefill_dec_ram_hit_eligible(c));
            c = managed_ctx; c.has_dec_bindings = false;
            assert(!llama_moe::prefill_dec_ram_hit_eligible(c));
            c = managed_ctx; c.shared_binding_base = true;
            assert(!llama_moe::prefill_dec_ram_hit_eligible(c));
            c = managed_ctx; c.has_k8_split = true;
            assert(!llama_moe::prefill_dec_ram_hit_eligible(c));
            c = managed_ctx; c.feature_enabled = false;
            assert(!llama_moe::prefill_dec_ram_hit_eligible(c));
            c = managed_ctx; c.bindings_match = false;
            assert(!llama_moe::prefill_dec_ram_hit_eligible(c));
        }

        // Out-of-range expert IDs must return -1 without throwing.
        assert(llama_moe::resolve_prefill_dec_ram_hit_slot(managed_ctx, -1, window_slot_backed) == -1);
        assert(llama_moe::resolve_prefill_dec_ram_hit_slot(managed_ctx, kExperts, window_slot_backed) == -1);
        // Non-resident states (loading, queued, absent) must miss.
        assert(llama_moe::resolve_prefill_dec_ram_hit_slot(managed_ctx, 7, window_slot_backed) == -1);
        assert(llama_moe::resolve_prefill_dec_ram_hit_slot(managed_ctx, 9, window_slot_backed) == -1);
        assert(llama_moe::resolve_prefill_dec_ram_hit_slot(managed_ctx, 2, window_slot_backed) == -1);

        // Run a prefill batch containing resident (5, 11, 23) + non-resident (7, 9, 2)
        // with prefill bank slots deliberately differing from decode slots.
        const std::vector<int32_t> batch = { 2, 5, 7, 9, 11, 23 };
        int dec_ram_hits = 0;
        int ssd_reads = 0;
        for (size_t bi = 0; bi < batch.size(); ++bi) {
            const int32_t e = batch[bi];
            const int32_t bank_slot = (int32_t) (kExperts - 1 - bi);
            const int32_t src_slot = llama_moe::resolve_prefill_dec_ram_hit_slot(
                managed_ctx, e, window_slot_backed);
            if (src_slot >= 0) {
                assert(src_slot == expected_dec_slot[(size_t) e]);
                ++dec_ram_hits;
                std::memcpy(prefill_bank.data() + (size_t) bank_slot * kBytesPerEx,
                            dec_window.data() + (size_t) src_slot * kBytesPerEx,
                            kBytesPerEx);
            } else {
                ++ssd_reads;
                std::memcpy(prefill_bank.data() + (size_t) bank_slot * kBytesPerEx,
                            ssd_weights.data() + (size_t) e * kBytesPerEx,
                            kBytesPerEx);
            }
            assert(std::memcmp(prefill_bank.data() + (size_t) bank_slot * kBytesPerEx,
                               ssd_weights.data() + (size_t) e * kBytesPerEx,
                               kBytesPerEx) == 0);
        }
        assert(dec_ram_hits == 3);
        assert(ssd_reads == 3);

        // Layer-level unbacked mask (`window_slot_backed` == false) must block RAM hits
        // even before manager unback runs (belt-and-suspenders guard).
        const int32_t chunk_of_5 = expected_dec_slot[5] / kChunkSlots;
        k8_missing |= (uint8_t) (1u << chunk_of_5);
        assert(llama_moe::resolve_prefill_dec_ram_hit_slot(managed_ctx, 5, window_slot_backed) == -1);
        k8_missing &= (uint8_t) ~(1u << chunk_of_5);
        assert(llama_moe::resolve_prefill_dec_ram_hit_slot(managed_ctx, 5, window_slot_backed) == expected_dec_slot[5]);

        // Unbacking the chunk in `slot_manager` evicts residents -> must miss.
        assert(mgr.fail(r_loading.request, {})); // clear loading writer before unback/reset
        mgr.set_slot_backed_range(chunk_of_5 * kChunkSlots, (chunk_of_5 + 1) * kChunkSlots, false);
        assert(llama_moe::resolve_prefill_dec_ram_hit_slot(managed_ctx, 5, [](int32_t) { return true; }) == -1);

        // After reset_binding() (e.g. park/unpark), all remaining experts must miss.
        mgr.reset_binding();
        for (int32_t e : resident_experts) {
            assert(llama_moe::resolve_prefill_dec_ram_hit_slot(managed_ctx, e, [](int32_t) { return true; }) == -1);
        }
    }

    std::printf("[PASS] test_prefill_dec_ram_hit_unmanaged_p0 (unmanaged=0 hits, managed=100%% hits, chunk-unback/reset safe)\n");
}

static void test_hybrid_prefill_reuse_and_warm_gating() {
    using llama_moe::binding_buffer_range;
    using llama_moe::classify_layer_prefill_reuse;
    using llama_moe::config::should_enable_prefill_warm;

    // 1. Prefill-warm gating: cold chunk warms once; warmed middle/non-final
    //    chunks never re-warm; final prompt chunk refreshes once; decode never warms.
    assert(!should_enable_prefill_warm(false, false, false, 1));
    assert(!should_enable_prefill_warm(true,  true,  false, 8));
    assert( should_enable_prefill_warm(false, false, false, 512));
    assert( should_enable_prefill_warm(true,  false, false, 495));
    assert(!should_enable_prefill_warm(false, false, true,  512));
    assert(!should_enable_prefill_warm(true,  false, true,  512)); // regression: ubatch 1 of non-final n_batch=1024
    assert(!should_enable_prefill_warm(false, true,  true,  512)); // ubatch 0 of final n_batch=1024
    assert( should_enable_prefill_warm(true,  true,  true,  213)); // final ubatch of final prompt batch

    // 2. Mixed-quant 2-bank phase_reuse=1 geometry (mirrors Qwen4-35B-A3B Q3_K_M):
    //    - gate / up (Q3_K): 40 layers sharing one buffer; pf banks sit at tail [2048..2560)
    //    - down (Q5_K): ONLY L0 (bank 0 [0..256)) & L1 (bank 1 [256..512)); dec [0..64), [64..128)
    //    - down (Q4_K): L2..L39 sharing one buffer; pf banks at tail [1920..2432)
    const void * buf_gate   = reinterpret_cast<const void *>(0x1000);
    const void * buf_up     = reinterpret_cast<const void *>(0x2000);
    const void * buf_down_q5 = reinterpret_cast<const void *>(0x3000);
    const void * buf_down_q4 = reinterpret_cast<const void *>(0x4000);
    constexpr uintptr_t S = 1024; // 1 unit per slot

    // L0 under 2-bank phase_reuse: gate/up disjoint, down exclusive Bank 0.
    const std::vector<binding_buffer_range> l0_pf = {
        { buf_gate,    2048 * S, 2304 * S },
        { buf_up,      2048 * S, 2304 * S },
        { buf_down_q5,    0 * S,  256 * S },
    };
    const std::vector<binding_buffer_range> l0_dec = {
        { buf_gate,       0 * S,   64 * S },
        { buf_up,         0 * S,   64 * S },
        { buf_down_q5,    0 * S,   64 * S },
    };
    const std::vector<binding_buffer_range> l1_pf = {
        { buf_gate,    2304 * S, 2560 * S },
        { buf_up,      2304 * S, 2560 * S },
        { buf_down_q5,  256 * S,  512 * S },
    };
    const std::vector<binding_buffer_range> l2_pf = {
        { buf_gate,    2048 * S, 2304 * S },
        { buf_up,      2048 * S, 2304 * S },
        { buf_down_q4, 1920 * S, 2176 * S },
    };
    std::vector<binding_buffer_range> other_for_l0 = l1_pf;
    other_for_l0.insert(other_for_l0.end(), l2_pf.begin(), l2_pf.end());

    const auto p_l0 = classify_layer_prefill_reuse(l0_pf, l0_dec, other_for_l0, /*identity_bank_slots=*/true);
    assert(p_l0.dec_overlaps_prefill);
    assert(p_l0.hybrid_prefill_reuse);
    assert(p_l0.binding_dec_disjoint.size() == 3);
    assert(p_l0.binding_dec_disjoint[0] == 1 && p_l0.binding_dec_disjoint[1] == 1 && p_l0.binding_dec_disjoint[2] == 0);
    assert(p_l0.binding_pf_bank_exclusive[0] == 0 && p_l0.binding_pf_bank_exclusive[1] == 0 && p_l0.binding_pf_bank_exclusive[2] == 1);

    // Non-identity bank mapping must reject hybrid reuse even when bank is exclusive.
    const auto p_l0_nonid = classify_layer_prefill_reuse(l0_pf, l0_dec, other_for_l0, /*identity_bank_slots=*/false);
    assert(p_l0_nonid.dec_overlaps_prefill);
    assert(!p_l0_nonid.hybrid_prefill_reuse);

    // 1-bank mode: L1 shares Q5_K bank [0..256) with L0 -> NOT exclusive -> rejected!
    std::vector<binding_buffer_range> other_1bank = {
        { buf_gate,    2048 * S, 2304 * S },
        { buf_up,      2048 * S, 2304 * S },
        { buf_down_q5,    0 * S,  256 * S },
    };
    const auto p_l0_1bank = classify_layer_prefill_reuse(l0_pf, l0_dec, other_1bank, /*identity_bank_slots=*/true);
    assert(p_l0_1bank.dec_overlaps_prefill);
    assert(!p_l0_1bank.hybrid_prefill_reuse);
    assert(p_l0_1bank.binding_pf_bank_exclusive[2] == 0);

    // P0 regression: {L0, L_last} sharing the elevated-quant down buffer under
    // 2-bank phase_reuse=1. L_last's 1-row prefill_tail_output_layer writes into
    // L_last_dec mid-prefill; if L_last_dec overlaps L0_pf[down], L0 MUST reject
    // exclusivity & hybrid_prefill_reuse!
    const std::vector<binding_buffer_range> l_last_dec_overlap = {
        { buf_gate,    2496 * S, 2560 * S },
        { buf_up,      2496 * S, 2560 * S },
        { buf_down_q5,   64 * S,  128 * S }, // overlaps L0's bank 0 [0..256)
    };
    const auto p_l0_last_overlap = classify_layer_prefill_reuse(
        l0_pf, l0_dec, other_for_l0, /*identity_bank_slots=*/true, l_last_dec_overlap);
    assert(p_l0_last_overlap.dec_overlaps_prefill);
    assert(!p_l0_last_overlap.hybrid_prefill_reuse);
    assert(p_l0_last_overlap.binding_pf_bank_exclusive[2] == 0);

    // Contrast: when L_last_dec lives in a disjoint quant buffer (e.g. Q4_K down),
    // L0's Q5_K bank 0 remains exclusive and hybrid_prefill_reuse stays enabled.
    const std::vector<binding_buffer_range> l_last_dec_disjoint = {
        { buf_gate,    2496 * S, 2560 * S },
        { buf_up,      2496 * S, 2560 * S },
        { buf_down_q4, 2368 * S, 2432 * S },
    };
    const auto p_l0_last_disjoint = classify_layer_prefill_reuse(
        l0_pf, l0_dec, other_for_l0, /*identity_bank_slots=*/true, l_last_dec_disjoint);
    assert(p_l0_last_disjoint.dec_overlaps_prefill);
    assert(p_l0_last_disjoint.hybrid_prefill_reuse);
    assert(p_l0_last_disjoint.binding_pf_bank_exclusive[2] == 1);

    // Disjoint middle layer (L2): full disjoint reuse, NOT hybrid.
    const std::vector<binding_buffer_range> l2_dec = {
        { buf_gate,     128 * S,  192 * S },
        { buf_up,       128 * S,  192 * S },
        { buf_down_q4,    0 * S,   64 * S },
    };
    const auto p_l2 = classify_layer_prefill_reuse(l2_pf, l2_dec, l0_pf, /*identity_bank_slots=*/true);
    assert(!p_l2.dec_overlaps_prefill);
    assert(!p_l2.hybrid_prefill_reuse);

    // Tail overlapped layer (L32): all 3 families overlap shared pf bank -> rejected!
    const std::vector<binding_buffer_range> l32_dec = {
        { buf_gate,    2048 * S, 2112 * S },
        { buf_up,      2048 * S, 2112 * S },
        { buf_down_q4, 1920 * S, 1984 * S },
    };
    const auto p_l32 = classify_layer_prefill_reuse(l2_pf, l32_dec, l0_pf, /*identity_bank_slots=*/true);
    assert(p_l32.dec_overlaps_prefill);
    assert(!p_l32.hybrid_prefill_reuse);

    // 3. Verify prefill_dec_ram_hit_eligible + end-to-end hybrid chunk1->chunk2->decode-reset data integrity.
    std::mutex mtx;
    constexpr int32_t kExperts = 32;
    constexpr int32_t kWindow  = 8;
    constexpr size_t  kFamBytes = 16;
    llama_moe::slot_manager mgr(mtx, kExperts, kWindow, kWindow, true, 0);

    llama_moe::prefill_dec_ram_hit_context ctx;
    ctx.enabled              = true;
    ctx.window_mode          = false;
    ctx.dec_overlaps_prefill = true;
    ctx.hybrid_prefill_reuse = false;
    ctx.has_dec_bindings     = true;
    ctx.bindings_match       = true;
    ctx.feature_enabled      = true;
    ctx.manager              = &mgr;
    assert(!llama_moe::prefill_dec_ram_hit_eligible(ctx));
    ctx.hybrid_prefill_reuse = true;
    assert(llama_moe::prefill_dec_ram_hit_eligible(ctx));

    // Simulate 3 families: gate/up disjoint (dec_buf), down exclusive (pf_down overlaps dec_down).
    std::vector<uint8_t> ssd_gate((size_t) kExperts * kFamBytes), ssd_up((size_t) kExperts * kFamBytes), ssd_down((size_t) kExperts * kFamBytes);
    for (int32_t e = 0; e < kExperts; ++e) {
        std::memset(ssd_gate.data() + (size_t) e * kFamBytes, (uint8_t) (0x10 + e), kFamBytes);
        std::memset(ssd_up.data()   + (size_t) e * kFamBytes, (uint8_t) (0x50 + e), kFamBytes);
        std::memset(ssd_down.data() + (size_t) e * kFamBytes, (uint8_t) (0x90 + e), kFamBytes);
    }
    std::vector<uint8_t> pf_gate((size_t) kExperts * kFamBytes, 0), pf_up((size_t) kExperts * kFamBytes, 0), pf_down((size_t) kExperts * kFamBytes, 0);
    std::vector<uint8_t> dec_gate((size_t) kWindow * kFamBytes, 0), dec_up((size_t) kWindow * kFamBytes, 0);
    std::vector<uint8_t> pf_excl_res((size_t) kExperts, 0);

    // Chunk 1: read experts {3, 7, 12} from SSD into identity prefill bank, warm ONLY gate/up into dec.
    for (int32_t e : {3, 7, 12}) {
        std::memcpy(pf_gate.data() + (size_t) e * kFamBytes, ssd_gate.data() + (size_t) e * kFamBytes, kFamBytes);
        std::memcpy(pf_up.data()   + (size_t) e * kFamBytes, ssd_up.data()   + (size_t) e * kFamBytes, kFamBytes);
        std::memcpy(pf_down.data() + (size_t) e * kFamBytes, ssd_down.data() + (size_t) e * kFamBytes, kFamBytes);
        pf_excl_res[(size_t) e] = 1;
        auto r = mgr.acquire(e, {1, 0}, llama_moe::slot_manager::origin::prewarm, true);
        assert(r.owner);
        std::memcpy(dec_gate.data() + (size_t) r.request.slot * kFamBytes, pf_gate.data() + (size_t) e * kFamBytes, kFamBytes);
        std::memcpy(dec_up.data()   + (size_t) r.request.slot * kFamBytes, pf_up.data()   + (size_t) e * kFamBytes, kFamBytes);
        assert(mgr.complete(r.request));
    }
    // Other layers overwrite shared pf_gate / pf_up between Chunk 1 and Chunk 2, while exclusive pf_down survives!
    std::fill(pf_gate.begin(), pf_gate.end(), 0xCC);
    std::fill(pf_up.begin(),   pf_up.end(),   0xDD);

    // Chunk 2: request {3, 7, 15} -> 3 & 7 hit RAM (copy gate/up, keep down in-place), 15 misses SSD.
    int n_hits = 0, n_misses = 0;
    for (int32_t e : {3, 7, 15}) {
        const int32_t src = pf_excl_res[(size_t) e]
            ? llama_moe::resolve_prefill_dec_ram_hit_slot(ctx, e, [](int32_t) { return true; })
            : -1;
        if (src >= 0) {
            ++n_hits;
            std::memcpy(pf_gate.data() + (size_t) e * kFamBytes, dec_gate.data() + (size_t) src * kFamBytes, kFamBytes);
            std::memcpy(pf_up.data()   + (size_t) e * kFamBytes, dec_up.data()   + (size_t) src * kFamBytes, kFamBytes);
            // pf_down untouched!
        } else {
            ++n_misses;
            std::memcpy(pf_gate.data() + (size_t) e * kFamBytes, ssd_gate.data() + (size_t) e * kFamBytes, kFamBytes);
            std::memcpy(pf_up.data()   + (size_t) e * kFamBytes, ssd_up.data()   + (size_t) e * kFamBytes, kFamBytes);
            std::memcpy(pf_down.data() + (size_t) e * kFamBytes, ssd_down.data() + (size_t) e * kFamBytes, kFamBytes);
            pf_excl_res[(size_t) e] = 1;
        }
        assert(std::memcmp(pf_gate.data() + (size_t) e * kFamBytes, ssd_gate.data() + (size_t) e * kFamBytes, kFamBytes) == 0);
        assert(std::memcmp(pf_up.data()   + (size_t) e * kFamBytes, ssd_up.data()   + (size_t) e * kFamBytes, kFamBytes) == 0);
        assert(std::memcmp(pf_down.data() + (size_t) e * kFamBytes, ssd_down.data() + (size_t) e * kFamBytes, kFamBytes) == 0);
    }
    assert(n_hits == 2 && n_misses == 1);

    // Entering Decode resets both manager and pf_excl_res -> Turn 2 starts 100% clean.
    mgr.reset_binding();
    std::fill(pf_excl_res.begin(), pf_excl_res.end(), 0);
    assert(llama_moe::resolve_prefill_dec_ram_hit_slot(ctx, 3, [](int32_t) { return true; }) == -1);

    std::printf("[PASS] test_hybrid_prefill_reuse_and_warm_gating (2-bank hybrid L0/L1, 1-bank guard, warm gating, 0-corruption)\n");
}

static void test_conversation_reset_reclaim_watermark() {
    constexpr int64_t kGiB = 1024LL * 1024LL * 1024LL;
    assert(mobiinfer::resolve_conversation_reset_reclaim_low_mb(false, 16LL * kGiB, false, false, 0) == 0);
    assert(mobiinfer::resolve_conversation_reset_reclaim_low_mb(true, 16LL * kGiB, false, false, 0) ==
           1200 + mobiinfer::kConversationResetPrefillHeadroomMb);
    assert(mobiinfer::resolve_conversation_reset_reclaim_low_mb(true, 12LL * kGiB, false, false, 0) ==
           950 + mobiinfer::kConversationResetPrefillHeadroomMb);
    assert(mobiinfer::resolve_conversation_reset_reclaim_low_mb(true, 16LL * kGiB, true, false, 0) ==
           1600 + mobiinfer::kConversationResetPrefillHeadroomMb);
    assert(mobiinfer::resolve_conversation_reset_reclaim_low_mb(true, 16LL * kGiB, false, false, 1400) ==
           1400 + mobiinfer::kConversationResetPrefillHeadroomMb);
    std::printf("[PASS] test_conversation_reset_reclaim_watermark\n");
}

} // namespace

int main() {
    test_nonuniform_windows_and_phase_reuse_geometry();
    test_scratch_reuse_and_slot_manager();
    test_warm_threads_policy();
    test_model_config_isolation();
    test_prefill_prefetch_all_rows_policy();
    test_expand_predicted_experts_b08();
    test_layer_resize_validation_b09();
    test_speculative_defaults_policy();
    test_chunk_paging_htp_policy();
    test_select_preferred_draft_policy();
    test_adaptive_speculative_controller();
    test_slot_manager_spec_demote();
    test_prefill_dec_ram_hit_unmanaged_p0();
    test_hybrid_prefill_reuse_and_warm_gating();
    test_conversation_reset_reclaim_watermark();
    std::printf("ALL WT-3 HOST TESTS PASSED!\n");
    return 0;
}
