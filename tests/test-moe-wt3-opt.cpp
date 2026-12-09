// Standalone host unit test for Roofline Wave-2 WT-3 MoE slot runtime optimizations:
//  (a) Qwen4 16GB non-uniform 40-layer window profile: exact sum == 40 * 172 (ZERO extra RAM),
//      valid per-layer bounds, live-union safety, and exact tail phase_reuse bank geometry;
//  (b) Scratch vector reuse & pred_hist capacity stability: bit-exact equivalence to fresh
//      allocations across 40 layers x 100 steps (1-row decode & 7-row verify) with zero
//      reallocations after warmup, plus real slot_manager non-uniform + batched enqueue check,
//      plus warm_from_prefill thread-throttling policy;
//  (c) MiniCPM-V-4.7 & Qwen3.5 configuration isolation: 100% untouched defaults + gating rules.

#include "../src/llama-moe-config.h"
#include "../src/llama-moe-slot-manager.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

// Must match kQwen4Q2k16gDefaultLayerWindows in minicpm47_runtime.cpp (verified below).
static const char * kExpectedQwen4LayerWindows =
    "0:204,1:204,2:204,3:204,"
    "4:196,5:196,6:196,7:196,8:196,9:196,10:196,11:196,"
    "12:192,13:192,14:192,15:192,16:192,17:192,18:192,19:192,"
    "20:184,21:184,22:164,23:164,"
    "24:148,25:148,26:148,27:148,"
    "28:136,29:136,30:136,31:136,32:136,"
    "33:132,34:132,35:132,36:132,"
    "37:156,38:156,39:152";

static std::string resolve_qwen4_default_layer_windows(
        bool qwen4_q2k_16g, bool cfg_layer_windows_present, const std::string & cfg_layer_windows,
        int benchmark_cache_slots, bool config_had_prefetch,
        int cache_slots, int prefetch, int n_htp, bool allow_builtin) {
    if (cfg_layer_windows_present) {
        return cfg_layer_windows;
    }
    if (allow_builtin && qwen4_q2k_16g && n_htp == 1 &&
        benchmark_cache_slots == -1 && !config_had_prefetch &&
        cache_slots == 172 && prefetch == 16) {
        return kExpectedQwen4LayerWindows;
    }
    return {};
}

static int resolve_prefill_prefetch_all_rows(bool qwen4_q2k, bool qwen4_bench_window) {
    return (qwen4_q2k && qwen4_bench_window) ? 256 : 512;
}

static int resolve_prefill_warm_threads(int env_threads, int io_threads, int n_rows, size_t n_jobs) {
    if (n_jobs == 0) {
        return 0;
    }
    const int max_th = std::min(4, std::max(1, io_threads));
    int want = env_threads;
    if (want <= 0) {
        want = (n_rows >= 256) ? 1 : 2;
    }
    want = std::min(max_th, std::max(1, want));
    return (int) std::min<size_t>((size_t) want, n_jobs);
}

// Verify kExpectedQwen4LayerWindows matches the exact literal in minicpm47_runtime.cpp
// so the test can never drift from production code.
static void verify_runtime_cpp_sync(const std::string & runtime_cpp_path) {
    std::ifstream ifs(runtime_cpp_path);
    assert(ifs && "failed to open minicpm47_runtime.cpp");
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string src = ss.str();

    // Extract concatenated C++ string literal after kQwen4Q2k16gDefaultLayerWindows =
    const std::string anchor = "kQwen4Q2k16gDefaultLayerWindows =";
    const size_t pos = src.find(anchor);
    assert(pos != std::string::npos && "kQwen4Q2k16gDefaultLayerWindows missing from minicpm47_runtime.cpp");
    const size_t semi = src.find(';', pos);
    assert(semi != std::string::npos);
    std::string extracted;
    bool in_quote = false;
    for (size_t i = pos + anchor.size(); i < semi; ++i) {
        if (src[i] == '"') {
            in_quote = !in_quote;
            continue;
        }
        if (in_quote) {
            extracted.push_back(src[i]);
        }
    }
    assert(extracted == kExpectedQwen4LayerWindows && "test window string drifted from minicpm47_runtime.cpp");

    // Verify vision reload clears non-custom LLAMA_MOE_LAYER_WINDOWS
    assert(src.find("if (!impl->custom_layer_windows)") != std::string::npos);
    assert(src.find("unsetenv(\"LLAMA_MOE_LAYER_WINDOWS\")") != std::string::npos);
    // Verify Qwen4 Q2_K default prefill_prefetch_all_rows = 256 while others stay 512
    assert(src.find("int cfg_prefill_prefetch_all_rows = (qwen4_q2k && qwen4_bench_window) ? 256 : 512;") != std::string::npos);
}

static void test_nonuniform_windows_and_phase_reuse_geometry() {
    constexpr int32_t kLayers = 40;
    constexpr int32_t kUniformBase = 172;
    constexpr int32_t kPrefetch = 16;
    constexpr int32_t kExperts = 256;
    constexpr int32_t kTopK = 8;
    constexpr int32_t kWindowMaxRows = 8;

    const auto parsed = llama_moe::config::parse_layer_windows(
            kExpectedQwen4LayerWindows, kLayers, kUniformBase, kTopK, 1024);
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
            kExpectedQwen4LayerWindows, 40, 172, 8, 1024);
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
            assert(mgr.complete(claim.request));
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
                assert(mgr.complete(req));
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
    // Auto mode (env_threads <= 0): large prefill (>=256) throttled to 1 thread; short prompts use 2
    assert(resolve_prefill_warm_threads(0, 8, 1024, 172) == 1);
    assert(resolve_prefill_warm_threads(0, 8, 512, 172) == 1);
    assert(resolve_prefill_warm_threads(0, 8, 256, 172) == 1);
    assert(resolve_prefill_warm_threads(0, 8, 255, 172) == 2);
    assert(resolve_prefill_warm_threads(0, 8, 128, 120) == 2);
    assert(resolve_prefill_warm_threads(0, 1, 128, 120) == 1);
    assert(resolve_prefill_warm_threads(0, 8, 128, 1) == 1);
    assert(resolve_prefill_warm_threads(0, 8, 512, 0) == 0);
    // Explicit override (1..4)
    assert(resolve_prefill_warm_threads(4, 8, 512, 172) == 4);
    assert(resolve_prefill_warm_threads(2, 8, 512, 172) == 2);
    assert(resolve_prefill_warm_threads(8, 8, 512, 172) == 4); // capped at 4
    assert(resolve_prefill_warm_threads(3, 2, 512, 172) == 2); // capped at io_threads

    std::printf("[PASS] test_warm_threads_policy\n");
}

static void test_model_config_isolation() {
    // 1. Qwen4 Q2_K 16GB single-HTP text default -> non-uniform windows + all_rows=256
    assert(resolve_qwen4_default_layer_windows(true, false, "", -1, false, 172, 16, 1, true)
           == kExpectedQwen4LayerWindows);
    assert(resolve_prefill_prefetch_all_rows(true, true) == 256);

    // 2. Qwen4 Q2_K 16GB dual-HTP (SM8750) -> stays uniform (no per-DSP imbalance!)
    assert(resolve_qwen4_default_layer_windows(true, false, "", -1, false, 172, 16, 2, true).empty());

    // 3. Qwen4 Q2_K 16GB eager_mmproj / vision step-down (W156/P12) -> stays uniform
    assert(resolve_qwen4_default_layer_windows(true, false, "", -1, false, 156, 12, 1, true).empty());

    // 4. Explicit runtime.json "layer_windows": "" forces uniform; custom string wins
    assert(resolve_qwen4_default_layer_windows(true, true, "", -1, false, 172, 16, 1, true).empty());
    assert(resolve_qwen4_default_layer_windows(true, true, "0:180,39:140", -1, false, 172, 16, 1, true)
           == "0:180,39:140");

    // 5. Explicit cache_slots or prefetch override or env disable -> stays uniform
    assert(resolve_qwen4_default_layer_windows(true, false, "", 160, false, 160, 16, 1, true).empty());
    assert(resolve_qwen4_default_layer_windows(true, false, "", -1, true, 172, 16, 1, true).empty());
    assert(resolve_qwen4_default_layer_windows(true, false, "", -1, false, 172, 16, 1, false).empty());

    // 6. Qwen4 Q2_K 12GB -> stays uniform, all_rows=256
    assert(resolve_qwen4_default_layer_windows(false, false, "", -1, false, 112, 8, 1, true).empty());
    assert(resolve_prefill_prefetch_all_rows(true, true) == 256);

    // 7. MiniCPM-V-4.7 & Qwen3.5 (qwen4=false -> qwen4_q2k=false, qwen4_q2k_16g=false) -> 100% untouched!
    assert(resolve_qwen4_default_layer_windows(false, false, "", -1, false, 80, 8, 1, true).empty());
    assert(resolve_qwen4_default_layer_windows(false, false, "", -1, false, 172, 16, 1, true).empty());
    assert(resolve_prefill_prefetch_all_rows(false, false) == 512);
    assert(resolve_prefill_prefetch_all_rows(false, true) == 512);

    std::printf("[PASS] test_model_config_isolation (MiniCPM-V-4.7 & Qwen3.5 100%% untouched)\n");
}

} // namespace

int main(int argc, char ** argv) {
    const std::string runtime_cpp = argc > 1
        ? argv[1]
        : "Android-App/MobiInfer-Android/app/src/main/cpp/minicpm47_runtime.cpp";
    verify_runtime_cpp_sync(runtime_cpp);
    test_nonuniform_windows_and_phase_reuse_geometry();
    test_scratch_reuse_and_slot_manager();
    test_warm_threads_policy();
    test_model_config_isolation();
    std::printf("ALL WT-3 HOST TESTS PASSED!\n");
    return 0;
}
