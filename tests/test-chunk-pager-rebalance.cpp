// Host unit tests & synthetic Zipf / domain-shift simulations for online
// miss-rate-driven asymmetric W_l chunk rebalancing in chunk_pager.

#include "../src/llama-moe-chunk-pager.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace llama_moe;

static int g_failures = 0;
static const char * g_case = "";

#define SECTION(name) do { \
    g_case = (name); \
    std::fprintf(stderr, "[case] %s\n", g_case); \
} while (0)

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d (%s) %s\n", __FILE__, __LINE__, g_case, #cond); \
        ++g_failures; \
    } \
} while (0)

#define CHECK_THROWS(expr) do { \
    bool threw = false; \
    try { expr; } catch (const std::invalid_argument &) { threw = true; } \
    if (!threw) { \
        std::fprintf(stderr, "[FAIL] %s:%d (%s) expected throw: %s\n", __FILE__, __LINE__, g_case, #expr); \
        ++g_failures; \
    } \
} while (0)

// Minimal per-layer LRU expert cache simulator matching chunk_pager slot geometry.
struct sim_layer_cache {
    int32_t chunks_per_layer = 0;
    int32_t slots_per_chunk  = 0;
    int32_t n_expert         = 0;
    uint64_t clock           = 0;
    std::vector<int32_t>  slot_expert;
    std::vector<uint64_t> slot_age;
    std::vector<uint8_t>  chunk_res;

    void init(int32_t cpl, int32_t spc, int32_t ne, int32_t init_res) {
        chunks_per_layer = cpl;
        slots_per_chunk  = spc;
        n_expert         = ne;
        clock            = 0;
        slot_expert.assign((size_t) (cpl * spc), -1);
        slot_age.assign((size_t) (cpl * spc), 0);
        chunk_res.assign((size_t) cpl, 0);
        for (int32_t c = 0; c < init_res; ++c) chunk_res[(size_t) c] = 1;
    }

    void on_alloc(int32_t c) {
        chunk_res[(size_t) c] = 1;
    }

    void on_free(int32_t c) {
        chunk_res[(size_t) c] = 0;
        const int32_t lo = c * slots_per_chunk;
        const int32_t hi = lo + slots_per_chunk;
        for (int32_t s = lo; s < hi; ++s) {
            slot_expert[(size_t) s] = -1;
            slot_age[(size_t) s]    = 0;
        }
    }

    int32_t live_in_chunk(int32_t c) const {
        int32_t n = 0;
        const int32_t lo = c * slots_per_chunk;
        const int32_t hi = lo + slots_per_chunk;
        for (int32_t s = lo; s < hi; ++s) {
            if (slot_expert[(size_t) s] >= 0) ++n;
        }
        return n;
    }

    // Access top-k unique experts; returns exact miss count and updates LRU slots.
    int32_t step(const std::vector<int32_t> & experts, chunk_pager & pager, int32_t layer, int64_t age) {
        ++clock;
        int32_t misses = 0;
        std::vector<int32_t> miss_list;
        miss_list.reserve(experts.size());
        for (int32_t e : experts) {
            int32_t found_slot = -1;
            for (int32_t c = 0; c < chunks_per_layer; ++c) {
                if (!chunk_res[(size_t) c]) continue;
                const int32_t lo = c * slots_per_chunk;
                const int32_t hi = lo + slots_per_chunk;
                for (int32_t s = lo; s < hi; ++s) {
                    if (slot_expert[(size_t) s] == e) {
                        found_slot = s;
                        break;
                    }
                }
                if (found_slot >= 0) break;
            }
            if (found_slot >= 0) {
                slot_age[(size_t) found_slot] = clock;
                pager.touch(layer, found_slot, age);
            } else {
                ++misses;
                miss_list.push_back(e);
            }
        }
        for (int32_t e : miss_list) {
            int32_t victim = -1;
            uint64_t best_age = UINT64_MAX;
            for (int32_t c = 0; c < chunks_per_layer; ++c) {
                if (!chunk_res[(size_t) c]) continue;
                const int32_t lo = c * slots_per_chunk;
                const int32_t hi = lo + slots_per_chunk;
                for (int32_t s = lo; s < hi; ++s) {
                    if (slot_expert[(size_t) s] < 0) {
                        victim = s;
                        break;
                    }
                    if (slot_age[(size_t) s] < best_age) {
                        best_age = slot_age[(size_t) s];
                        victim   = s;
                    }
                }
                if (victim >= 0 && slot_expert[(size_t) victim] < 0) break;
            }
            if (victim >= 0) {
                slot_expert[(size_t) victim] = e;
                slot_age[(size_t) victim]    = clock;
                pager.touch(layer, victim, age);
            }
        }
        return misses;
    }
};

// Build a Zipf CDF over [0, n_expert) with exponent s >= 0.
static std::vector<double> make_zipf_cdf(int32_t n_expert, double s) {
    std::vector<double> cdf((size_t) n_expert, 0.0);
    double sum = 0.0;
    for (int32_t i = 0; i < n_expert; ++i) {
        sum += 1.0 / std::pow((double) (i + 1), s);
        cdf[(size_t) i] = sum;
    }
    for (double & v : cdf) v /= sum;
    cdf.back() = 1.0;
    return cdf;
}

static std::vector<int32_t> sample_top_k_unique(std::mt19937_64 & rng,
                                                const std::vector<double> & cdf,
                                                int32_t k,
                                                int32_t n_expert,
                                                int32_t rank_offset = 0) {
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const int32_t n = (int32_t) cdf.size();
    std::vector<int32_t> out;
    out.reserve((size_t) k);
    int32_t tries = 0;
    while ((int32_t) out.size() < k && tries < k * 32) {
        ++tries;
        const double u = u01(rng);
        const auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
        int32_t e = (int32_t) std::min<ptrdiff_t>(it - cdf.begin(), n - 1);
        e = (e + rank_offset) % n_expert;
        if (std::find(out.begin(), out.end(), e) == out.end()) {
            out.push_back(e);
        }
    }
    for (int32_t e = 0; (int32_t) out.size() < k && e < n_expert; ++e) {
        if (std::find(out.begin(), out.end(), e) == out.end()) out.push_back(e);
    }
    return out;
}

// ── 1. Validation, bounds, hysteresis, warmup, cooldown, min_floor ──────────
static void test_validation_and_guards() {
    SECTION("R1: validation, warmup, hysteresis, cooldown, min_floor");
    chunk_pager::config c;
    c.n_layers            = 4;
    c.slots_per_layer     = 96;
    c.slots_per_chunk     = 16;
    c.base_chunks         = 1;
    c.max_resident_chunks = 16; // 4 chunks/layer avg
    chunk_pager p(c);

    // Invalid rebalance configs rejected
    {
        chunk_pager::rebalance_config bad;
        bad.ema_alpha = 0.0;
        CHECK_THROWS(p.set_rebalance_config(bad));
        bad.ema_alpha = 1.5;
        CHECK_THROWS(p.set_rebalance_config(bad));
        bad.ema_alpha = std::numeric_limits<double>::quiet_NaN();
        CHECK_THROWS(p.set_rebalance_config(bad));
    }
    {
        chunk_pager::rebalance_config bad;
        bad.hysteresis_ratio = 0.99;
        CHECK_THROWS(p.set_rebalance_config(bad));
    }
    {
        chunk_pager::rebalance_config bad;
        bad.min_delta = -0.1;
        CHECK_THROWS(p.set_rebalance_config(bad));
    }
    {
        chunk_pager::rebalance_config bad;
        bad.min_miss_rate_delta = -0.01;
        CHECK_THROWS(p.set_rebalance_config(bad));
    }
    {
        chunk_pager::rebalance_config bad;
        bad.min_miss_rate_delta = 1.1;
        CHECK_THROWS(p.set_rebalance_config(bad));
    }
    {
        chunk_pager::rebalance_config bad;
        bad.warmup_steps = 0;
        CHECK_THROWS(p.set_rebalance_config(bad));
    }
    {
        chunk_pager::rebalance_config bad;
        bad.cooldown_steps = -1;
        CHECK_THROWS(p.set_rebalance_config(bad));
    }
    {
        chunk_pager::rebalance_config bad;
        bad.min_floor_chunks = 7; // > chunks_per_layer=6
        CHECK_THROWS(p.set_rebalance_config(bad));
    }
    CHECK_THROWS(p.set_layer_groups({0, 1}));
    CHECK_THROWS(p.note_layer_access(-1, 8, 2));
    CHECK_THROWS(p.note_layer_access(4, 8, 2));
    CHECK_THROWS(p.layer_miss_ema(4));
    CHECK_THROWS(p.layer_hit_rate(-1));
    CHECK_THROWS(p.note_rebalance_free(4, 1));

    // Prealloc uniform 4 chunks/layer (total 16 == budget)
    int64_t age = 1;
    for (int32_t g = 1; g < 4; ++g) {
        for (int32_t l = 0; l < 4; ++l) {
            p.apply_alloc(l, g, age++);
            p.set_live_slots(l, g, 10);
        }
    }
    CHECK(p.resident_chunks() == 16);

    // Enable online rebalance with explicit settings and evict_priority active
    p.set_evict_priority({10, 20, 80, 100});
    chunk_pager::rebalance_config rcfg;
    rcfg.enabled               = true;
    rcfg.ema_alpha             = 0.25;
    rcfg.hysteresis_ratio      = 2.0;
    rcfg.min_delta             = 0.5;
    rcfg.warmup_steps          = 5;
    rcfg.cooldown_steps        = 6;
    rcfg.global_cooldown_steps = 1;
    rcfg.min_floor_chunks      = 3; // donor must stay >= 3 chunks
    p.set_rebalance_config(rcfg);
    CHECK(p.effective_rebalance_floor() == 3);

    // Warmup guard: 4 steps < warmup_steps(5) -> NO rebalance even with huge miss skew
    for (int s = 0; s < 4; ++s) {
        p.note_layer_access(0, 8, 6);
        p.note_layer_access(1, 8, 2);
        p.note_layer_access(2, 8, 2);
        p.note_layer_access(3, 8, 0);
    }
    CHECK(!p.has_rebalance_candidate(age + 10));
    CHECK(p.next(age + 10).none());

    // Step 5 completes warmup: L0 has miss_ema=6.0, L3 has miss_ema=0.0 -> L3 donates to L0!
    p.note_layer_access(0, 8, 6);
    p.note_layer_access(1, 8, 2);
    p.note_layer_access(2, 8, 2);
    p.note_layer_access(3, 8, 0);
    CHECK(std::abs(p.layer_miss_ema(0) - 6.0) < 1e-6);
    CHECK(std::abs(p.layer_hit_rate(0) - 0.25) < 1e-6);
    CHECK(std::abs(p.layer_hit_rate(3) - 1.0) < 1e-6);

    const int64_t t1 = age + 10;
    CHECK(p.has_rebalance_candidate(t1));
    const auto a_free = p.next(t1);
    const auto a_free_repeat = p.next(t1); // idempotent!
    CHECK(a_free.k == chunk_pager::kind::free);
    CHECK(a_free.why == chunk_pager::reason::rebalance_free);
    CHECK(a_free.layer == 3);
    CHECK(a_free_repeat.k == a_free.k && a_free_repeat.layer == a_free.layer && a_free_repeat.chunk == a_free.chunk);

    p.apply_free(a_free.layer, a_free.chunk, t1, a_free.why);
    CHECK(p.rebalance_pending());
    CHECK(p.resident_chunks() == 15);
    CHECK(p.has_rebalance_candidate(t1));

    const auto a_alloc = p.next(t1);
    CHECK(a_alloc.k == chunk_pager::kind::alloc);
    CHECK(a_alloc.why == chunk_pager::reason::rebalance_alloc);
    CHECK(a_alloc.layer == 0);
    CHECK(a_alloc.chunk == 4);
    p.apply_alloc(a_alloc.layer, a_alloc.chunk, t1);
    CHECK(!p.rebalance_pending());
    CHECK(p.resident_chunks() == 16);
    CHECK(p.resident_chunks_in_layer(0) == 5);
    CHECK(p.resident_chunks_in_layer(3) == 3);
    CHECK(p.counters().rebalance_moves == 1);

    // Same tick: no second rebalance move
    CHECK(p.next(t1).none());

    // Cooldown guard: advance 5 steps (< cooldown=6) -> L0 & L3 still in cooldown
    for (int s = 0; s < 5; ++s) {
        p.note_layer_access(0, 8, 6);
        p.note_layer_access(1, 8, 2);
        p.note_layer_access(2, 8, 2);
        p.note_layer_access(3, 8, 0);
    }
    // L1 vs L2 have identical miss_ema=2.0 -> fails hysteresis; L0 & L3 in cooldown -> none!
    CHECK(p.next(t1 + 1).none());

    // Step 6 expires cooldown for L0 & L3, BUT L3 is now at min_floor_chunks=3 (cannot donate!),
    // while L1/L2 have miss_ema=2.0 -> 2.0 * 2.0 + 0.5 = 4.5 <= 6.0 -> L1 donates to L0!
    p.note_layer_access(0, 8, 6);
    p.note_layer_access(1, 8, 2);
    p.note_layer_access(2, 8, 2);
    p.note_layer_access(3, 8, 0);
    const auto a_free2 = p.next(t1 + 2);
    CHECK(a_free2.k == chunk_pager::kind::free);
    CHECK(a_free2.why == chunk_pager::reason::rebalance_free);
    CHECK(a_free2.layer != 3); // L3 protected by min_floor_chunks=3!
    CHECK(a_free2.layer == 1); // deterministic tie-break: L1 < L2
    p.apply_free(a_free2.layer, a_free2.chunk, t1 + 2, a_free2.why);
    const auto a_alloc2 = p.next(t1 + 2);
    CHECK(a_alloc2.k == chunk_pager::kind::alloc);
    CHECK(a_alloc2.why == chunk_pager::reason::rebalance_alloc);
    CHECK(a_alloc2.layer == 0);
    p.apply_alloc(a_alloc2.layer, a_alloc2.chunk, t1 + 2);
    CHECK(p.resident_chunks_in_layer(0) == 6); // full
    CHECK(p.resident_chunks_in_layer(3) == 3); // min_floor_chunks respected!
    CHECK(p.counters().rebalance_moves == 2);

    // Pressure shrink (over_budget) does NOT arm rebalance_pending
    p.set_budget(15);
    const auto sh = p.next(t1 + 3);
    CHECK(sh.k == chunk_pager::kind::free);
    CHECK(sh.why == chunk_pager::reason::none);
    p.apply_free(sh.layer, sh.chunk, t1 + 3);
    CHECK(!p.rebalance_pending());
}

// ── 2. Strict chunk_pool_groups quant-group isolation ────────────────────────
static void test_quant_group_isolation() {
    SECTION("R2: strict chunk_pool_groups quant-group isolation");
    chunk_pager::config c;
    c.n_layers            = 6;
    c.slots_per_layer     = 96;
    c.slots_per_chunk     = 16;
    c.base_chunks         = 1;
    c.max_resident_chunks = 24; // 4 chunks/layer
    chunk_pager p(c);

    // Group 0: L0, L1, L2; Group 1: L3, L4, L5
    p.set_layer_groups({0, 0, 0, 1, 1, 1});
    int64_t age = 1;
    for (int32_t g = 1; g < 4; ++g) {
        for (int32_t l = 0; l < 6; ++l) {
            p.apply_alloc(l, g, age++);
            p.set_live_slots(l, g, 8);
        }
    }

    chunk_pager::rebalance_config rcfg;
    rcfg.enabled               = true;
    rcfg.ema_alpha             = 0.25;
    rcfg.hysteresis_ratio      = 2.0;
    rcfg.min_delta             = 0.5;
    rcfg.warmup_steps          = 4;
    rcfg.cooldown_steps        = 4;
    rcfg.global_cooldown_steps = 1;
    rcfg.min_floor_chunks      = 2;
    p.set_rebalance_config(rcfg);

    // Group 0: ALL layers high miss (6.0); Group 1: ALL layers zero miss (0.0).
    // Even though L0 (miss=6) vs L3 (miss=0) has huge gap, they are in DIFFERENT quant groups!
    for (int s = 0; s < 10; ++s) {
        for (int32_t l = 0; l < 3; ++l) p.note_layer_access(l, 8, 6);
        for (int32_t l = 3; l < 6; ++l) p.note_layer_access(l, 8, 0);
    }
    CHECK(!p.has_rebalance_candidate(age + 10));
    CHECK(p.next(age + 10).none());

    // Now make L2 (group 0) cold (miss=0) and L3 (group 1) hot (miss=6):
    // Group 0 must migrate ONLY L2 -> L0/L1, and Group 1 must migrate ONLY L4/L5 -> L3!
    for (int s = 0; s < 30; ++s) {
        p.note_layer_access(0, 8, 6);
        p.note_layer_access(1, 8, 4);
        p.note_layer_access(2, 8, 0);
        p.note_layer_access(3, 8, 6);
        p.note_layer_access(4, 8, 0);
        p.note_layer_access(5, 8, 0);

        const int64_t t = age + 20 + s;
        for (int op = 0; op < 4; ++op) {
            const auto a = p.next(t);
            if (a.none()) break;
            if (a.k == chunk_pager::kind::free) {
                p.apply_free(a.layer, a.chunk, t, a.why);
            } else {
                p.apply_alloc(a.layer, a.chunk, t);
            }
        }
        // Per-group total chunk count MUST remain strictly 12 in group 0 and 12 in group 1!
        const int32_t g0 = p.resident_chunks_in_layer(0) + p.resident_chunks_in_layer(1) + p.resident_chunks_in_layer(2);
        const int32_t g1 = p.resident_chunks_in_layer(3) + p.resident_chunks_in_layer(4) + p.resident_chunks_in_layer(5);
        CHECK(g0 == 12);
        CHECK(g1 == 12);
    }
    CHECK(p.resident_chunks_in_layer(0) > 4);
    CHECK(p.resident_chunks_in_layer(2) == 2); // floor respected
    CHECK(p.resident_chunks_in_layer(3) > 4);
    CHECK(p.counters().rebalance_moves >= 2);
}

// ── 3. Skewed 40-layer synthetic Zipf routing trace (-20%+ misses vs uniform) ─
struct sim_result {
    uint64_t total_misses     = 0;
    uint64_t steady_misses    = 0; // misses after step 60
    uint64_t total_accesses   = 0;
    uint64_t rebalance_moves  = 0;
    uint64_t late_moves       = 0; // moves in final 60 steps (thrash check)
    std::vector<int32_t> final_chunks;
    std::vector<std::pair<int32_t, int32_t>> action_log;
};

static sim_result run_skewed_40layer_sim(bool enable_rebalance,
                                         int32_t n_steps,
                                         bool domain_shift,
                                         uint64_t seed) {
    constexpr int32_t N_LAYERS    = 40;
    constexpr int32_t N_EXPERT    = 256;
    constexpr int32_t TOP_K       = 8;
    constexpr int32_t K_CHUNKS    = 8;  // virtual ceiling = 192 slots
    constexpr int32_t CHUNK_SLOTS = 24;
    constexpr int32_t INIT_CHUNKS = 4;  // physical avg W = 96 slots (4 chunks/layer)
    constexpr int32_t BUDGET      = N_LAYERS * INIT_CHUNKS; // 160 chunks total

    chunk_pager::config c;
    c.n_layers            = N_LAYERS;
    c.slots_per_layer     = K_CHUNKS * CHUNK_SLOTS;
    c.slots_per_chunk     = CHUNK_SLOTS;
    c.base_chunks         = 2; // 48-slot base
    c.max_resident_chunks = BUDGET;
    chunk_pager pager(c);

    // Uniform initial prealloc (4 chunks = 96 slots per layer), with static evict_priority set
    // to prove online rebalance unfreezes evict_priority cleanly while uniform stays frozen.
    std::vector<int32_t> uniform_prio((size_t) N_LAYERS, 100);
    pager.set_evict_priority(uniform_prio);

    int64_t age = 1;
    std::vector<sim_layer_cache> caches((size_t) N_LAYERS);
    for (int32_t l = 0; l < N_LAYERS; ++l) {
        caches[(size_t) l].init(K_CHUNKS, CHUNK_SLOTS, N_EXPERT, INIT_CHUNKS);
    }
    for (int32_t g = c.base_chunks; g < INIT_CHUNKS; ++g) {
        for (int32_t l = 0; l < N_LAYERS; ++l) {
            pager.apply_alloc(l, g, age++);
            pager.set_live_slots(l, g, CHUNK_SLOTS);
        }
    }

    chunk_pager::rebalance_config rcfg;
    rcfg.enabled               = enable_rebalance;
    rcfg.ema_alpha             = 0.05;
    rcfg.hysteresis_ratio      = 2.0;
    rcfg.min_delta             = 0.25;
    rcfg.warmup_steps          = 16;
    rcfg.cooldown_steps        = 24;
    rcfg.global_cooldown_steps = 2;
    rcfg.min_floor_chunks      = 2;
    pager.set_rebalance_config(rcfg);

    // Build skewed 40-layer routing profiles modeling heterogeneous MoE layer working sets:
    //   High-entropy layers (12 layers: L0..L5, L12..L14, L17..L18, L39): dispersed Zipf s=0.35
    //     over 168 active experts (starved at W=96, nearly covered at W=168..192!)
    //   Medium layers (12 layers): Zipf s=0.95 over 112 active experts
    //   Concentrated cold layers (16 layers: L20..L35): concentrated Zipf s=1.50 over 48 experts
    //     (already saturated at 2 chunks = 48 slots!)
    std::vector<std::vector<double>> cdf_phase1((size_t) N_LAYERS);
    std::vector<std::vector<double>> cdf_phase2((size_t) N_LAYERS);
    auto is_hot_p1 = [](int32_t l) {
        return (l >= 0 && l <= 5) || (l >= 12 && l <= 14) || l == 17 || l == 18 || l == 39;
    };
    auto is_cold_p1 = [](int32_t l) {
        return l >= 20 && l <= 35;
    };
    for (int32_t l = 0; l < N_LAYERS; ++l) {
        const int32_t ws1 = is_hot_p1(l) ? 168 : (is_cold_p1(l) ? 48 : 112);
        const double  s1  = is_hot_p1(l) ? 0.35 : (is_cold_p1(l) ? 1.50 : 0.95);
        const int32_t ws2 = is_cold_p1(l) ? 168 : (is_hot_p1(l) ? 48 : 112);
        const double  s2  = is_cold_p1(l) ? 0.35 : (is_hot_p1(l) ? 1.50 : 0.95);
        cdf_phase1[(size_t) l] = make_zipf_cdf(ws1, s1);
        cdf_phase2[(size_t) l] = make_zipf_cdf(ws2, s2);
    }

    std::mt19937_64 rng(seed);
    sim_result res;
    const int32_t shift_step = n_steps / 2;

    for (int32_t step = 0; step < n_steps; ++step) {
        const bool in_p2 = domain_shift && step >= shift_step;
        const auto & cdfs = in_p2 ? cdf_phase2 : cdf_phase1;
        const int32_t rank_off = in_p2 ? 64 : 0;

        for (int32_t l = 0; l < N_LAYERS; ++l) {
            const auto experts = sample_top_k_unique(rng, cdfs[(size_t) l], TOP_K, N_EXPERT, rank_off);
            const int32_t miss = caches[(size_t) l].step(experts, pager, l, age);
            pager.note_layer_access(l, TOP_K, miss);
            res.total_accesses += TOP_K;
            res.total_misses   += (uint64_t) miss;
            if (step >= 60) res.steady_misses += (uint64_t) miss;
        }

        // Decode boundary tick (only when candidate exists, mirroring chunk_paging_needs_tick!)
        if (pager.has_rebalance_candidate(age + 1)) {
            ++age;
            for (int32_t l = 0; l < N_LAYERS; ++l) {
                for (int32_t g = 0; g < K_CHUNKS; ++g) {
                    if (pager.resident(l, g)) {
                        pager.set_live_slots(l, g, caches[(size_t) l].live_in_chunk(g));
                    }
                }
            }
            const uint64_t moves_before = pager.counters().rebalance_moves;
            for (int op = 0; op < 4; ++op) {
                const auto a = pager.next(age);
                if (a.none()) break;
                res.action_log.push_back({(int32_t) a.k, a.layer * 16 + a.chunk});
                if (a.k == chunk_pager::kind::free) {
                    caches[(size_t) a.layer].on_free(a.chunk);
                    pager.apply_free(a.layer, a.chunk, age, a.why);
                } else {
                    caches[(size_t) a.layer].on_alloc(a.chunk);
                    pager.apply_alloc(a.layer, a.chunk, age);
                }
            }
            const uint64_t delta_moves = pager.counters().rebalance_moves - moves_before;
            if (step >= n_steps - 60) {
                res.late_moves += delta_moves;
            }
        }
        // Strict budget & floor invariants after every single decode step
        CHECK(pager.resident_chunks() == BUDGET);
        for (int32_t l = 0; l < N_LAYERS; ++l) {
            CHECK(pager.resident_chunks_in_layer(l) >= 2);
            CHECK(pager.resident_chunks_in_layer(l) <= K_CHUNKS);
        }
    }

    res.rebalance_moves = pager.counters().rebalance_moves;
    res.final_chunks.resize((size_t) N_LAYERS);
    for (int32_t l = 0; l < N_LAYERS; ++l) {
        res.final_chunks[(size_t) l] = pager.resident_chunks_in_layer(l);
    }
    return res;
}

static void test_skewed_zipf_40_layers() {
    SECTION("R3: 40-layer skewed Zipf trace (>=20% miss reduction, zero thrash)");
    const auto base = run_skewed_40layer_sim(/*enable_rebalance=*/false, 360, /*domain_shift=*/false, 0xC0FFEE40ULL);
    const auto reba = run_skewed_40layer_sim(/*enable_rebalance=*/true,  360, /*domain_shift=*/false, 0xC0FFEE40ULL);

    const double total_red  = 100.0 * (double) (base.total_misses - reba.total_misses) / (double) base.total_misses;
    const double steady_red = 100.0 * (double) (base.steady_misses - reba.steady_misses) / (double) base.steady_misses;
    std::fprintf(stderr,
        "  skewed-40L: uniform_misses=%llu rebal_misses=%llu (total -%.1f%%, steady -%.1f%%) "
        "moves=%llu late_moves=%llu\n",
        (unsigned long long) base.total_misses,
        (unsigned long long) reba.total_misses,
        total_red, steady_red,
        (unsigned long long) reba.rebalance_moves,
        (unsigned long long) reba.late_moves);

    CHECK(base.rebalance_moves == 0);
    CHECK(reba.rebalance_moves >= 16);
    CHECK(total_red >= 20.0);
    CHECK(steady_red >= 24.0);
    // Converged with near-zero thrashing in final 60 steps (<= 0.07 moves/step across 40 layers).
    CHECK(reba.late_moves <= 4);

    // Hot layers (L0..L5, L39) should gain chunks; cold layers (L20..L35) should donate down to floor.
    int32_t hot_sum = 0, cold_sum = 0;
    for (int32_t l = 0; l <= 5; ++l) hot_sum += reba.final_chunks[(size_t) l];
    hot_sum += reba.final_chunks[39];
    for (int32_t l = 20; l <= 35; ++l) cold_sum += reba.final_chunks[(size_t) l];
    std::fprintf(stderr, "  final avg chunks: hot_7=%.2f cold_16=%.2f\n",
                 hot_sum / 7.0, cold_sum / 16.0);
    CHECK(hot_sum / 7.0 >= 6.0);
    CHECK(cold_sum / 16.0 <= 2.5);

    // Determinism check: identical re-run gives byte-identical results & action log
    const auto reba2 = run_skewed_40layer_sim(/*enable_rebalance=*/true, 360, /*domain_shift=*/false, 0xC0FFEE40ULL);
    CHECK(reba2.total_misses == reba.total_misses);
    CHECK(reba2.rebalance_moves == reba.rebalance_moves);
    CHECK(reba2.final_chunks == reba.final_chunks);
    CHECK(reba2.action_log == reba.action_log);
}

static void test_domain_shift_smooth_migration() {
    SECTION("R4: domain-shift 40-layer trace (smooth re-adaptation, zero ping-pong)");
    const auto base  = run_skewed_40layer_sim(/*enable_rebalance=*/false, 400, /*domain_shift=*/true, 0x51F72026ULL);
    const auto reba  = run_skewed_40layer_sim(/*enable_rebalance=*/true,  400, /*domain_shift=*/true, 0x51F72026ULL);

    const double total_red = 100.0 * (double) (base.total_misses - reba.total_misses) / (double) base.total_misses;
    int32_t p2_hot_sum = 0, p2_cold_sum = 0;
    for (int32_t l = 20; l <= 35; ++l) p2_hot_sum += reba.final_chunks[(size_t) l];
    for (int32_t l = 0; l <= 5; ++l) p2_cold_sum += reba.final_chunks[(size_t) l];
    p2_cold_sum += reba.final_chunks[39];

    std::fprintf(stderr,
        "  domain-shift: uniform_misses=%llu rebal_misses=%llu (total -%.1f%%) "
        "moves=%llu late_moves=%llu p2_hot_avg=%.2f p2_cold_avg=%.2f\n",
        (unsigned long long) base.total_misses,
        (unsigned long long) reba.total_misses,
        total_red,
        (unsigned long long) reba.rebalance_moves,
        (unsigned long long) reba.late_moves,
        p2_hot_sum / 16.0, p2_cold_sum / 7.0);

    CHECK(total_red >= 18.0);
    // After domain shift, Phase-2 hot layers (L20..L35) overtake Phase-2 cold layers (L0..L5, L39)
    CHECK(p2_hot_sum / 16.0 > 4.5);
    CHECK(p2_cold_sum / 7.0 < 3.0);
    // Settled cleanly with zero ping-pong thrashing in final 60 steps!
    CHECK(reba.late_moves <= 3);
}

// ── 5. Empirical 40-layer Qwen4 LRU miss-curve simulation (W=96 & W=144) ────
static void test_qwen4_miss_curve_convergence() {
    SECTION("R5: 40-layer Qwen4 empirical miss-curve convergence (W=96)");
    // Empirical per-layer LRU miss rates at W={64, 96, 128, 144, 160, 192} (40 MoE layers).
    // Piecewise-linear interpolation between measured widths tests online rebalancing
    // directly against real Qwen4 layer heterogeneity (L0/L2/L14/L18/L39 hot vs L19/L20/L24 cold).
    static constexpr double kMissW[40][6] = {
        {0.3719, 0.2072, 0.1099, 0.0781, 0.0541, 0.0206}, // L00
        {0.2119, 0.1130, 0.0630, 0.0456, 0.0316, 0.0125}, // L01
        {0.2406, 0.1366, 0.0772, 0.0565, 0.0396, 0.0162}, // L02
        {0.1420, 0.0669, 0.0317, 0.0215, 0.0146, 0.0058}, // L03
        {0.2093, 0.1047, 0.0545, 0.0379, 0.0249, 0.0091}, // L04
        {0.1536, 0.0827, 0.0445, 0.0316, 0.0220, 0.0092}, // L05
        {0.0840, 0.0428, 0.0220, 0.0158, 0.0111, 0.0048}, // L06
        {0.1135, 0.0570, 0.0295, 0.0208, 0.0142, 0.0062}, // L07
        {0.1419, 0.0727, 0.0383, 0.0272, 0.0189, 0.0082}, // L08
        {0.1433, 0.0790, 0.0431, 0.0302, 0.0204, 0.0073}, // L09
        {0.0816, 0.0430, 0.0228, 0.0164, 0.0115, 0.0051}, // L10
        {0.1179, 0.0636, 0.0344, 0.0245, 0.0167, 0.0067}, // L11
        {0.1460, 0.0785, 0.0412, 0.0285, 0.0187, 0.0074}, // L12
        {0.1711, 0.0965, 0.0542, 0.0387, 0.0262, 0.0099}, // L13
        {0.3089, 0.1752, 0.0977, 0.0717, 0.0514, 0.0218}, // L14
        {0.0787, 0.0404, 0.0213, 0.0155, 0.0108, 0.0050}, // L15
        {0.0880, 0.0446, 0.0229, 0.0161, 0.0112, 0.0048}, // L16
        {0.1140, 0.0629, 0.0328, 0.0227, 0.0152, 0.0056}, // L17
        {0.2601, 0.1429, 0.0783, 0.0566, 0.0393, 0.0145}, // L18
        {0.0429, 0.0222, 0.0123, 0.0090, 0.0066, 0.0036}, // L19
        {0.0471, 0.0252, 0.0144, 0.0107, 0.0077, 0.0040}, // L20
        {0.1033, 0.0546, 0.0278, 0.0193, 0.0130, 0.0053}, // L21
        {0.1681, 0.0958, 0.0542, 0.0396, 0.0276, 0.0103}, // L22
        {0.1429, 0.0790, 0.0415, 0.0288, 0.0195, 0.0075}, // L23
        {0.0435, 0.0223, 0.0116, 0.0085, 0.0061, 0.0032}, // L24
        {0.0959, 0.0515, 0.0277, 0.0197, 0.0138, 0.0057}, // L25
        {0.1776, 0.0931, 0.0491, 0.0351, 0.0239, 0.0088}, // L26
        {0.0928, 0.0501, 0.0271, 0.0195, 0.0139, 0.0062}, // L27
        {0.1015, 0.0510, 0.0251, 0.0169, 0.0109, 0.0042}, // L28
        {0.1220, 0.0638, 0.0346, 0.0243, 0.0162, 0.0055}, // L29
        {0.1143, 0.0601, 0.0329, 0.0235, 0.0157, 0.0059}, // L30
        {0.0861, 0.0466, 0.0254, 0.0184, 0.0130, 0.0058}, // L31
        {0.0992, 0.0518, 0.0275, 0.0193, 0.0131, 0.0053}, // L32
        {0.1214, 0.0655, 0.0358, 0.0254, 0.0172, 0.0069}, // L33
        {0.1238, 0.0653, 0.0349, 0.0244, 0.0169, 0.0066}, // L34
        {0.1515, 0.0797, 0.0432, 0.0311, 0.0209, 0.0071}, // L35
        {0.1266, 0.0706, 0.0385, 0.0271, 0.0179, 0.0057}, // L36
        {0.1201, 0.0623, 0.0328, 0.0224, 0.0143, 0.0042}, // L37
        {0.1669, 0.0897, 0.0485, 0.0340, 0.0223, 0.0069}, // L38
        {0.2312, 0.1285, 0.0709, 0.0520, 0.0362, 0.0140}, // L39
    };
    static constexpr double kWidths[6] = {64.0, 96.0, 128.0, 144.0, 160.0, 192.0};
    auto miss_prob = [&](int32_t l, int32_t slots) -> double {
        const double w = (double) slots;
        if (w <= kWidths[0]) {
            const double slope = (kMissW[l][1] - kMissW[l][0]) / (kWidths[1] - kWidths[0]);
            return std::clamp(kMissW[l][0] + slope * (w - kWidths[0]), 0.0, 0.95);
        }
        for (int i = 0; i < 5; ++i) {
            if (w <= kWidths[i + 1]) {
                const double t = (w - kWidths[i]) / (kWidths[i + 1] - kWidths[i]);
                return kMissW[l][i] * (1.0 - t) + kMissW[l][i + 1] * t;
            }
        }
        return kMissW[l][5];
    };

    chunk_pager::config c;
    c.n_layers            = 40;
    c.slots_per_layer     = 192; // K=8 x 24 slots
    c.slots_per_chunk     = 24;
    c.base_chunks         = 2;   // 48-slot floor
    c.max_resident_chunks = 160; // 4 chunks/layer avg = W=96
    chunk_pager pager(c);
    int64_t age = 1;
    for (int32_t g = 2; g < 4; ++g) {
        for (int32_t l = 0; l < 40; ++l) {
            pager.apply_alloc(l, g, age++);
            pager.set_live_slots(l, g, 24);
        }
    }
    chunk_pager::rebalance_config rcfg;
    rcfg.enabled = true; // default production parameters!
    pager.set_rebalance_config(rcfg);

    std::mt19937_64 rng(0x94E42026ULL);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    double unif_expected = 0.0;
    for (int32_t l = 0; l < 40; ++l) unif_expected += miss_prob(l, 96);
    unif_expected /= 40.0;

    uint64_t late_moves = 0;
    for (int step = 0; step < 300; ++step) {
        for (int32_t l = 0; l < 40; ++l) {
            const int32_t w = pager.resident_chunks_in_layer(l) * 24;
            const double p = miss_prob(l, w);
            int32_t misses = 0;
            for (int k = 0; k < 8; ++k) if (u01(rng) < p) ++misses;
            pager.note_layer_access(l, 8, misses);
        }
        if (pager.has_rebalance_candidate(age + 1)) {
            ++age;
            const uint64_t mb = pager.counters().rebalance_moves;
            for (int op = 0; op < 4; ++op) {
                const auto a = pager.next(age);
                if (a.none()) break;
                if (a.k == chunk_pager::kind::free) pager.apply_free(a.layer, a.chunk, age, a.why);
                else pager.apply_alloc(a.layer, a.chunk, age);
            }
            if (step >= 240) late_moves += pager.counters().rebalance_moves - mb;
        }
        CHECK(pager.resident_chunks() == 160);
    }
    double final_expected = 0.0;
    for (int32_t l = 0; l < 40; ++l) {
        final_expected += miss_prob(l, pager.resident_chunks_in_layer(l) * 24);
    }
    final_expected /= 40.0;
    const double red_pct = 100.0 * (unif_expected - final_expected) / unif_expected;
    std::fprintf(stderr,
        "  qwen4-W96: uniform_miss=%.3f%% -> online_asym=%.3f%% (rel -%.1f%%) "
        "moves=%llu late_moves=%llu L0=%d L14=%d L18=%d L39=%d L19=%d L24=%d\n",
        unif_expected * 100.0, final_expected * 100.0, red_pct,
        (unsigned long long) pager.counters().rebalance_moves,
        (unsigned long long) late_moves,
        pager.resident_chunks_in_layer(0) * 24,
        pager.resident_chunks_in_layer(14) * 24,
        pager.resident_chunks_in_layer(18) * 24,
        pager.resident_chunks_in_layer(39) * 24,
        pager.resident_chunks_in_layer(19) * 24,
        pager.resident_chunks_in_layer(24) * 24);
    // Exact DP optimum at W=96 is -10.0%; online rebalancing should capture >= 6% with zero thrash!
    CHECK(red_pct >= 6.0);
    CHECK(pager.resident_chunks_in_layer(0) >= 5);
    CHECK(pager.resident_chunks_in_layer(14) >= 5);
    CHECK(pager.resident_chunks_in_layer(19) <= 3);
    CHECK(pager.resident_chunks_in_layer(24) <= 3);
    CHECK(pager.counters().rebalance_moves <= 55);
    CHECK(late_moves <= 6);
}

// ── 6. Coarse K=4 3-chunk floor (no 180->120 musical-chairs ring) ───────────
static void test_coarse_k4_three_chunk_floor_and_pressure_relax() {
    SECTION("R6: coarse K=4 preserves 3-chunk floor at budget>=3*N, relaxes under pressure");
    constexpr int32_t N_LAYERS    = 40;
    constexpr int32_t K_CHUNKS    = 4;
    constexpr int32_t CHUNK_SLOTS = 60;
    constexpr int32_t BUDGET      = 128; // 32 layers @ 3 chunks (180) + 8 layers @ 4 chunks (240)

    chunk_pager::config c;
    c.n_layers            = N_LAYERS;
    c.slots_per_layer     = K_CHUNKS * CHUNK_SLOTS;
    c.slots_per_chunk     = CHUNK_SLOTS;
    c.base_chunks         = 1;
    c.max_resident_chunks = BUDGET;
    chunk_pager pager(c);

    // Provision 3 chunks/layer (120) + 8 bonus 4th chunks on L0..L7 (total 128).
    int64_t age = 1;
    for (int32_t g = 1; g < 3; ++g) {
        for (int32_t l = 0; l < N_LAYERS; ++l) {
            pager.apply_alloc(l, g, age++);
            pager.set_live_slots(l, g, CHUNK_SLOTS);
        }
    }
    for (int32_t l = 0; l < 8; ++l) {
        pager.apply_alloc(l, 3, age++);
        pager.set_live_slots(l, 3, CHUNK_SLOTS);
    }
    CHECK(pager.resident_chunks() == BUDGET);

    chunk_pager::rebalance_config rcfg;
    rcfg.enabled               = true;
    rcfg.min_floor_chunks      = 0; // auto floor
    rcfg.warmup_steps          = 8;
    rcfg.cooldown_steps        = 12;
    rcfg.global_cooldown_steps = 1;
    pager.set_rebalance_config(rcfg);

    // At resident=128 >= 3*40=120 on K=4, auto floor MUST be 3 chunks (never strip 3->2).
    CHECK(pager.effective_rebalance_floor() == 3);

    // Case A: L13 (3 chunks) has high misses, L0..L7 (4 chunks) are ALSO busy (miss=2.0),
    // while L20..L39 (3 chunks) have 0 misses. Rebalance MUST NOT strip any 3-chunk layer to 2!
    for (int step = 0; step < 12; ++step) {
        for (int32_t l = 0; l < N_LAYERS; ++l) {
            int32_t m = 0;
            if (l < 8) m = 2;
            else if (l == 13) m = 2;
            pager.note_layer_access(l, 24, m);
        }
    }
    CHECK(!pager.has_rebalance_candidate(age + 10));
    CHECK(pager.next(age + 10).none());

    // Case B: If a 4-chunk layer (L7) cools down to 0 misses while L13 (3 chunks) misses 3/step,
    // L7 CAN still donate its 4th chunk (4->3) to L13 (3->4), keeping all layers >= 3 chunks!
    for (int step = 0; step < 40; ++step) {
        for (int32_t l = 0; l < N_LAYERS; ++l) {
            int32_t m = 0;
            if (l < 7) m = 2;
            else if (l == 7) m = 0;
            else if (l == 13) m = 3;
            pager.note_layer_access(l, 24, m);
        }
    }
    ++age;
    CHECK(pager.has_rebalance_candidate(age));
    const auto a_free = pager.next(age);
    CHECK(a_free.k == chunk_pager::kind::free && a_free.why == chunk_pager::reason::rebalance_free);
    CHECK(a_free.layer == 7 && a_free.chunk >= 1 && a_free.chunk < K_CHUNKS);
    pager.apply_free(a_free.layer, a_free.chunk, age, a_free.why);
    const auto a_alloc = pager.next(age);
    CHECK(a_alloc.k == chunk_pager::kind::alloc && a_alloc.why == chunk_pager::reason::rebalance_alloc);
    CHECK(a_alloc.layer == 13 && a_alloc.chunk == 3);
    pager.apply_alloc(a_alloc.layer, a_alloc.chunk, age);
    CHECK(pager.resident_chunks_in_layer(7) == 3);
    CHECK(pager.resident_chunks_in_layer(13) == 4);
    for (int32_t l = 0; l < N_LAYERS; ++l) {
        CHECK(pager.resident_chunks_in_layer(l) >= 3);
    }

    // Case C: If memory pressure shrinks resident_total_ below 3*40=120 (e.g. 110 chunks),
    // auto floor automatically relaxes back to 2 chunks so 2..3-chunk rebalancing still works.
    pager.set_budget(110);
    ++age;
    while (pager.resident_chunks() > 110) {
        const auto a = pager.next(age);
        CHECK(a.k == chunk_pager::kind::free);
        pager.apply_free(a.layer, a.chunk, age, a.why);
    }
    CHECK(pager.resident_chunks() == 110);
    CHECK(pager.effective_rebalance_floor() == 2);
}

// ── 7. Stage-2 0-miss access reporting decays miss_ema cleanly ──────────────
static void test_stage2_zero_miss_access_decay() {
    SECTION("R7: reporting 0-miss Stage-2 steps decays miss_ema (prevents false rebalance)");
    chunk_pager::config c;
    c.n_layers            = 4;
    c.slots_per_layer     = 96;
    c.slots_per_chunk     = 16;
    c.base_chunks         = 1;
    c.max_resident_chunks = 12; // 3 chunks/layer
    chunk_pager pager(c);

    int64_t age = 1;
    for (int32_t g = 1; g < 3; ++g) {
        for (int32_t l = 0; l < 4; ++l) {
            pager.apply_alloc(l, g, age++);
            pager.set_live_slots(l, g, 16);
        }
    }
    chunk_pager::rebalance_config rcfg;
    rcfg.enabled               = true;
    rcfg.ema_alpha             = 0.1;
    rcfg.warmup_steps          = 8;
    rcfg.min_floor_chunks      = 2;
    pager.set_rebalance_config(rcfg);

    // Initial cold ramp: L0 misses 3/step for 10 steps, then enters Stage-2 DSP hits
    // where 19/20 steps have 0 misses and 1/20 misses once.
    for (int s = 0; s < 10; ++s) {
        pager.note_layer_access(0, 24, 3);
        for (int32_t l = 1; l < 4; ++l) pager.note_layer_access(l, 24, 0);
    }
    CHECK(pager.layer_miss_ema(0) > 2.0);

    // Reporting 0-miss Stage-2 hits drives miss_ema below rebalance threshold (no bogus steals).
    for (int s = 0; s < 60; ++s) {
        pager.note_layer_access(0, 24, (s % 20 == 19) ? 1 : 0);
        for (int32_t l = 1; l < 4; ++l) pager.note_layer_access(l, 24, 0);
    }
    CHECK(pager.layer_miss_ema(0) < 0.25);
    CHECK(!pager.has_rebalance_candidate(age + 10));
}

int main() {
    test_validation_and_guards();
    test_quant_group_isolation();
    test_skewed_zipf_40_layers();
    test_domain_shift_smooth_migration();
    test_qwen4_miss_curve_convergence();
    test_coarse_k4_three_chunk_floor_and_pressure_relax();
    test_stage2_zero_miss_access_decay();

    std::fprintf(stderr, "CHUNK-PAGER-REBALANCE %s (%d failure(s))\n",
                 g_failures == 0 ? "PASS" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 1;
}
