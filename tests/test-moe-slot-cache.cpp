// S0.1 host test: A/B shared per-slot cache facade + mock adapters (no HTP, no llama runtime).
//
// Covers the task-20 contract (S0-RUNTIME-API.md §4/§5/§6):
//   1. config validation and initial state (bitmap / capacity / generation);
//   2. non-contiguous acquire (holes), attach/detach, release, capacity bitmap;
//   3. refs/io_refs come ONLY from slot_table (derived; adapter sees 0 at release);
//   4. load -> family-ready (atomic) -> READY -> evict, load_failed/abort, epoch ABA;
//   5. failure rollback: acquire/attach/grow/release are transactions (old state usable);
//   6. A-indirect mock: attach/detach bumps binding_generation, graph_generation stays 0;
//   7. B-fixedVA mock: reserve once, stable VA across release/re-acquire, no binding gen;
//   8. release_bytes(): cold-first, stops at min_working_set, returns bytes+shortfall,
//      never touches window geometry (graph_generation stays 0) — Lead decision 2026-11-17;
//   9. cold ordering (LRU) for eviction and slab release selection;
//  10. 300+ cycle soak for A and B with exact invariants (no drift / no leak);
//  11. lifecycle: shutdown releases mock backings, re-init works.
//
// Build (manual; the tests/CMakeLists target is wired by the Lead later):
//   g++ -std=c++14 -O2 -Wall -Wextra -I src -o /tmp/test-moe-slot-cache
//       src/llama-moe-slot-state.cpp src/llama-moe-slot-cache.cpp
//       tests/test-moe-slot-cache.cpp
//   /tmp/test-moe-slot-cache
#include "../src/llama-moe-slot-cache.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <vector>

using namespace llama_moe;

static int g_failures = 0;
static int g_checks = 0;
static const char * g_case = "";

#define SECTION(name) do { \
    g_case = (name); \
    std::fprintf(stderr, "[case] %s\n", g_case); \
} while (0)

#define CHECK(cond) do { \
    ++g_checks; \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d [%s] %s\n", __FILE__, __LINE__, g_case, #cond); \
        ++g_failures; \
    } \
} while (0)

// ─────────────────────────────────────────────────────────────────────────────
// mock A: indirect address table (M0–M2 shape). Physical slabs are independent
// allocations; attach/detach changes address visibility => binding_generation++.
// ─────────────────────────────────────────────────────────────────────────────

struct mock_slab {
    uint64_t id = 0;
    int32_t  first = 0;
    int32_t  count = 0;
    size_t   bytes = 0;
    int64_t  tag = 0;
    uint64_t va = 0;
};

struct mock_a {
    std::map<uint64_t, mock_slab> live;
    uint64_t next_id = 1;
    uint64_t binding_gen = 0;
    uint64_t acquire_calls = 0, acquire_fails = 0;
    uint64_t grow_calls = 0, grow_fails = 0;
    uint64_t release_calls = 0, release_fails = 0;
    uint64_t attach_calls = 0, detach_calls = 0;
    uint64_t fail_acquire = 0, fail_grow = 0, fail_release = 0, fail_attach = 0;
    uint64_t parent_missing = 0;
    bool     bad_release_refs = false;
    uint64_t last_release_refs = 0;
    uint64_t last_release_io_refs = 0;
    size_t   live_bytes = 0;
    // Test hook: called from inside adapter.release (R1 window is open) so the test
    // can verify the backing is frozen against refill/evict.
    void   (*release_probe)(void * self) = nullptr;
};

static bool a_acquire(void * self, const slab_backing_req & req, slab_handle & out) {
    mock_a * st = static_cast<mock_a *>(self);
    ++st->acquire_calls;
    if (st->fail_acquire > 0) {
        --st->fail_acquire;
        ++st->acquire_fails;
        return false;
    }
    if (req.capacity_slots <= 0 || req.bytes == 0) {
        ++st->acquire_fails;
        return false;
    }
    mock_slab s;
    s.id = st->next_id++;
    s.first = req.first_slot;
    s.count = req.capacity_slots;
    s.bytes = req.bytes;
    s.tag = req.tag;
    st->live[s.id] = s;
    st->live_bytes += req.bytes;
    out.id = s.id;
    return true;
}

static bool a_grow(void * self, slab_handle parent, const slab_backing_req & req, slab_handle & out) {
    mock_a * st = static_cast<mock_a *>(self);
    ++st->grow_calls;
    if (st->fail_grow > 0) {
        --st->fail_grow;
        ++st->grow_fails;
        return false;
    }
    if (!parent.valid() || st->live.find(parent.id) == st->live.end()) {
        ++st->parent_missing;
        ++st->grow_fails;
        return false;
    }
    return a_acquire(self, req, out);
}

static bool a_release(void * self, const slab_release_req & req) {
    mock_a * st = static_cast<mock_a *>(self);
    ++st->release_calls;
    st->last_release_refs = req.refs;
    st->last_release_io_refs = req.io_refs;
    if (req.refs != 0 || req.io_refs != 0) st->bad_release_refs = true;
    if (st->release_probe) st->release_probe(self);   // R1 window is open here
    if (st->fail_release > 0) {
        --st->fail_release;
        ++st->release_fails;
        return false;
    }
    auto it = st->live.find(req.handle.id);
    if (it == st->live.end()) {
        ++st->release_fails;
        return false;
    }
    st->live_bytes -= it->second.bytes;
    st->live.erase(it);
    return true;
}

static bool a_attach(void * self, slab_handle slab, int32_t first_slot, int32_t count) {
    mock_a * st = static_cast<mock_a *>(self);
    if (st->fail_attach > 0) {
        --st->fail_attach;
        return false;
    }
    if (!slab.valid() || st->live.find(slab.id) == st->live.end()) return false;
    (void) first_slot;
    (void) count;
    ++st->attach_calls;
    ++st->binding_gen;
    return true;
}

static void a_detach(void * self, slab_handle slab) {
    mock_a * st = static_cast<mock_a *>(self);
    if (!slab.valid() || st->live.find(slab.id) == st->live.end()) return;
    ++st->detach_calls;
    ++st->binding_gen;
}

static uint64_t a_binding_generation(void * self) {
    return static_cast<mock_a *>(self)->binding_gen;
}

static void a_stats(void * self, adapter_stats * out) {
    mock_a * st = static_cast<mock_a *>(self);
    out->acquires = st->acquire_calls - st->acquire_fails;
    out->acquires_failed = st->acquire_fails;
    out->grows = st->grow_calls - st->grow_fails;
    out->grows_failed = st->grow_fails;
    out->releases = st->release_calls - st->release_fails;
    out->releases_failed = st->release_fails;
    out->attaches = st->attach_calls;
    out->detaches = st->detach_calls;
    out->binding_generation = st->binding_gen;
    out->live_slabs = st->live.size();
    out->live_bytes = st->live_bytes;
}

static adapter_ops make_ops_a(mock_a * st) {
    adapter_ops ops;
    ops.kind = slab_backend_kind::indirect_table;
    ops.stable_addresses = false;
    ops.self = st;
    ops.acquire = &a_acquire;
    ops.grow = &a_grow;
    ops.release = &a_release;
    ops.attach = &a_attach;
    ops.detach = &a_detach;
    ops.binding_generation = &a_binding_generation;
    ops.stats = &a_stats;
    return ops;
}

// ─────────────────────────────────────────────────────────────────────────────
// mock B: fixed-VA sparse backing (M3 shape). One reservation; every slab keeps
// its VA across release/re-acquire; attach/detach are no-ops (binding_gen stays 0).
// ─────────────────────────────────────────────────────────────────────────────

struct mock_b {
    std::map<uint64_t, mock_slab> live;
    std::map<int32_t, uint64_t>   va_by_first;   // reservation retained across release
    uint64_t next_id = 1;
    uint64_t reserve_calls = 0;
    uint64_t map_calls = 0, unmap_calls = 0;
    uint64_t mapping_epoch = 0;
    size_t   stride = 0;
    int32_t  capacity = 0;
    uint64_t reserve_base = 0x100000000ull;
    uint64_t reserve_bytes = 0;
    uint64_t binding_gen = 0;                    // must stay 0 (VA is stable)
    uint64_t acquire_calls = 0, grow_calls = 0, release_calls = 0;
    uint64_t attach_calls = 0, detach_calls = 0;
    uint64_t fail_acquire = 0, fail_grow = 0, fail_release = 0;
    uint64_t parent_missing = 0;
    bool     stride_mismatch = false;
    bool     bad_release_refs = false;
    uint64_t last_release_refs = 0;
    uint64_t last_release_io_refs = 0;
    size_t   live_bytes = 0;
};

static bool b_plan(mock_b & st, const slab_backing_req & req, uint64_t & va_out) {
    if (req.capacity_slots <= 0 || req.bytes == 0) return false;
    if (req.first_slot < 0 || req.first_slot > st.capacity - req.capacity_slots) return false;
    const size_t stride = req.bytes / (size_t) req.capacity_slots;
    if (stride == 0) return false;
    if (st.reserve_calls == 0) {
        st.reserve_calls = 1;
        st.stride = stride;
        st.reserve_bytes = (uint64_t) st.capacity * (uint64_t) stride;
    }
    if (st.stride != stride) {
        st.stride_mismatch = true;
        return false;
    }
    auto it = st.va_by_first.find(req.first_slot);
    if (it != st.va_by_first.end()) {
        va_out = it->second;                    // stable VA (reservation retained)
    } else {
        va_out = st.reserve_base + (uint64_t) req.first_slot * (uint64_t) st.stride;
        st.va_by_first[req.first_slot] = va_out;
    }
    return true;
}

static bool b_acquire(void * self, const slab_backing_req & req, slab_handle & out) {
    mock_b * st = static_cast<mock_b *>(self);
    ++st->acquire_calls;
    if (st->fail_acquire > 0) {
        --st->fail_acquire;
        return false;
    }
    uint64_t va = 0;
    if (!b_plan(*st, req, va)) return false;
    mock_slab s;
    s.id = st->next_id++;
    s.first = req.first_slot;
    s.count = req.capacity_slots;
    s.bytes = req.bytes;
    s.tag = req.tag;
    s.va = va;
    st->live[s.id] = s;
    st->live_bytes += req.bytes;
    ++st->map_calls;
    ++st->mapping_epoch;
    out.id = s.id;
    return true;
}

static bool b_grow(void * self, slab_handle parent, const slab_backing_req & req, slab_handle & out) {
    mock_b * st = static_cast<mock_b *>(self);
    ++st->grow_calls;
    if (st->fail_grow > 0) {
        --st->fail_grow;
        return false;
    }
    if (!parent.valid() || st->live.find(parent.id) == st->live.end()) {
        ++st->parent_missing;
        return false;
    }
    return b_acquire(self, req, out);
}

static bool b_release(void * self, const slab_release_req & req) {
    mock_b * st = static_cast<mock_b *>(self);
    ++st->release_calls;
    st->last_release_refs = req.refs;
    st->last_release_io_refs = req.io_refs;
    if (req.refs != 0 || req.io_refs != 0) st->bad_release_refs = true;
    if (st->fail_release > 0) {
        --st->fail_release;
        return false;
    }
    auto it = st->live.find(req.handle.id);
    if (it == st->live.end()) return false;
    st->live_bytes -= it->second.bytes;
    st->live.erase(it);
    ++st->unmap_calls;
    ++st->mapping_epoch;
    // Reservation and va_by_first are intentionally retained (stable VA).
    return true;
}

static bool b_attach(void * self, slab_handle slab, int32_t first_slot, int32_t count) {
    mock_b * st = static_cast<mock_b *>(self);
    if (!slab.valid() || st->live.find(slab.id) == st->live.end()) return false;
    (void) first_slot;
    (void) count;
    ++st->attach_calls;         // no address change: binding_generation stays 0
    return true;
}

static void b_detach(void * self, slab_handle slab) {
    mock_b * st = static_cast<mock_b *>(self);
    if (!slab.valid() || st->live.find(slab.id) == st->live.end()) return;
    ++st->detach_calls;
}

static uint64_t b_binding_generation(void * self) {
    return static_cast<mock_b *>(self)->binding_gen;
}

static void b_stats(void * self, adapter_stats * out) {
    mock_b * st = static_cast<mock_b *>(self);
    out->acquires = st->acquire_calls;
    out->grows = st->grow_calls;
    out->releases = st->release_calls;
    out->attaches = st->attach_calls;
    out->detaches = st->detach_calls;
    out->binding_generation = st->binding_gen;
    out->mapping_epoch = st->mapping_epoch;
    out->reserve_calls = st->reserve_calls;
    out->live_slabs = st->live.size();
    out->live_bytes = st->live_bytes;
}

static adapter_ops make_ops_b(mock_b * st) {
    adapter_ops ops;
    ops.kind = slab_backend_kind::fixed_va;
    ops.stable_addresses = true;
    ops.self = st;
    ops.acquire = &b_acquire;
    ops.grow = &b_grow;
    ops.release = &b_release;
    ops.attach = &b_attach;
    ops.detach = &b_detach;
    ops.binding_generation = &b_binding_generation;
    ops.stats = &b_stats;
    return ops;
}

// ─────────────────────────────────────────────────────────────────────────────
// helpers
// ─────────────────────────────────────────────────────────────────────────────

static slot_cache_config make_cfg(slab_backend_kind kind, int32_t capacity, int32_t n_slabs, int32_t min_ws) {
    slot_cache_config cfg;
    cfg.backend = kind;
    cfg.capacity_slots = capacity;
    cfg.n_slabs_max = n_slabs;
    cfg.min_working_set = min_ws;
    return cfg;
}

static int32_t bitmap_count(const std::vector<uint64_t> & words, int32_t n_slots) {
    int32_t n = 0;
    for (int32_t i = 0; i < n_slots; ++i) {
        if (words[(size_t) (i / 64)] & ((uint64_t) 1 << (i % 64))) ++n;
    }
    return n;
}

static bool bitmap_bit(const std::vector<uint64_t> & words, int32_t slot) {
    return (words[(size_t) (slot / 64)] & ((uint64_t) 1 << (slot % 64))) != 0;
}

static load_token load_ready(slot_cache & cache, int64_t expert) {
    load_token t = cache.load(expert);
    if (!t.valid()) return t;
    if (!cache.family_ready(t, FAM_GATE)) return load_token{};
    if (!cache.family_ready(t, FAM_UP)) return load_token{};
    if (!cache.family_ready(t, FAM_DOWN)) return load_token{};
    return t;
}

static uint32_t total_refs(const slot_cache & cache) {
    uint32_t n = 0;
    for (int32_t i = 0; i < cache.n_slots(); ++i) {
        n += cache.table().get(i).refs;
    }
    return n;
}

static uint32_t total_io_refs(const slot_cache & cache) {
    uint32_t n = 0;
    for (int32_t i = 0; i < cache.n_slots(); ++i) {
        n += cache.table().get(i).io_refs;
    }
    return n;
}

// ─────────────────────────────────────────────────────────────────────────────
// R1 probe: runs inside adapter.release, while the backing is in release window.
// ─────────────────────────────────────────────────────────────────────────────

static slot_cache * g_probe_cache = nullptr;
static slab_handle   g_probe_slab;
static int g_probe_default_load = -1;     // 1 = load() succeeded (bad), 0 = refused
static int g_probe_preferred_load = -1;   // preferred pointing at the frozen slab
static int g_probe_evict = -1;            // 1 = evict accepted (bad), 0 = refused
static int g_probe_state = -1;            // release_state() seen from the callback

static void probe_release_window(void * self) {
    (void) self;
    if (!g_probe_cache) return;
    const load_token a = g_probe_cache->load(4242);
    g_probe_default_load = a.valid() ? 1 : 0;
    if (a.valid()) g_probe_cache->load_failed(a);
    const load_token b = g_probe_cache->load(4243, g_probe_slab);
    g_probe_preferred_load = b.valid() ? 1 : 0;
    if (b.valid()) g_probe_cache->load_failed(b);
    slab_snapshot snap;
    if (g_probe_cache->slab_info(g_probe_slab, &snap)) {
        g_probe_evict = g_probe_cache->evict(snap.first_slot) ? 1 : 0;
    }
    g_probe_state = (int) g_probe_cache->release_state(g_probe_slab);
}

// ─────────────────────────────────────────────────────────────────────────────
// 1. config validation / initial state
// ─────────────────────────────────────────────────────────────────────────────

static void test_config_validation() {
    SECTION("config validation / initial state");
    mock_a a;
    const adapter_ops ops = make_ops_a(&a);
    slot_cache cache;

    CHECK(!cache.init(make_cfg(slab_backend_kind::none, 8, 2, 0), ops));
    CHECK(!cache.initialized());
    CHECK(!cache.init(make_cfg(slab_backend_kind::indirect_table, 0, 2, 0), ops));
    CHECK(!cache.init(make_cfg(slab_backend_kind::indirect_table, 8, 0, 0), ops));
    CHECK(!cache.init(make_cfg(slab_backend_kind::indirect_table, 8, 2, 9), ops));
    // adapter kind mismatch
    CHECK(!cache.init(make_cfg(slab_backend_kind::fixed_va, 8, 2, 0), ops));
    // A with stable_addresses=true is inconsistent
    adapter_ops bad = ops;
    bad.stable_addresses = true;
    CHECK(!cache.init(make_cfg(slab_backend_kind::indirect_table, 8, 2, 0), bad));
    // missing callbacks
    adapter_ops no_attach = ops;
    no_attach.attach = nullptr;
    CHECK(!cache.init(make_cfg(slab_backend_kind::indirect_table, 8, 2, 0), no_attach));

    CHECK(cache.init(make_cfg(slab_backend_kind::indirect_table, 8, 2, 0), ops));
    CHECK(cache.initialized());
    CHECK(cache.config().capacity_slots == 8);
    CHECK(cache.n_slots() == 8);
    CHECK(cache.capacity() == 0);
    CHECK(cache.free_slots() == 0);
    CHECK(cache.n_slabs() == 0);
    CHECK(cache.graph_generation() == 0);
    CHECK(bitmap_count(cache.valid_bitmap(), cache.n_slots()) == 0);
    CHECK(a.live.empty());

    // shutdown on a fresh cache is a no-op; re-init works.
    cache.shutdown();
    CHECK(!cache.initialized());
    CHECK(cache.init(make_cfg(slab_backend_kind::indirect_table, 8, 2, 0), ops));
    CHECK(cache.initialized());
}

// ─────────────────────────────────────────────────────────────────────────────
// 2. A: holes, attach/detach, load/family/evict, release, bitmap
// ─────────────────────────────────────────────────────────────────────────────

static void test_a_basic_holes() {
    SECTION("A: holes / attach-detach / family / evict / release");
    mock_a a;
    slot_cache cache;
    CHECK(cache.init(make_cfg(slab_backend_kind::indirect_table, 8, 3, 0), make_ops_a(&a)));

    CHECK(cache.acquire(0, 3, 300, 11));
    CHECK(cache.acquire(5, 3, 300, 12));
    CHECK(cache.capacity() == 6);
    CHECK(cache.free_slots() == 6);
    CHECK(cache.n_slabs() == 2);
    CHECK(a.live.size() == 2);
    CHECK(a.live_bytes == 600);
    CHECK(a.attach_calls == 2);
    CHECK(cache.binding_generation() == 2);     // one per attach
    CHECK(cache.graph_generation() == 0);

    std::vector<uint64_t> bm = cache.valid_bitmap();
    CHECK(bitmap_count(bm, cache.n_slots()) == 6);
    CHECK(bitmap_bit(bm, 0) && bitmap_bit(bm, 1) && bitmap_bit(bm, 2));
    CHECK(!bitmap_bit(bm, 3) && !bitmap_bit(bm, 4));
    CHECK(bitmap_bit(bm, 5) && bitmap_bit(bm, 6) && bitmap_bit(bm, 7));

    // overlap rejected, no state change, no adapter call.
    const uint64_t before = a.acquire_calls;
    CHECK(!cache.acquire(1, 2, 200));
    CHECK(a.acquire_calls == before);
    CHECK(cache.capacity() == 6);
    CHECK(cache.stats().acquires_failed == 1);

    // third slab fills the last hole, fourth exceeds n_slabs_max.
    CHECK(cache.acquire(3, 1, 100, 13));
    CHECK(cache.capacity() == 7);
    CHECK(!cache.acquire(4, 1, 100));
    CHECK(cache.stats().max_slabs_refusals == 1);
    CHECK(cache.capacity() == 7);
    CHECK(cache.graph_generation() == 0);

    // slot 0 is the first EMPTY slot.
    const load_token t = cache.load(10);
    CHECK(t.valid());
    CHECK(t.slot == 0);
    CHECK(cache.table().get(0).state == slot_state::LOADING);
    CHECK(cache.table().get(0).io_refs == 1);       // load() holds exactly one io_ref
    const slab_handle slab0_early = cache.slabs()[0].handle;
    CHECK(cache.refs_for_slab(slab0_early) == 0);    // derived from slot_table
    CHECK(cache.io_refs_for_slab(slab0_early) == 1);
    CHECK(cache.find_ready(10) == -1);
    CHECK(cache.capacity() == 7);
    CHECK(cache.free_slots() == 6);

    CHECK(cache.family_ready(t, FAM_GATE));
    CHECK(cache.family_ready(t, FAM_UP));
    CHECK(cache.table().get(0).state == slot_state::LOADING);   // family atomic
    CHECK(cache.find_ready(10) == -1);
    CHECK(cache.family_ready(t, FAM_DOWN));
    CHECK(cache.table().get(0).state == slot_state::READY);
    CHECK(cache.find_ready(10) == 0);
    CHECK(cache.table().get(0).io_refs == 0);       // io_ref released on READY
    CHECK(cache.stats().loads_ready == 1);

    // refs (derived from slot_table) block eviction. S0 S3: refs are released by
    // token, so a late release cannot steal the next generation's reference.
    const ref_token ref0 = cache.add_ref(0);
    const ref_token ref1 = cache.add_ref(0);
    CHECK(ref0.valid() && ref1.valid());
    CHECK(cache.table().get(0).refs == 2);
    CHECK(cache.refs_for_slab(slab_handle{}) == 0);  // unknown handle => 0, no crash
    CHECK(!cache.evict(0));
    CHECK(cache.release_ref(ref0));
    CHECK(cache.release_ref(ref1));
    CHECK(!cache.release_ref(ref0));                 // underflow (same epoch, refs==0)
    CHECK(cache.table_stats().ref_underflow >= 1);
    CHECK(cache.evict(0));
    CHECK(cache.table().get(0).state == slot_state::EMPTY);
    CHECK(cache.capacity() == 7);                    // evict keeps the backing
    CHECK(cache.find_ready(10) == -1);
    CHECK(cache.table_stats().evictions == 1);

    // attach/detach: A changes address visibility => binding_generation.
    // Three slabs are live here (acquire 0..3, 5..8 and the 3..4 hole) => 3 attaches.
    const slab_handle slab0 = cache.slabs()[0].handle;
    CHECK(cache.binding_generation() == 3);
    CHECK(cache.detach(slab0));
    CHECK(cache.binding_generation() == 4);
    CHECK(!cache.detach(slab0));                     // already detached
    CHECK(cache.attach(slab0));
    CHECK(cache.binding_generation() == 5);
    CHECK(!cache.attach(slab0));                     // already attached
    CHECK(a.detach_calls == 1 && a.attach_calls == 4);

    // release slab0 (slots 0..2, all EMPTY).
    CHECK(cache.release_slab(slab0));
    CHECK(a.live.size() == 2);
    CHECK(a.live_bytes == 400);
    CHECK(cache.capacity() == 4);                    // slots 3,5,6,7
    CHECK(cache.n_slabs() == 2);
    bm = cache.valid_bitmap();
    CHECK(bitmap_count(bm, cache.n_slots()) == 4);
    CHECK(!bitmap_bit(bm, 0) && bitmap_bit(bm, 3) && bitmap_bit(bm, 5));
    CHECK(cache.graph_generation() == 0);
}

// ─────────────────────────────────────────────────────────────────────────────
// 3. refs: slot_table is the single source of truth (Lead decision)
// ─────────────────────────────────────────────────────────────────────────────

static void test_refs_single_source() {
    SECTION("refs: derived from slot_table only");
    mock_a a;
    slot_cache cache;
    CHECK(cache.init(make_cfg(slab_backend_kind::indirect_table, 4, 1, 0), make_ops_a(&a)));
    CHECK(cache.acquire(0, 4, 400));

    const slab_handle slab = cache.slabs()[0].handle;
    const load_token t = load_ready(cache, 1);
    CHECK(t.valid() && t.slot == 0);
    CHECK(cache.refs_for_slab(slab) == 0);
    CHECK(cache.io_refs_for_slab(slab) == 0);

    const ref_token r1 = cache.add_ref(0);
    const ref_token r2 = cache.add_ref(0);
    const ref_token io1 = cache.add_io_ref(0);
    CHECK(r1.valid() && r2.valid() && io1.valid());
    CHECK(cache.table().get(0).refs == 2);
    CHECK(cache.table().get(0).io_refs == 1);
    // Facade values are derived, not cached: equal to slot_table every time.
    CHECK(cache.refs_for_slab(slab) == 2);
    CHECK(cache.io_refs_for_slab(slab) == 1);
    slab_snapshot snap;
    CHECK(cache.slab_info(slab, &snap));
    CHECK(snap.refs == 2 && snap.io_refs == 1);
    CHECK(snap.ready_slots == 1);

    // Release is refused while referenced (and while a slab slot is READY).
    const release_result r0 = cache.release_bytes(0);
    CHECK(r0.rejected);
    CHECK(r0.released_bytes == 0);
    CHECK(r0.skipped_busy_slabs >= 1);
    CHECK(!cache.release_slab(slab));

    CHECK(cache.release_ref(r1));
    CHECK(cache.release_ref(r2));
    CHECK(cache.release_io_ref(io1));
    CHECK(cache.refs_for_slab(slab) == 0);
    CHECK(cache.io_refs_for_slab(slab) == 0);
    CHECK(!cache.add_io_ref(3));    // EMPTY slot cannot take an io_ref
    // Stale-token release (S0 S3 / audit): after evict+reload the old token must
    // be rejected instead of decrementing the new generation's reference.
    const ref_token rs = cache.add_ref(0);
    CHECK(rs.valid());
    CHECK(cache.release_ref(rs));
    CHECK(cache.evict(0));                          // refs are 0 again
    const load_token t2 = load_ready(cache, 2);
    CHECK(t2.valid() && t2.slot == 0);              // same slot, new epoch
    const ref_token r3 = cache.add_ref(0);
    CHECK(r3.valid());
    CHECK(!cache.release_ref(rs));                  // stale epoch -> rejected
    CHECK(cache.table_stats().ref_stale >= 1);
    CHECK(cache.table().get(0).refs == 1);          // new generation ref intact
    CHECK(cache.release_ref(r3));
    CHECK(cache.table().get(0).refs == 0);
    CHECK(cache.evict(0));
    CHECK(cache.release_slab(slab));
    // Adapter saw derived (zero) refs; it never owned a ref counter.
    CHECK(a.last_release_refs == 0);
    CHECK(a.last_release_io_refs == 0);
    CHECK(!a.bad_release_refs);
    CHECK(a.live.empty());
    CHECK(cache.n_slabs() == 0);
    CHECK(cache.stats().releases == 1);
}

// ─────────────────────────────────────────────────────────────────────────────
// 4. epoch / ABA / family atomicity / abort
// ─────────────────────────────────────────────────────────────────────────────

static void test_epoch_and_abort() {
    SECTION("epoch ABA / family atomicity / load_failed");
    mock_a a;
    slot_cache cache;
    CHECK(cache.init(make_cfg(slab_backend_kind::indirect_table, 4, 1, 0), make_ops_a(&a)));
    CHECK(cache.acquire(0, 4, 400));

    // abort a partial load; the old token must not complete anything afterwards.
    const load_token t1 = cache.load(7);
    CHECK(t1.valid());
    CHECK(cache.family_ready(t1, FAM_GATE));
    CHECK(cache.load_failed(t1));
    CHECK(cache.table().get(t1.slot).state == slot_state::EMPTY);
    CHECK(cache.table().get(t1.slot).io_refs == 0);
    CHECK(cache.table_stats().loads_aborted == 1);
    CHECK(cache.stats().loads_failed == 1);
    CHECK(!cache.family_ready(t1, FAM_DOWN));
    CHECK(cache.table_stats().stale_completions == 1);
    CHECK(!cache.load_failed(t1));                  // stale token is a no-op

    // family atomicity: only all required families make the slot READY.
    const load_token t2 = cache.load(7);
    CHECK(t2.valid());
    CHECK(t2.epoch != t1.epoch);
    CHECK(cache.family_ready(t2, FAM_GATE));
    CHECK(cache.family_ready(t2, FAM_UP));
    CHECK(cache.table().get(t2.slot).state == slot_state::LOADING);
    CHECK(cache.find_ready(7) == -1);
    CHECK(cache.family_ready(t2, FAM_DOWN));
    CHECK(cache.table().get(t2.slot).state == slot_state::READY);
    CHECK(cache.find_ready(7) == t2.slot);
    CHECK(!cache.family_ready(t2, FAM_DOWN));       // duplicate: not stale
    CHECK(cache.table_stats().stale_completions == 1);

    // evict + reload a different expert: the old token becomes stale (ABA).
    CHECK(cache.evict(t2.slot));
    const load_token t3 = cache.load(8);
    CHECK(t3.valid());
    CHECK(t3.slot == t2.slot);                      // same physical slot, new epoch
    CHECK(!cache.family_ready(t2, FAM_GATE));
    CHECK(cache.table_stats().stale_completions == 2);
    CHECK(!cache.evict(t3.slot));                   // LOADING cannot be evicted
    CHECK(cache.load_failed(t3));
    CHECK(cache.table().get(t3.slot).state == slot_state::EMPTY);

    // duplicate expert load is rejected (single LOADING/READY slot per expert).
    const load_token t4 = cache.load(9);
    CHECK(t4.valid());
    CHECK(!cache.load(9).valid());
    CHECK(cache.stats().loads_failed >= 2);
    CHECK(cache.load_failed(t4));
    CHECK(cache.graph_generation() == 0);
}

// ─────────────────────────────────────────────────────────────────────────────
// 5. failure rollback: acquire / attach / grow / release
// ─────────────────────────────────────────────────────────────────────────────

static void test_failure_rollback() {
    SECTION("failure rollback: acquire / attach / grow / release");
    mock_a a;
    slot_cache cache;
    CHECK(cache.init(make_cfg(slab_backend_kind::indirect_table, 8, 2, 0), make_ops_a(&a)));

    // physical acquire failure: nothing published.
    a.fail_acquire = 1;
    CHECK(!cache.acquire(0, 4, 400));
    CHECK(a.live.empty());
    CHECK(cache.capacity() == 0);
    CHECK(cache.n_slabs() == 0);
    CHECK(cache.stats().acquires_failed == 1);
    CHECK(cache.stats().acquire_rollbacks == 0);

    // attach failure: the freshly created backing is released and the state
    // machine binding is undone (no half-published slab).
    a.fail_attach = 1;
    CHECK(!cache.acquire(0, 4, 400));
    CHECK(a.live.empty());
    CHECK(a.release_calls == 1);
    CHECK(cache.capacity() == 0);
    CHECK(cache.n_slabs() == 0);
    CHECK(cache.stats().acquire_rollbacks == 1);
    CHECK(cache.table_stats().backing_released == 0);

    // grow failure keeps the parent slab intact.
    CHECK(cache.acquire(0, 4, 400));
    const slab_handle parent = cache.slabs()[0].handle;
    a.fail_grow = 1;
    CHECK(!cache.grow(parent, 4, 4, 400));
    CHECK(cache.n_slabs() == 1);
    CHECK(cache.capacity() == 4);
    slab_snapshot snap;
    CHECK(cache.slab_info(parent, &snap));
    CHECK(snap.count == 4 && snap.bytes == 400);
    CHECK(cache.stats().grows_failed == 1);
    CHECK(!cache.slab_info(slab_handle{7}, &snap));  // unknown handle

    CHECK(cache.grow(parent, 4, 4, 400));
    CHECK(cache.n_slabs() == 2);
    CHECK(cache.capacity() == 8);
    const slab_handle second = cache.slabs()[1].handle;

    // physical release failure: the slab stays bound and usable (retry works).
    a.fail_release = 1;
    CHECK(!cache.release_slab(second));
    CHECK(cache.n_slabs() == 2);
    CHECK(cache.capacity() == 8);
    CHECK(a.live.size() == 2);
    CHECK(cache.stats().release_failed == 1);
    CHECK(cache.stats().releases == 0);
    // S0 S2 two-phase: a failed physical release must not commit the state machine.
    CHECK(cache.table_stats().backing_released == 0);
    CHECK(cache.release_state(second) == backing_release_state::none);   // cancelled
    CHECK(cache.table_stats().release_commit_refused == 0);              // never committed in window
    CHECK(cache.table_stats().release_forced == 0);
    CHECK(cache.release_slab(second));
    CHECK(cache.table_stats().backing_released == 1);   // committed only after physical OK
    CHECK(cache.n_slabs() == 1);
    CHECK(cache.capacity() == 4);
    CHECK(a.live.size() == 1);
    CHECK(cache.graph_generation() == 0);
    CHECK(cache.binding_generation() == 2);         // one attach for the acquire, one for the grow
}
static void test_binding_generation_count() {
    SECTION("A binding_generation counts attach/detach only");
    mock_a a;
    slot_cache cache;
    CHECK(cache.init(make_cfg(slab_backend_kind::indirect_table, 8, 2, 0), make_ops_a(&a)));
    CHECK(cache.acquire(0, 4, 400));
    CHECK(cache.binding_generation() == 1);
    CHECK(cache.acquire(4, 4, 400));
    CHECK(cache.binding_generation() == 2);
    const slab_handle first = cache.slabs()[0].handle;
    CHECK(cache.detach(first));
    CHECK(cache.binding_generation() == 3);
    CHECK(cache.attach(first));
    CHECK(cache.binding_generation() == 4);
    CHECK(cache.release_slab(first));                // release is physical, not a bind
    CHECK(cache.binding_generation() == 4);
    CHECK(cache.graph_generation() == 0);
}

// ─────────────────────────────────────────────────────────────────────────────
// 6. B: fixed VA (M3 shape) — reserve once, stable VA, no binding generation
// ─────────────────────────────────────────────────────────────────────────────

static void test_b_fixed_va() {
    SECTION("B: fixed VA reserve/remap, no binding generation");
    mock_b b;
    b.capacity = 8;
    slot_cache cache;
    CHECK(cache.init(make_cfg(slab_backend_kind::fixed_va, 8, 2, 0), make_ops_b(&b)));

    CHECK(cache.acquire(0, 4, 400));
    const slab_handle s0 = cache.slabs()[0].handle;
    CHECK(b.reserve_calls == 1);
    CHECK(b.stride == 100);
    CHECK(b.reserve_bytes == 800);
    CHECK(b.map_calls == 1);
    CHECK(b.mapping_epoch == 1);
    CHECK(b.va_by_first[0] == b.reserve_base);
    CHECK(cache.binding_generation() == 0);          // attach is a no-op address-wise

    CHECK(cache.grow(s0, 4, 4, 400));
    CHECK(b.map_calls == 2);
    CHECK(b.mapping_epoch == 2);
    CHECK(b.reserve_calls == 1);                     // reservation is one-shot
    CHECK(b.va_by_first[4] == b.reserve_base + 400);
    CHECK(cache.binding_generation() == 0);

    // detach/attach are recorded but never bump binding_generation.
    const slab_handle s1 = cache.slabs()[1].handle;
    CHECK(cache.detach(s1));
    CHECK(cache.attach(s1));
    CHECK(b.detach_calls == 1 && b.attach_calls == 3);
    CHECK(cache.binding_generation() == 0);

    // release keeps the reservation; re-acquire maps the SAME VA.
    const uint64_t va0 = b.va_by_first[0];
    CHECK(cache.release_slab(s0));
    CHECK(b.unmap_calls == 1);
    CHECK(b.mapping_epoch == 3);
    CHECK(b.live.size() == 1);
    CHECK(b.live_bytes == 400);
    CHECK(b.va_by_first.count(0) == 1);              // VA retained across release
    CHECK(cache.binding_generation() == 0);

    CHECK(cache.acquire(0, 4, 400));
    CHECK(b.va_by_first[0] == va0);                  // stable VA
    CHECK(b.map_calls == 3);
    CHECK(b.mapping_epoch == 4);
    CHECK(b.reserve_calls == 1);
    CHECK(cache.binding_generation() == 0);
    CHECK(cache.graph_generation() == 0);

    // map failure on a free range leaves the facade unchanged (rollback path).
    CHECK(cache.release_slab(s1));
    CHECK(cache.capacity() == 4);
    b.fail_acquire = 1;
    CHECK(!cache.acquire(4, 4, 400));
    CHECK(cache.capacity() == 4);
    CHECK(cache.n_slabs() == 1);
    CHECK(b.live.size() == 1);
    CHECK(cache.stats().acquires_failed == 1);
    CHECK(cache.stats().acquire_rollbacks == 0);
    b.fail_acquire = 0;
    CHECK(cache.acquire(4, 4, 400));
    CHECK(b.va_by_first[4] == b.reserve_base + 400);   // same VA after the failed map
    CHECK(cache.capacity() == 8);

    // adapter stats are visible through the facade.
    const adapter_stats as = cache.adapter_stats_snapshot();
    CHECK(as.reserve_calls == 1);
    CHECK(as.mapping_epoch == b.mapping_epoch);
    CHECK(as.binding_generation == 0);
}

// ─────────────────────────────────────────────────────────────────────────────
// 7. release_bytes: cold-first, min_working_set, shortfall, geometry invariant
// ─────────────────────────────────────────────────────────────────────────────

static void test_release_min_working_set() {
    SECTION("release_bytes: min working set / shortfall / no geometry change");
    mock_a a;
    slot_cache cache;
    // C=88, 4 slabs × 22 slots, min safe capacity 40.
    CHECK(cache.init(make_cfg(slab_backend_kind::indirect_table, 88, 4, 40), make_ops_a(&a)));
    int32_t first = 0;
    for (int i = 0; i < 4; ++i) {
        CHECK(cache.acquire(first, 22, 1000, i));
        first += 22;
    }
    CHECK(cache.capacity() == 88);
    CHECK(cache.n_slabs() == 4);

    // All slabs empty: release 2 slabs (88 -> 66 -> 44); the third would drop to
    // 22 < 40, so the request stops with a shortfall instead of clamping geometry
    // or rejecting everything (Lead decision 2026-11-17).
    const release_result r1 = cache.release_bytes(10000);
    CHECK(r1.requested_bytes == 10000);
    CHECK(r1.released_slabs == 2);
    CHECK(r1.released_bytes == 2000);
    CHECK(r1.shortfall_bytes == 8000);
    CHECK(r1.below_min_working_set);
    CHECK(!r1.rejected);
    CHECK(cache.capacity() == 44);
    CHECK(cache.n_slabs() == 2);
    CHECK(a.live.size() == 2);
    CHECK(cache.graph_generation() == 0);            // geometry untouched

    // At the minimum: nothing more can be released; shortfall reported again.
    const release_result r2 = cache.release_bytes(10000);
    CHECK(r2.rejected);
    CHECK(r2.released_slabs == 0);
    CHECK(r2.released_bytes == 0);
    CHECK(r2.shortfall_bytes == 10000);
    CHECK(r2.below_min_working_set);
    CHECK(cache.capacity() == 44);
    CHECK(cache.stats().below_min_refusals >= 2);

    // Single-slab release below the minimum is refused (no geometry clamp).
    const slab_handle off = cache.slabs()[0].handle;
    CHECK(!cache.release_slab(off));
    CHECK(cache.capacity() == 44);

    // evict_cold_first=false: occupied slabs are reported busy, release still
    // stops at the minimum. This is the "caller retries after eviction" path.
    // Smaller geometry so that every slab can be made occupied (C=8, 2 slabs x 4,
    // min safe capacity 4).
    mock_a a2;
    slot_cache cache2;
    CHECK(cache2.init(make_cfg(slab_backend_kind::indirect_table, 8, 2, 4), make_ops_a(&a2)));
    CHECK(cache2.acquire(0, 4, 400));
    CHECK(cache2.acquire(4, 4, 400));
    for (int e = 0; e < 8; ++e) {
        CHECK(load_ready(cache2, 100 + e).valid());  // slots 0..7 -> both slabs occupied
    }
    CHECK(cache2.capacity() == 8);
    slot_cache_release_opts no_evict;
    no_evict.evict_cold_first = false;
    const release_result r3 = cache2.release_bytes(1000, no_evict);
    CHECK(r3.released_slabs == 0);                   // all slots occupied, no eviction allowed
    CHECK(r3.rejected);
    CHECK(r3.skipped_busy_slabs >= 1);
    CHECK(r3.shortfall_bytes == 1000);
    CHECK(cache2.capacity() == 8);

    // Caller evicts cold experts, then the retry succeeds down to the minimum.
    CHECK(cache2.evict_cold(8) == 8);
    const release_result r4 = cache2.release_bytes(1000, no_evict);
    CHECK(r4.released_slabs == 1);                   // 8 -> 4 slots, next would be 0 < 4
    CHECK(r4.released_bytes == 400);
    CHECK(r4.below_min_working_set);
    CHECK(!r4.rejected);
    CHECK(r4.shortfall_bytes == 600);
    CHECK(cache2.capacity() == 4);
    CHECK(cache2.n_slabs() == 1);
    CHECK(cache2.graph_generation() == 0);
}

// ─────────────────────────────────────────────────────────────────────────────
// 8. cold ordering
// ─────────────────────────────────────────────────────────────────────────────

static void test_cold_ordering() {
    SECTION("cold ordering: LRU eviction and coldest-slab release");
    mock_a a;
    slot_cache cache;
    CHECK(cache.init(make_cfg(slab_backend_kind::indirect_table, 8, 2, 0), make_ops_a(&a)));
    CHECK(cache.acquire(0, 4, 400));
    CHECK(cache.acquire(4, 4, 400));
    for (int e = 0; e < 4; ++e) {
        CHECK(load_ready(cache, e).valid());          // slab0, last_use 1..4
    }
    for (int e = 4; e < 8; ++e) {
        CHECK(load_ready(cache, e).valid());          // slab1, last_use 5..8
    }
    // Make slab0 hot: touch all its slots.
    CHECK(cache.touch(0, 100));
    CHECK(cache.touch(1, 200));
    CHECK(cache.touch(2, 300));
    CHECK(cache.touch(3, 400));

    // target 0 = release exactly the coldest slab (now slab1), evicting its slots.
    const release_result r = cache.release_bytes(0);
    CHECK(r.released_slabs == 1);
    CHECK(r.evicted_slots == 4);
    CHECK(r.released_bytes == 400);
    CHECK(cache.capacity() == 4);
    CHECK(cache.n_slabs() == 1);
    CHECK(cache.slabs()[0].first_slot == 0);          // hot slab kept
    CHECK(cache.find_ready(0) == 0);
    CHECK(cache.find_ready(4) == -1);

    // Mixed hot/cold: one EMPTY slot must not make an otherwise-hot slab the
    // coldest group. Slab0 has slots 1..3 hot (101..103), slot0 EMPTY; slab1
    // remains old (5..8). Conservative group LRU must reclaim slab1, keep slab0.
    mock_a a_mix;
    slot_cache cache_mix;
    CHECK(cache_mix.init(make_cfg(slab_backend_kind::indirect_table, 8, 2, 0), make_ops_a(&a_mix)));
    CHECK(cache_mix.acquire(0, 4, 400));
    CHECK(cache_mix.acquire(4, 4, 400));
    for (int e = 0; e < 8; ++e) {
        CHECK(load_ready(cache_mix, e).valid());
    }
    CHECK(cache_mix.evict_cold(1) == 1);              // slot0 -> EMPTY
    CHECK(cache_mix.touch(1, 101));
    CHECK(cache_mix.touch(2, 102));
    CHECK(cache_mix.touch(3, 103));
    const release_result rm = cache_mix.release_bytes(0);
    CHECK(rm.released_slabs == 1);
    CHECK(cache_mix.n_slabs() == 1);
    if (cache_mix.n_slabs() == 1) CHECK(cache_mix.slabs()[0].first_slot == 0); // hot slab0 kept
    CHECK(cache_mix.find_ready(1) >= 0);
    CHECK(cache_mix.find_ready(2) >= 0);
    CHECK(cache_mix.find_ready(3) >= 0);
    CHECK(cache_mix.find_ready(4) == -1);              // old slab1 reclaimed
    CHECK(cache_mix.find_ready(7) == -1);

    // evict_cold picks the oldest READY slot first.
    mock_a a2;
    slot_cache cache2;
    CHECK(cache2.init(make_cfg(slab_backend_kind::indirect_table, 8, 1, 0), make_ops_a(&a2)));
    CHECK(cache2.acquire(0, 8, 800));
    for (int e = 0; e < 4; ++e) {
        CHECK(load_ready(cache2, e).valid());         // last_use 1..4
    }
    CHECK(cache2.touch(2, 500));
    CHECK(cache2.evict_cold(1) == 1);
    CHECK(cache2.table().get(0).state == slot_state::EMPTY);   // slot 0: last_use 1
    CHECK(cache2.table().get(1).state == slot_state::READY);
    CHECK(cache2.evict_cold(2) == 2);
    CHECK(cache2.table().get(1).state == slot_state::EMPTY);   // slot 1: last_use 2
    CHECK(cache2.table().get(3).state == slot_state::EMPTY);   // slot 3: last_use 4
    CHECK(cache2.table().get(2).state == slot_state::READY);   // slot 2 touched to 500
}

// ─────────────────────────────────────────────────────────────────────────────
// 8b. quarantine / preferred backing / token identity / usable slots
// ─────────────────────────────────────────────────────────────────────────────

static void test_quarantine_and_tokens() {
    SECTION("quarantine / preferred backing / token identity / usable slots");
    mock_a a;
    slot_cache cache;
    CHECK(cache.init(make_cfg(slab_backend_kind::indirect_table, 8, 2, 0), make_ops_a(&a)));
    CHECK(cache.acquire(0, 4, 400));
    CHECK(cache.acquire(4, 4, 400));
    const slab_handle s0 = cache.slabs()[0].handle;
    const slab_handle s1 = cache.slabs()[1].handle;
    CHECK(cache.usable_slots() == 8);
    CHECK(cache.allocatable_slots() == 8);
    CHECK(cache.stuck_evicting() == 0);

    // S0 S4: quarantining slab0 excludes its EMPTY slots from the default choice.
    CHECK(cache.quarantine(s0));
    CHECK(cache.is_quarantined(s0));
    CHECK(!cache.is_quarantined(s1));
    CHECK(cache.allocatable_slots() == 4);            // slab0's EMPTY slots excluded
    const load_token t1 = cache.load(1);
    CHECK(t1.valid() && t1.slot == 4);               // skipped quarantined slab0
    CHECK(t1.expert == 1 && t1.table != 0);           // S0 S9 identity fields
    CHECK(cache.load_failed(t1));

    // Explicit preferred backing overrides the quarantine.
    const load_token t2 = cache.load(2, s0);
    CHECK(t2.valid() && t2.slot == 0);
    CHECK(cache.load_failed(t2));

    // Unquarantine restores the default lowest-EMPTY choice.
    CHECK(cache.unquarantine(s0));
    CHECK(!cache.is_quarantined(s0));
    const load_token t3 = cache.load(3);
    CHECK(t3.valid() && t3.slot == 0);
    // S0 S9: a token with the wrong expert is rejected as a mismatch, not stale.
    load_token wrong = t3;
    wrong.expert = 99;
    CHECK(!cache.family_ready(wrong, FAM_GATE));
    CHECK(cache.table_stats().token_mismatch >= 1);
    CHECK(cache.family_ready(t3, FAM_GATE));
    CHECK(cache.load_failed(t3));

    // Unknown handles are rejected (no crash, no state change).
    CHECK(!cache.quarantine(slab_handle{99}));
    CHECK(!cache.is_quarantined(slab_handle{99}));
    CHECK(cache.usable_slots() == cache.capacity());
    CHECK(cache.graph_generation() == 0);
}

// ─────────────────────────────────────────────────────────────────────────────
// 8c. R1 release window: the backing is frozen while the adapter releases it
// ─────────────────────────────────────────────────────────────────────────────

static void test_release_window_r1() {
    SECTION("R1 release window: backing frozen during adapter.release");
    mock_a a;
    slot_cache cache;
    CHECK(cache.init(make_cfg(slab_backend_kind::indirect_table, 4, 1, 0), make_ops_a(&a)));
    CHECK(cache.acquire(0, 4, 400));
    const slab_handle slab = cache.slabs()[0].handle;
    CHECK(cache.release_state(slab) == backing_release_state::none);
    CHECK(cache.release_state(slab_handle{77}) == backing_release_state::none);

    g_probe_cache = &cache;
    g_probe_slab = slab;
    g_probe_default_load = -1;
    g_probe_preferred_load = -1;
    g_probe_evict = -1;
    g_probe_state = -1;
    a.release_probe = &probe_release_window;

    CHECK(cache.release_slab(slab));
    // Seen from inside adapter.release: window open + backing frozen.
    CHECK(g_probe_state == (int) backing_release_state::release_in_progress);
    CHECK(g_probe_default_load == 0);                 // default begin_load skips it
    CHECK(g_probe_preferred_load == 0);               // preferred at frozen backing: invalid
    CHECK(g_probe_evict == 0);                        // evict refused inside the window
    CHECK(cache.release_state(slab) == backing_release_state::none);   // committed & gone
    CHECK(cache.n_slabs() == 0);
    CHECK(cache.stats().release_state_mismatch == 0); // no anomaly on the happy path
    CHECK(cache.table_stats().release_commit_refused == 0);
    CHECK(cache.table_stats().release_forced == 0);   // normal confirm->commit path

    // Physical failure cancels the window and leaves the slab usable/retryable.
    CHECK(cache.acquire(0, 4, 400));
    const slab_handle slab2 = cache.slabs()[0].handle;
    g_probe_slab = slab2;
    a.fail_release = 1;
    CHECK(!cache.release_slab(slab2));
    CHECK(cache.release_state(slab2) == backing_release_state::none);  // cancel_release_backing
    CHECK(cache.capacity() == 4);
    CHECK(cache.n_slabs() == 1);
    CHECK(cache.table_stats().release_commit_refused == 0);  // cancel, not commit
    CHECK(cache.table_stats().release_forced == 0);
    a.fail_release = 0;
    g_probe_cache = nullptr;
    a.release_probe = nullptr;
    CHECK(cache.release_slab(slab2));                 // retry works
    CHECK(cache.graph_generation() == 0);

    // shutdown() goes through the same window; a physical failure there leaves the
    // backing with the adapter (never silently dropped) and force-resets the table.
    mock_a fa;
    slot_cache c2;
    CHECK(c2.init(make_cfg(slab_backend_kind::indirect_table, 4, 1, 0), make_ops_a(&fa)));
    CHECK(c2.acquire(0, 4, 400));
    fa.fail_release = 1;
    c2.shutdown();
    CHECK(c2.stats().release_failed >= 1);
    CHECK(fa.live.size() == 1);
    CHECK(!c2.initialized());
    fa.fail_release = 0;
    CHECK(c2.init(make_cfg(slab_backend_kind::indirect_table, 4, 1, 0), make_ops_a(&fa)));
    CHECK(c2.table().can_init());                     // table was force-reset
}

// ─────────────────────────────────────────────────────────────────────────────
// 9. soak: 300 cycles A
// ─────────────────────────────────────────────────────────────────────────────

static void test_soak_a() {
    SECTION("soak 300 cycles: A");
    mock_a a;
    slot_cache cache;
    CHECK(cache.init(make_cfg(slab_backend_kind::indirect_table, 8, 2, 0), make_ops_a(&a)));
    CHECK(cache.acquire(0, 4, 400));
    CHECK(cache.acquire(4, 4, 400));

    int released_cycles = 0;
    for (int cycle = 0; cycle < 300; ++cycle) {
        for (int e = 0; e < 4; ++e) {
            const load_token t = load_ready(cache, e);
            CHECK(t.valid());
            const ref_token r = cache.add_ref(t.slot);
            CHECK(r.valid());
            CHECK(cache.release_ref(r));
            CHECK(cache.evict(t.slot));
        }
        if (cycle % 10 == 9) {
            const slab_handle second = cache.slabs()[1].handle;
            CHECK(cache.release_slab(second));
            CHECK(cache.acquire(4, 4, 400));
            ++released_cycles;
        }
        // invariants: no drift, no leak, geometry untouched.
        CHECK(cache.capacity() == 8);
        CHECK(cache.n_slabs() == 2);
        CHECK(cache.free_slots() == 8);
        CHECK(bitmap_count(cache.valid_bitmap(), cache.n_slots()) == 8);
        CHECK(total_refs(cache) == 0);
        CHECK(total_io_refs(cache) == 0);
        CHECK(a.live.size() == 2);
        CHECK(a.live_bytes == 800);
        CHECK(cache.graph_generation() == 0);
        CHECK(cache.slabs()[0].first_slot == 0 && cache.slabs()[1].first_slot == 4);
    }
    CHECK(released_cycles == 30);
    CHECK(cache.table_stats().loads == 1200);
    CHECK(cache.table_stats().loads_ready == 1200);
    CHECK(cache.table_stats().evictions == 1200);
    CHECK(cache.stats().releases == 30);
    CHECK(cache.stats().acquires == 2 + 30);
    CHECK(cache.stats().release_failed == 0);
    CHECK(a.bad_release_refs == false);
}

// ─────────────────────────────────────────────────────────────────────────────
// 10. soak: 300 cycles B (stable VA, no binding generation)
// ─────────────────────────────────────────────────────────────────────────────

static void test_soak_b() {
    SECTION("soak 300 cycles: B stable VA");
    mock_b b;
    b.capacity = 8;
    slot_cache cache;
    CHECK(cache.init(make_cfg(slab_backend_kind::fixed_va, 8, 2, 0), make_ops_b(&b)));
    CHECK(cache.acquire(0, 4, 400));
    CHECK(cache.acquire(4, 4, 400));
    const uint64_t va_slot0 = b.va_by_first[0];
    const uint64_t va_slot4 = b.va_by_first[4];

    for (int cycle = 0; cycle < 300; ++cycle) {
        for (int e = 0; e < 4; ++e) {
            const load_token t = load_ready(cache, e);
            CHECK(t.valid());
            CHECK(cache.evict(t.slot));
        }
        if (cycle % 10 == 9) {
            const slab_handle second = cache.slabs()[1].handle;
            CHECK(cache.release_slab(second));
            CHECK(cache.acquire(4, 4, 400));
        }
        CHECK(cache.capacity() == 8);
        CHECK(cache.n_slabs() == 2);
        CHECK(b.reserve_calls == 1);
        CHECK(b.va_by_first[0] == va_slot0);
        CHECK(b.va_by_first[4] == va_slot4);
        CHECK(cache.binding_generation() == 0);
        CHECK(cache.graph_generation() == 0);
        CHECK(b.live_bytes == 800);
        CHECK(b.map_calls - b.unmap_calls == 2);     // exactly the two live slabs
    }
    CHECK(b.reserve_calls == 1);
    CHECK(b.live.size() == 2);
    CHECK(b.bad_release_refs == false);
    CHECK(b.stride_mismatch == false);
}

// ─────────────────────────────────────────────────────────────────────────────
// 11. lifecycle: shutdown releases physical backings; re-init works
// ─────────────────────────────────────────────────────────────────────────────

// release_all() must evict cold slots and release every backing.
static bool cache2_ready_all() {
    mock_a a;
    slot_cache cache;
    if (!cache.init(make_cfg(slab_backend_kind::indirect_table, 8, 2, 0), make_ops_a(&a))) return false;
    if (!cache.acquire(0, 4, 400)) return false;
    if (!cache.acquire(4, 4, 400)) return false;
    for (int e = 0; e < 8; ++e) {
        if (!load_ready(cache, 100 + e).valid()) return false;
    }
    if (cache.capacity() != 8 || cache.n_slabs() != 2) return false;
    if (!cache.release_all()) return false;
    if (cache.capacity() != 0 || cache.n_slabs() != 0) return false;
    if (!a.live.empty() || a.live_bytes != 0) return false;
    if (cache.graph_generation() != 0) return false;
    return true;
}

static void test_lifecycle_shutdown() {
    SECTION("shutdown releases backings / re-init");
    mock_b b;
    b.capacity = 8;
    slot_cache cache;
    CHECK(cache.init(make_cfg(slab_backend_kind::fixed_va, 8, 2, 0), make_ops_b(&b)));
    CHECK(cache.acquire(0, 4, 400));
    CHECK(cache.acquire(4, 4, 400));
    CHECK(b.live.size() == 2);
    cache.shutdown();
    CHECK(!cache.initialized());
    CHECK(b.live.empty());
    CHECK(b.live_bytes == 0);
    CHECK(cache.capacity() == 0);
    CHECK(cache.n_slabs() == 0);

    // The same adapter can be re-initialized (reservation retained by mock B).
    CHECK(cache.init(make_cfg(slab_backend_kind::fixed_va, 8, 2, 0), make_ops_b(&b)));
    CHECK(cache.acquire(0, 4, 400));
    CHECK(b.va_by_first[0] == b.reserve_base);
    CHECK(b.reserve_calls == 1);
    CHECK(cache.graph_generation() == 0);

    // release_all(): evicts cold slots and releases every slab.
    CHECK(cache2_ready_all());
    // Destructor with live slabs goes through shutdown (mock sees the release).
    {
        slot_cache tmp;
        CHECK(tmp.init(make_cfg(slab_backend_kind::fixed_va, 8, 2, 0), make_ops_b(&b)));
        CHECK(tmp.acquire(4, 4, 400));
    }
    CHECK(b.live.size() == 1);   // only the one from `cache` remains

    // A referenced slab is never silently dropped at shutdown: it is counted as
    // a leak and left to the adapter/owner (Lead decision: refs are authoritative).
    {
        mock_a la;
        slot_cache leaky;
        CHECK(leaky.init(make_cfg(slab_backend_kind::indirect_table, 4, 1, 0), make_ops_a(&la)));
        CHECK(leaky.acquire(0, 4, 400));
        const load_token t = load_ready(leaky, 1);
        CHECK(t.valid());
        const ref_token r = leaky.add_ref(t.slot);
        CHECK(r.valid());
        // S0 S1: init refuses while a READY slot still holds a ref.
        CHECK(!leaky.table().can_init());
        leaky.shutdown();
        CHECK(leaky.stats().shutdown_leaks == 1);
        CHECK(la.live.size() == 1);               // backing intentionally not freed
        CHECK(!leaky.initialized());
        // shutdown() force-resets the table after a leak so a later init works,
        // and tokens minted before the reset stay invalid (new table id).
        CHECK(leaky.init(make_cfg(slab_backend_kind::indirect_table, 4, 1, 0), make_ops_a(&la)));
        CHECK(leaky.table().can_init());
        // The force-reset dropped the old binding: the new table starts empty, so a
        // fresh acquire is needed before loading.
        CHECK(!leaky.load(3).valid());
        CHECK(leaky.acquire(0, 4, 400));
        const load_token t_after = leaky.load(3);
        CHECK(t_after.valid());
        CHECK(!leaky.family_ready(t, FAM_DOWN));  // token from the old table
        CHECK(leaky.table_stats().token_mismatch >= 1);
        CHECK(leaky.load_failed(t_after));
    }
}

// ─────────────────────────────────────────────────────────────────────────────

int main() {
    {
        SECTION("mixed-layer expert identity survives cache load and lookup");
        mock_a a;
        slot_cache cache;
        CHECK(cache.init(make_cfg(slab_backend_kind::indirect_table, 11, 1, 0), make_ops_a(&a)));
        CHECK(cache.acquire(0, 11, 1100));
        for (int i = 0; i < 11; ++i) {
            const int64_t key = i < 8 ? layer_expert_key(0, i) : layer_expert_key(1, i - 8);
            CHECK(load_ready(cache, key).slot == i);
        }
        CHECK(cache.find_ready(layer_expert_key(0, 2)) == 2);
        CHECK(cache.find_ready(layer_expert_key(1, 2)) == 10);
    }

    test_config_validation();
    test_a_basic_holes();
    test_refs_single_source();
    test_epoch_and_abort();
    test_failure_rollback();
    test_binding_generation_count();
    test_b_fixed_va();
    test_release_min_working_set();
    test_cold_ordering();
    test_quarantine_and_tokens();
    test_release_window_r1();
    test_soak_a();
    test_soak_b();
    test_lifecycle_shutdown();

    if (g_failures == 0) {
        std::fprintf(stderr, "SLOT-CACHE: PASS (%d checks)\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "SLOT-CACHE: FAIL (%d/%d checks failed)\n", g_failures, g_checks);
    return 1;
}
