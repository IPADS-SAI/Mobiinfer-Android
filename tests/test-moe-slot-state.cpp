// S0 host test: A/B shared per-slot state machine (no backend, no HTP).
//
// Remediation coverage for S0-STATE-AUDIT S1-S10 / T1-T10 and verifier R1/R2:
//   S1  init() refuses with READY/LOADING/EVICTING/refs/io_refs, no mutation
//   S2  two-phase release: can_release_backing (dry-run) + commit after physical
//   R1  release window: begin/confirm/cancel, preferred/refill rejected, force recovery
//   R2  init requires backings_.empty() (and no live refs), no mutation on refusal
//   S3  epoch/table-checked refs: stale release cannot steal next generation
//   S4  quarantine/preferred backing: release window is not starved by demand loads
//   S5  add_io_ref rejects EVICTING
//   S6  capacity vs usable_slots vs stuck_evicting
//   S7  leaked io_ref: normal abort refuses + after_drain force recovers
//   S9  load_token carries table/expert identity
//   S10 add_ref refreshes last_use
//   plus T9 validate() after operations and T10 fixed-seed 1e5 randomized ops.
// Legacy coverage retained: bitmap holes/capacity, all states, family atomicity,
// K=1/2/4 release rules, failed-op no-mutation, 300+ cycles, cold ordering,
// abort_load/touch.
#include "../src/llama-moe-slot-state.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <random>
#include <string>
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
        std::fprintf(stderr, "FAIL %s:%d [%s] %s\n", __FILE__, __LINE__, g_case, #cond); \
        ++g_failures; \
    } \
} while (0)

#define CHECK_VALID(t) do { \
    const std::string _err = (t).validate(); \
    if (!_err.empty()) { \
        std::fprintf(stderr, "FAIL %s:%d [%s] validate: %s\n", __FILE__, __LINE__, g_case, _err.c_str()); \
        ++g_failures; \
    } \
} while (0)

static bool same_slot(const slot_info & a, const slot_info & b) {
    return a.expert == b.expert &&
           a.state == b.state &&
           a.backing_id == b.backing_id &&
           a.backing_offset == b.backing_offset &&
           a.content_epoch == b.content_epoch &&
           a.refs == b.refs &&
           a.io_refs == b.io_refs &&
           a.families == b.families &&
           a.last_use == b.last_use;
}

static bool same_stats(const slot_stats & a, const slot_stats & b) {
    return a.loads == b.loads &&
           a.loads_ready == b.loads_ready &&
           a.evictions == b.evictions &&
           a.evictions_done == b.evictions_done &&
           a.stale_completions == b.stale_completions &&
           a.loads_aborted == b.loads_aborted &&
           a.forced_aborts == b.forced_aborts &&
           a.abort_blocked_io == b.abort_blocked_io &&
           a.ref_stale == b.ref_stale &&
           a.ref_underflow == b.ref_underflow &&
           a.token_mismatch == b.token_mismatch &&
           a.abort_stale == b.abort_stale &&
           a.duplicate_family_completions == b.duplicate_family_completions &&
           a.release_refused == b.release_refused &&
           a.release_commit_refused == b.release_commit_refused &&
           a.release_forced == b.release_forced &&
           a.release_begin_refused == b.release_begin_refused &&
           a.release_cancel_refused == b.release_cancel_refused &&
           a.release_confirm_refused == b.release_confirm_refused &&
           a.release_force_refused == b.release_force_refused &&
           a.backing_released == b.backing_released;
}

struct table_snapshot {
    std::vector<slot_info> slots;
    int32_t capacity = 0;
    int32_t usable = 0;
    int32_t allocatable = 0;
    int32_t stuck = 0;
    int32_t loading_io = 0;
    int32_t free_slots = 0;
    int32_t n_slots = 0;
    slot_stats stats;
};

static table_snapshot snapshot(const slot_table & t) {
    table_snapshot s;
    s.slots = t.slots();
    s.capacity = t.capacity();
    s.usable = t.usable_slots();
    s.allocatable = t.allocatable_slots();
    s.stuck = t.stuck_evicting();
    s.loading_io = t.loading_with_io_refs();
    s.free_slots = t.free_slots();
    s.n_slots = t.n_slots();
    s.stats = t.stats();
    return s;
}

static bool same_layout(const slot_table & t, const table_snapshot & s) {
    if (t.capacity() != s.capacity || t.usable_slots() != s.usable ||
        t.allocatable_slots() != s.allocatable ||
        t.stuck_evicting() != s.stuck || t.loading_with_io_refs() != s.loading_io ||
        t.free_slots() != s.free_slots || t.n_slots() != s.n_slots) {
        return false;
    }
    const std::vector<slot_info> & now = t.slots();
    if (now.size() != s.slots.size()) return false;
    for (size_t i = 0; i < now.size(); ++i) {
        if (!same_slot(now[i], s.slots[i])) return false;
    }
    return true;
}

static bool same_table(const slot_table & t, const table_snapshot & s) {
    return same_layout(t, s) && same_stats(t.stats(), s.stats);
}

static bool ready_load_token(slot_table & t, load_token tok) {
    return t.complete_family(tok, FAM_GATE) &&
           t.complete_family(tok, FAM_UP) &&
           t.complete_family(tok, FAM_DOWN);
}

static bool load_ready(slot_table & t, int32_t expert, uint64_t now, load_token & out,
                       uint64_t preferred = slot_table::no_preferred_backing) {
    out = t.begin_load(expert, now, preferred);
    if (!out.valid()) return false;
    if (!ready_load_token(t, out)) return false;
    return t.get(out.slot).state == slot_state::READY;
}

static bool evict_finish(slot_table & t, int32_t slot) {
    return t.begin_evict(slot) && t.finish_evict(slot);
}

// can -> begin release window -> adapter physical success -> confirm -> commit.
static bool release_two_phase(slot_table & t, uint64_t backing_id) {
    if (!t.can_release_backing(backing_id)) return false;
    if (!t.begin_release_backing(backing_id)) return false;
    if (!t.confirm_physical_release(backing_id)) return false;
    return t.commit_release_backing(backing_id);
}

static bool candidates_are(const std::vector<int32_t> & got, std::initializer_list<int32_t> want) {
    return got.size() == want.size() && std::equal(got.begin(), got.end(), want.begin());
}

// ── S1: init() precondition and no-mutation-on-failure ──────────────────────
static void test_init_preconditions() {
    SECTION("S1 init() refuses live slots / refs, no mutation");
    slot_table t;
    CHECK(t.can_init()); // fresh table
    CHECK(t.init(8));
    CHECK(t.can_init());
    CHECK(t.bind_backing(1, 0, 4));
    CHECK(t.bind_backing(2, 4, 4));

    load_token r0;
    load_token l1;
    load_token r4;
    CHECK(load_ready(t, 10, 1, r0)); // slot 0 READY
    l1 = t.begin_load(11, 2); // slot 1 LOADING
    CHECK(l1.valid() && l1.slot == 1);
    CHECK(load_ready(t, 12, 3, r4, 2)); // slot 4 READY (preferred backing 2)
    ref_token ref_ready = t.add_ref(r0.slot, 4);
    ref_token ref_loading = t.add_io_ref(l1.slot);
    CHECK(ref_ready.valid());
    CHECK(ref_loading.valid());

    CHECK(!t.can_init()); // READY + refs + LOADING + io_refs
    table_snapshot before = snapshot(t);
    CHECK(!t.init(4));
    CHECK(same_table(t, before));
    CHECK(t.n_slots() == 8);
    CHECK(!t.init(8, (uint8_t) 0x80));
    CHECK(same_table(t, before));

    // Drain: refs first, then abort LOADING, then evict READY slots.
    CHECK(t.release_ref(ref_ready));
    CHECK(t.release_io_ref(ref_loading));
    CHECK(t.abort_load(l1));
    CHECK(evict_finish(t, r0.slot));
    CHECK(evict_finish(t, r4.slot));
    // R2: slots are EMPTY but backings 1/2 are still bound -> init must refuse.
    CHECK(!t.can_init());
    table_snapshot still_bound = snapshot(t);
    CHECK(!t.init(8));
    CHECK(same_table(t, still_bound));
    CHECK(release_two_phase(t, 1));
    CHECK(release_two_phase(t, 2));
    CHECK(t.can_init()); // no slots, no backings
    const slot_stats stats_before_init = t.stats();
    CHECK(t.init(8));
    CHECK(t.n_slots() == 8 && t.capacity() == 0 && t.free_slots() == 0);
    CHECK(same_stats(t.stats(), stats_before_init)); // R8 stats preserved
    for (int32_t i = 0; i < 8; ++i) CHECK(t.get(i).state == slot_state::UNBACKED);
    CHECK_VALID(t);

    // EVICTING blocks; a bound EMPTY backing also blocks init (R2).
    CHECK(t.bind_backing(3, 0, 2));
    CHECK(!t.can_init()); // backing bound even though slots EMPTY
    CHECK(t.begin_evict(0));
    table_snapshot ev = snapshot(t);
    CHECK(!t.init(2));
    CHECK(same_table(t, ev));
    CHECK(t.finish_evict(0));
    CHECK(t.free_slots() == 2);
    CHECK(!t.can_init()); // still bound
    CHECK(release_two_phase(t, 3));
    CHECK(t.can_init());
    CHECK(t.init(2));
    CHECK(t.capacity() == 0 && t.n_slots() == 2);
    CHECK_VALID(t);
}

// ── bitmap holes / capacity = valid slots ──────────────────────────────────
static void test_bitmap_holes_capacity() {
    SECTION("bitmap holes / capacity = valid slots");
    slot_table t;
    CHECK(t.init(16));
    CHECK(t.valid());
    CHECK(t.n_slots() == 16);
    CHECK(t.capacity() == 0);
    CHECK(t.free_slots() == 0);
    CHECK(t.usable_slots() == 0);
    for (int32_t i = 0; i < 16; ++i) {
        const slot_info s = t.get(i);
        CHECK(s.state == slot_state::UNBACKED);
        CHECK(s.expert < 0);
        CHECK(s.backing_id == 0 && s.backing_offset == 0);
    }

    CHECK(!t.bind_backing(0, 0, 1)); // R7: 0 is the UNBACKED sentinel
    CHECK(!t.bind_backing(1, 0, 0));
    CHECK(!t.bind_backing(1, -1, 1));
    CHECK(!t.bind_backing(1, 16, 1));
    CHECK(!t.bind_backing(1, 15, 2));
    CHECK(!t.bind_backing(1, 0, 17));
    CHECK(!t.bind_backing(1, 2147483646, 4));
    CHECK(t.capacity() == 0 && t.free_slots() == 0);
    CHECK_VALID(t);

    CHECK(t.bind_backing(1, 0, 2));
    CHECK(t.bind_backing(2, 5, 2));
    CHECK(t.bind_backing(3, 10, 4));
    CHECK(t.capacity() == 8);
    CHECK(t.free_slots() == 8);

    const int32_t bound[8] = { 0, 1, 5, 6, 10, 11, 12, 13 };
    const uint64_t bid[8]  = { 1, 1, 2, 2, 3, 3, 3, 3 };
    const uint32_t off[8]  = { 0, 1, 0, 1, 0, 1, 2, 3 };
    for (int k = 0; k < 8; ++k) {
        const slot_info s = t.get(bound[k]);
        CHECK(s.state == slot_state::EMPTY);
        CHECK(s.backing_id == bid[k]);
        CHECK(s.backing_offset == off[k]);
        CHECK(s.expert < 0);
    }
    const int32_t holes[8] = { 2, 3, 4, 7, 8, 9, 14, 15 };
    for (int k = 0; k < 8; ++k) {
        CHECK(t.get(holes[k]).state == slot_state::UNBACKED);
        CHECK(t.get(holes[k]).backing_id == 0);
    }

    const table_snapshot before = snapshot(t);
    CHECK(!t.bind_backing(2, 2, 1));
    CHECK(!t.bind_backing(4, 1, 2));
    CHECK(!t.bind_backing(4, 4, 2));
    CHECK(!t.bind_backing(4, 9, 2));
    CHECK(same_table(t, before));

    for (int k = 0; k < 8; ++k) {
        load_token tok = t.begin_load(100 + k, (uint64_t) (10 + k));
        CHECK(tok.valid());
        CHECK(tok.slot == bound[k]);
        CHECK(tok.expert == 100 + k);
        CHECK(t.get(bound[k]).state == slot_state::LOADING);
        CHECK(t.complete_load(tok, FAM_ALL));
        CHECK(t.get(bound[k]).state == slot_state::READY);
        CHECK(t.find_ready(100 + k) == bound[k]);
    }
    CHECK(t.capacity() == 8 && t.free_slots() == 0);
    CHECK(t.usable_slots() == 8);
    CHECK(!t.begin_load(999, 99).valid());
    CHECK_VALID(t);

    CHECK(evict_finish(t, 5));
    CHECK(t.get(5).state == slot_state::EMPTY);
    CHECK(t.get(5).backing_id == 2 && t.get(5).backing_offset == 0);
    CHECK(t.free_slots() == 1);
    load_token reuse = t.begin_load(500, 77);
    CHECK(reuse.valid());
    CHECK(reuse.slot == 5);
    CHECK(t.get(5).backing_id == 2 && t.get(5).backing_offset == 0);
    CHECK(t.complete_load(reuse, FAM_ALL));

    CHECK(evict_finish(t, 0));
    CHECK(evict_finish(t, 1));
    CHECK(t.unbind_backing(1));
    CHECK(t.capacity() == 6 && t.free_slots() == 0);
    CHECK(t.get(0).state == slot_state::UNBACKED);
    CHECK(!t.unbind_backing(1));

    CHECK(!t.can_release_backing(2)); // slot 6 still READY
    const table_snapshot failed = snapshot(t);
    CHECK(!t.commit_release_backing(2));
    CHECK(same_layout(t, failed));
    CHECK(t.stats().release_commit_refused == failed.stats.release_commit_refused + 1);
    CHECK(evict_finish(t, 5));
    CHECK(!t.can_release_backing(2));
    CHECK(evict_finish(t, 6));
    CHECK(t.can_release_backing(2)); // both EMPTY now
    CHECK(release_two_phase(t, 2));
    CHECK(t.capacity() == 4 && t.free_slots() == 0);
    CHECK(t.get(5).state == slot_state::UNBACKED && t.get(6).state == slot_state::UNBACKED);
    CHECK(!t.can_release_backing(2));
    for (int k = 4; k < 8; ++k) {
        CHECK(t.get(bound[k]).state == slot_state::READY);
        CHECK(t.get(bound[k]).backing_id == 3);
        CHECK(t.find_ready(100 + k) == bound[k]);
    }
    CHECK_VALID(t);
}

// ── all states and legal/illegal transitions ───────────────────────────────
static void test_state_transitions() {
    SECTION("UNBACKED -> EMPTY -> LOADING -> READY -> EVICTING -> EMPTY");
    CHECK(std::strcmp(slot_table::state_name(slot_state::UNBACKED), "UNBACKED") == 0);
    CHECK(std::strcmp(slot_table::state_name(slot_state::EMPTY), "EMPTY") == 0);
    CHECK(std::strcmp(slot_table::state_name(slot_state::LOADING), "LOADING") == 0);
    CHECK(std::strcmp(slot_table::state_name(slot_state::READY), "READY") == 0);
    CHECK(std::strcmp(slot_table::state_name(slot_state::EVICTING), "EVICTING") == 0);
    CHECK(std::strcmp(slot_table::state_name(static_cast<slot_state>(99)), "?") == 0);

    slot_table t;
    CHECK(t.init(4));
    CHECK(t.bind_backing(1, 0, 4));
    CHECK(t.capacity() == 4 && t.free_slots() == 4 && t.usable_slots() == 4);

    CHECK(t.begin_evict(0));
    CHECK(t.get(0).state == slot_state::EVICTING);
    CHECK(t.capacity() == 4);
    CHECK(t.usable_slots() == 3);
    CHECK(t.stuck_evicting() == 1);
    CHECK(t.free_slots() == 3);
    CHECK(t.finish_evict(0));
    CHECK(t.get(0).state == slot_state::EMPTY);
    CHECK(t.get(0).backing_id == 1 && t.get(0).backing_offset == 0);
    CHECK(t.free_slots() == 4 && t.usable_slots() == 4 && t.stuck_evicting() == 0);
    CHECK(!t.finish_evict(0));

    const load_token tok = t.begin_load(42, 5);
    CHECK(tok.valid());
    CHECK(tok.slot == 0);
    CHECK(tok.epoch > 0);
    CHECK(tok.expert == 42);
    const slot_info s = t.get(0);
    CHECK(s.state == slot_state::LOADING);
    CHECK(s.expert == 42);
    CHECK(s.backing_id == 1 && s.backing_offset == 0);
    CHECK(s.refs == 0 && s.io_refs == 0);
    CHECK(s.families == 0);
    CHECK(s.last_use == 5);
    CHECK(s.content_epoch == tok.epoch);
    CHECK(t.free_slots() == 3);
    CHECK(t.find_ready(42) == -1);
    CHECK_VALID(t);

    const table_snapshot one_loading = snapshot(t);
    CHECK(!t.begin_load(42, 6).valid()); // duplicate LOADING expert
    CHECK(same_table(t, one_loading));
    const table_snapshot loading_snap = snapshot(t);
    CHECK(!t.complete_family(tok, 0));
    CHECK(!t.complete_family(tok, (uint8_t) 0x80));
    CHECK(same_table(t, loading_snap));

    CHECK(t.complete_family(tok, FAM_GATE));
    CHECK(t.get(0).state == slot_state::LOADING);
    CHECK(t.get(0).families == FAM_GATE);
    CHECK(t.find_ready(42) == -1);
    CHECK(t.complete_family(tok, FAM_UP));
    CHECK(t.get(0).state == slot_state::LOADING);
    CHECK(t.get(0).families == (FAM_GATE | FAM_UP));
    CHECK(t.complete_family(tok, FAM_UP)); // duplicate bit
    CHECK(t.stats().duplicate_family_completions == 1);
    CHECK(t.complete_family(tok, FAM_DOWN));
    CHECK(t.get(0).state == slot_state::READY);
    CHECK(t.get(0).families == FAM_ALL);
    CHECK(t.find_ready(42) == 0);
    CHECK(t.stats().loads_ready == 1);
    CHECK_VALID(t);

    const uint64_t stale_ready = t.stats().stale_completions;
    CHECK(!t.complete_family(tok, FAM_ALL)); // duplicate READY, not stale
    CHECK(t.stats().stale_completions == stale_ready);
    CHECK(!t.begin_load(42, 7).valid()); // duplicate READY expert

    ref_token ref = t.add_ref(0, 100);
    CHECK(ref.valid());
    CHECK(t.get(0).last_use == 100);
    CHECK(!t.begin_evict(0));
    CHECK(!t.unbind_backing(1));
    CHECK(!t.can_release_backing(1));
    CHECK(t.release_ref(ref));
    CHECK(!t.release_ref(ref)); // underflow
    CHECK(t.stats().ref_underflow == 1);

    CHECK(t.begin_evict(0));
    CHECK(t.get(0).state == slot_state::EVICTING);
    CHECK(t.get(0).expert < 0);
    CHECK(t.get(0).families == 0);
    CHECK(t.stuck_evicting() == 1 && t.usable_slots() == 3);
    CHECK(t.get(0).backing_id == 1 && t.get(0).backing_offset == 0);
    CHECK(t.find_ready(42) == -1);
    CHECK(t.finish_evict(0));
    CHECK(t.get(0).state == slot_state::EMPTY);
    CHECK(t.stuck_evicting() == 0 && t.usable_slots() == 4);

    const load_token tok2 = t.begin_load(43, 6);
    CHECK(tok2.valid() && tok2.slot == 0);
    CHECK(!t.begin_evict(0));
    CHECK(!t.add_ref(0).valid());
    ref_token tok2_io = t.add_io_ref(0);
    CHECK(tok2_io.valid());
    CHECK(t.complete_load(tok2));
    CHECK(t.get(0).state == slot_state::READY);
    CHECK(!t.begin_evict(0)); // io_ref still held
    CHECK(t.release_io_ref(tok2_io));
    CHECK(evict_finish(t, 0));
    CHECK(!t.add_ref(0).valid());
    CHECK(!t.add_io_ref(0).valid());
    CHECK(!t.release_ref(ref)); // stale/underflow: token epoch is old
    CHECK(!t.complete_family(tok2, FAM_ALL));
    CHECK(t.stats().stale_completions == stale_ready + 1);
    CHECK_VALID(t);

    CHECK(t.unbind_backing(1));
    CHECK(t.capacity() == 0 && t.free_slots() == 0);
    CHECK(!t.unbind_backing(1));
    CHECK(!t.can_release_backing(1));
    CHECK(t.bind_backing(1, 0, 4));
    CHECK_VALID(t);
}

// ── family transaction: no READY/mapping before every required family ──────
static void test_family_atomic() {
    SECTION("family-atomic readiness (gate/up/down)");
    slot_table t;
    CHECK(t.init(4));
    CHECK(t.bind_backing(1, 0, 4));

    const load_token tok = t.begin_load(7, 1);
    CHECK(tok.valid());
    CHECK(t.find_ready(7) == -1);
    CHECK(!t.add_ref(tok.slot).valid());
    CHECK(t.complete_family(tok, FAM_GATE));
    CHECK(t.get(tok.slot).state == slot_state::LOADING);
    CHECK(t.get(tok.slot).families == FAM_GATE);
    CHECK(t.find_ready(7) == -1);
    CHECK(t.complete_family(tok, FAM_DOWN));
    CHECK(t.get(tok.slot).state == slot_state::LOADING);
    CHECK(t.find_ready(7) == -1);
    CHECK(t.complete_family(tok, FAM_UP));
    CHECK(t.get(tok.slot).state == slot_state::READY);
    CHECK(t.get(tok.slot).families == FAM_ALL);
    CHECK(t.find_ready(7) == tok.slot);
    CHECK(t.stats().loads_ready == 1);
    CHECK(!t.complete_family(tok, FAM_ALL));
    CHECK_VALID(t);

    slot_table t2;
    CHECK(t2.init(2, FAM_GATE | FAM_UP));
    CHECK(t2.bind_backing(2, 0, 2));
    const load_token tok2 = t2.begin_load(8, 2);
    CHECK(tok2.valid());
    CHECK(t2.complete_family(tok2, FAM_DOWN));
    CHECK(t2.get(tok2.slot).state == slot_state::LOADING);
    CHECK(t2.find_ready(8) == -1);
    CHECK(t2.complete_family(tok2, FAM_GATE));
    CHECK(t2.get(tok2.slot).state == slot_state::LOADING);
    CHECK(t2.complete_family(tok2, FAM_UP));
    CHECK(t2.get(tok2.slot).state == slot_state::READY);
    CHECK(t2.find_ready(8) == tok2.slot);
    CHECK(!t2.complete_family(tok2, FAM_DOWN));

    slot_table t3;
    CHECK(t3.init(2, 0));
    CHECK(t3.bind_backing(3, 0, 2));
    const load_token tok3 = t3.begin_load(9, 3);
    CHECK(tok3.valid());
    CHECK(t3.complete_family(tok3, FAM_GATE));
    CHECK(t3.complete_family(tok3, FAM_UP));
    CHECK(t3.get(tok3.slot).state == slot_state::LOADING);
    CHECK(t3.find_ready(9) == -1);
    CHECK(t3.complete_family(tok3, FAM_DOWN));
    CHECK(t3.get(tok3.slot).state == slot_state::READY);

    slot_table t4;
    CHECK(t4.init(2));
    CHECK(t4.bind_backing(4, 0, 2));
    const load_token tok4 = t4.begin_load(10, 4);
    CHECK(tok4.valid());
    CHECK(t4.complete_load(tok4, FAM_ALL));
    CHECK(t4.get(tok4.slot).state == slot_state::READY);
    CHECK(t4.find_ready(10) == tok4.slot);
    CHECK_VALID(t4);
}

// ── S3/S5/S10: epoch-checked refs, EVICTING rejection, LRU touch ───────────
static void test_refs_epoch_guards() {
    SECTION("S3/S5/S10 refs epoch + io_ref EVICTING + last_use");
    slot_table t;
    CHECK(t.init(4));
    CHECK(t.bind_backing(1, 0, 4));

    load_token tok;
    CHECK(load_ready(t, 50, 10, tok));
    ref_token r1 = t.add_ref(tok.slot, 100);
    CHECK(r1.valid());
    CHECK(t.get(tok.slot).refs == 1);
    CHECK(t.get(tok.slot).last_use == 100); // S10 explicit clock
    ref_token r2 = t.add_ref(tok.slot); // S10 logical bump
    CHECK(r2.valid());
    CHECK(t.get(tok.slot).refs == 2);
    CHECK(t.get(tok.slot).last_use == 101);
    CHECK(!t.begin_evict(tok.slot));
    CHECK(!t.can_release_backing(1));
    CHECK(!t.unbind_backing(1));
    CHECK(t.release_ref(r1));
    CHECK(t.release_ref(r2));
    CHECK(t.get(tok.slot).refs == 0);
    CHECK(!t.release_ref(r1)); // underflow (same generation)
    CHECK(t.stats().ref_underflow == 1);

    // S3 ABA: old-generation ref token must not steal the next generation.
    ref_token old = t.add_ref(tok.slot, 110);
    CHECK(old.valid());
    CHECK(t.release_ref(old));
    CHECK(evict_finish(t, tok.slot));
    load_token tok2;
    CHECK(load_ready(t, 51, 20, tok2, 1));
    CHECK(tok2.slot == tok.slot); // same physical slot
    ref_token cur = t.add_ref(tok2.slot, 120);
    CHECK(cur.valid());
    const uint64_t ref_stale = t.stats().ref_stale;
    CHECK(!t.release_ref(old));
    CHECK(t.stats().ref_stale == ref_stale + 1);
    CHECK(t.get(tok2.slot).refs == 1); // did not steal the new ref
    CHECK(t.release_ref(cur));
    CHECK_VALID(t);

    // Cross-table ref token rejected.
    slot_table u;
    CHECK(u.init(2));
    CHECK(u.bind_backing(2, 0, 2));
    load_token ut;
    CHECK(load_ready(u, 60, 1, ut));
    ref_token ur = u.add_ref(ut.slot, 2);
    CHECK(ur.valid());
    CHECK(!t.release_ref(ur));
    CHECK(t.stats().ref_stale == ref_stale + 2);
    CHECK(u.release_ref(ur));

    // S5: io_ref rejects EVICTING.
    CHECK(t.begin_evict(tok2.slot));
    CHECK(!t.add_io_ref(tok2.slot).valid());
    CHECK(t.get(tok2.slot).io_refs == 0);
    CHECK(t.finish_evict(tok2.slot));

    // io_refs on LOADING and READY; EVICTING already covered.
    load_token l = t.begin_load(70, 30);
    CHECK(l.valid());
    ref_token lio = t.add_io_ref(l.slot);
    CHECK(lio.valid());
    CHECK(t.loading_with_io_refs() == 1);
    CHECK(!t.begin_evict(l.slot));
    CHECK(t.release_io_ref(lio));
    CHECK(t.loading_with_io_refs() == 0);
    CHECK(t.complete_load(l));
    ref_token rio = t.add_io_ref(l.slot);
    CHECK(rio.valid());
    CHECK(!t.begin_evict(l.slot));
    CHECK(t.release_io_ref(rio));
    CHECK(t.begin_evict(l.slot));
    CHECK(t.finish_evict(l.slot));

    // Cross-table io token rejected.
    slot_table v;
    CHECK(v.init(2));
    CHECK(v.bind_backing(3, 0, 2));
    load_token vt;
    CHECK(load_ready(v, 80, 1, vt));
    ref_token vio = v.add_io_ref(vt.slot);
    CHECK(vio.valid());
    CHECK(!t.release_io_ref(vio));
    CHECK(v.release_io_ref(vio));
    CHECK_VALID(t);
}

// ── S9: load_token table/expert identity + stale ABA ───────────────────────
static void test_stale_aba_and_token_identity() {
    SECTION("S9 stale/table/expert token identity");
    slot_table t;
    CHECK(t.init(4));
    CHECK(t.bind_backing(1, 0, 4));

    load_token t1;
    CHECK(load_ready(t, 11, 10, t1));
    CHECK(evict_finish(t, t1.slot));

    const uint64_t stale0 = t.stats().stale_completions;
    const load_token t2 = t.begin_load(22, 20);
    CHECK(t2.valid());
    CHECK(t2.slot == t1.slot);
    CHECK(t2.epoch > t1.epoch);
    CHECK(t2.expert == 22);
    CHECK(!t.complete_family(t1, FAM_ALL));
    CHECK(t.stats().stale_completions == stale0 + 1);
    CHECK(ready_load_token(t, t2));
    CHECK(t.find_ready(22) == t2.slot);
    CHECK(t.find_ready(11) == -1);
    CHECK_VALID(t);

    // Wrong expert field with a matching epoch is a mismatch, not a stale token.
    load_token good_expert = t.begin_load(23, 30);
    CHECK(good_expert.valid());
    const uint64_t mism0 = t.stats().token_mismatch;
    load_token wrong_expert = good_expert;
    wrong_expert.expert = -1;
    CHECK(!t.complete_family(wrong_expert, FAM_GATE));
    CHECK(t.stats().token_mismatch == mism0 + 1);
    CHECK(t.abort_load(good_expert));

    // Cross-table token is rejected and counted as a mismatch.
    slot_table u;
    CHECK(u.init(2));
    CHECK(u.bind_backing(2, 0, 2));
    load_token ut = u.begin_load(30, 1);
    CHECK(ut.valid());
    CHECK(!t.complete_family(ut, FAM_ALL));
    CHECK(t.stats().token_mismatch == mism0 + 2);
    CHECK(!t.abort_load(ut));
    CHECK(u.abort_load(ut));
    CHECK_VALID(t);
    CHECK_VALID(u);

    // Release to UNBACKED invalidates tokens.
    load_token t3;
    CHECK(load_ready(t, 33, 40, t3));
    CHECK(evict_finish(t, t3.slot));
    // Evict t2's slot too so the backing is releasable.
    CHECK(evict_finish(t, t2.slot));
    CHECK(release_two_phase(t, 1));
    CHECK(t.capacity() == 0);
    const uint64_t stale1 = t.stats().stale_completions;
    CHECK(!t.complete_family(t3, FAM_ALL));
    CHECK(!t.complete_family(t2, FAM_ALL));
    CHECK(t.stats().stale_completions == stale1 + 2);
    CHECK(!t.complete_family(load_token{}, FAM_ALL));
    CHECK(t.stats().stale_completions == stale1 + 2);
    CHECK_VALID(t);

    // Re-init keeps table identity but epoch remains monotonic: old token stale.
    slot_table r;
    CHECK(r.init(2));
    CHECK(r.bind_backing(7, 0, 2));
    load_token r1;
    CHECK(load_ready(r, 44, 50, r1));
    CHECK(evict_finish(r, r1.slot));
    CHECK(!r.can_init()); // backing 7 still bound
    CHECK(release_two_phase(r, 7));
    CHECK(r.can_init());
    const slot_stats rstats = r.stats(); // R8: stats survive init
    CHECK(r.init(2));
    CHECK(same_stats(r.stats(), rstats));
    CHECK(r.bind_backing(7, 0, 2));
    const uint64_t stale2 = r.stats().stale_completions;
    const load_token r2 = r.begin_load(55, 60);
    CHECK(r2.valid());
    CHECK(r2.slot == r1.slot);
    CHECK(r2.epoch > r1.epoch);
    CHECK(!r.complete_family(r1, FAM_ALL));
    CHECK(r.stats().stale_completions == stale2 + 1);
    CHECK(ready_load_token(r, r2));
    CHECK_VALID(r);
}

// ── S2/R1: two-phase release window ────────────────────────────────────────
static void test_release_two_phase() {
    SECTION("S2/R1 release window + physical_done commit");
    slot_table t;
    CHECK(t.init(4));
    CHECK(t.bind_backing(10, 0, 2)); // A: target, EMPTY
    CHECK(t.bind_backing(11, 2, 2)); // B: retained, kept full
    load_token b0;
    load_token b1;
    CHECK(load_ready(t, 70, 1, b0, 11));
    CHECK(load_ready(t, 71, 2, b1, 11));
    CHECK(t.free_slots() == 2);
    CHECK(t.allocatable_slots() == 2); // both A slots

    CHECK(t.can_release_backing(10));
    const table_snapshot before = snapshot(t);
    // Adapter physical failure before begin: no state/stats change.
    CHECK(same_table(t, before));

    CHECK(t.begin_release_backing(10));
    CHECK(!t.begin_release_backing(10)); // invalid second begin is counted
    CHECK(t.stats().release_begin_refused == 1);
    CHECK(t.release_state(10) == backing_release_state::release_in_progress);
    CHECK(t.release_state(11) == backing_release_state::none);
    CHECK(t.usable_slots() == 4);        // A is still valid capacity (EMPTY+READY)
    CHECK(t.allocatable_slots() == 0);   // but no default allocation target (A frozen, B full)
    // Release window: default selection, preferred and evict/unbind are all frozen.
    CHECK(!t.begin_load(80, 3).valid());                  // B full, A frozen
    CHECK(!t.begin_load(81, 4, 10).valid());              // preferred A must fail
    CHECK(!t.begin_evict(0));
    CHECK(!t.unbind_backing(10));
    CHECK(t.can_release_backing(10)); // still allowed for retry
    const table_snapshot pending = snapshot(t);
    // Commit before adapter confirms physical success is an explicit failure.
    CHECK(!t.commit_release_backing(10));
    CHECK(t.stats().release_commit_refused == 1);
    CHECK(t.release_state(10) == backing_release_state::release_in_progress);
    CHECK(same_layout(t, pending));
    CHECK(!t.begin_load(82, 5, 10).valid());
    CHECK_VALID(t);

    // Adapter reports physical success, then commit completes.
    CHECK(t.confirm_physical_release(10));
    CHECK(!t.confirm_physical_release(10)); // invalid second confirm is counted
    CHECK(t.stats().release_confirm_refused == 1);
    CHECK(t.release_state(10) == backing_release_state::physical_done);
    CHECK(!t.begin_load(83, 6, 10).valid()); // still frozen until commit
    CHECK(t.commit_release_backing(10));
    CHECK(t.release_state(10) == backing_release_state::none);
    CHECK(t.capacity() == 2 && t.free_slots() == 0);
    CHECK(t.get(0).state == slot_state::UNBACKED && t.get(1).state == slot_state::UNBACKED);
    CHECK(t.stats().backing_released == 1);
    CHECK(!t.can_release_backing(10));
    CHECK(!t.commit_release_backing(10));
    CHECK(t.stats().release_commit_refused == 2);
    CHECK_VALID(t);

    // Physical failure path: cancel returns the backing to normal selection.
    CHECK(t.bind_backing(12, 0, 2));
    CHECK(t.begin_release_backing(12));
    CHECK(t.release_state(12) == backing_release_state::release_in_progress);
    CHECK(t.cancel_release_backing(12));
    CHECK(t.release_state(12) == backing_release_state::none);
    CHECK(!t.cancel_release_backing(12));
    CHECK(t.stats().release_cancel_refused == 1);
    load_token reload = t.begin_load(90, 7, 12);
    CHECK(reload.valid() && reload.slot == 0);
    CHECK(t.abort_load(reload));
    CHECK(!t.confirm_physical_release(12)); // not in progress after cancel

    // Physical success + recoverable commit failure: explicit state, force recovery.
    CHECK(t.begin_release_backing(12));
    CHECK(!t.commit_release_backing(12)); // physical not confirmed -> explicit failure
    CHECK(t.stats().release_commit_refused == 3);
    CHECK(t.release_state(12) == backing_release_state::release_in_progress);
    CHECK(!t.force_commit_release_backing(12)); // force is only physical_done
    CHECK(t.stats().release_force_refused == 1);
    CHECK(t.release_state(12) == backing_release_state::release_in_progress);
    CHECK(t.confirm_physical_release(12));
    CHECK(t.force_commit_release_backing(12)); // recovery path after physical_done
    CHECK(t.stats().release_forced == 1);
    CHECK(t.release_state(12) == backing_release_state::none);
    CHECK(t.get(0).state == slot_state::UNBACKED && t.get(1).state == slot_state::UNBACKED);
    CHECK(!t.force_commit_release_backing(12)); // unknown now

    // Normal physical_done then commit: force+assert path, never bound-to-freed.
    CHECK(t.bind_backing(13, 0, 2));
    CHECK(t.begin_release_backing(13));
    CHECK(t.confirm_physical_release(13));
    CHECK(t.commit_release_backing(13));
    CHECK(t.get(0).state == slot_state::UNBACKED);
    CHECK_VALID(t);

    // physical_done + forced recovery (e.g. caller lost the normal recovery path).
    CHECK(t.bind_backing(15, 0, 2));
    CHECK(t.begin_release_backing(15));
    CHECK(t.confirm_physical_release(15));
    CHECK(!t.cancel_release_backing(15)); // physical is already gone
    CHECK(t.force_commit_release_backing(15));
    CHECK(t.stats().release_forced == 2);
    CHECK(t.get(0).state == slot_state::UNBACKED);
    CHECK_VALID(t);

    // Legacy direct commit from release_state none is retired: it must fail and
    // keep the binding; the explicit begin/confirm window is the only path.
    CHECK(t.bind_backing(14, 0, 2));
    CHECK(t.can_release_backing(14));
    const uint64_t direct_refused = t.stats().release_commit_refused;
    CHECK(!t.commit_release_backing(14));
    CHECK(t.stats().release_commit_refused == direct_refused + 1);
    CHECK(t.release_state(14) == backing_release_state::none);
    CHECK(t.capacity() == 4);
    CHECK(t.begin_release_backing(14));
    CHECK(t.confirm_physical_release(14));
    CHECK(t.commit_release_backing(14));
    CHECK(t.stats().backing_released == 5);
    CHECK_VALID(t);

    // Unknown / already-committed releases are refused explicitly.
    CHECK(t.release_state(99) == backing_release_state::none);
    CHECK(!t.begin_release_backing(99));
    CHECK(!t.force_commit_release_backing(99));
    CHECK(!t.commit_release_backing(99));
    CHECK_VALID(t);
}

// ── R1: begin_release must refuse every non-releasable backing (N2) ────────
static void test_begin_release_refusals() {
    SECTION("begin_release refuses READY/LOADING/EVICTING/refs/io_refs");
    slot_table t;
    CHECK(t.init(2));
    CHECK(t.bind_backing(7, 0, 2));

    load_token r0;
    CHECK(load_ready(t, 1, 1, r0)); // slot 0 READY
    load_token l1 = t.begin_load(2, 2); // slot 1 LOADING
    CHECK(l1.valid() && l1.slot == 1);

    // READY + LOADING.
    table_snapshot s0 = snapshot(t);
    uint64_t refused = t.stats().release_refused;
    CHECK(!t.begin_release_backing(7));
    CHECK(t.release_state(7) == backing_release_state::none);
    CHECK(same_layout(t, s0));
    CHECK(t.stats().release_refused == refused + 1);
    CHECK_VALID(t);

    // refs on a READY slot.
    ref_token ref = t.add_ref(r0.slot, 3);
    CHECK(ref.valid());
    table_snapshot s1 = snapshot(t);
    CHECK(!t.begin_release_backing(7));
    CHECK(t.release_state(7) == backing_release_state::none);
    CHECK(same_layout(t, s1));
    CHECK(t.stats().release_refused == refused + 2);
    CHECK(t.release_ref(ref));
    CHECK_VALID(t);

    // io_refs on a LOADING slot.
    ref_token io = t.add_io_ref(l1.slot);
    CHECK(io.valid());
    table_snapshot s2 = snapshot(t);
    CHECK(!t.begin_release_backing(7));
    CHECK(t.release_state(7) == backing_release_state::none);
    CHECK(same_layout(t, s2));
    CHECK(t.stats().release_refused == refused + 3);
    CHECK(t.release_io_ref(io));
    CHECK(t.abort_load(l1));
    CHECK_VALID(t);

    // EVICTING slot.
    CHECK(t.begin_evict(1)); // EMPTY -> EVICTING
    table_snapshot s3 = snapshot(t);
    CHECK(!t.begin_release_backing(7));
    CHECK(t.release_state(7) == backing_release_state::none);
    CHECK(same_layout(t, s3));
    CHECK(t.stats().release_refused == refused + 4);
    CHECK(t.finish_evict(1));
    CHECK(t.free_slots() == 1);
    CHECK_VALID(t);

    // READY slot alone (slot 0 still READY).
    table_snapshot s4 = snapshot(t);
    CHECK(!t.begin_release_backing(7));
    CHECK(t.release_state(7) == backing_release_state::none);
    CHECK(same_layout(t, s4));
    CHECK(t.stats().release_refused == refused + 5);
    CHECK(evict_finish(t, r0.slot));

    // Now all EMPTY: begin succeeds; cancel restores none.
    CHECK(t.can_release_backing(7));
    CHECK(t.begin_release_backing(7));
    CHECK(t.release_state(7) == backing_release_state::release_in_progress);
    CHECK(t.cancel_release_backing(7));
    CHECK(t.release_state(7) == backing_release_state::none);
    CHECK(!t.begin_release_backing(99)); // unknown id
    CHECK(t.release_state(99) == backing_release_state::none);
    CHECK(t.stats().release_refused == refused + 6);
    CHECK_VALID(t);
}

// ── K=1/2/4 release rules ──────────────────────────────────────────────────
static void test_backing_release_k() {
    SECTION("backing K=1/2/4 release rules");
    slot_table t;
    CHECK(t.init(8));
    CHECK(t.bind_backing(10, 0, 1));
    CHECK(t.bind_backing(20, 2, 2));
    CHECK(t.bind_backing(30, 4, 4));
    CHECK(t.capacity() == 7 && t.free_slots() == 7);

    const int32_t experts[7] = { 200, 201, 202, 203, 204, 205, 206 };
    const int32_t slots[7]   = { 0, 2, 3, 4, 5, 6, 7 };
    for (int i = 0; i < 7; ++i) {
        load_token tok;
        CHECK(load_ready(t, experts[i], (uint64_t) (100 + i), tok));
        CHECK(tok.slot == slots[i]);
    }
    CHECK(t.free_slots() == 0);

    table_snapshot snap = snapshot(t);
    CHECK(!t.can_release_backing(10));
    CHECK(!t.can_release_backing(20));
    CHECK(!t.can_release_backing(30));
    CHECK(!t.can_release_backing(99));
    CHECK(same_table(t, snap));

    CHECK(evict_finish(t, 0));
    CHECK(t.get(0).backing_id == 10 && t.get(0).backing_offset == 0);
    CHECK(release_two_phase(t, 10));
    CHECK(t.capacity() == 6 && t.free_slots() == 0);
    CHECK(t.get(0).state == slot_state::UNBACKED);
    CHECK(t.stats().backing_released == 1);

    CHECK(evict_finish(t, 2));
    table_snapshot k2 = snapshot(t);
    CHECK(!t.can_release_backing(20));
    CHECK(!t.commit_release_backing(20));
    CHECK(same_layout(t, k2));
    CHECK(t.stats().release_commit_refused == 1);
    CHECK(evict_finish(t, 3));
    CHECK(release_two_phase(t, 20));
    CHECK(t.capacity() == 4 && t.free_slots() == 0);
    CHECK(t.get(2).state == slot_state::UNBACKED && t.get(3).state == slot_state::UNBACKED);

    ref_token r4 = t.add_ref(4, 300);
    CHECK(r4.valid());
    CHECK(!t.can_release_backing(30));
    CHECK(t.release_ref(r4));
    CHECK(t.begin_evict(4));
    CHECK(t.begin_evict(5));
    CHECK(t.begin_evict(6));
    CHECK(t.begin_evict(7));
    table_snapshot evicting = snapshot(t);
    CHECK(!t.can_release_backing(30));
    CHECK(t.stuck_evicting() == 4);
    CHECK(t.usable_slots() == 0);
    CHECK(t.capacity() == 4);
    CHECK(same_table(t, evicting));
    CHECK(t.finish_evict(4));
    CHECK(t.finish_evict(5));
    CHECK(t.finish_evict(6));
    CHECK(t.finish_evict(7));
    CHECK(t.get(4).backing_id == 30 && t.get(4).backing_offset == 0);
    CHECK(t.get(7).backing_id == 30 && t.get(7).backing_offset == 3);
    CHECK(release_two_phase(t, 30));
    CHECK(t.capacity() == 0 && t.free_slots() == 0);
    CHECK(t.stats().backing_released == 3);

    slot_table u;
    CHECK(u.init(4));
    CHECK(u.bind_backing(40, 0, 4));
    CHECK(u.unbind_backing(40)); // all EMPTY
    CHECK(u.capacity() == 0 && u.free_slots() == 0);
    CHECK(!u.can_release_backing(40));
    CHECK(!u.unbind_backing(40));
    CHECK_VALID(t);
    CHECK_VALID(u);
}

// ── S4: quarantine / preferred backing prevents release starvation ─────────
static void test_quarantine_starvation() {
    SECTION("S4 quarantine/preferred backing vs demand starvation");
    slot_table t;
    CHECK(t.init(8));
    CHECK(t.bind_backing(10, 0, 2)); // target slab A
    CHECK(t.bind_backing(20, 2, 6)); // retained slab B

    for (int32_t i = 0; i < 8; ++i) {
        load_token tok;
        CHECK(load_ready(t, 100 + i, (uint64_t) (10 + i), tok));
        CHECK(tok.slot == i);
    }
    // Drain A and free two B slots so demand loads have somewhere else to go.
    CHECK(evict_finish(t, 0));
    CHECK(evict_finish(t, 1));
    CHECK(evict_finish(t, 2));
    CHECK(evict_finish(t, 3));
    CHECK(t.free_slots() == 4);
    CHECK(t.usable_slots() == 8);       // 4 EMPTY + 4 READY
    CHECK(t.allocatable_slots() == 4);  // all EMPTY slots currently allocatable
    CHECK(t.quarantine_backing(10));
    CHECK(t.allocatable_slots() == 2);  // A quarantined, B slots 2/3 remain
    CHECK(t.is_quarantined(10));
    CHECK(!t.is_quarantined(20));
    CHECK(t.quarantine_backing(10)); // idempotent
    CHECK(!t.quarantine_backing(99));

    // Demand loads keep arriving while A is being prepared for release: they
    // must never refill A's EMPTY slots.
    for (int32_t step = 0; step < 10; ++step) {
        load_token tok = t.begin_load(1000 + step, (uint64_t) (100 + step));
        CHECK(tok.valid());
        CHECK(tok.slot >= 2); // always B
        CHECK(t.get(tok.slot).backing_id == 20);
        CHECK(t.complete_load(tok));
        CHECK(evict_finish(t, tok.slot));
        CHECK(t.get(0).state == slot_state::EMPTY);
        CHECK(t.get(1).state == slot_state::EMPTY);
    }
    CHECK(release_two_phase(t, 10));
    CHECK(!t.is_quarantined(10)); // backing entry gone
    CHECK_VALID(t);

    // Preferred backing wins over the global lowest-EMPTY choice.
    slot_table p;
    CHECK(p.init(8));
    CHECK(p.bind_backing(1, 0, 2)); // lower indices
    CHECK(p.bind_backing(2, 2, 6));
    for (int32_t i = 0; i < 8; ++i) {
        load_token tok;
        CHECK(load_ready(p, 200 + i, (uint64_t) (1 + i), tok));
    }
    CHECK(evict_finish(p, 0));
    CHECK(evict_finish(p, 1));
    CHECK(evict_finish(p, 2));
    load_token def = p.begin_load(300, 50); // default: lowest EMPTY = slot 0
    CHECK(def.valid() && def.slot == 0);
    CHECK(p.abort_load(def));
    load_token pref = p.begin_load(301, 51, 2); // explicit preferred = slab 2
    CHECK(pref.valid() && pref.slot == 2);
    CHECK(p.abort_load(pref));
    CHECK(p.quarantine_backing(1));
    load_token q = p.begin_load(302, 52); // slot 0/1 quarantined -> slot 2
    CHECK(q.valid() && q.slot == 2);
    CHECK_VALID(p);

    // cancel keeps quarantine; explicit unquarantine is required to re-enable.
    slot_table z;
    CHECK(z.init(4));
    CHECK(z.bind_backing(1, 0, 2));
    CHECK(z.bind_backing(2, 2, 2));
    CHECK(z.quarantine_backing(1));
    CHECK(z.begin_release_backing(1)); // all EMPTY
    CHECK(z.cancel_release_backing(1));
    CHECK(z.is_quarantined(1)); // R-4: cancel does not clear quarantine
    load_token zq = z.begin_load(400, 1);
    CHECK(zq.valid() && zq.slot == 2); // default skips quarantined backing 1
    CHECK(z.abort_load(zq));
    CHECK(z.unquarantine_backing(1));
    load_token zu = z.begin_load(401, 2);
    CHECK(zu.valid() && zu.slot == 0);
    CHECK(z.abort_load(zu));
    CHECK_VALID(z);

    // preferred unknown/released ids fall back to global selection (not an error).
    slot_table w;
    CHECK(w.init(4));
    CHECK(w.bind_backing(1, 0, 2));
    CHECK(w.bind_backing(2, 2, 2));
    load_token wu = w.begin_load(402, 1, 999);
    CHECK(wu.valid() && wu.slot == 0); // unknown preferred -> global fallback
    CHECK(w.abort_load(wu));
    CHECK(release_two_phase(w, 1)); // all EMPTY
    load_token wr = w.begin_load(403, 2, 1); // released/unknown id -> global slot 2
    CHECK(wr.valid() && wr.slot == 2);
    CHECK(w.abort_load(wr));
    CHECK_VALID(w);
}

// ── S6/S7: capacity vs usable vs stuck EVICTING, io leak recovery ──────────
static void test_capacity_and_io_leak() {
    SECTION("S6/S7 usable/stuck counters + io_ref leak abort");
    slot_table t;
    CHECK(t.init(4));
    CHECK(t.bind_backing(1, 0, 4));
    CHECK(t.capacity() == 4 && t.usable_slots() == 4 && t.stuck_evicting() == 0);

    CHECK(t.begin_evict(0)); // EMPTY -> EVICTING
    CHECK(t.capacity() == 4);
    CHECK(t.usable_slots() == 3);
    CHECK(t.stuck_evicting() == 1);
    CHECK(t.free_slots() == 3);
    CHECK(t.finish_evict(0));
    CHECK(t.usable_slots() == 4 && t.stuck_evicting() == 0);

    load_token tok;
    CHECK(load_ready(t, 40, 1, tok));
    CHECK(t.begin_evict(tok.slot));
    CHECK(t.capacity() == 4);
    CHECK(t.usable_slots() == 3); // EMPTY slots 1..3 remain usable
    CHECK(t.stuck_evicting() == 1);
    CHECK_VALID(t);
    CHECK(t.finish_evict(tok.slot));

    // S7: normal abort refuses with a leaked io_ref; after_drain recovers.
    load_token load = t.begin_load(41, 2);
    CHECK(load.valid());
    ref_token io = t.add_io_ref(load.slot);
    CHECK(io.valid());
    CHECK(t.loading_with_io_refs() == 1);
    const table_snapshot before_abort = snapshot(t);
    CHECK(!t.abort_load(load));
    CHECK(t.stats().abort_blocked_io == 1);
    CHECK(same_layout(t, before_abort));
    CHECK(t.abort_load(load, abort_mode::after_drain));
    CHECK(t.stats().forced_aborts == 1);
    CHECK(t.stats().loads_aborted == 1);
    CHECK(t.loading_with_io_refs() == 0);
    CHECK(t.get(load.slot).state == slot_state::EMPTY);
    CHECK(t.get(load.slot).backing_id == 1);
    CHECK(t.free_slots() == 4);
    const uint64_t ref_stale = t.stats().ref_stale;
    CHECK(!t.release_io_ref(io)); // old token: forced abort invalidated it
    CHECK(t.stats().ref_stale == ref_stale + 1);
    const uint64_t abort_stale = t.stats().abort_stale;
    CHECK(!t.abort_load(load)); // already EMTPY: stale abort, no mutation
    CHECK(t.stats().abort_stale == abort_stale + 1);
    load_token again = t.begin_load(41, 3); // expert is loadable again
    CHECK(again.valid());
    CHECK(t.abort_load(again));
    CHECK(t.stats().loads_aborted == 2);
    CHECK_VALID(t);

    // Wrong table/expert abort token is a mismatch, not a mutation.
    slot_table u;
    CHECK(u.init(2));
    CHECK(u.bind_backing(2, 0, 2));
    load_token ut = u.begin_load(50, 1);
    CHECK(ut.valid());
    CHECK(!t.abort_load(ut));
    CHECK(t.stats().token_mismatch == 1);
    CHECK(u.abort_load(ut));
    CHECK_VALID(u);
}

// ── failed operations leave state unchanged ────────────────────────────────
static void test_failed_ops_unchanged() {
    SECTION("failed operations leave state unchanged");
    slot_table t;
    CHECK(t.init(6));
    CHECK(t.bind_backing(10, 0, 2));
    CHECK(t.bind_backing(11, 2, 2));
    CHECK(t.bind_backing(12, 4, 2));

    load_token r0;
    load_token r1;
    CHECK(load_ready(t, 1, 10, r0));       // slot 0, backing 10
    CHECK(load_ready(t, 2, 11, r1, 11));   // slot 2, backing 11
    CHECK(t.add_ref(r0.slot, 12).valid());
    ref_token io = t.add_io_ref(r1.slot);
    CHECK(io.valid());
    CHECK(t.capacity() == 6 && t.free_slots() == 4);

    const table_snapshot base = snapshot(t);
    CHECK(!t.can_release_backing(10));
    CHECK(!t.can_release_backing(11));
    CHECK(!t.can_release_backing(99));
    CHECK(!t.unbind_backing(10));
    CHECK(!t.unbind_backing(99));
    CHECK(!t.bind_backing(13, 1, 2));
    CHECK(!t.bind_backing(10, 4, 2));
    CHECK(!t.bind_backing(13, 5, 2));
    CHECK(!t.bind_backing(13, 5, 0));
    CHECK(same_table(t, base));

    load_token q2;
    load_token q3;
    load_token q4;
    load_token q5;
    CHECK(load_ready(t, 3, 12, q2));
    CHECK(load_ready(t, 4, 13, q3));
    CHECK(load_ready(t, 5, 14, q4));
    CHECK(load_ready(t, 6, 15, q5));
    CHECK(t.free_slots() == 0);
    const table_snapshot full = snapshot(t);
    CHECK(!t.begin_load(7, 16).valid());
    CHECK(!t.bind_backing(14, 0, 1));
    CHECK(!t.begin_evict(r0.slot));
    CHECK(!t.begin_evict(r1.slot));
    CHECK(!t.finish_evict(r0.slot));
    CHECK(same_table(t, full));
    CHECK_VALID(t);
}

// ── 300+ bind/load/evict/release cycles: exact stats, no drift ─────────────
static void test_cycles_300() {
    SECTION("300+ bind/load/evict/release cycles");
    slot_table t;
    CHECK(t.init(8));
    CHECK(t.bind_backing(1, 4, 4)); // baseline backing, kept EMPTY
    const slot_stats base = t.stats();
    CHECK(t.capacity() == 4 && t.free_slots() == 4);

    for (int32_t r = 0; r < 300; ++r) {
        const uint64_t bid = 1000 + (uint64_t) r;
        CHECK(t.bind_backing(bid, 0, 4));
        load_token toks[4];
        for (int32_t i = 0; i < 4; ++i) {
            load_token tok = t.begin_load(10000 + r * 4 + i, (uint64_t) (1000 + r * 4 + i));
            CHECK(tok.valid());
            CHECK(tok.slot == i);
            CHECK(tok.expert == 10000 + r * 4 + i);
            CHECK(t.get(i).backing_id == bid);
            CHECK(t.get(i).backing_offset == (uint32_t) i);
            CHECK(t.complete_family(tok, FAM_GATE));
            CHECK(t.complete_family(tok, FAM_UP));
            CHECK(t.complete_family(tok, FAM_DOWN));
            CHECK(t.get(i).state == slot_state::READY);
            CHECK(t.find_ready(10000 + r * 4 + i) == i);
            toks[i] = tok;
        }
        for (int32_t i = 0; i < 4; ++i) {
            CHECK(t.begin_evict(i));
            CHECK(t.get(i).backing_id == bid);
            CHECK(t.finish_evict(i));
        }
        CHECK(t.capacity() == 8);
        CHECK(t.free_slots() == 8);
        CHECK(release_two_phase(t, bid));
        CHECK(t.capacity() == 4);
        CHECK(t.free_slots() == 4);
        for (int32_t i = 4; i < 8; ++i) {
            const slot_info s = t.get(i);
            CHECK(s.state == slot_state::EMPTY);
            CHECK(s.backing_id == 1);
            CHECK(s.backing_offset == (uint32_t) (i - 4));
            CHECK(s.expert < 0);
        }
        for (int32_t i = 0; i < 4; ++i) {
            CHECK(t.get(i).state == slot_state::UNBACKED);
            CHECK(t.find_ready(10000 + r * 4 + i) == -1);
        }
        CHECK_VALID(t);
    }

    CHECK(t.stats().loads == base.loads + 300 * 4);
    CHECK(t.stats().loads_ready == base.loads_ready + 300 * 4);
    CHECK(t.stats().evictions == base.evictions + 300 * 4);
    CHECK(t.stats().evictions_done == base.evictions_done + 300 * 4);
    CHECK(t.stats().backing_released == base.backing_released + 300);
    CHECK(t.stats().stale_completions == base.stale_completions);
    CHECK(t.capacity() == 4 && t.free_slots() == 4 && t.n_slots() == 8);

    for (int32_t i = 4; i < 8; ++i) {
        CHECK(evict_finish(t, i));
        CHECK(t.get(i).backing_id == 1);
    }
    CHECK(t.free_slots() == 4); // EMPTY -> EVICTING -> EMPTY is neutral
    CHECK(release_two_phase(t, 1));
    CHECK(t.capacity() == 0 && t.free_slots() == 0);
    CHECK(t.stats().backing_released == base.backing_released + 301);
    for (int32_t i = 0; i < 8; ++i) {
        CHECK(t.get(i).state == slot_state::UNBACKED);
        CHECK(t.get(i).backing_id == 0);
    }
    CHECK_VALID(t);
}

// ── evict_candidates cold ordering + ref/io/non-READY exclusion ────────────
static void test_evict_ordering() {
    SECTION("evict_candidates cold ordering + add_ref touch");
    slot_table t;
    CHECK(t.init(6));
    CHECK(t.bind_backing(1, 0, 6));

    const uint64_t nows[6] = { 50, 10, 30, 10, 40, 20 };
    for (int32_t i = 0; i < 6; ++i) {
        load_token tok;
        CHECK(load_ready(t, 100 + i, nows[i], tok));
        CHECK(tok.slot == i);
    }
    CHECK(candidates_are(t.evict_candidates(6), { 1, 3, 5, 2, 4, 0 }));
    CHECK(candidates_are(t.evict_candidates(100), { 1, 3, 5, 2, 4, 0 }));
    CHECK(candidates_are(t.evict_candidates(2), { 1, 3 }));
    CHECK(t.evict_candidates(0).empty());
    const uint64_t last0 = t.get(0).last_use;
    CHECK(t.touch(0, 0)); // R6: now==0 bumps monotonically, does not write 0
    CHECK(t.get(0).last_use == last0 + 1);
    CHECK(candidates_are(t.evict_candidates(6), { 1, 3, 5, 2, 4, 0 }));
    CHECK_VALID(t);

    const table_snapshot before = snapshot(t);
    CHECK(candidates_are(t.evict_candidates(6), { 1, 3, 5, 2, 4, 0 }));
    CHECK(same_table(t, before));

    ref_token r1 = t.add_ref(1, 200); // S10 also refreshes last_use
    CHECK(r1.valid());
    CHECK(candidates_are(t.evict_candidates(6), { 3, 5, 2, 4, 0 }));
    ref_token io = t.add_io_ref(3);
    CHECK(io.valid());
    CHECK(candidates_are(t.evict_candidates(6), { 5, 2, 4, 0 }));
    CHECK(t.release_ref(r1));
    CHECK(t.release_io_ref(io));
    CHECK(candidates_are(t.evict_candidates(6), { 3, 5, 2, 4, 0, 1 }));

    CHECK(t.begin_evict(3));
    CHECK(candidates_are(t.evict_candidates(6), { 5, 2, 4, 0, 1 }));
    CHECK(t.finish_evict(3));
    CHECK(candidates_are(t.evict_candidates(6), { 5, 2, 4, 0, 1 }));
    const load_token l = t.begin_load(200, 60);
    CHECK(l.valid() && l.slot == 3);
    CHECK(candidates_are(t.evict_candidates(6), { 5, 2, 4, 0, 1 }));
    CHECK(t.complete_load(l, FAM_ALL));
    CHECK(candidates_are(t.evict_candidates(6), { 5, 2, 4, 0, 3, 1 }));

    CHECK(t.touch(0, 300));
    CHECK(candidates_are(t.evict_candidates(6), { 5, 2, 4, 3, 1, 0 }));
    CHECK(!t.touch(-1, 1));
    CHECK(!t.touch(6, 1));
    CHECK_VALID(t);
}

// ── T10: fixed-seed randomized operation sequence with validate() ──────────
static void test_random_1e5() {
    SECTION("T10 fixed-seed randomized 1e5 operations");
    std::mt19937_64 rng(0xC0FFEE5EEDULL);
    slot_table t;
    CHECK(t.init(16));
    CHECK_VALID(t);

    std::vector<uint64_t> backings;
    std::vector<load_token> loads;
    std::vector<ref_token> refs;
    std::vector<ref_token> io_refs;
    uint64_t next_backing = 1;
    uint64_t now = 1;

    auto erase_id = [&](uint64_t id) {
        backings.erase(std::remove(backings.begin(), backings.end(), id), backings.end());
    };
    auto check_valid = [&](int step) {
        const std::string err = t.validate();
        if (!err.empty()) {
            std::fprintf(stderr, "FAIL %s:%d [%s] step %d validate: %s\n", __FILE__, __LINE__,
                         g_case, step, err.c_str());
            ++g_failures;
            return false;
        }
        return true;
    };

    for (int step = 0; step < 100000; ++step) {
        const uint32_t op = (uint32_t) (rng() % 15);
        switch (op) {
            case 0: { // bind (sometimes reuse an existing id to exercise failure)
                const uint64_t id = (rng() % 4 == 0 && !backings.empty())
                                    ? backings[(size_t) (rng() % backings.size())]
                                    : next_backing++;
                const int32_t first = (int32_t) (rng() % 16);
                const int32_t count = (int32_t) (1 + rng() % 4);
                if (t.bind_backing(id, first, count)) backings.push_back(id);
                break;
            }
            case 1: { // two-phase release, sometimes simulating physical failure
                if (backings.empty()) break;
                const uint64_t id = backings[(size_t) (rng() % backings.size())];
                if (!t.can_release_backing(id)) {
                    t.commit_release_backing(id); // refused path
                    break;
                }
                if (rng() % 4 == 0) break; // physical failed before begin: no commit
                if (!t.begin_release_backing(id)) break;
                if (rng() % 10 == 0) (void) t.begin_release_backing(id); // invalid second begin
                if (rng() % 5 == 0) { // physical failed after begin: cancel window
                    t.cancel_release_backing(id);
                    break;
                }
                if (rng() % 10 == 0) (void) t.force_commit_release_backing(id); // not physical_done
                if (!t.confirm_physical_release(id)) break;
                if (rng() % 10 == 0) (void) t.confirm_physical_release(id); // invalid second confirm
                if (rng() % 8 == 0) {
                    if (t.force_commit_release_backing(id)) { // recovery path
                        erase_id(id);
                        break;
                    }
                }
                if (t.commit_release_backing(id)) erase_id(id);
                break;
            }
            case 2: { // load, optionally with a preferred backing
                const uint64_t pref = (rng() % 3 == 0 && !backings.empty())
                                      ? backings[(size_t) (rng() % backings.size())]
                                      : slot_table::no_preferred_backing;
                const load_token tok = t.begin_load((int32_t) (rng() % 64), now++, pref);
                if (tok.valid() && loads.size() < 128) loads.push_back(tok);
                break;
            }
            case 3: { // complete one/random family
                if (loads.empty()) break;
                const size_t i = (size_t) (rng() % loads.size());
                const uint8_t fam = (uint8_t) (1u << (rng() % 3));
                t.complete_family(loads[i], fam);
                break;
            }
            case 4: { // abort normal or after_drain
                if (loads.empty()) break;
                const size_t i = (size_t) (rng() % loads.size());
                const abort_mode mode = (rng() % 2) ? abort_mode::normal : abort_mode::after_drain;
                t.abort_load(loads[i], mode);
                break;
            }
            case 5: { // begin evict a random slot
                t.begin_evict((int32_t) (rng() % 16));
                break;
            }
            case 6: { // finish evict a random slot
                t.finish_evict((int32_t) (rng() % 16));
                break;
            }
            case 7: { // add_ref
                const ref_token r = t.add_ref((int32_t) (rng() % 16), now++);
                if (r.valid() && refs.size() < 128) refs.push_back(r);
                break;
            }
            case 8: { // release_ref (possibly stale)
                if (refs.empty()) break;
                const size_t i = (size_t) (rng() % refs.size());
                t.release_ref(refs[i]);
                refs.erase(refs.begin() + (std::ptrdiff_t) i);
                break;
            }
            case 9: { // add_io_ref
                const ref_token r = t.add_io_ref((int32_t) (rng() % 16));
                if (r.valid() && io_refs.size() < 128) io_refs.push_back(r);
                break;
            }
            case 10: { // release_io_ref (possibly stale)
                if (io_refs.empty()) break;
                const size_t i = (size_t) (rng() % io_refs.size());
                t.release_io_ref(io_refs[i]);
                io_refs.erase(io_refs.begin() + (std::ptrdiff_t) i);
                break;
            }
            case 11: { // touch
                t.touch((int32_t) (rng() % 16), now++);
                break;
            }
            case 12: { // quarantine toggle
                if (backings.empty()) break;
                const uint64_t id = backings[(size_t) (rng() % backings.size())];
                if (t.is_quarantined(id)) t.unquarantine_backing(id);
                else t.quarantine_backing(id);
                break;
            }
            case 13: { // unbind if entirely EMPTY
                if (backings.empty()) break;
                const uint64_t id = backings[(size_t) (rng() % backings.size())];
                if (t.unbind_backing(id)) erase_id(id);
                break;
            }
            case 14: { // re-init only when S1 allows it
                if (!t.can_init()) {
                    (void) t.init(16); // must fail without mutation
                    break;
                }
                if (t.init(16)) {
                    backings.clear();
                    loads.clear();
                    refs.clear();
                    io_refs.clear();
                }
                break;
            }
        }
        if (loads.size() > 128) loads.resize(128);
        if (!check_valid(step)) return;
    }
    CHECK_VALID(t);
}

static void test_cross_layer_chunk() {
    SECTION("two layers resident in one eleven-slot backing");
    slot_table t;
    CHECK(t.init(11));
    CHECK(t.bind_backing(1, 0, 11));
    for (int slot = 0; slot < 11; ++slot) {
        const int layer = slot < 8 ? 0 : 1;
        const int expert = slot < 8 ? slot : slot - 8;
        auto token = t.begin_load(layer_expert_key(layer, expert));
        CHECK(token.slot == slot);
        if (!token.valid()) return;
        auto wrong = token;
        wrong.expert = layer_expert_key(1 - layer, expert);
        CHECK(!t.complete_family(wrong, FAM_ALL));
        CHECK(ready_load_token(t, token));
        CHECK(t.get(slot).backing_id == 1);
        CHECK(t.get(slot).backing_offset == uint32_t(slot));
    }
    CHECK(t.free_slots() == 0);
    for (int expert = 0; expert < 8; ++expert) {
        CHECK(t.find_ready(layer_expert_key(0, expert)) == expert);
    }
    for (int expert = 0; expert < 3; ++expert) {
        CHECK(t.find_ready(layer_expert_key(1, expert)) == expert + 8);
    }
    CHECK(evict_finish(t, 0));
    CHECK(t.find_ready(layer_expert_key(1, 0)) == 8);
    CHECK_VALID(t);
}

int main() {
    test_cross_layer_chunk();
    test_init_preconditions();
    test_bitmap_holes_capacity();
    test_state_transitions();
    test_family_atomic();
    test_refs_epoch_guards();
    test_stale_aba_and_token_identity();
    test_release_two_phase();
    test_begin_release_refusals();
    test_backing_release_k();
    test_quarantine_starvation();
    test_capacity_and_io_leak();
    test_failed_ops_unchanged();
    test_cycles_300();
    test_evict_ordering();
    test_random_1e5();

    std::fprintf(stderr, "MOE-SLOT-STATE %s (%d failure(s))\n",
                 g_failures == 0 ? "PASS" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 1;
}
