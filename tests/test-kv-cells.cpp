// Host C++ unit tests for compact llama_kv_cells:
//   1. Exact semantics of all operations (pos_set, pos_get, pos_in, ext_set/ext_get,
//      seq_add, seq_rm, seq_keep, seq_count, seq_has, seq_get, seq_pos_min/max,
//      pos_add, pos_div, reset_shift, cp, set, rm, reset, for_each_token_in).
//   2. Multi-sequence inline bitmask (0 <= seq_id < 64) + lazy overflow (seq_id = 64, 255, 1000, < 0).
//   3. Duplicate positions, cross-block (1024-cell) dirty recomputation, and prepare()-style rollback.
//   4. 50,000-op randomized differential fuzz test against a brute-force reference oracle.
//   5. 1M-cell (2 x 1,048,576) RSS footprint verification proving demand-grown zero-eager alloc
//      and < 64 MiB total RSS at 2 x 1M populated cells (with and without PLE ext_tok).

#include "../src/llama-kv-cells.h"

#include <algorithm>
#include <bitset>
#include <cstdint>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

namespace {

// Brute-force reference oracle implementing exact llama_kv_cells semantics for arbitrary seq_id.
struct ref_kv_cells {
    bool has_shift = false;
    std::vector<llama_pos>              pos;
    std::vector<llama_kv_cell_ext>      ext;
    std::vector<llama_pos>              shift;
    std::vector<std::set<llama_seq_id>> seq;
    std::set<uint32_t>                  used;
    std::map<llama_seq_id, std::map<llama_pos, int>> seq_pos;

    void resize(uint32_t n) {
        pos.assign(n, -1);
        ext.resize(n);
        for (auto & e : ext) {
            e.reset();
        }
        shift.assign(n, 0);
        seq.assign(n, {});
        used.clear();
        seq_pos.clear();
        has_shift = false;
    }

    void reset() {
        resize((uint32_t) pos.size());
    }

    void reset_shift() {
        has_shift = false;
        std::fill(shift.begin(), shift.end(), 0);
    }

    uint32_t size() const { return (uint32_t) pos.size(); }

    bool is_empty(uint32_t i) const { return pos[i] == -1; }

    uint32_t get_used() const { return (uint32_t) used.size(); }

    uint32_t used_min() const { return used.empty() ? 0 : *used.begin(); }

    uint32_t used_max_p1() const { return used.empty() ? 0 : *used.rbegin() + 1; }

    void sp_inc(llama_seq_id s, llama_pos p) {
        seq_pos[s][p]++;
    }

    void sp_dec(llama_seq_id s, llama_pos p) {
        auto & m = seq_pos[s];
        auto it = m.find(p);
        CHECK(it != m.end());
        if (--it->second == 0) {
            m.erase(it);
        }
    }

    void pos_set(uint32_t i, llama_pos p) {
        pos[i] = p;
        used.insert(i);
    }

    void ext_set(uint32_t i, llama_kv_cell_ext e) {
        ext[i] = e;
    }

    void seq_add(uint32_t i, llama_seq_id s) {
        seq[i].insert(s);
        sp_inc(s, pos[i]);
    }

    bool seq_rm(uint32_t i, llama_seq_id s) {
        seq[i].erase(s);
        sp_dec(s, pos[i]);
        if (seq[i].empty()) {
            pos[i] = -1;
            ext[i].reset();
            shift[i] = 0;
            used.erase(i);
            return true;
        }
        return false;
    }

    bool seq_keep(uint32_t i, llama_seq_id s) {
        if (pos[i] == -1) {
            return false;
        }
        if (seq[i].count(s) != 0) {
            for (llama_seq_id cur : seq[i]) {
                sp_dec(cur, pos[i]);
            }
            seq[i].clear();
            seq[i].insert(s);
            sp_inc(s, pos[i]);
            return false;
        }
        if (!seq[i].empty()) {
            for (llama_seq_id cur : seq[i]) {
                sp_dec(cur, pos[i]);
            }
            seq[i].clear();
            pos[i] = -1;
            ext[i].reset();
            shift[i] = 0;
            used.erase(i);
            return true;
        }
        return false;
    }

    void rm(uint32_t i) {
        for (llama_seq_id cur : seq[i]) {
            sp_dec(cur, pos[i]);
        }
        seq[i].clear();
        pos[i] = -1;
        ext[i].reset();
        shift[i] = 0;
        used.erase(i);
    }

    bool pos_add(uint32_t i, llama_pos d) {
        for (llama_seq_id cur : seq[i]) {
            sp_dec(cur, pos[i]);
        }
        pos[i]   += d;
        shift[i] += d;
        has_shift = true;
        if (pos[i] < 0) {
            seq[i].clear();
            pos[i] = -1;
            ext[i].reset();
            shift[i] = 0;
            used.erase(i);
            return true;
        }
        for (llama_seq_id cur : seq[i]) {
            sp_inc(cur, pos[i]);
        }
        return false;
    }

    void pos_div(uint32_t i, int d) {
        for (llama_seq_id cur : seq[i]) {
            sp_dec(cur, pos[i]);
        }
        const llama_pos p_old = pos[i];
        pos[i]   /= d;
        shift[i] += pos[i] - p_old; // shift accumulates (new - old), as in pos_add
        for (llama_seq_id cur : seq[i]) {
            sp_inc(cur, pos[i]);
        }
        has_shift = true;
    }

    llama_pos seq_pos_min(llama_seq_id s) const {
        auto it = seq_pos.find(s);
        if (it == seq_pos.end() || it->second.empty()) {
            return -1;
        }
        return it->second.begin()->first;
    }

    llama_pos seq_pos_max(llama_seq_id s) const {
        auto it = seq_pos.find(s);
        if (it == seq_pos.end() || it->second.empty()) {
            return -1;
        }
        return it->second.rbegin()->first;
    }

    ref_kv_cells cp(const std::vector<uint32_t> & idxs) const {
        ref_kv_cells res;
        res.resize((uint32_t) idxs.size());
        for (uint32_t j = 0; j < idxs.size(); ++j) {
            const uint32_t idx = idxs[j];
            res.pos[j] = pos[idx];
            res.ext[j] = ext[idx];
            res.seq[j] = seq[idx];
        }
        return res;
    }

    void set(const std::vector<uint32_t> & idxs, const ref_kv_cells & other) {
        for (uint32_t j = 0; j < idxs.size(); ++j) {
            const uint32_t idx = idxs[j];
            if (pos[idx] != -1) {
                for (llama_seq_id cur : seq[idx]) {
                    sp_dec(cur, pos[idx]);
                }
                used.erase(idx);
            }
            pos[idx] = other.pos[j];
            ext[idx] = other.ext[j];
            seq[idx] = other.seq[j];
            if (pos[idx] != -1) {
                used.insert(idx);
                for (llama_seq_id cur : seq[idx]) {
                    sp_inc(cur, pos[idx]);
                }
            }
        }
    }
};

static void verify_summary(const llama_kv_cells & got, const ref_kv_cells & ref, const std::vector<llama_seq_id> & seqs) {
    CHECK(got.size()          == ref.size());
    CHECK(got.get_used()      == ref.get_used());
    CHECK(got.used_min()      == ref.used_min());
    CHECK(got.used_max_p1()   == ref.used_max_p1());
    CHECK(got.get_has_shift() == ref.has_shift);

    for (llama_seq_id s : seqs) {
        uint32_t expected_cells = 0;
        const auto it = ref.seq_pos.find(s);
        if (it != ref.seq_pos.end()) {
            for (const auto & pos : it->second) {
                expected_cells += pos.second;
            }
        }
        CHECK(got.seq_cell_count(s) == expected_cells);
        CHECK(got.seq_pos_min(s) == ref.seq_pos_min(s));
        CHECK(got.seq_pos_max(s) == ref.seq_pos_max(s));
    }

    // Verify incremental id_prefix soundness invariant against reference oracle.
    const uint32_t     pfx = got.id_prefix_size();
    const llama_seq_id seq = got.id_prefix_seq_get();
    if (pfx == 0) {
        CHECK(seq == -1);
    } else {
        CHECK(pfx <= ref.size());
        CHECK(pfx <= ref.used_max_p1());
        for (uint32_t j = 0; j < pfx; ++j) {
            CHECK(!ref.is_empty(j));
            CHECK(ref.pos[j] == (llama_pos) j);
            CHECK(ref.seq[j].size() == 1);
            CHECK(*ref.seq[j].begin() == seq);
        }
    }
}

static void verify_full(const llama_kv_cells & got, const ref_kv_cells & ref, const std::vector<llama_seq_id> & seqs) {
    verify_summary(got, ref, seqs);

    for (uint32_t i = 0; i < ref.size(); ++i) {
        CHECK(got.is_empty(i) == ref.is_empty(i));
        if (!ref.is_empty(i)) {
            CHECK(got.pos_get(i)   == ref.pos[i]);
            CHECK(got.get_shift(i) == ref.shift[i]);
            const llama_kv_cell_ext ge = got.ext_get(i);
            CHECK(ge.x   == ref.ext[i].x);
            CHECK(ge.y   == ref.ext[i].y);
            CHECK(ge.tok == ref.ext[i].tok);
            CHECK(got.seq_count(i) == (int) ref.seq[i].size());
            if (ref.seq[i].size() == 1) {
                CHECK(got.seq_get(i) == *ref.seq[i].begin());
            }
        }
        for (llama_seq_id s : seqs) {
            CHECK(got.seq_has(i, s) == (ref.seq[i].count(s) != 0));
        }
    }

    // Verify for_each_token_in matches exact (cell_idx ascending, seq_id ascending) order
    std::bitset<LLAMA_MAX_SEQ> mask;
    for (llama_seq_id s : seqs) {
        if (s >= 0 && s < LLAMA_MAX_SEQ) {
            mask.set((size_t) s);
        }
    }
    using tok_tuple = std::tuple<llama_seq_id, llama_pos, llama_token>;
    std::vector<tok_tuple> got_toks, ref_toks;
    const llama_pos p0 = 5;
    const llama_pos p1 = 150;
    got.for_each_token_in(mask, p0, p1, [&](llama_seq_id s, llama_pos p, llama_token tok) {
        got_toks.emplace_back(s, p, tok);
    });
    for (uint32_t i = 0; i < ref.size(); ++i) {
        if (ref.pos[i] < p0 || ref.pos[i] >= p1) {
            continue;
        }
        for (llama_seq_id s : ref.seq[i]) {
            if (s >= 0 && s < LLAMA_MAX_SEQ && mask.test((size_t) s)) {
                ref_toks.emplace_back(s, ref.pos[i], ref.ext[i].tok);
            }
        }
    }
    CHECK(got_toks == ref_toks);

    // Verify for_each_seq_cell_in_pos_range matches brute-force scan across all seqs (including overflow >= 64)
    auto & got_mut = const_cast<llama_kv_cells &>(got);
    const std::pair<llama_pos, llama_pos> ranges[] = {
        { -5, 10 },
        { 0, std::numeric_limits<llama_pos>::max() },
        { 5, 150 },
        { 150, 150 },
        { 200, 100 },
        { 100000, std::numeric_limits<llama_pos>::max() },
    };
    for (llama_seq_id s : seqs) {
        for (const auto & [rp0, rp1] : ranges) {
            std::vector<uint32_t> got_idxs, ref_idxs;
            got_mut.for_each_seq_cell_in_pos_range(s, rp0, rp1, [&](uint32_t i) {
                got_idxs.push_back(i);
            });
            const llama_pos c_p0 = rp0 < 0 ? 0 : rp0;
            for (uint32_t i = 0; i < ref.size(); ++i) {
                if (ref.pos[i] >= 0 && ref.pos[i] >= c_p0 && ref.pos[i] < rp1 && ref.seq[i].count(s) != 0) {
                    ref_idxs.push_back(i);
                }
            }
            CHECK(got_idxs == ref_idxs);
        }
    }
}

static void test_deterministic_semantics() {
    std::printf("[1/4] Deterministic semantics & multi-seq (0, 1, 63, 64, 255, 1000, -5)...\n");

    const std::vector<llama_seq_id> all_seqs = { -5, 0, 1, 63, 64, 255, 1000 };
    llama_kv_cells cells;
    cells.resize(8192);

    CHECK(cells.size() == 8192);
    CHECK(cells.get_used() == 0);
    CHECK(cells.used_min() == 0);
    CHECK(cells.used_max_p1() == 0);
    CHECK(!cells.get_has_shift());
    CHECK(cells.is_empty(0));
    CHECK(cells.is_empty(8191));
    CHECK(!cells.pos_in(0, 0, 10));
    CHECK(!cells.pos_in(8191, -1, 10));
    for (llama_seq_id s : all_seqs) {
        CHECK(!cells.seq_has(0, s));
        CHECK(!cells.seq_has(8191, s));
        CHECK(cells.seq_pos_min(s) == -1);
        CHECK(cells.seq_pos_max(s) == -1);
    }

    // Place multi-seq shared cells across block boundaries (0, 1023, 1024, 5000, 8191)
    const uint32_t idxs[] = { 0, 1023, 1024, 5000, 8191 };
    const llama_pos poss[] = { 10, 20, 30, 20, 50 }; // duplicate pos 20 on cells 1023 & 5000
    for (int k = 0; k < 5; ++k) {
        cells.pos_set(idxs[k], poss[k]);
        llama_kv_cell_ext e;
        e.x   = (k == 2) ? 7 : 0;
        e.y   = (k == 2) ? 9 : 0;
        e.tok = 100 + k;
        cells.ext_set(idxs[k], e);
        for (llama_seq_id s : all_seqs) {
            cells.seq_add(idxs[k], s);
        }
    }

    CHECK(cells.get_used() == 5);
    CHECK(cells.used_min() == 0);
    CHECK(cells.used_max_p1() == 8192);
    CHECK(cells.pos_in(1023, 20, 21));
    CHECK(!cells.pos_in(1023, 21, 30));
    CHECK(cells.ext_get(1024).x == 7 && cells.ext_get(1024).y == 9 && cells.ext_get(1024).tok == 102);
    CHECK(cells.ext_get(1024).is_2d_gt(6, 9));
    CHECK(!cells.ext_get(1024).is_2d_gt(7, 9));
    CHECK(cells.ext_get(0).x == 0 && cells.ext_get(0).y == 0 && cells.ext_get(0).tok == 100);

    for (llama_seq_id s : all_seqs) {
        CHECK(cells.seq_pos_min(s) == 10);
        CHECK(cells.seq_pos_max(s) == 50);
    }

    // Remove seq 1000 from min/max cells -> check recomputation across blocks
    CHECK(!cells.seq_rm(0, 1000));
    CHECK(cells.seq_pos_min(1000) == 20);
    CHECK(cells.seq_pos_max(1000) == 50);
    CHECK(!cells.seq_rm(8191, 1000));
    CHECK(cells.seq_pos_min(1000) == 20);
    CHECK(cells.seq_pos_max(1000) == 30);
    // Remove ONE of the two duplicate pos=20 cells for seq 1000 -> min must stay 20!
    CHECK(!cells.seq_rm(1023, 1000));
    CHECK(cells.seq_pos_min(1000) == 20);
    CHECK(!cells.seq_rm(5000, 1000));
    CHECK(cells.seq_pos_min(1000) == 30);
    CHECK(cells.seq_pos_max(1000) == 30);

    // seq_keep on cell 1024 keeping high seq 64
    CHECK(!cells.seq_keep(1024, 64));
    CHECK(cells.seq_count(1024) == 1);
    CHECK(cells.seq_get(1024) == 64);
    CHECK(cells.seq_pos_min(1000) == -1);
    CHECK(cells.seq_pos_max(1000) == -1);

    // seq_keep on cell 1024 keeping absent seq 0 -> empties cell 1024!
    CHECK(cells.seq_keep(1024, 0));
    CHECK(cells.is_empty(1024));
    CHECK(cells.get_used() == 4);
    // seq_keep on already empty cell -> returns false
    CHECK(!cells.seq_keep(1024, 0));

    // seq_keep on cell 0 keeping low seq 63
    CHECK(!cells.seq_keep(0, 63));
    CHECK(cells.seq_count(0) == 1);
    CHECK(cells.seq_get(0) == 63);

    // seq_rm last seq on cell 0 -> empties cell 0 and advances used_min to 1023
    CHECK(cells.seq_rm(0, 63));
    CHECK(cells.is_empty(0));
    CHECK(cells.used_min() == 1023);
    CHECK(cells.used_max_p1() == 8192);

    // pos_add & pos_div & shift tracking
    CHECK(!cells.pos_add(8191, -10)); // 50 -> 40
    CHECK(cells.get_has_shift());
    CHECK(cells.pos_get(8191) == 40);
    CHECK(cells.get_shift(8191) == -10);
    CHECK(cells.seq_pos_max(0) == 40);

    cells.pos_div(8191, 2); // 40 -> 20, shift += (20 - 40) -> -30: the key was computed at 50 and now sits at 20
    CHECK(cells.pos_get(8191) == 20);
    CHECK(cells.get_shift(8191) == -30);
    CHECK(cells.seq_pos_max(0) == 20);

    // pos_add pushing pos < 0 evicts cell 8191 and shrinks used_max_p1 to 5001
    CHECK(cells.pos_add(8191, -25));
    CHECK(cells.is_empty(8191));
    CHECK(cells.used_max_p1() == 5001);

    cells.reset_shift();
    CHECK(!cells.get_has_shift());
    CHECK(cells.get_shift(1023) == 0);

    // cp / set snapshot & rollback (like llama_kv_cache::prepare())
    const std::vector<uint32_t> snap_idxs = { 0, 1023, 5000, 7000 };
    llama_kv_cells snap = cells.cp(snap_idxs);
    cells.pos_set(0, 99);
    cells.seq_add(0, 64);
    cells.rm(1023);
    cells.pos_set(7000, 123);
    cells.seq_add(7000, 1000);
    CHECK(cells.get_used() == 3);
    CHECK(cells.seq_pos_max(1000) == 123);

    cells.set(snap_idxs, snap);
    CHECK(cells.is_empty(0));
    CHECK(!cells.is_empty(1023));
    CHECK(cells.pos_get(1023) == 20);
    CHECK(cells.ext_get(1023).tok == 101);
    CHECK(cells.is_empty(7000));
    CHECK(cells.seq_pos_min(1000) == -1);
    CHECK(cells.get_used() == 2);
    CHECK(cells.used_min() == 1023);
    CHECK(cells.used_max_p1() == 5001);

    // Contiguous cp(i, n) / set(i, other)
    llama_kv_cells csnap = cells.cp(1020, 8);
    cells.rm(1023);
    CHECK(cells.is_empty(1023));
    cells.set(1020, csnap);
    CHECK(!cells.is_empty(1023));
    CHECK(cells.pos_get(1023) == 20);

    // Cell with pos_set only (no seq_id) + rm()
    cells.pos_set(42, 77);
    CHECK(!cells.is_empty(42));
    CHECK(cells.seq_count(42) == 0);
    CHECK(cells.used_min() == 42);
    cells.rm(42);
    CHECK(cells.is_empty(42));
    CHECK(cells.used_min() == 1023);

    // reset() clears everything while preserving logical size()
    cells.reset();
    CHECK(cells.size() == 8192);
    CHECK(cells.get_used() == 0);
    CHECK(cells.used_min() == 0);
    CHECK(cells.used_max_p1() == 0);
    for (llama_seq_id s : all_seqs) {
        CHECK(cells.seq_pos_min(s) == -1);
        CHECK(cells.seq_pos_max(s) == -1);
    }

    std::printf("  PASS\n");
}

static void test_randomized_differential_fuzz() {
    std::printf("[2/4] 50,000-op randomized differential fuzz vs reference oracle...\n");

    constexpr uint32_t N = 4096;
    const std::vector<llama_seq_id> seq_pool = { -3, 0, 1, 7, 63, 64, 127, 255, 1000 };

    llama_kv_cells got;
    ref_kv_cells   ref;
    got.resize(N);
    ref.resize(N);

    std::mt19937 rng(0x196C3115u);
    std::uniform_int_distribution<uint32_t> dist_idx(0, N - 1);
    std::uniform_int_distribution<int>      dist_op(0, 99);
    std::uniform_int_distribution<size_t>   dist_seq(0, seq_pool.size() - 1);
    std::uniform_int_distribution<llama_pos> dist_pos(0, 200);

    for (int step = 0; step < 50000; ++step) {
        const int op = dist_op(rng);
        const uint32_t i = dist_idx(rng);

        if (op < 30) {
            // Insert / populate empty cell
            if (ref.is_empty(i)) {
                const llama_pos p = dist_pos(rng);
                got.pos_set(i, p);
                ref.pos_set(i, p);

                if (rng() % 3 != 0) {
                    llama_kv_cell_ext e;
                    e.tok = (llama_token) (rng() % 5000);
                    if (rng() % 5 == 0) {
                        e.x = (llama_pos) (rng() % 64);
                        e.y = (llama_pos) (rng() % 64);
                    }
                    got.ext_set(i, e);
                    ref.ext_set(i, e);
                }

                const int n_s = 1 + (int) (rng() % 3);
                for (int k = 0; k < n_s; ++k) {
                    const llama_seq_id s = seq_pool[dist_seq(rng)];
                    if (ref.seq[i].count(s) == 0) {
                        got.seq_add(i, s);
                        ref.seq_add(i, s);
                    }
                }
            }
        } else if (op < 45) {
            // seq_add on non-empty cell
            if (!ref.is_empty(i)) {
                const llama_seq_id s = seq_pool[dist_seq(rng)];
                if (ref.seq[i].count(s) == 0) {
                    got.seq_add(i, s);
                    ref.seq_add(i, s);
                }
            }
        } else if (op < 60) {
            // seq_rm on non-empty cell
            if (!ref.is_empty(i) && !ref.seq[i].empty()) {
                auto it = ref.seq[i].begin();
                std::advance(it, rng() % ref.seq[i].size());
                const llama_seq_id s = *it;
                const bool g_empty = got.seq_rm(i, s);
                const bool r_empty = ref.seq_rm(i, s);
                CHECK(g_empty == r_empty);
            }
        } else if (op < 70) {
            // seq_keep
            if (ref.is_empty(i) || !ref.seq[i].empty()) {
                const llama_seq_id s = seq_pool[dist_seq(rng)];
                const bool g_empty = got.seq_keep(i, s);
                const bool r_empty = ref.seq_keep(i, s);
                CHECK(g_empty == r_empty);
            }
        } else if (op < 80) {
            // rm
            if (!ref.is_empty(i)) {
                got.rm(i);
                ref.rm(i);
            }
        } else if (op < 87) {
            // pos_add
            if (!ref.is_empty(i)) {
                const llama_pos d = (llama_pos) ((int) (rng() % 41) - 20);
                const bool g_ev = got.pos_add(i, d);
                const bool r_ev = ref.pos_add(i, d);
                CHECK(g_ev == r_ev);
            }
        } else if (op < 92) {
            // pos_div
            if (!ref.is_empty(i)) {
                const int d = 1 + (int) (rng() % 4);
                got.pos_div(i, d);
                ref.pos_div(i, d);
            }
        } else if (op < 95) {
            // reset_shift
            got.reset_shift();
            ref.reset_shift();
        } else if (op < 99) {
            // cp + mutate + set rollback (requires shift == 0 on target indices)
            got.reset_shift();
            ref.reset_shift();
            const uint32_t k = 1 + (uint32_t) (rng() % 16);
            std::vector<uint32_t> idxs;
            std::set<uint32_t> seen;
            for (uint32_t t = 0; t < k; ++t) {
                const uint32_t idx = dist_idx(rng);
                if (seen.insert(idx).second) {
                    idxs.push_back(idx);
                }
            }
            auto g_snap = got.cp(idxs);
            auto r_snap = ref.cp(idxs);
            for (uint32_t idx : idxs) {
                if (!ref.is_empty(idx)) {
                    got.rm(idx);
                    ref.rm(idx);
                } else {
                    got.pos_set(idx, dist_pos(rng));
                    ref.pos_set(idx, got.pos_get(idx));
                    const llama_seq_id s = seq_pool[dist_seq(rng)];
                    got.seq_add(idx, s);
                    ref.seq_add(idx, s);
                }
            }
            got.set(idxs, g_snap);
            ref.set(idxs, r_snap);
        } else {
            // Occasional full reset
            if (rng() % 20 == 0) {
                got.reset();
                ref.reset();
            }
        }

        verify_summary(got, ref, seq_pool);
        if ((step + 1) % 5000 == 0) {
            verify_full(got, ref, seq_pool);
        }
    }

    verify_full(got, ref, seq_pool);
    std::printf("  PASS\n");
}

static long read_vmrss_kb() {
#if defined(__linux__)
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            long kb = 0;
            if (std::sscanf(line.c_str(), "VmRSS: %ld kB", &kb) == 1) {
                return kb;
            }
        }
    }
#endif
    return -1;
}

static void test_1m_memory_footprint_no_ext() {
    std::printf("[3/4] 2 x 1,048,576 cells (no ext) RSS & zero-eager check...\n");

    constexpr uint32_t N = 1048576;
    const long rss0 = read_vmrss_kb();

    llama_kv_cells attn, idx;
    attn.resize(N);
    idx.resize(N);

    const long rss_resize = read_vmrss_kb();
    if (rss0 >= 0 && rss_resize >= 0) {
        const double delta_mib = (rss_resize - rss0) / 1024.0;
        std::printf("  After 2x resize(1M): +%.2f MiB\n", delta_mib);
        CHECK(delta_mib <= 2.0);
    }

    for (uint32_t i = 0; i < N; ++i) {
        attn.pos_set(i, (llama_pos) i);
        attn.seq_add(i, 0);
        idx.pos_set(i, (llama_pos) i);
        idx.seq_add(i, 0);
    }

    CHECK(attn.get_used() == N);
    CHECK(attn.used_min() == 0);
    CHECK(attn.used_max_p1() == N);
    CHECK(attn.seq_pos_min(0) == 0);
    CHECK(attn.seq_pos_max(0) == (llama_pos) (N - 1));
    CHECK(idx.seq_pos_max(0) == (llama_pos) (N - 1));

    const long rss_full = read_vmrss_kb();
    if (rss0 >= 0 && rss_full >= 0) {
        const double delta_mib = (rss_full - rss0) / 1024.0;
        std::printf("  After 2x 1M fill (no ext): +%.2f MiB (%.1f B/tok)\n",
                delta_mib, (double) (rss_full - rss0) * 1024.0 / N);
        // Compact layout: 2 x (4B pos + 8B seq_lo + 0.125B used_bits) ~= 24.3 MiB (+allocator slack)
        CHECK(delta_mib < 40.0);
    }

    // Tail speculative reject check at 1M
    CHECK(attn.seq_rm(N - 1, 0));
    CHECK(attn.seq_rm(N - 2, 0));
    CHECK(attn.used_max_p1() == N - 2);
    CHECK(attn.seq_pos_max(0) == (llama_pos) (N - 3));

    attn.reset();
    idx.reset();
    CHECK(attn.get_used() == 0 && idx.get_used() == 0);
    std::printf("  PASS\n");
}

static void test_1m_memory_footprint_with_ple_ext() {
    std::printf("[4/4] 2 x 1,048,576 cells (with PLE ext.tok) RSS check...\n");

    constexpr uint32_t N = 1048576;
    const long rss0 = read_vmrss_kb();

    llama_kv_cells attn, idx;
    attn.resize(N);
    idx.resize(N);

    for (uint32_t i = 0; i < N; ++i) {
        llama_kv_cell_ext e{ 0, 0, (llama_token) (i + 1) };
        attn.pos_set(i, (llama_pos) i);
        attn.ext_set(i, e);
        attn.seq_add(i, 0);

        idx.pos_set(i, (llama_pos) i);
        idx.ext_set(i, e);
        idx.seq_add(i, 0);
    }

    CHECK(attn.ext_get(N - 1).tok == (llama_token) N);
    CHECK(attn.ext_get(N - 1).x == 0 && attn.ext_get(N - 1).y == 0);
    CHECK(idx.ext_get(N - 1).tok == (llama_token) N);

    const long rss_full = read_vmrss_kb();
    if (rss0 >= 0 && rss_full >= 0) {
        const double delta_mib = (rss_full - rss0) / 1024.0;
        std::printf("  After 2x 1M fill (with PLE ext.tok): +%.2f MiB (%.1f B/tok)\n",
                delta_mib, (double) (rss_full - rss0) * 1024.0 / N);
        // Compact layout: 2 x (4B pos + 8B seq_lo + 4B ext_tok + 0.125B used_bits) ~= 32.3 MiB (+allocator slack)
        // Must stay strictly < 64 MiB (vs ~297.5 MiB before on glibc / ~362 MiB on Android Scudo)
        CHECK(delta_mib < 64.0);
    }

    attn.reset();
    idx.reset();
    std::printf("  PASS\n");
}

static void test_1m_seq_rm_range_perf_and_mutation() {
    std::printf("[5/5] 1,048,576-cell for_each_seq_cell_in_pos_range mutation & latency benchmark...\n");

    constexpr uint32_t N = 1048576;
    llama_kv_cells cells;
    cells.resize(N);

    for (uint32_t i = 0; i < N; ++i) {
        cells.pos_set(i, (llama_pos) i);
        cells.seq_add(i, 0);
    }

    // 1. 0-rollback speculative check (p0 == N > smax): must exit in O(1)
    uint64_t visited_zero = 0;
    const auto t0 = std::chrono::steady_clock::now();
    constexpr int kZeroIters = 10000;
    for (int it = 0; it < kZeroIters; ++it) {
        cells.for_each_seq_cell_in_pos_range(0, (llama_pos) N, std::numeric_limits<llama_pos>::max(), [&](uint32_t) {
            ++visited_zero;
        });
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double zero_ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / kZeroIters;
    CHECK(visited_zero == 0);

    // 2. Repeated tail 4-token speculative rollback + re-append at 1M cells
    constexpr int kTailIters = 500;
    const auto t2 = std::chrono::steady_clock::now();
    for (int it = 0; it < kTailIters; ++it) {
        uint32_t rm_cnt = 0;
        cells.for_each_seq_cell_in_pos_range(0, (llama_pos) (N - 4), std::numeric_limits<llama_pos>::max(), [&](uint32_t i) {
            CHECK(cells.seq_rm(i, 0));
            ++rm_cnt;
        });
        CHECK(rm_cnt == 4u);
        for (uint32_t i = N - 4; i < N; ++i) {
            cells.pos_set(i, (llama_pos) i);
            cells.seq_add(i, 0);
        }
    }
    const auto t3 = std::chrono::steady_clock::now();
    const double tail_us = std::chrono::duration<double, std::micro>(t3 - t2).count() / kTailIters;
    std::printf("  1M cells: 0-rollback=%.1f ns/call, 4-tok tail rollback+reappend=%.2f us/step\n", zero_ns, tail_us);
    CHECK(cells.get_used() == N);
    CHECK(cells.seq_pos_max(0) == (llama_pos) (N - 1));

    // 3. Removing an entire overflow seq_id (>= 64) inside the callback must not invalidate iteration
    for (uint32_t i = 0; i < 4096; ++i) {
        cells.seq_add(i, 77);
    }
    uint32_t rm_hi = 0;
    cells.for_each_seq_cell_in_pos_range(77, 0, std::numeric_limits<llama_pos>::max(), [&](uint32_t i) {
        cells.seq_rm(i, 77);
        ++rm_hi;
    });
    CHECK(rm_hi == 4096u);
    CHECK(cells.seq_pos_max(77) == -1);

    cells.reset();
    std::printf("  PASS\n");
}

} // namespace

int main() {
    std::printf("sizeof(llama_kv_cells) = %zu bytes\n", sizeof(llama_kv_cells));
    CHECK(sizeof(llama_kv_cells) <= 512);

    test_deterministic_semantics();
    test_randomized_differential_fuzz();
    test_1m_memory_footprint_no_ext();
    test_1m_memory_footprint_with_ple_ext();
    test_1m_seq_rm_range_perf_and_mutation();

    std::printf("ALL test-kv-cells PASSED\n");
    return 0;
}
