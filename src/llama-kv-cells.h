#pragma once

#include "llama.h"
#include "llama-cparams.h"

#include <algorithm>
#include <bitset>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

struct llama_kv_cell_ext {
    // 2D spatial positions, typically used for M-RoPE
    llama_pos x = 0;
    llama_pos y = 0;
    llama_token tok = LLAMA_TOKEN_NULL;

    // return true if the current 2D spatial position is greater than other
    bool is_2d_gt(llama_pos ox, llama_pos oy) const {
        return (y > oy) || (y == oy && x > ox);
    }

    void reset() {
        static_assert(std::is_trivially_copyable_v<llama_kv_cell_ext>);

        memset(this, 0, sizeof(*this));
    }
};

// meta information about KV cells that can be part of multiple sequences at the same time
//
// Memory-compact layout for long contexts (up to 1M+ cells):
//   - Logical capacity `n_cells` is decoupled from demand-grown backing vectors so creating a 1M-cell
//     cache touches 0 bytes until cells are actually populated.
//   - Sequence membership uses an inline uint64_t bitmask (`0 <= seq_id < 64`, 0 heap allocs/cell)
//     plus a lazy sparse overflow map for `seq_id < 0 || seq_id >= 64`.
//   - Active cell membership uses a 2-level dense bitset (`~0.127 B/cell` vs 48-64 B/cell `std::set`),
//     eliminating per-token RB-tree heap allocations while preserving O(1) used_min/used_max_p1.
//   - Per-sequence min/max position tracking uses O(1) cached bounds + lazy 1024-cell block summaries
//     (`~8 KiB` per active seq at 1M cells vs 48-64 MiB `std::map`), eliminating per-token heap allocs.
//   - `shift`, `ext_tok`, and `ext_xy` are lazily allocated on first non-zero write.
class llama_kv_cells {
public:
    void reset() {
        has_shift       = false;
        n_used          = 0;
        used_min_cached = 0;
        used_max_cached = 0;
        used_min_dirty  = false;
        used_max_dirty  = false;
        id_prefix_seq   = -1;
        id_prefix_cells = 0;

        std::vector<llama_pos>().swap(pos);
        std::vector<uint64_t>().swap(seq_lo);
        seq_hi.clear();
        std::vector<uint64_t>().swap(used_l0);
        std::vector<uint64_t>().swap(used_l1);
        std::vector<llama_token>().swap(ext_tok);
        std::vector<std::pair<llama_pos, llama_pos>>().swap(ext_xy);
        std::vector<llama_pos>().swap(shift);

        std::vector<seq_pos_tracker>().swap(seq_pos_lo);
        seq_pos_hi.clear();
    }

    void reset_shift() {
        has_shift = false;

        std::vector<llama_pos>().swap(shift);
    }

    uint32_t size() const {
        return n_cells;
    }

    void resize(uint32_t n) {
        n_cells = n;
        reset();
    }

    bool is_empty(uint32_t i) const {
        assert(i < n_cells);

        if (i >= pos.size()) {
            return true;
        }

        assert((pos[i] < 0 && pos[i] == -1) || pos[i] >= 0);

        return pos[i] == -1;
    }

    uint32_t get_used() const {
        return n_used;
    }

    // the index of the first cell that is used
    // return 0 if no cells are used
    uint32_t used_min() const {
        if (n_used == 0) {
            return 0;
        }

        if (used_min_dirty) {
            for (size_t w1 = 0; w1 < used_l1.size(); ++w1) {
                const uint64_t m1 = used_l1[w1];
                if (m1 != 0) {
                    const uint32_t w0 = (uint32_t) (w1 << 6) | ctz64(m1);
                    assert(w0 < used_l0.size() && used_l0[w0] != 0);
                    used_min_cached = (w0 << 6) | ctz64(used_l0[w0]);
                    used_min_dirty  = false;
                    break;
                }
            }
            assert(!used_min_dirty);
        }

        return used_min_cached;
    }

    // the index of the last cell that is used + 1
    // return 0 if no cells are used
    uint32_t used_max_p1() const {
        if (n_used == 0) {
            return 0;
        }

        if (used_max_dirty) {
            for (size_t k = used_l1.size(); k > 0; --k) {
                const size_t   w1 = k - 1;
                const uint64_t m1 = used_l1[w1];
                if (m1 != 0) {
                    const uint32_t w0 = (uint32_t) (w1 << 6) | (63u - clz64(m1));
                    assert(w0 < used_l0.size() && used_l0[w0] != 0);
                    used_max_cached = (w0 << 6) | (63u - clz64(used_l0[w0]));
                    used_max_dirty  = false;
                    break;
                }
            }
            assert(!used_max_dirty);
        }

        return used_max_cached + 1;
    }

    bool get_has_shift() const {
        return has_shift;
    }

    // Incremental single-sequence identity-prefix watermark:
    // For every j in [0, id_prefix_cells), cell j is guaranteed non-empty,
    // has pos[j] == (llama_pos) j, and exclusively belongs to id_prefix_seq
    // (seq_count(j) == 1 && seq_has(j, id_prefix_seq)).
    // When id_prefix_cells == 0, id_prefix_seq == -1.
    llama_seq_id id_prefix_seq_get() const {
        return id_prefix_seq;
    }

    uint32_t id_prefix_size() const {
        return id_prefix_cells;
    }

    // copy the state of cells [i, i + n) (used for save/restore the state of the cells)
    llama_kv_cells cp(uint32_t i, uint32_t n) const {
        assert(i <= n_cells && n <= n_cells - i);

        llama_kv_cells res;
        res.resize(n);

        for (uint32_t j = 0; j < n; ++j) {
            copy_cell_to(res, j, i + j);
        }

        return res;
    }

    // copy the state of cells [idxs[0], idxs[1], ..., idxs[idxs.size() - 1])
    llama_kv_cells cp(const std::vector<uint32_t> & idxs) const {
        llama_kv_cells res;
        res.resize((uint32_t) idxs.size());

        for (uint32_t j = 0; j < idxs.size(); ++j) {
            assert(idxs[j] < n_cells);
            copy_cell_to(res, j, idxs[j]);
        }

        return res;
    }

    // set the state of cells [i, i + other.size()) (used for save/restore the state of the cells)
    void set(uint32_t i, const llama_kv_cells & other) {
        assert(i <= n_cells && other.n_cells <= n_cells - i);

        for (uint32_t j = 0; j < other.n_cells; ++j) {
            set_cell_from(i + j, other, j);
        }
    }

    // set the state of cells [idxs[0], idxs[1], ..., idxs[idxs.size() - 1])
    void set(const std::vector<uint32_t> & idxs, const llama_kv_cells & other) {
        assert(idxs.size() == other.n_cells);

        for (uint32_t j = 0; j < other.n_cells; ++j) {
            assert(idxs[j] < n_cells);
            set_cell_from(idxs[j], other, j);
        }
    }

    // clear a non-empty cell
    void rm(uint32_t i) {
        assert(i < n_cells);
        assert(!is_empty(i));

        seq_pos_rm(i);
        seq_lo[i] = 0;
        if (!seq_hi.empty()) {
            seq_hi.erase(i);
        }

        pos[i] = -1;
        clear_ext_and_shift(i);

        used_erase(i);
        id_prefix_truncate(i);
    }

    // note: call only if the cell has seq_id
    // return true if the cell becomes empty
    bool seq_rm(uint32_t i, llama_seq_id seq_id) {
        assert(i < n_cells);
        assert(!is_empty(i));
        assert(seq_has(i, seq_id));

        if (seq_id >= 0 && seq_id < 64) {
            seq_lo[i] &= ~(uint64_t(1) << seq_id);
        } else {
            auto it = seq_hi.find(i);
            assert(it != seq_hi.end());
            it->second.erase(seq_id);
            if (it->second.empty()) {
                seq_hi.erase(it);
            }
        }

        seq_pos_dec(seq_id, i, pos[i]);

        id_prefix_truncate(i);

        if (!seq_any(i)) {
            pos[i] = -1;
            clear_ext_and_shift(i);

            used_erase(i);

            return true;
        }

        return false;
    }

    // return true if the cell becomes empty (i.e. it did not contain seq_id before the call)
    bool seq_keep(uint32_t i, llama_seq_id seq_id) {
        assert(i < n_cells);

        if (is_empty(i)) {
            return false;
        }

        if (seq_has(i, seq_id)) {
            if (i < id_prefix_cells && seq_id != id_prefix_seq) {
                id_prefix_truncate(i);
            }
            const uint64_t keep_lo = (seq_id >= 0 && seq_id < 64) ? (uint64_t(1) << seq_id) : 0ULL;
            uint64_t rm_lo = seq_lo[i] & ~keep_lo;
            while (rm_lo) {
                const int s = (int) ctz64(rm_lo);
                rm_lo &= rm_lo - 1;
                seq_pos_dec(s, i, pos[i]);
            }
            seq_lo[i] &= keep_lo;

            if (!seq_hi.empty()) {
                auto it = seq_hi.find(i);
                if (it != seq_hi.end()) {
                    for (llama_seq_id s : it->second) {
                        if (s != seq_id) {
                            seq_pos_dec(s, i, pos[i]);
                        }
                    }
                    if (seq_id >= 0 && seq_id < 64) {
                        seq_hi.erase(it);
                    } else {
                        it->second.clear();
                        it->second.insert(seq_id);
                    }
                }
            }

            return false;
        }

        if (seq_any(i)) {
            rm(i);
            return true;
        }

        assert(pos[i] == -1);

        return false;
    }

    // number of different sequences in the cell
    int seq_count(uint32_t i) const {
        assert(i < n_cells);
        assert(!is_empty(i));

        int c = popcount64(seq_lo[i]);
        if (!seq_hi.empty()) {
            auto it = seq_hi.find(i);
            if (it != seq_hi.end()) {
                c += (int) it->second.size();
            }
        }
        return c;
    }

    // check if the cell contains seq_id
    bool seq_has(uint32_t i, llama_seq_id seq_id) const {
        assert(i < n_cells);

        if (i >= seq_lo.size()) {
            return false;
        }

        if (seq_id >= 0 && seq_id < 64) {
            return (seq_lo[i] & (uint64_t(1) << seq_id)) != 0;
        }

        if (seq_hi.empty()) {
            return false;
        }
        auto it = seq_hi.find(i);
        return it != seq_hi.end() && it->second.count(seq_id) != 0;
    }

    template<typename F>
    void for_each_token_in(const std::bitset<LLAMA_MAX_SEQ> & seqs, llama_pos p0, llama_pos p1, F && f) const {
        if (n_used == 0 || seqs.none()) {
            return;
        }

        uint64_t seqs_lo = 0;
        for (int s = 0; s < 64 && s < LLAMA_MAX_SEQ; ++s) {
            if (seqs.test(s)) {
                seqs_lo |= (uint64_t(1) << s);
            }
        }

        bool has_hi_query = false;
        if (!seq_hi.empty()) {
            for (int s = 64; s < LLAMA_MAX_SEQ; ++s) {
                if (seqs.test(s)) {
                    has_hi_query = true;
                    break;
                }
            }
        }

        if (seqs_lo == 0 && !has_hi_query) {
            return;
        }

        const uint32_t cap = (uint32_t) pos.size();
        for (size_t w1 = 0; w1 < used_l1.size(); ++w1) {
            uint64_t m1 = used_l1[w1];
            while (m1) {
                const uint32_t b1 = ctz64(m1);
                m1 &= m1 - 1;
                const uint32_t w0 = (uint32_t) (w1 << 6) | b1;
                uint64_t m0 = used_l0[w0];
                while (m0) {
                    const uint32_t b0 = ctz64(m0);
                    m0 &= m0 - 1;
                    const uint32_t i = (w0 << 6) | b0;
                    if (i >= cap || pos[i] < p0 || pos[i] >= p1) {
                        continue;
                    }

                    uint64_t ml = seq_lo[i] & seqs_lo;
                    while (ml) {
                        const int s = (int) ctz64(ml);
                        ml &= ml - 1;
                        f((llama_seq_id) s, pos[i], ext_tok_get(i));
                    }

                    if (has_hi_query) {
                        auto it = seq_hi.find(i);
                        if (it != seq_hi.end()) {
                            for (llama_seq_id s : it->second) {
                                if (s >= 64 && s < LLAMA_MAX_SEQ && seqs.test(s)) {
                                    f(s, pos[i], ext_tok_get(i));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Iterate every cell index i in [0, n_cells) containing seq_id with pos in [p0, p1),
    // invoking f(i) in ascending index order. Uses O(1) sequence min/max bounds and clean
    // 1024-cell block summaries to skip empty/disjoint regions without scanning [0, n_cells).
    // Safe if f(i) removes seq_id from cell i or adds another seq_id to cell i.
    template<typename F>
    void for_each_seq_cell_in_pos_range(llama_seq_id seq_id, llama_pos p0, llama_pos p1, F && f) {
        if (p0 < 0) {
            p0 = 0;
        }
        if (n_used == 0 || p0 >= p1) {
            return;
        }

        const auto get_tracker = [&](llama_seq_id s) -> const seq_pos_tracker * {
            if (s >= 0 && s < 64) {
                return ((size_t) s < seq_pos_lo.size()) ? &seq_pos_lo[s] : nullptr;
            }
            const auto it = seq_pos_hi.find(s);
            return (it != seq_pos_hi.end()) ? &it->second : nullptr;
        };

        const seq_pos_tracker * tp = get_tracker(seq_id);
        if (!tp || tp->count == 0) {
            return;
        }
        if (!tp->max_dirty && p0 > tp->pos_max) {
            return;
        }
        if (!tp->min_dirty && p1 <= tp->pos_min) {
            return;
        }

        const llama_pos smin = seq_pos_min(seq_id);
        const llama_pos smax = seq_pos_max(seq_id);
        if (smax < 0 || p0 > smax || p1 <= smin) {
            return;
        }

        const uint32_t i_min = used_min();
        const uint32_t i_max = std::min<uint32_t>(used_max_p1(), (uint32_t) pos.size());
        if (i_min >= i_max) {
            return;
        }

        const uint32_t b_beg = i_min >> kSeqPosBlockShift;
        const uint32_t b_end = (i_max - 1u) >> kSeqPosBlockShift;

        for (uint32_t b = b_beg; b <= b_end; ++b) {
            const seq_pos_tracker * cur_tp = get_tracker(seq_id);
            if (!cur_tp || cur_tp->count == 0 || b >= cur_tp->blocks.size()) {
                break;
            }
            const bool blk_dirty = (cur_tp->dirty_blocks[b >> 6] & (uint64_t(1) << (b & 63u))) != 0;
            if (!blk_dirty) {
                const auto & blk = cur_tp->blocks[b];
                if (blk.pmin == -1 || blk.pmax < p0 || blk.pmin >= p1) {
                    continue;
                }
            }
            const uint32_t c_beg = std::max(i_min, b << kSeqPosBlockShift);
            const uint32_t c_end = std::min(i_max, (b + 1u) << kSeqPosBlockShift);
            for (uint32_t i = c_beg; i < c_end; ++i) {
                const llama_pos p = pos[i];
                if (p >= p0 && p < p1 && seq_has(i, seq_id)) {
                    f(i);
                }
            }
        }
    }

    // note: call only if the cell is not empty and the seq_id is not in the cell
    void seq_add(uint32_t i, llama_seq_id seq_id) {
        assert(i < n_cells);
        assert(!is_empty(i));
        assert(!seq_has(i, seq_id));

        if (seq_id >= 0 && seq_id < 64) {
            seq_lo[i] |= (uint64_t(1) << seq_id);
        } else {
            seq_hi[i].insert(seq_id);
        }

        seq_pos_inc(seq_id, i, pos[i]);

        if (i < id_prefix_cells) {
            // Cell i already held id_prefix_seq exclusively; adding another seq
            // breaks single-sequence exclusivity at i.
            id_prefix_truncate(i);
        } else if (i == id_prefix_cells && pos[i] == (llama_pos) i && seq_count(i) == 1) {
            if (id_prefix_cells == 0) {
                id_prefix_seq   = seq_id;
                id_prefix_cells = 1;
            } else if (seq_id == id_prefix_seq) {
                id_prefix_cells = i + 1;
            }
        }
    }

    // return the sequence id of this cell
    // note: call only for cells with exactly one sequence
    llama_seq_id seq_get(uint32_t i) const {
        assert(seq_count(i) == 1);

        if (seq_lo[i] != 0) {
            return (llama_seq_id) ctz64(seq_lo[i]);
        }

        auto it = seq_hi.find(i);
        assert(it != seq_hi.end() && !it->second.empty());
        return *it->second.begin();
    }

    // The number of cells belonging to this sequence, including duplicate positions.
    // Removing interior cells changes this count without changing either position bound.
    uint32_t seq_cell_count(llama_seq_id seq_id) const {
        if (seq_id >= 0 && seq_id < 64) {
            return (size_t) seq_id < seq_pos_lo.size() ? seq_pos_lo[seq_id].count : 0;
        }
        const auto it = seq_pos_hi.find(seq_id);
        return it != seq_pos_hi.end() ? it->second.count : 0;
    }

    // the minimum position of sequence seq_id currently present in any of the cells
    // return -1 if the sequence is not present
    llama_pos seq_pos_min(llama_seq_id seq_id) const {
        if (seq_id >= 0 && seq_id < 64) {
            if ((size_t) seq_id >= seq_pos_lo.size()) {
                return -1;
            }
            auto & t = seq_pos_lo[seq_id];
            if (t.count == 0) {
                return -1;
            }
            if (t.min_dirty) {
                seq_pos_refresh(seq_id, t);
            }
            return t.pos_min;
        }

        auto it = seq_pos_hi.find(seq_id);
        if (it == seq_pos_hi.end() || it->second.count == 0) {
            return -1;
        }
        if (it->second.min_dirty) {
            seq_pos_refresh(seq_id, it->second);
        }
        return it->second.pos_min;
    }

    // the maximum position of sequence seq_id currently present in any of the cells
    // return -1 if the sequence is not present
    llama_pos seq_pos_max(llama_seq_id seq_id) const {
        if (seq_id >= 0 && seq_id < 64) {
            if ((size_t) seq_id >= seq_pos_lo.size()) {
                return -1;
            }
            auto & t = seq_pos_lo[seq_id];
            if (t.count == 0) {
                return -1;
            }
            if (t.max_dirty) {
                seq_pos_refresh(seq_id, t);
            }
            return t.pos_max;
        }

        auto it = seq_pos_hi.find(seq_id);
        if (it == seq_pos_hi.end() || it->second.count == 0) {
            return -1;
        }
        if (it->second.max_dirty) {
            seq_pos_refresh(seq_id, it->second);
        }
        return it->second.pos_max;
    }

    // note: call only if the cell is not empty
    llama_pos pos_get(uint32_t i) const {
        assert(i < n_cells);
        assert(!is_empty(i));

        return pos[i];
    }

    llama_kv_cell_ext ext_get(uint32_t i) const {
        assert(i < n_cells);
        assert(!is_empty(i));

        llama_kv_cell_ext res;
        if (i < ext_xy.size()) {
            res.x = ext_xy[i].first;
            res.y = ext_xy[i].second;
        } else {
            res.x = 0;
            res.y = 0;
        }
        res.tok = ext_tok_get(i);
        return res;
    }

    // note: call only if the cell is not empty
    llama_pos get_shift(uint32_t i) const {
        assert(i < n_cells);
        assert(!is_empty(i));

        return get_shift_raw(i);
    }

    // check if a cell is not empty and its position is within [p0, p1)
    bool pos_in(uint32_t i, llama_pos p0, llama_pos p1) const {
        assert(i < n_cells);

        if (i >= pos.size()) {
            return false;
        }

        return pos[i] >= 0 && pos[i] >= p0 && pos[i] < p1;
    }

    // set the position of an empty cell
    // does not modify "has_shift"
    // note: call only if the cell is empty
    void pos_set(uint32_t i, llama_pos p) {
        assert(i < n_cells);
        assert(is_empty(i));
        assert(p >= 0);

        ensure_cap(i);
        assert(!seq_any(i));

        pos[i] = p;

        used_insert(i);
        id_prefix_truncate(i);
    }

    void ext_set(uint32_t i, llama_kv_cell_ext p) {
        assert(i < n_cells);

        if (p.tok != 0 || i < ext_tok.size()) {
            ensure_ext_tok(i);
            ext_tok[i] = p.tok;
        }
        if (p.x != 0 || p.y != 0 || i < ext_xy.size()) {
            ensure_ext_xy(i);
            ext_xy[i] = { p.x, p.y };
        }
    }

    // pos[i] = pos[i] + d
    // sets "has_shift" to true
    // note: call only if the cell is not empty
    bool pos_add(uint32_t i, llama_pos d) {
        assert(i < n_cells);
        assert(!is_empty(i));

        seq_pos_rm(i);

        pos[i] += d;
        ensure_shift(i);
        shift[i] += d;

        has_shift = true;

        if (d != 0) {
            id_prefix_truncate(i);
        }

        if (pos[i] < 0) {
            seq_lo[i] = 0;
            if (!seq_hi.empty()) {
                seq_hi.erase(i);
            }
            pos[i] = -1;
            clear_ext_and_shift(i);

            used_erase(i);

            return true;
        }

        seq_pos_add(i);

        return false;
    }

    // pos[i] = pos[i] / d
    // sets "has_shift" to true
    // note: call only if the cell is not empty
    void pos_div(uint32_t i, int d) {
        assert(i < n_cells);
        assert(!is_empty(i));

        const llama_pos p_old = pos[i];

        seq_pos_rm(i);

        pos[i] /= d;
        ensure_shift(i);
        shift[i] += p_old - pos[i];

        seq_pos_add(i);

        has_shift = true;

        if (d != 1) {
            id_prefix_truncate(i);
        }
    }

private:
    static constexpr uint32_t kSeqPosBlockShift = 10u; // 1024 cells/block (16 x 64-bit used_l0 words)
    static constexpr uint32_t kSeqPosBlockSize  = 1u << kSeqPosBlockShift;

    static inline uint32_t ctz64(uint64_t x) {
        assert(x != 0);
#if defined(__GNUC__) || defined(__clang__)
        return (uint32_t) __builtin_ctzll(x);
#elif defined(_MSC_VER) && defined(_M_X64)
        unsigned long idx = 0;
        _BitScanForward64(&idx, x);
        return (uint32_t) idx;
#else
        uint32_t n = 0;
        while ((x & 1ULL) == 0) {
            x >>= 1;
            ++n;
        }
        return n;
#endif
    }

    static inline uint32_t clz64(uint64_t x) {
        assert(x != 0);
#if defined(__GNUC__) || defined(__clang__)
        return (uint32_t) __builtin_clzll(x);
#elif defined(_MSC_VER) && defined(_M_X64)
        unsigned long idx = 0;
        _BitScanReverse64(&idx, x);
        return 63u - (uint32_t) idx;
#else
        uint32_t n = 0;
        while ((x & (uint64_t(1) << 63)) == 0) {
            x <<= 1;
            ++n;
        }
        return n;
#endif
    }

    static inline int popcount64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
        return __builtin_popcountll(x);
#elif defined(_MSC_VER) && defined(_M_X64)
        return (int) __popcnt64(x);
#else
        int c = 0;
        while (x) {
            x &= x - 1;
            ++c;
        }
        return c;
#endif
    }

    struct seq_pos_block {
        llama_pos pmin = -1;
        llama_pos pmax = -1;
    };

    struct seq_pos_tracker {
        uint32_t  count     = 0;
        llama_pos pos_min   = -1;
        llama_pos pos_max   = -1;
        uint32_t  min_cnt   = 0; // 0 = unknown (>= 1), > 0 = exact multiplicity of pos_min
        uint32_t  max_cnt   = 0; // 0 = unknown (>= 1), > 0 = exact multiplicity of pos_max
        bool      min_dirty = false;
        bool      max_dirty = false;

        std::vector<seq_pos_block> blocks;
        std::vector<uint64_t>      dirty_blocks;
    };

    uint32_t n_cells   = 0;
    bool     has_shift = false;

    // Incremental identity-prefix watermark: cells [0, id_prefix_cells) are
    // non-empty, have pos[j] == j, and exclusively belong to id_prefix_seq.
    llama_seq_id id_prefix_seq   = -1;
    uint32_t     id_prefix_cells = 0;

    void id_prefix_truncate(uint32_t idx) {
        if (idx < id_prefix_cells) {
            id_prefix_cells = idx;
            if (id_prefix_cells == 0) {
                id_prefix_seq = -1;
            }
        }
    }

    // 2-level bitset of used cells (pos[i] != -1, allowed to have no seq_id)
    uint32_t              n_used          = 0;
    mutable uint32_t      used_min_cached = 0;
    mutable uint32_t      used_max_cached = 0;
    mutable bool          used_min_dirty  = false;
    mutable bool          used_max_dirty  = false;
    std::vector<uint64_t> used_l0;
    std::vector<uint64_t> used_l1;

    // Demand-grown per-cell arrays (cells in [pos.size(), n_cells) are implicitly empty)
    std::vector<llama_pos> pos;

    // Inline bitmask for 0 <= seq_id < 64 + lazy overflow map for seq_id < 0 || seq_id >= 64
    std::vector<uint64_t>                               seq_lo;
    std::unordered_map<uint32_t, std::set<llama_seq_id>> seq_hi;

    // Lazily allocated extra cell info (split so text-only PLE models avoid 8 B/cell 2D coords)
    std::vector<llama_token>                     ext_tok;
    std::vector<std::pair<llama_pos, llama_pos>> ext_xy;

    // Lazily allocated shift accumulator (0 bytes unless pos_add/pos_div is called)
    std::vector<llama_pos> shift;

    // Per-sequence min/max position trackers (0..63 inline vector, arbitrary seq_id in overflow map)
    mutable std::vector<seq_pos_tracker>                        seq_pos_lo;
    mutable std::unordered_map<llama_seq_id, seq_pos_tracker>   seq_pos_hi;

    uint32_t grow_cap(uint32_t cur, uint32_t min_needed) const {
        assert(min_needed <= n_cells);
        uint32_t target = cur == 0 ? 4096u : cur;
        if (target < 65536u) {
            while (target < min_needed && target < 65536u) {
                target <<= 1;
            }
        }
        if (target < min_needed) {
            const uint32_t rounded = (min_needed + 65535u) & ~65535u;
            target = (rounded >= min_needed) ? rounded : n_cells;
        }
        return std::min(n_cells, std::max(target, min_needed));
    }

    void ensure_cap(uint32_t idx) {
        if (idx < pos.size()) {
            return;
        }
        const uint32_t new_cap = grow_cap((uint32_t) pos.size(), idx + 1u);
        pos.resize(new_cap, -1);
        seq_lo.resize(new_cap, 0ULL);

        const size_t n_l0 = ((size_t) new_cap + 63u) >> 6;
        const size_t n_l1 = (n_l0 + 63u) >> 6;
        if (used_l0.size() < n_l0) {
            used_l0.resize(n_l0, 0ULL);
        }
        if (used_l1.size() < n_l1) {
            used_l1.resize(n_l1, 0ULL);
        }
    }

    void ensure_ext_tok(uint32_t idx) {
        if (idx < ext_tok.size()) {
            return;
        }
        const uint32_t new_cap = grow_cap((uint32_t) ext_tok.size(), idx + 1u);
        ext_tok.resize(new_cap, 0);
    }

    void ensure_ext_xy(uint32_t idx) {
        if (idx < ext_xy.size()) {
            return;
        }
        const uint32_t new_cap = grow_cap((uint32_t) ext_xy.size(), idx + 1u);
        ext_xy.resize(new_cap, { 0, 0 });
    }

    void ensure_shift(uint32_t idx) {
        if (idx < shift.size()) {
            return;
        }
        const uint32_t new_cap = grow_cap((uint32_t) shift.size(), idx + 1u);
        shift.resize(new_cap, 0);
    }

    llama_token ext_tok_get(uint32_t i) const {
        return i < ext_tok.size() ? ext_tok[i] : 0;
    }

    llama_pos get_shift_raw(uint32_t i) const {
        return i < shift.size() ? shift[i] : 0;
    }

    void clear_ext_and_shift(uint32_t i) {
        if (i < ext_tok.size()) {
            ext_tok[i] = 0;
        }
        if (i < ext_xy.size()) {
            ext_xy[i] = { 0, 0 };
        }
        if (i < shift.size()) {
            shift[i] = 0;
        }
    }

    bool seq_any(uint32_t i) const {
        if (i >= seq_lo.size()) {
            return false;
        }
        if (seq_lo[i] != 0) {
            return true;
        }
        if (!seq_hi.empty()) {
            auto it = seq_hi.find(i);
            return it != seq_hi.end() && !it->second.empty();
        }
        return false;
    }

    void used_insert(uint32_t i) {
        const uint32_t w   = i >> 6;
        const uint64_t bit = uint64_t(1) << (i & 63u);
        assert(w < used_l0.size());
        if ((used_l0[w] & bit) == 0) {
            used_l0[w] |= bit;
            used_l1[w >> 6] |= (uint64_t(1) << (w & 63u));
            if (n_used == 0) {
                used_min_cached = i;
                used_max_cached = i;
                used_min_dirty  = false;
                used_max_dirty  = false;
            } else {
                if (!used_min_dirty && i < used_min_cached) {
                    used_min_cached = i;
                }
                if (!used_max_dirty && i > used_max_cached) {
                    used_max_cached = i;
                }
            }
            ++n_used;
        }
    }

    void used_erase(uint32_t i) {
        const uint32_t w   = i >> 6;
        const uint64_t bit = uint64_t(1) << (i & 63u);
        assert(w < used_l0.size());
        if ((used_l0[w] & bit) != 0) {
            used_l0[w] &= ~bit;
            if (used_l0[w] == 0) {
                used_l1[w >> 6] &= ~(uint64_t(1) << (w & 63u));
            }
            --n_used;
            if (n_used == 0) {
                used_min_cached = 0;
                used_max_cached = 0;
                used_min_dirty  = false;
                used_max_dirty  = false;
            } else {
                if (!used_min_dirty && i == used_min_cached) {
                    used_min_dirty = true;
                }
                if (!used_max_dirty && i == used_max_cached) {
                    used_max_dirty = true;
                }
            }
        }
    }

    void copy_cell_to(llama_kv_cells & dst, uint32_t dst_j, uint32_t src_idx) const {
        assert(get_shift_raw(src_idx) == 0);

        if (src_idx < pos.size() && pos[src_idx] != -1) {
            dst.ensure_cap(dst_j);
            dst.pos[dst_j]    = pos[src_idx];
            dst.seq_lo[dst_j] = seq_lo[src_idx];
            if (!seq_hi.empty()) {
                auto it = seq_hi.find(src_idx);
                if (it != seq_hi.end()) {
                    dst.seq_hi[dst_j] = it->second;
                }
            }
        }

        if (src_idx < ext_tok.size() && ext_tok[src_idx] != 0) {
            dst.ensure_ext_tok(dst_j);
            dst.ext_tok[dst_j] = ext_tok[src_idx];
        }
        if (src_idx < ext_xy.size() && (ext_xy[src_idx].first != 0 || ext_xy[src_idx].second != 0)) {
            dst.ensure_ext_xy(dst_j);
            dst.ext_xy[dst_j] = ext_xy[src_idx];
        }
    }

    void set_cell_from(uint32_t idx, const llama_kv_cells & other, uint32_t j) {
        assert(get_shift_raw(idx) == 0);

        const bool old_used = !is_empty(idx);
        const bool new_used = !other.is_empty(j);

        const llama_token otok = j < other.ext_tok.size() ? other.ext_tok[j] : 0;
        const auto        oxy  = j < other.ext_xy.size() ? other.ext_xy[j] : std::pair<llama_pos, llama_pos>{ 0, 0 };

        if (!old_used && !new_used) {
            if (otok != 0 || idx < ext_tok.size()) {
                ensure_ext_tok(idx);
                ext_tok[idx] = otok;
            }
            if (oxy.first != 0 || oxy.second != 0 || idx < ext_xy.size()) {
                ensure_ext_xy(idx);
                ext_xy[idx] = oxy;
            }
            return;
        }

        if (old_used) {
            seq_pos_rm(idx);
            seq_lo[idx] = 0;
            if (!seq_hi.empty()) {
                seq_hi.erase(idx);
            }
        }

        if (!new_used) {
            pos[idx] = -1;
            if (otok != 0 || idx < ext_tok.size()) {
                ensure_ext_tok(idx);
                ext_tok[idx] = otok;
            }
            if (oxy.first != 0 || oxy.second != 0 || idx < ext_xy.size()) {
                ensure_ext_xy(idx);
                ext_xy[idx] = oxy;
            }
            used_erase(idx);
            id_prefix_truncate(idx);
            return;
        }

        ensure_cap(idx);
        pos[idx]    = other.pos[j];
        seq_lo[idx] = other.seq_lo[j];
        if (!other.seq_hi.empty()) {
            auto it = other.seq_hi.find(j);
            if (it != other.seq_hi.end()) {
                seq_hi[idx] = it->second;
            }
        }

        if (otok != 0 || idx < ext_tok.size()) {
            ensure_ext_tok(idx);
            ext_tok[idx] = otok;
        }
        if (oxy.first != 0 || oxy.second != 0 || idx < ext_xy.size()) {
            ensure_ext_xy(idx);
            ext_xy[idx] = oxy;
        }

        if (!old_used) {
            used_insert(idx);
        }
        seq_pos_add(idx);

        if (idx < id_prefix_cells) {
            if (pos[idx] != (llama_pos) idx || seq_count(idx) != 1 || !seq_has(idx, id_prefix_seq)) {
                id_prefix_truncate(idx);
            }
        } else if (idx == id_prefix_cells && pos[idx] == (llama_pos) idx && seq_count(idx) == 1) {
            const llama_seq_id s = seq_get(idx);
            if (id_prefix_cells == 0) {
                id_prefix_seq   = s;
                id_prefix_cells = 1;
            } else if (s == id_prefix_seq) {
                id_prefix_cells = idx + 1;
            }
        }
    }

    seq_pos_tracker & seq_pos_get_or_create(llama_seq_id s) {
        if (s >= 0 && s < 64) {
            if ((size_t) s >= seq_pos_lo.size()) {
                seq_pos_lo.resize((size_t) s + 1u);
            }
            return seq_pos_lo[s];
        }
        return seq_pos_hi[s];
    }

    void seq_pos_inc(llama_seq_id s, uint32_t cell_idx, llama_pos p) {
        seq_pos_tracker & t = seq_pos_get_or_create(s);

        const uint32_t b = cell_idx >> kSeqPosBlockShift;
        if (b >= t.blocks.size()) {
            const size_t max_blk = ((size_t) n_cells + kSeqPosBlockSize - 1u) >> kSeqPosBlockShift;
            const size_t rounded = ((size_t) b + 64u) & ~size_t(63u);
            const size_t new_n   = std::min(max_blk, std::max<size_t>(rounded, (size_t) b + 1u));
            t.blocks.resize(new_n);
            t.dirty_blocks.resize((new_n + 63u) >> 6, 0ULL);
        }

        if ((t.dirty_blocks[b >> 6] & (uint64_t(1) << (b & 63u))) == 0) {
            auto & blk = t.blocks[b];
            if (blk.pmin == -1) {
                blk.pmin = p;
                blk.pmax = p;
            } else {
                if (p < blk.pmin) {
                    blk.pmin = p;
                }
                if (p > blk.pmax) {
                    blk.pmax = p;
                }
            }
        }

        if (t.count == 0) {
            t.count     = 1;
            t.pos_min   = p;
            t.pos_max   = p;
            t.min_cnt   = 1;
            t.max_cnt   = 1;
            t.min_dirty = false;
            t.max_dirty = false;
        } else {
            ++t.count;
            if (!t.min_dirty) {
                if (p < t.pos_min) {
                    t.pos_min = p;
                    t.min_cnt = 1;
                } else if (p == t.pos_min && t.min_cnt > 0) {
                    ++t.min_cnt;
                }
            }
            if (!t.max_dirty) {
                if (p > t.pos_max) {
                    t.pos_max = p;
                    t.max_cnt = 1;
                } else if (p == t.pos_max && t.max_cnt > 0) {
                    ++t.max_cnt;
                }
            }
        }
    }

    void seq_pos_dec(llama_seq_id s, uint32_t cell_idx, llama_pos p) {
        seq_pos_tracker * tp = nullptr;
        if (s >= 0 && s < 64) {
            assert((size_t) s < seq_pos_lo.size());
            tp = &seq_pos_lo[s];
        } else {
            auto it = seq_pos_hi.find(s);
            assert(it != seq_pos_hi.end());
            tp = &it->second;
        }

        seq_pos_tracker & t = *tp;
        assert(t.count > 0);
        --t.count;

        if (t.count == 0) {
            t.pos_min   = -1;
            t.pos_max   = -1;
            t.min_cnt   = 0;
            t.max_cnt   = 0;
            t.min_dirty = false;
            t.max_dirty = false;
            t.blocks.clear();
            t.dirty_blocks.clear();
            if (s < 0 || s >= 64) {
                seq_pos_hi.erase(s);
            }
            return;
        }

        const uint32_t b = cell_idx >> kSeqPosBlockShift;
        assert(b < t.blocks.size());
        if ((t.dirty_blocks[b >> 6] & (uint64_t(1) << (b & 63u))) == 0) {
            const auto & blk = t.blocks[b];
            if (p == blk.pmin || p == blk.pmax) {
                t.dirty_blocks[b >> 6] |= (uint64_t(1) << (b & 63u));
            }
        }

        if (!t.min_dirty && p == t.pos_min) {
            if (t.min_cnt > 1) {
                --t.min_cnt;
            } else {
                t.min_dirty = true;
                t.min_cnt   = 0;
            }
        }
        if (!t.max_dirty && p == t.pos_max) {
            if (t.max_cnt > 1) {
                --t.max_cnt;
            } else {
                t.max_dirty = true;
                t.max_cnt   = 0;
            }
        }
    }

    void seq_pos_refresh(llama_seq_id s, seq_pos_tracker & t) const {
        const uint32_t cap   = (uint32_t) pos.size();
        const size_t   n_blk = t.blocks.size();

        for (size_t dw = 0; dw < t.dirty_blocks.size(); ++dw) {
            uint64_t dm = t.dirty_blocks[dw];
            if (dm == 0) {
                continue;
            }
            t.dirty_blocks[dw] = 0;

            while (dm) {
                const uint32_t db = ctz64(dm);
                dm &= dm - 1;
                const uint32_t b = (uint32_t) (dw << 6) | db;
                if (b >= n_blk) {
                    continue;
                }

                llama_pos bmin = -1;
                llama_pos bmax = -1;

                const uint32_t l1_idx = b >> 2;
                const uint32_t l1_sh  = (b & 3u) << 4;
                uint64_t blk_l1 = (l1_idx < used_l1.size())
                    ? ((used_l1[l1_idx] >> l1_sh) & 0xFFFFULL)
                    : 0ULL;

                const uint32_t w0_base = b << 4;
                if (blk_l1 != 0) {
                    if (s >= 0 && s < 64) {
                        const uint64_t sbit = uint64_t(1) << s;
                        while (blk_l1) {
                            const uint32_t off = ctz64(blk_l1);
                            blk_l1 &= blk_l1 - 1;
                            const uint32_t w0 = w0_base + off;
                            if (w0 >= used_l0.size()) {
                                break;
                            }
                            uint64_t m0 = used_l0[w0];
                            while (m0) {
                                const uint32_t bit = ctz64(m0);
                                m0 &= m0 - 1;
                                const uint32_t i = (w0 << 6) | bit;
                                if (i < cap && (seq_lo[i] & sbit) != 0) {
                                    const llama_pos p = pos[i];
                                    if (bmin == -1) {
                                        bmin = bmax = p;
                                    } else {
                                        if (p < bmin) bmin = p;
                                        if (p > bmax) bmax = p;
                                    }
                                }
                            }
                        }
                    } else if (!seq_hi.empty()) {
                        while (blk_l1) {
                            const uint32_t off = ctz64(blk_l1);
                            blk_l1 &= blk_l1 - 1;
                            const uint32_t w0 = w0_base + off;
                            if (w0 >= used_l0.size()) {
                                break;
                            }
                            uint64_t m0 = used_l0[w0];
                            while (m0) {
                                const uint32_t bit = ctz64(m0);
                                m0 &= m0 - 1;
                                const uint32_t i = (w0 << 6) | bit;
                                if (i < cap) {
                                    auto it = seq_hi.find(i);
                                    if (it != seq_hi.end() && it->second.count(s) != 0) {
                                        const llama_pos p = pos[i];
                                        if (bmin == -1) {
                                            bmin = bmax = p;
                                        } else {
                                            if (p < bmin) bmin = p;
                                            if (p > bmax) bmax = p;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                t.blocks[b].pmin = bmin;
                t.blocks[b].pmax = bmax;
            }
        }

        llama_pos gmin = -1;
        llama_pos gmax = -1;
        for (size_t b = 0; b < n_blk; ++b) {
            const auto & blk = t.blocks[b];
            if (blk.pmin == -1) {
                continue;
            }
            if (gmin == -1) {
                gmin = blk.pmin;
                gmax = blk.pmax;
            } else {
                if (blk.pmin < gmin) gmin = blk.pmin;
                if (blk.pmax > gmax) gmax = blk.pmax;
            }
        }

        assert(gmin != -1 && gmax != -1);
        t.pos_min   = gmin;
        t.pos_max   = gmax;
        t.min_cnt   = 0;
        t.max_cnt   = 0;
        t.min_dirty = false;
        t.max_dirty = false;
    }

    // remove cell i from seq_pos
    void seq_pos_rm(uint32_t i) {
        uint64_t m = seq_lo[i];
        while (m) {
            const int s = (int) ctz64(m);
            m &= m - 1;
            seq_pos_dec(s, i, pos[i]);
        }
        if (!seq_hi.empty()) {
            auto it = seq_hi.find(i);
            if (it != seq_hi.end()) {
                for (llama_seq_id s : it->second) {
                    seq_pos_dec(s, i, pos[i]);
                }
            }
        }
    }

    // add cell i to seq_pos
    void seq_pos_add(uint32_t i) {
        uint64_t m = seq_lo[i];
        while (m) {
            const int s = (int) ctz64(m);
            m &= m - 1;
            seq_pos_inc(s, i, pos[i]);
        }
        if (!seq_hi.empty()) {
            auto it = seq_hi.find(i);
            if (it != seq_hi.end()) {
                for (llama_seq_id s : it->second) {
                    seq_pos_inc(s, i, pos[i]);
                }
            }
        }
    }
};
