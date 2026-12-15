// Backend-agnostic bookkeeping for the semi-global pool: free stack, vacant
// (trimmed) indices, and [layer][chunk] -> pool-index owner table.
// Host-testable: no ggml/backend dependency.
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace llama_moe {

struct shared_chunk_slots {
    explicit shared_chunk_slots(int32_t width) : owners((size_t) width) {
        for (auto & owner : owners) owner.store(0);
    }
    std::vector<std::atomic<int32_t>> owners; // zero or layer/group binding ID
    int32_t primary = 0;
    std::atomic<int32_t> * loan_budget = nullptr;
    bool claim(size_t offset, int32_t id) {
        auto & owner = owners[offset];
        int32_t current = owner.load();
        if (current) return current == id;
        const bool loan = loan_budget && id != primary;
        if (loan) {
            int32_t available = loan_budget->load();
            do {
                if (available <= 0) return false;
            } while (!loan_budget->compare_exchange_weak(available, available - 1));
        }
        if (owner.compare_exchange_strong(current, id)) return true;
        if (loan) loan_budget->fetch_add(1);
        return current == id;
    }
    // Transfer ownership without exposing a free offset to a concurrent reader.
    bool transfer(size_t offset, int32_t from, int32_t to) {
        if (from <= 0 || to <= 0 || from == to) return false;
        const bool lend = loan_budget && from == primary;
        if (lend) {
            int32_t left = loan_budget->load();
            do {
                if (left <= 0) return false;
            } while (!loan_budget->compare_exchange_weak(left, left - 1));
        }
        int32_t expected = from;
        if (!owners[offset].compare_exchange_strong(expected, to)) {
            if (lend) loan_budget->fetch_add(1);
            return false;
        }
        if (loan_budget && to == primary) loan_budget->fetch_add(1);
        return true;
    }
    void release(size_t offset, int32_t id) {
        int32_t expected = id;
        if (owners[offset].compare_exchange_strong(expected, 0) && loan_budget && id != primary)
            loan_budget->fetch_add(1);
    }
    int32_t bindings = 0; // protected by chunk_pool_mutex
};

struct pool_ledger {
    std::vector<int32_t> free;
    std::vector<int32_t> vacant;
    std::vector<int32_t> quarantined;  // unmap 未确认：不可复用，仍 mapped
    std::vector<int32_t> unmapped;     // unmap-only 诊断：DSP 已 unmap，host buffer 保留
    std::vector<int32_t> pf_borrowed;  // shared prefill delta pool 临时借用，切 decode 归还
    std::vector<std::vector<int32_t>> owner;

    void init(size_t n_layers, size_t chunks_per_layer) {
        free.clear();
        vacant.clear();
        quarantined.clear();
        unmapped.clear();
        pf_borrowed.clear();
        owner.assign(n_layers, std::vector<int32_t>(chunks_per_layer, -1));
    }
    void clear() { free.clear(); vacant.clear(); quarantined.clear(); unmapped.clear(); pf_borrowed.clear(); owner.clear(); }

    bool valid_layer(size_t il) const { return il < owner.size(); }
    bool valid_chunk(size_t il, size_t g) const {
        return valid_layer(il) && g < owner[il].size();
    }
    int32_t owner_at(size_t il, size_t g) const {
        return valid_chunk(il, g) ? owner[il][g] : -1;
    }
    void set_owner(size_t il, size_t g, int32_t idx) {
        if (valid_chunk(il, g)) owner[il][g] = idx;
    }
    int32_t release_owner(size_t il, size_t g) {
        if (!valid_chunk(il, g)) return -1;
        const int32_t idx = owner[il][g];
        owner[il][g] = -1;
        return idx;
    }
    int32_t take_free() {
        if (free.empty()) return -1;
        const int32_t idx = free.back();
        free.pop_back();
        return idx;
    }
    void push_free(int32_t idx) { free.push_back(idx); }
    int32_t take_vacant() {
        if (vacant.empty()) return -1;
        const int32_t idx = vacant.back();
        vacant.pop_back();
        return idx;
    }
    void push_vacant(int32_t idx) { vacant.push_back(idx); }
    void push_quarantined(int32_t idx) { quarantined.push_back(idx); }
    void push_unmapped(int32_t idx) { unmapped.push_back(idx); }
    void push_pf_borrowed(int32_t idx) { pf_borrowed.push_back(idx); }
    bool remove_pf_borrowed(int32_t idx) {
        auto it = std::find(pf_borrowed.begin(), pf_borrowed.end(), idx);
        if (it == pf_borrowed.end()) return false;
        pf_borrowed.erase(it);
        return true;
    }

    /// Debug/unit-test invariant: indices in range, no duplicate free/vacant/owner,
    /// and no owner pointing at a vacant/trimmed entry.
    bool check(std::string * err = nullptr, bool shared = false) const {
        auto fail = [&](const std::string & s) {
            if (err) *err = s;
            return false;
        };
        std::vector<int32_t> bound;
        std::vector<int32_t> seen;
        auto note = [&](int32_t idx, const char * what) -> bool {
            if (idx < 0) return fail(std::string("negative index in ") + what);
            for (int32_t v : seen) {
                if (v == idx) return fail(std::string("duplicate index in ") + what);
            }
            seen.push_back(idx);
            return true;
        };
        for (int32_t idx : free) if (!note(idx, "free")) return false;
        for (size_t il = 0; il < owner.size(); ++il) {
            for (size_t g = 0; g < owner[il].size(); ++g) {
                const int32_t idx = owner[il][g];
                if (idx < 0) continue;
                if (shared && std::find(bound.begin(), bound.end(), idx) != bound.end()) continue;
                if (!note(idx, "owner")) return false;
                if (shared) bound.push_back(idx);
            }
        }
        for (int32_t idx : vacant) if (!note(idx, "vacant")) return false;
        for (int32_t idx : quarantined) if (!note(idx, "quarantined")) return false;
        for (int32_t idx : unmapped) if (!note(idx, "unmapped")) return false;
        for (int32_t idx : pf_borrowed) if (!note(idx, "pf_borrowed")) return false;
        return true;
    }
};

/// Release `bytes` from the DSP-mapped pool payload ledger.  When
/// `retain_host` is true (unmap-only diagnostic), the same allocation stays
/// alive in host memory, so its bytes move to `host_retained`; otherwise the
/// host buffer is freed and only the mapped ledger changes.
///
/// The mapped ledger is checked before subtraction: an inconsistent caller
/// (bytes > mapped) gets false and mapped is clamped to zero instead of
/// wrapping size_t.  Host-retained bytes are still recorded because the host
/// buffer really is retained.  Callers should log the false case.
inline bool release_pool_mapped_bytes(size_t & mapped, size_t & host_retained,
                                      size_t bytes, bool retain_host) {
    const bool ok = bytes <= mapped;
    mapped = ok ? mapped - bytes : 0;
    if (retain_host) host_retained += bytes;
    return ok;
}

} // namespace llama_moe
