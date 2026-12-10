// Pure planning helpers for release-time cold compaction.
// No backend, no locks: callers own the layer lock and perform data movement.
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace llama_moe {

struct slot_move {
    int32_t src = -1;   // hot expert in the victim chunk
    int32_t dst = -1;   // cold/free slot in a retained chunk
};

// Count slots in [first, first+count) whose expert is marked hot.
inline int count_hot_slots(const int32_t * slot_expert, const uint8_t * hot,
                           int32_t first, int32_t count) {
    int n = 0;
    for (int32_t i = 0; i < count; ++i) {
        const int32_t e = slot_expert[first + i];
        if (e >= 0 && hot[e]) ++n;
    }
    return n;
}

// Plan up to `budget` hot->cold moves for one victim chunk.
// - sources: hot slots inside [victim_first, victim_first+victim_slots)
// - targets: slots outside the victim that are cold (expert >=0) or free,
//   preferring colder (larger age) targets; `age` is parallel to slots.
// A target is skipped if hot[target_expert] is set.
inline std::vector<slot_move> plan_release_moves(const int32_t * slot_expert,
                                                 const uint8_t * hot,
                                                 const uint64_t * age,
                                                 int32_t n_slots,
                                                 int32_t victim_first,
                                                 int32_t victim_slots,
                                                 int32_t budget) {
    std::vector<slot_move> out;
    if (budget <= 0) return out;
    std::vector<int32_t> targets;
    for (int32_t s = 0; s < n_slots; ++s) {
        if (s >= victim_first && s < victim_first + victim_slots) continue;
        const int32_t e = slot_expert[s];
        if (e >= 0 && hot[e]) continue;
        targets.push_back(s);
    }
    // coldest first; free (-1) slots are coldest by definition.
    std::sort(targets.begin(), targets.end(), [&](int32_t a, int32_t b) {
        const bool fa = slot_expert[a] < 0, fb = slot_expert[b] < 0;
        if (fa != fb) return fa;
        if (age[a] != age[b]) return age[a] < age[b];
        return a < b;
    });
    size_t ti = 0;
    for (int32_t s = victim_first; s < victim_first + victim_slots && (int) out.size() < budget; ++s) {
        const int32_t e = slot_expert[s];
        if (e < 0 || !hot[e]) continue;
        while (ti < targets.size()) {
            const int32_t d = targets[ti++];
            const int32_t de = slot_expert[d];
            if (de >= 0 && hot[de]) continue;   // stale; recheck
            out.push_back({s, d});
            break;
        }
        if (ti >= targets.size()) break;
    }
    return out;
}

} // namespace llama_moe
