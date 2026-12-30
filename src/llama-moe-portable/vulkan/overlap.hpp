#pragma once

#include "llama-moe-decode-split.h"

#include <array>
#include <cstdint>
#include <vector>

namespace portable_moe {

// Partition by a cache readiness snapshot. Keep repeated IDs together and
// preserve their original ranks so the graph can perform the usual reduction.
class OverlapPolicy {
    std::vector<uint8_t> missing;
    std::vector<int32_t> first, second;
    std::array<int32_t, 256> order{};

public:
    // Zero means use a single batch in the original order.
    template<class Ready, class Allocate>
    uint32_t choose(const int32_t * ids, uint32_t n, size_t n_expert, Ready ready, Allocate allocate) {
        if (!ids || n < 2 || n > order.size() || !n_expert) return 0;
        missing.resize(n_expert);
        for (uint32_t i = 0; i < n; ++i) {
            if (ids[i] < 0 || size_t(ids[i]) >= n_expert) return 0;
            order[i] = int32_t(i);
            missing[ids[i]] = !ready(ids[i]);
        }
        const auto split = llama_moe::decode_split::partition_ids(ids, order.data(), n, missing.data(),
                                                                    n_expert, first, second);
        if (split.kind != llama_moe::decode_split::plan_kind::split || !allocate(n)) return 0;
        size_t k = 0;
        for (auto pos : first)  if (pos >= 0) order[k++] = pos;
        for (auto pos : second) if (pos >= 0) order[k++] = pos;
        return uint32_t(split.n_hit_pos);
    }

    uint32_t rank(uint32_t pos) const { return uint32_t(order[pos]); }
};

} // namespace portable_moe
