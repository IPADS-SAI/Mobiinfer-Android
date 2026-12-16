#pragma once

#include "minicpm47_memory.h"

#include <initializer_list>
#include <utility>

// Aggregate the families of a synthetic homogeneous layer into one bank.
// Mixed bundles must supply each distinct stride and its layer count.
inline void set_test_layout(MoeMemoryProbe & p, std::initializer_list<std::pair<int, int64_t>> runs) {
    p.layout = {};
    int il = 0;
    for (const auto & run : runs) {
        const size_t stride = (run.second + p.n_expert - 1) / p.n_expert;
        for (int i = 0; i < run.first; ++i) {
            p.layout.add(il++, {1, nullptr, GGML_TYPE_F32, 1, 1, false, stride, stride, 1});
        }
    }
    p.layout.finish();
}
