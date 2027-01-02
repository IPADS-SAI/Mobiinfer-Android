#ifndef __SD_TENSOR_HALF_SWAP_H__
#define __SD_TENSOR_HALF_SWAP_H__

#include <cstddef>
#include <cstdint>
#include <utility>

// Exact in-place swap of the two equal halves of a contiguous tensor buffer.
// For a row-major [ne0, ne1] tensor with even ne1 this exchanges the ne1/2-row
// halves; a pre-packed layout also commutes with it whenever the packing keeps
// the dim-1 index order (e.g. HTP F16 32x32 column strips with ne1 % 64 == 0).
static inline void swap_tensor_buffer_halves(void* data, size_t nbytes) {
    if (data == nullptr || nbytes < 2 || (nbytes & 1u) != 0) {
        return;
    }
    uint8_t* p        = static_cast<uint8_t*>(data);
    const size_t half = nbytes / 2;
    if ((half & 7u) == 0 && (reinterpret_cast<uintptr_t>(p) & 7u) == 0) {
        uint64_t* q   = reinterpret_cast<uint64_t*>(p);
        const size_t n = half / sizeof(uint64_t);
        for (size_t i = 0; i < n; ++i) {
            std::swap(q[i], q[i + n]);
        }
    } else {
        for (size_t i = 0; i < half; ++i) {
            std::swap(p[i], p[i + half]);
        }
    }
}

#endif  // __SD_TENSOR_HALF_SWAP_H__
