#pragma once
#include "ggml-cpu.h"

#ifdef __cplusplus
extern "C" {
#endif

// One lease per active CPU MUL_MAT_ID. Every worker releases its reference
// after the last dot product using the borrowed matrices.
struct ggml_cpu_moe_lease;
struct ggml_cpu_moe_lease * ggml_cpu_moe_begin(
        const struct ggml_tensor * weight, const struct ggml_tensor * x,
        const struct ggml_tensor * ids, const int64_t * usage, int nth);
const void * ggml_cpu_moe_read(struct ggml_cpu_moe_lease * lease, const struct ggml_tensor * weight, int expert);
void ggml_cpu_moe_end(struct ggml_cpu_moe_lease * lease);

// Synchronous, before launching CPU workers. All three weights must share
// a live registration and the callback borrows the model exclusively.
bool ggml_cpu_moe_fuse(const struct ggml_tensor * up, const struct ggml_tensor * gate, struct ggml_tensor * down);

#ifdef __cplusplus
}
#endif
