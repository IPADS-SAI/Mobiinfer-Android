// Matmul TU wrapper for the V2b differential simulator test: replaces the
// HMX core dot with a deterministic tile pattern so op_matmul (unfused
// MUL_MAT+ADD) and the fused VAE QKV epilogue consume identical raw matmul
// tiles, then links the real production kernels.
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
void * memalign(size_t alignment, size_t size);
#include <string.h>

#include "sim-stubs.h"

static void sim_core_dot_chunk_fp16(
        __fp16 * restrict output,
        const __fp16 * restrict activation,
        const __fp16 * restrict weight,
        const __fp16 * restrict scales,
        uint32_t n_row_tiles,
        uint32_t n_col_tiles,
        uint32_t n_dot_tiles);

#define core_dot_chunk_fp16 sim_core_dot_chunk_fp16_unused
#include "matmul-ops.c"
#undef core_dot_chunk_fp16

static inline uint32_t sim_hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}
// Full-mantissa pseudo-random finite fp16 tile value: exponent field 4..28
// (magnitudes ~2^-11..2^13), random sign and mantissa.
static inline float sim_pattern_f32(uint32_t local_row, uint32_t local_col) {
    const uint32_t h = sim_hash32(local_row * 0x9e3779b1u ^ (local_col * 0x85ebca6bu + 0x1234567u));
    uint32_t u = (h & 0x83FFu) | ((((h >> 10) % 25u) + 4u) << 10);
    union { uint32_t u; __fp16 h; float f; } v;
    uint16_t hu = (uint16_t) u;
    __fp16 hf;
    memcpy(&hf, &hu, 2);
    (void) v;
    return (float) hf;
}

static void sim_core_dot_chunk_fp16(
        __fp16 * restrict output,
        const __fp16 * restrict activation,
        const __fp16 * restrict weight,
        const __fp16 * restrict scales,
        uint32_t n_row_tiles,
        uint32_t n_col_tiles,
        uint32_t n_dot_tiles) {
    (void) activation; (void) weight; (void) scales; (void) n_dot_tiles;
    for (uint32_t rt = 0; rt < n_row_tiles; ++rt) {
        for (uint32_t ct = 0; ct < n_col_tiles; ++ct) {
            __fp16 * tile = output + ((size_t) rt * n_col_tiles + ct) * HTP_MM_HMX_TILE_N_ELMS;
            for (uint32_t p = 0; p < HTP_MM_HMX_TILE_N_ROWS / 2u; ++p) {
                __fp16 * vec = tile + p * 64u;
                for (uint32_t c = 0; c < 32u; ++c) {
                    vec[2u * c + 0u] = (__fp16) sim_pattern_f32(rt * 32u + 2u * p + 0u, ct * 32u + c);
                    vec[2u * c + 1u] = (__fp16) sim_pattern_f32(rt * 32u + 2u * p + 1u, ct * 32u + c);
                }
            }
        }
    }
}

bool work_queue_run_async(work_queue_t q, work_queue_func_t fn, void * data, unsigned int n_workers) {
    (void) q;
    for (unsigned int i = 0; i < n_workers; ++i) {
        fn(n_workers, i, data);
    }
    return true;
}

bool hmx_queue_push(hmx_queue_t q, struct hmx_queue_desc d) {
    (void) q;
    if (d.func == hmx_matmul_worker_fn) {
        hmx_matmul_job_t * job = (hmx_matmul_job_t *) d.data;
        sim_core_dot_chunk_fp16(job->output, job->activation, job->weight, job->scales,
                                job->n_row_tiles, job->n_col_tiles, job->n_dot_tiles);
    } else if (d.func) {
        d.func(d.data);
    }
    return true;
}
void hmx_queue_pop(hmx_queue_t q) { (void) q; }
void hmx_queue_flush(hmx_queue_t q) { (void) q; }
void sim_dma_record(size_t bytes) { (void) bytes; }
void sim_dma_record_src(dma_addr_t src) { (void) src; }

int htp_gather_rows(struct htp_ops_context * octx,
                    const struct htp_tensor * a,
                    const struct htp_tensor * b,
                    const struct htp_gather_rows_params * kparams,
                    uint32_t n_threads) {
    (void) octx; (void) a; (void) b; (void) kparams; (void) n_threads;
    return HTP_STATUS_NO_SUPPORT;
}
