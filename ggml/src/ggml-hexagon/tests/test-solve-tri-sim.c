// Multi-arch Hexagon simulator (v73/v75/v79/v81/v85) numerical parity, OOB
// tail guard, and negative parameter test for op_solve_tri.

#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hex-common.h"
#include "hex-fastdiv.h"
#include "htp-ops.h"
#include "solve-tri-ops.h"
#include "sim-stubs.h"

#include "solve-tri-ops.c"

void work_queue_run(work_queue_t q, work_queue_func_t fn, void * data, unsigned int n_workers) {
    (void) q;
    for (unsigned int ith = 0; ith < n_workers; ++ith) {
        struct htp_thread_trace tr;
        memset(&tr, 0, sizeof(tr));
        htp_thread_t th = { .dma_q = NULL, .trace = &tr };
        fn(&th, n_workers, ith, data);
    }
}

static uint32_t g_rng = 0x9e3779b9u;
static float rand_sym(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return ((float) (int32_t) (x & 0xFFFFu) / 32768.0f) - 1.0f;
}

static void solve_tri_ref_f64(
        const float * A, const float * B, float * X,
        uint32_t n, uint32_t k, uint32_t total_batches) {
    for (uint32_t b = 0; b < total_batches; ++b) {
        const float * Ab = A + (size_t) b * n * n;
        const float * Bb = B + (size_t) b * n * k;
        float       * Xb = X + (size_t) b * n * k;
        for (uint32_t r = 0; r < n; ++r) {
            const double inv_d = 1.0 / (double) Ab[r * n + r];
            for (uint32_t c = 0; c < k; ++c) {
                double sum = 0.0;
                for (uint32_t t = 0; t < r; ++t) {
                    sum += (double) Ab[r * n + t] * (double) Xb[t * k + c];
                }
                Xb[r * k + c] = (float) (((double) Bb[r * k + c] - sum) * inv_d);
            }
        }
    }
}

static int run_case(
        const char * name,
        uint32_t n,
        uint32_t k,
        uint32_t ne2,
        uint32_t ne3,
        uint32_t max_hvx) {
    const uint32_t total_batches = ne2 * ne3;
    const size_t a_bytes = (size_t) total_batches * n * n * sizeof(float);
    const size_t b_bytes = (size_t) total_batches * n * k * sizeof(float);
    const size_t pad     = 256u;

    uint8_t * a_raw = (uint8_t *) aligned_alloc(128, hex_round_up(a_bytes + pad, 128));
    uint8_t * b_raw = (uint8_t *) aligned_alloc(128, hex_round_up(b_bytes + pad, 128));
    uint8_t * x_raw = (uint8_t *) aligned_alloc(128, hex_round_up(b_bytes + pad, 128));
    float   * ref   = (float *)   malloc(b_bytes);
    if (!a_raw || !b_raw || !x_raw || !ref) {
        printf("FAIL %s: OOM\n", name);
        free(a_raw); free(b_raw); free(x_raw); free(ref);
        return 1;
    }

    // Poison trailing padding with quiet-NaN bytes (0xFF) on B and sentinel 0xCC on X.
    memset(a_raw, 0xFF, hex_round_up(a_bytes + pad, 128));
    memset(b_raw, 0xFF, hex_round_up(b_bytes + pad, 128));
    memset(x_raw, 0xCC, hex_round_up(b_bytes + pad, 128));

    float * A = (float *) a_raw;
    float * B = (float *) b_raw;
    float * X = (float *) x_raw;

    const float off_scale = 0.25f / sqrtf((float) n);
    for (uint32_t b = 0; b < total_batches; ++b) {
        float * Ab = A + (size_t) b * n * n;
        float * Bb = B + (size_t) b * n * k;
        for (uint32_t r = 0; r < n; ++r) {
            for (uint32_t c = 0; c < n; ++c) {
                if (c < r) {
                    Ab[r * n + c] = rand_sym() * off_scale;
                } else if (c == r) {
                    Ab[r * n + c] = 1.0f + 0.5f * fabsf(rand_sym());
                } else {
                    Ab[r * n + c] = 0.0f;
                }
            }
            for (uint32_t c = 0; c < k; ++c) {
                Bb[r * k + c] = rand_sym();
            }
        }
    }

    solve_tri_ref_f64(A, B, ref, n, k, total_batches);

    const uint32_t col_block  = 32u;
    const uint32_t k_chunks   = (k + col_block - 1u) / col_block;
    const bool     batched    = (total_batches >= max_hvx);
    const uint32_t total_jobs = batched ? total_batches : (total_batches * k_chunks);
    const uint32_t n_hvx      = total_jobs < max_hvx ? (total_jobs > 0 ? total_jobs : 1u) : max_hvx;

    struct htp_solve_tri_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.n_hvx             = n_hvx;
    kp.total_batches     = total_batches;
    kp.total_jobs        = total_jobs;
    kp.k_chunks          = k_chunks;
    kp.col_block         = col_block;
    kp.batched           = batched ? 1u : 0u;
    kp.batches_per_chunk = 1u;
    kp.div_ne02          = init_fastdiv_values(ne2);
    kp.div_k_chunks      = init_fastdiv_values(k_chunks > 0 ? k_chunks : 1u);

    struct htp_tensor t_a, t_b, t_x;
    memset(&t_a, 0, sizeof(t_a));
    memset(&t_b, 0, sizeof(t_b));
    memset(&t_x, 0, sizeof(t_x));

    t_a.data  = (uint64_t) (uintptr_t) A;
    t_a.type  = HTP_TYPE_F32;
    t_a.ne[0] = n; t_a.ne[1] = n; t_a.ne[2] = ne2; t_a.ne[3] = ne3;
    t_a.nb[0] = sizeof(float);
    t_a.nb[1] = n * sizeof(float);
    t_a.nb[2] = (uint32_t) ((size_t) n * n * sizeof(float));
    t_a.nb[3] = t_a.nb[2] * ne2;

    t_b.data  = (uint64_t) (uintptr_t) B;
    t_b.type  = HTP_TYPE_F32;
    t_b.ne[0] = k; t_b.ne[1] = n; t_b.ne[2] = ne2; t_b.ne[3] = ne3;
    t_b.nb[0] = sizeof(float);
    t_b.nb[1] = k * sizeof(float);
    t_b.nb[2] = (uint32_t) ((size_t) n * k * sizeof(float));
    t_b.nb[3] = t_b.nb[2] * ne2;

    t_x = t_b;
    t_x.data = (uint64_t) (uintptr_t) X;

    struct htp_context hctx;
    memset(&hctx, 0, sizeof(hctx));
    hctx.n_hvx      = max_hvx;
    hctx.n_hvx_div  = init_fastdiv_values(max_hvx);
    hctx.mdev.count = 1u;

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx    = &hctx;
    octx.src[0] = &t_a;
    octx.src[1] = &t_b;
    octx.dst    = &t_x;
    memcpy(octx.kernel_params, &kp, sizeof(kp));

    g_hvx_comp_pcycles = 0;
    const uint64_t t0 = hexagon_sim_read_pcycles();
    const int status = op_solve_tri(&octx);
    const uint64_t cyc = hexagon_sim_read_pcycles() - t0;

    if (status != HTP_STATUS_OK) {
        printf("FAIL %s: op_solve_tri status=%d\n", name, status);
        free(a_raw); free(b_raw); free(x_raw); free(ref);
        return 1;
    }

    int fails = 0;
    for (size_t i = 0; i < pad; ++i) {
        if (x_raw[b_bytes + i] != 0xCCu) {
            printf("FAIL %s: X buffer OOB write at +%zu (got 0x%02x)\n", name, i, (unsigned) x_raw[b_bytes + i]);
            fails = 1;
            break;
        }
    }

    float max_abs = 0.0f;
    float max_rel = 0.0f;
    const size_t total_elems = (size_t) total_batches * n * k;
    for (size_t i = 0; i < total_elems; ++i) {
        const float g = X[i];
        const float e = ref[i];
        if (!isfinite(g)) {
            printf("FAIL %s: non-finite output at %zu\n", name, i);
            fails = 1;
            break;
        }
        const float ae = fabsf(g - e);
        const float re = ae / (fabsf(e) + 1e-6f);
        if (ae > max_abs) max_abs = ae;
        if (re > max_rel) max_rel = re;
    }
    if (!fails && max_abs > 1e-4f) {
        printf("FAIL %s: max_abs=%.3e max_rel=%.3e\n", name, max_abs, max_rel);
        fails = 1;
    }
    if (!fails) {
        printf("PASS  %-24s n=%-3u k=%-3u B=%-2u mode=%-7s max_abs=%.2e pcycles=%llu\n",
               name, (unsigned) n, (unsigned) k, (unsigned) total_batches,
               batched ? "batched" : "chunk", max_abs, (unsigned long long) cyc);
    }

    free(a_raw); free(b_raw); free(x_raw); free(ref);
    return fails;
}

static int run_negative_guard_cases(void) {
    struct htp_tensor t_a, t_b, t_x;
    memset(&t_a, 0, sizeof(t_a));
    memset(&t_b, 0, sizeof(t_b));
    memset(&t_x, 0, sizeof(t_x));

    t_a.type = HTP_TYPE_F32; t_a.ne[0] = 16; t_a.ne[1] = 16; t_a.ne[2] = 1; t_a.ne[3] = 1;
    t_b.type = HTP_TYPE_F32; t_b.ne[0] = 16; t_b.ne[1] = 16; t_b.ne[2] = 1; t_b.ne[3] = 1;
    t_x = t_b;

    struct htp_context hctx;
    memset(&hctx, 0, sizeof(hctx));
    hctx.n_hvx      = 4u;
    hctx.n_hvx_div  = init_fastdiv_values(4u);
    hctx.mdev.count = 1u;

    struct htp_solve_tri_kernel_params kp;
    memset(&kp, 0, sizeof(kp));
    kp.n_hvx         = 1u;
    kp.total_batches = 1u;
    kp.total_jobs    = 1u;
    kp.k_chunks      = 1u;
    kp.col_block     = 32u;
    kp.batched       = 1u;

    struct htp_ops_context octx;
    memset(&octx, 0, sizeof(octx));
    octx.ctx    = &hctx;
    octx.src[0] = &t_a;
    octx.src[1] = &t_b;
    octx.dst    = &t_x;

    int fails = 0;

    // Zero col_block -> HTP_STATUS_INVAL_PARAMS
    kp.col_block = 0u;
    memcpy(octx.kernel_params, &kp, sizeof(kp));
    if (op_solve_tri(&octx) != HTP_STATUS_INVAL_PARAMS) {
        printf("FAIL  neg_zero_col_block: expected HTP_STATUS_INVAL_PARAMS\n");
        fails++;
    } else {
        printf("PASS  neg_zero_col_block\n");
    }

    // Zero ne[0] -> HTP_STATUS_INVAL_PARAMS
    kp.col_block = 32u;
    t_a.ne[0] = 0u;
    memcpy(octx.kernel_params, &kp, sizeof(kp));
    if (op_solve_tri(&octx) != HTP_STATUS_INVAL_PARAMS) {
        printf("FAIL  neg_zero_ne0: expected HTP_STATUS_INVAL_PARAMS\n");
        fails++;
    } else {
        printf("PASS  neg_zero_ne0\n");
    }

    // Extended tensor (64-bit address > 32-bit) -> HTP_STATUS_NO_SUPPORT
    t_a.ne[0] = 16u;
    t_b.data  = (1ull << 32);
    memcpy(octx.kernel_params, &kp, sizeof(kp));
    if (op_solve_tri(&octx) != HTP_STATUS_NO_SUPPORT) {
        printf("FAIL  neg_extended_src1: expected HTP_STATUS_NO_SUPPORT\n");
        fails++;
    } else {
        printf("PASS  neg_extended_src1\n");
    }

    return fails;
}

int main(void) {
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;

    int fails = 0;
    // 1. Standard full-vector widths (batched & chunked)
    fails += run_case("gdn_n64_k64_b16",   64,  64, 4, 4, 4);
    fails += run_case("gdn_n64_k128_b16",  64, 128, 4, 4, 4);
    fails += run_case("chunk_n64_k128_b2", 64, 128, 2, 1, 4);
    fails += run_case("chunk_n64_k64_b1",  64,  64, 1, 1, 4);
    // 2. KDA (k=16) and partial tails (< 32 & non-32 multiples) in batched & chunked modes
    fails += run_case("kda_n16_k16_b32",   16,  16, 8, 4, 4);
    fails += run_case("kda_n16_k16_b2",    16,  16, 2, 1, 4);
    fails += run_case("tail_n16_k5_b4",    16,   5, 4, 1, 4);
    fails += run_case("tail_n16_k9_b8",    16,   9, 4, 2, 4);
    fails += run_case("tail_n32_k17_b2",   32,  17, 2, 1, 4);
    fails += run_case("tail_n32_k33_b8",   32,  33, 8, 1, 4);
    fails += run_case("tail_n32_k45_b2",   32,  45, 2, 1, 4);
    fails += run_case("single_n1_k1_b4",    1,   1, 4, 1, 4);
    // 3. Negative DSP guard checks
    fails += run_negative_guard_cases();

    printf("\ntest-solve-tri-sim: %s (%d failure(s))\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
