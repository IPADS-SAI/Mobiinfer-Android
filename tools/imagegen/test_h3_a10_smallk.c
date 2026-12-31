#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

static uint32_t g_hash = 2166136261u;
static void hash_bytes(const void * p, size_t n) {
    const uint8_t * b = (const uint8_t *) p;
    for (size_t i = 0; i < n; i++) { g_hash ^= b[i]; g_hash *= 16777619u; }
}

static inline float f16_bits_to_f32(uint16_t h) {
    __fp16 v; memcpy(&v, &h, sizeof(v)); return (float) v;
}
static inline uint16_t f32_to_f16_bits(float f) {
    __fp16 v = (__fp16) f; uint16_t h; memcpy(&h, &v, sizeof(h)); return h;
}
static inline uint32_t f32_bits(float f) {
    uint32_t u; memcpy(&u, &f, 4); return u;
}

static uint32_t rng_state = 123456789u;
static uint32_t rng32(void) { rng_state = rng_state * 1664525u + 1013904223u; return rng_state; }

static const uint16_t special_h[20] = {
    0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400,
    0x3c00, 0xbc00, 0x3c01, 0xbc01, 0x3e00, 0xbe00, 0x7bff, 0xfbff,
    0x4000, 0xc000, 0x3800, 0xb800
};

static int run_case(ggml_backend_t backend, int64_t K, int64_t M, int64_t C, int src1_f16) {
    struct ggml_init_params ip = { .mem_size = 64ull * 1024 * 1024, .mem_buffer = NULL, .no_alloc = true };
    struct ggml_context * ctx = ggml_init(ip);
    if (!ctx) { printf("ctx fail\n"); return 1; }
    enum ggml_type btype = src1_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
    struct ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, K, M, C);
    struct ggml_tensor * b = ggml_new_tensor_3d(ctx, btype, K, 1, C);
    struct ggml_tensor * c = ggml_mul_mat(ctx, a, b);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { printf("alloc fail K=%lld M=%lld C=%lld\n", (long long)K, (long long)M, (long long)C); return 1; }

    uint16_t * ah = (uint16_t *) malloc((size_t) K * M * C * sizeof(uint16_t));
    uint16_t * bh = (uint16_t *) malloc((size_t) K * C * sizeof(uint16_t));
    float * bf = src1_f16 ? NULL : (float *) malloc((size_t) K * C * sizeof(float));
    uint16_t * bconv = (uint16_t *) malloc((size_t) K * C * sizeof(uint16_t));
    float * out = (float *) malloc((size_t) M * C * sizeof(float));
    float * ref = (float *) malloc((size_t) M * C * sizeof(float));

    for (int64_t i = 0; i < K * M * C; i++) {
        uint32_t r = rng32();
        if ((r & 0x3f) == 0) ah[i] = special_h[(r >> 8) % 20];
        else {
            float v = ((int)(r & 0xffff) - 32768) / 4096.0f * (float)(1 + ((r >> 16) & 7));
            ah[i] = f32_to_f16_bits(v);
        }
    }
    for (int64_t i = 0; i < K * C; i++) {
        uint32_t r = rng32();
        if ((r & 0x3f) == 0) {
            uint16_t h = special_h[(r >> 8) % 20];
            if (src1_f16) bh[i] = h; else bf[i] = f16_bits_to_f32(h);
        } else {
            float v = ((int)(r & 0x7fff) - 16384) / 8192.0f * (float)(1 + ((r >> 16) & 7));
            if (src1_f16) bh[i] = f32_to_f16_bits(v); else bf[i] = v;
        }
        if (src1_f16) bconv[i] = bh[i];
        else bconv[i] = f32_to_f16_bits(bf[i]);
    }

    ggml_backend_tensor_set(a, ah, 0, (size_t) K * M * C * sizeof(uint16_t));
    if (src1_f16) ggml_backend_tensor_set(b, bh, 0, (size_t) K * C * sizeof(uint16_t));
    else ggml_backend_tensor_set(b, bf, 0, (size_t) K * C * sizeof(float));
    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(gf, c);
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        printf("compute fail K=%lld M=%lld C=%lld\n", (long long)K, (long long)M, (long long)C);
        return 1;
    }
    ggml_backend_tensor_get(c, out, 0, (size_t) M * C * sizeof(float));

    for (int64_t ch = 0; ch < C; ch++) {
        for (int64_t m = 0; m < M; m++) {
            double s = 0.0;
            for (int64_t k = 0; k < K; k++) {
                float x = f16_bits_to_f32(ah[k + K * (m + M * ch)]);
                float y = f16_bits_to_f32(bconv[k + K * ch]);
                s += (double)(x * y);
            }
            ref[m + M * ch] = (float) s;
        }
    }

    long mismatch = 0;
    double max_abs = 0.0;
    uint32_t first_bad = 0;
    for (int64_t i = 0; i < M * C; i++) {
        if (f32_bits(out[i]) != f32_bits(ref[i])) {
            mismatch++;
            float d = fabsf(out[i] - ref[i]);
            if (d > max_abs) max_abs = d;
            if (!first_bad) first_bad = (uint32_t)(i + 1);
        }
    }
    hash_bytes(out, (size_t) M * C * sizeof(float));
    printf("CASE K=%2lld M=%7lld C=%2lld src1=%s mismatch=%ld max_abs=%.9g first_bad=%u\n",
           (long long)K, (long long)M, (long long)C, src1_f16 ? "F16" : "F32",
           mismatch, max_abs, first_bad);

    free(ah); free(bh); if (bf) free(bf); free(bconv); free(out); free(ref);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return 0;
}

int main(void) {
    ggml_backend_t backend = ggml_backend_cpu_init();
    if (!backend) { printf("cpu init fail\n"); return 2; }
    ggml_backend_cpu_set_n_threads(backend, 4);
    const int64_t Ks[] = {1, 2, 3, 4, 7, 11, 12, 13, 15, 16, 17, 24, 31};
    const int64_t Ms[] = {1, 2, 3, 4, 17, 1000};
    int rc = 0;
    // scalar double reference matches the fast path for K < 32
    for (size_t i = 0; i < sizeof(Ks)/sizeof(Ks[0]) && !rc; i++)
        for (size_t j = 0; j < sizeof(Ms)/sizeof(Ms[0]) && !rc; j++)
            rc = run_case(backend, Ks[i], Ms[j], 1, 0);
    // K boundary: 32/33 take the generic SIMD path (hash compared vs baseline lib)
    const int64_t Kb[] = {32, 33};
    const int64_t Mb[] = {1, 4, 17, 1000};
    for (size_t i = 0; i < 2 && !rc; i++)
        for (size_t j = 0; j < 4 && !rc; j++)
            rc = run_case(backend, Kb[i], Mb[j], 1, 0);
    // src1 = F16 (depthwise down-conv broadcast form), 2D and 3D
    const int64_t Kf[] = {1, 12, 31};
    const int64_t Mf[] = {2, 17, 1000};
    for (size_t i = 0; i < 3 && !rc; i++)
        for (size_t j = 0; j < 3 && !rc; j++)
            rc = run_case(backend, Kf[i], Mf[j], 1, 1);
    if (!rc) rc = run_case(backend, 12, 17, 3, 0);
    if (!rc) rc = run_case(backend, 12, 185, 8, 0);
    if (!rc) rc = run_case(backend, 12, 17, 3, 1);
    if (!rc) rc = run_case(backend, 12, 185, 8, 1);
    if (!rc) rc = run_case(backend, 33, 17, 3, 1);
    // production shapes (up-conv matvec, 2 streams via C=1; down-conv broadcast)
    if (!rc) rc = run_case(backend, 12, 481536, 1, 0);
    if (!rc) rc = run_case(backend, 12, 473848, 1, 0);
    if (!rc) rc = run_case(backend, 12, 189440, 1, 0);
    if (!rc) rc = run_case(backend, 12, 185, 512, 0);
    printf("HASH %08x RC %d\n", g_hash, rc);
    ggml_backend_free(backend);
    return rc;
}
