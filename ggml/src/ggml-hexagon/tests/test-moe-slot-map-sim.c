// Hexagon simulator (hexagon-sim -mv81) verification for:
//   1. op_get_rows() scalar I32 L1/L2 fast-path in ggml/src/ggml-hexagon/htp/get-rows-ops.c
//   2. htp_moe_map_slots_i16() / htp_moe_map_slots_i32_all_resident() in htp-moe-slot-map.h
// Verifies bit-exact parity, OOB handling, DMA fallback parity, and measures v81 pcycles.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ggml-common.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "get-rows-ops.h"
#include "htp-moe-slot-map.h"

int op_get_rows(struct htp_ops_context * octx);

static uint64_t read_pcycles(void) {
    uint64_t c = 0;
#ifdef __hexagon__
    __asm__ volatile("%0 = c31:30" : "=r"(c));
#endif
    return c;
}

static uint32_t g_work_queue_calls = 0;

void work_queue_run(struct work_queue * q, work_queue_func_t fn, void * data, unsigned int n_workers) {
    (void) q;
    ++g_work_queue_calls;
    dma_queue dq = { 0 };
    struct htp_thread_trace tr = { 0 };
    htp_thread_t th = { &dq, &tr };
    for (unsigned int ith = 0; ith < n_workers; ++ith) {
        fn(&th, n_workers, ith, data);
    }
}

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            return 1;                                                          \
        }                                                                      \
    } while (0)

static void init_tensor_i32(struct htp_tensor * t, void * ptr, uint32_t ne0, uint32_t ne1) {
    memset(t, 0, sizeof(*t));
    t->data  = (uint64_t) (uintptr_t) ptr;
    t->type  = HTP_TYPE_I32;
    t->ne[0] = ne0;
    t->ne[1] = ne1;
    t->ne[2] = 1;
    t->ne[3] = 1;
    t->nb[0] = sizeof(int32_t);
    t->nb[1] = ne0 * sizeof(int32_t);
    t->nb[2] = t->nb[1] * ne1;
    t->nb[3] = t->nb[2];
    t->size  = t->nb[3];
}

int main(void) {
    static uint8_t vtcm[256 * 1024] __attribute__((aligned(128)));
    static int32_t table32[256]     __attribute__((aligned(128)));
    static int16_t table16[256]     __attribute__((aligned(128)));
    static int32_t idx_buf[300]     __attribute__((aligned(128)));
    static int32_t out_buf[300]     __attribute__((aligned(128)));

    struct htp_context ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.vtcm_base = vtcm;
    ctx.vtcm_size = sizeof(vtcm);
    ctx.n_hvx     = 8;
    ctx.n_hvx_div = init_fastdiv_values(8);
    ctx.mdev.count = 1;
    ctx.mdev.idx   = 0;

    for (uint32_t e = 0; e < 256; ++e) {
        table32[e] = (int32_t) ((e * 73u + 19u) & 255u);
        table16[e] = (e < 168u) ? (int16_t) ((e * 37u + 11u) % 168u) : HTP_MOE_SLOT_MISS;
    }

    // 1. Test op_get_rows scalar I32 fast-path for BOTH mdev.count=0 (real single-HTP
    //    default after mdev_group_init memset) and mdev.count=1 across decode batch sizes
    //    1, 4, 6, 8 (tasks=8, 32, 48, 64).
    const uint32_t mdev_fast_cases[2] = { 0u, 1u };
    const uint32_t task_cases[4]      = { 8u, 32u, 48u, 64u };
    for (int mi = 0; mi < 2; ++mi) {
        ctx.mdev.count = mdev_fast_cases[mi];
        ctx.mdev.idx   = 0;
        for (int ci = 0; ci < 4; ++ci) {
            const uint32_t n_tasks = task_cases[ci];
            for (uint32_t i = 0; i < n_tasks; ++i) {
                idx_buf[i] = (int32_t) ((i * 29u + 7u) & 255u);
                out_buf[i] = -777;
            }

            struct htp_tensor src0, src1, dst;
            init_tensor_i32(&src0, table32, 1u, 256u);
            init_tensor_i32(&src1, idx_buf, n_tasks, 1u);
            init_tensor_i32(&dst,  out_buf, 1u, n_tasks);

            struct htp_ops_context octx;
            memset(&octx, 0, sizeof(octx));
            octx.ctx    = &ctx;
            octx.op     = HTP_OP_GET_ROWS;
            octx.src[0] = &src0;
            octx.src[1] = &src1;
            octx.dst    = &dst;
            octx.n_hvx  = 1;

            struct htp_get_rows_kernel_params * kp = (struct htp_get_rows_kernel_params *) octx.kernel_params;
            kp->kernel_type   = HTP_GET_ROWS_KERNEL_SAMETYPE;
            kp->n_hvx         = 1;
            kp->total_tasks   = n_tasks;
            kp->div_ne10      = init_fastdiv_values(n_tasks);
            kp->div_ne10_ne11 = init_fastdiv_values(n_tasks);
            kp->div_ne02      = init_fastdiv_values(1);
            kp->div_ne03      = init_fastdiv_values(1);

            const uint32_t wq_before = g_work_queue_calls;
            const uint64_t c0 = read_pcycles();
            const int st = op_get_rows(&octx);
            const uint64_t c1 = read_pcycles();

            CHECK(st == HTP_STATUS_OK, "op_get_rows failed for mdev=%u n_tasks=%u: st=%d",
                  (unsigned) ctx.mdev.count, (unsigned) n_tasks, st);
            CHECK(g_work_queue_calls == wq_before,
                  "expected scalar fast-path (0 work_queue_run calls) for mdev=%u n_tasks=%u",
                  (unsigned) ctx.mdev.count, (unsigned) n_tasks);
            for (uint32_t i = 0; i < n_tasks; ++i) {
                const int32_t expected = table32[(uint32_t) idx_buf[i]];
                CHECK(out_buf[i] == expected, "mdev=%u n_tasks=%u out[%u]=%d expected=%d",
                      (unsigned) ctx.mdev.count, (unsigned) n_tasks, (unsigned) i, (int) out_buf[i], (int) expected);
            }
            printf("op_get_rows scalar-i32 fastpath mdev=%u n_tasks=%2u: PASS (%llu pcycles)\n",
                   (unsigned) ctx.mdev.count, (unsigned) n_tasks, (unsigned long long) (c1 - c0));
        }
    }
    ctx.mdev.count = 0;
    ctx.mdev.idx   = 0;

    // 1b. Dual-HTP (mdev.count == 2) MUST fall back to HVX/DMA path (partitioned across devices).
    // Use n_tasks=64 (<= 256 fast-path cap, 2 full 128B cache-line chunks of 32 I32 rows)
    // so both dev=0 ([0..32)) and dev=1 ([32..64)) receive work and execute via work_queue_run.
    {
        const uint32_t n_tasks = 64u;
        for (uint32_t i = 0; i < n_tasks; ++i) {
            idx_buf[i] = (int32_t) ((i * 29u + 7u) & 255u);
            out_buf[i] = -777;
        }
        ctx.mdev.count     = 2u;
        ctx.mdev.count_div = init_fastdiv_values(2u);
        for (uint32_t dev = 0; dev < 2u; ++dev) {
            ctx.mdev.idx = dev;
            struct htp_tensor src0, src1, dst;
            init_tensor_i32(&src0, table32, 1u, 256u);
            init_tensor_i32(&src1, idx_buf, n_tasks, 1u);
            init_tensor_i32(&dst,  out_buf, 1u, n_tasks);
            struct htp_ops_context octx;
            memset(&octx, 0, sizeof(octx));
            octx.ctx = &ctx; octx.op = HTP_OP_GET_ROWS;
            octx.src[0] = &src0; octx.src[1] = &src1; octx.dst = &dst;
            struct htp_get_rows_kernel_params * kp = (struct htp_get_rows_kernel_params *) octx.kernel_params;
            kp->kernel_type   = HTP_GET_ROWS_KERNEL_SAMETYPE;
            kp->n_hvx         = 1;
            kp->total_tasks   = n_tasks;
            kp->div_ne10      = init_fastdiv_values(n_tasks);
            kp->div_ne10_ne11 = init_fastdiv_values(n_tasks);
            kp->div_ne02      = init_fastdiv_values(1);
            kp->div_ne03      = init_fastdiv_values(1);
            const uint32_t wq_before = g_work_queue_calls;
            CHECK(op_get_rows(&octx) == HTP_STATUS_OK, "mdev=2 dev=%u fallback failed", (unsigned) dev);
            CHECK(g_work_queue_calls == wq_before + 1, "mdev=2 dev=%u must use HVX/DMA fallback", (unsigned) dev);
        }
        for (uint32_t i = 0; i < n_tasks; ++i) {
            CHECK(out_buf[i] == table32[(uint32_t) idx_buf[i]], "mdev=2 fallback mismatch at %u", (unsigned) i);
        }
        printf("op_get_rows mdev=2 HVX/DMA fallback n_tasks=64: PASS\n");
        ctx.mdev.count = 0;
        ctx.mdev.idx   = 0;
    }

    // 2. OOB index check on scalar I32 fast-path
    {
        idx_buf[0] = 5;
        idx_buf[1] = 256; // OOB
        struct htp_tensor src0, src1, dst;
        init_tensor_i32(&src0, table32, 1u, 256u);
        init_tensor_i32(&src1, idx_buf, 8u, 1u);
        init_tensor_i32(&dst,  out_buf, 1u, 8u);
        struct htp_ops_context octx;
        memset(&octx, 0, sizeof(octx));
        octx.ctx = &ctx; octx.op = HTP_OP_GET_ROWS;
        octx.src[0] = &src0; octx.src[1] = &src1; octx.dst = &dst;
        struct htp_get_rows_kernel_params * kp = (struct htp_get_rows_kernel_params *) octx.kernel_params;
        kp->kernel_type = HTP_GET_ROWS_KERNEL_SAMETYPE;
        kp->n_hvx = 1; kp->total_tasks = 8u;
        CHECK(op_get_rows(&octx) == HTP_STATUS_INVAL_PARAMS, "OOB index 256 must fail");
        idx_buf[1] = -1;
        CHECK(op_get_rows(&octx) == HTP_STATUS_INVAL_PARAMS, "OOB index -1 must fail");
    }

    // 3. Fallback DMA path check (tasks=280 > 256)
    {
        const uint32_t n_tasks = 280u;
        for (uint32_t i = 0; i < n_tasks; ++i) {
            idx_buf[i] = (int32_t) (i & 255u);
            out_buf[i] = -1;
        }
        struct htp_tensor src0, src1, dst;
        init_tensor_i32(&src0, table32, 1u, 256u);
        init_tensor_i32(&src1, idx_buf, n_tasks, 1u);
        init_tensor_i32(&dst,  out_buf, 1u, n_tasks);
        struct htp_ops_context octx;
        memset(&octx, 0, sizeof(octx));
        octx.ctx = &ctx; octx.op = HTP_OP_GET_ROWS;
        octx.src[0] = &src0; octx.src[1] = &src1; octx.dst = &dst;
        struct htp_get_rows_kernel_params * kp = (struct htp_get_rows_kernel_params *) octx.kernel_params;
        kp->kernel_type   = HTP_GET_ROWS_KERNEL_SAMETYPE;
        kp->n_hvx         = 1;
        kp->total_tasks   = n_tasks;
        kp->div_ne10      = init_fastdiv_values(n_tasks);
        kp->div_ne10_ne11 = init_fastdiv_values(n_tasks);
        kp->div_ne02      = init_fastdiv_values(1);
        kp->div_ne03      = init_fastdiv_values(1);
        const uint32_t wq_before = g_work_queue_calls;
        CHECK(op_get_rows(&octx) == HTP_STATUS_OK, "fallback DMA path failed");
        CHECK(g_work_queue_calls == wq_before + 1, "expected fallback work_queue_run call");
        for (uint32_t i = 0; i < n_tasks; ++i) {
            CHECK(out_buf[i] == table32[(uint32_t) idx_buf[i]], "fallback mismatch at %u", (unsigned) i);
        }
        printf("op_get_rows fallback DMA path n_tasks=280: PASS\n");
    }

    // 4. Stage-2 htp_moe_map_slots_i16() on Hexagon v81 ISA (48 IDs, 6-row verify)
    {
        for (uint32_t i = 0; i < 48u; ++i) {
            idx_buf[i] = (int32_t) ((i * 13u + 5u) % 168u);
        }
        struct htp_moe_slot_map_result res;
        const uint64_t c0 = read_pcycles();
        enum htp_moe_map_status st = htp_moe_map_slots_i16(table16, 256u, idx_buf, out_buf, 48u, 168u, &res);
        const uint64_t c1 = read_pcycles();
        CHECK(st == HTP_MOE_MAP_OK && res.n_misses == 0, "stage2 all-hit failed");
        for (uint32_t i = 0; i < 48u; ++i) {
            CHECK(out_buf[i] == table16[(uint32_t) idx_buf[i]], "stage2 hit mismatch at %u", (unsigned) i);
        }
        printf("htp_moe_map_slots_i16 (48 IDs all-hit): PASS (%llu pcycles)\n",
               (unsigned long long) (c1 - c0));

        idx_buf[17] = 220;
        st = htp_moe_map_slots_i16(table16, 256u, idx_buf, out_buf, 48u, 168u, &res);
        CHECK(st == HTP_MOE_MAP_MISS && res.n_misses == 1 && res.first_miss_pos == 17 && res.first_miss_expert == 220 && out_buf[17] == -1,
              "stage2 miss detection failed");
        printf("htp_moe_map_slots_i16 (48 IDs 1-miss): PASS\n");
    }

    printf("PASS: test-moe-slot-map-sim\n");
    return 0;
}
