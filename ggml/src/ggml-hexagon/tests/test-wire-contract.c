// The AP (C++) and DSP (C) share this wire contract. This test pins ABI v11.
// Compile in both languages, including -DNDEBUG, with run-wire-contract-test.sh.
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "ggml.h"
#include "htp/htp-ops.h"

#define PIN(value, expected) HTP_OPBUF_STATIC_ASSERT((value) == (expected), #value " changed")
#define FIELD(type, member, offset) PIN(offsetof(struct type, member), offset)

PIN(HTP_IFACE_ABI_VERSION, 11);
PIN(HTP_PROF_INT_HMX_SHIFT, 16);
PIN(HTP_PROF_INT_HMX_MAX, 0xfffu);
PIN(HTP_PROF_INT_HMX_PAIR, 0x8000u);
PIN(HTP_PROF_INT_HMX_GLU, 0x4000u);
PIN(HTP_PROF_INT_HMX_CACHE, 0x2000u);
PIN(HTP_PROF_INT_HMX_DDR, 0x1000u);
PIN(HTP_PROF_MOE_F16_DOWN, 0x800u);
PIN(HTP_TYPE_Q5_0, 6);
PIN(HTP_TYPE_Q5_1, 7);
PIN(HTP_OPBATCH_ABI_MAGIC, 0x4f505333u);
PIN(HTP_OPBUF_STATS_VERSION, 2u);
PIN(HTP_STATUS_OK, 1);
PIN(HTP_STATUS_INTERNAL_ERR, 2);
PIN(HTP_STATUS_NO_SUPPORT, 3);
PIN(HTP_STATUS_INVAL_PARAMS, 4);
PIN(HTP_STATUS_VTCM_TOO_SMALL, 5);
PIN(HTP_STATUS_MOE_MISS, 6);
PIN(HTP_ERR_UNMAP_UNCONFIRMED, 0x8000deadu);
PIN(HTP_OP_MUL, 0);
PIN(HTP_OP_ADD, 1);
PIN(HTP_OP_SUB, 2);
PIN(HTP_OP_DIV, 3);
PIN(HTP_OP_MUL_MAT, 4);
PIN(HTP_OP_MUL_MAT_ID, 5);
PIN(HTP_OP_MUL_MAT_ID_SLAB, 83);
PIN(HTP_OP_MUL_MAT_ID_SLAB_NX, 84);
PIN(HTP_OP_MUL_MAT_ID_SLAB_N, 85);
PIN(HTP_OP_MUL_MAT_ID_REGISTRY, 86);
PIN(HTP_OP_MUL_MAT_ID_CHUNKS, 87);
PIN(HTP_OP_MUL_MAT_ID_CHUNKS_NX, 88);
PIN(HTP_OP_MOE_MAP_SLOTS, 89);
PIN(HTP_OP_INVALID, 90);

#define TYPE(name) PIN((int) HTP_TYPE_##name, (int) GGML_TYPE_##name)
TYPE(F32); TYPE(F16); TYPE(Q4_0); TYPE(Q4_1); TYPE(Q5_0); TYPE(Q5_1); TYPE(Q8_0);
TYPE(Q2_K); TYPE(Q3_K); TYPE(Q4_K); TYPE(Q5_K); TYPE(Q6_K);
TYPE(IQ3_XXS); TYPE(IQ4_NL); TYPE(I16); TYPE(I32); TYPE(I64); TYPE(BF16); TYPE(MXFP4); TYPE(Q1_0); TYPE(Q2_0); TYPE(IQ2_NL); TYPE(IQ3_NL); TYPE(IQ2_NL_G16); TYPE(IQ3_NL_G16); TYPE(IQ5_NL_G16); TYPE(TQ4_0); TYPE(TQ3_0);

PIN(sizeof(struct htp_tensor), 56);
FIELD(htp_tensor, data, 0);
FIELD(htp_tensor, size, 8);
FIELD(htp_tensor, flags, 12);
FIELD(htp_tensor, type, 16);
FIELD(htp_tensor, bi, 20);
FIELD(htp_tensor, ti, 22);
FIELD(htp_tensor, ne, 24);
FIELD(htp_tensor, nb, 40);
PIN(sizeof(struct htp_buf_desc), 32);
FIELD(htp_buf_desc, fixed_va, 24);
PIN(sizeof(struct htp_op_desc), 232);
FIELD(htp_op_desc, params, 8);
FIELD(htp_op_desc, kernel_params, 72);
FIELD(htp_op_desc, src, 200);
FIELD(htp_op_desc, dst, 220);
PIN(sizeof(struct htp_trace_desc), 8);
PIN(sizeof(struct htp_prof_desc), 48);
PIN(sizeof(struct htp_opbatch_req), 32);
FIELD(htp_opbatch_req, seq, 0);
FIELD(htp_opbatch_req, n_bufs, 8);
FIELD(htp_opbatch_req, dma_pace_ap, 24);
FIELD(htp_opbatch_req, dma_pace_flags, 28);
PIN(sizeof(struct htp_opbatch_rsp), 192);
FIELD(htp_opbatch_rsp, status, 24);
FIELD(htp_opbatch_rsp, n_traces, 44);
FIELD(htp_opbatch_rsp, abi_magic, 84);
FIELD(htp_opbatch_rsp, miss_node_idx, 88);
FIELD(htp_opbatch_rsp, opbuf, 96);
FIELD(htp_opbatch_rsp, dma_stats, 168);

static int failures;

static void check(int condition, const char * message) {
    if (!condition) {
        fprintf(stderr, "FAIL %s\n", message);
        failures++;
    }
}

int main(void) {
    // Check the production response guards over truncated, current and oversized
    // messages, including invalid queue-buffer counts. Keep checks active in Release.
    for (uint32_t size = 0; size <= 256; size++) {
        for (uint32_t buffers = 0; buffers < 4; buffers++) {
            check(htp_opbatch_rsp_size_ok(size, buffers) == (size == 192 && buffers == 1),
                  "response size/buffer acceptance");
        }
    }
    check(!htp_opbatch_rsp_size_ok(UINT32_MAX, 1), "oversized response");
    check(!htp_opbatch_rsp_size_ok(192, UINT32_MAX), "invalid buffer count");
    check(htp_opbatch_rsp_magic_ok(HTP_OPBATCH_ABI_MAGIC), "current response magic");
    check(!htp_opbatch_rsp_magic_ok(0), "missing response magic");
    check(!htp_opbatch_rsp_magic_ok(0x4f505331u), "legacy OPS1 response magic");
    check(!htp_opbatch_rsp_magic_ok(0x4f505332u), "legacy OPS2 response magic");
    for (uint32_t bit = 0; bit < 32; bit++) {
        check(!htp_opbatch_rsp_magic_ok(HTP_OPBATCH_ABI_MAGIC ^ (UINT32_C(1) << bit)),
              "mismatched response magic");
    }

    // Overflow-safe opbatch descriptor block size checks (DION-38 / ARCH-04).
    {
        uint64_t req = 0;
        check(htp_opbatch_mem_size_ok(0, 0, 0, 0, 4, 0, &req) == 1 && req == 0,
              "empty opbatch accepted");
        // Exact required size: 2*32 + 3*56 + 4*(232+48) + 4*10*8 = 64+168+1120+320 = 1672
        check(htp_opbatch_mem_size_ok(1672, 2, 3, 4, 4, 10, &req) == 1 && req == 1672,
              "exact opbatch block size accepted");
        check(htp_opbatch_mem_size_ok(1671, 2, 3, 4, 4, 10, &req) == 0 && req == 1672,
              "1-byte short opbatch block rejected");
        // Classic 32-bit wrap-around: 32 * 0x08000001 == 32 (mod 2^32), actual = 4 GiB + 32.
        check(htp_opbatch_mem_size_ok(64, 0x08000001u, 0, 0, 1, 0, &req) == 0 &&
              req == (uint64_t) sizeof(struct htp_buf_desc) * 0x08000001ULL,
              "32-bit n_bufs multiplication wrap rejected");
        // Trace multiplication overflow: 8 * 0x20000001 * 8 wraps 32-bit to 64 bytes.
        check(htp_opbatch_mem_size_ok(128, 0, 0, 0, 8, 0x20000001u, &req) == 0 &&
              req == 8ULL * 0x20000001ULL * 8ULL,
              "32-bit trace size wrap rejected");
        // Sum wrap-around across all regions.
        check(htp_opbatch_mem_size_ok(UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, 4, UINT32_MAX, &req) == 0,
              "all-max counts rejected");
    }
    if (failures) {
        return 1;
    }
    printf("wire ABI v%d passed layout, enum, response and opbatch overflow checks\n", HTP_IFACE_ABI_VERSION);
    return 0;
}
