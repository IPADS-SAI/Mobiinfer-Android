#include "common.cuh"

static __device__ __forceinline__ void dequantize_q1_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q1_0 * x = (const block_q1_0 *) vx;

    const float d = x[ib].d;

    const int bit_index_0 = iqs;
    const int bit_index_1 = iqs + 1;

    const int byte_index_0 = bit_index_0 / 8;
    const int bit_offset_0 = bit_index_0 % 8;

    const int byte_index_1 = bit_index_1 / 8;
    const int bit_offset_1 = bit_index_1 % 8;

    // Extract bits: 1 = +d, 0 = -d (branchless)
    const int bit_0 = (x[ib].qs[byte_index_0] >> bit_offset_0) & 1;
    const int bit_1 = (x[ib].qs[byte_index_1] >> bit_offset_1) & 1;

    v.x = (2*bit_0 - 1) * d;
    v.y = (2*bit_1 - 1) * d;
}

static __device__ __forceinline__ void dequantize_q4_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q4_0 * x = (const block_q4_0 *) vx;

    const float d = x[ib].d;

    const int vui = x[ib].qs[iqs];

    v.x = vui & 0xF;
    v.y = vui >> 4;

    v.x = (v.x - 8.0f) * d;
    v.y = (v.y - 8.0f) * d;
}

static __device__ __forceinline__ void dequantize_q4_1(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q4_1 * x = (const block_q4_1 *) vx;

    const float2 dm = __half22float2(x[ib].dm);

    const int vui = x[ib].qs[iqs];

    v.x = vui & 0xF;
    v.y = vui >> 4;

    v.x = (v.x * dm.x) + dm.y;
    v.y = (v.y * dm.x) + dm.y;
}

static __device__ __forceinline__ void dequantize_q5_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q5_0 * x = (const block_q5_0 *) vx;

    const float d = x[ib].d;

    uint32_t qh;
    memcpy(&qh, x[ib].qh, sizeof(qh));

    const int xh_0 = ((qh >> (iqs +  0)) << 4) & 0x10;
    const int xh_1 = ((qh >> (iqs + 12))     ) & 0x10;

    v.x = ((x[ib].qs[iqs] & 0xf) | xh_0);
    v.y = ((x[ib].qs[iqs] >>  4) | xh_1);

    v.x = (v.x - 16.0f) * d;
    v.y = (v.y - 16.0f) * d;
}

static __device__ __forceinline__ void dequantize_q5_1(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q5_1 * x = (const block_q5_1 *) vx;

    const float2 dm = __half22float2(x[ib].dm);

    uint32_t qh;
    memcpy(&qh, x[ib].qh, sizeof(qh));

    const int xh_0 = ((qh >> (iqs +  0)) << 4) & 0x10;
    const int xh_1 = ((qh >> (iqs + 12))     ) & 0x10;

    v.x = ((x[ib].qs[iqs] & 0xf) | xh_0);
    v.y = ((x[ib].qs[iqs] >>  4) | xh_1);

    v.x = (v.x * dm.x) + dm.y;
    v.y = (v.y * dm.x) + dm.y;
}

static __device__ __forceinline__ void dequantize_q8_0(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_q8_0 * x = (const block_q8_0 *) vx;

    const float d = x[ib].d;

    v.x = x[ib].qs[iqs + 0];
    v.y = x[ib].qs[iqs + 1];

    v.x *= d;
    v.y *= d;
}

static __device__ __forceinline__ void dequantize_iq4_nl(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_iq4_nl * x = (const block_iq4_nl *) vx;

    const float d = x[ib].d;

    const int vui = x[ib].qs[iqs];

    v.x = d * (float) kvalues_iq4nl[vui & 0xF];
    v.y = d * (float) kvalues_iq4nl[vui >>  4];
}

static __device__ __forceinline__ void dequantize_iq2_nl_g16(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_iq2_nl_g16 * x = (const block_iq2_nl_g16 *) vx;

    const float d = ggml_cuda_ue5m3_to_fp32(x[ib].d);

    const int j0 = iqs;
    const int j1 = iqs + 1;

    const uint8_t q0 = (x[ib].qs[j0 >> 2] >> (2 * (j0 & 3))) & 3u;
    const uint8_t q1 = (x[ib].qs[j1 >> 2] >> (2 * (j1 & 3))) & 3u;

    v.x = d * (float) kvalues_iq2nl[q0];
    v.y = d * (float) kvalues_iq2nl[q1];
}

static __device__ __forceinline__ void dequantize_iq3_nl_g16(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_iq3_nl_g16 * x = (const block_iq3_nl_g16 *) vx;

    const float d = ggml_cuda_ue5m3_to_fp32(x[ib].d);

    const int j0 = iqs;
    const int j1 = iqs + 1;

    const uint8_t lo2_0 = (x[ib].qs[j0 >> 2] >> (2 * (j0 & 3))) & 3u;
    const uint8_t hi1_0 = (x[ib].qs[4 + (j0 >> 3)] >> (j0 & 7)) & 1u;
    const uint8_t lo2_1 = (x[ib].qs[j1 >> 2] >> (2 * (j1 & 3))) & 3u;
    const uint8_t hi1_1 = (x[ib].qs[4 + (j1 >> 3)] >> (j1 & 7)) & 1u;

    v.x = d * (float) kvalues_iq3nl[lo2_0 | (hi1_0 << 2)];
    v.y = d * (float) kvalues_iq3nl[lo2_1 | (hi1_1 << 2)];
}

static __device__ __forceinline__ void dequantize_iq5_nl_g16(const void * vx, const int64_t ib, const int iqs, float2 & v){
    const block_iq5_nl_g16 * x = (const block_iq5_nl_g16 *) vx;

    const float d = ggml_cuda_ue5m3_to_fp32(x[ib].d);

    const int j0 = iqs;
    const int j1 = iqs + 1;

    const uint8_t lo4_0 = (x[ib].ql[j0 >> 1] >> (4 * (j0 & 1))) & 0x0Fu;
    const uint8_t hi1_0 = (x[ib].qh[j0 >> 3] >> (j0 & 7)) & 1u;
    const uint8_t lo4_1 = (x[ib].ql[j1 >> 1] >> (4 * (j1 & 1))) & 0x0Fu;
    const uint8_t hi1_1 = (x[ib].qh[j1 >> 3] >> (j1 & 7)) & 1u;

    v.x = d * (float) kvalues_iq5nl[lo4_0 | (hi1_0 << 4)];
    v.y = d * (float) kvalues_iq5nl[lo4_1 | (hi1_1 << 4)];
}
