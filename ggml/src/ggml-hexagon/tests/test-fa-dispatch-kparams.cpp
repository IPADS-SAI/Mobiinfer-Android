// Host-only contract unit test for FlashAttention HVX vs HMX dispatch policy (DION-23):
//   - Narrow-batch M in [2..4] with eff_G = M * G <= FA_HVX_G_MAX and broadcast-free mask
//     competes on HVX KV-group/Split-K instead of unconditionally forcing HMX.
//   - Wide batches (M > 4, eff_G > FA_HVX_G_MAX, prefill, non-broadcast masks, DK == 256
//     with n_kv < total_threads) stay on HMX.
//   - Low eff_G <= 4 (e.g. 16/8 M=1/2, 32/8 M=1, 16/4 M=1) stays on HVX across decode S
//     where HMX tile utilization is <= 12.5%.
//   - eff_G in [5..8] (32/4, 16/2, 32/8 M=2, 16/8 M=4) and non-power-of-2 G (G=6, 7)
//     use architecture-scaled HVX->HMX crossover thresholds.
//   - VTCM layout budget accounts for 2 * n_hvx zero-copy Split-K accumulator slots.
//
// Links directly against real htp-kparams.cpp, htp-fusion.cpp, htp-opnode.cpp, and ggml.c.

#include "ggml.h"
#include "ggml-impl.h"
#include "htp-common.h"
#include "htp-fusion.h"
#include "htp-fusion-internal.h"
#include "htp-kparams.h"
#include "htp/flash-attn-ops.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int      opt_arch                       = 81;
size_t   opt_ndev                       = 1;
size_t   opt_nhvx                       = 8;
int      opt_nhmx                       = 1;
size_t   opt_vmem                       = 0;
int      opt_etm                        = 0;
int      opt_verbose                    = 0;
int      opt_profile                    = 0;
bool     opt_hostbuf                    = false;
bool     opt_dma64                      = false;
int      opt_power_mode                 = 0;
size_t   opt_mbuf_dyn                   = 0;
size_t   opt_mbuf_static                = 0;
size_t   opt_mbuf_total                 = 0;
int      opt_mm_select                  = 2;
bool     opt_moe_hmx_pipeline           = false;
bool     opt_moe_hmx_serial             = false;
int      opt_mm_moe_hvx_first_max_nrows = 0;
int      opt_mm_dense_hvx_max_rows      = -1;
int      opt_fa_select                  = 2;
int      opt_fa_split                   = 0;
int      opt_li_select                  = 0;
int      opt_gdn_select                 = 0;
int      opt_ar_select                  = 0;
int      opt_ar_scatter                 = 0;
int      opt_opbatch                    = 1024;
int      opt_opqueue                    = 16;
int      opt_optrace                    = 0;
int      opt_oppoll                     = 0;
uint64_t opt_opfusion                   = 1;
int      opt_vtcm_pin                   = 0;
int      opt_rt_repack                  = 1;
int      opt_fuse_wnorm                 = 1;

struct ggml_hexagon_session {
    const char * name       = "HTP0";
    size_t       vtcm_size  = 8u * 1024u * 1024u;
    uint32_t     n_hvx      = 8;
    uint32_t     n_hmx      = 1;
    uint32_t     mdev_count = 1;
    uint32_t     caps       = 0xffffffffu;
};

const char * htp_session_name(const ggml_hexagon_session * s) { return s->name; }
size_t       htp_session_vtcm_size(const ggml_hexagon_session * s) { return s->vtcm_size; }
uint32_t     htp_session_n_hvx(const ggml_hexagon_session * s) { return s->n_hvx; }
uint32_t     htp_session_n_hmx(const ggml_hexagon_session * s) { return s->n_hmx; }
uint32_t     htp_session_mdev_count(const ggml_hexagon_session * s) { return s->mdev_count; }
bool         htp_session_has_capability(const ggml_hexagon_session * s, uint32_t cap) { return (s->caps & cap) != 0; }
bool         htp_session_tensor_is_extended(const ggml_hexagon_session *, const ggml_tensor *) { return false; }

bool ggml_hexagon_tensor_extra_is_owned(const ggml_tensor * t) { return t && t->extra != nullptr; }
bool ggml_hexagon_tensor_is_pending_compact(const ggml_tensor *) { return false; }
void ggml_hexagon_tensor_mark_pending_compact(ggml_tensor *) {}
void ggml_hexagon_tensor_forget_pending_compact(ggml_tensor *) {}
bool ggml_hexagon_slab_meta_get(const ggml_tensor *, struct ggml_hexagon_slab_meta *) { return false; }
bool ggml_hexagon_slab_nx_fuse_enabled() { return true; }
void ggml_hexagon_slab_note_nx_fusion(bool) {}

extern "C" {
void ggml_critical_section_start(void) {}
void ggml_critical_section_end(void) {}
bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t) { return false; }
enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t) { return GGML_BACKEND_BUFFER_USAGE_ANY; }
const char * ggml_backend_buffer_name(ggml_backend_buffer_t) { return "mock"; }
void ggml_backend_tensor_memset(ggml_tensor * t, uint8_t value, size_t offset, size_t size) {
    std::memset((uint8_t *) t->data + offset, value, size);
}
void ggml_backend_tensor_set(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    std::memcpy((uint8_t *) t->data + offset, data, size);
}
}

static int g_failures = 0;
static void check(bool cond, const char * msg) {
    if (!cond) {
        std::printf("FAIL: %s\n", msg);
        ++g_failures;
    } else {
        std::printf("ok    %s\n", msg);
    }
}

static uint8_t solve_fa_kernel_kv(
    const ggml_hexagon_session & sess,
    int64_t nh, int64_t nkv, int64_t DK, int64_t DV, int64_t S, int64_t M,
    ggml_type k_type,
    ggml_type v_type,
    bool with_mask = true,
    int64_t mask_ne1 = -1,
    int64_t mask_ne2 = 1,
    uint32_t * out_vtcm = nullptr
) {
    std::vector<uint8_t> mem(2u * 1024u * 1024u);
    struct ggml_init_params ip = { mem.size(), mem.data(), true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DK, M, nh, 1);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, k_type,        DK, S, nkv, 1);
    ggml_tensor * v = ggml_new_tensor_4d(ctx, v_type,        DV, S, nkv, 1);
    ggml_tensor * m = nullptr;
    if (with_mask) {
        const int64_t mne1 = (mask_ne1 >= 0) ? mask_ne1 : M;
        m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, S, mne1, mask_ne2, 1);
    }
    ggml_tensor * fa = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / std::sqrt((float) DK), 0.0f, 0.0f);

    uintptr_t addr = 0x10000000ull;
    auto set_addr = [&](ggml_tensor * t) {
        if (!t) return;
        t->data = (void *) addr;
        addr += (ggml_nbytes(t) + 0x10000ull) & ~0xFFFFull;
    };
    set_addr(q); set_addr(k); set_addr(v); set_addr(m); set_addr(fa);

    htp_opnode node(HTP_OP_FLASH_ATTN_EXT, fa);
    const bool ok = htp_kparams_solve(&sess, node);
    uint8_t ktype = HTP_FA_KERNEL_UNSUPPORTED;
    if (ok) {
        const auto * kp = node.kparams<htp_fa_kernel_params>();
        ktype = kp->kernel_type;
        if (out_vtcm) *out_vtcm = kp->vtcm_size;
    }
    ggml_free(ctx);
    return ktype;
}

static uint8_t solve_fa_kernel(
    const ggml_hexagon_session & sess,
    int64_t nh, int64_t nkv, int64_t DK, int64_t DV, int64_t S, int64_t M,
    ggml_type kv_type = GGML_TYPE_F16,
    bool with_mask = true,
    int64_t mask_ne1 = -1,
    int64_t mask_ne2 = 1,
    uint32_t * out_vtcm = nullptr
) {
    return solve_fa_kernel_kv(sess, nh, nkv, DK, DV, S, M, kv_type, kv_type, with_mask, mask_ne1, mask_ne2, out_vtcm);
}

int main() {
    std::printf("=== FlashAttention HVX vs HMX dispatch contract tests ===\n");
    opt_fa_select = 2;

    ggml_hexagon_session v79{ "HTP0-v79", 8u << 20, 6, 1, 1, 0xffffffffu };
    ggml_hexagon_session v81{ "HTP0-v81", 8u << 20, 8, 1, 1, 0xffffffffu };
    ggml_hexagon_session v73{ "HTP0-v73", 4u << 20, 4, 1, 1, 0xffffffffu };
    ggml_hexagon_session nohmx{ "HTP0-nohmx", 8u << 20, 6, 0, 1, 0xffffffffu };

    // MiniCPM-o 5.5 duplex prefill, decode and speculative verification shapes.
    for (const ggml_hexagon_session * sess : {&v79, &v81, &nohmx}) {
        const auto expected = sess->n_hmx ? HTP_FA_KERNEL_HMX : HTP_FA_KERNEL_HVX;
        for (const int64_t context : {512, 4096}) {
            for (const int64_t batch : {1, 4, 512}) {
                char message[128];
                std::snprintf(message, sizeof(message), "%s 16/2 D256 Q8 S=%lld M=%lld",
                    sess->name, (long long) context, (long long) batch);
                check(solve_fa_kernel(*sess, 16, 2, 256, 256, context, batch, GGML_TYPE_Q8_0) == expected, message);
            }
        }
    }

    // 1. Low eff_G <= 4 (16/8 M=1/2, 32/8 M=1, 16/4 M=1): HVX beats HMX across decode S
    check(solve_fa_kernel(v79, 16, 8, 128, 128,  256, 1) == HTP_FA_KERNEL_HVX, "v79 16/8 S=256 M=1 -> HVX");
    check(solve_fa_kernel(v79, 16, 8, 128, 128, 1024, 1) == HTP_FA_KERNEL_HVX, "v79 16/8 S=1024 M=1 -> HVX");
    check(solve_fa_kernel(v79, 16, 8, 128, 128, 4096, 1) == HTP_FA_KERNEL_HVX, "v79 16/8 S=4096 M=1 -> HVX");
    check(solve_fa_kernel(v79, 16, 8, 128, 128, 16384, 1) == HTP_FA_KERNEL_HMX, "v79 16/8 S=16384 M=1 -> HMX");

    check(solve_fa_kernel(v79, 32, 8, 128, 128,  256, 1) == HTP_FA_KERNEL_HVX, "v79 32/8 S=256 M=1 -> HVX");
    check(solve_fa_kernel(v79, 32, 8, 128, 128, 1024, 1) == HTP_FA_KERNEL_HVX, "v79 32/8 S=1024 M=1 -> HVX");
    check(solve_fa_kernel(v79, 32, 8, 128, 128, 4096, 1) == HTP_FA_KERNEL_HVX, "v79 32/8 S=4096 M=1 -> HVX");
    check(solve_fa_kernel(v79, 32, 8, 128, 128, 8192, 1) == HTP_FA_KERNEL_HMX, "v79 32/8 S=8192 M=1 -> HMX");
    check(solve_fa_kernel(v81, 32, 8, 128, 128, 4096, 1) == HTP_FA_KERNEL_HVX, "v81 32/8 S=4096 M=1 -> HVX");
    check(solve_fa_kernel(v73, 32, 8, 128, 128, 2048, 1) == HTP_FA_KERNEL_HMX, "v73 32/8 S=2048 M=1 -> HMX");

    // 2. Narrow-batch M in [2..4] with eff_G = M * G <= 8: HVX below s_cross, HMX above
    check(solve_fa_kernel(v79, 16, 8, 128, 128,  256, 2) == HTP_FA_KERNEL_HVX, "v79 16/8 S=256 M=2 (eff_G=4) -> HVX");
    check(solve_fa_kernel(v79, 16, 8, 128, 128, 4096, 2) == HTP_FA_KERNEL_HVX, "v79 16/8 S=4096 M=2 (eff_G=4) -> HVX");
    check(solve_fa_kernel(v79, 16, 8, 128, 128,  256, 4) == HTP_FA_KERNEL_HVX, "v79 16/8 S=256 M=4 (eff_G=8) -> HVX");
    check(solve_fa_kernel(v79, 16, 8, 128, 128, 1024, 4) == HTP_FA_KERNEL_HMX, "v79 16/8 S=1024 M=4 (eff_G=8) -> HMX");
    check(solve_fa_kernel(v81, 16, 8, 128, 128,  512, 4) == HTP_FA_KERNEL_HVX, "v81 16/8 S=512 M=4 (eff_G=8) -> HVX");
    check(solve_fa_kernel(v81, 16, 8, 128, 128, 1024, 4) == HTP_FA_KERNEL_HMX, "v81 16/8 S=1024 M=4 (eff_G=8) -> HMX");

    check(solve_fa_kernel(v79, 32, 8, 128, 128,  256, 2) == HTP_FA_KERNEL_HVX, "v79 32/8 S=256 M=2 (eff_G=8) -> HVX");
    check(solve_fa_kernel(v79, 32, 8, 128, 128, 1024, 2) == HTP_FA_KERNEL_HMX, "v79 32/8 S=1024 M=2 (eff_G=8) -> HMX");
    check(solve_fa_kernel(v81, 32, 8, 128, 128,  512, 2) == HTP_FA_KERNEL_HVX, "v81 32/8 S=512 M=2 (eff_G=8) -> HVX");
    check(solve_fa_kernel(v81, 32, 8, 128, 128, 1024, 2) == HTP_FA_KERNEL_HMX, "v81 32/8 S=1024 M=2 (eff_G=8) -> HMX");
    check(solve_fa_kernel(v79, 16, 4, 128, 128,  512, 2) == HTP_FA_KERNEL_HVX, "v79 16/4 S=512 M=2 (eff_G=8) -> HVX");

    // 3. Wide-batch / prefill / eff_G > 8 / incompatible mask / DK=256 stay on HMX
    check(solve_fa_kernel(v79, 32, 4, 128, 128,  256, 2) == HTP_FA_KERNEL_HMX, "v79 32/4 S=256 M=2 (eff_G=16) -> HMX");
    check(solve_fa_kernel(v81, 16, 2, 128, 128,  256, 2) == HTP_FA_KERNEL_HMX, "v81 16/2 S=256 M=2 (eff_G=16) -> HMX");
    check(solve_fa_kernel(v81, 32, 8, 128, 128,  256, 4) == HTP_FA_KERNEL_HMX, "v81 32/8 S=256 M=4 (eff_G=16) -> HMX");
    check(solve_fa_kernel(v81, 16, 8, 128, 128,  256, 8) == HTP_FA_KERNEL_HMX, "v81 16/8 S=256 M=8 (M>4) -> HMX");
    check(solve_fa_kernel(v81, 16, 2, 256, 256,  256, 1) == HTP_FA_KERNEL_HMX, "v81 16/2 D256 S=256 M=1 (Qwen4) -> HMX");
    check(solve_fa_kernel(v81, 16, 2, 256, 256, 1024, 4, GGML_TYPE_Q8_0) == HTP_FA_KERNEL_HMX, "v81 16/2 D256 Q8 S=1024 M=4 -> HMX");
    check(solve_fa_kernel(v81, 16, 8, 128, 128,  256, 2, GGML_TYPE_F16, true, 1, 1) == HTP_FA_KERNEL_HMX, "v81 M=2 broadcast mask (mask->ne[1]<M) -> HMX");
    check(solve_fa_kernel(v81, 16, 8, 128, 128,  256, 2, GGML_TYPE_F16, true, 2, 16) == HTP_FA_KERNEL_HMX, "v81 M=2 per-head mask (mask->ne[2]>1) -> HMX");
    check(solve_fa_kernel(v81, 16, 8, 128, 128, 40960, 2, GGML_TYPE_F16, true, 2, 1) == HTP_FA_KERNEL_HMX, "v81 M=2 mask->nb[1]>0xFFFF -> HMX");

    // 4. eff_G == 8 (32/4, 16/2) M=1 crossover calibrated on v79 & v81 silicon
    check(solve_fa_kernel(v79, 32, 4, 128, 128,  512, 1) == HTP_FA_KERNEL_HVX, "v79 32/4 S=512 M=1 -> HVX");
    check(solve_fa_kernel(v79, 32, 4, 128, 128, 1024, 1) == HTP_FA_KERNEL_HMX, "v79 32/4 S=1024 M=1 -> HMX");
    check(solve_fa_kernel(v81, 32, 4, 128, 128,  512, 1) == HTP_FA_KERNEL_HVX, "v81 32/4 S=512 M=1 -> HVX");
    check(solve_fa_kernel(v81, 32, 4, 128, 128, 1024, 1) == HTP_FA_KERNEL_HMX, "v81 32/4 S=1024 M=1 -> HMX");

    // 5. Non-power-of-2 G (G=6, 7): HVX Split-K through S <= 1024, HMX at S >= 2048
    check(solve_fa_kernel(v79, 28, 4, 128, 128, 1024, 1) == HTP_FA_KERNEL_HVX, "v79 28/4 S=1024 M=1 -> HVX");
    check(solve_fa_kernel(v79, 28, 4, 128, 128, 2048, 1) == HTP_FA_KERNEL_HMX, "v79 28/4 S=2048 M=1 -> HMX");
    check(solve_fa_kernel(v79, 14, 2,  64,  64, 1024, 1) == HTP_FA_KERNEL_HVX, "v79 14/2 D64 S=1024 M=1 -> HVX");
    check(solve_fa_kernel(v79, 14, 2,  64,  64, 4096, 1) == HTP_FA_KERNEL_HMX, "v79 14/2 D64 S=4096 M=1 -> HMX");
    check(solve_fa_kernel(v81, 28, 4, 128, 128, 1024, 1) == HTP_FA_KERNEL_HVX, "v81 28/4 S=1024 M=1 -> HVX");
    check(solve_fa_kernel(v81, 28, 4, 128, 128, 2048, 1) == HTP_FA_KERNEL_HMX, "v81 28/4 S=2048 M=1 -> HMX");

    // 6. Explicit overrides & VTCM budget sanity
    uint32_t vtcm_hvx = 0;
    check(solve_fa_kernel(nohmx, 32, 4, 128, 128, 4096, 1, GGML_TYPE_F16, true, -1, 1, &vtcm_hvx) == HTP_FA_KERNEL_HVX, "n_hmx=0 forces HVX");
    const size_t expected_vtcm = hvx_fa_compute_vtcm_usage(128, 128, true, true, false, 32, 6);
    check(vtcm_hvx == expected_vtcm && vtcm_hvx < (8u << 20), "HVX VTCM size matches 2*n_hvx Split-K layout and fits 8 MiB");

    opt_fa_select = 1;
    check(solve_fa_kernel(v81, 32, 4, 128, 128, 4096, 4) == HTP_FA_KERNEL_HVX, "opt_fa_select=1 forces HVX");
    opt_fa_select = 3;
    check(solve_fa_kernel(v81, 16, 8, 128, 128,  128, 1) == HTP_FA_KERNEL_HMX, "opt_fa_select=3 forces HMX");

    // 7. Q4_0 / K8V4 / K4V4 KV cache dispatch + SET_ROWS / CPY / HADAMARD+CPY / CONCAT contracts
    opt_fa_select = 2;
    check(solve_fa_kernel_kv(v81, 16, 2, 256, 256, 1024, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0) == HTP_FA_KERNEL_HMX,
          "v81 16/2 D256 K8V4 S=1024 M=1 (Qwen4) -> HMX");
    check(solve_fa_kernel_kv(v81, 16, 2, 256, 256, 1024, 1, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0) == HTP_FA_KERNEL_HMX,
          "v81 16/2 D256 K4V4 S=1024 M=1 (Qwen4) -> HMX");
    check(solve_fa_kernel_kv(v81, 16, 8, 128, 128,  512, 1, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0) == HTP_FA_KERNEL_HVX,
          "v81 16/8 D128 K8V4 S=512 M=1 -> HVX");
    check(solve_fa_kernel_kv(v81, 16, 8, 128, 128,  512, 1, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0) == HTP_FA_KERNEL_HVX,
          "v81 16/8 D128 K4V4 S=512 M=1 -> HVX");
    check(solve_fa_kernel_kv(v81, 16, 2,  64,  64, 1024, 1, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0) == HTP_FA_KERNEL_HVX,
          "v81 16/2 D64 K4V4 S=1024 M=1 -> HVX");

    {
        std::vector<uint8_t> mem(2u * 1024u * 1024u);
        struct ggml_init_params ip = { mem.size(), mem.data(), true };
        ggml_context * ctx = ggml_init(ip);
        uintptr_t addr = 0x20000000ull;
        auto set_addr = [&](ggml_tensor * t) {
            if (!t) return;
            t->data = (void *) addr;
            addr += (ggml_nbytes(t) + 0x10000ull) & ~0xFFFFull;
        };

        // SET_ROWS F32 -> Q4_0
        ggml_tensor * kv_q4  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 512, 64);
        ggml_tensor * sr_in  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  512, 4);
        ggml_tensor * sr_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64,  4);
        ggml_tensor * sr_op  = ggml_set_rows(ctx, kv_q4, sr_in, sr_idx);
        set_addr(kv_q4); set_addr(sr_in); set_addr(sr_idx); set_addr(sr_op);
        htp_opnode sr_node(HTP_OP_SET_ROWS, sr_op);
        check(htp_kparams_solve(&v81, sr_node), "SET_ROWS F32->Q4_0 solves on HTP");

        // CPY F32 -> Q4_0 + HADAMARD + CPY(F32 -> Q4_0) fusion
        ggml_tensor * h_mat  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 256);
        ggml_tensor * h_in   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 2, 4);
        ggml_tensor * h_out  = ggml_mul_mat(ctx, h_mat, h_in);
        ggml_set_op_params_i32(h_out, 1, GGML_HINT_SRC0_IS_HADAMARD);
        ggml_tensor * q4_dst = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0, 256, 2, 4);
        ggml_tensor * cpy_op = ggml_cpy(ctx, h_out, q4_dst);
        set_addr(h_mat); set_addr(h_in); set_addr(h_out); set_addr(q4_dst);
        cpy_op->data = q4_dst->data;
        ggml_hexagon_tensor_set_flags(h_out, HTP_TENSOR_FUSEABLE);

        htp_opnode had_node(HTP_OP_HADAMARD, h_out);
        had_node.inputs  = { h_in };
        had_node.outputs = { h_out };
        htp_opnode cpy_node(HTP_OP_CPY, cpy_op);
        check(htp_kparams_solve(&v81, cpy_node), "CPY F32->Q4_0 solves on HTP");
        check(fuse_hadamard_cpy_f16(&v81, had_node, cpy_node), "HADAMARD + CPY(F32->Q4_0) fuses on HTP");
        check(had_node.opcode == HTP_OP_CPY && had_node.kparams<htp_copy_kernel_params>()->u.convert.hadamard_n == 256u,
              "fused HADAMARD + CPY(F32->Q4_0) preserves hadamard_n=256");

        // CONCAT Q4_0 on dim=1
        ggml_tensor * c0 = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0, 256, 32, 2);
        ggml_tensor * c1 = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0, 256,  4, 2);
        ggml_tensor * cc = ggml_concat(ctx, c0, c1, 1);
        set_addr(c0); set_addr(c1); set_addr(cc);
        htp_opnode cc_node(HTP_OP_CONCAT, cc);
        check(htp_kparams_solve(&v81, cc_node), "CONCAT Q4_0 dim=1 solves on HTP");

        ggml_free(ctx);
    }

    // 8. TurboQuant TQ4_0 / TQ3_0 KV cache dispatch + SET_ROWS / CPY / HADAMARD+CPY / CONCAT / GET_ROWS contracts
    opt_fa_select = 2;
    check(solve_fa_kernel_kv(v81, 16, 2, 256, 256, 1024, 1, GGML_TYPE_TQ4_0, GGML_TYPE_TQ4_0) == HTP_FA_KERNEL_HMX,
          "v81 16/2 D256 TQ4+TQ4 S=1024 M=1 (Qwen4) -> HMX");
    check(solve_fa_kernel_kv(v81, 16, 2, 256, 256, 1024, 1, GGML_TYPE_TQ4_0, GGML_TYPE_TQ3_0) == HTP_FA_KERNEL_HMX,
          "v81 16/2 D256 TQ4+TQ3 S=1024 M=1 (Qwen4) -> HMX");
    check(solve_fa_kernel_kv(v81, 16, 2, 256, 256, 1024, 1, GGML_TYPE_Q8_0,  GGML_TYPE_TQ3_0) == HTP_FA_KERNEL_HMX,
          "v81 16/2 D256 Q8+TQ3 S=1024 M=1 -> HMX");
    check(solve_fa_kernel_kv(v81, 16, 8, 128, 128,  512, 1, GGML_TYPE_TQ4_0, GGML_TYPE_TQ4_0) == HTP_FA_KERNEL_HVX,
          "v81 16/8 D128 TQ4+TQ4 S=512 M=1 -> HVX");
    check(solve_fa_kernel_kv(v81, 16, 8, 128, 128,  512, 1, GGML_TYPE_TQ4_0, GGML_TYPE_TQ3_0) == HTP_FA_KERNEL_HVX,
          "v81 16/8 D128 TQ4+TQ3 S=512 M=1 -> HVX");
    check(solve_fa_kernel_kv(v81, 16, 8, 128, 128,  512, 1, GGML_TYPE_TQ3_0, GGML_TYPE_TQ3_0) == HTP_FA_KERNEL_HVX,
          "v81 16/8 D128 TQ3+TQ3 S=512 M=1 -> HVX");

    for (ggml_type tqt : { GGML_TYPE_TQ4_0, GGML_TYPE_TQ3_0 }) {
        const char * tname = (tqt == GGML_TYPE_TQ4_0) ? "TQ4_0" : "TQ3_0";
        std::vector<uint8_t> mem(2u * 1024u * 1024u);
        struct ggml_init_params ip = { mem.size(), mem.data(), true };
        ggml_context * ctx = ggml_init(ip);
        uintptr_t addr = 0x30000000ull;
        auto set_addr = [&](ggml_tensor * t) {
            if (!t) return;
            t->data = (void *) addr;
            addr += (ggml_nbytes(t) + 0x10000ull) & ~0xFFFFull;
        };

        // SET_ROWS F32 -> TQ4_0 / TQ3_0
        ggml_tensor * kv_tq  = ggml_new_tensor_2d(ctx, tqt,           512, 64);
        ggml_tensor * sr_in  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 4);
        ggml_tensor * sr_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 4);
        ggml_tensor * sr_op  = ggml_set_rows(ctx, kv_tq, sr_in, sr_idx);
        set_addr(kv_tq); set_addr(sr_in); set_addr(sr_idx); set_addr(sr_op);
        htp_opnode sr_node(HTP_OP_SET_ROWS, sr_op);
        check(htp_kparams_solve(&v81, sr_node), (std::string("SET_ROWS F32->") + tname + " solves on HTP").c_str());

        // CPY F32 -> TQ4_0 / TQ3_0 + HADAMARD + CPY fusion
        ggml_tensor * h_mat  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 256);
        ggml_tensor * h_in   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 2, 4);
        ggml_tensor * h_out  = ggml_mul_mat(ctx, h_mat, h_in);
        ggml_set_op_params_i32(h_out, 1, GGML_HINT_SRC0_IS_HADAMARD);
        ggml_tensor * tq_dst = ggml_new_tensor_3d(ctx, tqt, 256, 2, 4);
        ggml_tensor * cpy_op = ggml_cpy(ctx, h_out, tq_dst);
        set_addr(h_mat); set_addr(h_in); set_addr(h_out); set_addr(tq_dst);
        cpy_op->data = tq_dst->data;
        ggml_hexagon_tensor_set_flags(h_out, HTP_TENSOR_FUSEABLE);

        htp_opnode had_node(HTP_OP_HADAMARD, h_out);
        had_node.inputs  = { h_in };
        had_node.outputs = { h_out };
        htp_opnode cpy_node(HTP_OP_CPY, cpy_op);
        check(htp_kparams_solve(&v81, cpy_node), (std::string("CPY F32->") + tname + " solves on HTP").c_str());
        check(fuse_hadamard_cpy_f16(&v81, had_node, cpy_node), (std::string("HADAMARD + CPY(F32->") + tname + ") fuses on HTP").c_str());
        check(had_node.opcode == HTP_OP_CPY && had_node.kparams<htp_copy_kernel_params>()->u.convert.hadamard_n == 256u,
              (std::string("fused HADAMARD + CPY(F32->") + tname + ") preserves hadamard_n=256").c_str());

        // Same-type contiguous CPY (TQ4_0->TQ4_0, TQ3_0->TQ3_0)
        ggml_tensor * tq_src2 = ggml_new_tensor_3d(ctx, tqt, 256, 2, 4);
        ggml_tensor * tq_dst2 = ggml_new_tensor_3d(ctx, tqt, 256, 2, 4);
        ggml_tensor * cpy_same = ggml_cpy(ctx, tq_src2, tq_dst2);
        set_addr(tq_src2); set_addr(tq_dst2);
        cpy_same->data = tq_dst2->data;
        htp_opnode cpy_same_node(HTP_OP_CPY, cpy_same);
        check(htp_kparams_solve(&v81, cpy_same_node), (std::string("CPY ") + tname + "->" + tname + " solves on HTP").c_str());

        // CONCAT dim=1
        ggml_tensor * c0 = ggml_new_tensor_3d(ctx, tqt, 256, 32, 2);
        ggml_tensor * c1 = ggml_new_tensor_3d(ctx, tqt, 256,  4, 2);
        ggml_tensor * cc = ggml_concat(ctx, c0, c1, 1);
        set_addr(c0); set_addr(c1); set_addr(cc);
        htp_opnode cc_node(HTP_OP_CONCAT, cc);
        check(htp_kparams_solve(&v81, cc_node), (std::string("CONCAT ") + tname + " dim=1 solves on HTP").c_str());

        // GET_ROWS_HEAD_SPLIT raw pass-through (TQ -> TQ)
        ggml_tensor * gr_idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 32);
        ggml_tensor * gr_dst = ggml_new_tensor_3d(ctx, tqt, 256, 32, 2);
        set_addr(gr_idx); set_addr(gr_dst);
        struct htp_get_rows_kernel_params gr_kp{};
        check(htp_kparams_solve_get_rows_head_split_f16(&v81, kv_tq, gr_idx, nullptr, gr_dst, &gr_kp) &&
              gr_kp.kernel_type == (tqt == GGML_TYPE_TQ4_0 ? HTP_GET_ROWS_KERNEL_HEAD_SPLIT_TQ4_0 : HTP_GET_ROWS_KERNEL_HEAD_SPLIT_TQ3_0),
              (std::string("GET_ROWS_HEAD_SPLIT ") + tname + "->" + tname + " solves on HTP").c_str());

        // GET_ROWS_HEAD_SPLIT dequant (TQ -> F16)
        ggml_tensor * gr_f16 = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 256, 32, 2);
        set_addr(gr_f16);
        check(htp_kparams_solve_get_rows_head_split_f16(&v81, kv_tq, gr_idx, nullptr, gr_f16, &gr_kp) &&
              gr_kp.kernel_type == HTP_GET_ROWS_KERNEL_HEAD_SPLIT_F16,
              (std::string("GET_ROWS_HEAD_SPLIT ") + tname + "->F16 solves on HTP").c_str());

        ggml_free(ctx);
    }

    if (g_failures != 0) {
        std::printf("FAIL: test-fa-dispatch-kparams (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("PASS: test-fa-dispatch-kparams (ALL CHECKS PASSED)\n");
    return 0;
}
