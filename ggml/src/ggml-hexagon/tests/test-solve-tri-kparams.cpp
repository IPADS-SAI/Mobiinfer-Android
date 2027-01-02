// Host-only contract unit test for GGML_OP_SOLVE_TRI kparams guards.
// Links directly against real htp-kparams.cpp, htp-opnode.cpp, and ggml.c.

#include "ggml.h"
#include "ggml-impl.h"
#include "htp-common.h"
#include "htp-fusion.h"
#include "htp-fusion-internal.h"
#include "htp-kparams.h"
#include "htp/solve-tri-ops.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int      opt_arch                       = 81;
size_t   opt_ndev                       = 1;
size_t   opt_nhvx                       = 4;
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
    const char *        name       = "HTP0";
    size_t              vtcm_size  = 8u * 1024u * 1024u;
    uint32_t            n_hvx      = 4;
    uint32_t            n_hmx      = 1;
    uint32_t            mdev_count = 1;
    uint32_t            caps       = 0xffffffffu;
    const ggml_tensor * extended_t = nullptr;
};

const char * htp_session_name(const ggml_hexagon_session * s) { return s->name; }
size_t       htp_session_vtcm_size(const ggml_hexagon_session * s) { return s->vtcm_size; }
uint32_t     htp_session_n_hvx(const ggml_hexagon_session * s) { return s->n_hvx; }
uint32_t     htp_session_n_hmx(const ggml_hexagon_session * s) { return s->n_hmx; }
uint32_t     htp_session_mdev_count(const ggml_hexagon_session * s) { return s->mdev_count; }
bool         htp_session_has_capability(const ggml_hexagon_session * s, uint32_t cap) { return (s->caps & cap) != 0; }
bool         htp_session_tensor_is_extended(const ggml_hexagon_session * s, const ggml_tensor * t) {
    return s && s->extended_t != nullptr && s->extended_t == t;
}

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

static ggml_tensor * make_solve_tri_node(
        ggml_context * ctx,
        ggml_tensor  * a,
        ggml_tensor  * b,
        ggml_type      dst_type = GGML_TYPE_F32) {
    ggml_tensor * dst = ggml_new_tensor_4d(ctx, dst_type, b->ne[0], b->ne[1], b->ne[2], b->ne[3]);
    dst->op     = GGML_OP_SOLVE_TRI;
    dst->src[0] = a;
    dst->src[1] = b;

    uintptr_t addr = 0x10000000ull;
    auto set_addr = [&](ggml_tensor * t) {
        if (!t) return;
        t->data = (void *) addr;
        addr += (ggml_nbytes(t) + 0x10000ull) & ~0xFFFFull;
    };
    set_addr(a);
    set_addr(b);
    set_addr(dst);
    return dst;
}

int main() {
    std::printf("=== SOLVE_TRI kparams guard contract tests ===\n");

    std::vector<uint8_t> mem(4u * 1024u * 1024u);
    struct ggml_init_params ip = { mem.size(), mem.data(), true };
    ggml_context * ctx = ggml_init(ip);

    ggml_hexagon_session sess_8m{ "HTP0-8M", 8u << 20, 4, 1, 1, 0xffffffffu, nullptr };
    ggml_hexagon_session sess_nohvx{ "HTP0-nohvx", 8u << 20, 0, 1, 1, 0xffffffffu, nullptr };

    // 1. Positive: GDN batched (n=64, k=64, B=16)
    {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 64, 4, 4);
        ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 64, 4, 4);
        ggml_tensor * dst = make_solve_tri_node(ctx, a, b);
        htp_opnode node(HTP_OP_SOLVE_TRI, dst);
        const bool ok = htp_kparams_solve(&sess_8m, node);
        const auto * kp = node.kparams<htp_solve_tri_kernel_params>();
        check(ok && kp->batched == 1u && kp->n_hvx == 4u && kp->total_batches == 16u &&
              kp->total_jobs == 16u && kp->k_chunks == 2u && kp->col_block == 32u,
              "positive: GDN n=64 k=64 B=16 -> batched");
    }

    // 2. Positive: KDA batched (n=16, k=16, B=32)
    {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 16, 8, 4);
        ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 16, 8, 4);
        ggml_tensor * dst = make_solve_tri_node(ctx, a, b);
        htp_opnode node(HTP_OP_SOLVE_TRI, dst);
        const bool ok = htp_kparams_solve(&sess_8m, node);
        const auto * kp = node.kparams<htp_solve_tri_kernel_params>();
        check(ok && kp->batched == 1u && kp->n_hvx == 4u && kp->total_batches == 32u && kp->k_chunks == 1u,
              "positive: KDA n=16 k=16 B=32 -> batched");
    }

    // 3. Positive: Chunked mode (n=64, k=128, B=2, n_hvx=4)
    {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 64, 2, 1);
        ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 64, 2, 1);
        ggml_tensor * dst = make_solve_tri_node(ctx, a, b);
        htp_opnode node(HTP_OP_SOLVE_TRI, dst);
        const bool ok = htp_kparams_solve(&sess_8m, node);
        const auto * kp = node.kparams<htp_solve_tri_kernel_params>();
        check(ok && kp->batched == 0u && kp->total_jobs == 8u && kp->k_chunks == 4u && kp->n_hvx == 4u,
              "positive: chunked n=64 k=128 B=2 -> chunked");
    }

    // 4. Negative: non-F32 src0 / src1 / dst
    {
        ggml_tensor * a_f16 = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 16, 16, 2, 1);
        ggml_tensor * b_f32 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 16, 2, 1);
        ggml_tensor * dst = make_solve_tri_node(ctx, a_f16, b_f32);
        htp_opnode node(HTP_OP_SOLVE_TRI, dst);
        check(!htp_kparams_solve(&sess_8m, node), "negative: F16 src0 rejected");
    }

    // 5. Negative: non-square A
    {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 32, 64, 2, 1);
        ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 64, 2, 1);
        ggml_tensor * dst = make_solve_tri_node(ctx, a, b);
        htp_opnode node(HTP_OP_SOLVE_TRI, dst);
        check(!htp_kparams_solve(&sess_8m, node), "negative: non-square A rejected");
    }

    // 6. Negative: padded row stride (nb[1] > ne[0] * sizeof(float))
    {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 16, 2, 1);
        ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 16, 2, 1);
        ggml_tensor * dst = make_solve_tri_node(ctx, a, b);
        b->nb[1] += 16u;
        htp_opnode node(HTP_OP_SOLVE_TRI, dst);
        check(!htp_kparams_solve(&sess_8m, node), "negative: padded row stride on B rejected");
    }

    // 7. Negative: permuted tensor
    {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 16, 2, 1);
        ggml_tensor * b_base = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 16, 2, 1);
        ggml_tensor * b_perm = ggml_permute(ctx, b_base, 1, 0, 2, 3);
        ggml_tensor * dst = make_solve_tri_node(ctx, a, b_perm);
        htp_opnode node(HTP_OP_SOLVE_TRI, dst);
        check(!htp_kparams_solve(&sess_8m, node), "negative: permuted B rejected");
    }

    // 8. Negative: zero dimension (ne[2] == 0)
    {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 16, 2, 1);
        ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 16, 2, 1);
        ggml_tensor * dst = make_solve_tri_node(ctx, a, b);
        a->ne[2] = 0;
        b->ne[2] = 0;
        dst->ne[2] = 0;
        htp_opnode node(HTP_OP_SOLVE_TRI, dst);
        check(!htp_kparams_solve(&sess_8m, node), "negative: ne[2]==0 rejected");
    }

    // 9. Negative: 32-bit total_batches overflow (ne[2] * ne[3] > UINT32_MAX)
    {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 16, 2, 1);
        ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 16, 2, 1);
        ggml_tensor * dst = make_solve_tri_node(ctx, a, b);
        a->ne[2] = 0x10000;
        a->ne[3] = 0x10000;
        b->ne[2] = 0x10000;
        b->ne[3] = 0x10000;
        dst->ne[2] = 0x10000;
        dst->ne[3] = 0x10000;
        htp_opnode node(HTP_OP_SOLVE_TRI, dst);
        check(!htp_kparams_solve(&sess_8m, node), "negative: total_batches 32-bit overflow rejected");
    }

    // 10. Negative: extended tensor on src0 / src1 / dst
    {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 16, 4, 1);
        ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 16, 4, 1);
        ggml_tensor * dst = make_solve_tri_node(ctx, a, b);
        ggml_hexagon_session s_ext = sess_8m;
        s_ext.extended_t = a;
        htp_opnode node_a(HTP_OP_SOLVE_TRI, dst);
        check(!htp_kparams_solve(&s_ext, node_a), "negative: extended src0 rejected");
        s_ext.extended_t = b;
        htp_opnode node_b(HTP_OP_SOLVE_TRI, dst);
        check(!htp_kparams_solve(&s_ext, node_b), "negative: extended src1 rejected");
        s_ext.extended_t = dst;
        htp_opnode node_d(HTP_OP_SOLVE_TRI, dst);
        check(!htp_kparams_solve(&s_ext, node_d), "negative: extended dst rejected");
    }

    // 11. Negative: session n_hvx == 0
    {
        ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 16, 4, 1);
        ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 16, 4, 1);
        ggml_tensor * dst = make_solve_tri_node(ctx, a, b);
        htp_opnode node(HTP_OP_SOLVE_TRI, dst);
        check(!htp_kparams_solve(&sess_nohvx, node), "negative: n_hvx==0 rejected");
    }

    ggml_free(ctx);

    if (g_failures != 0) {
        std::printf("FAIL: test-solve-tri-kparams (%d failure(s))\n", g_failures);
        return 1;
    }
    std::printf("PASS: test-solve-tri-kparams (ALL CHECKS PASSED)\n");
    return 0;
}
