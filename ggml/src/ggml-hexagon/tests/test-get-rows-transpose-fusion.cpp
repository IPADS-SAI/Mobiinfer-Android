// Host-only contract unit test for GET_ROWS -> [RESHAPE] -> TRANSPOSE -> CONT fusion
// and htp_kparams_solve_get_rows_transpose() / htp_kparams_solve_cpy_transpose().
// Links directly against production htp-fusion.cpp, htp-kparams.cpp, and htp-opnode.cpp.

#include "ggml.h"
#include "ggml-impl.h"
#include "htp-common.h"
#include "htp-fusion.h"
#include "htp-kparams.h"
#include "htp/get-rows-ops.h"
#include "htp/cpy-ops.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Minimal global options + session stubs required by htp-fusion / htp-kparams
int      opt_arch                       = 85;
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
int      opt_fa_select                  = 0;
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
int      opt_rt_repack                  = 1;
int      opt_fuse_wnorm                 = 1;

struct ggml_hexagon_session {
    const char * name       = "HTP0-mock";
    size_t       vtcm_size  = 12u * 1024u * 1024u;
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

bool ggml_hexagon_tensor_extra_is_owned(const ggml_tensor *) { return true; }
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
void ggml_backend_tensor_get(const ggml_tensor * t, void * data, size_t offset, size_t size) {
    std::memcpy(data, (const uint8_t *) t->data + offset, size);
}
}

#define CHECK(cond, fmt, ...)                                                                    \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);  \
            return 1;                                                                            \
        }                                                                                        \
    } while (0)

static void assign_mock_addrs(ggml_cgraph * gf) {
    uintptr_t addr = 0x10000000ull;
    auto assign_one = [&](ggml_tensor * t) {
        if (!t || t->data != nullptr) return;
        if (t->view_src) {
            if (!t->view_src->data) {
                t->view_src->data = (void *) addr;
                addr += (ggml_nbytes(t->view_src) + 0x10000ull) & ~0xFFFFull;
            }
            t->data = (uint8_t *) t->view_src->data + t->view_offs;
            return;
        }
        t->data = (void *) addr;
        addr += (ggml_nbytes(t) + 0x10000ull) & ~0xFFFFull;
    };
    for (int i = 0; i < gf->n_leafs; ++i) assign_one(gf->leafs[i]);
    for (int i = 0; i < gf->n_nodes; ++i) {
        for (int s = 0; s < GGML_MAX_SRC; ++s) assign_one(gf->nodes[i]->src[s]);
        assign_one(gf->nodes[i]);
    }
}

static std::vector<htp_opnode> solve_and_fuse(const ggml_hexagon_session & sess, ggml_cgraph * gf) {
    assign_mock_addrs(gf);
    htp_fusion_tag_graph(gf);

    std::vector<htp_opnode> batch;
    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_tensor * n = gf->nodes[i];
        if (ggml_op_is_empty(n->op)) continue;
        const htp_op_code opc = htp_op_remap(n);
        if (opc == HTP_OP_INVALID) {
            std::fprintf(stderr, "unsupported op %s\n", ggml_op_desc(n));
            std::abort();
        }
        htp_opnode op(opc, n);
        if (!htp_kparams_solve(&sess, op)) {
            std::fprintf(stderr, "htp_kparams_solve failed for %s\n", ggml_op_desc(n));
            std::abort();
        }
        if (!batch.empty() && htp_fusion_try_fuse(&sess, batch.back(), op)) {
            continue;
        }
        batch.push_back(std::move(op));
    }
    return batch;
}

static int test_fuse_2d_and_3d_positive(void) {
    // Test 1: GET_ROWS([2048, 248320] flat q4_0, [8192] i32) -> TRANSPOSE -> CONT -> [8192, 2048] f32
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 2048, 248320);
        ggml_tensor * idx  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 8192);
        ggml_tensor * gr   = ggml_get_rows(ctx, w, idx);
        ggml_tensor * tr   = ggml_transpose(ctx, gr);
        ggml_tensor * cont = ggml_cont(ctx, tr);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, cont);

        ggml_hexagon_session sess;
        sess.vtcm_size = 12u * 1024u * 1024u;
        sess.n_hvx     = 8;
        opt_arch       = 85;
        opt_opfusion   = 1;

        auto batch = solve_and_fuse(sess, gf);
        CHECK(ggml_hexagon_tensor_is_fuseable(gr), "2D gr should be fuseable");
        CHECK(ggml_hexagon_tensor_is_fuseable(tr), "2D tr should be fuseable");
        CHECK(batch.size() == 1, "2D GET_ROWS+TRANSPOSE+CONT should fuse into 1 op, got %zu", batch.size());
        CHECK(batch[0].opcode == HTP_OP_GET_ROWS, "fused op should be HTP_OP_GET_ROWS");
        CHECK(batch[0].dst() == cont, "fused dst should be cont");
        CHECK(batch[0].src0() == w && batch[0].src1() == idx, "fused srcs should be w, idx");
        const auto * kp = batch[0].kparams<htp_get_rows_kernel_params>();
        CHECK(kp->kernel_type == HTP_GET_ROWS_KERNEL_TRANSPOSE, "kernel_type should be TRANSPOSE");
        CHECK(kp->pool_ratio == 128u, "12MB v85 should pick m_tile=128, got %u", kp->pool_ratio);
        CHECK((kp->flags & HTP_GET_ROWS_FLAG_TRANSPOSE_TILED) == 0u, "flat weight should not set TILED flag");
        std::printf("  PASS: 2D GET_ROWS->TRANSPOSE->CONT fused (m_tile=%u, vtcm=%u B)\n", kp->pool_ratio, kp->vtcm_size);

        ggml_free(ctx);
    }

    // Test 2: GET_ROWS([2048, 248320] tiled q4_0, [3072] i32) -> RESHAPE([2048, 512, 6]) -> TRANSPOSE -> CONT -> [512, 2048, 6] f32
    {
        const size_t   vtcms[3]  = { 12u << 20, 8u << 20, 4u << 20 };
        const uint32_t nhvxs[3]  = { 8u, 8u, 4u };
        const int      archs[3]  = { 85, 81, 79 };
        const uint32_t exp_mt[3] = { 128u, 64u, 64u };

        for (int vi = 0; vi < 3; ++vi) {
            ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(p);

            ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 2048, 248320);
            ggml_tensor * idx  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 3072);
            ggml_hexagon_tensor_set_flags(w, HTP_TENSOR_TILED);
            ggml_tensor * gr   = ggml_get_rows(ctx, w, idx);
            ggml_tensor * rsh  = ggml_reshape_3d(ctx, gr, 2048, 512, 6);
            ggml_tensor * tr   = ggml_transpose(ctx, rsh);
            ggml_tensor * cont = ggml_cont(ctx, tr);

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, cont);

            ggml_hexagon_session sess;
            sess.vtcm_size = vtcms[vi];
            sess.n_hvx     = nhvxs[vi];
            opt_arch       = archs[vi];
            opt_opfusion   = 1;

            auto batch = solve_and_fuse(sess, gf);
            CHECK(batch.size() == 1, "3D chain should fuse on vtcm=%zu", vtcms[vi]);
            const auto * kp = batch[0].kparams<htp_get_rows_kernel_params>();
            CHECK(kp->kernel_type == HTP_GET_ROWS_KERNEL_TRANSPOSE, "3D kernel_type");
            CHECK(kp->pool_ratio == exp_mt[vi], "vtcm=%zu expected m_tile=%u got %u", vtcms[vi], exp_mt[vi], kp->pool_ratio);
            CHECK((kp->flags & HTP_GET_ROWS_FLAG_TRANSPOSE_TILED) != 0u, "tiled weight must set TILED flag");
            CHECK(kp->vtcm_size <= sess.vtcm_size, "vtcm_size %u exceeds %zu", kp->vtcm_size, sess.vtcm_size);
            std::printf("  PASS: 3D GET_ROWS->RESHAPE->TRANSPOSE->CONT (vtcm=%zuMiB, n_hvx=%u, m_tile=%u, used=%u B)\n",
                        vtcms[vi] >> 20, sess.n_hvx, kp->pool_ratio, kp->vtcm_size);

            ggml_free(ctx);
        }
    }

    // Test 3: Standalone transposed CONT solver picks 256x256 tile on 12MiB v85 and auto-halves on 8MiB/4MiB
    {
        const size_t   vtcms[3]   = { 12u << 20, 8u << 20, 4u << 20 };
        const uint32_t exp_blkk[3] = { 256u, 128u, 64u };
        for (int vi = 0; vi < 3; ++vi) {
            ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(p);

            ggml_tensor * x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 8192);
            ggml_tensor * tr   = ggml_transpose(ctx, x);
            ggml_tensor * cont = ggml_cont(ctx, tr);
            ggml_cgraph * gf   = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, cont);
            assign_mock_addrs(gf);

            ggml_hexagon_session sess;
            sess.vtcm_size = vtcms[vi];
            sess.n_hvx     = 8;
            opt_arch       = 85;

            htp_opnode op(HTP_OP_CPY, cont);
            CHECK(htp_kparams_solve(&sess, op), "cpy transpose solve failed for vtcm=%zu", vtcms[vi]);
            const auto * kp = op.kparams<htp_copy_kernel_params>();
            CHECK(kp->kernel_type == HTP_COPY_KERNEL_TRANSPOSE, "expected TRANSPOSE kernel");
            CHECK(kp->u.transpose.blk0 == 256u && kp->u.transpose.blkk == exp_blkk[vi],
                  "vtcm=%zu expected 256x%u got %ux%u", vtcms[vi], exp_blkk[vi],
                  kp->u.transpose.blk0, kp->u.transpose.blkk);
            CHECK(kp->vtcm_size <= sess.vtcm_size, "cpy transpose vtcm %u > %zu", kp->vtcm_size, sess.vtcm_size);
            std::printf("  PASS: standalone CONT(transpose) vtcm=%zuMiB -> tile %ux%u (%u B)\n",
                        vtcms[vi] >> 20, kp->u.transpose.blk0, kp->u.transpose.blkk, kp->vtcm_size);
            ggml_free(ctx);
        }
    }

    // Test 4: CONT(transpose) vgather Mu <= 65535 guard across narrow-ne0 F32/F16 & packed F32
    {
        struct { uint32_t ne0; uint32_t nek; uint32_t es; bool packed; } mcases[] = {
            { 64u, 2048u, 4u, false }, // F32 standard: blkk must cap <= 512 so 31*in_stride+3 <= 65535
            { 32u, 4096u, 4u, false }, // F32 narrow:   blkk must cap <= 512 so 31*in_stride+3 <= 65535
            { 16u, 4096u, 4u, true  }, // F32 packed:   (ne0-1)*in_stride+127 <= 65535
            { 64u, 2048u, 2u, false }, // F16 standard: blkk <= 256 so 63*in_stride+1 <= 32767
        };
        for (const auto & mc : mcases) {
            htp_copy_transpose_params tp = {};
            tp.elem_size = (uint8_t) mc.es;
            tp.ne[0]     = mc.ne0;
            tp.ne[1]     = mc.nek;
            tp.ne[2]     = 1u;
            tp.packed    = mc.packed ? 1u : 0u;
            CHECK(htp_copy_transpose_layout_build(&tp, HTP_COPY_TRANSPOSE_BLK_BYTES),
                  "layout build failed for ne0=%u nek=%u es=%u packed=%d", mc.ne0, mc.nek, mc.es, (int) mc.packed);
            const uint32_t epv = 128u / mc.es;
            const uint32_t mu  = mc.packed
                ? ((mc.ne0 - 1u) * tp.in_stride + 127u)
                : ((epv - 1u) * tp.in_stride + mc.es - 1u);
            const uint32_t lim = (!mc.packed && mc.es == 2u) ? 32767u : 65535u;
            CHECK(mu <= lim, "vgather Mu overflow: ne0=%u nek=%u es=%u packed=%d blkk=%u in_stride=%u mu=%u > %u",
                  mc.ne0, mc.nek, mc.es, (int) mc.packed, tp.blkk, tp.in_stride, mu, lim);
            std::printf("  PASS: CONT(transpose) Mu guard ne0=%u nek=%u es=%u packed=%d -> blkk=%u mu=%u <= %u\n",
                        mc.ne0, mc.nek, mc.es, (int) mc.packed, tp.blkk, mu, lim);
        }
    }
    return 0;
}

static int test_negative_guards(void) {
    ggml_hexagon_session sess;
    sess.vtcm_size = 12u << 20;
    sess.n_hvx     = 8;
    opt_arch       = 85;

    // Guard 1: Multi-use GET_ROWS must NOT fuse
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 2048, 1024);
        ggml_tensor * idx   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 256);
        ggml_tensor * gr    = ggml_get_rows(ctx, w, idx);
        ggml_tensor * tr    = ggml_transpose(ctx, gr);
        ggml_tensor * cont  = ggml_cont(ctx, tr);
        ggml_tensor * other = ggml_scale(ctx, gr, 2.0f);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, cont);
        ggml_build_forward_expand(gf, other);
        opt_opfusion = 1;
        auto batch = solve_and_fuse(sess, gf);
        CHECK(!ggml_hexagon_tensor_is_fuseable(gr), "multi-use gr must NOT be fuseable");
        CHECK(batch.size() == 3, "multi-use gr must NOT fuse (expected 3 ops, got %zu)", batch.size());
        std::printf("  PASS: negative guard multi-use GET_ROWS rejected\n");
        ggml_free(ctx);
    }

    // Guard 2: GGML_TENSOR_FLAG_OUTPUT on intermediate must NOT fuse
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 2048, 1024);
        ggml_tensor * idx  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 256);
        ggml_tensor * gr   = ggml_get_rows(ctx, w, idx);
        ggml_set_output(gr);
        ggml_tensor * tr   = ggml_transpose(ctx, gr);
        ggml_tensor * cont = ggml_cont(ctx, tr);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, cont);
        opt_opfusion = 1;
        auto batch = solve_and_fuse(sess, gf);
        CHECK(!ggml_hexagon_tensor_is_fuseable(gr), "OUTPUT-flagged gr must NOT be fuseable");
        CHECK(batch.size() == 2, "OUTPUT-flagged gr must NOT fuse (expected 2 ops, got %zu)", batch.size());
        std::printf("  PASS: negative guard OUTPUT-flagged intermediate rejected\n");
        ggml_free(ctx);
    }

    // Guard 3: Non-32-aligned dims, mdev > 1, v73 >64KB stride, bitmask disabled
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 2048, 1024);
        ggml_tensor * idx  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 100);
        ggml_tensor * gr   = ggml_get_rows(ctx, w, idx);
        ggml_tensor * tr   = ggml_transpose(ctx, gr);
        ggml_tensor * cont = ggml_cont(ctx, tr);

        htp_get_rows_kernel_params kp = {};
        CHECK(!htp_kparams_solve_get_rows_transpose(&sess, w, idx, cont, &kp), "non-32 N0 must fail");

        ggml_tensor * idx2  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 256);
        ggml_tensor * cont2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 2048);
        sess.mdev_count = 2;
        CHECK(!htp_kparams_solve_get_rows_transpose(&sess, w, idx2, cont2, &kp), "mdev>1 must fail");
        sess.mdev_count = 1;

        ggml_tensor * idx3  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 32768);
        ggml_tensor * cont3 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32768, 2048);
        opt_arch = 73;
        CHECK(!htp_kparams_solve_get_rows_transpose(&sess, w, idx3, cont3, &kp), "v73 nb1>65535 must fail");
        opt_arch = 85;
        CHECK(htp_kparams_solve_get_rows_transpose(&sess, w, idx3, cont3, &kp), "v85 nb1=131072 should succeed");

        // Bitmask toggle disables fusion
        opt_opfusion = ~HTP_FUSE_GET_ROWS_TRANSPOSE;
        ggml_tensor * gr2  = ggml_get_rows(ctx, w, idx2);
        ggml_tensor * tr2  = ggml_transpose(ctx, gr2);
        ggml_tensor * c2   = ggml_cont(ctx, tr2);
        ggml_cgraph * gf   = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, c2);
        auto batch = solve_and_fuse(sess, gf);
        CHECK(batch.size() == 2, "disabled bitmask must prevent fusion (got %zu ops)", batch.size());
        opt_opfusion = 1;
        std::printf("  PASS: negative guards (unaligned, mdev>1, v73 stride, bitmask) rejected\n");
        ggml_free(ctx);
    }

    // Guard 4: Buffer aliasing / overlap between cont_dst and src0 or src1 must NOT fuse
    {
        for (int alias_target = 0; alias_target < 2; ++alias_target) {
            ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(p);

            ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 2048, 1024);
            ggml_tensor * idx  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 256);
            ggml_tensor * gr   = ggml_get_rows(ctx, w, idx);
            ggml_tensor * tr   = ggml_transpose(ctx, gr);
            ggml_tensor * cont = ggml_cont(ctx, tr);

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, cont);
            assign_mock_addrs(gf);
            // Force cont_dst to overlap src0 (alias_target==0) or src1 (alias_target==1)
            cont->data = (alias_target == 0)
                ? (uint8_t *) w->data + 4096u
                : (uint8_t *) idx->data;

            opt_opfusion = 1;
            htp_fusion_tag_graph(gf);
            std::vector<htp_opnode> batch;
            for (int i = 0; i < gf->n_nodes; ++i) {
                ggml_tensor * n = gf->nodes[i];
                if (ggml_op_is_empty(n->op)) continue;
                htp_opnode op(htp_op_remap(n), n);
                CHECK(htp_kparams_solve(&sess, op), "kparams solve failed");
                if (!batch.empty() && htp_fusion_try_fuse(&sess, batch.back(), op)) {
                    continue;
                }
                batch.push_back(std::move(op));
            }
            CHECK(batch.size() == 2, "overlap with %s must prevent fusion (got %zu ops)",
                  alias_target == 0 ? "src0" : "src1", batch.size());
            std::printf("  PASS: negative guard cont_dst overlapping %s rejected\n",
                        alias_target == 0 ? "src0" : "src1");
            ggml_free(ctx);
        }
    }

    return 0;
}

static int test_head_split_f16_and_concat_fusion() {
    ggml_hexagon_session sess = {};
    sess.vtcm_size  = 12u * 1024u * 1024u;
    sess.n_hvx      = 8u;
    sess.mdev_count = 1;
    opt_arch        = 85;
    opt_opfusion    = 1;

    // 1. Positive: GET_ROWS(F16) -> RESHAPE([256, 2, 2048]) -> PERMUTE(0,2,1,3) -> CPY(F16)
    //    (standalone, no CONCAT)
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * k_raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 512, 8192);
        ggml_tensor * cells = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2048);
        ggml_tensor * gr    = ggml_get_rows(ctx, k_raw, cells);
        ggml_tensor * k3    = ggml_reshape_3d(ctx, gr, 256, 2, 2048);
        ggml_tensor * kp    = ggml_permute(ctx, k3, 0, 2, 1, 3);
        ggml_tensor * kf16  = ggml_cast(ctx, kp, GGML_TYPE_F16);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, kf16);

        auto batch = solve_and_fuse(sess, gf);
        CHECK(batch.size() == 1, "head-split standalone should fuse to 1 op (got %zu)", batch.size());
        CHECK(batch[0].opcode == HTP_OP_GET_ROWS, "expected HTP_OP_GET_ROWS");
        const auto * kpar = batch[0].kparams<htp_get_rows_kernel_params>();
        CHECK(kpar->kernel_type == HTP_GET_ROWS_KERNEL_HEAD_SPLIT_F16, "expected HEAD_SPLIT_F16 kernel");
        CHECK((kpar->flags & HTP_GET_ROWS_FLAG_HEAD_SPLIT_CONCAT) == 0u, "standalone should not set CONCAT flag");
        CHECK(batch[0].inputs.size() == 2 && batch[0].dst() == kf16, "inputs/dst mismatch");
        CHECK(kpar->n_hvx == 8u && kpar->total_tasks == 2048u && kpar->pool_ratio == HTP_GET_ROWS_HEAD_SPLIT_MAX_CHUNK,
              "unexpected kparams (nhvx=%u tasks=%u chunk=%u)", kpar->n_hvx, kpar->total_tasks, kpar->pool_ratio);
        std::printf("  PASS: head-split F16 standalone fused (1 op, nhvx=%u, chunk=%u)\n", kpar->n_hvx, kpar->pool_ratio);
        ggml_free(ctx);
    }

    // 2. Positive: GET_ROWS(F16 / Q8_0 / F32) -> RESHAPE -> PERMUTE(0,2,1,3) -> CPY(F16) -> CONCAT(dim=1)
    {
        const ggml_type types[] = { GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_F32 };
        for (ggml_type stype : types) {
            ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(p);

            ggml_tensor * k_raw  = ggml_new_tensor_2d(ctx, stype, 512, 8192);
            ggml_tensor * cells  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2048);
            ggml_tensor * k_blk  = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 256, 7, 2);
            ggml_tensor * gr     = ggml_get_rows(ctx, k_raw, cells);
            ggml_tensor * k3     = ggml_reshape_3d(ctx, gr, 256, 2, 2048);
            ggml_tensor * kp     = ggml_permute(ctx, k3, 0, 2, 1, 3);
            ggml_tensor * kf16   = ggml_cast(ctx, kp, GGML_TYPE_F16);
            ggml_tensor * kcat   = ggml_concat(ctx, kf16, k_blk, 1);

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, kcat);

            auto batch = solve_and_fuse(sess, gf);
            CHECK(batch.size() == 1, "head-split+concat (%s) should fuse 3->1 (got %zu)", ggml_type_name(stype), batch.size());
            const auto * kpar = batch[0].kparams<htp_get_rows_kernel_params>();
            CHECK(kpar->kernel_type == HTP_GET_ROWS_KERNEL_HEAD_SPLIT_F16, "expected HEAD_SPLIT_F16 kernel");
            CHECK((kpar->flags & HTP_GET_ROWS_FLAG_HEAD_SPLIT_CONCAT) != 0u, "expected CONCAT flag set");
            CHECK(batch[0].inputs.size() == 3 && batch[0].inputs[2] == k_blk && batch[0].dst() == kcat,
                  "3-input fused concat wiring mismatch");
            std::printf("  PASS: head-split+concat (%s) fused 3->1 (nhvx=%u, chunk=%u)\n",
                        ggml_type_name(stype), kpar->n_hvx, kpar->pool_ratio);
            ggml_free(ctx);
        }
    }

    // 2b. Positive: Native Q8_0 GET_ROWS(Q8_0) -> RESHAPE -> PERMUTE(0,2,1,3) -> CPY(Q8_0) -> CONCAT(Q8_0, dim=1)
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * k_raw = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 512, 8192);
        ggml_tensor * cells = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2048);
        ggml_tensor * k_blk = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, 256, 7, 2);
        ggml_tensor * gr    = ggml_get_rows(ctx, k_raw, cells);
        ggml_tensor * k3    = ggml_reshape_3d(ctx, gr, 256, 2, 2048);
        ggml_tensor * kp    = ggml_permute(ctx, k3, 0, 2, 1, 3);
        ggml_tensor * kq8   = ggml_cast(ctx, kp, GGML_TYPE_Q8_0);
        ggml_tensor * kcat  = ggml_concat(ctx, kq8, k_blk, 1);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, kcat);

        auto batch = solve_and_fuse(sess, gf);
        CHECK(batch.size() == 1, "head-split-q8_0+concat should fuse 3->1 (got %zu)", batch.size());
        const auto * kpar = batch[0].kparams<htp_get_rows_kernel_params>();
        CHECK(kpar->kernel_type == HTP_GET_ROWS_KERNEL_HEAD_SPLIT_Q8_0, "expected HEAD_SPLIT_Q8_0 kernel");
        CHECK((kpar->flags & HTP_GET_ROWS_FLAG_HEAD_SPLIT_CONCAT) != 0u, "expected CONCAT flag set");
        CHECK(batch[0].inputs.size() == 3 && batch[0].inputs[2] == k_blk && batch[0].dst() == kcat,
              "3-input fused Q8_0 concat wiring mismatch");
        std::printf("  PASS: head-split-q8_0+concat fused 3->1 (nhvx=%u, chunk=%u)\n",
                    kpar->n_hvx, kpar->pool_ratio);
        ggml_free(ctx);
    }

    // 3. Negative guards: multi-use kf16 must NOT absorb CONCAT; overlap with src_tail/src0 must NOT fuse; wrong concat dim; bitmask off
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * k_raw  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 512, 8192);
        ggml_tensor * cells  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 249);
        ggml_tensor * k_blk  = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 256, 7, 2);
        ggml_tensor * gr     = ggml_get_rows(ctx, k_raw, cells);
        ggml_tensor * k3     = ggml_reshape_3d(ctx, gr, 256, 2, 249);
        ggml_tensor * kp     = ggml_permute(ctx, k3, 0, 2, 1, 3);
        ggml_tensor * kf16   = ggml_cast(ctx, kp, GGML_TYPE_F16);
        ggml_tensor * kcat   = ggml_concat(ctx, kf16, k_blk, 1);
        ggml_tensor * extra  = ggml_scale(ctx, kf16, 1.0f);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, kcat);
        ggml_build_forward_expand(gf, extra);

        auto batch = solve_and_fuse(sess, gf);
        CHECK(!ggml_hexagon_tensor_is_fuseable(kf16), "multi-use kf16 must NOT be fuseable");
        CHECK(batch.size() == 3, "multi-use kf16 should keep GET_ROWS(head-split)+CONCAT+SCALE (got %zu)", batch.size());
        CHECK(batch[0].opcode == HTP_OP_GET_ROWS &&
              batch[0].kparams<htp_get_rows_kernel_params>()->kernel_type == HTP_GET_ROWS_KERNEL_HEAD_SPLIT_F16 &&
              (batch[0].kparams<htp_get_rows_kernel_params>()->flags & HTP_GET_ROWS_FLAG_HEAD_SPLIT_CONCAT) == 0u,
              "GET_ROWS+CPY should still fuse while CONCAT stays separate");

        // Bitmask toggle disables fusion completely
        opt_opfusion = ~HTP_FUSE_GET_ROWS_HEAD_SPLIT;
        ggml_cgraph * gf2 = ggml_new_graph(ctx);
        ggml_tensor * gr2   = ggml_get_rows(ctx, k_raw, cells);
        ggml_tensor * k3_2  = ggml_reshape_3d(ctx, gr2, 256, 2, 249);
        ggml_tensor * kp2   = ggml_permute(ctx, k3_2, 0, 2, 1, 3);
        ggml_tensor * kf16_2 = ggml_cast(ctx, kp2, GGML_TYPE_F16);
        ggml_tensor * kcat2  = ggml_concat(ctx, kf16_2, k_blk, 1);
        ggml_build_forward_expand(gf2, kcat2);
        auto batch2 = solve_and_fuse(sess, gf2);
        CHECK(batch2.size() == 3, "disabled HTP_FUSE_GET_ROWS_HEAD_SPLIT must keep 3 ops (got %zu)", batch2.size());
        opt_opfusion = 1;
        std::printf("  PASS: head-split negative guards (multi-use CPY, bitmask toggle) passed\n");
        ggml_free(ctx);
    }

    // 4. Regression test for Win #3: row-split unary (B=7 < n_hvx=8 on v85) must fuse SILU+MUL -> GLU_SWIGLU
    //    and CONT(strided Q_gate) + SIGMOID + MUL -> 1 strided GLU_SIGMOID!
    {
        ggml_init_params p = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(p);

        // 4a. FFN SwiGLU at [6144, 7] on n_hvx=8 (SILU collapses to [1536, 28])
        ggml_tensor * gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 6144, 7);
        ggml_tensor * up   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 6144, 7);
        ggml_tensor * silu = ggml_silu(ctx, gate);
        ggml_tensor * act  = ggml_mul(ctx, silu, up);
        ggml_cgraph * gf   = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, act);
        auto batch = solve_and_fuse(sess, gf);
        CHECK(batch.size() == 1 && batch[0].opcode == HTP_OP_GLU_SWIGLU,
              "collapsed SILU[1536,28]+MUL[6144,7] must fuse into 1 GLU_SWIGLU (got %zu ops)", batch.size());

        // 4b. Q_gate CONT + SIGMOID[1024, 28] + MUL[4096, 7] -> 1 strided GLU_SIGMOID
        ggml_tensor * qfull  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8192, 7);
        ggml_tensor * qview  = ggml_view_3d(ctx, qfull, 256, 16, 7, 256 * 2 * sizeof(float), 256 * 2 * 16 * sizeof(float), 256 * sizeof(float));
        ggml_tensor * qgate  = ggml_cont_2d(ctx, qview, 4096, 7);
        ggml_tensor * oflat  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 7);
        ggml_tensor * sig    = ggml_sigmoid(ctx, qgate);
        ggml_tensor * gated  = ggml_mul(ctx, oflat, sig);
        ggml_cgraph * gf2    = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf2, gated);

        assign_mock_addrs(gf2);
        htp_fusion_tag_graph(gf2);
        std::vector<htp_opnode> batch2;
        for (int i = 0; i < gf2->n_nodes; ++i) {
            ggml_tensor * n = gf2->nodes[i];
            if (ggml_op_is_empty(n->op)) continue;
            htp_opnode op(htp_op_remap(n), n);
            CHECK(htp_kparams_solve(&sess, op), "kparams solve failed");
            if (!batch2.empty() && htp_fusion_try_fuse(&sess, batch2.back(), op)) {
                if (batch2.back().opcode == HTP_OP_GLU_SIGMOID && batch2.size() >= 2) {
                    std::vector<uint32_t> fl(batch2.size(), 0u);
                    unsigned int rm_idx = 0;
                    if (htp_fusion_try_fuse_cont_glu_sigmoid(&sess, batch2.data(), (unsigned int) batch2.size(), fl.data(), rm_idx)) {
                        batch2.erase(batch2.begin() + rm_idx);
                    }
                }
                continue;
            }
            batch2.push_back(std::move(op));
        }
        CHECK(batch2.size() == 1 && batch2[0].opcode == HTP_OP_GLU_SIGMOID,
              "CONT + collapsed SIGMOID[1024,28] + MUL[4096,7] must fuse 3->1 GLU_SIGMOID (got %zu ops)", batch2.size());
        std::printf("  PASS: collapsed B=7 SILU+MUL -> GLU_SWIGLU and CONT+SIGMOID+MUL -> 1 GLU_SIGMOID\n");
        ggml_free(ctx);
    }

    return 0;
}

int main(void) {
    int errs = 0;
    errs += test_fuse_2d_and_3d_positive();
    errs += test_negative_guards();
    errs += test_head_split_f16_and_concat_fusion();
    if (errs != 0) {
        std::fprintf(stderr, "FAIL: %d get-rows-transpose fusion test(s) failed\n", errs);
        return 1;
    }
    std::printf("PASS: all get-rows-transpose fusion tests passed\n");
    return 0;
}
