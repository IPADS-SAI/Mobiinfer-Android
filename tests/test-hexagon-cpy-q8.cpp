// Pure-host unit tests for Hexagon contiguous quantized copy solving and
// safe htp_prepare_cpy_opnode failure handling (dual-HTP cpy_tensor_async).

#include "ggml.h"
#include "htp-common.h"
#include "htp-kparams.h"
#include "htp-opnode.h"
#include "htp/cpy-ops.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

// Minimal host stubs for symbols referenced by htp-kparams*.cpp
int      opt_arch                       = 79;
size_t   opt_ndev                       = 2;
size_t   opt_nhvx                       = 6;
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
int      opt_fa_split                   = 1;
int      opt_li_select                  = 2;
int      opt_gdn_select                 = 2;
int      opt_ar_select                  = 2;
int      opt_ar_scatter                 = 1;
int      opt_opbatch                    = 0;
int      opt_opqueue                    = 0;
int      opt_optrace                    = 0;
int      opt_oppoll                     = 0;
uint64_t opt_opfusion                   = 1;
int      opt_rt_repack                  = 1;
int      opt_fuse_wnorm                 = 1;
int      opt_vtcm_pin                   = 0;

struct ggml_hexagon_session {
    const char * name       = "HTP0-host-test";
    size_t       vtcm_size  = 8u * 1024u * 1024u;
    uint32_t     n_hvx      = 6;
    uint32_t     n_hmx      = 1;
    uint32_t     mdev_count = 1;
};

const char * htp_session_name(const struct ggml_hexagon_session * sess) { return sess->name; }
size_t       htp_session_vtcm_size(const struct ggml_hexagon_session * sess) { return sess->vtcm_size; }
uint32_t     htp_session_n_hvx(const struct ggml_hexagon_session * sess) { return sess->n_hvx; }
uint32_t     htp_session_n_hmx(const struct ggml_hexagon_session * sess) { return sess->n_hmx; }
uint32_t     htp_session_mdev_count(const struct ggml_hexagon_session * sess) { return sess->mdev_count; }
bool         htp_session_has_capability(const struct ggml_hexagon_session *, uint32_t) { return true; }
bool         htp_session_tensor_is_extended(const struct ggml_hexagon_session *, const struct ggml_tensor *) { return false; }

bool ggml_hexagon_slab_meta_get(const struct ggml_tensor *, struct ggml_hexagon_slab_meta *);
bool ggml_hexagon_slab_nx_fuse_enabled();
void ggml_hexagon_slab_note_nx_fusion(bool);

bool ggml_hexagon_tensor_extra_is_owned(const struct ggml_tensor *) { return true; }
bool ggml_hexagon_tensor_is_pending_compact(const struct ggml_tensor *) { return false; }
bool ggml_hexagon_slab_meta_get(const struct ggml_tensor *, struct ggml_hexagon_slab_meta *) { return false; }
bool ggml_hexagon_slab_nx_fuse_enabled() { return true; }
void ggml_hexagon_slab_note_nx_fusion(bool) {}

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, ...) \
    do { \
        if (cond) { \
            ++g_pass; \
        } else { \
            ++g_fail; \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__); \
            std::fprintf(stderr, "\n"); \
        } \
    } while (0)

static ggml_tensor make_contig_tensor(
    ggml_type type, int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1, int64_t ne3 = 1
) {
    ggml_tensor t{};
    t.type  = type;
    t.ne[0] = ne0;
    t.ne[1] = ne1;
    t.ne[2] = ne2;
    t.ne[3] = ne3;
    const size_t  ts = ggml_type_size(type);
    const int64_t bs = ggml_blck_size(type);
    t.nb[0] = ts;
    t.nb[1] = (bs > 0) ? (ts * (size_t) (ne0 / bs)) : 0;
    t.nb[2] = t.nb[1] * (size_t) ne1;
    t.nb[3] = t.nb[2] * (size_t) ne2;
    return t;
}

static ggml_tensor make_fence_sync_tensor() {
    return make_contig_tensor(GGML_TYPE_I32, 1);
}

static void test_q8_0_contiguous_success(const ggml_hexagon_session & sess) {
    // 1. Typical dual-HTP Q8_0 KV cache slice: [512, 256] -> 4096 blocks of 34 bytes
    {
        ggml_tensor src = make_contig_tensor(GGML_TYPE_Q8_0, 512, 256);
        ggml_tensor dst = make_contig_tensor(GGML_TYPE_Q8_0, 512, 256);

        htp_opnode node(HTP_OP_CPY);
        bool skip_empty = true;
        const bool ok = htp_prepare_cpy_opnode(&sess, &src, &dst, nullptr, 0, node, &skip_empty);
        const auto * kp = node.kparams<htp_copy_kernel_params>();

        CHECK(ok, "Q8_0 [512,256] unfenced prepare should succeed");
        CHECK(!skip_empty, "Q8_0 [512,256] should not skip empty");
        CHECK(node.opcode == HTP_OP_CPY, "unfenced opcode should be HTP_OP_CPY");
        CHECK(kp->kernel_type == HTP_COPY_KERNEL_1D_CONTIG, "expected 1D_CONTIG, got %u", kp->kernel_type);
        CHECK(kp->src0_type_size == 34 && kp->dst_type_size == 34,
              "expected type_size 34/34, got %u/%u", kp->src0_type_size, kp->dst_type_size);
        CHECK(kp->total_elems == 4096u, "expected 4096 blocks, got %u", kp->total_elems);
    }

    // 2. Cross-physical-device fenced Q8_0 copy: [512, 256] with fence_seq
    {
        ggml_tensor src   = make_contig_tensor(GGML_TYPE_Q8_0, 512, 256);
        ggml_tensor dst   = make_contig_tensor(GGML_TYPE_Q8_0, 512, 256);
        ggml_tensor fence = make_fence_sync_tensor();

        htp_opnode node(HTP_OP_CPY);
        bool skip_empty = true;
        const uint32_t seq = 0x12345678u;
        const bool ok = htp_prepare_cpy_opnode(&sess, &src, &dst, &fence, seq, node, &skip_empty);
        const auto * kp = node.kparams<htp_copy_kernel_params>();

        CHECK(ok, "Q8_0 [512,256] fenced prepare should succeed");
        CHECK(!skip_empty, "fenced Q8_0 should not skip empty");
        CHECK(node.opcode == HTP_OP_CPY_FENCE, "fenced opcode should be HTP_OP_CPY_FENCE");
        CHECK(node.node != nullptr && node.node->src[1] != nullptr, "fenced opnode should carry sync_tensor in src[1]");
        CHECK(node.node != nullptr && (uint32_t) node.node->op_params[0] == seq,
              "fenced opnode should carry fence_seq");
        CHECK(kp->kernel_type == HTP_COPY_KERNEL_1D_CONTIG, "expected 1D_CONTIG, got %u", kp->kernel_type);
        CHECK(kp->total_elems == 4096u, "expected 4096 blocks, got %u", kp->total_elems);
    }

    // 3. Single Q8_0 block [32, 1]: must use 1D_CONTIG (NOT SCALAR)
    {
        ggml_tensor src = make_contig_tensor(GGML_TYPE_Q8_0, 32, 1);
        ggml_tensor dst = make_contig_tensor(GGML_TYPE_Q8_0, 32, 1);

        htp_opnode node(HTP_OP_CPY);
        bool skip_empty = false;
        const bool ok = htp_prepare_cpy_opnode(&sess, &src, &dst, nullptr, 0, node, &skip_empty);
        const auto * kp = node.kparams<htp_copy_kernel_params>();

        CHECK(ok, "Q8_0 [32,1] should succeed");
        CHECK(!skip_empty, "Q8_0 [32,1] should not skip empty");
        CHECK(kp->kernel_type == HTP_COPY_KERNEL_1D_CONTIG, "single Q8_0 block must use 1D_CONTIG, got %u", kp->kernel_type);
        CHECK(kp->total_elems == 1u, "expected 1 block, got %u", kp->total_elems);
        CHECK(kp->src0_type_size == 34 && kp->dst_type_size == 34, "expected 34/34");
    }

    // 4. Contiguous reshape Q8_0 [256, 64, 2, 1] -> [512, 64, 1, 1]
    {
        ggml_tensor src = make_contig_tensor(GGML_TYPE_Q8_0, 256, 64, 2, 1);
        ggml_tensor dst = make_contig_tensor(GGML_TYPE_Q8_0, 512, 64, 1, 1);

        htp_opnode node(HTP_OP_CPY);
        const bool ok = htp_prepare_cpy_opnode(&sess, &src, &dst, nullptr, 0, node, nullptr);
        const auto * kp = node.kparams<htp_copy_kernel_params>();

        CHECK(ok, "Q8_0 contiguous reshape should succeed");
        CHECK(kp->kernel_type == HTP_COPY_KERNEL_1D_CONTIG, "expected 1D_CONTIG");
        CHECK(kp->total_elems == 1024u, "expected 1024 blocks, got %u", kp->total_elems);
    }

    // 5. Max safe 32-bit byte boundary: 126322567 blocks * 34 = 4294967278 <= UINT32_MAX
    {
        constexpr int64_t max_blocks = (int64_t) (UINT32_MAX / 34u);
        ggml_tensor src = make_contig_tensor(GGML_TYPE_Q8_0, 32, max_blocks);
        ggml_tensor dst = make_contig_tensor(GGML_TYPE_Q8_0, 32, max_blocks);

        htp_opnode node(HTP_OP_CPY);
        const bool ok = htp_prepare_cpy_opnode(&sess, &src, &dst, nullptr, 0, node, nullptr);
        const auto * kp = node.kparams<htp_copy_kernel_params>();

        CHECK(ok, "Q8_0 max_blocks boundary should succeed");
        CHECK(kp->kernel_type == HTP_COPY_KERNEL_1D_CONTIG, "expected 1D_CONTIG");
        CHECK(kp->total_elems == (uint32_t) max_blocks, "expected %u blocks, got %u",
              (uint32_t) max_blocks, kp->total_elems);
    }

    // 6. Zero-element Q8_0: unfenced sets skip_empty=true, fenced keeps skip_empty=false
    {
        ggml_tensor src   = make_contig_tensor(GGML_TYPE_Q8_0, 32, 0);
        ggml_tensor dst   = make_contig_tensor(GGML_TYPE_Q8_0, 32, 0);
        ggml_tensor fence = make_fence_sync_tensor();

        htp_opnode node_nofence(HTP_OP_CPY);
        bool skip_nofence = false;
        CHECK(htp_prepare_cpy_opnode(&sess, &src, &dst, nullptr, 0, node_nofence, &skip_nofence),
              "empty Q8_0 unfenced should succeed");
        CHECK(skip_nofence, "empty Q8_0 unfenced must set skip_empty=true");
        CHECK(node_nofence.kparams<htp_copy_kernel_params>()->total_elems == 0u, "expected 0 blocks");

        htp_opnode node_fence(HTP_OP_CPY);
        bool skip_fence = true;
        CHECK(htp_prepare_cpy_opnode(&sess, &src, &dst, &fence, 7u, node_fence, &skip_fence),
              "empty Q8_0 fenced should succeed");
        CHECK(!skip_fence, "empty Q8_0 fenced must NOT skip_empty (fence must still signal)");
        CHECK(node_fence.opcode == HTP_OP_CPY_FENCE, "expected HTP_OP_CPY_FENCE");
    }
}

static void test_quantized_kv_copies(const ggml_hexagon_session & sess) {
    // The raw copy kernel counts whole quantization blocks, not scalar elements.
    const struct {
        ggml_type type;
        int64_t   width;
        uint32_t  blocks;
        uint32_t  bytes_per_block;
    } cases[] = {
        { GGML_TYPE_Q4_0,   64, 8, 18 },
        { GGML_TYPE_TQ4_0, 128, 4, 66 },
        { GGML_TYPE_TQ3_0, 128, 4, 50 },
    };
    for (const auto & c : cases) {
        const char * name = ggml_type_name(c.type);
        ggml_tensor src = make_contig_tensor(c.type, c.width, 4);
        ggml_tensor dst = make_contig_tensor(c.type, c.width, 4);
        ggml_tensor fence = make_fence_sync_tensor();
        for (bool fenced : { false, true }) {
            htp_opnode node(HTP_OP_CPY);
            bool skip_empty = true;
            const uint32_t seq = fenced ? 42u : 0u;
            const bool ok = htp_prepare_cpy_opnode(&sess, &src, &dst, fenced ? &fence : nullptr, seq, node, &skip_empty);
            CHECK(ok && !skip_empty, "%s fenced=%d should prepare a copy", name, fenced);
            if (!ok) {
                continue;
            }
            const auto * kp = node.kparams<htp_copy_kernel_params>();
            CHECK(node.opcode == (fenced ? HTP_OP_CPY_FENCE : HTP_OP_CPY), "%s fenced=%d wrong opcode", name, fenced);
            CHECK(kp->kernel_type == HTP_COPY_KERNEL_1D_CONTIG, "%s should use 1D_CONTIG", name);
            CHECK(kp->total_elems == c.blocks, "%s expected %u blocks, got %u", name, c.blocks, kp->total_elems);
            CHECK(kp->src0_type_size == c.bytes_per_block && kp->dst_type_size == c.bytes_per_block,
                  "%s expected %u bytes per block", name, c.bytes_per_block);
            if (fenced) {
                CHECK(node.node && node.node->src[1] && (uint32_t) node.node->op_params[0] == seq,
                      "%s should preserve the fence and its sequence", name);
            }
        }
    }
}

static void test_q8_0_and_unsupported_rejections(const ggml_hexagon_session & sess) {
    auto expect_reject = [&](const char * label, const ggml_tensor * src, ggml_tensor * dst,
                             const ggml_tensor * fence = nullptr) {
        htp_opnode node(HTP_OP_CPY);
        bool skip_empty = true;
        const bool ok = htp_prepare_cpy_opnode(&sess, src, dst, fence, 42u, node, &skip_empty);
        const auto * kp = node.kparams<htp_copy_kernel_params>();
        CHECK(!ok, "%s: expected prepare to reject", label);
        CHECK(!skip_empty, "%s: rejected prepare must not set skip_empty", label);
        CHECK(kp->kernel_type == HTP_COPY_KERNEL_UNSUPPORTED,
              "%s: rejected prepare must leave kernel_type=UNSUPPORTED, got %u", label, kp->kernel_type);
    };

    // 1. Null pointers
    {
        ggml_tensor t = make_contig_tensor(GGML_TYPE_Q8_0, 64, 4);
        expect_reject("null src", nullptr, &t);
        expect_reject("null dst", &t, nullptr);
    }

    // 2. Strided / non-contiguous Q8_0 (src or dst)
    {
        ggml_tensor src = make_contig_tensor(GGML_TYPE_Q8_0, 512, 64);
        ggml_tensor dst = make_contig_tensor(GGML_TYPE_Q8_0, 512, 64);
        src.nb[1] *= 2;
        src.nb[2] = src.nb[1] * (size_t) src.ne[1];
        src.nb[3] = src.nb[2];
        expect_reject("strided Q8_0 src", &src, &dst);

        ggml_tensor src2 = make_contig_tensor(GGML_TYPE_Q8_0, 512, 64);
        ggml_tensor dst2 = make_contig_tensor(GGML_TYPE_Q8_0, 512, 64);
        dst2.nb[1] *= 2;
        dst2.nb[2] = dst2.nb[1] * (size_t) dst2.ne[1];
        dst2.nb[3] = dst2.nb[2];
        expect_reject("strided Q8_0 dst", &src2, &dst2);
    }

    // 3. Non-standard nb[0] when ne[0] == blck_size (32)
    {
        ggml_tensor src = make_contig_tensor(GGML_TYPE_Q8_0, 32, 4);
        ggml_tensor dst = make_contig_tensor(GGML_TYPE_Q8_0, 32, 4);
        src.nb[0] = 68;
        expect_reject("bad nb[0] with ne[0]==32", &src, &dst);
    }

    // 4. Permuted / transposed Q8_0
    {
        ggml_tensor src = make_contig_tensor(GGML_TYPE_Q8_0, 64, 4);
        ggml_tensor dst = make_contig_tensor(GGML_TYPE_Q8_0, 64, 4);
        src.nb[0] = 272;
        src.nb[1] = 34;
        expect_reject("transposed Q8_0", &src, &dst);
    }

    // 5. Unaligned ne[0] (not divisible by 32)
    {
        ggml_tensor src = make_contig_tensor(GGML_TYPE_Q8_0, 48, 2);
        ggml_tensor dst = make_contig_tensor(GGML_TYPE_Q8_0, 48, 2);
        expect_reject("unaligned Q8_0 ne[0]=48", &src, &dst);
    }

    // 6. Mismatched element counts
    {
        ggml_tensor src = make_contig_tensor(GGML_TYPE_Q8_0, 512, 256);
        ggml_tensor dst = make_contig_tensor(GGML_TYPE_Q8_0, 512, 128);
        expect_reject("mismatched Q8_0 nelements", &src, &dst);
    }

    // 7. Negative dimensions whose product looks positive
    {
        ggml_tensor src = make_contig_tensor(GGML_TYPE_Q8_0, 32, 1);
        ggml_tensor dst = make_contig_tensor(GGML_TYPE_Q8_0, 32, 1);
        src.ne[1] = -2;
        src.ne[2] = -2;
        dst.ne[1] = -2;
        dst.ne[2] = -2;
        expect_reject("negative dims Q8_0", &src, &dst);
    }

    // 8. uint32_t byte overflow: (UINT32_MAX / 34 + 1) * 34 > UINT32_MAX
    {
        constexpr int64_t overflow_blocks = (int64_t) (UINT32_MAX / 34u) + 1;
        ggml_tensor src = make_contig_tensor(GGML_TYPE_Q8_0, 32, overflow_blocks);
        ggml_tensor dst = make_contig_tensor(GGML_TYPE_Q8_0, 32, overflow_blocks);
        expect_reject("uint32 byte overflow Q8_0", &src, &dst);
    }

    // 9. Directly tiled Q8_0 tensor (src or dst) and view over tiled base
    {
        ggml_tensor base = make_contig_tensor(GGML_TYPE_Q8_0, 512, 64);
        ggml_hexagon_tensor_set_flags(&base, HTP_TENSOR_TILED);
        ggml_tensor plain = make_contig_tensor(GGML_TYPE_Q8_0, 512, 64);

        expect_reject("tiled Q8_0 src", &base, &plain);
        expect_reject("tiled Q8_0 dst", &plain, &base);

        ggml_tensor view = make_contig_tensor(GGML_TYPE_Q8_0, 512, 32);
        view.view_src = &base;
        ggml_tensor plain32 = make_contig_tensor(GGML_TYPE_Q8_0, 512, 32);
        expect_reject("view over tiled Q8_0 src", &view, &plain32);
        expect_reject("view over tiled Q8_0 dst", &plain32, &view);

        // Also check htp_kparams_solve directly rejects tiled Q8_0 for graph-level CPY
        ggml_tensor op = plain;
        op.op     = GGML_OP_CPY;
        op.src[0] = &base;
        htp_copy_kernel_params kp{};
        CHECK(!htp_kparams_solve(&sess, &op, &kp), "htp_kparams_solve must reject tiled Q8_0 src");
        CHECK(kp.kernel_type == HTP_COPY_KERNEL_UNSUPPORTED, "expected UNSUPPORTED");
    }

    // 10. Unsupported type combinations (must reject BEFORE DSP submission, both fenced & unfenced)
    {
        ggml_tensor fence = make_fence_sync_tensor();

        ggml_tensor q8  = make_contig_tensor(GGML_TYPE_Q8_0, 64, 4);
        ggml_tensor f32 = make_contig_tensor(GGML_TYPE_F32,  64, 4);
        ggml_tensor f16 = make_contig_tensor(GGML_TYPE_F16,  64, 4);
        expect_reject("Q8_0 -> F32 unfenced", &q8, &f32);
        expect_reject("Q8_0 -> F32 fenced",   &q8, &f32, &fence);
        expect_reject("Q8_0 -> F16",          &q8, &f16);
        expect_reject("F16 -> Q8_0",          &f16, &q8);

        ggml_tensor q4 = make_contig_tensor(GGML_TYPE_Q4_0, 64, 4);
        expect_reject("Q4_0 -> Q8_0 unfenced", &q4, &q8);
        expect_reject("Q4_0 -> Q8_0 fenced",   &q4, &q8, &fence);
        ggml_tensor tq3 = make_contig_tensor(GGML_TYPE_TQ3_0, 128, 4);
        ggml_tensor tq4 = make_contig_tensor(GGML_TYPE_TQ4_0, 128, 4);
        expect_reject("TQ3_0 -> TQ4_0 unfenced", &tq3, &tq4);
        expect_reject("TQ3_0 -> TQ4_0 fenced",   &tq3, &tq4, &fence);

        ggml_tensor i64_a = make_contig_tensor(GGML_TYPE_I64, 16, 2);
        ggml_tensor i64_b = make_contig_tensor(GGML_TYPE_I64, 16, 2);
        expect_reject("I64 -> I64", &i64_a, &i64_b);
    }
}

static void test_existing_copy_regressions(const ggml_hexagon_session & sess) {
    // 1. F32 -> Q8_0 conversion still selects SAMESHAPE_CONVERT
    {
        ggml_tensor src = make_contig_tensor(GGML_TYPE_F32,  512, 16);
        ggml_tensor dst = make_contig_tensor(GGML_TYPE_Q8_0, 512, 16);

        htp_opnode node(HTP_OP_CPY);
        const bool ok = htp_prepare_cpy_opnode(&sess, &src, &dst, nullptr, 0, node, nullptr);
        const auto * kp = node.kparams<htp_copy_kernel_params>();

        CHECK(ok, "F32 -> Q8_0 should still succeed");
        CHECK(kp->kernel_type == HTP_COPY_KERNEL_SAMESHAPE_CONVERT,
              "F32 -> Q8_0 expected SAMESHAPE_CONVERT, got %u", kp->kernel_type);
    }

    // 2. F32 -> F32 contiguous
    {
        ggml_tensor src = make_contig_tensor(GGML_TYPE_F32, 512, 16);
        ggml_tensor dst = make_contig_tensor(GGML_TYPE_F32, 512, 16);

        htp_opnode node(HTP_OP_CPY);
        const bool ok = htp_prepare_cpy_opnode(&sess, &src, &dst, nullptr, 0, node, nullptr);
        const auto * kp = node.kparams<htp_copy_kernel_params>();

        CHECK(ok, "F32 -> F32 should succeed");
        CHECK(kp->kernel_type == HTP_COPY_KERNEL_1D_CONTIG, "expected 1D_CONTIG");
        CHECK(kp->src0_type_size == 4 && kp->dst_type_size == 4, "expected 4/4");
        CHECK(kp->total_elems == 8192u, "expected 8192 elems");
    }

    // 3. F16 -> F16 contiguous
    {
        ggml_tensor src = make_contig_tensor(GGML_TYPE_F16, 512, 16);
        ggml_tensor dst = make_contig_tensor(GGML_TYPE_F16, 512, 16);

        htp_opnode node(HTP_OP_CPY);
        const bool ok = htp_prepare_cpy_opnode(&sess, &src, &dst, nullptr, 0, node, nullptr);
        const auto * kp = node.kparams<htp_copy_kernel_params>();

        CHECK(ok, "F16 -> F16 should succeed");
        CHECK(kp->kernel_type == HTP_COPY_KERNEL_1D_CONTIG, "expected 1D_CONTIG");
        CHECK(kp->src0_type_size == 2 && kp->dst_type_size == 2, "expected 2/2");
        CHECK(kp->total_elems == 8192u, "expected 8192 elems");
    }

    // 4. Scalar I32 -> I32 and F32 -> F32
    {
        ggml_tensor i32_a = make_contig_tensor(GGML_TYPE_I32, 1);
        ggml_tensor i32_b = make_contig_tensor(GGML_TYPE_I32, 1);

        htp_opnode node(HTP_OP_CPY);
        bool skip_empty = true;
        const bool ok = htp_prepare_cpy_opnode(&sess, &i32_a, &i32_b, nullptr, 0, node, &skip_empty);
        const auto * kp = node.kparams<htp_copy_kernel_params>();

        CHECK(ok, "I32 [1] scalar should succeed");
        CHECK(!skip_empty, "I32 [1] should not skip empty");
        CHECK(kp->kernel_type == HTP_COPY_KERNEL_SCALAR, "expected SCALAR, got %u", kp->kernel_type);
        CHECK(kp->total_elems == 1u, "expected 1 elem");
    }
}

int main() {
    ggml_hexagon_session sess{};

    test_q8_0_contiguous_success(sess);
    test_quantized_kv_copies(sess);
    test_q8_0_and_unsupported_rejections(sess);
    test_existing_copy_regressions(sess);

    std::printf("test-hexagon-cpy-q8: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
