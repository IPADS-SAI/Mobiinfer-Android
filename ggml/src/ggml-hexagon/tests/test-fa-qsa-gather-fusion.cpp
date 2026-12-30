// Host-only contract unit test for HTP_FUSE_FA_QSA_GATHER:
//   GET_ROWS_HEAD_SPLIT_{Q8_0,F16}[+CONCAT](K) + GET_ROWS_HEAD_SPLIT_{Q8_0,F16}[+CONCAT](V) +
//   HMX FLASH_ATTN_EXT[+QSA_STATS] -> single HMX FLASH_ATTN_EXT (HTP_FA_FLAG_QSA_GATHER).
// Links directly against production htp-fusion.cpp, htp-kparams.cpp, and htp-opnode.cpp.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "htp-common.h"
#include "htp-fusion.h"
#include "htp-kparams.h"
#include "htp/flash-attn-ops.h"
#include "htp/get-rows-ops.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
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

namespace {

struct mock_buf_ctx {
    uintptr_t base;
    size_t    size;
};

static uintptr_t g_next_vaddr = 0x1000000000ULL;

static void mock_buf_free(ggml_backend_buffer_t buf) {
    delete static_cast<mock_buf_ctx *>(buf->context);
}

static void * mock_buf_get_base(ggml_backend_buffer_t buf) {
    return reinterpret_cast<void *>(static_cast<mock_buf_ctx *>(buf->context)->base);
}

static enum ggml_status mock_buf_init_tensor(ggml_backend_buffer_t, ggml_tensor *) {
    return GGML_STATUS_SUCCESS;
}

static void mock_buf_reset(ggml_backend_buffer_t) {}

static const char * mock_buft_name_htp(ggml_backend_buffer_type_t) { return "HTP0-mock"; }

static ggml_backend_buffer_t mock_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * ctx = new mock_buf_ctx();
    ctx->size  = size;
    g_next_vaddr = (g_next_vaddr + 0x100000ULL - 1ULL) & ~(0x100000ULL - 1ULL);
    ctx->base  = g_next_vaddr;
    g_next_vaddr += ((size + 0x100000ULL) & ~(0x100000ULL - 1ULL));

    auto * buf = new ggml_backend_buffer();
    std::memset(buf, 0, sizeof(*buf));
    buf->iface.free_buffer = mock_buf_free;
    buf->iface.get_base    = mock_buf_get_base;
    buf->iface.init_tensor = mock_buf_init_tensor;
    buf->iface.reset       = mock_buf_reset;
    buf->buft              = buft;
    buf->context           = ctx;
    buf->size              = size;
    buf->usage             = GGML_BACKEND_BUFFER_USAGE_COMPUTE;
    return buf;
}

static size_t mock_buft_get_alignment(ggml_backend_buffer_type_t) { return 128; }
static size_t mock_buft_get_max_size(ggml_backend_buffer_type_t) { return (size_t) 4ULL * 1024ULL * 1024ULL * 1024ULL; }
static size_t mock_buft_get_alloc_size(ggml_backend_buffer_type_t, const ggml_tensor * t) { return ggml_nbytes(t); }

static ggml_backend_buffer_type make_mock_buft() {
    ggml_backend_buffer_type bt {};
    bt.iface.get_name       = mock_buft_name_htp;
    bt.iface.alloc_buffer   = mock_buft_alloc_buffer;
    bt.iface.get_alignment  = mock_buft_get_alignment;
    bt.iface.get_max_size   = mock_buft_get_max_size;
    bt.iface.get_alloc_size = mock_buft_get_alloc_size;
    return bt;
}

static ggml_backend_buffer_type g_mock_buft_htp = make_mock_buft();

} // namespace

extern "C" {
void ggml_critical_section_start(void) {}
void ggml_critical_section_end(void) {}
const char * ggml_backend_buft_name(ggml_backend_buffer_type_t buft) { return buft->iface.get_name(buft); }
ggml_backend_buffer_t ggml_backend_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    return buft->iface.alloc_buffer(buft, size);
}
ggml_backend_buffer_t ggml_backend_buft_alloc_buffer_n(ggml_backend_buffer_type_t buft, ggml_tensor **, int) {
    return buft->iface.alloc_buffer(buft, 128);
}
size_t ggml_backend_buft_get_alignment(ggml_backend_buffer_type_t buft) { return buft->iface.get_alignment(buft); }
size_t ggml_backend_buft_get_max_size(ggml_backend_buffer_type_t buft) { return buft->iface.get_max_size(buft); }
size_t ggml_backend_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * t) {
    return buft->iface.get_alloc_size(buft, t);
}
size_t ggml_backend_buft_get_alloc_size_n(ggml_backend_buffer_type_t, ggml_tensor **, int) { return 0; }
bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t) { return false; }
void ggml_backend_buffer_free(ggml_backend_buffer_t buf) {
    if (!buf) return;
    if (buf->iface.free_buffer) buf->iface.free_buffer(buf);
    delete buf;
}
void * ggml_backend_buffer_get_base(ggml_backend_buffer_t buf) { return buf->iface.get_base(buf); }
size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t buf) { return buf->size; }
size_t ggml_backend_buffer_get_alignment(ggml_backend_buffer_t buf) { return ggml_backend_buft_get_alignment(buf->buft); }
size_t ggml_backend_buffer_get_alloc_size(ggml_backend_buffer_t buf, const ggml_tensor * t) {
    return ggml_backend_buft_get_alloc_size(buf->buft, t);
}
void ggml_backend_buffer_set_usage(ggml_backend_buffer_t buf, enum ggml_backend_buffer_usage usage) {
    buf->usage = usage;
}
enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t buf) {
    return buf ? buf->usage : GGML_BACKEND_BUFFER_USAGE_ANY;
}
const char * ggml_backend_buffer_name(ggml_backend_buffer_t) { return "mock"; }
void ggml_backend_buffer_reset(ggml_backend_buffer_t buf) {
    if (buf && buf->iface.reset) buf->iface.reset(buf);
}
enum ggml_status ggml_backend_tensor_alloc(ggml_backend_buffer_t buf, ggml_tensor * t, void * addr) {
    t->buffer = buf;
    t->data   = addr;
    return GGML_STATUS_SUCCESS;
}
enum ggml_status ggml_backend_view_init(ggml_tensor * t) {
    GGML_ASSERT(t->view_src != NULL);
    t->buffer = t->view_src->buffer;
    t->data   = (char *) t->view_src->data + t->view_offs;
    return GGML_STATUS_SUCCESS;
}
ggml_backend_buffer_type_t ggml_backend_get_default_buffer_type(ggml_backend_t) { return &g_mock_buft_htp; }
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

#define CHECK(cond, fmt, ...)                                                                   \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            return 1;                                                                           \
        }                                                                                       \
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
        ggml_tensor * n = gf->nodes[i];
        for (int s = 0; s < GGML_MAX_SRC; ++s) assign_one(n->src[s]);
        assign_one(n);
    }
}

static htp_opnode make_head_split_op(
        const ggml_hexagon_session * sess,
        ggml_tensor * src_raw,
        ggml_tensor * cells,
        ggml_tensor * src_tail,
        ggml_tensor * dst_cat) {
    htp_opnode op(HTP_OP_GET_ROWS);
    op.node = dst_cat;
    op.inputs.clear();
    op.inputs.push_back(src_raw);
    op.inputs.push_back(cells);
    if (src_tail) {
        op.inputs.push_back(src_tail);
    }
    op.outputs.clear();
    op.outputs.push_back(dst_cat);
    struct htp_get_rows_kernel_params kp;
    const bool ok = htp_kparams_solve_get_rows_head_split_f16(sess, src_raw, cells, src_tail, dst_cat, &kp);
    if (!ok) {
        std::fprintf(stderr, "FATAL: htp_kparams_solve_get_rows_head_split_f16 failed\n");
        std::exit(2);
    }
    op.set_kparams(kp);
    return op;
}

static htp_opnode make_fa_op(const ggml_hexagon_session * sess, ggml_tensor * fa_node) {
    htp_opnode op(HTP_OP_FLASH_ATTN_EXT);
    op.node = fa_node;
    op.inputs.clear();
    for (int i = 0; i < 5; ++i) {
        if (fa_node->src[i] || i < 4) {
            op.inputs.push_back(fa_node->src[i]);
        }
    }
    op.outputs.clear();
    op.outputs.push_back(fa_node);
    const bool ok = htp_kparams_solve(sess, op);
    if (!ok) {
        std::fprintf(stderr, "FATAL: htp_kparams_solve FLASH_ATTN_EXT failed\n");
        std::exit(2);
    }
    return op;
}

static int test_single_fa_typed(ggml_type k_type, ggml_type v_type, int64_t N_pre, int64_t B_tail) {
    std::vector<uint8_t> mem(32 * 1024 * 1024);
    ggml_init_params gp = { mem.size(), mem.data(), true };
    ggml_context * ctx  = ggml_init(gp);
    CHECK(ctx != nullptr, "ggml_init failed");

    const int64_t D = 256, H_kv = 2, G = 8, H_q = H_kv * G, B = 7, kv_alloc = 4096;
    const int64_t N_tot = N_pre + B_tail;

    ggml_tensor * q     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, B, H_q);
    ggml_tensor * k_raw = ggml_new_tensor_2d(ctx, k_type, D * H_kv, kv_alloc);
    ggml_tensor * v_raw = ggml_new_tensor_2d(ctx, v_type, D * H_kv, kv_alloc);
    ggml_tensor * cells = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N_pre);
    ggml_tensor * k_blk = B_tail > 0 ? ggml_new_tensor_3d(ctx, k_type, D, B_tail, H_kv) : nullptr;
    ggml_tensor * v_blk = B_tail > 0 ? ggml_new_tensor_3d(ctx, v_type, D, B_tail, H_kv) : nullptr;
    ggml_tensor * mask  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, N_tot, B);
    ggml_tensor * sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H_q);

    ggml_tensor * k_pre = ggml_cast(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, ggml_get_rows(ctx, k_raw, cells), D, H_kv, N_pre), 0, 2, 1, 3), k_type);
    ggml_tensor * v_pre = ggml_cast(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, ggml_get_rows(ctx, v_raw, cells), D, H_kv, N_pre), 0, 2, 1, 3), v_type);
    ggml_tensor * k_cat = B_tail > 0 ? ggml_concat(ctx, k_pre, k_blk, 1) : k_pre;
    ggml_tensor * v_cat = B_tail > 0 ? ggml_concat(ctx, v_pre, v_blk, 1) : v_pre;

    ggml_tensor * o_fa = ggml_flash_attn_ext(ctx, q, k_cat, v_cat, mask, 1.0f / std::sqrt((float) D), 0.0f, 0.0f);
    ggml_flash_attn_ext_add_sinks(o_fa, sinks);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 256, false);
    ggml_build_forward_expand(gf, o_fa);
    assign_mock_addrs(gf);
    htp_fusion_tag_graph(gf);

    CHECK(ggml_hexagon_tensor_is_fuseable(k_cat), "k_cat should be single-use fuseable");
    CHECK(ggml_hexagon_tensor_is_fuseable(v_cat), "v_cat should be single-use fuseable");

    ggml_hexagon_session sess;
    htp_opnode ops[3] = {
        make_head_split_op(&sess, k_raw, cells, k_blk, k_cat),
        make_head_split_op(&sess, v_raw, cells, v_blk, v_cat),
        make_fa_op(&sess, o_fa),
    };
    uint32_t flags[3] = { 0, 0, 0 };
    unsigned int n_ops = 3;

    CHECK(htp_fusion_try_fuse_fa_qsa_gather(&sess, ops, n_ops, flags, false),
          "expected QSA_GATHER fusion for k_type=%d v_type=%d N_pre=%lld B_tail=%lld",
          (int) k_type, (int) v_type, (long long) N_pre, (long long) B_tail);
    CHECK(n_ops == 1u, "expected n_ops==1 after fusion, got %u", n_ops);
    CHECK(ops[0].opcode == HTP_OP_FLASH_ATTN_EXT, "expected FLASH_ATTN_EXT");
    const auto * kp = ops[0].kparams<htp_fa_kernel_params>();
    CHECK((kp->flags & HTP_FA_FLAG_QSA_GATHER) != 0u, "HTP_FA_FLAG_QSA_GATHER not set");
    CHECK(ops[0].inputs[0] == q && ops[0].inputs[1] == k_raw && ops[0].inputs[2] == v_raw &&
          ops[0].inputs[3] == mask && ops[0].inputs[4] == sinks && ops[0].inputs[5] == cells,
          "fused inputs[0..5] mismatch");
    if (B_tail > 0) {
        CHECK(ops[0].inputs.size() == 8u && ops[0].inputs[6] == k_blk && ops[0].inputs[7] == v_blk,
              "fused tail inputs[6..7] mismatch");
    } else {
        CHECK(ops[0].inputs.size() == 6u, "expected 6 inputs without tail");
    }
    if (N_tot > kp->Bc) {
        CHECK(kp->u.hmx.pipeline == 1, "multi-chunk QSA_GATHER must have pipeline=1");
    }

    // Negative check: mismatched cells must decline
    {
        ggml_tensor * cells2 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N_pre);
        cells2->data = (void *) 0x20000000ull;
        htp_opnode bad[3] = {
            make_head_split_op(&sess, k_raw, cells, k_blk, k_cat),
            make_head_split_op(&sess, v_raw, cells2, v_blk, v_cat),
            make_fa_op(&sess, o_fa),
        };
        unsigned int bn = 3;
        CHECK(!htp_fusion_try_fuse_fa_qsa_gather(&sess, bad, bn, flags, false),
              "mismatched cells must decline fusion");
    }

    // Negative check: mdev > 1 must decline
    {
        ggml_hexagon_session mdev_sess = sess;
        mdev_sess.mdev_count = 2;
        htp_opnode bad[3] = {
            make_head_split_op(&sess, k_raw, cells, k_blk, k_cat),
            make_head_split_op(&sess, v_raw, cells, v_blk, v_cat),
            make_fa_op(&sess, o_fa),
        };
        unsigned int bn = 3;
        CHECK(!htp_fusion_try_fuse_fa_qsa_gather(&mdev_sess, bad, bn, flags, false),
              "mdev>1 must decline fusion");
    }

    // Negative check: HVX FA must decline
    {
        htp_opnode bad[3] = {
            make_head_split_op(&sess, k_raw, cells, k_blk, k_cat),
            make_head_split_op(&sess, v_raw, cells, v_blk, v_cat),
            make_fa_op(&sess, o_fa),
        };
        htp_fa_kernel_params hvx_kp = *bad[2].kparams<htp_fa_kernel_params>();
        hvx_kp.kernel_type = HTP_FA_KERNEL_HVX;
        bad[2].set_kparams(hvx_kp);
        unsigned int bn = 3;
        CHECK(!htp_fusion_try_fuse_fa_qsa_gather(&sess, bad, bn, flags, false),
              "HVX FA must decline QSA_GATHER fusion");
    }

    // Negative check: mask->nb[1] == 0 (broadcasted mask row) with q->ne[1] > 1 must decline (2D-DMA src_stride==0 guard)
    {
        ggml_tensor bad_mask = *mask;
        bad_mask.nb[1] = 0;
        htp_opnode bad[3] = {
            make_head_split_op(&sess, k_raw, cells, k_blk, k_cat),
            make_head_split_op(&sess, v_raw, cells, v_blk, v_cat),
            make_fa_op(&sess, o_fa),
        };
        bad[2].inputs[3] = &bad_mask;
        unsigned int bn = 3;
        CHECK(!htp_fusion_try_fuse_fa_qsa_gather(&sess, bad, bn, flags, false),
              "mask->nb[1]==0 with M>1 must decline QSA_GATHER fusion");
    }

    // Negative check: mask->ne[1] < q->ne[1] must decline (OOB mask guard)
    {
        ggml_tensor bad_mask = *mask;
        bad_mask.ne[1] = B - 1;
        htp_opnode bad[3] = {
            make_head_split_op(&sess, k_raw, cells, k_blk, k_cat),
            make_head_split_op(&sess, v_raw, cells, v_blk, v_cat),
            make_fa_op(&sess, o_fa),
        };
        bad[2].inputs[3] = &bad_mask;
        unsigned int bn = 3;
        CHECK(!htp_fusion_try_fuse_fa_qsa_gather(&sess, bad, bn, flags, false),
              "mask->ne[1] < q->ne[1] must decline QSA_GATHER fusion");
    }

    ggml_free(ctx);
    return 0;
}

static int test_dual_fa_qsa_stats_guard_and_fuse(ggml_type k_type, ggml_type v_type, int64_t B_tail, bool use_external_cpy_view) {
    std::vector<uint8_t> mem(32 * 1024 * 1024);
    ggml_init_params gp = { mem.size(), mem.data(), true };
    ggml_context * ctx  = ggml_init(gp);
    CHECK(ctx != nullptr, "ggml_init failed");

    const int64_t D = 256, H_kv = 2, G = 8, H_q = H_kv * G, B = 7, N_pre = (B_tail > 0 ? 2048 : 256), kv_alloc = 4096;
    const int64_t N_tot = N_pre + B_tail;

    ggml_tensor * q     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, B, H_q);
    ggml_tensor * k_raw = ggml_new_tensor_2d(ctx, k_type, D * H_kv, kv_alloc);
    ggml_tensor * v_raw = ggml_new_tensor_2d(ctx, v_type, D * H_kv, kv_alloc);
    ggml_tensor * cells = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N_pre);
    ggml_tensor * k_blk = B_tail > 0 ? ggml_new_tensor_3d(ctx, k_type, D, B_tail, H_kv) : nullptr;
    ggml_tensor * v_blk = B_tail > 0 ? ggml_new_tensor_3d(ctx, v_type, D, B_tail, H_kv) : nullptr;
    ggml_tensor * mask  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, N_tot, B);
    ggml_tensor * sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H_q);

    ggml_tensor * k_perm = ggml_permute(ctx, ggml_reshape_3d(ctx, ggml_get_rows(ctx, k_raw, cells), D, H_kv, N_pre), 0, 2, 1, 3);
    ggml_tensor * v_perm = ggml_permute(ctx, ggml_reshape_3d(ctx, ggml_get_rows(ctx, v_raw, cells), D, H_kv, N_pre), 0, 2, 1, 3);
    ggml_tensor * k_pre  = nullptr;
    ggml_tensor * v_pre  = nullptr;
    if (use_external_cpy_view) {
        ggml_tensor * ext_k = ggml_new_tensor_3d(ctx, k_type, D, N_pre, H_kv);
        ggml_tensor * ext_v = ggml_new_tensor_3d(ctx, v_type, D, N_pre, H_kv);
        k_pre = ggml_cpy(ctx, k_perm, ext_k); // view_src == ext_k (external destination!)
        v_pre = ggml_cpy(ctx, v_perm, ext_v);
    } else {
        k_pre = ggml_cast(ctx, k_perm, k_type); // view_src == nullptr, src[1] == self
        v_pre = ggml_cast(ctx, v_perm, v_type);
    }
    ggml_tensor * k_cat = B_tail > 0 ? ggml_concat(ctx, k_pre, k_blk, 1) : k_pre;
    ggml_tensor * v_cat = B_tail > 0 ? ggml_concat(ctx, v_pre, v_blk, 1) : v_pre;

    const float kq_scale = 1.0f / std::sqrt((float) D);
    ggml_tensor * o_kv_fa = ggml_flash_attn_ext(ctx, q, k_cat, v_cat, mask, kq_scale, 0.0f, 0.0f);
    ggml_tensor * o_sk_fa = ggml_flash_attn_ext(ctx, q, k_cat, v_cat, mask, kq_scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_add_sinks(o_sk_fa, sinks);

    ggml_tensor * sq_kv      = ggml_clamp(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, o_kv_fa)), 1.0e-12f, 1.0e30f);
    ggml_tensor * sq_sk      = ggml_sum_rows(ctx, ggml_sqr(ctx, o_sk_fa));
    ggml_tensor * w_kv_t     = ggml_reshape_2d(ctx, ggml_clamp(ctx, ggml_sqrt(ctx, ggml_div(ctx, sq_sk, sq_kv)), 1.0e-6f, 1.0f - 1.0e-6f), H_q, B);
    ggml_tensor * p_sink_t   = ggml_scale_bias(ctx, w_kv_t, -1.0f, 1.0f);
    ggml_tensor * lse_kv_t   = ggml_add(ctx, ggml_sub(ctx, ggml_log(ctx, w_kv_t), ggml_log(ctx, p_sink_t)), sinks);
    ggml_tensor * tanh_lse_t = ggml_tanh(ctx, ggml_scale(ctx, lse_kv_t, 0.1f));
    ggml_tensor * qsa_stats  = ggml_concat(ctx, p_sink_t, tanh_lse_t, 0);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 256, false);
    ggml_build_forward_expand(gf, o_sk_fa);
    ggml_build_forward_expand(gf, qsa_stats);
    assign_mock_addrs(gf);
    htp_fusion_tag_graph(gf);

    // P0 invariant: k_cat/v_cat have use_count>=2 so they MUST NOT have HTP_TENSOR_FUSEABLE.
    CHECK(!ggml_hexagon_tensor_is_fuseable(k_cat), "dual-FA k_cat must NOT have HTP_TENSOR_FUSEABLE");
    CHECK(!ggml_hexagon_tensor_is_fuseable(v_cat), "dual-FA v_cat must NOT have HTP_TENSOR_FUSEABLE");
    if (use_external_cpy_view) {
        // ggml_cpy into external destination (view_src != nullptr) MUST NOT be tagged DUAL_FA_ONLY!
        CHECK(!ggml_hexagon_tensor_is_dual_fa_only(k_cat), "external ggml_cpy view must NOT get HTP_TENSOR_HOST_DUAL_FA_ONLY");
        CHECK(!ggml_hexagon_tensor_is_dual_fa_only(v_cat), "external ggml_cpy view must NOT get HTP_TENSOR_HOST_DUAL_FA_ONLY");
        ggml_hexagon_session sess;
        uint32_t flags[3] = { 0, 0, 0 };
        htp_opnode fa_fused = make_fa_op(&sess, o_sk_fa);
        htp_fa_kernel_params kp = *fa_fused.kparams<htp_fa_kernel_params>();
        kp.flags |= HTP_FA_FLAG_QSA_STATS;
        fa_fused.set_kparams(kp);
        fa_fused.outputs.push_back(qsa_stats);
        htp_opnode ops[3] = {
            make_head_split_op(&sess, k_raw, cells, nullptr, k_cat),
            make_head_split_op(&sess, v_raw, cells, nullptr, v_cat),
            fa_fused,
        };
        unsigned int n_ops = 3;
        CHECK(!htp_fusion_try_fuse_fa_qsa_gather(&sess, ops, n_ops, flags, /*after_qsa_stats=*/true),
              "external ggml_cpy view must decline QSA_GATHER fusion even after FA_QSA_STATS");
        ggml_free(ctx);
        return 0;
    }

    CHECK(ggml_hexagon_tensor_is_dual_fa_only(k_cat), "dual-FA k_cat must have HTP_TENSOR_HOST_DUAL_FA_ONLY");
    CHECK(ggml_hexagon_tensor_is_dual_fa_only(v_cat), "dual-FA v_cat must have HTP_TENSOR_HOST_DUAL_FA_ONLY");

    ggml_hexagon_session sess;
    uint32_t flags[3] = { 0, 0, 0 };

    // Before FA_QSA_STATS collapses o_sk_fa + o_kv_fa, after_qsa_stats=false MUST decline!
    {
        htp_opnode ops[3] = {
            make_head_split_op(&sess, k_raw, cells, k_blk, k_cat),
            make_head_split_op(&sess, v_raw, cells, v_blk, v_cat),
            make_fa_op(&sess, o_sk_fa),
        };
        unsigned int n_ops = 3;
        CHECK(!htp_fusion_try_fuse_fa_qsa_gather(&sess, ops, n_ops, flags, /*after_qsa_stats=*/false),
              "must NOT prematurely fuse dual-FA k_cat/v_cat before FA_QSA_STATS!");
    }

    // After FA_QSA_STATS collapses o_sk_fa + o_kv_fa into 1 op (HTP_FA_FLAG_QSA_STATS), after_qsa_stats=true MUST fuse!
    {
        htp_opnode fa_fused = make_fa_op(&sess, o_sk_fa);
        htp_fa_kernel_params kp = *fa_fused.kparams<htp_fa_kernel_params>();
        kp.flags |= HTP_FA_FLAG_QSA_STATS;
        fa_fused.set_kparams(kp);
        fa_fused.outputs.push_back(qsa_stats);

        htp_opnode ops[3] = {
            make_head_split_op(&sess, k_raw, cells, k_blk, k_cat),
            make_head_split_op(&sess, v_raw, cells, v_blk, v_cat),
            fa_fused,
        };
        unsigned int n_ops = 3;
        CHECK(htp_fusion_try_fuse_fa_qsa_gather(&sess, ops, n_ops, flags, /*after_qsa_stats=*/true),
              "expected QSA_GATHER fusion after FA_QSA_STATS");
        CHECK(n_ops == 1u, "expected n_ops==1");
        const auto * out_kp = ops[0].kparams<htp_fa_kernel_params>();
        CHECK((out_kp->flags & (HTP_FA_FLAG_QSA_STATS | HTP_FA_FLAG_QSA_GATHER)) ==
              (HTP_FA_FLAG_QSA_STATS | HTP_FA_FLAG_QSA_GATHER),
              "both QSA_STATS and QSA_GATHER flags must be set");
        CHECK(ops[0].outputs.size() == 2u && ops[0].outputs[0] == o_sk_fa && ops[0].outputs[1] == qsa_stats,
              "outputs must preserve o_sk_fa and qsa_stats");
        if (B_tail > 0) {
            CHECK(ops[0].inputs.size() == 8u && ops[0].inputs[5] == cells &&
                  ops[0].inputs[6] == k_blk && ops[0].inputs[7] == v_blk,
                  "inputs[5..7] mismatch after QSA_STATS + QSA_GATHER");
        } else {
            CHECK(ops[0].inputs.size() == 6u && ops[0].inputs[5] == cells,
                  "inputs[5] mismatch after B_tail==0 QSA_STATS + QSA_GATHER");
        }
    }

    ggml_free(ctx);
    return 0;
}

// Mirrors ggml-backend.cpp:1628-1718 add_alloc_dep dep-node insertion into graph_copy,
// then runs real ggml_gallocr allocation on Dual-FA / Single-FA QSA graphs with transient
// k_blk / v_blk / cells / q / mask tensors and verifies FA_QSA_STATS + FA_QSA_GATHER
// never fail due to buffer reuse aliasing.
static int test_gallocr_alloc_dep_prevents_aliasing(ggml_type k_type, ggml_type v_type, bool dual_fa, int64_t N_pre) {
    std::vector<uint8_t> mem(32 * 1024 * 1024);
    ggml_init_params gp = { mem.size(), mem.data(), true };
    ggml_context * ctx  = ggml_init(gp);
    CHECK(ctx != nullptr, "ggml_init failed");

    const int64_t D = 256, H_kv = 2, G = 8, H_q = H_kv * G, B = 7, kv_alloc = 4096;
    const int64_t N_tot = N_pre + B;

    // Pre-allocated weight / KV cache tensors (external buffers, never freed by gallocr)
    ggml_backend_buffer_t ext_buf = mock_buft_alloc_buffer(&g_mock_buft_htp, 64u * 1024u * 1024u);
    uint8_t * ext_ptr = (uint8_t *) ggml_backend_buffer_get_base(ext_buf);
    auto place_ext = [&](ggml_tensor * t) {
        ggml_backend_tensor_alloc(ext_buf, t, ext_ptr);
        ext_ptr += (ggml_nbytes(t) + 127u) & ~127u;
    };

    ggml_tensor * x_in  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D * H_kv, B);
    ggml_tensor * k_raw = ggml_new_tensor_2d(ctx, k_type, D * H_kv, kv_alloc);
    ggml_tensor * v_raw = ggml_new_tensor_2d(ctx, v_type, D * H_kv, kv_alloc);
    ggml_tensor * sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H_q);
    place_ext(x_in);
    place_ext(k_raw);
    place_ext(v_raw);
    place_ext(sinks);

    // Graph-allocated transient inputs & projections (just like DFlashSpine dspine-graph.cpp)
    ggml_tensor * q_in  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, B, H_q);
    ggml_tensor * cells = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N_pre);
    ggml_tensor * mask  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, N_tot, B);
    ggml_set_input(q_in);
    ggml_set_input(cells);
    ggml_set_input(mask);

    ggml_tensor * k_blk_f32 = ggml_reshape_3d(ctx, ggml_scale(ctx, x_in, 1.0f), D, H_kv, B);
    ggml_tensor * v_blk_f32 = ggml_reshape_3d(ctx, ggml_scale(ctx, x_in, 1.0f), D, H_kv, B);
    ggml_tensor * k_blk     = ggml_cast(ctx, ggml_permute(ctx, k_blk_f32, 0, 2, 1, 3), k_type);
    ggml_tensor * v_blk     = ggml_cast(ctx, ggml_permute(ctx, v_blk_f32, 0, 2, 1, 3), v_type);

    ggml_tensor * k_pre = ggml_cast(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, ggml_get_rows(ctx, k_raw, cells), D, H_kv, N_pre), 0, 2, 1, 3), k_type);
    ggml_tensor * v_pre = ggml_cast(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, ggml_get_rows(ctx, v_raw, cells), D, H_kv, N_pre), 0, 2, 1, 3), v_type);
    ggml_tensor * k_cat = ggml_concat(ctx, k_pre, k_blk, 1);
    ggml_tensor * v_cat = ggml_concat(ctx, v_pre, v_blk, 1);

    const float kq_scale = 1.0f / std::sqrt((float) D);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 256, false);
    ggml_build_forward_expand(gf, k_blk);
    ggml_build_forward_expand(gf, v_blk);

    ggml_tensor * o_sk_fa   = nullptr;
    ggml_tensor * o_kv_fa   = nullptr;
    ggml_tensor * qsa_stats = nullptr;
    if (!dual_fa) {
        o_sk_fa = ggml_flash_attn_ext(ctx, q_in, k_cat, v_cat, mask, kq_scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_add_sinks(o_sk_fa, sinks);
        ggml_set_output(o_sk_fa);
        ggml_build_forward_expand(gf, o_sk_fa);
    } else {
        o_kv_fa = ggml_flash_attn_ext(ctx, q_in, k_cat, v_cat, mask, kq_scale, 0.0f, 0.0f);
        o_sk_fa = ggml_flash_attn_ext(ctx, q_in, k_cat, v_cat, mask, kq_scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_add_sinks(o_sk_fa, sinks);
        ggml_tensor * sq_kv      = ggml_clamp(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, o_kv_fa)), 1.0e-12f, 1.0e30f);
        ggml_tensor * sq_sk      = ggml_sum_rows(ctx, ggml_sqr(ctx, o_sk_fa));
        ggml_tensor * w_kv_t     = ggml_reshape_2d(ctx, ggml_clamp(ctx, ggml_sqrt(ctx, ggml_div(ctx, sq_sk, sq_kv)), 1.0e-6f, 1.0f - 1.0e-6f), H_q, B);
        ggml_tensor * p_sink_t   = ggml_scale_bias(ctx, w_kv_t, -1.0f, 1.0f);
        ggml_tensor * lse_kv_t   = ggml_add(ctx, ggml_sub(ctx, ggml_log(ctx, w_kv_t), ggml_log(ctx, p_sink_t)), sinks);
        ggml_tensor * tanh_lse_t = ggml_tanh(ctx, ggml_scale(ctx, lse_kv_t, 0.1f));
        qsa_stats                = ggml_concat(ctx, p_sink_t, tanh_lse_t, 0);
        // Consume both o_sk_fa and qsa_stats (same as DFlashSpine CLSM layer)
        ggml_tensor * o_out = ggml_scale(ctx, o_sk_fa, 1.0f);
        ggml_tensor * s_out = ggml_scale(ctx, qsa_stats, 1.0f);
        ggml_set_output(o_out);
        ggml_set_output(s_out);
        ggml_build_forward_expand(gf, o_out);
        ggml_build_forward_expand(gf, s_out);
    }

    // Collect alloc deps using production htp_fusion_collect_fa_qsa_gather_alloc_deps
    std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> alloc_deps;
    auto add_dep_cb = [](void * ud, ggml_tensor * tensor, ggml_tensor * until) {
        auto & deps = *static_cast<std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> *>(ud);
        auto & keep = deps[until];
        if (std::find(keep.begin(), keep.end(), tensor) == keep.end()) {
            keep.push_back(tensor);
        }
    };
    htp_fusion_collect_fa_qsa_gather_alloc_deps(gf, add_dep_cb, &alloc_deps);

    ggml_tensor * expected_until = dual_fa ? qsa_stats : o_sk_fa;
    CHECK(alloc_deps.count(expected_until) == 1u, "expected alloc_deps for until node");
    const auto & kept = alloc_deps[expected_until];
    CHECK(std::find(kept.begin(), kept.end(), k_blk) != kept.end(), "k_blk must be kept alive");
    CHECK(std::find(kept.begin(), kept.end(), v_blk) != kept.end(), "v_blk must be kept alive");
    CHECK(std::find(kept.begin(), kept.end(), cells) != kept.end(), "cells must be kept alive");
    // Pre-allocated KV cache tensors must NOT be added as transient deps
    CHECK(std::find(kept.begin(), kept.end(), k_raw) == kept.end(), "pre-allocated k_raw should not be added");
    CHECK(std::find(kept.begin(), kept.end(), v_raw) == kept.end(), "pre-allocated v_raw should not be added");

    // Build graph_copy with GGML_OP_NONE dep nodes exactly as ggml-backend.cpp:1703-1716 does
    ggml_cgraph * graph_copy = ggml_new_graph_custom(ctx, 512, false);
    for (int i = 0; i < gf->n_leafs; ++i) {
        graph_copy->leafs[graph_copy->n_leafs++] = gf->leafs[i];
    }
    int n_dep_nodes_added = 0;
    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_tensor * node = gf->nodes[i];
        graph_copy->nodes[graph_copy->n_nodes++] = node;
        auto it = alloc_deps.find(node);
        if (it != alloc_deps.end()) {
            const auto & keep = it->second;
            for (size_t k = 0; k < keep.size(); k += GGML_MAX_SRC) {
                ggml_tensor * dep = ggml_view_tensor(ctx, keep[k]);
                for (size_t s = 0; s < GGML_MAX_SRC && k + s < keep.size(); ++s) {
                    dep->src[s] = keep[k + s];
                }
                graph_copy->nodes[graph_copy->n_nodes++] = dep;
                n_dep_nodes_added++;
            }
        }
    }
    CHECK(n_dep_nodes_added >= 1, "expected at least one dep node added");

    ggml_gallocr_t galloc = ggml_gallocr_new(&g_mock_buft_htp);
    CHECK(ggml_gallocr_reserve(galloc, graph_copy), "ggml_gallocr_reserve failed");
    CHECK(ggml_gallocr_alloc_graph(galloc, graph_copy), "ggml_gallocr_alloc_graph failed");

    // Verify all outputs are disjoint from all newly wired inputs
    const ggml_tensor * check_ins[] = { q_in, k_raw, v_raw, mask, sinks, cells, k_blk, v_blk };
    for (const ggml_tensor * in : check_ins) {
        CHECK(!htp_tensors_overlap(o_sk_fa, in), "o_sk_fa overlapped an FA_QSA_GATHER input!");
        if (qsa_stats) {
            CHECK(!htp_tensors_overlap(qsa_stats, in), "qsa_stats overlapped an FA_QSA_GATHER input!");
        }
    }

    // Run production fusion on original gf (graph_copy dep nodes are never seen by backend compute)
    htp_fusion_tag_graph(gf);
    ggml_hexagon_session sess;
    uint32_t flags[3] = { 0, 0, 0 };
    if (!dual_fa) {
        htp_opnode ops[3] = {
            make_head_split_op(&sess, k_raw, cells, k_blk, k_cat),
            make_head_split_op(&sess, v_raw, cells, v_blk, v_cat),
            make_fa_op(&sess, o_sk_fa),
        };
        unsigned int n_ops = 3;
        CHECK(htp_fusion_try_fuse_fa_qsa_gather(&sess, ops, n_ops, flags, /*after_qsa_stats=*/false),
              "Single-FA QSA_GATHER fusion failed after real ggml_gallocr + alloc_dep");
    } else {
        CHECK(ggml_hexagon_tensor_is_dual_fa_only(k_cat), "Dual-FA k_cat missing DUAL_FA_ONLY tag");
        CHECK(ggml_hexagon_tensor_is_dual_fa_only(v_cat), "Dual-FA v_cat missing DUAL_FA_ONLY tag");
        htp_opnode fa_fused = make_fa_op(&sess, o_sk_fa);
        htp_fa_kernel_params kp = *fa_fused.kparams<htp_fa_kernel_params>();
        kp.flags |= HTP_FA_FLAG_QSA_STATS;
        fa_fused.set_kparams(kp);
        fa_fused.outputs.push_back(qsa_stats);

        htp_opnode ops[3] = {
            make_head_split_op(&sess, k_raw, cells, k_blk, k_cat),
            make_head_split_op(&sess, v_raw, cells, v_blk, v_cat),
            fa_fused,
        };
        unsigned int n_ops = 3;
        CHECK(htp_fusion_try_fuse_fa_qsa_gather(&sess, ops, n_ops, flags, /*after_qsa_stats=*/true),
              "Dual-FA QSA_GATHER fusion failed after real ggml_gallocr + alloc_dep");
    }

    ggml_gallocr_free(galloc);
    ggml_backend_buffer_free(ext_buf);
    ggml_free(ctx);
    return 0;
}

int main() {
    if (test_single_fa_typed(GGML_TYPE_Q8_0,  GGML_TYPE_Q8_0,  2048, 7) != 0) return 1;
    if (test_single_fa_typed(GGML_TYPE_Q8_0,  GGML_TYPE_Q8_0,  57,   7) != 0) return 1; // single-chunk 4K bucket
    if (test_single_fa_typed(GGML_TYPE_Q8_0,  GGML_TYPE_Q8_0,  505,  7) != 0) return 1; // 2-chunk pipeline upgrade
    if (test_single_fa_typed(GGML_TYPE_Q8_0,  GGML_TYPE_Q8_0,  256,  0) != 0) return 1; // no tail
    if (test_single_fa_typed(GGML_TYPE_F16,   GGML_TYPE_F16,   512,  7) != 0) return 1; // F16 raw head-split
    if (test_single_fa_typed(GGML_TYPE_Q4_0,  GGML_TYPE_Q4_0,  2048, 7) != 0) return 1; // Q4_0 native
    if (test_single_fa_typed(GGML_TYPE_TQ4_0, GGML_TYPE_TQ4_0, 2048, 7) != 0) return 1; // TQ4_0 native
    if (test_single_fa_typed(GGML_TYPE_TQ3_0, GGML_TYPE_TQ3_0, 2048, 7) != 0) return 1; // TQ3_0 native
    if (test_single_fa_typed(GGML_TYPE_Q8_0,  GGML_TYPE_Q4_0,  2048, 7) != 0) return 1; // asymmetric Q8_0/Q4_0
    if (test_single_fa_typed(GGML_TYPE_Q8_0,  GGML_TYPE_TQ4_0, 505,  7) != 0) return 1; // asymmetric Q8_0/TQ4_0
    if (test_single_fa_typed(GGML_TYPE_TQ4_0, GGML_TYPE_TQ3_0, 2048, 7) != 0) return 1; // asymmetric TQ4_0/TQ3_0
    if (test_single_fa_typed(GGML_TYPE_Q8_0,  GGML_TYPE_F16,   512,  7) != 0) return 1; // asymmetric Q8_0/F16
    if (test_single_fa_typed(GGML_TYPE_F16,   GGML_TYPE_Q8_0,  512,  7) != 0) return 1; // asymmetric F16/Q8_0
    if (test_dual_fa_qsa_stats_guard_and_fuse(GGML_TYPE_Q8_0,  GGML_TYPE_Q8_0,  7, false) != 0) return 1; // Dual-FA with CONCAT tail
    if (test_dual_fa_qsa_stats_guard_and_fuse(GGML_TYPE_Q4_0,  GGML_TYPE_Q4_0,  7, false) != 0) return 1; // Dual-FA Q4_0/Q4_0
    if (test_dual_fa_qsa_stats_guard_and_fuse(GGML_TYPE_TQ4_0, GGML_TYPE_TQ3_0, 7, false) != 0) return 1; // Dual-FA asymmetric TQ4_0/TQ3_0
    if (test_dual_fa_qsa_stats_guard_and_fuse(GGML_TYPE_Q8_0,  GGML_TYPE_F16,   7, false) != 0) return 1; // Dual-FA asymmetric Q8_0/F16
    if (test_dual_fa_qsa_stats_guard_and_fuse(GGML_TYPE_Q8_0,  GGML_TYPE_Q8_0,  0, false) != 0) return 1; // Dual-FA with B_tail==0 ggml_cast
    if (test_dual_fa_qsa_stats_guard_and_fuse(GGML_TYPE_Q8_0,  GGML_TYPE_Q8_0,  0, true)  != 0) return 1; // Dual-FA negative: external ggml_cpy view
    if (test_gallocr_alloc_dep_prevents_aliasing(GGML_TYPE_Q8_0,  GGML_TYPE_Q8_0,  true,  2048) != 0) return 1;
    if (test_gallocr_alloc_dep_prevents_aliasing(GGML_TYPE_Q4_0,  GGML_TYPE_Q4_0,  true,  2048) != 0) return 1;
    if (test_gallocr_alloc_dep_prevents_aliasing(GGML_TYPE_TQ4_0, GGML_TYPE_TQ3_0, true,  57)   != 0) return 1;
    if (test_gallocr_alloc_dep_prevents_aliasing(GGML_TYPE_Q8_0,  GGML_TYPE_F16,   true,  512)  != 0) return 1;
    if (test_gallocr_alloc_dep_prevents_aliasing(GGML_TYPE_TQ4_0, GGML_TYPE_TQ4_0, false, 2048) != 0) return 1;
    std::printf("PASS: test-fa-qsa-gather-fusion (all positive, negative, asymmetric & gallocr alloc_dep guards)\n");
    return 0;
}
