// Host-only contract & fusion test for Qwen4 QSA / MLA sparse attention mask fusion:
//   FILL(0.0f) + FILL(-INFINITY) + SET_ROWS + ADD -> HTP_OP_TOP_K_MASK (HTP_FUSE_TOP_K_MASK)
// Links real htp-fusion.cpp, htp-kparams.cpp, htp-opnode.cpp, ggml.c, ggml-quants.c.
// No Hexagon SDK, DSP, or device is touched.
// Run via: ggml/src/ggml-hexagon/tests/run-top-k-mask-fusion-test.sh

#include "ggml.h"
#include "ggml-impl.h"
#include "htp-common.h"
#include "htp-fusion.h"
#include "htp-kparams.h"
#include "htp/top-k-mask-ops.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// ---------------------------------------------------------------------------
// Minimal global options + session stubs required by htp-fusion / htp-kparams
// ---------------------------------------------------------------------------
int    opt_arch                       = 81;
size_t opt_ndev                       = 1;
size_t opt_nhvx                       = 8;
int    opt_nhmx                       = 1;
size_t opt_vmem                       = 0;
int    opt_etm                        = 0;
int    opt_verbose                    = 0;
int    opt_profile                    = 0;
bool   opt_hostbuf                    = false;
bool   opt_dma64                      = false;
int    opt_power_mode                 = 0;
size_t opt_mbuf_dyn                   = 0;
size_t opt_mbuf_static                = 0;
size_t opt_mbuf_total                 = 0;
int    opt_mm_select                  = 3;
bool   opt_moe_hmx_pipeline           = false;
bool   opt_moe_hmx_serial             = false;
int    opt_mm_moe_hvx_first_max_nrows = 0;
int    opt_mm_dense_hvx_max_rows      = -1;
int    opt_fa_select                  = 0;
int    opt_fa_split                   = 0;
int    opt_li_select                  = 0;
int    opt_gdn_select                 = 0;
int    opt_ar_select                  = 0;
int    opt_ar_scatter                 = 0;
int    opt_opbatch                    = 1024;
int    opt_opqueue                    = 16;
int    opt_optrace                    = 0;
int    opt_oppoll                     = 0;
uint64_t opt_opfusion                   = 1;
int    opt_rt_repack                  = 0;
int    opt_fuse_wnorm                 = 1;

struct ggml_hexagon_session {
    const char * name       = "HTP0-mock";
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

bool ggml_hexagon_tensor_extra_is_owned(const ggml_tensor *) { return false; }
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

struct qsa_mask_case {
    const char * name;
    ggml_type    mask_type;
    int64_t      n_kv;
    int64_t      n_top;
    int64_t      n_batch;
    int64_t      n_stream;
    size_t       vtcm_size;
    bool         ninf_first;
    bool         swap_add;
    float        fill_zero_val;
    float        fill_ninf_val;
    bool         mark_view1_output;
    bool         mark_view3_output;
    bool         mark_sr_output;
    bool         extra_use_view3;
    bool         tag_q4_nf;
    uint32_t     force_flag;
    uint64_t     opfusion_mask;
    bool         expect_fuse;
    uint8_t      expect_kernel;
};

static void run_case(const qsa_mask_case & c) {
    ggml_hexagon_session sess;
    sess.vtcm_size = c.vtcm_size;
    sess.n_hvx     = 4;
    opt_opfusion   = c.opfusion_mask;

    // Allocate a ggml context with backing storage for non-overlapping tensor data pointers
    const size_t ctx_mem = 64u * 1024u * 1024u;
    std::vector<uint8_t> ctx_buf(ctx_mem);
    ggml_init_params params = { ctx_mem, ctx_buf.data(), false };
    ggml_context * ctx = ggml_init(params);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 128, false);

    // Match qwen4exp.cpp::build_attn_qsa() lines 972-999 exactly
    ggml_tensor * kq_mask = ggml_new_tensor_4d(ctx, c.mask_type, c.n_kv, c.n_batch, 1, c.n_stream);
    ggml_tensor * top_k   = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, c.n_top, c.n_batch, 1, c.n_stream);
    ggml_set_input(kq_mask);
    ggml_set_input(top_k);

    ggml_tensor * kq_mask_all = ggml_fill(ctx, kq_mask, c.fill_ninf_val);
    ggml_tensor * view1 = ggml_view_4d(ctx, kq_mask_all,
            1, kq_mask_all->ne[0], kq_mask_all->ne[1], kq_mask_all->ne[3],
            kq_mask_all->nb[0], kq_mask_all->nb[1], kq_mask_all->nb[2], 0);
    if (c.mark_view1_output) ggml_set_output(view1);

    ggml_tensor * top_k_3d = ggml_view_4d(ctx, top_k,
            top_k->ne[0], top_k->ne[1], top_k->ne[3], 1,
            top_k->nb[1], top_k->nb[2], top_k->ne[3] * top_k->nb[3], 0);

    ggml_tensor * zeros_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, top_k_3d->ne[0], top_k_3d->ne[1], top_k_3d->ne[2]);
    ggml_tensor * zeros    = ggml_fill(ctx, zeros_in, c.fill_zero_val);

    ggml_tensor * kq_mask_top_k = ggml_set_rows(ctx, view1, zeros, top_k_3d);
    if (c.mark_sr_output) ggml_set_output(kq_mask_top_k);
    if (c.tag_q4_nf) ggml_set_name(kq_mask_top_k, "set_rows/q4_nf");

    ggml_tensor * view3 = ggml_view_4d(ctx, kq_mask_top_k,
            kq_mask_top_k->ne[1], kq_mask_top_k->ne[2], 1, kq_mask_top_k->ne[3],
            kq_mask_top_k->nb[2], kq_mask_top_k->nb[3], kq_mask_top_k->nb[3], 0);
    if (c.mark_view3_output) ggml_set_output(view3);

    ggml_tensor * out = c.swap_add
            ? ggml_add(ctx, kq_mask, view3)
            : ggml_add(ctx, view3, kq_mask);

    if (c.ninf_first) {
        ggml_build_forward_expand(gf, kq_mask_all);
    }
    ggml_build_forward_expand(gf, out);
    if (c.extra_use_view3) {
        ggml_tensor * leak = ggml_scale(ctx, view3, 1.0f);
        ggml_build_forward_expand(gf, leak);
    }

    htp_fusion_tag_graph(gf);

    // Enqueue compute ops into a simulated opbatch just like ggml-hexagon.cpp
    std::vector<htp_opnode> batch;
    std::vector<uint32_t>   flags;
    bool fused_fired = false;

    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_tensor * node = gf->nodes[i];
        if (ggml_op_is_empty(node->op) || ggml_is_empty(node)) {
            continue;
        }
        htp_op_code opc = htp_op_remap(node);
        if (opc == HTP_OP_INVALID) {
            continue;
        }
        htp_opnode op(opc, node);
        if (!htp_kparams_solve(&sess, op)) {
            // Note: on a tiny VTCM we still want kparams solve of unfused ops to succeed
            continue;
        }
        batch.push_back(op);
        flags.push_back(c.force_flag);
        if (opt_opfusion && op.opcode == HTP_OP_ADD && batch.size() >= 4) {
            unsigned int sub_n = 4;
            const unsigned int start = (unsigned int) batch.size() - 4u;
            if (htp_fusion_try_fuse_top_k_mask(&sess, &batch[start], sub_n, &flags[start])) {
                batch.resize(start + sub_n);
                flags.resize(start + sub_n);
                fused_fired = true;
            }
        }
    }

    check(fused_fired == c.expect_fuse, c.name);
    if (c.expect_fuse && fused_fired) {
        check(batch.size() == 1, "fused batch collapses 4 ops -> 1 op");
        const auto & fop = batch[0];
        check(fop.opcode == HTP_OP_TOP_K_MASK, "fused opcode is HTP_OP_TOP_K_MASK");
        check(fop.name() == "TOP_K_MASK", "fused opnode name is TOP_K_MASK");
        check(fop.inputs.size() == 2 && fop.inputs[0] == kq_mask, "fused src0 is kq_mask");
        check(fop.inputs[1] && fop.inputs[1]->data == top_k->data, "fused src1 points to top_k data");
        check(fop.outputs.size() == 1 && fop.outputs[0] == out, "fused dst is add output");
        const auto * kp = fop.kparams<htp_top_k_mask_kernel_params>();
        check(kp->kernel_type == c.expect_kernel, "kernel_type matches expected ROWS/PICKS");
        check(kp->n_kv == (uint32_t) c.n_kv && kp->n_top == (uint32_t) c.n_top, "kparams n_kv & n_top match");
        check(kp->vtcm_size <= sess.vtcm_size, "kparams vtcm_size fits session VTCM");
        const bool want_f16 = (c.mask_type == GGML_TYPE_F16);
        check(((kp->flags & HTP_TOP_K_MASK_F16) != 0) == want_f16, "kparams F16 flag matches mask_type");
        check((kp->flags & (HTP_TOP_K_MASK_HAS_SCORE | HTP_TOP_K_MASK_HAS_BLOCKS | HTP_TOP_K_MASK_HAS_EXTRA)) == 0,
              "kparams optional flags are clear");
    }

    ggml_free(ctx);
}

int main() {
    std::printf("=== HTP_OP_TOP_K_MASK Fusion Contract Tests ===\n");

    // 1. Qwen4 pp3072 Chunk 2 prefill (F16, n_kv=3072, n_top=2051, u256)
    run_case({ "qwen4_prefill_f16_3k_u256", GGML_TYPE_F16, 3072, 2051, 256, 1, 8u << 20,
               false, false, 0.0f, -INFINITY, false, false, false, false, false, 0, 1,
               true, HTP_TOP_K_MASK_KERNEL_ROWS });

    // 2. Qwen4 prefill F32 (non-FA path)
    run_case({ "qwen4_prefill_f32_3k_u64", GGML_TYPE_F32, 3072, 2051, 64, 1, 8u << 20,
               false, false, 0.0f, -INFINITY, false, false, false, false, false, 0, 1,
               true, HTP_TOP_K_MASK_KERNEL_ROWS });

    // 3. Qwen4 32K long-context prefill on 2 MiB VTCM (auto-tiling)
    run_case({ "qwen4_prefill_f16_32k_2m_vtcm", GGML_TYPE_F16, 32768, 2051, 64, 1, 2u << 20,
               false, false, 0.0f, -INFINITY, false, false, false, false, false, 0, 1,
               true, HTP_TOP_K_MASK_KERNEL_ROWS });

    // 4. Qwen4 decode (n_batch=1 -> PICKS kernel) F16 & F32
    run_case({ "qwen4_decode_f16_4k_picks", GGML_TYPE_F16, 4096, 2051, 1, 1, 8u << 20,
               false, false, 0.0f, -INFINITY, false, false, false, false, false, 0, 1,
               true, HTP_TOP_K_MASK_KERNEL_PICKS });
    run_case({ "qwen4_decode_f32_4k_picks", GGML_TYPE_F32, 4096, 2051, 1, 1, 8u << 20,
               false, false, 0.0f, -INFINITY, false, false, false, false, false, 0, 1,
               true, HTP_TOP_K_MASK_KERNEL_PICKS });

    // 5. Multi-stream (n_stream=2, n_batch=4) -> row-flat 4D top_k_view
    run_case({ "qwen4_multistream_f16_s2", GGML_TYPE_F16, 3072, 2051, 4, 2, 8u << 20,
               false, false, 0.0f, -INFINITY, false, false, false, false, false, 0, 1,
               true, HTP_TOP_K_MASK_KERNEL_ROWS });

    // 6. Alternate FILL order ([FILL(-inf), FILL(0)]) & commutative ADD(kq_mask, view3)
    run_case({ "qwen4_alt_fill_order_and_swap_add", GGML_TYPE_F16, 3072, 2051, 16, 1, 8u << 20,
               true, true, 0.0f, -INFINITY, false, false, false, false, false, 0, 1,
               true, HTP_TOP_K_MASK_KERNEL_ROWS });

    // 7. Explicit bitmask opt_opfusion = HTP_FUSE_TOP_K_MASK enables fusion
    run_case({ "flag_bitmask_enabled", GGML_TYPE_F16, 3072, 2051, 8, 1, 8u << 20,
               false, false, 0.0f, -INFINITY, false, false, false, false, false, 0, HTP_FUSE_TOP_K_MASK,
               true, HTP_TOP_K_MASK_KERNEL_ROWS });

    // 8. Negative cases: must NOT fuse
    run_case({ "neg_fusion_disabled", GGML_TYPE_F16, 3072, 2051, 8, 1, 8u << 20,
               false, false, 0.0f, -INFINITY, false, false, false, false, false, 0, 0,
               false, 0 });
    run_case({ "neg_wrong_bitmask", GGML_TYPE_F16, 3072, 2051, 8, 1, 8u << 20,
               false, false, 0.0f, -INFINITY, false, false, false, false, false, 0, HTP_FUSE_DFLASH2_CONV,
               false, 0 });
    run_case({ "neg_nonzero_fill", GGML_TYPE_F16, 3072, 2051, 8, 1, 8u << 20,
               false, false, 1.0f, -INFINITY, false, false, false, false, false, 0, 1,
               false, 0 });
    run_case({ "neg_pos_inf_fill", GGML_TYPE_F16, 3072, 2051, 8, 1, 8u << 20,
               false, false, 0.0f, INFINITY, false, false, false, false, false, 0, 1,
               false, 0 });
    run_case({ "neg_view1_output", GGML_TYPE_F16, 3072, 2051, 8, 1, 8u << 20,
               false, false, 0.0f, -INFINITY, true, false, false, false, false, 0, 1,
               false, 0 });
    run_case({ "neg_view3_output", GGML_TYPE_F16, 3072, 2051, 8, 1, 8u << 20,
               false, false, 0.0f, -INFINITY, false, true, false, false, false, 0, 1,
               false, 0 });
    run_case({ "neg_set_rows_output", GGML_TYPE_F16, 3072, 2051, 8, 1, 8u << 20,
               false, false, 0.0f, -INFINITY, false, false, true, false, false, 0, 1,
               false, 0 });
    run_case({ "neg_view3_multi_use", GGML_TYPE_F16, 3072, 2051, 8, 1, 8u << 20,
               false, false, 0.0f, -INFINITY, false, false, false, true, false, 0, 1,
               false, 0 });
    run_case({ "neg_q4_nf_tag", GGML_TYPE_F16, 3072, 2051, 8, 1, 8u << 20,
               false, false, 0.0f, -INFINITY, false, false, false, false, true, 0, 1,
               false, 0 });
    run_case({ "neg_op_flags_nonzero", GGML_TYPE_F16, 3072, 2051, 8, 1, 8u << 20,
               false, false, 0.0f, -INFINITY, false, false, false, false, false, 1u, 1,
               false, 0 });

    // 9. Dead REPEAT absorption + 1-row resident zero_mask_row at 1M on 12 MiB VTCM (v85)
    {
        ggml_init_params gp = { 4u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        const int64_t n_kv = 1048576;
        const int64_t n_top = 2051;
        const int64_t n_batch = 32;

        ggml_tensor * zero_row = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, 1, 1, 1);
        ggml_tensor * zero_f32 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, 1, 1);
        ggml_tensor * top_k_3d = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, n_top, n_batch, 1, 1);

        ggml_tensor * tmpl_s     = ggml_repeat_4d(ctx, zero_row, n_kv, n_batch, 1, 1);
        ggml_tensor * zeros_base = ggml_repeat_4d(ctx, zero_f32, 1, n_top, n_batch, 1);
        ggml_tensor * ninf_t     = ggml_fill(ctx, tmpl_s, -INFINITY);
        ggml_tensor * view1      = ggml_view_4d(ctx, ninf_t, 1, n_kv, n_batch, 1,
                                                ninf_t->nb[0], ninf_t->nb[1], ninf_t->nb[2], 0);
        ggml_tensor * zeros_t    = ggml_fill(ctx, zeros_base, 0.0f);
        ggml_tensor * sr_t       = ggml_set_rows(ctx, view1, zeros_t, top_k_3d);
        ggml_tensor * view3      = ggml_view_4d(ctx, sr_t, n_kv, n_batch, 1, 1,
                                                sr_t->nb[2], sr_t->nb[3], sr_t->nb[3], 0);
        ggml_tensor * add_t      = ggml_add_inplace(ctx, view3, zero_row);

        // Give distinct mock buffers so overlap checks behave realistically
        zero_row->data   = (void *) (uintptr_t) 0x10000000ULL;
        zero_f32->data   = (void *) (uintptr_t) 0x20000000ULL;
        top_k_3d->data   = (void *) (uintptr_t) 0x30000000ULL;
        tmpl_s->data     = (void *) (uintptr_t) 0x40000000ULL;
        zeros_base->data = (void *) (uintptr_t) 0x50000000ULL;
        ninf_t->data     = (void *) (uintptr_t) 0x60000000ULL;
        view1->data      = ninf_t->data;
        zeros_t->data    = (void *) (uintptr_t) 0x70000000ULL;
        sr_t->data       = ninf_t->data;
        view3->data      = ninf_t->data;
        add_t->data      = ninf_t->data;

        ggml_hexagon_tensor_set_flags(tmpl_s,     HTP_TENSOR_FUSEABLE);
        ggml_hexagon_tensor_set_flags(zeros_base, HTP_TENSOR_FUSEABLE);
        ggml_hexagon_tensor_set_flags(ninf_t,     HTP_TENSOR_FUSEABLE);
        ggml_hexagon_tensor_set_flags(zeros_t,    HTP_TENSOR_FUSEABLE);
        ggml_hexagon_tensor_set_flags(sr_t,       HTP_TENSOR_FUSEABLE);

        htp_opnode ops[6];
        ops[0].opcode = HTP_OP_REPEAT; ops[0].node = tmpl_s;     ops[0].inputs = { zero_row }; ops[0].outputs = { tmpl_s };
        ops[1].opcode = HTP_OP_REPEAT; ops[1].node = zeros_base; ops[1].inputs = { zero_f32 }; ops[1].outputs = { zeros_base };
        ops[2].opcode = HTP_OP_FILL;   ops[2].node = ninf_t;     ops[2].inputs = { tmpl_s };   ops[2].outputs = { ninf_t };
        float f_ninf = -INFINITY; std::memcpy(&ops[2].params[0], &f_ninf, sizeof(float));
        ops[3].opcode = HTP_OP_FILL;   ops[3].node = zeros_t;    ops[3].inputs = { zeros_base }; ops[3].outputs = { zeros_t };
        float f_zero = 0.0f; std::memcpy(&ops[3].params[0], &f_zero, sizeof(float));
        ops[4].opcode = HTP_OP_SET_ROWS; ops[4].node = sr_t;     ops[4].inputs = { zeros_t, top_k_3d, view1 }; ops[4].outputs = { sr_t };
        ops[5].opcode = HTP_OP_ADD;    ops[5].node = add_t;      ops[5].inputs = { view3, zero_row }; ops[5].outputs = { add_t };
        ops[5].params[15] = HTP_BINARY_VARIANT_NONE;

        uint32_t op_flags[6] = { 0, 0, 0, 0, 0, 0 };
        unsigned int n_ops = 6;
        ggml_hexagon_session sess;
        sess.vtcm_size = 12u * 1024u * 1024u; // 12 MiB v85 VTCM
        sess.n_hvx     = 8;
        opt_opfusion   = 1;

        const bool fused = htp_fusion_try_fuse_top_k_mask(&sess, ops, n_ops, op_flags);
        check(fused && n_ops == 1 && ops[0].opcode == HTP_OP_TOP_K_MASK && ops[0].fused.size() == 5,
              "dead_repeat_absorb_1m_12m_vtcm: 6 ops -> 1 HTP_OP_TOP_K_MASK (resident 1M mask)");
        if (fused) {
            const auto * kp = ops[0].kparams<htp_top_k_mask_kernel_params>();
            check((kp->flags & HTP_TOP_K_MASK_MASK_RESIDENT) != 0 && kp->n_kv == (uint32_t) n_kv,
                  "dead_repeat_absorb_1m_12m_vtcm: mask_resident=1 & n_kv=1M");
        }
        ggml_free(ctx);
    }

    // 10. Qwen4 QSA block_topk 10-op fusion (5-op run_block_topk + REPEAT + 4-op TOP_K_MASK -> 1 BLOCK_PICK)
    {
        struct bp_fusion_case {
            const char *    name;
            ggml_type       mask_type;
            int64_t         n_kv;
            int64_t         r;
            int64_t         width;
            int64_t         n_batch;
            size_t          vtcm_size;
            bool            name_pick_idx;
            ggml_sort_order sort_order;
            bool            mark_topk_output;
            bool            extra_use_topk;
            uint32_t        mdev_count;
            bool            expect_block_pick;
            bool            expect_emit_topk;
            uint8_t         expect_kernel;
        };

        const bp_fusion_case bp_cases[] = {
            { "bp_decode_m1_4k_f16_picks",     GGML_TYPE_F16, 4096,  4, 2051, 1,   8u << 20, true,  GGML_SORT_ORDER_DESC, false, false, 1, true,  false, HTP_TOP_K_MASK_KERNEL_PICKS },
            { "bp_decode_m1_16k_f16_picks",    GGML_TYPE_F16, 16384, 4, 2051, 1,   8u << 20, true,  GGML_SORT_ORDER_DESC, false, false, 1, true,  false, HTP_TOP_K_MASK_KERNEL_PICKS },
            { "bp_spec_m6_4k_f16_rows",        GGML_TYPE_F16, 4096,  4, 2051, 6,   4u << 20, true,  GGML_SORT_ORDER_DESC, false, false, 1, true,  false, HTP_TOP_K_MASK_KERNEL_ROWS  },
            { "bp_spec_m6_16k_f16_rows",       GGML_TYPE_F16, 16384, 4, 2051, 6,   4u << 20, true,  GGML_SORT_ORDER_DESC, false, false, 1, true,  false, HTP_TOP_K_MASK_KERNEL_ROWS  },
            { "bp_prefill_m64_4k_f16_rows",    GGML_TYPE_F16, 4096,  4, 2051, 64,  8u << 20, true,  GGML_SORT_ORDER_DESC, false, false, 1, true,  false, HTP_TOP_K_MASK_KERNEL_ROWS  },
            { "bp_prefill_m1024_32k_f16_rows", GGML_TYPE_F16, 32768, 4, 2051, 1024, 8u << 20, true, GGML_SORT_ORDER_DESC, false, false, 1, true,  false, HTP_TOP_K_MASK_KERNEL_ROWS  },
            { "bp_emit_topk_m1_4k_picks",      GGML_TYPE_F16, 4096,  4, 2051, 1,   8u << 20, true,  GGML_SORT_ORDER_DESC, true,  false, 1, true,  true,  HTP_TOP_K_MASK_KERNEL_PICKS },
            { "bp_emit_topk_m6_16k_rows",      GGML_TYPE_F16, 16384, 4, 2051, 6,   4u << 20, true,  GGML_SORT_ORDER_DESC, true,  false, 1, true,  true,  HTP_TOP_K_MASK_KERNEL_ROWS  },
            { "bp_neg_emit_topk_mdev2",        GGML_TYPE_F16, 4096,  4, 2051, 6,   8u << 20, true,  GGML_SORT_ORDER_DESC, true,  false, 2, false, false, HTP_TOP_K_MASK_KERNEL_ROWS  },
            { "bp_neg_topk_multi_use",         GGML_TYPE_F16, 4096,  4, 2051, 1,   8u << 20, true,  GGML_SORT_ORDER_DESC, false, true,  1, false, false, HTP_TOP_K_MASK_KERNEL_PICKS },
            { "bp_neg_unnamed_pick_idx",       GGML_TYPE_F16, 4096,  4, 2051, 6,   8u << 20, false, GGML_SORT_ORDER_DESC, false, false, 1, false, false, HTP_TOP_K_MASK_KERNEL_ROWS  },
            { "bp_neg_asc_argsort",            GGML_TYPE_F16, 4096,  4, 2051, 6,   8u << 20, true,  GGML_SORT_ORDER_ASC,  false, false, 1, false, false, HTP_TOP_K_MASK_KERNEL_ROWS  },
            { "bp_neg_tiny_vtcm_fallback",     GGML_TYPE_F16, 16384, 4, 2051, 6,   96u << 10, true, GGML_SORT_ORDER_DESC, false, false, 1, false, false, HTP_TOP_K_MASK_KERNEL_ROWS  },
        };

        for (const auto & bc : bp_cases) {
            ggml_hexagon_session sess;
            sess.vtcm_size  = bc.vtcm_size;
            sess.n_hvx      = 4;
            sess.mdev_count = bc.mdev_count;
            opt_opfusion    = 1;

            const size_t ctx_mem = (bc.n_batch >= 1024) ? (320u * 1024u * 1024u) : (64u * 1024u * 1024u);
            std::vector<uint8_t> ctx_buf(ctx_mem);
            ggml_init_params gp = { ctx_mem, ctx_buf.data(), false };
            ggml_context * ctx = ggml_init(gp);
            ggml_cgraph * gf = ggml_new_graph_custom(ctx, 256, false);

            const int64_t n_blocks = (bc.n_kv + bc.r - 1) / bc.r;
            const int64_t k_blk    = (bc.width + bc.r - 1) / bc.r + 1;

            ggml_tensor * sc_in     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_blocks, bc.n_batch, 1);
            ggml_tensor * blk_cells = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, bc.r * n_blocks, 1);
            ggml_tensor * pick_idx  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, bc.width, bc.n_batch);
            ggml_tensor * zero_f32  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, 1, 1);
            ggml_tensor * kq_mask   = ggml_new_tensor_4d(ctx, bc.mask_type, bc.n_kv, bc.n_batch, 1, 1);
            if (bc.name_pick_idx) {
                ggml_set_name(pick_idx, "qsa_block_pick_idx");
            }
            ggml_set_input(sc_in);
            ggml_set_input(blk_cells);
            ggml_set_input(pick_idx);
            ggml_set_input(zero_f32);
            ggml_set_input(kq_mask);

            // Mirror qwen4exp.cpp run_block_topk + build_attn_qsa (!compact_mask)
            ggml_tensor * top_blk        = ggml_top_k(ctx, sc_in, (int) k_blk);
            ggml_tensor * sc_3d          = ggml_reshape_3d(ctx, sc_in, 1, n_blocks, bc.n_batch);
            ggml_tensor * top_blk_2d     = ggml_reshape_2d(ctx, top_blk, k_blk, bc.n_batch);
            ggml_tensor * top_scores     = ggml_get_rows(ctx, sc_3d, top_blk_2d);
            top_scores                   = ggml_reshape_2d(ctx, top_scores, k_blk, bc.n_batch);
            ggml_tensor * order          = ggml_argsort(ctx, top_scores, bc.sort_order);
            ggml_tensor * top_blk_3d     = ggml_reshape_3d(ctx, top_blk, 1, k_blk, bc.n_batch);
            ggml_tensor * top_blk_sorted = ggml_get_rows(ctx, top_blk_3d, order);
            top_blk_sorted               = ggml_reshape_1d(ctx, top_blk_sorted, k_blk * bc.n_batch);
            ggml_tensor * blk_cells_2d   = ggml_reshape_2d(ctx, blk_cells, bc.r, n_blocks);
            ggml_tensor * cand_cells     = ggml_get_rows(ctx, blk_cells_2d, top_blk_sorted);
            cand_cells                   = ggml_reshape_3d(ctx, cand_cells, 1, k_blk * bc.r, bc.n_batch);
            ggml_tensor * tk             = ggml_get_rows(ctx, cand_cells, pick_idx);
            ggml_tensor * top_k          = ggml_reshape_4d(ctx, ggml_reshape_3d(ctx, tk, bc.width, bc.n_batch, 1),
                                                           bc.width, bc.n_batch, 1, 1);
            if (bc.mark_topk_output) {
                ggml_set_output(top_k);
            }
            ggml_build_forward_expand(gf, top_k);

            ggml_tensor * kq_mask_all   = ggml_fill(ctx, kq_mask, -INFINITY);
            kq_mask_all                 = ggml_view_4d(ctx, kq_mask_all, 1, kq_mask_all->ne[0], kq_mask_all->ne[1], 1,
                                                       kq_mask_all->nb[0], kq_mask_all->nb[1], kq_mask_all->nb[2], 0);
            ggml_tensor * top_k_3d      = ggml_view_4d(ctx, top_k, top_k->ne[0], top_k->ne[1], 1, 1,
                                                       top_k->nb[1], top_k->nb[2], top_k->nb[3], 0);
            ggml_tensor * zeros_base    = ggml_repeat_4d(ctx, zero_f32, 1, top_k_3d->ne[0], top_k_3d->ne[1], 1);
            ggml_build_forward_expand(gf, zeros_base);
            ggml_tensor * zeros         = ggml_fill(ctx, zeros_base, 0.0f);
            ggml_tensor * kq_mask_top_k = ggml_set_rows(ctx, kq_mask_all, zeros, top_k_3d);
            kq_mask_top_k               = ggml_view_4d(ctx, kq_mask_top_k, kq_mask_top_k->ne[1], kq_mask_top_k->ne[2], 1, 1,
                                                       kq_mask_top_k->nb[2], kq_mask_top_k->nb[3], kq_mask_top_k->nb[3], 0);
            ggml_tensor * out           = ggml_add_inplace(ctx, kq_mask_top_k, kq_mask);
            ggml_build_forward_expand(gf, out);
            if (bc.extra_use_topk) {
                ggml_tensor * extra_tk = ggml_cpy(ctx, top_k, ggml_new_tensor_4d(ctx, GGML_TYPE_I32, bc.width, bc.n_batch, 1, 1));
                ggml_build_forward_expand(gf, extra_tk);
            }

            htp_fusion_tag_graph(gf);

            std::vector<htp_opnode> batch;
            std::vector<uint32_t>   flags;
            bool fused_fired = false;
            for (int i = 0; i < gf->n_nodes; ++i) {
                ggml_tensor * node = gf->nodes[i];
                if (ggml_op_is_empty(node->op) || ggml_is_empty(node)) continue;
                htp_op_code opc = htp_op_remap(node);
                if (opc == HTP_OP_INVALID) continue;
                htp_opnode op(opc, node);
                htp_kparams_solve(&sess, op);
                batch.push_back(op);
                flags.push_back(0u);
                if (op.opcode == HTP_OP_ADD && batch.size() >= 4) {
                    const unsigned int start = batch.size() > 12u ? (unsigned int) (batch.size() - 12u) : 0u;
                    unsigned int sub_n = (unsigned int) (batch.size() - start);
                    if (htp_fusion_try_fuse_top_k_mask(&sess, &batch[start], sub_n, &flags[start])) {
                        batch.resize(start + sub_n);
                        flags.resize(start + sub_n);
                        fused_fired = true;
                    }
                }
            }

            check(fused_fired, bc.name);
            if (fused_fired) {
                const auto & fop = bc.extra_use_topk ? batch[batch.size() - 2] : batch.back();
                const auto * kp  = fop.kparams<htp_top_k_mask_kernel_params>();
                const bool got_bp   = (kp->flags & HTP_TOP_K_MASK_BLOCK_PICK) != 0;
                const bool got_emit = (kp->flags & HTP_TOP_K_MASK_EMIT_TOPK) != 0;
                check(got_bp == bc.expect_block_pick, "block_pick flag matches expectation");
                check(got_emit == bc.expect_emit_topk, "emit_topk flag matches expectation");
                if (bc.expect_block_pick) {
                    // Entire 11-op subgraph (TOP_K + 5 block_topk + REPEAT + 4 TOP_K_MASK) -> 2 ops (TOP_K + TOP_K_MASK)!
                    check(batch.size() == 2 && batch[0].opcode == HTP_OP_TOP_K && batch[1].opcode == HTP_OP_TOP_K_MASK,
                          "11 ops collapse to 2 ops (TOP_K + fused BLOCK_PICK TOP_K_MASK)");
                    check(fop.inputs.size() == 5 && fop.params[0] == 1 && fop.fused.size() == 9,
                          "fused BLOCK_PICK has 5 inputs, params[0]=1, 9 fused nodes (10->1)");
                    check(fop.outputs.size() == (bc.expect_emit_topk ? 2u : 1u) &&
                          (!bc.expect_emit_topk || fop.outputs[1] == tk),
                          "fused BLOCK_PICK outputs match EMIT_TOPK expectation");
                    check(kp->kernel_type == bc.expect_kernel && kp->n_top == (uint32_t) k_blk &&
                          kp->n_extra == (uint32_t) bc.width && kp->n_blk == (uint16_t) bc.r,
                          "BLOCK_PICK kparams fields match");
                    // Verify htp_kparams_solve(sess, node) re-solve preserves BLOCK_PICK + EMIT_TOPK
                    htp_opnode copy = fop;
                    std::memset(copy.kernel_params, 0, sizeof(copy.kernel_params));
                    const bool resolved = htp_kparams_solve(&sess, copy);
                    const auto * kp2 = copy.kparams<htp_top_k_mask_kernel_params>();
                    check(resolved && (kp2->flags & HTP_TOP_K_MASK_BLOCK_PICK) != 0 &&
                          ((kp2->flags & HTP_TOP_K_MASK_EMIT_TOPK) != 0) == bc.expect_emit_topk &&
                          kp2->n_top == kp->n_top && kp2->vtcm_size == kp->vtcm_size,
                          "htp_kparams_solve re-solve preserves BLOCK_PICK + EMIT_TOPK");
                } else {
                    // Must fall back cleanly to plain 4-op (+ REPEAT) TOP_K_MASK without BLOCK_PICK
                    check(fop.inputs.size() == 2 && fop.params[0] == 0 && fop.outputs.size() == 1,
                          "negative case falls back cleanly to plain 2-input TOP_K_MASK");
                }
            }
            ggml_free(ctx);
        }

        // Direct kparams contract tests for the oversized qsa_block_pick_idx DDR-src1 exemption:
        // verify it enables HTP_GET_ROWS_KERNEL_SAMETYPE (vtcm_size=0) ONLY for contiguous,
        // non-extended I32 qsa_block_pick_idx when HTP_FUSE_TOP_K_MASK is enabled, and rejects
        // generic oversized tensors so they never fall back to per-row 4-byte DDR DMAs.
        {
            struct ddr_kp_case {
                const char * name;
                bool         name_pick_idx;
                ggml_type    src0_type;
                ggml_type    src1_type;
                int64_t      ne00;
                bool         noncontig_src1;
                uint64_t     opfusion;
                bool         expect_ok;
                uint32_t     expect_vtcm;
            };
            const ddr_kp_case ddr_cases[] = {
                { "ddr_src1_pos_qsa_block_pick_idx",  true,  GGML_TYPE_I32, GGML_TYPE_I32, 1, false, 1,                    true,  0u },
                { "ddr_src1_pos_flag_bitmask",        true,  GGML_TYPE_I32, GGML_TYPE_I32, 1, false, HTP_FUSE_TOP_K_MASK,  true,  0u },
                { "ddr_src1_neg_unnamed_tensor",      false, GGML_TYPE_I32, GGML_TYPE_I32, 1, false, 1,                    false, 0u },
                { "ddr_src1_neg_fusion_off",          true,  GGML_TYPE_I32, GGML_TYPE_I32, 1, false, 0,                    false, 0u },
                { "ddr_src1_neg_top_k_mask_bit_off",  true,  GGML_TYPE_I32, GGML_TYPE_I32, 1, false, ~HTP_FUSE_TOP_K_MASK, false, 0u },
                { "ddr_src1_neg_noncontig_src1",      true,  GGML_TYPE_I32, GGML_TYPE_I32, 1, true,  1,                    false, 0u },
                { "ddr_src1_neg_f32_src0",            true,  GGML_TYPE_F32, GGML_TYPE_I32, 1, false, 1,                    false, 0u },
                { "ddr_src1_neg_ne00_4",              true,  GGML_TYPE_I32, GGML_TYPE_I32, 4, false, 1,                    false, 0u },
                { "ddr_src1_neg_i64_src1",            true,  GGML_TYPE_I32, GGML_TYPE_I64, 1, false, 1,                    false, 0u },
            };
            for (const auto & dc : ddr_cases) {
                ggml_hexagon_session sess;
                sess.vtcm_size  = 8u << 20; // 8 MiB < 2051 * 1024 * 4 = 8,400,896 B
                sess.n_hvx      = 8;
                sess.mdev_count = 1;
                opt_opfusion    = dc.opfusion;

                ggml_init_params gp = { 4u * 1024u * 1024u, nullptr, true };
                ggml_context * ctx = ggml_init(gp);
                ggml_tensor * cand_cells = ggml_new_tensor_3d(ctx, dc.src0_type, dc.ne00, 514 * 4, 1024);
                ggml_tensor * pick_base  = ggml_new_tensor_2d(ctx, dc.src1_type, 2051, 1024);
                if (dc.name_pick_idx) {
                    ggml_set_name(pick_base, "qsa_block_pick_idx");
                }
                ggml_tensor * pick_s = pick_base;
                if (dc.noncontig_src1) {
                    pick_s = ggml_view_2d(ctx, pick_base, 2051, 1024, pick_base->nb[1] + 64, 0);
                }
                ggml_tensor * gr = ggml_new_tensor_3d(ctx, dc.src0_type, dc.ne00, 2051, 1024);
                htp_get_rows_kernel_params kp = {};
                const bool ok = htp_kparams_solve_repeat_get_rows(&sess, cand_cells, pick_s, gr, &kp);
                check(ok == dc.expect_ok, dc.name);
                if (dc.expect_ok && ok) {
                    check(kp.n_hvx > 0 && kp.vtcm_size == dc.expect_vtcm &&
                          (kp.flags & HTP_GET_ROWS_FLAG_SAMETYPE_DDR_SRC1) != 0 &&
                          kp.kernel_type == HTP_GET_ROWS_KERNEL_SAMETYPE,
                          "oversized block pick explicitly opts into direct DDR indices");
                }
                ggml_free(ctx);
            }

            // A CONCAT-separated pick from a wide ubatch must fit VTCM even with fusion off.
            ggml_hexagon_session sess;
            sess.vtcm_size = 7680u * 1024u;
            ggml_context * ctx = ggml_init({ 4u * 1024u * 1024u, nullptr, true });
            auto * cand = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, 1, 514 * 4, 512);
            auto * base = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2051, 2048);
            ggml_set_name(base, "qsa_block_pick_idx");
            auto * pick = ggml_view_2d(ctx, base, 2051, 512, base->nb[1], 1536 * base->nb[1]);
            auto * gr = ggml_get_rows(ctx, cand, pick);
            for (int enabled : { 0, 1 }) {
                opt_opfusion = enabled;
                htp_get_rows_kernel_params kp = {};
                check(htp_kparams_solve_repeat_get_rows(&sess, cand, pick, gr, &kp) &&
                      (kp.flags & HTP_GET_ROWS_FLAG_SAMETYPE_DDR_SRC1) == 0 &&
                      kp.n_hvx > 0 && kp.vtcm_size > 0 && kp.vtcm_size <= sess.vtcm_size,
                      enabled ? "sliced pick stages in VTCM with fusion" : "sliced pick stages in VTCM without fusion");
            }
            ggml_free(ctx);
            opt_opfusion = 1;
        }

        // Single-pass compact_mask BLOCK_PICK fusion contract tests (64K / 128K / 256K / 512K)
        // mirroring build_attn_qsa()'s compact_bp loop: slice views of qsa_block_pick_idx at t0 > 0,
        // 1-row resident zero_mask_row, dead REPEAT templates expanded strictly between tk_s and
        // FILL(-inf)/FILL(0)/SET_ROWS/ADD_INPLACE, and real SM8850 7.5 MiB VTCM budget.
        {
            struct compact_bp_case {
                const char * name;
                int64_t      n_kv;
                int64_t      r;
                int64_t      width;
                int64_t      n_tps;
                int64_t      t0;
                int64_t      s_len;
                size_t       vtcm_size;
                bool         expect_block_pick;
            };
            const size_t sm8850_vtcm = 7u * 1024u * 1024u + 512u * 1024u; // 7.5 MiB
            const compact_bp_case compact_cases[] = {
                { "compact_bp_32k_tail_s512_7m5", 34048,  4, 2051, 959,  512, 447, sm8850_vtcm, true },
                { "compact_bp_64k_s512_7m5",      65536,  4, 2051, 1024, 512, 512, sm8850_vtcm, true },
                { "compact_bp_128k_s256_7m5",     131072, 4, 2051, 1024, 256, 256, sm8850_vtcm, true },
                { "compact_bp_256k_s128_7m5",     262144, 4, 2051, 1024, 128, 128, sm8850_vtcm, true },
                { "compact_bp_512k_s64_7m5",      524288, 4, 2051, 1024, 64,  64,  sm8850_vtcm, true },
            };

            for (const auto & cc : compact_cases) {
                ggml_hexagon_session sess;
                sess.vtcm_size  = cc.vtcm_size;
                sess.n_hvx      = 8;
                sess.mdev_count = 1;
                opt_opfusion    = 1;

                ggml_init_params gp = { 4u * 1024u * 1024u, nullptr, true };
                ggml_context * ctx = ggml_init(gp);
                ggml_cgraph * gf = ggml_new_graph_custom(ctx, 256, false);

                const int64_t n_blocks = (cc.n_kv + cc.r - 1) / cc.r;
                const int64_t k_blk    = (cc.width + cc.r - 1) / cc.r + 1;

                ggml_tensor * sc_in         = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_blocks, cc.s_len, 1);
                ggml_tensor * blk_cells     = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, cc.r * n_blocks, 1);
                ggml_tensor * pick_idx_full = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, cc.width, cc.n_tps);
                ggml_tensor * zero_f32      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, 1, 1);
                ggml_tensor * zero_mask_row = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, cc.n_kv, 1, 1, 1);
                ggml_set_name(pick_idx_full, "qsa_block_pick_idx");
                ggml_set_input(sc_in);
                ggml_set_input(blk_cells);
                ggml_set_input(pick_idx_full);
                ggml_set_input(zero_f32);
                ggml_set_input(zero_mask_row);

                // Assign non-overlapping mock addresses for overlap checks without allocating >200 MiB.
                uintptr_t next_addr = 0x10000000ULL;
                auto assign_addr = [&](ggml_tensor * t) {
                    t->data = (void *) next_addr;
                    next_addr += (ggml_nbytes(t) + 4095u) & ~(size_t) 4095u;
                };
                assign_addr(sc_in);
                assign_addr(blk_cells);
                assign_addr(pick_idx_full);
                assign_addr(zero_f32);
                assign_addr(zero_mask_row);

                ggml_tensor * top_blk        = ggml_top_k(ctx, sc_in, (int) k_blk);
                ggml_tensor * sc_3d          = ggml_reshape_3d(ctx, sc_in, 1, n_blocks, cc.s_len);
                ggml_tensor * top_blk_2d     = ggml_reshape_2d(ctx, top_blk, k_blk, cc.s_len);
                ggml_tensor * top_scores     = ggml_get_rows(ctx, sc_3d, top_blk_2d);
                top_scores                   = ggml_reshape_2d(ctx, top_scores, k_blk, cc.s_len);
                ggml_tensor * order          = ggml_argsort(ctx, top_scores, GGML_SORT_ORDER_DESC);
                ggml_tensor * top_blk_3d     = ggml_reshape_3d(ctx, top_blk, 1, k_blk, cc.s_len);
                ggml_tensor * top_blk_sorted = ggml_get_rows(ctx, top_blk_3d, order);
                top_blk_sorted               = ggml_reshape_1d(ctx, top_blk_sorted, k_blk * cc.s_len);
                ggml_tensor * blk_cells_2d   = ggml_reshape_2d(ctx, blk_cells, cc.r, n_blocks);
                ggml_tensor * cand_cells     = ggml_get_rows(ctx, blk_cells_2d, top_blk_sorted);
                cand_cells                   = ggml_reshape_3d(ctx, cand_cells, 1, k_blk * cc.r, cc.s_len);
                ggml_tensor * pick_s         = ggml_view_2d(ctx, pick_idx_full, cc.width, cc.s_len,
                                                            pick_idx_full->nb[1], (size_t) cc.t0 * pick_idx_full->nb[1]);
                ggml_tensor * tk_s           = ggml_get_rows(ctx, cand_cells, pick_s);
                tk_s                         = ggml_reshape_3d(ctx, tk_s, cc.width, cc.s_len, 1);

                ggml_tensor * tmpl_s         = ggml_repeat_4d(ctx, zero_mask_row, cc.n_kv, cc.s_len, 1, 1);
                ggml_tensor * zeros_base     = ggml_repeat_4d(ctx, zero_f32, 1, cc.width, cc.s_len, 1);
                ggml_build_forward_expand(gf, tk_s);
                ggml_build_forward_expand(gf, tmpl_s);
                ggml_build_forward_expand(gf, zeros_base);

                ggml_tensor * kq_mask_all    = ggml_fill(ctx, tmpl_s, -INFINITY);
                kq_mask_all                  = ggml_view_4d(ctx, kq_mask_all, 1, kq_mask_all->ne[0], kq_mask_all->ne[1], 1,
                                                            kq_mask_all->nb[0], kq_mask_all->nb[1], kq_mask_all->nb[2], 0);
                ggml_tensor * top_k_3d       = ggml_view_4d(ctx, tk_s, cc.width, cc.s_len, 1, 1,
                                                            tk_s->nb[1], (size_t) cc.s_len * tk_s->nb[1],
                                                            (size_t) cc.s_len * tk_s->nb[1], 0);
                ggml_tensor * zeros          = ggml_fill(ctx, zeros_base, 0.0f);
                ggml_tensor * kq_mask_top_k  = ggml_set_rows(ctx, kq_mask_all, zeros, top_k_3d);
                kq_mask_top_k                = ggml_view_4d(ctx, kq_mask_top_k, kq_mask_top_k->ne[1], kq_mask_top_k->ne[2], 1, 1,
                                                            kq_mask_top_k->nb[2], kq_mask_top_k->nb[3], kq_mask_top_k->nb[3], 0);
                ggml_tensor * out            = ggml_add_inplace(ctx, kq_mask_top_k, zero_mask_row);
                ggml_build_forward_expand(gf, out);

                for (int i = 0; i < gf->n_nodes; ++i) {
                    ggml_tensor * node = gf->nodes[i];
                    if (ggml_op_is_empty(node->op) || ggml_is_empty(node)) continue;
                    if (node->view_src == nullptr) {
                        assign_addr(node);
                    } else {
                        node->data = (void *) ((uintptr_t) node->view_src->data + node->view_offs);
                    }
                }

                htp_fusion_tag_graph(gf);

                std::vector<htp_opnode> batch;
                std::vector<uint32_t>   flags;
                bool fused_fired = false;
                for (int i = 0; i < gf->n_nodes; ++i) {
                    ggml_tensor * node = gf->nodes[i];
                    if (ggml_op_is_empty(node->op) || ggml_is_empty(node)) continue;
                    htp_op_code opc = htp_op_remap(node);
                    if (opc == HTP_OP_INVALID) continue;
                    htp_opnode op(opc, node);
                    htp_kparams_solve(&sess, op);
                    batch.push_back(op);
                    flags.push_back(0u);
                    if (op.opcode == HTP_OP_ADD && batch.size() >= 4) {
                        const unsigned int start = batch.size() > 12u ? (unsigned int) (batch.size() - 12u) : 0u;
                        unsigned int sub_n = (unsigned int) (batch.size() - start);
                        if (htp_fusion_try_fuse_top_k_mask(&sess, &batch[start], sub_n, &flags[start])) {
                            batch.resize(start + sub_n);
                            flags.resize(start + sub_n);
                            fused_fired = true;
                        }
                    }
                }

                check(fused_fired, cc.name);
                if (fused_fired) {
                    const auto & fop = batch.back();
                    const auto * kp  = fop.kparams<htp_top_k_mask_kernel_params>();
                    const bool got_bp  = (kp->flags & HTP_TOP_K_MASK_BLOCK_PICK) != 0;
                    const bool got_res = (kp->flags & HTP_TOP_K_MASK_MASK_RESIDENT) != 0;
                    check(got_bp == cc.expect_block_pick && got_res,
                          "compact_bp fuses BLOCK_PICK + MASK_RESIDENT");
                    check(batch.size() == 2 && batch[0].opcode == HTP_OP_TOP_K && batch[1].opcode == HTP_OP_TOP_K_MASK,
                          "compact_bp collapses 11 ops -> TOP_K + fused TOP_K_MASK");
                    check(kp->vtcm_size <= cc.vtcm_size && kp->n_kv == (uint32_t) cc.n_kv &&
                          kp->n_top == (uint32_t) k_blk && kp->n_extra == (uint32_t) cc.width,
                          "compact_bp kparams match shape and fit 7.5 MiB VTCM");
                }
                ggml_free(ctx);
            }
        }
    }

    std::printf("\ntest-top-k-mask-fusion: %s (%d failure(s))\n", g_failures ? "FAIL" : "PASS", g_failures);
    return g_failures ? 1 : 0;
}
