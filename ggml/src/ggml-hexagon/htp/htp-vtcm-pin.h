#ifndef HTP_VTCM_PIN_H
#define HTP_VTCM_PIN_H

// Deterministic single-lifecycle inter-op VTCM transient pinning for single-HTP opbatches.
//
// Motivation:
//   On v81 (8 MiB VTCM) and v85 (12 MiB VTCM), 6-row decode/verify intermediate activations
//   (48-384 KiB, <5% of VTCM) bounce DDR -> L2 dccleaninva+syncht -> DDR DMA between immediately
//   adjacent producer->single-consumer ops. Pinning verified batch-local transient tensors in
//   a top-of-VTCM ping-pong reserve eliminates both the DDR round-trip and L2 dcache flush
//   storms without changing wire ABI v7.
//
// Safety invariants (all enforced deterministically before redirecting any tensor):
//   1. Single-HTP only (mdev.count <= 1) and VTCM >= 4 MiB.
//   2. Only tensors tagged HTP_TENSOR_FUSEABLE by host (strictly single-use, contiguous,
//      non-view, non-output, non-input, non-weight, non-fence, non-tiled, 32-bit VA).
//   3. Immediately adjacent producer ops[p] -> consumer ops[p+1] only (never crosses
//      HTP_OP_MOE_MAP_SLOTS, FENCE, ALLREDUCE, or Q4_DSP_BOUNDARY).
//   4. Zero overlap with any other src/dst in ops[p]/ops[p+1] and zero subsequent read of
//      the original DDR range in ops[p+2..n_ops-1] before overwrite.
//   5. Exact VTCM headroom verified per opcode family against kparams->vtcm_size (+ 64 KiB
//      safety slack); ops with vtcm_size == 0 or dynamic-layout variants conservatively return
//      SIZE_MAX to decline pinning. ctx->vtcm_size is shrunk for the pinned span and
//      unconditionally restored after ops[p+1] or on any non-OK status.
//   6. Never mutates tens[] in-place; overrides octx->dsts[]/octx->src[] via local copies.

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "binary-ops.h"
#include "dsv4-hc-ops.h"
#include "gated-delta-net-ops.h"
#include "glu-ops.h"
#include "hex-common.h"
#include "htp-ops.h"
#include "matmul-ops.h"
#include "moe-down.h"
#include "ssm-conv.h"
#include "unary-ops.h"

#ifdef __cplusplus
extern "C" {
#endif

// DSP-local internal flag (bit 31, never sent over wire) to skip htp-dcache tracking/flush.
#ifndef HTP_TENSOR_VTCM_PINNED
#define HTP_TENSOR_VTCM_PINNED (1U << 31)
#endif

#define HTP_VTCM_PIN_MAX_SLOTS    2u
#define HTP_VTCM_PIN_SRC_COLOC_UP 0xFEu              // synthetic consumer slot: implicit colocated act_up (op_params[4..5] delta from src[1])
#define HTP_VTCM_PIN_MIN_BYTES    4096u              // matches HTP_DCACHE_FLUSH_WQ_THRESHOLD
#define HTP_VTCM_PIN_MAX_BYTES_8M (384u * 1024u)     // <= 384 KiB per tensor on >=8 MiB VTCM (v81/v85)
#define HTP_VTCM_PIN_MAX_BYTES_4M (192u * 1024u)     // <= 192 KiB per tensor on 4 MiB VTCM (v73/v75/v79)
#define HTP_VTCM_PIN_ALIGN        256u
#define HTP_VTCM_PIN_SLACK_BYTES  (64u * 1024u)

struct htp_vtcm_pin_slot {
    struct htp_tensor tens;       // local copy with .data = VTCM addr and HTP_TENSOR_VTCM_PINNED
    uint16_t          ti;         // original tensor index in batch tens[]
    uint8_t           dst_slot;   // producer dst index in ops[p]
    uint8_t           src_slot;   // consumer src index in ops[p+1]
    uint32_t          pin_bytes;  // aligned VTCM reservation bytes
};

struct htp_vtcm_pin_bank {
    struct htp_vtcm_pin_slot slots[HTP_VTCM_PIN_MAX_SLOTS];
    uint32_t                 count;
    size_t                   total_bytes;
    size_t                   low_offset;   // lowest VTCM offset occupied (orig_vtcm_size if empty)
    size_t                   high_offset;  // highest VTCM offset occupied (orig_vtcm_size if empty)
};

static inline bool htp_vtcm_pin_op_whitelisted(uint32_t opcode) {
    switch (opcode) {
        case HTP_OP_MUL_MAT:
        case HTP_OP_MUL_MAT_ADD:
        case HTP_OP_MUL_MAT_NX:
        case HTP_OP_MUL_MAT_ID:
        case HTP_OP_MUL_MAT_ID_CHUNKS:
        case HTP_OP_MUL_MAT_ID_CHUNKS_NX:
        case HTP_OP_MUL_MAT_ID_SLAB:
        case HTP_OP_MUL_MAT_ID_SLAB_NX:
        case HTP_OP_MUL_MAT_ID_SLAB_N:
        case HTP_OP_DSV4_HC_PRE:
        case HTP_OP_DSV4_HC_POST:
        case HTP_OP_ADD:
        case HTP_OP_MUL:
        case HTP_OP_SUB:
        case HTP_OP_RMS_NORM:
        case HTP_OP_RMS_NORM_MUL:
        case HTP_OP_RMS_NORM_MUL_ADD:
        case HTP_OP_GLU_SWIGLU:
        case HTP_OP_GLU_SIGMOID:
        case HTP_OP_SSM_CONV:
        case HTP_OP_GATED_DELTA_NET:
        case HTP_OP_UNARY_SILU:
        case HTP_OP_UNARY_SIGMOID:
        case HTP_OP_SCALE:
            return true;
        default:
            return false;
    }
}

static inline size_t htp_vtcm_pin_add_slack(uint32_t vtcm_need) {
    if (vtcm_need == 0u || (size_t) vtcm_need > SIZE_MAX - HTP_VTCM_PIN_SLACK_BYTES) {
        return SIZE_MAX; // unknown/zero/overflow -> conservatively decline pinning
    }
    return (size_t) vtcm_need + HTP_VTCM_PIN_SLACK_BYTES;
}

static inline size_t htp_vtcm_pin_op_vtcm_need(const struct htp_op_desc * op) {
    if (!op) {
        return SIZE_MAX;
    }
    switch (op->opcode) {
        case HTP_OP_MUL_MAT:
        case HTP_OP_MUL_MAT_ADD:
        case HTP_OP_MUL_MAT_NX:
        case HTP_OP_MUL_MAT_ID:
        case HTP_OP_MUL_MAT_ID_CHUNKS:
        case HTP_OP_MUL_MAT_ID_CHUNKS_NX:
        case HTP_OP_MUL_MAT_ID_SLAB:
        case HTP_OP_MUL_MAT_ID_SLAB_NX:
        case HTP_OP_MUL_MAT_ID_SLAB_N: {
            const struct htp_mm_kernel_params * kp = (const struct htp_mm_kernel_params *) op->kernel_params;
            if (kp->vtcm_size <= 0) {
                return SIZE_MAX;
            }
            // HMX batched MUL_MAT_ADD advances cur_bias_addr per batch slice while DMAing
            // full params->bias_bytes, which would read past a VTCM-pinned src2 at top of VTCM.
            if (op->opcode == HTP_OP_MUL_MAT_ADD && kp->kernel_type == HTP_MM_KERNEL_HMX_BATCHED) {
                return SIZE_MAX;
            }
            return htp_vtcm_pin_add_slack((uint32_t) kp->vtcm_size);
        }
        case HTP_OP_ADD:
        case HTP_OP_MUL:
        case HTP_OP_SUB: {
            // Allow plain binary ops plus fused ADD variants whose exact VTCM footprint is
            // exported in kp->vtcm_size and validated against octx->ctx->vtcm_size
            // (WEIGHTED_SUM_SHEXP, RESIDUAL_PROJ, DFLASH2_CONV, DFLASH2_CONV_ADD).
            // Other dynamic-layout fused binary variants conservatively decline pinning.
            const bool allow_variant = (op->params[15] == HTP_BINARY_VARIANT_NONE) ||
                                       (op->opcode == HTP_OP_ADD &&
                                        (op->params[15] == HTP_BINARY_VARIANT_WEIGHTED_SUM_SHEXP ||
                                         op->params[15] == HTP_BINARY_VARIANT_RESIDUAL_PROJ ||
                                         op->params[15] == HTP_BINARY_VARIANT_DFLASH2_CONV ||
                                         op->params[15] == HTP_BINARY_VARIANT_DFLASH2_CONV_ADD));
            if (!allow_variant) {
                return SIZE_MAX;
            }
            const struct htp_binary_kernel_params * kp = (const struct htp_binary_kernel_params *) op->kernel_params;
            return htp_vtcm_pin_add_slack(kp->vtcm_size);
        }
        case HTP_OP_RMS_NORM:
        case HTP_OP_RMS_NORM_MUL:
        case HTP_OP_RMS_NORM_MUL_ADD:
        case HTP_OP_UNARY_SILU:
        case HTP_OP_UNARY_SIGMOID:
        case HTP_OP_SCALE: {
            const struct htp_unary_kernel_params * kp = (const struct htp_unary_kernel_params *) op->kernel_params;
            return htp_vtcm_pin_add_slack(kp->vtcm_size);
        }
        case HTP_OP_GLU_SWIGLU:
        case HTP_OP_GLU_SIGMOID: {
            // Allow plain GLU and RMS_SIGMOID (whose exact peak VTCM = L.total_bytes + 512B weight
            // is stored in kp->vtcm_size). Other variants conservatively decline pinning.
            if (op->params[15] != HTP_GLU_VARIANT_NONE && op->params[15] != HTP_GLU_VARIANT_RMS_SIGMOID) {
                return SIZE_MAX;
            }
            const struct htp_glu_kernel_params * kp = (const struct htp_glu_kernel_params *) op->kernel_params;
            return htp_vtcm_pin_add_slack(kp->vtcm_size);
        }
        case HTP_OP_SSM_CONV: {
            const struct htp_ssm_conv_kernel_params * kp = (const struct htp_ssm_conv_kernel_params *) op->kernel_params;
            return htp_vtcm_pin_add_slack(kp->vtcm_size);
        }
        case HTP_OP_DSV4_HC_PRE: {
            const struct htp_dsv4_hc_pre_kernel_params * kp = (const struct htp_dsv4_hc_pre_kernel_params *) op->kernel_params;
            return htp_vtcm_pin_add_slack(kp->vtcm_size);
        }
        case HTP_OP_DSV4_HC_POST: {
            const struct htp_dsv4_hc_post_kernel_params * kp = (const struct htp_dsv4_hc_post_kernel_params *) op->kernel_params;
            return htp_vtcm_pin_add_slack(kp->vtcm_size);
        }
        case HTP_OP_GATED_DELTA_NET: {
            const struct htp_gdn_kernel_params * kp = (const struct htp_gdn_kernel_params *) op->kernel_params;
            return htp_vtcm_pin_add_slack(kp->vtcm_size);
        }
        default:
            return SIZE_MAX;
    }
}

static inline bool htp_vtcm_pin_ranges_overlap(uint64_t a0, uint32_t asz, uint64_t b0, uint32_t bsz) {
    if (asz == 0 || bsz == 0) return false;
    const uint64_t a1 = a0 + (uint64_t) asz;
    const uint64_t b1 = b0 + (uint64_t) bsz;
    return (a0 < b1) && (b0 < a1);
}

static inline bool htp_vtcm_pin_tensor_eligible(const struct htp_tensor * t, size_t max_pin_bytes) {
    if (!t || t->data == 0 || (t->data >> 32) != 0) return false;
    if (t->size < HTP_VTCM_PIN_MIN_BYTES || (size_t) t->size > max_pin_bytes) return false;
    if ((t->flags & HTP_TENSOR_FUSEABLE) == 0) return false;
    if ((t->flags & (HTP_TENSOR_WEIGHT | HTP_TENSOR_FENCE | HTP_TENSOR_TILED | HTP_TENSOR_VTCM_PINNED)) != 0) {
        return false;
    }
    return true;
}

// This edge uses DDR. Reuse the host single-use proof and the pin
// planner's alias checks, independent of how much VTCM the graph can pin.
// The producer and consumer must both be in this request.
static inline bool htp_moe_down_can_pack(const struct htp_op_desc * ops, uint32_t i, uint32_t n_ops,
                                         const struct htp_tensor * tens, uint32_t n_tens) {
    if (i >= n_ops || i + 1 >= n_ops || ops[i].opcode != HTP_OP_MUL_MAT_ID) {
        return false;
    }
    const struct htp_op_desc * mm  = &ops[i];
    const struct htp_op_desc * sum = &ops[i + 1];
    const struct htp_mm_kernel_params * kp = (const struct htp_mm_kernel_params *) mm->kernel_params;
    if (kp->moe_f16_down != 1 || !kp->n_hmx || !kp->pipeline || kp->w8a8_group_tiles ||
        mm->flags || sum->flags || mm->params[0] || mm->params[15] != HTP_MM_VARIANT_NONE ||
        mm->src[0] >= n_tens || mm->src[1] >= n_tens || mm->src[2] >= n_tens ||
        sum->opcode != HTP_OP_ADD || mm->dst[0] >= n_tens || mm->dst[0] != sum->src[0] ||
        sum->dst[0] >= n_tens || sum->dst[0] == mm->dst[0] || sum->src[1] >= n_tens) {
        return false;
    }
    const int variant = sum->params[15];
    if (variant == HTP_BINARY_VARIANT_WEIGHTED_SUM_SHEXP) {
        if (sum->src[2] >= n_tens || sum->src[3] >= n_tens) {
            return false;
        }
    } else if (variant != HTP_BINARY_VARIANT_WEIGHTED_SUM) {
        return false;
    }
    for (uint32_t j = 1; j < HTP_OP_MAX_OUTPUTS; ++j) {
        if (mm->dst[j] != UINT16_MAX || sum->dst[j] != UINT16_MAX) {
            return false;
        }
    }
    const struct htp_tensor * t = &tens[mm->dst[0]];
    if (!htp_vtcm_pin_tensor_eligible(t, UINT32_MAX) || t->type != HTP_TYPE_F32 ||
        !htp_moe_down_shape(t->ne[0], t->ne[1], t->ne[2]) || t->ne[3] != 1 ||
        !htp_tensor_is_contiguous(t, sizeof(float)) || t->size < t->ne[2] * t->nb[2] ||
        t->data > UINT32_MAX - t->size || (t->data & 127u)) {
        return false;
    }
    // The sum can reuse the down allocation. Both of its overlap paths
    // stage affected tokens before any writes. Other inputs must be disjoint.
    for (uint32_t j = 0; j < HTP_OP_MAX_INPUTS; ++j) {
        const uint16_t a = mm->src[j];
        const uint16_t b = sum->src[j];
        if (a != UINT16_MAX && (a >= n_tens ||
                htp_vtcm_pin_ranges_overlap(t->data, t->size, tens[a].data, tens[a].size))) {
            return false;
        }
        if (j && b != UINT16_MAX && (b >= n_tens ||
                htp_vtcm_pin_ranges_overlap(t->data, t->size, tens[b].data, tens[b].size))) {
            return false;
        }
    }
    return true;
}

static inline bool htp_vtcm_pin_op_is_coloc_swiglu(const struct htp_op_desc * op) {
    return op && op->opcode == HTP_OP_MUL_MAT_ID_SLAB_N &&
           op->params[15] == HTP_MM_VARIANT_SWIGLU_MMID_COLOCATED;
}

static inline bool htp_vtcm_pin_op_is_swiglu_mmid(const struct htp_op_desc * op) {
    if (!op) return false;
    if (op->params[15] == HTP_MM_VARIANT_SWIGLU_MMID) {
        return op->opcode == HTP_OP_MUL_MAT_ID || op->opcode == HTP_OP_MUL_MAT_ID_SLAB ||
               op->opcode == HTP_OP_MUL_MAT_ID_SLAB_N || op->opcode == HTP_OP_MUL_MAT_ID_CHUNKS;
    }
    return htp_vtcm_pin_op_is_coloc_swiglu(op);
}

// Resolve implicit colocated act_up VA and size for HTP_MM_VARIANT_SWIGLU_MMID_COLOCATED.
// Returns false on non-colocated ops or malformed descriptors (fail-closed).
static inline bool htp_vtcm_pin_op_resolve_coloc_up(
        const struct htp_op_desc * op,
        const struct htp_tensor * tens,
        uint32_t n_tens,
        uint16_t * gate_ti_out,
        uint64_t * up_va_out,
        uint32_t * up_size_out) {
    if (!htp_vtcm_pin_op_is_coloc_swiglu(op) || op->params[6] != 0) {
        return false;
    }
    const uint16_t gti = op->src[1];
    if (gti == 0xffffu || gti >= n_tens) {
        return false;
    }
    const struct htp_tensor * gt = &tens[gti];
    if (gt->data == 0u || (gt->data >> 32) != 0u || gt->size == 0u) {
        return false;
    }
    const int64_t delta = htp_mm_unpack_i64_params(op->params, 4u);
    uint64_t up_va = 0u;
    if (!htp_mm_apply_va32_delta(gt->data, delta, &up_va)) {
        return false;
    }
    if (up_va > (uint64_t) UINT32_MAX - (uint64_t) gt->size) {
        return false;
    }
    if (gate_ti_out) *gate_ti_out = gti;
    if (up_va_out)   *up_va_out   = up_va;
    if (up_size_out) *up_size_out = gt->size;
    return true;
}

static inline bool htp_vtcm_pin_tensor_same_layout(const struct htp_tensor * a, const struct htp_tensor * b) {
    return a->type == b->type && a->size == b->size &&
           a->ne[0] == b->ne[0] && a->ne[1] == b->ne[1] && a->ne[2] == b->ne[2] && a->ne[3] == b->ne[3] &&
           a->nb[0] == b->nb[0] && a->nb[1] == b->nb[1] && a->nb[2] == b->nb[2] && a->nb[3] == b->nb[3];
}

enum htp_coloc_up_status { HTP_COLOC_UP_INVALID, HTP_COLOC_UP_SKIP, HTP_COLOC_UP_FLUSH };

// Recompute local octx_op_params[4..6] for HTP_MM_VARIANT_SWIGLU_MMID_COLOCATED given the
// effective (possibly VTCM-pinned) gate tensor and optional incoming pin_in bank.
// Returns HTP_COLOC_UP_FLUSH and populates *unpinned_up_ddr_out iff act_up remains in DDR and requires
// an explicit dcache flush before DMA execution.
static inline enum htp_coloc_up_status htp_vtcm_pin_apply_coloc_up(
        const struct htp_op_desc * op,
        const struct htp_tensor * tens,
        uint32_t n_tens,
        const struct htp_tensor * eff_gate,
        const struct htp_vtcm_pin_bank * pin_in,
        int32_t octx_op_params[HTP_OP_MAX_PARAMS],
        struct htp_tensor * unpinned_up_ddr_out) {
    if (!htp_vtcm_pin_op_is_coloc_swiglu(op)) {
        return HTP_COLOC_UP_SKIP;
    }
    uint16_t gti = 0xffffu;
    uint64_t orig_up_va = 0u;
    uint32_t orig_up_sz = 0u;
    if (!eff_gate || !htp_vtcm_pin_op_resolve_coloc_up(op, tens, n_tens, &gti, &orig_up_va, &orig_up_sz)) {
        return HTP_COLOC_UP_INVALID;
    }
    const struct htp_tensor * pinned_up = NULL;
    if (pin_in) {
        for (uint32_t k = 0; k < pin_in->count; ++k) {
            if (pin_in->slots[k].src_slot == HTP_VTCM_PIN_SRC_COLOC_UP) {
                pinned_up = &pin_in->slots[k].tens;
                break;
            }
        }
    }
    const uint64_t eff_up_va = pinned_up ? pinned_up->data : orig_up_va;
    const int64_t new_delta  = (int64_t) eff_up_va - (int64_t) eff_gate->data;
    htp_mm_pack_i64_params(octx_op_params, 4u, new_delta);
    octx_op_params[6] = pinned_up ? 1 : 0;
    if (!pinned_up) {
        if (!unpinned_up_ddr_out) return HTP_COLOC_UP_INVALID;
        *unpinned_up_ddr_out       = tens[gti];
        unpinned_up_ddr_out->data  = orig_up_va;
        unpinned_up_ddr_out->flags &= ~HTP_TENSOR_VTCM_PINNED;
        return HTP_COLOC_UP_FLUSH;
    }
    return HTP_COLOC_UP_SKIP;
}

// Plan transient VTCM pins produced by ops[p] and consumed exclusively by ops[p+1].
// in_bank holds any active incoming pins read by ops[p] (occupying [in_bank->low_offset, in_bank->high_offset)).
// Allocates out_bank disjoint from in_bank (reclaiming top space above in_bank when it fits,
// otherwise below in_bank->low_offset), bounded by total headroom and <= 2*max_pin_bytes.
static inline void htp_vtcm_pin_plan_pair(
        const struct htp_op_desc * ops,
        uint32_t n_ops,
        uint32_t p,
        const struct htp_tensor * tens,
        uint32_t n_tens,
        uintptr_t vtcm_base,
        size_t orig_vtcm_size,
        const struct htp_vtcm_pin_bank * in_bank,
        struct htp_vtcm_pin_bank * out_bank) {
    out_bank->count       = 0;
    out_bank->total_bytes = 0;
    out_bank->low_offset  = orig_vtcm_size;
    out_bank->high_offset = orig_vtcm_size;

    if (vtcm_base == 0 || orig_vtcm_size < 4u * 1024u * 1024u || p + 1u >= n_ops) {
        return;
    }

    const struct htp_op_desc * prod = &ops[p];
    const struct htp_op_desc * cons = &ops[p + 1u];

    if ((prod->flags & (HTP_OPFLAGS_STUB | HTP_OPFLAGS_Q4_DSP_BOUNDARY)) != 0 ||
        (cons->flags & (HTP_OPFLAGS_STUB | HTP_OPFLAGS_Q4_DSP_BOUNDARY)) != 0) {
        return;
    }
    if (!htp_vtcm_pin_op_whitelisted(prod->opcode) || !htp_vtcm_pin_op_whitelisted(cons->opcode)) {
        return;
    }

    // Fail closed if prod or cons is a malformed colocated SWIGLU+SLAB_N op.
    const bool prod_is_coloc = htp_vtcm_pin_op_is_coloc_swiglu(prod);
    uint64_t prod_coloc_up_va = 0u;
    uint32_t prod_coloc_up_sz = 0u;
    if (prod_is_coloc &&
        !htp_vtcm_pin_op_resolve_coloc_up(prod, tens, n_tens, NULL, &prod_coloc_up_va, &prod_coloc_up_sz)) {
        return;
    }
    const bool cons_is_coloc = htp_vtcm_pin_op_is_coloc_swiglu(cons);
    uint16_t cons_coloc_gate_ti = 0xffffu;
    uint64_t cons_coloc_up_va   = 0u;
    uint32_t cons_coloc_up_sz   = 0u;
    if (cons_is_coloc &&
        !htp_vtcm_pin_op_resolve_coloc_up(cons, tens, n_tens, &cons_coloc_gate_ti, &cons_coloc_up_va, &cons_coloc_up_sz)) {
        return;
    }
    const bool cons_is_swiglu_mmid = htp_vtcm_pin_op_is_swiglu_mmid(cons);
    const bool cons_single_dst     = (cons->dst[0] != 0xffffu && cons->dst[0] < n_tens &&
                                      cons->dst[1] == 0xffffu && cons->dst[2] == 0xffffu && cons->dst[3] == 0xffffu);

    const size_t need_prod = htp_vtcm_pin_op_vtcm_need(prod);
    const size_t need_cons = htp_vtcm_pin_op_vtcm_need(cons);
    if (need_prod >= orig_vtcm_size || need_cons >= orig_vtcm_size) {
        return;
    }

    const bool   has_in    = (in_bank && in_bank->count > 0);
    const size_t in_low    = has_in ? in_bank->low_offset  : orig_vtcm_size;
    const size_t in_high   = has_in ? in_bank->high_offset : orig_vtcm_size;
    const size_t top_free  = orig_vtcm_size - in_high;
    const size_t max_pin_bytes = (orig_vtcm_size >= 8u * 1024u * 1024u)
                               ? HTP_VTCM_PIN_MAX_BYTES_8M : HTP_VTCM_PIN_MAX_BYTES_4M;

    // Prefer allocating below in_low (or from orig_vtcm_size when empty), unless top_free can
    // hold a full bank, and cap total reserved tail at 2 * max_pin_bytes.
    const bool   use_top   = has_in && (top_free >= max_pin_bytes);
    const size_t alloc_top = use_top ? orig_vtcm_size : in_low;
    const size_t floor_cap = (orig_vtcm_size > 2u * max_pin_bytes) ? (orig_vtcm_size - 2u * max_pin_bytes) : orig_vtcm_size;
    const size_t min_floor_prod = need_prod > floor_cap ? need_prod : floor_cap;
    const size_t min_floor_cons = need_cons > floor_cap ? need_cons : floor_cap;
    const size_t min_floor = use_top ? in_high : (min_floor_prod > min_floor_cons ? min_floor_prod : min_floor_cons);
    if (use_top && (need_prod > in_low || need_cons > in_low)) {
        return;
    }
    if (alloc_top <= min_floor) {
        return;
    }

    size_t budget = alloc_top - min_floor;
    if (budget > max_pin_bytes) {
        budget = max_pin_bytes;
    }
    if (budget < HTP_VTCM_PIN_MIN_BYTES) {
        return;
    }

    size_t used = 0;

    for (uint32_t d = 0; d < HTP_OP_MAX_OUTPUTS && out_bank->count < HTP_VTCM_PIN_MAX_SLOTS; ++d) {
        const uint16_t ti = prod->dst[d];
        if (ti == 0xffffu || ti >= n_tens) {
            continue;
        }
        const struct htp_tensor * t = &tens[ti];
        if (!htp_vtcm_pin_tensor_eligible(t, max_pin_bytes)) {
            continue;
        }

        const size_t pin_bytes = hex_align_up((size_t) t->size, HTP_VTCM_PIN_ALIGN);
        if (used + pin_bytes > budget) {
            continue;
        }

        // Must appear exactly once in cons->src[] (or match cons's implicit colocated act_up)
        // and never overlap prod->src[], prod->dst[!=d], or cons->dst[] (except complete
        // overwrite by cons->dst[0] on fused SWIGLU+MUL_MAT_ID*).
        int found_s = -1;
        bool bad = false;
        for (uint32_t i = 0; i < HTP_OP_MAX_INPUTS; ++i) {
            const uint16_t si = prod->src[i];
            if (si != 0xffffu && si < n_tens &&
                htp_vtcm_pin_ranges_overlap(t->data, t->size, tens[si].data, tens[si].size)) {
                bad = true;
                break;
            }
        }
        if (!bad && prod_is_coloc &&
            htp_vtcm_pin_ranges_overlap(t->data, t->size, prod_coloc_up_va, prod_coloc_up_sz)) {
            bad = true;
        }
        if (bad) continue;

        for (uint32_t i = 0; i < HTP_OP_MAX_OUTPUTS; ++i) {
            if (i == d) continue;
            const uint16_t di = prod->dst[i];
            if (di != 0xffffu && di < n_tens &&
                htp_vtcm_pin_ranges_overlap(t->data, t->size, tens[di].data, tens[di].size)) {
                bad = true;
                break;
            }
        }
        if (bad) continue;

        for (uint32_t i = 0; i < HTP_OP_MAX_INPUTS; ++i) {
            const uint16_t si = cons->src[i];
            if (si == 0xffffu || si >= n_tens) continue;
            if (si == ti) {
                if (found_s >= 0) {
                    bad = true; // consumed twice in same op -> skip for simplicity
                    break;
                }
                found_s = (int) i;
            } else if (htp_vtcm_pin_ranges_overlap(t->data, t->size, tens[si].data, tens[si].size)) {
                bad = true;
                break;
            }
        }
        if (bad) continue;

        if (cons_is_coloc) {
            const bool ov_coloc_up = htp_vtcm_pin_ranges_overlap(t->data, t->size, cons_coloc_up_va, cons_coloc_up_sz);
            if (found_s >= 0) {
                // Reject if explicit src (e.g. gate) overlaps implicit colocated act_up (paired/aliased views).
                if (ov_coloc_up) {
                    continue;
                }
            } else if (ov_coloc_up) {
                // Exact match against implicit colocated act_up -> bind synthetic consumer slot.
                if (t->data == cons_coloc_up_va && t->size == cons_coloc_up_sz &&
                    htp_vtcm_pin_tensor_same_layout(t, &tens[cons_coloc_gate_ti])) {
                    found_s = (int) HTP_VTCM_PIN_SRC_COLOC_UP;
                } else {
                    continue; // partial overlap -> fail closed
                }
            }
        }
        if (found_s < 0) continue;

        bool cons_dst_overwrote = false;
        for (uint32_t i = 0; i < HTP_OP_MAX_OUTPUTS; ++i) {
            const uint16_t di = cons->dst[i];
            if (di != 0xffffu && di < n_tens &&
                htp_vtcm_pin_ranges_overlap(t->data, t->size, tens[di].data, tens[di].size)) {
                const bool is_swiglu_act = cons_is_swiglu_mmid && cons_single_dst && i == 0u &&
                    ((const struct htp_mm_kernel_params *) cons->kernel_params)->n_hmx == 0 &&
                    (found_s == 1 || (cons_is_coloc ? found_s == (int) HTP_VTCM_PIN_SRC_COLOC_UP : found_s == 3)) &&
                    tens[di].data <= t->data &&
                    tens[di].data + (uint64_t) tens[di].size >= t->data + (uint64_t) t->size;
                if (is_swiglu_act) {
                    // gallocr reused single-use gate/up DDR space for down_exps output; pinning
                    // gate/up in VTCM keeps them physically disjoint from down in DDR.
                    cons_dst_overwrote = true;
                } else {
                    bad = true;
                    break;
                }
            }
        }
        if (bad) continue;

        // Verify no later op k >= p+2 reads any byte overlapping [t->data, t->data+t->size)
        // before it is fully overwritten (guards against missed views/aliases or multi-consumers).
        for (uint32_t k = p + 2u; !cons_dst_overwrote && k < n_ops; ++k) {
            const struct htp_op_desc * opk = &ops[k];
            for (uint32_t i = 0; i < HTP_OP_MAX_INPUTS; ++i) {
                const uint16_t si = opk->src[i];
                if (si != 0xffffu && si < n_tens &&
                    htp_vtcm_pin_ranges_overlap(t->data, t->size, tens[si].data, tens[si].size)) {
                    bad = true;
                    break;
                }
            }
            if (!bad && htp_vtcm_pin_op_is_coloc_swiglu(opk)) {
                uint64_t k_up_va = 0u;
                uint32_t k_up_sz = 0u;
                if (!htp_vtcm_pin_op_resolve_coloc_up(opk, tens, n_tens, NULL, &k_up_va, &k_up_sz) ||
                    htp_vtcm_pin_ranges_overlap(t->data, t->size, k_up_va, k_up_sz)) {
                    bad = true;
                }
            }
            if (bad) break;

            // Stop scanning if opk completely overwrites [t->data, t->data+t->size).
            bool overwritten = false;
            for (uint32_t i = 0; i < HTP_OP_MAX_OUTPUTS; ++i) {
                const uint16_t di = opk->dst[i];
                if (di != 0xffffu && di < n_tens &&
                    tens[di].data <= t->data &&
                    tens[di].data + (uint64_t) tens[di].size >= t->data + (uint64_t) t->size) {
                    overwritten = true;
                    break;
                }
            }
            if (overwritten) break;
        }
        if (bad) continue;

        used += pin_bytes;
        const size_t pin_off = alloc_top - used;
        struct htp_vtcm_pin_slot * sl = &out_bank->slots[out_bank->count++];
        sl->tens       = *t;
        sl->tens.data  = (uint64_t) (vtcm_base + pin_off);
        sl->tens.flags |= HTP_TENSOR_VTCM_PINNED;
        sl->ti         = ti;
        sl->dst_slot   = (uint8_t) d;
        sl->src_slot   = (uint8_t) found_s;
        sl->pin_bytes  = (uint32_t) pin_bytes;
    }

    out_bank->total_bytes = used;
    if (out_bank->count > 0) {
        out_bank->low_offset  = alloc_top - used;
        out_bank->high_offset = alloc_top;
    }
}

#ifdef __cplusplus
}
#endif

#endif // HTP_VTCM_PIN_H
