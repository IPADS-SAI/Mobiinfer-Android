#ifndef HTP_KPARAMS_INTERNAL_H
#define HTP_KPARAMS_INTERNAL_H

#include "htp-kparams.h"

// Private cross-TU declarations shared among htp-kparams*.cpp translation units.
// Not part of the public htp-kparams.h interface.

// ---- Matrix multiplication planners (htp-kparams-mm.cpp) ----

bool htp_matmul_check_types(
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst
);

bool htp_kparams_solve_matmul_impl(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    const size_t src2_row_size,
    const size_t src2_size,
    struct htp_mm_kernel_params * kparams
);

bool htp_kparams_solve_matmul(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_mm_kernel_params * kparams
);

// ---- Attention, recurrence, sequence, indexing, and routing planners (htp-kparams-attn.cpp) ----

bool htp_kparams_solve_flash_attn(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_fa_kernel_params * kparams
);

bool htp_kparams_solve_gated_delta_net(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_gdn_kernel_params * kparams
);

bool htp_kparams_solve_get_rows(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_get_rows_kernel_params * kparams
);

bool htp_kparams_solve_set_rows(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_set_rows_kernel_params * kparams
);

bool htp_kparams_solve_softmax(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_softmax_kernel_params * kparams
);

bool htp_kparams_solve_rope(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_rope_kernel_params * kparams
);

bool htp_kparams_solve_ssm_conv(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_ssm_conv_kernel_params * kparams
);

bool htp_kparams_solve_sort(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_sort_kernel_params * kparams
);

bool htp_kparams_solve_top_k_mask_op(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_top_k_mask_kernel_params * kparams
);

bool htp_lightning_indexer_can_collapse(
    const struct ggml_tensor * q,
    const struct ggml_tensor * k,
    const struct ggml_tensor * w,
    const struct ggml_tensor * m,
    const struct ggml_tensor * dst
);

void htp_lightning_indexer_collapse_tensors(
    const struct ggml_tensor * q,
    const struct ggml_tensor * k,
    const struct ggml_tensor * w,
    const struct ggml_tensor * m,
    const struct ggml_tensor * dst,
    struct ggml_tensor * q_c,
    struct ggml_tensor * k_c,
    struct ggml_tensor * w_c,
    struct ggml_tensor * m_c,
    struct ggml_tensor * dst_c
);

bool htp_kparams_solve_lightning_indexer_impl(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * q,
    const struct ggml_tensor * k,
    const struct ggml_tensor * w,
    const struct ggml_tensor * m,
    const struct ggml_tensor * op,
    uint8_t flags,
    struct htp_lid_kernel_params * kparams
);

bool htp_kparams_solve_lightning_indexer(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_lid_kernel_params * kparams
);

// ---- Convolution, spatial, and tensor-layout planners (htp-kparams-conv.cpp) ----

bool htp_kparams_solve_pool_2d(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_pool_2d_kernel_params * kparams
);

bool htp_kparams_solve_concat(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_concat_kernel_params * kparams
);

bool htp_kparams_solve_cpy(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_copy_kernel_params * kparams
);

bool htp_kparams_solve_im2col(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_im2col_kernel_params * kparams
);

bool htp_kparams_solve_im2col_3d(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_im2col_kernel_params * kparams
);

bool htp_kparams_solve_pad(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_pad_kernel_params * kparams
);

bool htp_kparams_solve_conv2d(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_conv2d_kernel_params * kparams
);

bool htp_kparams_solve_conv2d_dw(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_conv2d_dw_kernel_params * kparams
);

bool htp_kparams_solve_conv3d(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_conv2d_kernel_params * kparams
);

#endif // HTP_KPARAMS_INTERNAL_H
