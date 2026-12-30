#ifndef HTP_FUSION_DSPARK_H
#define HTP_FUSION_DSPARK_H

#include "ggml-impl.h"

constexpr int HTP_DSPARK_WINNER_NODES = 5;

static inline bool htp_match_dspark_winner(const ggml_cgraph * graph, int i) {
    constexpr ggml_op ops[HTP_DSPARK_WINNER_NODES] = {
        GGML_OP_ADD, GGML_OP_RESHAPE, GGML_OP_ARGMAX, GGML_OP_RESHAPE, GGML_OP_GET_ROWS,
    };
    const int outputs[] = { i + 2, i + 4 };
    if (!ggml_can_fuse_subgraph(graph, i, HTP_DSPARK_WINNER_NODES, ops, outputs, 2)) {
        return false;
    }

    const auto * sum       = graph->nodes[i];
    const auto * rows      = graph->nodes[i + 1];
    const auto * index     = graph->nodes[i + 2];
    const auto * index_2d  = graph->nodes[i + 3];
    const auto * logit     = graph->nodes[i + 4];
    const auto * base      = sum->src[0];
    const auto * bias      = sum->src[1];
    const int64_t width    = sum->ne[0];
    const int64_t blocks   = sum->ne[1];

    // Full aligned HVX vectors preserve the vector path of the standalone ARGMAX.
    if (!base || !bias || width < 32 || width % 32 != 0 || blocks < 1 || !ggml_is_matrix(sum) ||
        sum->type != GGML_TYPE_F32 || sum->view_src || !ggml_is_contiguous(sum) ||
        index->type != GGML_TYPE_I32 || index->view_src || !ggml_is_contiguous(index) ||
        logit->type != GGML_TYPE_F32 || logit->view_src || !ggml_is_contiguous(logit)) {
        return false;
    }

    // A position view may skip the other draft positions between block rows.
    if (base->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(base, sum) || !ggml_are_same_shape(bias, sum) ||
        base->nb[0] != sizeof(float) || base->nb[1] < sum->nb[1] || base->nb[1] % 128 != 0 ||
        !ggml_is_contiguous(bias)) {
        return false;
    }

    return sum->flags == GGML_TENSOR_FLAG_COMPUTE && rows->flags == GGML_TENSOR_FLAG_COMPUTE &&
           index_2d->flags == GGML_TENSOR_FLAG_COMPUTE &&
           rows->src[0] == sum && rows->view_src == sum && rows->view_offs == 0 &&
           rows->type == GGML_TYPE_F32 && ggml_is_contiguous(rows) &&
           rows->ne[0] == 1 && rows->ne[1] == width && rows->ne[2] == blocks && rows->ne[3] == 1 &&
           index->src[0] == sum && ggml_is_vector(index) && index->ne[0] == blocks &&
           index_2d->src[0] == index && index_2d->view_src == index && index_2d->view_offs == 0 &&
           index_2d->type == GGML_TYPE_I32 && ggml_is_contiguous(index_2d) &&
           index_2d->ne[0] == 1 && index_2d->ne[1] == blocks && ggml_is_matrix(index_2d) &&
           logit->src[0] == rows && logit->src[1] == index_2d &&
           logit->ne[0] == 1 && logit->ne[1] == 1 && logit->ne[2] == blocks && logit->ne[3] == 1;
}

#endif // HTP_FUSION_DSPARK_H
