#include "ggml.h"
#include "ggml-cpu.h"
#include "htp-fusion-dspark.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

int main() {
    constexpr int width = 64;
    constexpr int blocks = 7;
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::nanf("0x123");
    const float logits[blocks][4] = {
        { -9.f, -2.f, -2.f, -8.f },
        { -0.f, +0.f, -8.f, -9.f },
        {  nan, -2.f, -3.f, -8.f },
        { -inf,  inf,  inf,  nan },
        { -inf, -inf, -inf, -inf },
        {  nan,  nan,  nan,  nan },
        {  inf, -3.f, -9.f, -9.f },
    };
    const int expected_index[blocks] = { 1, 0, 1, 1, 0, 0, 1 };

    ggml_context * ctx = ggml_init({ 1024 * 1024, nullptr, false });
    GGML_ASSERT(ctx);
    auto * storage = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, blocks * 3);
    auto * base = ggml_view_2d(ctx, storage, width, blocks, storage->nb[1] * 3, storage->nb[1]);
    auto * bias = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, blocks);
    ggml_set_input(storage);
    ggml_set_input(bias);
    for (int r = 0; r < blocks; ++r) {
        auto * x = reinterpret_cast<float *>(static_cast<char *>(base->data) + r * base->nb[1]);
        auto * y = static_cast<float *>(bias->data) + r * width;
        for (int i = 0; i < width; ++i) {
            x[i] = i < 4 ? logits[r][i] : logits[r][3];
            y[i] = -0.f;
        }
        if (r == 6) y[0] = -inf;
    }
    auto * sum       = ggml_add(ctx, base, bias);
    auto * index     = ggml_argmax(ctx, sum);
    auto * rows      = ggml_reshape_3d(ctx, sum, 1, width, blocks);
    auto * index_2d  = ggml_reshape_2d(ctx, index, 1, blocks);
    auto * gather    = ggml_get_rows(ctx, rows, index_2d);
    auto * graph     = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, gather);
    const int start = ggml_graph_n_nodes(graph) - HTP_DSPARK_WINNER_NODES;
    ggml_cgraph split = *graph;
    split.nodes += start;
    split.n_nodes -= start;

    GGML_ASSERT(htp_match_dspark_winner(&split, 0));
    GGML_ASSERT(!htp_match_dspark_winner(graph, start + 1));

    GGML_ASSERT(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS);
    const auto * indices = static_cast<const int32_t *>(index->data);
    const auto * values  = static_cast<const float *>(gather->data);
    for (int r = 0; r < blocks; ++r) {
        GGML_ASSERT(indices[r] == expected_index[r]);
        const auto * sum_row = static_cast<const float *>(sum->data) + r * width;
        GGML_ASSERT(std::memcmp(&values[r], &sum_row[indices[r]], sizeof(float)) == 0);
    }
    GGML_ASSERT(std::signbit(values[1]) && std::isnan(values[5]));

    auto check_flag = [&](ggml_tensor * t, int flag) {
        t->flags |= flag;
        GGML_ASSERT(!htp_match_dspark_winner(&split, 0));
        t->flags &= ~flag;
    };
    check_flag(sum, GGML_TENSOR_FLAG_OUTPUT);
    check_flag(rows, GGML_TENSOR_FLAG_OUTPUT);
    check_flag(sum, GGML_TENSOR_FLAG_PARAM);
    base->nb[1] += sizeof(float);
    GGML_ASSERT(!htp_match_dspark_winner(&split, 0));
    base->nb[1] -= sizeof(float);

    // A later consumer, including across a backend split, keeps the sum live.
    ggml_build_forward_expand(graph, ggml_sum(ctx, sum));
    GGML_ASSERT(!htp_match_dspark_winner(&split, 0));

    ggml_free(ctx);
    std::printf("DSpark shortlist winner: %d CPU cases and 6 matcher guards passed\n", blocks);
}
