// Host-side structural matcher test for the DiT attention projection chain.
// Builds the exact ggml op sequence produced by MiniMaxH3::Attention::forward
// (plus the apply_partial_rope tail chain and attention_ext k/v casts) and
// verifies that htp_dit_match_qk_chain accepts it and rejects broken variants.
// Compiled for the host against the locked ggml sources by the ImageGen CMake project.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include <algorithm>
#include <iterator>
#include <numeric>

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend-impl.h"
#include "model/adapter/lora.hpp"
#include "ggml_graph_cut.h"
#include "tensor_half_swap.h"
#include "ggml-impl.h"
#include "ggml-hexagon-dit-qk-chain.h"

#ifndef T_HEAD_DIM
#define T_HEAD_DIM 128
#endif
#ifndef T_N_HEADS
#define T_N_HEADS  2
#endif
#ifndef T_HALF
#define T_HALF     48
#endif
#define T_DIM      (T_HEAD_DIM * T_N_HEADS)
#define T_K        64
#define T_M        37
#define T_ROT      (2 * T_HALF)
#define T_TAIL     (T_HEAD_DIM - T_ROT)

struct built {
    struct ggml_context * ctx;
    struct ggml_cgraph  * gf;
    ggml_tensor * qkv;
    ggml_tensor * q_out;
    ggml_tensor * k_out;
    ggml_tensor * v_out;
    ggml_tensor * pe;
    ggml_tensor * w_q;
    ggml_tensor * w_k;
    int i_qkv;
    int sink_idx;
};

static ggml_tensor * slice0(ggml_context * ctx, ggml_tensor * x, int64_t start, int64_t end) {
    const int64_t ne0 = end - start;
    return ggml_view_4d(ctx, x, ne0, x->ne[1], x->ne[2], x->ne[3],
                        x->nb[1], x->nb[2], x->nb[3], (size_t) start * x->nb[0]);
}

static ggml_tensor * attn_layout(ggml_context * ctx, ggml_tensor * x) {
    x = ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
    return ggml_reshape_3d(ctx, x, x->ne[0], x->ne[1], x->ne[2] * x->ne[3]);
}

static ggml_tensor * partial_rope(ggml_context * ctx, ggml_tensor * x, ggml_tensor * pe, bool copy_slices) {
    const int64_t rot = pe->ne[2] * 2;
    auto rope_slice = [&](int64_t start, int64_t stop) {
        ggml_tensor * view = slice0(ctx, x, start, stop);
        return copy_slices ? ggml_cont(ctx, view) : view;
    };
    ggml_tensor * rotated = ggml_rope_apply_ex(ctx, rope_slice(0, rot), pe, false, GGML_TYPE_F32);
    if (rot == x->ne[0]) {
        return rotated;
    }
    ggml_tensor * tail = attn_layout(ctx, rope_slice(rot, x->ne[0]));
    return ggml_concat(ctx, rotated, tail, 0);
}

struct build_opts {
    bool cont_chunks = true;
    bool same_kv_scale = true;
    bool cut_pe_leaf = false;
    bool copy_rope_slices = false;
    float eps_q = 1e-5f;
    float eps_k = 1e-5f;
};

static bool build_graph(struct built & b, const struct build_opts & opt) {
    memset(&b, 0, sizeof(b));
    struct ggml_init_params params = {
        /*.mem_size   =*/ 256u * 1024u * 1024u,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    b.ctx = ggml_init(params);
    if (!b.ctx) return false;
    ggml_context * ctx = b.ctx;

    ggml_tensor * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T_K, 3 * T_DIM);
    ggml_tensor * act    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T_K, T_M);
    b.w_q = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, T_HEAD_DIM);
    b.w_k = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, T_HEAD_DIM);
    ggml_set_name(weight, "qkv_weight");
    ggml_set_name(act, "act");
    ggml_set_name(b.w_q, "q_norm.weight");
    ggml_set_name(b.w_k, "k_norm.weight");

    // pe producer chain: leaf -> SCALE -> reshape [2,2,half,m]. In the
    // graph-cut variant pe arrives as a rebound op-NONE leaf tensor (with the
    // output flag still set from the producer segment), as md uses.
    ggml_tensor * pe_leaf = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 4, T_HALF, T_M, 1);
    ggml_set_name(pe_leaf, "pe_leaf");
    if (opt.cut_pe_leaf) {
        b.pe = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 2, T_HALF, T_M);
        ggml_set_name(b.pe, "ggml_runner_cut:minimax_h3.rope_pe|rope|");
        ggml_set_output(b.pe);
    } else {
        ggml_tensor * pe_flat = ggml_scale(ctx, pe_leaf, 1.0f);
        b.pe = ggml_reshape_4d(ctx, pe_flat, 2, 2, T_HALF, T_M);
    }

    b.qkv = ggml_mul_mat(ctx, weight, act);
    ggml_tensor * chunks[3];
    ggml_tensor * q = nullptr;
    ggml_tensor * k = nullptr;
    ggml_tensor * v = nullptr;
    for (int s = 0; s < 3; ++s) {
        if (opt.cont_chunks) {
            ggml_tensor * cv = ggml_view_4d(ctx, b.qkv, T_DIM, T_M, 1, 1,
                                            b.qkv->nb[1], b.qkv->nb[2], b.qkv->nb[3],
                                            (size_t) s * T_DIM * sizeof(float));
            chunks[s] = ggml_cont(ctx, cv);
        } else {
            // MOSS-style direct per-head view of qkv (no chunk CONT).
            chunks[s] = ggml_view_4d(ctx, b.qkv, T_HEAD_DIM, T_N_HEADS, T_M, 1,
                                     T_HEAD_DIM * sizeof(float), b.qkv->nb[1], b.qkv->nb[2],
                                     (size_t) s * T_DIM * sizeof(float));
        }
    }
    if (opt.cont_chunks) {
        q = ggml_reshape_4d(ctx, chunks[0], T_HEAD_DIM, T_N_HEADS, T_M, 1);
        k = ggml_reshape_4d(ctx, chunks[1], T_HEAD_DIM, T_N_HEADS, T_M, 1);
        v = ggml_reshape_4d(ctx, chunks[2], T_HEAD_DIM, T_N_HEADS, T_M, 1);
    } else {
        q = chunks[0];
        k = chunks[1];
        v = ggml_cont(ctx, chunks[2]);
    }

    q = ggml_mul_inplace(ctx, ggml_rms_norm(ctx, q, opt.eps_q), b.w_q);
    k = ggml_mul_inplace(ctx, ggml_rms_norm(ctx, k, opt.eps_k), b.w_k);

    q = partial_rope(ctx, q, b.pe, opt.copy_rope_slices);
    k = partial_rope(ctx, k, b.pe, opt.copy_rope_slices);
    b.q_out = q;

    const float kv_scale = 1.0f / 128.0f;
    k = ggml_scale(ctx, k, kv_scale);
    k = ggml_cast(ctx, k, GGML_TYPE_F16);
    b.k_out = k;

    v = ggml_scale(ctx, v, opt.same_kv_scale ? kv_scale : (1.0f / 64.0f));
    v = ggml_permute(ctx, v, 0, 2, 1, 3);
    v = ggml_cast(ctx, v, GGML_TYPE_F16);
    b.v_out = v;
    v = ggml_reshape_3d(ctx, v, v->ne[0], v->ne[1], v->ne[2]);

    ggml_tensor * sink = ggml_flash_attn_ext(ctx, q, k, v, nullptr, 1.0f / sqrtf((float) T_HEAD_DIM), 0.0f, 0.0f);
    b.gf = ggml_new_graph_custom(ctx, 4096, false);
    ggml_build_forward_expand(b.gf, sink);
    b.i_qkv = htp_dit_find_producer(b.gf, b.qkv);
    b.sink_idx = htp_dit_find_producer(b.gf, sink);
    return b.i_qkv >= 0 && b.sink_idx > b.i_qkv;
}


static int failures = 0;

static void check(bool passed, const char * description) {
    if (!passed) {
        ++failures;
    }
    printf("%s: %s\n", passed ? "PASS" : "FAIL", description);
}

static void expect_match(const char * description, const build_opts & options, bool expected) {
    struct built graph;
    if (!build_graph(graph, options)) {
        check(false, "could not build QK fixture");
        ggml_free(graph.ctx);
        return;
    }
    htp_dit_qk_chain match{};
    const bool matched = htp_dit_match_qk_chain(graph.gf, graph.i_qkv, match);
    check(matched == expected, description);
    if (matched) {
        check(match.dim == T_DIM && match.head_dim == T_HEAD_DIM &&
              match.n_heads == T_N_HEADS && match.m == T_M && match.half_dim == T_HALF,
              "matched dimensions");
        check(match.q_out == graph.q_out && match.k_out == graph.k_out &&
              match.v_out == graph.v_out && match.j_last > graph.i_qkv &&
              match.j_last < graph.sink_idx, "matched outputs and placement");
    }
    ggml_free(graph.ctx);
}


static void check_cut_cache() {
    auto * backend = ggml_backend_cpu_init();
    auto * ctx = ggml_init({256 * 1024, nullptr, true});
    if (backend == nullptr || ctx == nullptr) {
        check(false, "could not create cut-plan fixture");
        ggml_free(ctx);
        ggml_backend_free(backend);
        return;
    }

    auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 8);
    auto * first_weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 32);
    auto * second_weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 32);
    auto * tail_weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 32);
    ggml_set_name(input, "input");
    ggml_set_name(first_weight, "first.weight");
    ggml_set_name(second_weight, "second.weight");
    ggml_set_name(tail_weight, "tail.weight");
    ggml_set_input(input);

    namespace cuts = sd::ggml_graph_cut;
    auto * first = ggml_mul_mat(ctx, first_weight, input);
    cuts::mark_graph_cut(first, "test.first", "hidden");
    ggml_set_output(first);
    auto * second = ggml_mul_mat(ctx, second_weight, first);
    cuts::mark_graph_cut(second, "test.second", "hidden");
    auto * tail = ggml_mul_mat(ctx, tail_weight, second);
    auto * graph = ggml_new_graph_custom(ctx, 64, false);
    ggml_set_output(tail);
    ggml_build_forward_expand(graph, tail);

    constexpr size_t small_budget = 512 * 1024 * 1024;
    constexpr size_t large_budget = 1024 * 1024 * 1024;
    const std::unordered_set<const ggml_tensor *> params{first_weight, second_weight, tail_weight};
    cuts::PlanCache cache{};
    const auto & small = cuts::resolve_plan(backend, graph, &cache, params, "cut budget test", small_budget, false);
    const auto & large = cuts::resolve_plan(backend, graph, &cache, params, "cut budget test", large_budget, false);
    const auto & prefetch = cuts::resolve_plan(backend, graph, &cache, params, "cut budget test", large_budget, true);
    check(small.valid && small.segments.size() >= 2, "small budget preserves graph cuts");
    check(large.valid && large.segments.size() == 2 && large.segments.size() < small.segments.size(),
          "ample budget coalesces graph cuts and retains segmented execution");
    const int exposed = htp_dit_find_producer(graph, first);
    bool has_exposed_output = false;
    for (const auto & segment : large.segments) {
        has_exposed_output |= std::find(segment.output_node_indices.begin(),
                                        segment.output_node_indices.end(), exposed) !=
                              segment.output_node_indices.end();
    }
    check(has_exposed_output, "coalescing keeps a graph cut exposed as an output");
    check(prefetch.valid && prefetch.prefetch_reserved && &prefetch != &large,
          "prefetch reservation is part of the cut-plan cache key");
    check(&cuts::resolve_plan(backend, graph, &cache, params, "cut budget test", small_budget, false) == &small,
          "budget-specific plan is reused");

    ggml_free(ctx);
    ggml_backend_free(backend);
}

static void check_half_swap() {
    struct AlignedBytes {
        alignas(uint64_t) uint8_t bytes[24];
    } aligned{};
    std::iota(aligned.bytes, aligned.bytes + 24, uint8_t{0});

    swap_tensor_buffer_halves(aligned.bytes, 16);
    check(aligned.bytes[0] == 8 && aligned.bytes[7] == 15 &&
          aligned.bytes[8] == 0 && aligned.bytes[15] == 7 &&
          aligned.bytes[16] == 16, "aligned half swap preserves bytes outside the operand");
    swap_tensor_buffer_halves(aligned.bytes, 16);

    swap_tensor_buffer_halves(aligned.bytes + 1, 6);
    const uint8_t swapped[]{0, 4, 5, 6, 1, 2, 3, 7};
    check(std::equal(std::begin(swapped), std::end(swapped), aligned.bytes),
          "unaligned half swap preserves byte order within each half");
    swap_tensor_buffer_halves(aligned.bytes + 1, 7);
    check(std::equal(std::begin(swapped), std::end(swapped), aligned.bytes),
          "odd-sized buffer is left intact");
}


static void check_lora_linear() {
    auto * cpu = ggml_backend_cpu_init();
    auto * ctx = ggml_init({1024 * 1024, nullptr, false});
    if (cpu == nullptr || ctx == nullptr) {
        check(false, "could not create LoRA fixture");
        ggml_free(ctx);
        ggml_backend_free(cpu);
        return;
    }
    // Select the HTP graph-building branch and execute the resulting graph on CPU.
    auto device = *ggml_backend_get_device(cpu);
    device.iface.get_name = [](ggml_backend_dev_t) { return "HTP0"; };
    auto htp = *cpu;
    htp.device = &device;

    auto tensor = [&](int64_t columns, int64_t rows, std::initializer_list<float> values) {
        auto * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, columns, rows);
        std::copy(values.begin(), values.end(), static_cast<float *>(t->data));
        return t;
    };
    auto * input = tensor(2, 1, {2.0f, 4.0f});
    auto * weight = tensor(2, 2, {1.0f, 0.0f, 0.0f, 1.0f});
    auto * down = tensor(2, 1, {1.0f, 0.5f});
    auto * up = tensor(1, 2, {0.5f, 1.0f});

    {
        auto lora = std::make_shared<LoraModel>("linear-fixture", cpu, cpu, nullptr, 0, VERSION_COUNT);
        lora->lora_tensors["lora.fixture.weight.lora_down"] = down;
        lora->lora_tensors["lora.fixture.weight.lora_up"] = up;
        MultiLoraAdapter adapter({lora});
        check(lora->linear_raw_out_eligible("fixture.weight"), "unit LoRA scale permits raw output");
        down->ne[0] = 0;
        check(!lora->linear_raw_out_eligible("fixture.weight"), "zero LoRA rank falls back");
        down->ne[0] = 2;

        WeightAdapter::ForwardParams params{};
        params.op_type = WeightAdapter::ForwardParams::op_type_t::OP_LINEAR;
        auto check_output = [&](float expected_0, float expected_1, const char * description) {
            auto * output = adapter.forward_with_lora(ctx, &htp, input, weight, nullptr, "fixture.", params);
            auto * graph = ggml_new_graph_custom(ctx, 128, false);
            ggml_build_forward_expand(graph, output);
            const auto status = ggml_graph_compute_with_ctx(ctx, graph, 1);
            const auto * actual = static_cast<const float *>(output->data);
            check(status == GGML_STATUS_SUCCESS && actual[0] == expected_0 && actual[1] == expected_1,
                  description);
        };
        check_output(4.0f, 8.0f, "raw linear path retains the LoRA update");

        lora->multiplier = 0.5f;
        check(lora->get_out_diff(ctx, &htp, input, weight, params, "fixture.weight", input, true) == nullptr,
              "raw LoRA path declines non-unit scale");
        check_output(3.0f, 6.0f, "scaled linear fallback retains the LoRA update");
    }

    ggml_free(ctx);
    ggml_backend_free(cpu);
}

int main() {
    check_lora_linear();
    check_cut_cache();
    check_half_swap();
    expect_match("direct partial RoPE views", {}, true);

    build_opts options{};
    options.copy_rope_slices = true;
    expect_match("contiguous partial RoPE copies", options, true);
    options = {};
    options.cut_pe_leaf = true;
    expect_match("rebound graph-cut leaf", options, true);
    options = {};
    options.cont_chunks = false;
    expect_match("unfused QKV chunk views fall back", options, false);
    options = {};
    options.same_kv_scale = false;
    expect_match("different K and V scales fall back", options, false);
    options = {};
    options.eps_q = 1e-6f;
    expect_match("different Q and K epsilons fall back", options, false);

    struct built graph;
    if (!build_graph(graph, {})) {
        check(false, "could not build QK liveness fixture");
        ggml_free(graph.ctx);
        return 1;
    }
    htp_dit_qk_chain match{};
    ggml_set_output(graph.qkv);
    check(!htp_dit_match_qk_chain(graph.gf, graph.i_qkv, match), "exported QKV falls back");
    graph.qkv->flags &= ~GGML_TENSOR_FLAG_OUTPUT;
    auto * side = ggml_scale(graph.ctx, graph.qkv, 0.5f);
    ggml_build_forward_expand(graph.gf, side);
    check(!htp_dit_match_qk_chain(graph.gf, graph.i_qkv, match), "additional QKV consumer falls back");
    ggml_free(graph.ctx);

    return failures == 0 ? 0 : 1;
}
