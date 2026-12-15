#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdio>

int main() {
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!cpu) {
        fprintf(stderr, "Skipping: CPU backend unavailable\n");
        return 77;
    }

    ggml_context * ctx = ggml_init({ 1024 * 1024, nullptr, true });
    ggml_tensor * experts = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, 1, 2);
    ggml_tensor * input   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, 1, 2);
    ggml_tensor * ids_a   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 2);
    ggml_tensor * ids_b   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 2);

    // Mirror split prefill. Phase B must leave the rows computed by A untouched.
    ggml_tensor * a = ggml_mul_mat_id(ctx, experts, input, ids_a);
    a->op_params[0] = 1;
    ggml_tensor * b = ggml_mul_mat_id_inplace(ctx, experts, input, ids_b, a);
    ggml_cgraph * graph = ggml_new_graph_custom(ctx, 16, false);
    ggml_build_forward_expand(graph, a);
    ggml_build_forward_expand(graph, b);

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    GGML_ASSERT(buffer);
    const float weights[]   = { 2, 0, 0, 3 };
    const float tokens[]    = { 1, 2, 3, 4 };
    const int32_t first[]   = { 0, -1, -1, 1 };
    const int32_t second[]  = { -1, 1, 0, -1 };
    ggml_backend_tensor_set(experts, weights, 0, sizeof(weights));
    ggml_backend_tensor_set(input, tokens, 0, sizeof(tokens));
    ggml_backend_tensor_set(ids_a, first, 0, sizeof(first));
    ggml_backend_tensor_set(ids_b, second, 0, sizeof(second));

    bool ok = ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS;
    if (ok) {
        const float expected[] = { 2, 6, 6, 12 };
        float actual[4];
        ggml_backend_tensor_get(b, actual, 0, sizeof(actual));
        for (int i = 0; i < 4; ++i) {
            if (actual[i] != expected[i]) {
                fprintf(stderr, "row %d: got %g, expected %g\n", i, actual[i], expected[i]);
                ok = false;
            }
        }
    }

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(cpu);
    return ok ? 0 : 1;
}
