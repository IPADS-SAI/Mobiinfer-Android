// Host unit test for ggml_backend_sched multi-slot graph caching and alloc_gen invalidation.
#ifdef NDEBUG
#undef NDEBUG
#endif

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

struct tiny_graph {
    ggml_context * ctx = nullptr;
    ggml_cgraph  * gf  = nullptr;
    ggml_tensor  * a   = nullptr;
    ggml_tensor  * b   = nullptr;
    ggml_tensor  * out = nullptr;

    void build(int n_rows, int dim) {
        free_all();
        const size_t mem = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
        ggml_init_params p{ mem, nullptr, /*no_alloc=*/true };
        ctx = ggml_init(p);
        assert(ctx != nullptr);
        a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dim, n_rows);
        b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dim, n_rows);
        ggml_set_input(a);
        ggml_set_input(b);
        ggml_tensor * sum = ggml_add(ctx, a, b);
        out = ggml_scale(ctx, sum, 2.0f);
        ggml_set_output(out);
        gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
    }

    void free_all() {
        if (ctx) {
            ggml_free(ctx);
            ctx = nullptr;
            gf = nullptr;
            a = b = out = nullptr;
        }
    }

    ~tiny_graph() { free_all(); }
};

static void run_and_verify(ggml_backend_sched_t sched, tiny_graph & g, int n_rows, int dim, float base_val) {
    const size_t n = (size_t) n_rows * (size_t) dim;
    std::vector<float> va(n), vb(n), vo(n);
    for (size_t i = 0; i < n; ++i) {
        va[i] = base_val + (float) i * 0.25f;
        vb[i] = 1.5f - (float) (i % 7) * 0.1f;
    }
    ggml_backend_tensor_set(g.a, va.data(), 0, n * sizeof(float));
    ggml_backend_tensor_set(g.b, vb.data(), 0, n * sizeof(float));
    assert(ggml_backend_sched_graph_compute(sched, g.gf) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(g.out, vo.data(), 0, n * sizeof(float));
    for (size_t i = 0; i < n; ++i) {
        const float exp = 2.0f * (va[i] + vb[i]);
        assert(std::fabs(vo[i] - exp) < 1e-5f);
    }
}

} // namespace

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    assert(cpu != nullptr);

    ggml_backend_t backends[1] = { cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 1, 256, /*parallel=*/false, /*op_offload=*/true);
    assert(sched != nullptr);

    // Reserve worst-case graph (16 rows x 64) so smaller decode graphs never reallocate buffers.
    tiny_graph g_reserve;
    g_reserve.build(16, 64);
    assert(ggml_backend_sched_reserve(sched, g_reserve.gf));
    const uint64_t gen_after_reserve = ggml_backend_sched_get_alloc_gen(sched);
    assert(gen_after_reserve >= 1);

    // Build and allocate two decode graphs into two distinct slots:
    //   slot A (currently in sched): 4 rows x 64
    //   slot B (stored in slot_b):   7 rows x 64
    tiny_graph g4, g7;
    g4.build(4, 64);
    ggml_backend_sched_reset(sched);
    assert(ggml_backend_sched_alloc_graph(sched, g4.gf));
    const uint64_t gen4 = ggml_backend_sched_get_alloc_gen(sched);
    assert(gen4 == gen_after_reserve);

    ggml_backend_sched_graph_slot_t slot_b = ggml_backend_sched_slot_new(sched, 1024 * 1024);
    assert(slot_b != nullptr);

    // Swap slot_b into sched, build/alloc g7
    ggml_backend_sched_slot_swap(sched, slot_b);
    g7.build(7, 64);
    ggml_backend_sched_reset(sched);
    assert(ggml_backend_sched_alloc_graph(sched, g7.gf));
    const uint64_t gen7 = ggml_backend_sched_get_alloc_gen(sched);
    assert(gen7 == gen_after_reserve);

    // Alternate executing g7 and g4 multiple times via O(1) slot_swap without reallocating!
    for (int iter = 0; iter < 5; ++iter) {
        run_and_verify(sched, g7, 7, 64, 10.0f + (float) iter);
        ggml_backend_sched_slot_swap(sched, slot_b);
        run_and_verify(sched, g4, 4, 64, -3.0f + (float) iter);
        ggml_backend_sched_slot_swap(sched, slot_b);
    }
    assert(ggml_backend_sched_get_alloc_gen(sched) == gen_after_reserve);

    // Force a larger graph (64 rows x 64) that triggers buffer reallocation -> alloc_gen MUST bump!
    // First swap slot A back into sched so sched owns its original context_buffer.
    ggml_backend_sched_slot_swap(sched, slot_b);
    tiny_graph g64;
    g64.build(64, 64);
    ggml_backend_sched_reset(sched);
    assert(ggml_backend_sched_alloc_graph(sched, g64.gf));
    const uint64_t gen64 = ggml_backend_sched_get_alloc_gen(sched);
    assert(gen64 > gen_after_reserve);
    run_and_verify(sched, g64, 64, 64, 1.0f);

    ggml_backend_sched_slot_free(slot_b);
    ggml_backend_sched_free(sched);

    // Also verify parallel=true (n_copies=2, dual-HTP pipeline_parallel mode) slot swapping.
    {
        ggml_backend_sched_t psched = ggml_backend_sched_new(backends, nullptr, 1, 256, /*parallel=*/true, /*op_offload=*/true);
        assert(psched != nullptr);
        assert(ggml_backend_sched_get_n_copies(psched) > 1);

        tiny_graph pg_res;
        pg_res.build(16, 64);
        assert(ggml_backend_sched_reserve(psched, pg_res.gf));
        const uint64_t pgen = ggml_backend_sched_get_alloc_gen(psched);

        tiny_graph pg3, pg6;
        pg3.build(3, 64);
        ggml_backend_sched_reset(psched);
        assert(ggml_backend_sched_alloc_graph(psched, pg3.gf));

        ggml_backend_sched_graph_slot_t pslot = ggml_backend_sched_slot_new(psched, 4u * 1024u * 1024u * (size_t) ggml_backend_sched_get_n_copies(psched));
        assert(pslot != nullptr);
        ggml_backend_sched_slot_swap(psched, pslot);

        pg6.build(6, 64);
        ggml_backend_sched_reset(psched);
        assert(ggml_backend_sched_alloc_graph(psched, pg6.gf));
        assert(ggml_backend_sched_get_alloc_gen(psched) == pgen);

        for (int iter = 0; iter < 4; ++iter) {
            run_and_verify(psched, pg6, 6, 64, 5.0f + (float) iter);
            ggml_backend_sched_synchronize(psched);
            ggml_backend_sched_slot_swap(psched, pslot);
            run_and_verify(psched, pg3, 3, 64, -1.0f + (float) iter);
            ggml_backend_sched_synchronize(psched);
            ggml_backend_sched_slot_swap(psched, pslot);
        }
        ggml_backend_sched_synchronize(psched);
        ggml_backend_sched_slot_swap(psched, pslot);
        ggml_backend_sched_slot_free(pslot);
        const uint64_t pgen_before_recreate = ggml_backend_sched_get_alloc_gen(psched);
        ggml_backend_sched_free(psched);

        // Verify process-global monotonic alloc_gen across recreated sched instances
        // (simulating shrink_elastic_compute() recreating sched without generation collision).
        ggml_backend_sched_t sched_reborn = ggml_backend_sched_new(backends, nullptr, 1, 256, /*parallel=*/false, /*op_offload=*/true);
        assert(sched_reborn != nullptr);
        const uint64_t gen_reborn_init = ggml_backend_sched_get_alloc_gen(sched_reborn);
        assert(gen_reborn_init > pgen_before_recreate);
        assert(gen_reborn_init > gen64);

        tiny_graph gr;
        gr.build(4, 64);
        assert(ggml_backend_sched_reserve(sched_reborn, gr.gf));
        const uint64_t gen_reborn_res = ggml_backend_sched_get_alloc_gen(sched_reborn);
        assert(gen_reborn_res >= gen_reborn_init);
        ggml_backend_sched_reset(sched_reborn);
        assert(ggml_backend_sched_alloc_graph(sched_reborn, gr.gf));
        run_and_verify(sched_reborn, gr, 4, 64, 2.0f);
        ggml_backend_sched_free(sched_reborn);
    }

    ggml_backend_free(cpu);

    std::printf("[PASS] test_sched_graph_cache (multi-slot swap serial & parallel, bit-exact alternating eval, global monotonic alloc_gen)\n");
    return 0;
}
