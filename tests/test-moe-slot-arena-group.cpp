// Unit tests for PR #976 multi-layer arena_group_ranges invariants in
// llama_moe_slot_runtime::impl (when ownership_group == 1 on 32-bit VMEM
// devices while LLAMA_MOE_OWNERSHIP_MAX_MIB packs multiple layers per group).
//
// Exercises the real llama_moe_slot_runtime::impl methods directly under ASan/UBSan:
//   1. plan_arena_groups() packing & k8_reclaim / has_k8_split exclusion
//   2. layer_to_group(il), group_begin(g), group_end(g) across non-uniform ranges + OOB
//   3. P1-1: pool_enabled() disabled when arena_group_ranges is active &
//            publish_pressure_layers() writes valid layer_arena[il] (< n_arena_groups)
//            with zero OOB on window_arenas
//   4. P1-2: collect_resize_rebuild_groups() resolves layer_arena[il] < 0 via
//            layer_to_group(il) and expands sibling layers without OOB group indices
//   5. P1-3: init_k8_reclaim() rejects non-empty arena_group_ranges fail-closed
//            before indexing window_arenas[il] (zero OOB under ASan)

#include "llama-moe-slot-impl.h"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <set>
#include <stdexcept>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __func__, __LINE__, #cond); \
        std::abort(); \
    } \
} while (false)

struct llama_moe_slot_test_access {
    using impl_t        = llama_moe_slot_runtime::impl;
    using staged_layers = llama_moe_slot_runtime::impl::staged_layers;
    using arena_set     = llama_moe_slot_runtime::impl::arena_set;

    struct dummy_model final : llama_model {
        explicit dummy_model(const llama_model_params & params) : llama_model(params) {}
        void load_stats(llama_model_loader &) override {}
        void load_hparams(llama_model_loader &) override {}
        void load_vocab(llama_model_loader &) override {}
        bool load_tensors(llama_model_loader &) override { return true; }
        void load_arch_hparams(llama_model_loader &) override {}
        void load_arch_tensors(llama_model_loader &) override {}
        std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params &) const override {
            return nullptr;
        }
    };

    struct synthetic_model_fixture {
        dummy_model model;
        ggml_context * ctx = nullptr;

        explicit synthetic_model_fixture(size_t n_layers) : model(llama_model_default_params()) {
            model.layers.resize(n_layers);
            model.hparams.n_layer = (uint32_t) n_layers;
            model.hparams.n_expert = 16;
            model.hparams.n_expert_used = 2;

            ggml_init_params gp = {
                /* mem_size   = */ ggml_tensor_overhead() * (n_layers + 4),
                /* mem_buffer = */ nullptr,
                /* no_alloc   = */ true,
            };
            ctx = ggml_init(gp);
            CHECK(ctx != nullptr);
        }

        // Attach a synthetic ffn_gate_exps header with exact MiB per slot (no buffer needed
        // for plan_arena_groups / layer_window_bytes_per_slot).
        void set_layer_slot_mib(size_t il, int64_t mib_per_slot) {
            CHECK(il < model.layers.size());
            // 1 MiB in F32 = 256 * 1024 floats = 1024 * 256.
            ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1024, 256 * mib_per_slot, 8);
            CHECK(t != nullptr);
            model.layers[il].ffn_gate_exps = t;
        }

        ~synthetic_model_fixture() {
            if (ctx) {
                ggml_free(ctx);
            }
        }
    };

    static void test_plan_arena_groups_and_exclusions() {
        constexpr size_t N = 10;
        synthetic_model_fixture fix(N);
        // Construct runtime BEFORE attaching fake tensors so impl ctor does not try to bind them.
        impl_t rt(fix.model);

        // Non-uniform per-slot sizes (in MiB), with layer_width = 10 slots each:
        // L0..L2: 10*10=100, 12*10=120, 15*10=150 -> sum 370 MiB <= 400 -> group 0: [0, 3)
        // L3:     26*10=260                       -> 260 alone (260+200>400) -> group 1: [3, 4)
        // L4..L5: 20*10=200, 18*10=180            -> sum 380 <= 400 -> group 2: [4, 6)
        // L6:     50*10=500 (>400 single layer)   -> group 3: [6, 7)
        // L7:     disabled (0 MiB), L8..L9: 100+100 -> group 4: [7, 10)
        const int64_t slot_mib[N] = { 10, 12, 15, 26, 20, 18, 50, 99, 10, 10 };
        rt.layer_width.assign(N, 10);
        for (size_t il = 0; il < N; ++il) {
            fix.set_layer_slot_mib(il, slot_mib[il]);
            rt.layers[il].enabled = (il != 7);
        }

        // 32-bit VMEM default: ownership_group == 1 (unset), ownership_max_mib == 400
        rt.ownership_group = 1;
        rt.env.ownership_group_present = false;
        rt.env.ownership_group = 0;
        rt.env.ownership_max_mib = 400;
        rt.chunk_paging = false;
        rt.fixedva_layers.clear();
        rt.env.k8_view = false;
        rt.env.k8_reclaim = false;
        rt.k8_split_layers.assign(N, 0);

        rt.plan_arena_groups();
        CHECK(rt.n_arena_groups == 5);
        CHECK(rt.arena_group_ranges.size() == 5);
        CHECK(rt.group_begin(0) == 0 && rt.group_end(0) == 3);
        CHECK(rt.group_begin(1) == 3 && rt.group_end(1) == 4);
        CHECK(rt.group_begin(2) == 4 && rt.group_end(2) == 6);
        CHECK(rt.group_begin(3) == 6 && rt.group_end(3) == 7);
        CHECK(rt.group_begin(4) == 7 && rt.group_end(4) == 10);
        // OOB / negative group bounds must return model.layers.size() (0-iteration loops)
        CHECK(rt.group_begin(-1) == N && rt.group_end(-1) == N);
        CHECK(rt.group_begin(5) == N && rt.group_end(5) == N);

        // layer_to_group across all layers + OOB
        const int32_t expected_grp[N] = { 0, 0, 0, 1, 2, 2, 3, 4, 4, 4 };
        for (size_t il = 0; il < N; ++il) {
            CHECK(rt.layer_to_group(il) == expected_grp[il]);
        }
        CHECK(rt.layer_to_group(N) == -1);
        CHECK(rt.layer_to_group(999) == -1);

        // P1-3 exclusion 1: env.k8_reclaim disables arena_group_ranges (keeps 1:1 per-layer)
        rt.env.k8_reclaim = true;
        rt.plan_arena_groups();
        CHECK(rt.arena_group_ranges.empty());
        CHECK(rt.n_arena_groups == (int32_t) N);
        for (size_t il = 0; il < N; ++il) {
            CHECK(rt.layer_to_group(il) == (int32_t) il);
        }

        // P1-3 exclusion 2: has_k8_split() disables arena_group_ranges
        rt.env.k8_reclaim = false;
        rt.k8_split_layers[3] = 1;
        CHECK(rt.has_k8_split());
        rt.plan_arena_groups();
        CHECK(rt.arena_group_ranges.empty());
        CHECK(rt.n_arena_groups == (int32_t) N);
    }

    static void test_p1_1_pool_disabled_and_publish_pressure_layers() {
        using llama_moe_detail::moe_window_arena;
        constexpr size_t N = 12;
        synthetic_model_fixture fix(N);
        impl_t rt(fix.model);

        rt.ownership_group = 1;
        rt.env.slab_pool = true;
        rt.env.slab_fallback_w = 16;
        rt.prefetch_slots = 4;
        rt.layer_width.assign(N, 64);
        rt.layer_arena.assign(N, -1);
        rt.layer_generation.assign(N, 0);
        for (size_t il = 0; il < N; ++il) {
            rt.layers[il].enabled = true;
        }

        // Without arena_group_ranges, pool_enabled() is true for ownership_group == 1
        rt.arena_group_ranges.clear();
        CHECK(rt.pool_enabled());

        // With multi-layer arena_group_ranges active, pool_enabled() MUST be false
        // so release_pool/restore_pool never index window_arenas[il] OOB.
        rt.arena_group_ranges = { {0, 3}, {3, 5}, {5, 9}, {9, 12} };
        rt.n_arena_groups = 4;
        rt.window_arenas.clear();
        rt.window_arenas.resize(4);
        CHECK(!rt.pool_enabled());
        CHECK(rt.release_pool(1024) == 0);
        CHECK(rt.restore_pool(1024) == 0);

        // publish_pressure_layers(..., to_pool=false) restoring group 2 ([5,9)) and group 3 ([9,12))
        // must populate layer_arena[il] with layer_to_group(il) (2 and 3), NOT il/1 (5..11)!
        staged_layers staged;
        for (size_t il = 5; il < 12; ++il) {
            staged[il].prepare(64, 16);
        }
        arena_set arenas;
        arenas[2] = std::make_unique<moe_window_arena>();
        arenas[3] = std::make_unique<moe_window_arena>();
        std::vector<int32_t> widths(N, 64);

        rt.publish_pressure_layers(staged, arenas, widths, /*to_pool=*/false);
        CHECK(rt.window_arenas.size() == 4);
        CHECK(rt.window_arenas[2] != nullptr);
        CHECK(rt.window_arenas[3] != nullptr);
        for (size_t il = 5; il < 9; ++il) {
            CHECK(rt.layer_arena[il] == 2);
            CHECK(rt.layer_arena[il] < rt.n_arena_groups);
            CHECK(rt.layer_generation[il] == 1);
        }
        for (size_t il = 9; il < 12; ++il) {
            CHECK(rt.layer_arena[il] == 3);
            CHECK(rt.layer_arena[il] < rt.n_arena_groups);
            CHECK(rt.layer_generation[il] == 1);
        }

        // Also verify to_pool=true with an out-of-range group key cannot OOB window_arenas
        staged_layers empty_staged;
        arena_set oob_arenas;
        oob_arenas[-1] = std::make_unique<moe_window_arena>();
        oob_arenas[99] = std::make_unique<moe_window_arena>();
        rt.publish_pressure_layers(empty_staged, oob_arenas, widths, /*to_pool=*/true);
        CHECK(rt.window_arenas.size() == 4);
    }

    static void test_p1_2_resize_rebuild_groups_fallback() {
        constexpr size_t N = 12;
        synthetic_model_fixture fix(N);
        impl_t rt(fix.model);

        // 4 non-uniform groups with ownership_group == 1 (32-bit VMEM + max_mib)
        rt.ownership_group = 1;
        rt.arena_group_ranges = { {0, 3}, {3, 5}, {5, 9}, {9, 12} };
        rt.n_arena_groups = 4;
        rt.layer_arena.assign(N, -1);
        for (size_t il = 0; il < N; ++il) {
            rt.layers[il].enabled = true;
            rt.layer_arena[il] = rt.layer_to_group(il);
        }

        // Simulate group 2 ([5,9)) previously released (layer_arena == -1 for L6 and L7)
        // and only L7 marked affected during resize_decode_window_layers().
        rt.layer_arena[6] = -1;
        rt.layer_arena[7] = -1;
        std::vector<char> affected(N, 0);
        affected[7] = 1;

        std::set<int32_t> rebuild_groups;
        const int32_t n_rebuilt = rt.collect_resize_rebuild_groups(affected, rebuild_groups);
        // Must resolve L7 -> group 2 (NOT 7/1 = 7!), and mark ALL enabled layers in group 2 (5,6,7,8) affected.
        CHECK(rebuild_groups.size() == 1);
        CHECK(rebuild_groups.count(2) == 1);
        CHECK(n_rebuilt == 4);
        for (size_t il = 0; il < N; ++il) {
            const bool want = (il >= 5 && il < 9);
            CHECK((affected[il] != 0) == want);
        }
    }

    static void test_p1_3_init_k8_reclaim_rejects_grouped_arenas_no_oob() {
        constexpr size_t N = 12;
        synthetic_model_fixture fix(N);
        impl_t rt(fix.model);

        rt.env.k8_reclaim = true;
        rt.dynamic_window = true;
        rt.decode_window = 64;
        rt.ownership_group = 1;
        rt.fixedva_layers.clear();
        rt.matmul_split = 0;
        rt.prefetch_unified = true;
        rt.arena_group_ranges = { {0, 3}, {3, 6}, {6, 9}, {9, 12} };
        rt.n_arena_groups = 4;
        rt.window_arenas.clear();
        rt.window_arenas.resize(4);
        // High layer index (11 >= window_arenas.size()==4) would OOB without the guard.
        rt.k8_split_layers.assign(N, 0);
        rt.k8_split_layers[11] = 1;

        bool threw = false;
        try {
            rt.init_k8_reclaim();
        } catch (const std::runtime_error &) {
            threw = true;
        }
        CHECK(threw);
        CHECK(rt.k8_reclaim_layers.empty());
    }
};

#ifdef _WIN32
static void test_set_env(const char * k, const char * v) { _putenv_s(k, v ? v : ""); }
static void test_unset_env(const char * k) { _putenv_s(k, ""); }
#else
static void test_set_env(const char * k, const char * v) { setenv(k, v, 1); }
static void test_unset_env(const char * k) { unsetenv(k); }
#endif

int main() {
    // Avoid calling llama_model::dev_layer() on synthetic dummy_model (which has no
    // loaded device assignments) during impl::impl(); each test overrides ownership_group
    // and env fields explicitly afterwards.
    test_set_env("LLAMA_MOE_OWNERSHIP_GROUP", "1");
    llama_moe_slot_test_access::test_plan_arena_groups_and_exclusions();
    llama_moe_slot_test_access::test_p1_1_pool_disabled_and_publish_pressure_layers();
    llama_moe_slot_test_access::test_p1_2_resize_rebuild_groups_fallback();
    llama_moe_slot_test_access::test_p1_3_init_k8_reclaim_rejects_grouped_arenas_no_oob();
    test_unset_env("LLAMA_MOE_OWNERSHIP_GROUP");
    std::printf("test-moe-slot-arena-group: ALL PASSED\n");
    return 0;
}
