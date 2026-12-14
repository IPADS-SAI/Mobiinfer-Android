// Host unit tests for Stage-1 DSP MoE slot fast-path and Stage-2
// htp_moe_map_slots_i16() pure-C DSP contract.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "htp-moe-slot-map.h"
#include "llama-moe-env.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: " #cond " -- ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                                 \
            std::fprintf(stderr, "\n");                                        \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

static void set_env_var(const char * key, const char * val) {
#if defined(_WIN32)
    _putenv_s(key, val ? val : "");
#else
    if (val) {
        setenv(key, val, 1);
    } else {
        unsetenv(key);
    }
#endif
}

static void test_env_flag() {
    set_env_var("LLAMA_MOE_DSP_SLOT_FASTPATH", nullptr);
    CHECK(llama_moe_env_config::from_env().dsp_slot_fastpath == true,
          "default dsp_slot_fastpath must be true");

    set_env_var("LLAMA_MOE_DSP_SLOT_FASTPATH", "0");
    CHECK(llama_moe_env_config::from_env().dsp_slot_fastpath == false,
          "LLAMA_MOE_DSP_SLOT_FASTPATH=0 must disable fastpath");

    set_env_var("LLAMA_MOE_DSP_SLOT_FASTPATH", "1");
    CHECK(llama_moe_env_config::from_env().dsp_slot_fastpath == true,
          "LLAMA_MOE_DSP_SLOT_FASTPATH=1 must enable fastpath");

    set_env_var("LLAMA_MOE_DSP_SLOT_FASTPATH", nullptr);
}

static void test_contract_all_hit_and_miss() {
    constexpr uint32_t kExperts = 256;
    constexpr uint32_t kSlots   = 168;
    constexpr uint32_t kRows    = 6;
    constexpr uint32_t kTopK    = 8;
    constexpr uint32_t kIds     = kRows * kTopK;

    std::vector<int16_t> table(kExperts, HTP_MOE_SLOT_MISS);
    // Map experts 0..167 into permuted slots in [0, 168)
    for (uint32_t e = 0; e < kSlots; ++e) {
        table[e] = (int16_t) ((e * 37u + 11u) % kSlots);
    }

    // 1. All-hit 6-row verify batch
    std::vector<int32_t> expert_ids(kIds);
    std::vector<int32_t> slot_ids(kIds, -99);
    for (uint32_t i = 0; i < kIds; ++i) {
        expert_ids[i] = (int32_t) ((i * 13u + 5u) % kSlots);
    }
    htp_moe_slot_map_result res{};
    enum htp_moe_map_status st = htp_moe_map_slots_i16(
        table.data(), kExperts, expert_ids.data(), slot_ids.data(), kIds, kSlots, &res);
    CHECK(st == HTP_MOE_MAP_OK, "expected OK on all-hit batch, got %d", (int) st);
    CHECK(res.status == HTP_MOE_MAP_OK && res.n_misses == 0, "expected 0 misses");
    for (uint32_t i = 0; i < kIds; ++i) {
        const int32_t expected = table[(size_t) expert_ids[i]];
        CHECK(slot_ids[i] == expected, "slot[%u]=%d expected %d", i, slot_ids[i], expected);
    }

    // 2. Partial-miss batch (2 missed experts at positions 9 and 37)
    expert_ids[9]  = 200;
    expert_ids[37] = 255;
    std::fill(slot_ids.begin(), slot_ids.end(), -99);
    st = htp_moe_map_slots_i16(
        table.data(), kExperts, expert_ids.data(), slot_ids.data(), kIds, kSlots, &res);
    CHECK(st == HTP_MOE_MAP_MISS, "expected MISS, got %d", (int) st);
    CHECK(res.n_misses == 2, "expected n_misses=2, got %u", res.n_misses);
    CHECK(res.first_miss_pos == 9 && res.first_miss_expert == 200,
          "expected first miss pos=9 exp=200, got pos=%u exp=%d",
          res.first_miss_pos, res.first_miss_expert);
    CHECK(slot_ids[9] == -1 && slot_ids[37] == -1, "missed entries must be -1");
    for (uint32_t i = 0; i < kIds; ++i) {
        if (i == 9 || i == 37) continue;
        CHECK(slot_ids[i] == table[(size_t) expert_ids[i]],
              "hit entry %u mismatch: got %d expected %d", i, slot_ids[i], (int) table[(size_t) expert_ids[i]]);
    }

    // 3. OOB expert id (< 0 and >= n_expert)
    expert_ids[5] = -1;
    st = htp_moe_map_slots_i16(
        table.data(), kExperts, expert_ids.data(), slot_ids.data(), kIds, kSlots, &res);
    CHECK(st == HTP_MOE_MAP_OOB && res.first_miss_pos == 5 && res.first_miss_expert == -1,
          "negative expert id must trigger OOB");

    expert_ids[5] = (int32_t) kExperts;
    st = htp_moe_map_slots_i16(
        table.data(), kExperts, expert_ids.data(), slot_ids.data(), kIds, kSlots, &res);
    CHECK(st == HTP_MOE_MAP_OOB && res.first_miss_pos == 5 && res.first_miss_expert == (int32_t) kExperts,
          "expert id == n_expert must trigger OOB");

    // 4. OOB slot value in table (>= n_slots)
    expert_ids[5] = 0;
    table[0] = (int16_t) kSlots;
    st = htp_moe_map_slots_i16(
        table.data(), kExperts, expert_ids.data(), slot_ids.data(), kIds, kSlots, &res);
    CHECK(st == HTP_MOE_MAP_OOB, "slot >= n_slots must trigger OOB");

    // 5. All-resident I32 helper parity
    std::vector<int32_t> table32(kExperts);
    std::vector<int16_t> full_table16(kExperts);
    for (uint32_t e = 0; e < kExperts; ++e) {
        const int32_t s = (int32_t) ((e * 73u + 19u) % kExperts);
        table32[e] = s;
        full_table16[e] = (int16_t) s;
    }
    for (uint32_t i = 0; i < kIds; ++i) {
        expert_ids[i] = (int32_t) ((i * 29u + 7u) % kExperts);
    }
    std::vector<int32_t> out32(kIds, -1);
    std::vector<int32_t> out16(kIds, -1);
    CHECK(htp_moe_map_slots_i32_all_resident(table32.data(), kExperts, expert_ids.data(), out32.data(), kIds) == HTP_MOE_MAP_OK,
          "all_resident I32 lookup must succeed");
    CHECK(htp_moe_map_slots_i16(full_table16.data(), kExperts, expert_ids.data(), out16.data(), kIds, kExperts, nullptr) == HTP_MOE_MAP_OK,
          "full i16 lookup must succeed");
    CHECK(out32 == out16, "I32 and I16 all-resident outputs must match bit-for-bit");
}

static void test_ggml_get_rows_i32_graph(int64_t n_expert, int64_t n_used, int64_t n_tokens, bool non_contiguous_ids) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr, "ggml_backend_cpu_init failed");

    struct ggml_init_params params = {
        /* .mem_size   = */ ggml_tensor_overhead() * 32 + ggml_graph_overhead(),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr, "ggml_init failed");

    ggml_tensor * slot_table = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, n_expert);
    ggml_tensor * raw_ids = non_contiguous_ids
        ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert, n_tokens)
        : ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
    ggml_tensor * selected_experts = non_contiguous_ids
        ? ggml_view_2d(ctx, raw_ids, n_used, n_tokens, raw_ids->nb[1], 0)
        : raw_ids;

    // Exact graph topology emitted by build_moe_ffn() on DSP fast-path:
    ggml_tensor * flat_ids = ggml_is_contiguous(selected_experts)
        ? ggml_reshape_1d(ctx, selected_experts, n_used * n_tokens)
        : ggml_reshape_1d(ctx, ggml_cont(ctx, selected_experts), n_used * n_tokens);
    ggml_tensor * mapped = ggml_get_rows(ctx, slot_table, flat_ids);
    ggml_tensor * slot_ids = ggml_reshape_2d(ctx, mapped, n_used, n_tokens);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, slot_ids);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    CHECK(buf != nullptr, "ggml_backend_alloc_ctx_tensors failed");

    std::vector<int32_t> h_table((size_t) n_expert);
    for (int64_t e = 0; e < n_expert; ++e) {
        h_table[(size_t) e] = (int32_t) ((e * 101 + 17) % n_expert);
    }
    ggml_backend_tensor_set(slot_table, h_table.data(), 0, h_table.size() * sizeof(int32_t));

    std::vector<int32_t> h_raw((size_t) (raw_ids->ne[0] * raw_ids->ne[1]), 0);
    for (int64_t r = 0; r < n_tokens; ++r) {
        for (int64_t k = 0; k < n_used; ++k) {
            h_raw[(size_t) (r * raw_ids->ne[0] + k)] = (int32_t) ((r * 31 + k * 19 + 3) % n_expert);
        }
    }
    ggml_backend_tensor_set(raw_ids, h_raw.data(), 0, h_raw.size() * sizeof(int32_t));

    CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS,
          "ggml_backend_graph_compute failed");

    std::vector<int32_t> h_out((size_t) (n_used * n_tokens), -1);
    ggml_backend_tensor_get(slot_ids, h_out.data(), 0, h_out.size() * sizeof(int32_t));

    for (int64_t r = 0; r < n_tokens; ++r) {
        for (int64_t k = 0; k < n_used; ++k) {
            const int32_t e = h_raw[(size_t) (r * raw_ids->ne[0] + k)];
            const int32_t expected = h_table[(size_t) e];
            const int32_t got = h_out[(size_t) (r * n_used + k)];
            CHECK(got == expected,
                  "non_contig=%d n_tokens=%lld [r=%lld,k=%lld] e=%d got=%d expected=%d",
                  (int) non_contiguous_ids, (long long) n_tokens,
                  (long long) r, (long long) k, e, got, expected);
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
}

// Regression coverage for P0-2 DSP fast-path invalidation & generation contract:
//   1) clear_layer_cache() invalidates fast-path and bumps dsp_fastpath_gen (covers
//      prefetch_first_layer / drop_layer_state_locked / phase transitions).
//   2) resize_decode_window_layers() (including fallback release/restore) invalidates
//      all layers and rebuilds slot tables cleanly.
//   3) dsp_fastpath_generation() = (dsp_fastpath_gen << 1) | (was_window ? 1 : 0)
//      forces graph rebuild on prefill->decode transition so the first decode step
//      always runs process() to release pf_delta_pool and restore was_window=true.
static void test_fastpath_invalidation_contract() {
    struct mock_layer {
        std::vector<int32_t> expert_to_slot;
        int32_t window_width = 256;
        uint8_t k8_missing = 0;
        bool slab_released = false;
        bool has_table = true;
        std::atomic<bool> dsp_fastpath_ready{false};
    };
    struct mock_runtime {
        int32_t n_expert = 256;
        int32_t decode_window = 256;
        int32_t window_max_rows = 8;
        std::atomic<bool> was_window{false};
        std::atomic<uint64_t> dsp_fastpath_gen{0};
        std::array<mock_layer, 2> layers;

        uint64_t dsp_fastpath_generation() const {
            const uint64_t gen = dsp_fastpath_gen.load(std::memory_order_acquire);
            const uint64_t win = was_window.load(std::memory_order_acquire) ? 1ULL : 0ULL;
            return (gen << 1) | win;
        }
        bool layer_eligible(int il, int n_rows) const {
            if (decode_window <= 0 || n_rows <= 0 || n_rows > window_max_rows ||
                !was_window.load(std::memory_order_acquire)) {
                return false;
            }
            const auto & st = layers[(size_t) il];
            return !st.slab_released && st.k8_missing == 0 && st.window_width >= n_expert &&
                   st.dsp_fastpath_ready.load(std::memory_order_acquire) && st.has_table;
        }
        void invalidate_layer(mock_layer & st) {
            if (st.dsp_fastpath_ready.exchange(false, std::memory_order_acq_rel)) {
                dsp_fastpath_gen.fetch_add(1, std::memory_order_release);
            }
        }
        void invalidate_all() {
            bool any = false;
            for (auto & st : layers) {
                if (st.dsp_fastpath_ready.exchange(false, std::memory_order_acq_rel)) {
                    any = true;
                }
            }
            if (any) {
                dsp_fastpath_gen.fetch_add(1, std::memory_order_release);
            }
        }
        void clear_layer_cache(mock_layer & st) {
            std::fill(st.expert_to_slot.begin(), st.expert_to_slot.end(), -1);
            invalidate_layer(st);
        }
        void graduate_layer(int il) {
            auto & st = layers[(size_t) il];
            for (int32_t e = 0; e < n_expert; ++e) st.expert_to_slot[(size_t) e] = e;
            st.dsp_fastpath_ready.store(true, std::memory_order_release);
            dsp_fastpath_gen.fetch_add(1, std::memory_order_release);
        }
        void resize_decode_window_layers(int32_t new_w) {
            // Mirrors impl::resize_decode_window_layers(): drop/clear + init_dsp_slot_tables()
            for (auto & st : layers) {
                clear_layer_cache(st);
                st.window_width = new_w;
                st.has_table = (new_w >= n_expert);
            }
            decode_window = new_w;
            invalidate_all();
        }
    };

    mock_runtime rt;
    for (auto & st : rt.layers) {
        st.expert_to_slot.assign(256, -1);
    }

    // Graduate both layers during decode (was_window = true)
    rt.was_window.store(true, std::memory_order_release);
    const uint64_t g0 = rt.dsp_fastpath_generation();
    rt.graduate_layer(0);
    rt.graduate_layer(1);
    const uint64_t g_grad = rt.dsp_fastpath_generation();
    CHECK(g_grad != g0, "graduation must bump dsp_fastpath_generation");
    CHECK(rt.layer_eligible(0, 6) && rt.layer_eligible(1, 6), "graduated layers eligible in decode");

    // Scenario 1: clear_layer_cache() (prefetch_first_layer / drop_layer_state_locked)
    rt.clear_layer_cache(rt.layers[0]);
    const uint64_t g_clear = rt.dsp_fastpath_generation();
    CHECK(g_clear != g_grad, "clear_layer_cache must bump dsp_fastpath_generation");
    CHECK(!rt.layer_eligible(0, 6) && rt.layer_eligible(1, 6),
          "only cleared layer 0 becomes ineligible");

    // Re-graduate layer 0, then test Scenario 3: prefill -> decode was_window transition
    rt.graduate_layer(0);
    const uint64_t g_dec_steady = rt.dsp_fastpath_generation();
    CHECK(rt.layer_eligible(0, 6) && rt.layer_eligible(1, 6), "steady decode fast-path active");

    // Prefill runs: was_window flips false -> generation key changes even without cache clear
    // (critical for disjoint prefill/decode pools where clear_layer_cache is skipped, ensuring
    // the first decode step after prefill runs process() to release pf_delta_pool).
    rt.was_window.store(false, std::memory_order_release);
    const uint64_t g_after_pf = rt.dsp_fastpath_generation();
    CHECK(g_after_pf != g_dec_steady,
          "prefill was_window=false must change dsp_fastpath_generation to force graph rebuild");
    CHECK(!rt.layer_eligible(0, 6) && !rt.layer_eligible(1, 6),
          "first decode step after prefill must bypass DSP fast-path and enter process()");

    // First decode step runs process(), releases pf_delta_pool, and flips was_window=true:
    rt.was_window.store(true, std::memory_order_release);
    const uint64_t g_dec_resumed = rt.dsp_fastpath_generation();
    CHECK(g_dec_resumed != g_after_pf,
          "flipping was_window back to true must change generation key for graph rebuild");
    CHECK(rt.layer_eligible(0, 6) && rt.layer_eligible(1, 6),
          "subsequent decode steps cleanly resume DSP fast-path");

    // Scenario 2: impl::resize_decode_window_layers (fallback release 256->128 and restore 128->256)
    rt.resize_decode_window_layers(128);
    const uint64_t g_shrink = rt.dsp_fastpath_generation();
    CHECK(g_shrink != g_dec_resumed, "shrink resize must bump dsp_fastpath_generation");
    CHECK(!rt.layer_eligible(0, 6) && !rt.layer_eligible(1, 6),
          "shrunk layers (< n_expert) must disable DSP fast-path");

    rt.resize_decode_window_layers(256);
    CHECK(!rt.layer_eligible(0, 6) && !rt.layer_eligible(1, 6),
          "restored empty window must remain ineligible until re-populated");
    rt.graduate_layer(0);
    CHECK(rt.layer_eligible(0, 6) && !rt.layer_eligible(1, 6),
          "re-populated layer 0 re-graduates cleanly after restore");
}

int main() {
    test_env_flag();
    test_contract_all_hit_and_miss();
    test_fastpath_invalidation_contract();
    test_ggml_get_rows_i32_graph(256, 8, 1, false);
    test_ggml_get_rows_i32_graph(256, 8, 6, false);
    test_ggml_get_rows_i32_graph(256, 8, 6, true);
    test_ggml_get_rows_i32_graph(128, 8, 8, false);
    std::printf("PASS: test-moe-dsp-slot-fastpath (all checks)\n");
    return 0;
}
