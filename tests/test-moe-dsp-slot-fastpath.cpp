// Host unit tests for Stage-1 DSP MoE slot fast-path and Stage-2
// htp_moe_map_slots_i16() pure-C DSP contract.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-hexagon.h"
#include "htp-moe-slot-map.h"
#include "htp-repack.h"
#include "llama-moe-chunk-pager.h"
#include "llama-moe-dsp-slot-plan.h"
#include "llama-moe-env.h"
#include "llama-moe-full-resident-policy.h"
#include "llama-moe-slot-manager.h"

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

    // 5. All-resident I16 full-table lookup parity
    std::vector<int16_t> full_table16(kExperts);
    for (uint32_t e = 0; e < kExperts; ++e) {
        full_table16[e] = (int16_t) ((e * 73u + 19u) % kExperts);
    }
    for (uint32_t i = 0; i < kIds; ++i) {
        expert_ids[i] = (int32_t) ((i * 29u + 7u) % kExperts);
    }
    std::vector<int32_t> expected(kIds, -1);
    for (uint32_t i = 0; i < kIds; ++i) {
        expected[i] = (int32_t) full_table16[(uint32_t) expert_ids[i]];
    }
    std::vector<int32_t> out16(kIds, -1);
    CHECK(htp_moe_map_slots_i16(full_table16.data(), kExperts, expert_ids.data(), out16.data(), kIds, kExperts, nullptr) == HTP_MOE_MAP_OK,
          "full i16 lookup must succeed");
    CHECK(expected == out16, "I16 all-resident outputs must match reference bit-for-bit");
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

// Stage-2 env toggle + custom-op magic contract + step-end LRU replay verification
static void test_stage2_env_and_contract() {
    set_env_var("LLAMA_MOE_DSP_SLOT_MAP_STAGE2", nullptr);
    CHECK(llama_moe_env_config::from_env().dsp_slot_map_stage2 == false,
          "LLAMA_MOE_DSP_SLOT_MAP_STAGE2 default must be false");
    set_env_var("LLAMA_MOE_DSP_SLOT_MAP_STAGE2", "1");
    CHECK(llama_moe_env_config::from_env().dsp_slot_map_stage2 == true,
          "LLAMA_MOE_DSP_SLOT_MAP_STAGE2=1 must enable Stage-2");
    set_env_var("LLAMA_MOE_DSP_SLOT_MAP_STAGE2", "0");
    CHECK(llama_moe_env_config::from_env().dsp_slot_map_stage2 == false,
          "LLAMA_MOE_DSP_SLOT_MAP_STAGE2=0 must disable Stage-2");
    set_env_var("LLAMA_MOE_DSP_SLOT_MAP_STAGE2", nullptr);

    set_env_var("LLAMA_MOE_DSP_STAGE2_STREAK", nullptr);
    CHECK(llama_moe_env_config::from_env().dsp_slot_map_stage2_streak == 6,
          "LLAMA_MOE_DSP_STAGE2_STREAK default must be 6");
    set_env_var("LLAMA_MOE_DSP_STAGE2_STREAK", "0");
    CHECK(llama_moe_env_config::from_env().dsp_slot_map_stage2_streak == 0,
          "LLAMA_MOE_DSP_STAGE2_STREAK=0 must select immediate mode");
    set_env_var("LLAMA_MOE_DSP_STAGE2_STREAK", nullptr);

    // Verify OMNI_DSP_SLOT_MAP_STAGE2=0 kill-switch precedence vs debug.mobiinfer.moe_dsp_slot_map_stage2
    // when LLAMA_MOE_DSP_STAGE2_FIXED_WINDOW=0 (adaptive paged mode).
    {
        auto lookup_from = [](const std::vector<std::pair<const char *, const char *>> & kvs) {
            return [kvs](const char * key) -> const char * {
                for (const auto & kv : kvs) {
                    if (std::strcmp(kv.first, key) == 0) {
                        return kv.second;
                    }
                }
                return nullptr;
            };
        };
        auto prop_from = [](const std::vector<std::pair<const char *, const char *>> & kvs) {
            return [kvs](const char * key) -> std::string {
                for (const auto & kv : kvs) {
                    if (std::strcmp(kv.first, key) == 0) {
                        return std::string(kv.second);
                    }
                }
                return std::string();
            };
        };

        // 1. OMNI_DSP_SLOT_MAP_STAGE2=0 beats debug.mobiinfer.moe_dsp_slot_map_stage2=1 with FIXED_WINDOW=0.
        const auto cfg_kill = llama_moe_env_config::from_lookup(
            lookup_from({
                {"LLAMA_MOE_DSP_STAGE2_FIXED_WINDOW", "0"},
                {"LLAMA_MOE_DSP_SLOT_MAP_STAGE2", "1"},
                {"OMNI_DSP_SLOT_MAP_STAGE2", "0"},
            }),
            prop_from({{"debug.mobiinfer.moe_dsp_slot_map_stage2", "1"}}));
        CHECK(cfg_kill.dsp_stage2_fixed_window == false, "FIXED_WINDOW=0 preserved");
        CHECK(cfg_kill.dsp_slot_map_stage2_explicit == true && cfg_kill.dsp_slot_map_stage2 == false,
              "OMNI_DSP_SLOT_MAP_STAGE2=0 must override debug.mobiinfer.moe_dsp_slot_map_stage2=1");

        // 2. Case-insensitive false tokens ("false", "off", "no") also enforce kill switch.
        for (const char * tok : {"false", "OFF", "no"}) {
            const auto cfg_tok = llama_moe_env_config::from_lookup(
                lookup_from({
                    {"LLAMA_MOE_DSP_STAGE2_FIXED_WINDOW", "0"},
                    {"OMNI_DSP_SLOT_MAP_STAGE2", tok},
                }),
                prop_from({{"debug.mobiinfer.moe_dsp_slot_map_stage2", "1"}}));
            CHECK(cfg_tok.dsp_slot_map_stage2 == false,
                  "OMNI_DSP_SLOT_MAP_STAGE2=%s must disable Stage-2 despite prop=1", tok);
        }

        // 3. When OMNI_DSP_SLOT_MAP_STAGE2 is unset or "1", debug.mobiinfer prop still works normally.
        const auto cfg_prop_on = llama_moe_env_config::from_lookup(
            lookup_from({
                {"LLAMA_MOE_DSP_STAGE2_FIXED_WINDOW", "0"},
                {"LLAMA_MOE_DSP_SLOT_MAP_STAGE2", "0"},
            }),
            prop_from({{"debug.mobiinfer.moe_dsp_slot_map_stage2", "1"}}));
        CHECK(cfg_prop_on.dsp_slot_map_stage2 == true,
              "debug.mobiinfer.moe_dsp_slot_map_stage2=1 still overrides env when OMNI kill-switch is unset");

        const auto cfg_prop_off = llama_moe_env_config::from_lookup(
            lookup_from({
                {"LLAMA_MOE_DSP_STAGE2_FIXED_WINDOW", "0"},
                {"LLAMA_MOE_DSP_SLOT_MAP_STAGE2", "1"},
                {"OMNI_DSP_SLOT_MAP_STAGE2", "1"},
            }),
            prop_from({{"debug.mobiinfer.moe_dsp_slot_map_stage2", "0"}}));
        CHECK(cfg_prop_off.dsp_slot_map_stage2 == false,
              "debug.mobiinfer.moe_dsp_slot_map_stage2=0 can still disable Stage-2 when OMNI_DSP_SLOT_MAP_STAGE2=1");
    }

    // Verify ggml_custom_4d op_params[15] magic does not overlap ggml_custom_op_params
    // and untagged custom ops are cleanly distinguished without dereferencing userdata.
    ggml_init_params gp = { 4 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(gp);
    CHECK(ctx != nullptr, "ggml_init failed");

    ggml_tensor * tbl16 = ggml_new_tensor_1d(ctx, GGML_TYPE_I16, 256);
    ggml_tensor * eids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, 6);
    ggml_tensor * hlog  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 48);
    ggml_tensor * args[3] = { tbl16, eids, hlog };

    ggml_hexagon_moe_slot_map_desc desc{};
    desc.magic       = GGML_HEXAGON_MOE_SLOT_MAP_MAGIC;
    desc.layer       = 7;
    desc.n_slots     = 168;
    desc.runtime_ctx = &desc;
    desc.on_miss     = [](void *, int32_t, const ggml_tensor *, ggml_tensor *) -> bool { return true; };

    auto dummy_cpu_cb = [](ggml_tensor *, int, int, void *) {};

    ggml_tensor * tagged = ggml_custom_4d(ctx, GGML_TYPE_I32, 8, 6, 1, 1, args, 3, dummy_cpu_cb, 1, &desc);
    tagged->op_params[15] = (int32_t) GGML_HEXAGON_MOE_SLOT_MAP_MAGIC;
    CHECK((uint32_t) tagged->op_params[15] == GGML_HEXAGON_MOE_SLOT_MAP_MAGIC,
          "op_params[15] magic must be preserved");

    ggml_tensor * untagged = ggml_custom_4d(ctx, GGML_TYPE_I32, 8, 6, 1, 1, args, 3, dummy_cpu_cb, 1, (void *) 0xdeadbeefULL);
    CHECK((uint32_t) untagged->op_params[15] != GGML_HEXAGON_MOE_SLOT_MAP_MAGIC,
          "untagged custom op must not match Stage-2 magic");

    // Verify step-end LRU replay skips missed layers (hit_log[0] == -1) and updates hit layers only.
    constexpr int n_layers = 40;
    constexpr int n_ids = 48;
    std::vector<std::vector<int16_t>> tables(n_layers, std::vector<int16_t>(256, HTP_MOE_SLOT_MISS));
    std::vector<std::vector<int32_t>> hit_logs(n_layers, std::vector<int32_t>(n_ids, -1));
    std::vector<uint32_t> lru_touches(n_layers, 0);
    std::vector<uint32_t> miss_count(n_layers, 0);
    for (int l = 0; l < n_layers; ++l) {
        for (int e = 0; e < 168; ++e) tables[l][e] = (int16_t) e;
    }
    for (int l = 0; l < n_layers; ++l) {
        std::vector<int32_t> req(n_ids);
        std::vector<int32_t> out(n_ids, -1);
        for (int i = 0; i < n_ids; ++i) req[i] = (i * 5 + l) % 168;
        if (l == 5 || l == 28) req[13] = 210;
        htp_moe_slot_map_result res{};
        const auto ms = htp_moe_map_slots_i16(tables[l].data(), 256, req.data(), out.data(), n_ids, 168, &res);
        if (ms == HTP_MOE_MAP_OK) {
            hit_logs[l] = req;
        } else {
            CHECK(ms == HTP_MOE_MAP_MISS && (l == 5 || l == 28), "unexpected miss layer %d", l);
            hit_logs[l][0] = -1;
            // CPU miss handler updates table + LRU once
            tables[l][210] = 167;
            lru_touches[l] += n_ids;
            miss_count[l]++;
        }
    }
    // Step-end replay
    for (int l = 0; l < n_layers; ++l) {
        if (hit_logs[l][0] < 0) continue;
        lru_touches[l] += n_ids;
        hit_logs[l][0] = -1;
    }
    for (int l = 0; l < n_layers; ++l) {
        CHECK(lru_touches[l] == (uint32_t) n_ids, "layer %d must have exact 1x LRU update (got %u)", l, lru_touches[l]);
        CHECK(miss_count[l] == (uint32_t) (l == 5 || l == 28 ? 1 : 0), "miss count mismatch at layer %d", l);
    }

    ggml_free(ctx);
}

// Regression test for P0-1 (take_cold_offer donor sync during active Stage-2 step),
// P0-2 (prewarm / window eviction dirty marking), and P1-3 (clear dirty before scan).
static void test_stage2_donor_steal_and_prewarm_invalidation() {
    struct mock_stage2_layer {
        int32_t window_width = 168;
        std::vector<int32_t> expert_to_slot = std::vector<int32_t>(256, -1);
        std::vector<int16_t> dsp_table      = std::vector<int16_t>(256, HTP_MOE_SLOT_MISS);
        std::atomic<bool>    dirty{true};
        std::atomic<bool>    dsp_fastpath_ready{false};

        void mark_dirty() {
            dirty.store(true, std::memory_order_release);
        }
        void sync_locked(bool simulate_concurrent_mutation_after_clear = false) {
            // P1-3 contract: clear dirty BEFORE scanning so any concurrent dirty mark survives.
            dirty.store(false, std::memory_order_relaxed);
            for (int32_t e = 0; e < 256; ++e) {
                const int32_t s = expert_to_slot[(size_t) e];
                dsp_table[(size_t) e] = (s >= 0 && s < window_width) ? (int16_t) s : HTP_MOE_SLOT_MISS;
            }
            if (simulate_concurrent_mutation_after_clear) {
                mark_dirty();
            }
        }
    };

    mock_stage2_layer donor;
    donor.expert_to_slot[42] = 7;
    donor.expert_to_slot[99] = 15;
    donor.sync_locked();
    CHECK(!donor.dirty.load(), "sync_locked must clear dirty");
    CHECK(donor.dsp_table[42] == 7 && donor.dsp_table[99] == 15, "donor initial table mismatch");

    // 1. P0-1: Mid-step take_cold_offer steals slot 7 (expert 42) from donor > il during
    //    an active Stage-2 step. Donor's DSP table must be immediately updated so a resumed
    //    slice executing donor sees HTP_MOE_MAP_MISS instead of reading overwritten weights.
    const bool stage2_step_active = true;
    donor.expert_to_slot[42] = -1;
    donor.mark_dirty();
    if (stage2_step_active) {
        donor.sync_locked();
    }
    int32_t req[2] = { 99, 42 };
    int32_t out[2] = { -1, -1 };
    htp_moe_slot_map_result res{};
    const auto st_after_steal = htp_moe_map_slots_i16(
        donor.dsp_table.data(), 256, req, out, 2, (uint32_t) donor.window_width, &res);
    CHECK(st_after_steal == HTP_MOE_MAP_MISS && res.first_miss_expert == 42,
          "stolen donor expert 42 must trigger HTP_MOE_MAP_MISS on resumed slice (got st=%d exp=%d)",
          (int) st_after_steal, (int) res.first_miss_expert);

    // 2. P0-2: prewarm / publish_slot_in_window marks dirty and sync publishes new slot.
    donor.expert_to_slot[42] = 23;
    donor.mark_dirty();
    CHECK(donor.dirty.load(), "prewarm/publish must mark stage2 table dirty");
    donor.sync_locked();
    const auto st_after_prewarm = htp_moe_map_slots_i16(
        donor.dsp_table.data(), 256, req, out, 2, (uint32_t) donor.window_width, &res);
    CHECK(st_after_prewarm == HTP_MOE_MAP_OK && out[0] == 15 && out[1] == 23,
          "re-synced table after prewarm must hit both experts (got st=%d out=[%d,%d])",
          (int) st_after_prewarm, (int) out[0], (int) out[1]);

    // 3. P1-3: clearing dirty before scan preserves a concurrent dirty mark.
    donor.sync_locked(/*simulate_concurrent_mutation_after_clear=*/true);
    CHECK(donor.dirty.load(), "dirty mark arriving during/after scan must not be lost");

    // 4. A4 contract: single chunk release invalidates Stage-1 only (if active),
    //    preserves stage2_hot (zero dsp_fastpath_gen bump when Stage-1 was inactive),
    //    and marks Stage-2 table dirty so evicted slots map to -1 on next sync.
    {
        std::atomic<bool> s1_ready{false};
        std::atomic<bool> s2_hot{true};
        std::atomic<uint64_t> gen{5};
        donor.expert_to_slot[42] = 23;
        donor.expert_to_slot[99] = 15;
        donor.sync_locked();
        CHECK(!donor.dirty.load(), "pre-release table clean");

        // Evict chunk containing slot 23 (expert 42), keeping slot 15 (expert 99) backed.
        const bool s1_changed = s1_ready.exchange(false, std::memory_order_acq_rel);
        if (s1_changed) {
            gen.fetch_add(1, std::memory_order_release);
        }
        donor.expert_to_slot[42] = -1;
        donor.mark_dirty();

        CHECK(s2_hot.load(), "single chunk release must preserve stage2_hot");
        CHECK(gen.load() == 5, "single chunk release must not bump dsp_fastpath_gen when Stage-1 was off");
        CHECK(donor.dirty.load(), "single chunk release must mark stage2 table dirty");
        donor.sync_locked();
        CHECK(donor.dsp_table[42] == HTP_MOE_SLOT_MISS && donor.dsp_table[99] == 15,
              "synced table must map evicted expert 42 to -1 while keeping resident expert 99");
    }

    // 4b. Adaptive paged DMA64 (FIXED_WINDOW=0) shrink-below-32 & mid-step donor release:
    //     - While backed >= 32 (48 -> 32), stage2_hot survives with zero gen bump,
    //       and mid-step release immediately syncs the donor DSP table so resumed
    //       layers see HTP_MOE_MAP_MISS instead of unmapped DMA64 chunks.
    //     - Once a release drops backed < 32 (32 -> 16), stage2_hot MUST demote
    //       and bump dsp_fastpath_gen so the next graph drops ffn_moe_slots_dsp2.
    {
        std::atomic<bool> s2_hot{true};
        std::atomic<uint64_t> gen{10};
        const int32_t win_w = 48;
        int32_t backed = 48;
        donor.window_width = win_w;
        donor.expert_to_slot.assign(256, -1);
        donor.expert_to_slot[10] = 4;
        donor.expert_to_slot[20] = 20;
        donor.expert_to_slot[30] = 36;
        donor.sync_locked();

        auto simulate_paged_release = [&](int32_t lo, int32_t hi, bool stage2_step_active) {
            backed -= (hi - lo);
            for (int32_t e = 0; e < 256; ++e) {
                if (donor.expert_to_slot[(size_t) e] >= lo && donor.expert_to_slot[(size_t) e] < hi) {
                    donor.expert_to_slot[(size_t) e] = -1;
                }
            }
            if (!llama_moe::stage2_window_meets_floor(/*chunk_paging=*/true, /*fixed_window=*/false, win_w, backed)) {
                if (s2_hot.exchange(false, std::memory_order_acq_rel)) {
                    gen.fetch_add(1, std::memory_order_release);
                }
            }
            donor.mark_dirty();
            if (stage2_step_active) {
                donor.sync_locked();
            }
        };

        // Release chunk 2 [32, 48): backed 48 -> 32 (still >= 32), mid-step sync active.
        simulate_paged_release(32, 48, /*stage2_step_active=*/true);
        CHECK(s2_hot.load() && gen.load() == 10,
              "paged release keeping backed=32 >= 32 must preserve stage2_hot and gen");
        CHECK(donor.dsp_table[30] == HTP_MOE_SLOT_MISS && donor.dsp_table[20] == 20,
              "mid-step donor release must immediately invalidate evicted expert 30 in DSP table");

        // Release chunk 1 [16, 32): backed 32 -> 16 (< 32) -> demote + bump gen!
        simulate_paged_release(16, 32, /*stage2_step_active=*/true);
        CHECK(!s2_hot.load() && gen.load() == 11,
              "paged release dropping backed=16 < 32 must demote stage2_hot and bump dsp_fastpath_gen");
        CHECK(donor.dsp_table[20] == HTP_MOE_SLOT_MISS && donor.dsp_table[10] == 4,
              "evicted expert 20 must map to -1 while base-chunk expert 10 stays valid");

        // P2 #1: Mid-step demoted donor layer that already hit on DSP earlier in the
        // step must still replay its hit_log (sentinel >= 0) and reset sentinel to -1.
        int32_t donor_hit_log[2] = { 10, 20 };
        uint32_t replayed_hits = 0;
        if (donor_hit_log[0] >= 0) { // sentinel-driven, NOT gated on s2_hot!
            replayed_hits += 2;
            donor_hit_log[0] = -1;
        }
        CHECK(!s2_hot.load() && replayed_hits == 2 && donor_hit_log[0] == -1,
              "demoted donor layer must still replay hit_log via sentinel and reset to -1");

        // P2 #2: Symmetric dsp_fastpath_gen crossing in streak > 0 mode when decode_split != off:
        //   - Shrink crossing 32 -> 16 bumps gen once even when s2_hot was false.
        //   - Further shrink while already < 32 (16 -> 8) does NOT double-bump.
        //   - Regrow crossing 16 -> 32 bumps gen once so decode_split yields to warmup.
        const bool decode_split_enabled = true;
        const int32_t streak = 2;
        uint64_t sym_gen = 20;
        int32_t sym_backed = 32;
        auto cross_release = [&](int32_t delta) {
            const bool floor_before = llama_moe::stage2_window_meets_floor(true, false, win_w, sym_backed);
            sym_backed -= delta;
            const bool floor_after = llama_moe::stage2_window_meets_floor(true, false, win_w, sym_backed);
            if (!floor_after && floor_before && (streak == 0 || decode_split_enabled)) {
                ++sym_gen;
            }
        };
        auto cross_alloc = [&](int32_t delta) {
            const bool floor_before = llama_moe::stage2_window_meets_floor(true, false, win_w, sym_backed);
            sym_backed += delta;
            const bool floor_after = llama_moe::stage2_window_meets_floor(true, false, win_w, sym_backed);
            if (!floor_before && floor_after && (streak == 0 || decode_split_enabled)) {
                ++sym_gen;
            }
        };
        cross_release(16); // 32 -> 16
        CHECK(sym_gen == 21, "streak>0 + decode_split shrink 32->16 must bump dsp_fastpath_gen");
        cross_release(8);  // 16 -> 8 (already below floor)
        CHECK(sym_gen == 21, "subsequent shrink while already < 32 must not redundant-bump gen");
        cross_alloc(8);    // 8 -> 16 (still below floor)
        CHECK(sym_gen == 21, "alloc staying < 32 must not bump gen");
        cross_alloc(16);   // 16 -> 32 (crosses back >= 32)
        CHECK(sym_gen == 22, "streak>0 + decode_split regrow 16->32 must bump dsp_fastpath_gen");
        cross_alloc(16);   // 32 -> 48 (already >= 32)
        CHECK(sym_gen == 22, "subsequent alloc while already >= 32 must not redundant-bump gen");
    }

    // 5. C1 single-thread ggml_graph_compute(threadpool=NULL, n_threads=1) fast path
    //    with GGML_OP_CUSTOM (exact MAP_CUSTOM1 split topology).
    {
        ggml_init_params gp = { 4 * 1024 * 1024, nullptr, false };
        ggml_context * ctx = ggml_init(gp);
        CHECK(ctx != nullptr, "ggml_init failed");
        ggml_tensor * in_t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 8);
        int32_t * in_p = (int32_t *) in_t->data;
        for (int i = 0; i < 8; ++i) in_p[i] = i + 10;

        int cb_calls = 0;
        auto custom_cb = [](ggml_tensor * dst, int ith, int nth, void * ud) {
            CHECK(ith == 0 && nth == 1, "single-thread fast path must pass ith=0 nth=1");
            int * calls = (int *) ud;
            (*calls)++;
            const int32_t * s = (const int32_t *) dst->src[0]->data;
            int32_t * d = (int32_t *) dst->data;
            for (int i = 0; i < 8; ++i) d[i] = s[i] * 2;
        };
        ggml_tensor * args[1] = { in_t };
        ggml_tensor * out_t = ggml_custom_4d(ctx, GGML_TYPE_I32, 8, 1, 1, 1, args, 1, custom_cb, 1, &cb_calls);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out_t);

        struct ggml_cplan cplan = ggml_graph_plan(gf, 4, nullptr);
        CHECK(cplan.n_threads == 1 && cplan.threadpool == nullptr,
              "1-task custom op must clamp to n_threads=1 with null threadpool");
        std::vector<uint8_t> work(cplan.work_size);
        cplan.work_data = work.empty() ? nullptr : work.data();

        CHECK(ggml_graph_compute(gf, &cplan) == GGML_STATUS_SUCCESS,
              "single-thread ggml_graph_compute fast path failed");
        CHECK(cb_calls == 1, "custom op must run exactly once");
        const int32_t * out_p = (const int32_t *) out_t->data;
        for (int i = 0; i < 8; ++i) {
            CHECK(out_p[i] == (i + 10) * 2, "single-thread custom output mismatch at %d", i);
        }
        ggml_free(ctx);
    }
}

static void test_q3k_compact_3d_inplace_repack_roundtrip(int64_t ne0, int64_t ne1, int64_t ne2) {
    const size_t raw_slice = ggml_row_size(GGML_TYPE_Q3_K, ne0) * (size_t) ne1;
    const size_t slab_size = htp_q3k_compact_slab_size((uint32_t) ne0);
    const size_t compact_slice = (size_t) ((ne1 + 31) / 32) * slab_size;
    CHECK(compact_slice >= raw_slice, "compact slice (%zu) must be >= raw slice (%zu)", compact_slice, raw_slice);

    const size_t raw_total = raw_slice * (size_t) ne2;
    const size_t alloc_total = std::max(compact_slice * (size_t) ne2, raw_total);
    std::vector<uint8_t> original(raw_total);
    for (size_t i = 0; i < raw_total; ++i) {
        original[i] = (uint8_t) ((i * 73u + 19u) ^ (i >> 5));
    }

    // Simulate ggml_hexagon_tensor_repack_with_buf back-to-front single-slice in-place repack.
    std::vector<uint8_t> buf(alloc_total, 0xCC);
    std::memcpy(buf.data(), original.data(), raw_total);
    std::vector<uint8_t> scratch(raw_slice);
    for (int64_t s = ne2 - 1; s >= 0; --s) {
        std::memcpy(scratch.data(), buf.data() + (size_t) s * raw_slice, raw_slice);
        htp_repack_q3k_compact(buf.data() + (size_t) s * compact_slice, scratch.data(), ne0, ne1);
    }

    // Verify full 3D tensor bit-exact unpack via htp_unpack_q3k_compact.
    ggml_tensor t{};
    t.type  = GGML_TYPE_Q3_K;
    t.ne[0] = ne0;
    t.ne[1] = ne1;
    t.ne[2] = ne2;
    t.ne[3] = 1;
    t.nb[0] = ggml_type_size(GGML_TYPE_Q3_K);
    t.nb[1] = ggml_row_size(GGML_TYPE_Q3_K, ne0);
    t.nb[2] = t.nb[1] * ne1;
    t.nb[3] = t.nb[2] * ne2;
    t.data  = buf.data();

    std::vector<uint8_t> recovered(raw_total, 0);
    htp_unpack_q3k_compact(recovered.data(), &t, 0, raw_total);
    CHECK(recovered == original,
          "3D Q3_K_COMPACT in-place repack/unpack mismatch for [%lld, %lld, %lld]",
          (long long) ne0, (long long) ne1, (long long) ne2);

    // Also verify partial mid-slice unpack at slice 2.
    if (ne2 > 2) {
        std::vector<uint8_t> slice2(raw_slice, 0);
        htp_unpack_q3k_compact(slice2.data(), &t, 2 * raw_slice, raw_slice);
        CHECK(std::memcmp(slice2.data(), original.data() + 2 * raw_slice, raw_slice) == 0,
              "partial slice-2 Q3_K_COMPACT unpack mismatch for [%lld, %lld, %lld]",
              (long long) ne0, (long long) ne1, (long long) ne2);
    }
}

static void test_tiled_pack_roundtrip(ggml_type type, int64_t ne0, int64_t ne1) {
    const size_t raw_bytes = ggml_row_size(type, ne0) * (size_t) ne1;
    const int64_t ne0_pad  = ((ne0 + 31) / 32) * 32;
    const int64_t ne1_pad  = ((ne1 + 31) / 32) * 32;
    const size_t tiled_bytes = htp_tiled_row_size(type, ne0_pad) * (size_t) ne1_pad;
    CHECK(tiled_bytes >= raw_bytes, "tiled size (%zu) < raw size (%zu)", tiled_bytes, raw_bytes);
    if (type == GGML_TYPE_Q2_0 && ne0 % 64 == 0 && ne1 % 32 == 0) {
        CHECK(tiled_bytes == raw_bytes, "Q2_0 tiled layout must be zero-inflation (got %zu vs %zu)",
              tiled_bytes, raw_bytes);
    }

    std::vector<uint8_t> original(raw_bytes);
    for (size_t i = 0; i < raw_bytes; ++i) {
        original[i] = (uint8_t) ((i * 53u + 11u) ^ (i >> 4));
    }

    std::vector<uint8_t> packed(tiled_bytes, 0xAA);
    ggml_tensor t{};
    t.type  = type;
    t.ne[0] = ne0;
    t.ne[1] = ne1;
    t.ne[2] = 1;
    t.ne[3] = 1;
    t.nb[0] = ggml_type_size(type);
    t.nb[1] = ggml_row_size(type, ne0);
    t.nb[2] = t.nb[3] = t.nb[1] * (size_t) ne1;
    t.data  = packed.data();
    CHECK(ggml_nbytes(&t) == raw_bytes, "ggml_nbytes mismatch for type=%d", (int) type);

    htp_repack_tensor_tiled(&t, original.data(), t.nb[2]);

    std::vector<uint8_t> recovered(raw_bytes, 0);
    htp_unpack_tensor_tiled(recovered.data(), &t, 0, raw_bytes);
    CHECK(recovered == original, "tiled repack/unpack mismatch for type=%d [%lld, %lld]",
          (int) type, (long long) ne0, (long long) ne1);
}

static void test_elastic_chunk_paging_startup_preload_and_eviction() {
    using namespace llama_moe;

    auto make_rt = [](bool chunk_paging, int32_t n_expert) {
        full_resident_runtime_desc rt{};
        rt.dsp_slot_fastpath        = true;
        rt.decode_window            = n_expert;
        rt.n_expert                 = n_expert;
        rt.chunk_paging             = chunk_paging;
        rt.chunk_pool_shared        = false;
        rt.progressive_boot_pending = false;
        rt.phase_reuse              = false;
        rt.first_moe_layer          = 1;
        return rt;
    };

    auto make_layers = [](int n_layers, int32_t n_expert, bool chunk_paged, int n_full_layers) {
        std::vector<full_resident_layer_desc> v((size_t) (n_layers + 1));
        // Layer 0 is dense (enabled == false), layers 1..n_layers are MoE.
        for (int il = 1; il <= n_layers; ++il) {
            auto & l = v[(size_t) il];
            l.enabled            = true;
            l.is_chunk_paged     = chunk_paged;
            l.has_dsp_slot_table = true;
            l.window_start       = 0;
            l.window_width       = n_expert;
            l.bindings_valid     = true;
            const bool is_full   = (il <= n_full_layers);
            l.k8_missing         = is_full ? 0u : (uint8_t) (1u << 3);
            l.backed_slots       = is_full ? n_expert : (n_expert * 3) / 4;
        }
        return v;
    };

    // 1. Elastic chunk_paging=1 with ALL 27/27 layers fully allocated (4/4 chunks, k8_missing==0):
    //    graduates straight to full_resident_identity (1-split bypass for Prefill & Decode).
    {
        const auto rt = make_rt(/*chunk_paging=*/true, /*n_expert=*/160);
        const auto layers = make_layers(27, 160, /*chunk_paged=*/true, /*n_full_layers=*/27);
        std::vector<size_t> eligible;
        const auto mode = decide_startup_preload(rt, layers, eligible);
        CHECK(mode == startup_preload_mode::full_resident_identity,
              "all-full chunk_paging=1 must select full_resident_identity (got %d)", (int) mode);
        CHECK(eligible.size() == 27, "expected 27 eligible layers, got %zu", eligible.size());
    }

    // 2. Partial RAM cap under chunk_paging=1 (18/27 layers 4/4 full, 9/27 layers 3/4):
    //    preloads ONLY the 18 full layers into Stage-1 DSP fastpath while keeping
    //    full_resident_identity OFF (partial_chunk_fastpath).
    {
        const auto rt = make_rt(/*chunk_paging=*/true, /*n_expert=*/160);
        const auto layers = make_layers(27, 160, /*chunk_paged=*/true, /*n_full_layers=*/18);
        std::vector<size_t> eligible;
        const auto mode = decide_startup_preload(rt, layers, eligible);
        CHECK(mode == startup_preload_mode::partial_chunk_fastpath,
              "partial-full chunk_paging=1 must select partial_chunk_fastpath (got %d)", (int) mode);
        CHECK(eligible.size() == 18, "expected 18 eligible layers, got %zu", eligible.size());
        CHECK(eligible.front() == 1 && eligible.back() == 18, "eligible layer indices mismatch");
    }

    // 3. Progressive boot pending must defer startup preload so <1s cold-start is preserved.
    {
        auto rt = make_rt(/*chunk_paging=*/true, /*n_expert=*/160);
        rt.progressive_boot_pending = true;
        const auto layers = make_layers(27, 160, /*chunk_paged=*/true, /*n_full_layers=*/27);
        std::vector<size_t> eligible;
        const auto mode = decide_startup_preload(rt, layers, eligible);
        CHECK(mode == startup_preload_mode::none && eligible.empty(),
              "progressive_boot_pending must suppress synchronous startup preload");
    }

    // 4. Shared chunk pool must NEVER activate full_resident_identity or partial preload.
    {
        auto rt = make_rt(/*chunk_paging=*/true, /*n_expert=*/160);
        rt.chunk_pool_shared = true;
        const auto layers = make_layers(27, 160, /*chunk_paged=*/true, /*n_full_layers=*/27);
        std::vector<size_t> eligible;
        CHECK(decide_startup_preload(rt, layers, eligible) == startup_preload_mode::none && eligible.empty(),
              "shared chunk pool must reject startup preload");
    }

    // 5. Phase-reuse under partial chunk_paging must reject partial preload (prefill would overwrite).
    {
        auto rt = make_rt(/*chunk_paging=*/true, /*n_expert=*/160);
        rt.phase_reuse = true;
        const auto layers = make_layers(27, 160, /*chunk_paged=*/true, /*n_full_layers=*/18);
        std::vector<size_t> eligible;
        CHECK(decide_startup_preload(rt, layers, eligible) == startup_preload_mode::none && eligible.empty(),
              "phase_reuse must reject partial chunk preload");
    }

    // 6. Elastic shrink (4 -> 3 -> 2 chunks) and regrow (2 -> 3 -> 4) lifecycle on slot_manager +
    //    chunk_pager after full startup preload (MiniCPM5 160 experts = 4 x 40 chunks, base = 2).
    {
        constexpr int32_t kExperts = 160;
        constexpr int32_t kChunkSlots = 40;
        constexpr int32_t kChunks = 4;

        chunk_pager::config pcfg{};
        pcfg.n_layers = 1;
        pcfg.slots_per_layer = kExperts;
        pcfg.slots_per_chunk = kChunkSlots;
        pcfg.base_chunks = 2;
        pcfg.max_resident_chunks = kChunks;
        pcfg.hot_age = 4;
        chunk_pager pager(pcfg);
        // Simulate init prealloc of chunks 2 and 3 at age=0.
        pager.apply_alloc(0, 2, /*age=*/0);
        pager.apply_alloc(0, 3, /*age=*/0);
        CHECK(pager.resident_chunks() == 4, "expected 4 resident chunks after init prealloc");

        std::mutex mtx;
        slot_manager mgr(mtx, kExperts, kExperts, kExperts, /*unified=*/true);
        {
            std::lock_guard<std::mutex> lk(mtx);
            for (int32_t e = 0; e < kExperts; ++e) {
                const auto r = mgr.acquire(e, {0, 0}, slot_manager::origin::prewarm, false);
                CHECK(r.owner && r.request.slot == e, "expected identity slot %d, got %d", e, r.request.slot);
                CHECK(mgr.complete(r.request), "expected complete() for expert %d", e);
            }
            CHECK(mgr.backed_slots() == kExperts, "expected 160 backed slots");
        }

        // Simulate memory pressure shrinking 4 -> 3 -> 2 chunks immediately after preload.
        std::atomic<bool> full_identity_active{true};
        std::atomic<bool> layer_identity_ready{true};
        std::atomic<bool> layer_dsp_fastpath_ready{true};
        std::atomic<uint64_t> fastpath_gen{1};
        uint8_t k8_missing = 0;

        int64_t age = 1;
        for (int expected_res : {3, 2}) {
            pager.set_budget(expected_res);
            const auto act = pager.next(age);
            CHECK(act.k == chunk_pager::kind::free && act.chunk >= 2,
                  "pressure shrink must free a non-base chunk (got k=%d chunk=%d)", (int) act.k, act.chunk);
            const int32_t lo = act.chunk * kChunkSlots;
            const int32_t hi = lo + kChunkSlots;
            {
                std::lock_guard<std::mutex> lk(mtx);
                CHECK(mgr.range_releasable(lo, hi), "preloaded chunk [%d,%d) must be releasable", lo, hi);
                mgr.set_slot_backed_range(lo, hi, false);
            }
            k8_missing |= (uint8_t) (1u << act.chunk);
            bool changed = layer_dsp_fastpath_ready.exchange(false);
            if (layer_identity_ready.exchange(false)) {
                changed = true;
            }
            if (full_identity_active.exchange(false)) {
                changed = true;
            }
            if (changed) {
                fastpath_gen.fetch_add(1);
            }
            pager.apply_free(0, act.chunk, age);
            CHECK(pager.resident_chunks() == expected_res, "expected %d resident chunks", expected_res);
            CHECK(!full_identity_active.load() && !layer_identity_ready.load() && !layer_dsp_fastpath_ready.load(),
                  "eviction must invalidate full-resident & DSP fastpath flags");
            CHECK(mgr.backed_slots() == expected_res * kChunkSlots,
                  "expected %d backed slots after shrink, got %d", expected_res * kChunkSlots, mgr.backed_slots());
            // Base chunks (0..79) must remain 100% resident untouched.
            for (int32_t e = 0; e < 2 * kChunkSlots; ++e) {
                CHECK(mgr.resident_slot(e) == e, "base expert %d lost residency on shrink", e);
            }
            ++age;
        }
        CHECK(fastpath_gen.load() == 2, "fastpath generation must bump on eviction");

        // Cannot shrink below base_chunks == 2.
        bool rejected_below_base = false;
        try {
            pager.set_budget(1);
        } catch (const std::invalid_argument &) {
            rejected_below_base = true;
        }
        CHECK(rejected_below_base && !pager.can_free(0, 0, age) && !pager.can_free(0, 1, age),
              "base chunks must never be evicted");

        // Simulate pressure release regrowing 2 -> 3 -> 4 and refilling evicted experts.
        pager.set_budget(kChunks);
        for (int32_t g : {2, 3}) {
            CHECK(pager.can_alloc(0, g), "chunk %d must be allocatable on regrow", g);
            pager.apply_alloc(0, g, age++);
            k8_missing &= (uint8_t) ~(1u << g);
            const int32_t lo = g * kChunkSlots;
            const int32_t hi = lo + kChunkSlots;
            std::lock_guard<std::mutex> lk(mtx);
            mgr.set_slot_backed_range(lo, hi, true);
            for (int32_t e = lo; e < hi; ++e) {
                const auto r = mgr.acquire(e, {1, 0}, slot_manager::origin::demand, false);
                CHECK(r.owner && r.request.slot >= lo && r.request.slot < hi,
                      "regrown expert %d should land in regrown chunk [%d,%d)", e, lo, hi);
                CHECK(mgr.complete(r.request), "regrown expert %d complete failed", e);
            }
        }
        CHECK(k8_missing == 0 && pager.resident_chunks() == kChunks && mgr.backed_slots() == kExperts,
              "regrow must restore full 4/4 chunks and 160/160 backed slots");
        for (int32_t e = 0; e < kExperts; ++e) {
            CHECK(mgr.resident_slot(e) >= 0, "all 160 experts must be resident after regrow refill");
        }
    }
}

static void test_frid_elastic_compute_tick_and_reentry() {
    using namespace llama_moe;

    // 1. no_alloc dry-run contexts (e.g. common_params_fit) must never preload full-resident experts.
    {
        full_resident_runtime_desc rt{};
        rt.dsp_slot_fastpath = true;
        rt.decode_window     = 160;
        rt.n_expert          = 160;
        rt.chunk_paging      = true;
        rt.first_moe_layer   = 1;
        CHECK(runtime_allows_full_resident_preload(rt), "normal chunk_paging FRID must be allowed");
        rt.no_alloc = true;
        CHECK(!runtime_allows_full_resident_preload(rt), "no_alloc dry-run context must skip FRID preload");
    }

    // 2. Elastic compute lending policy: preserve FRID when MemAvailable has headroom,
    //    always lend when non-FRID, unknown MemAvailable (< 0), or under RAM pressure.
    {
        constexpr size_t kExtra50MiB = 50u * 1024u * 1024u;
        constexpr int64_t kReserve1536MiB = 1536LL * 1024LL;
        CHECK(!should_lend_chunks_for_elastic_compute(true, 0, 8000LL * 1024, kReserve1536MiB),
              "zero extra_bytes must never lend");
        CHECK(should_lend_chunks_for_elastic_compute(false, kExtra50MiB, 8000LL * 1024, kReserve1536MiB),
              "non-FRID partial chunk_paging must continue lending to elastic compute");
        CHECK(!should_lend_chunks_for_elastic_compute(true, kExtra50MiB, 6000LL * 1024, kReserve1536MiB),
              "FRID with 6 GiB MemAvailable must keep residency instead of churning chunks");
        CHECK(should_lend_chunks_for_elastic_compute(true, kExtra50MiB, 1500LL * 1024, kReserve1536MiB),
              "FRID under RAM pressure (< reserve + extra) must still lend chunks");
        CHECK(should_lend_chunks_for_elastic_compute(true, kExtra50MiB, -1, kReserve1536MiB),
              "FRID with unknown MemAvailable (< 0) must fail-safe to lending");
        CHECK(should_lend_chunks_for_elastic_compute(true, kExtra50MiB, 2000LL * 1024, 2048LL * 1024),
              "explicit higher reserve floor must be respected");
        CHECK(should_lend_chunks_for_elastic_compute(true, SIZE_MAX, 8000LL * 1024, kReserve1536MiB),
              "SIZE_MAX extra_bytes must not wrap to 0 and skip lending");
        CHECK(should_lend_chunks_for_elastic_compute(true, 200u * 1024u, INT64_MAX - 50, INT64_MAX - 100),
              "large reserve_kib + extra_kib must not overflow int64_t and skip lending");
        CHECK(!should_lend_chunks_for_elastic_compute(true, 1024u, INT64_MAX, kReserve1536MiB),
              "small extra_bytes with huge MemAvailable must keep FRID");
    }

    // 2b. Pressure-restore & idle progressive-boot FRID re-entry triggers.
    {
        CHECK(should_try_frid_reentry_after_pressure_restore(52u << 20, false, false, 108, 108),
              "full pressure restore in non-pool mode must trigger FRID re-entry");
        CHECK(!should_try_frid_reentry_after_pressure_restore(0, false, false, 108, 108),
              "zero-byte pressure restore must not trigger FRID re-entry");
        CHECK(!should_try_frid_reentry_after_pressure_restore(52u << 20, true, false, 108, 108),
              "pool-mode pressure restore must not trigger FRID re-entry");
        CHECK(!should_try_frid_reentry_after_pressure_restore(52u << 20, false, true, 108, 108),
              "already-active FRID must not re-trigger on pressure restore");
        CHECK(!should_try_frid_reentry_after_pressure_restore(52u << 20, false, false, 104, 108),
              "partial pressure restore (< full_budget) must wait until full residency");
        CHECK(!should_try_frid_reentry_after_pressure_restore(52u << 20, false, false, 108, 0),
              "non-positive full_budget must not trigger FRID re-entry");

        CHECK(should_try_frid_reentry_after_progressive_boot(true, false, false, false),
              "idle progressive-boot completion without ram_stopped must trigger FRID re-entry");
        CHECK(!should_try_frid_reentry_after_progressive_boot(false, false, false, false),
              "incomplete progressive boot must not trigger FRID re-entry");
        CHECK(!should_try_frid_reentry_after_progressive_boot(true, true, false, false),
              "ram_stopped progressive boot must not trigger FRID re-entry");
        CHECK(!should_try_frid_reentry_after_progressive_boot(true, false, true, false),
              "in_shared_tick progressive boot delegates FRID re-entry to chunk_paging_tick");
        CHECK(!should_try_frid_reentry_after_progressive_boot(true, false, false, true),
              "already-active FRID must not re-trigger on progressive boot completion");
    }

    // 3. O(1) decode-boundary tick bypass while FRID is active.
    {
        CHECK(chunk_paging_frid_can_skip_tick(true, false, false, 0, false, 0, 108),
              "steady-state FRID (budget=0) must skip decode tick");
        CHECK(chunk_paging_frid_can_skip_tick(true, false, false, 0, false, 108, 108),
              "steady-state FRID (resident == budget) must skip decode tick");
        CHECK(!chunk_paging_frid_can_skip_tick(false, false, false, 0, false, 0, 108),
              "non-FRID must not skip decode tick");
        CHECK(!chunk_paging_frid_can_skip_tick(true, true, false, 0, false, 0, 108),
              "trace=1 must not skip decode tick");
        CHECK(!chunk_paging_frid_can_skip_tick(true, false, true, 0, false, 0, 108),
              "share_slots=1 must not skip decode tick");
        CHECK(!chunk_paging_frid_can_skip_tick(true, false, false, 40, false, 0, 108),
              "global_spare_target>0 must not skip decode tick");
        CHECK(!chunk_paging_frid_can_skip_tick(true, false, false, 0, true, 0, 108),
              "test_force_shortage=1 must not skip decode tick");
        CHECK(!chunk_paging_frid_can_skip_tick(true, false, false, 0, false, 100, 108),
              "over-budget FRID (resident > budget) must NOT skip tick so shrink runs");
    }

    // 4. FRID -> Shrink -> Non-FRID Decode (intact + LRU-shuffled) -> Regrow -> FRID Re-entry.
    {
        constexpr int32_t kExperts = 160;
        constexpr int32_t kChunkSlots = 40;
        std::vector<int32_t> e2s(kExperts);
        std::vector<int32_t> missing;

        // 4a. Already identity -> 0 I/O
        for (int32_t e = 0; e < kExperts; ++e) e2s[e] = e;
        CHECK(plan_frid_layer_reentry(kExperts, e2s.data(), missing) == frid_layer_reentry_action::already_identity &&
              missing.empty(), "full identity layer must require 0 reloads");

        // 4b. Partial missing (chunk 3 evicted and restored without shuffling 0..119) -> fill_missing_identity
        for (int32_t e = 120; e < kExperts; ++e) e2s[e] = -1;
        CHECK(plan_frid_layer_reentry(kExperts, e2s.data(), missing) == frid_layer_reentry_action::fill_missing_identity &&
              missing.size() == 40 && missing.front() == 120 && missing.back() == 159,
              "intact 0..119 + empty 120..159 must plan fill_missing_identity for 120..159 only");

        // 4c. LRU-shuffled during shrunk non-FRID decode -> reset_and_reload
        e2s[5] = -1;
        e2s[135] = 5;
        CHECK(plan_frid_layer_reentry(kExperts, e2s.data(), missing) == frid_layer_reentry_action::reset_and_reload &&
              missing.size() == (size_t) kExperts,
              "shuffled slot (expert 135 at slot 5) must plan reset_and_reload");

        // 4d. End-to-end slot_manager shrink -> LRU shuffle -> regrow -> identity re-entry
        std::mutex mtx;
        slot_manager mgr(mtx, kExperts, kExperts, kExperts, /*unified=*/true);
        uint64_t fastpath_gen = 1;
        {
            std::lock_guard<std::mutex> lk(mtx);
            for (int32_t e = 0; e < kExperts; ++e) {
                const auto r = mgr.acquire(e, {0, 0}, slot_manager::origin::prewarm, false);
                CHECK(r.owner && r.request.slot == e, "initial identity preload slot mismatch");
                CHECK(mgr.complete(r.request), "initial complete failed");
            }
            // Shrink chunk 3 (slots 120..159) -> exit FRID
            mgr.set_slot_backed_range(120, 160, false);
            ++fastpath_gen;
            CHECK(mgr.backed_slots() == 120, "expected 120 backed slots after shrink");

            // Non-FRID decode pulls expert 135 into a base slot (< 120), breaking identity
            const auto r_shuf = mgr.acquire(135, {1, 0}, slot_manager::origin::demand, false);
            CHECK(r_shuf.owner && r_shuf.request.slot >= 0 && r_shuf.request.slot < 120,
                  "non-FRID demand must land in surviving backed slots [0,120)");
            CHECK(mgr.complete(r_shuf.request), "non-FRID demand complete failed");

            // Regrow chunk 3 (slots 120..159)
            mgr.set_slot_backed_range(120, 160, true);
            CHECK(mgr.backed_slots() == kExperts, "expected 160 backed slots after regrow");

            std::vector<int32_t> snap(kExperts);
            for (int32_t e = 0; e < kExperts; ++e) snap[e] = mgr.resident_slot(e);
            const auto act = plan_frid_layer_reentry(kExperts, snap.data(), missing);
            CHECK(act == frid_layer_reentry_action::reset_and_reload,
                  "shuffled layer after regrow must request reset_and_reload");

            // Execute reset_and_reload -> verify exact identity [0..159] and monotonic gen
            mgr.release_selected();
            mgr.reset_binding();
            for (int32_t e : missing) {
                const auto r = mgr.acquire(e, {2, 0}, slot_manager::origin::prewarm, false);
                CHECK(r.owner && r.request.slot == e, "re-entry identity slot mismatch for %d", e);
                CHECK(mgr.complete(r.request), "re-entry complete failed for %d", e);
            }
            ++fastpath_gen;
            CHECK(fastpath_gen == 3 && mgr.writers() == 0 && mgr.pins() == 0,
                  "re-entry must leave clean slot_manager and monotonic fastpath_gen");
            for (int32_t e = 0; e < kExperts; ++e) {
                CHECK(mgr.resident_slot(e) == e, "expert %d not at identity slot after re-entry", e);
            }

            // Second shrink (chunk 3) WITHOUT shuffling -> fill_missing_identity (only 40 loads!)
            mgr.set_slot_backed_range(120, 160, false);
            mgr.set_slot_backed_range(120, 160, true);
            for (int32_t e = 0; e < kExperts; ++e) snap[e] = mgr.resident_slot(e);
            const auto act2 = plan_frid_layer_reentry(kExperts, snap.data(), missing);
            CHECK(act2 == frid_layer_reentry_action::fill_missing_identity && missing.size() == (size_t) kChunkSlots,
                  "unshuffled shrink+regrow must only reload 40 missing experts");
            for (int32_t e : missing) {
                const auto r = mgr.acquire(e, {3, 0}, slot_manager::origin::prewarm, false);
                CHECK(r.owner && r.request.slot == e, "fill_missing_identity slot mismatch for %d (got %d)", e, r.request.slot);
                CHECK(mgr.complete(r.request), "fill_missing_identity complete failed for %d", e);
            }
            for (int32_t e = 0; e < kExperts; ++e) {
                CHECK(mgr.resident_slot(e) == e, "expert %d not at identity slot after partial fill", e);
            }
        }
    }
}

int main() {
    test_env_flag();
    test_contract_all_hit_and_miss();
    test_fastpath_invalidation_contract();
    test_stage2_env_and_contract();
    test_stage2_donor_steal_and_prewarm_invalidation();
    test_elastic_chunk_paging_startup_preload_and_eviction();
    test_frid_elastic_compute_tick_and_reentry();
    test_ggml_get_rows_i32_graph(256, 8, 1, false);
    test_ggml_get_rows_i32_graph(256, 8, 6, false);
    test_ggml_get_rows_i32_graph(256, 8, 6, true);
    test_ggml_get_rows_i32_graph(128, 8, 8, false);
    test_q3k_compact_3d_inplace_repack_roundtrip(512, 64, 5);
    test_q3k_compact_3d_inplace_repack_roundtrip(256, 48, 5);
    test_q3k_compact_3d_inplace_repack_roundtrip(768, 96, 5);
    test_q3k_compact_3d_inplace_repack_roundtrip(2048, 32, 3);
    test_tiled_pack_roundtrip(GGML_TYPE_Q2_0, 256, 32);
    test_tiled_pack_roundtrip(GGML_TYPE_Q2_0, 2048, 512);
    test_tiled_pack_roundtrip(GGML_TYPE_Q2_0, 512, 2048);
    test_tiled_pack_roundtrip(GGML_TYPE_Q2_K, 512, 64);
    test_tiled_pack_roundtrip(GGML_TYPE_Q4_0, 512, 64);
    test_tiled_pack_roundtrip(GGML_TYPE_Q8_0, 512, 64);
    std::printf("PASS: test-moe-dsp-slot-fastpath (all checks)\n");
    return 0;
}
