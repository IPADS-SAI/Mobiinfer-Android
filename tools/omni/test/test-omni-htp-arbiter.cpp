#include "../omni_htp_arbiter.h"
#include "../vision.h"
#include "llama-moe-yield.h"
#include "llama-moe-yield-internal.h"

#include "ggml-cpp.h"
#include "gguf.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#define CHECK(expr) \
    do { \
        if (!(expr)) { \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            return false; \
        } \
    } while (0)

namespace {

bool test_env_parsers() {
    // OMNI_HTP_BUBBLE_YIELD strict parser
    CHECK(omni_parse_htp_bubble_yield_env(nullptr) == true);
    CHECK(omni_parse_htp_bubble_yield_env("") == true);
    CHECK(omni_parse_htp_bubble_yield_env("   ") == true);
    CHECK(omni_parse_htp_bubble_yield_env("1") == true);
    CHECK(omni_parse_htp_bubble_yield_env(" 1 ") == true);
    CHECK(omni_parse_htp_bubble_yield_env("true") == true);
    CHECK(omni_parse_htp_bubble_yield_env("ON") == true);
    CHECK(omni_parse_htp_bubble_yield_env("yes") == true);
    CHECK(omni_parse_htp_bubble_yield_env("0") == false);
    CHECK(omni_parse_htp_bubble_yield_env("  0\t") == false);
    CHECK(omni_parse_htp_bubble_yield_env("false") == false);
    CHECK(omni_parse_htp_bubble_yield_env("OFF") == false);
    CHECK(omni_parse_htp_bubble_yield_env("no") == false);
    // Invalid values fall back safely to default enabled (never atoi-parsed as 0!)
    CHECK(omni_parse_htp_bubble_yield_env("abc") == true);
    CHECK(omni_parse_htp_bubble_yield_env("0abc") == true);
    CHECK(omni_parse_htp_bubble_yield_env("-1") == true);

    // OMNI_VISION_HTP_STAGES strict parser (default 1 = monolithic; >=2 opt-in)
    CHECK(vision_parse_htp_stages_env(nullptr, 28) == 1);
    CHECK(vision_parse_htp_stages_env("", 28) == 1);
    CHECK(vision_parse_htp_stages_env("   ", 28) == 1);
    CHECK(vision_parse_htp_stages_env(nullptr, 3) == 1);
    CHECK(vision_parse_htp_stages_env(nullptr, 0) == 1);
    CHECK(vision_parse_htp_stages_env("1", 28) == 1);
    CHECK(vision_parse_htp_stages_env(" 2 ", 28) == 2);
    CHECK(vision_parse_htp_stages_env(" 4 ", 28) == 4);
    CHECK(vision_parse_htp_stages_env("12", 28) == 12);
    CHECK(vision_parse_htp_stages_env("100", 10) == 10);
    // Invalid / non-positive / trailing garbage / overflow -> safe default 1
    CHECK(vision_parse_htp_stages_env("0", 28) == 1);
    CHECK(vision_parse_htp_stages_env("-3", 28) == 1);
    CHECK(vision_parse_htp_stages_env("abc", 28) == 1);
    CHECK(vision_parse_htp_stages_env("4px", 28) == 1);
    CHECK(vision_parse_htp_stages_env("999999999999999999999999", 28) == 1);
    return true;
}

bool test_moe_yield_hooks_and_stage2_suppress() {
    struct MockState {
        bool want = true;
        int begins = 0;
        int ends = 0;
        int32_t last_layer = -1;
        int32_t last_experts = -1;
        bool last_prefill = false;
        uint64_t next_tok = 100;
        uint64_t last_end_tok = 0;
    } st;

    llama_moe_bubble_yield_hooks hooks{};
    hooks.user_data = &st;
    hooks.wants_yield = [](void * ud) -> bool {
        return static_cast<MockState *>(ud)->want;
    };
    hooks.begin_bubble = [](void * ud, int32_t layer, int32_t n_exp, bool is_pf) -> uint64_t {
        auto * s = static_cast<MockState *>(ud);
        ++s->begins;
        s->last_layer = layer;
        s->last_experts = n_exp;
        s->last_prefill = is_pf;
        return ++s->next_tok;
    };
    hooks.end_bubble = [](void * ud, uint64_t tok) {
        auto * s = static_cast<MockState *>(ud);
        ++s->ends;
        s->last_end_tok = tok;
    };

    const auto prev = llama_moe_set_thread_bubble_yield_hooks(hooks);
    struct RestoreGuard {
        llama_moe_bubble_yield_hooks h;
        ~RestoreGuard() { llama_moe_set_thread_bubble_yield_hooks(h); }
    } restore{prev};

    // 1. Normal bubble yield
    {
        CHECK(llama_moe_detail::bubble_yield_wanted());
        llama_moe_detail::moe_bubble_yield_guard g(7, 12, true, true);
        CHECK(g.yielded());
        CHECK(st.begins == 1 && st.ends == 0);
        CHECK(st.last_layer == 7 && st.last_experts == 12 && st.last_prefill);
    }
    CHECK(st.begins == 1 && st.ends == 1 && st.last_end_tok == 101);

    // 2. Suppressed when wants_yield == false, n_experts == 0, or allow == false
    st.want = false;
    CHECK(!llama_moe_detail::bubble_yield_wanted());
    {
        llama_moe_detail::moe_bubble_yield_guard g(1, 5, true, true);
        CHECK(!g.yielded());
    }
    st.want = true;
    {
        llama_moe_detail::moe_bubble_yield_guard g0(1, 0, true, true);
        llama_moe_detail::moe_bubble_yield_guard g1(1, 5, true, false);
        CHECK(!g0.yielded() && !g1.yielded());
    }
    CHECK(st.begins == 1 && st.ends == 1);

    // 3. Suppressed inside Stage-2 on_miss trampoline (including nested suppression & exception)
    CHECK(!llama_moe_detail::is_stage2_miss_active());
    try {
        llama_moe_detail::scoped_stage2_miss_suppress s1;
        CHECK(llama_moe_detail::is_stage2_miss_active());
        CHECK(!llama_moe_detail::bubble_yield_wanted());
        {
            llama_moe_detail::scoped_stage2_miss_suppress s2;
            llama_moe_detail::moe_bubble_yield_guard g(3, 8, false, true);
            CHECK(!g.yielded());
        }
        CHECK(llama_moe_detail::is_stage2_miss_active());
        throw std::runtime_error("simulated stage2 miss failure");
    } catch (const std::runtime_error &) {
    }
    CHECK(!llama_moe_detail::is_stage2_miss_active());
    CHECK(st.begins == 1 && st.ends == 1);

    // 4. Exception unwind inside active bubble MUST call end_bubble exactly once
    try {
        llama_moe_detail::moe_bubble_yield_guard g(9, 4, false, true);
        CHECK(g.yielded());
        CHECK(st.begins == 2 && st.ends == 1);
        throw std::runtime_error("simulated preadv failure");
    } catch (const std::runtime_error &) {
    }
    CHECK(st.begins == 2 && st.ends == 2 && st.last_end_tok == 102);

    // 5. Explicit end() is idempotent
    {
        llama_moe_detail::moe_bubble_yield_guard g(2, 3, true, true);
        CHECK(g.yielded());
        g.end();
        CHECK(!g.yielded());
        g.end();
    }
    CHECK(st.begins == 3 && st.ends == 3);
    return true;
}

bool test_arbiter_reentrancy_and_exception_safety() {
    OmniHtpArbiter arbiter;
    std::atomic<int> sync_calls{0};
    auto sync_fn = [&]() { sync_calls.fetch_add(1, std::memory_order_relaxed); };

    // Disabled guard is a complete no-op
    {
        OmniHtpLlmGuard disabled(&arbiter, /*enabled=*/false, true, sync_fn);
        CHECK(arbiter.current_owner() == OmniHtpArbiter::Owner::NONE);
        CHECK(llama_moe_detail::get_thread_bubble_yield_hooks().begin_bubble == nullptr);
    }
    CHECK(sync_calls.load() == 0);

    // Nested guards sync ONLY once at outermost release and restore hooks cleanly
    {
        OmniHtpLlmGuard g1(&arbiter, true, true, sync_fn);
        CHECK(arbiter.current_owner() == OmniHtpArbiter::Owner::LLM);
        CHECK(llama_moe_detail::get_thread_bubble_yield_hooks().begin_bubble != nullptr);
        {
            OmniHtpLlmGuard g2(&arbiter, true, false, sync_fn);
            CHECK(arbiter.current_owner() == OmniHtpArbiter::Owner::LLM);
            {
                OmniHtpLlmGuard g3(&arbiter, true, true, sync_fn);
                CHECK(arbiter.current_owner() == OmniHtpArbiter::Owner::LLM);
            }
            CHECK(sync_calls.load() == 0);
            CHECK(arbiter.current_owner() == OmniHtpArbiter::Owner::LLM);
        }
        CHECK(sync_calls.load() == 0);
        CHECK(arbiter.current_owner() == OmniHtpArbiter::Owner::LLM);
    }
    CHECK(sync_calls.load() == 1);
    CHECK(arbiter.current_owner() == OmniHtpArbiter::Owner::NONE);
    CHECK(llama_moe_detail::get_thread_bubble_yield_hooks().begin_bubble == nullptr);

    // Exception unwind inside sync_fn still releases owner cleanly (no hang / no terminate)
    bool threw_inside = false;
    try {
        OmniHtpLlmGuard g(&arbiter, true, true, []() {
            throw std::runtime_error("sync error");
        });
        throw std::runtime_error("decode error");
    } catch (const std::runtime_error &) {
        threw_inside = true;
    }
    CHECK(threw_inside);
    CHECK(arbiter.current_owner() == OmniHtpArbiter::Owner::NONE);
    CHECK(llama_moe_detail::get_thread_bubble_yield_hooks().begin_bubble == nullptr);

    // Vision can immediately acquire after LLM unwind
    arbiter.acquire_vision();
    CHECK(arbiter.current_owner() == OmniHtpArbiter::Owner::VISION);
    arbiter.release_vision();
    CHECK(arbiter.current_owner() == OmniHtpArbiter::Owner::NONE);

    // Decode-phase bubbles (is_prefill=false) must NOT yield mid-graph even with an active Vision waiter
    {
        OmniHtpLlmGuard g(&arbiter, true, true, sync_fn);
        std::atomic<bool> vit_acquired{false};
        std::thread vit_waiter([&]() {
            arbiter.acquire_vision();
            vit_acquired.store(true, std::memory_order_release);
            arbiter.release_vision();
        });
        while (!arbiter.has_vision_waiter()) {
            std::this_thread::yield();
        }
        CHECK(arbiter.begin_llm_bubble(0, 4, /*is_prefill=*/false) == 0);
        CHECK(arbiter.current_owner() == OmniHtpArbiter::Owner::LLM);
        CHECK(!vit_acquired.load(std::memory_order_acquire));
        g.release();
        vit_waiter.join();
        CHECK(vit_acquired.load(std::memory_order_acquire));
    }

    // If sync_before_yield() throws, begin_llm_bubble() must fail closed (return 0,
    // keep Owner::LLM, do not wake Vision, and do not increment llm_bubble_yields).
    {
        OmniHtpLlmGuard g(&arbiter, true, true, sync_fn);
        const uint64_t yields_before = arbiter.stats().llm_bubble_yields;
        std::atomic<bool> vit_acquired{false};
        std::thread vit_waiter([&]() {
            arbiter.acquire_vision();
            vit_acquired.store(true, std::memory_order_release);
            arbiter.release_vision();
        });
        while (!arbiter.has_vision_waiter()) {
            std::this_thread::yield();
        }
        bool sync_called = false;
        const uint64_t tok = arbiter.begin_llm_bubble(0, 4, /*is_prefill=*/true, [&]() {
            sync_called = true;
            throw std::runtime_error("simulated sync failure");
        });
        CHECK(sync_called);
        CHECK(tok == 0);
        CHECK(arbiter.current_owner() == OmniHtpArbiter::Owner::LLM);
        CHECK(arbiter.stats().llm_bubble_yields == yields_before);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        CHECK(!vit_acquired.load(std::memory_order_acquire));
        g.release();
        vit_waiter.join();
        CHECK(vit_acquired.load(std::memory_order_acquire));
        CHECK(arbiter.current_owner() == OmniHtpArbiter::Owner::NONE);
    }
    return true;
}

bool test_arbiter_concurrent_bubble_interleaving() {
    OmniHtpArbiter arbiter;
    std::mutex llama_mtx;
    std::atomic<int> active_htp_users{0};
    std::atomic<int> overlap_violations{0};
    std::atomic<bool> llm_unsynced{false};
    std::atomic<int> sync_violations{0};
    std::atomic<bool> stop_flag{false};
    std::atomic<int> vit_frames_done{0};
    std::atomic<int> llm_prefills_done{0};

    auto enter_htp = [&]() {
        if (active_htp_users.fetch_add(1, std::memory_order_acq_rel) != 0) {
            overlap_violations.fetch_add(1, std::memory_order_relaxed);
        }
    };
    auto leave_htp = [&]() {
        active_htp_users.fetch_sub(1, std::memory_order_acq_rel);
    };

    // LLM thread: holds llama_mtx across 6 simulated prefills × 12 layers each.
    // Each layer has a 2 ms UFS bubble where HTP is synchronized and yielded.
    std::thread llm_thread([&]() {
        for (int p = 0; p < 6; ++p) {
            std::lock_guard<std::mutex> outer(llama_mtx);
            OmniHtpLlmGuard guard(&arbiter, true, true, [&]() {
                // Simulate llama_synchronize draining tail ops before outer release.
                llm_unsynced.store(false, std::memory_order_release);
            });
            for (int layer = 0; layer < 12; ++layer) {
                // Host UFS bubble: HTP is already synced at custom-op split boundary.
                llm_unsynced.store(false, std::memory_order_release);
                {
                    llama_moe_detail::moe_bubble_yield_guard bg(layer, 16, /*is_prefill=*/true);
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
                // HTP compute for this MoE layer (1 ms)
                enter_htp();
                llm_unsynced.store(true, std::memory_order_release);
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                leave_htp();
            }
            llm_prefills_done.fetch_add(1, std::memory_order_relaxed);
        }
        stop_flag.store(true, std::memory_order_release);
    });

    // Vision thread: continuously runs 6-stage frames while LLM prefills.
    // Notice Vision NEVER acquires llama_mtx — only OmniHtpArbiter!
    std::thread vit_thread([&]() {
        while (!stop_flag.load(std::memory_order_acquire) || vit_frames_done.load() < 4) {
            arbiter.acquire_vision();
            if (llm_unsynced.load(std::memory_order_acquire)) {
                sync_violations.fetch_add(1, std::memory_order_relaxed);
            }
            for (int stage = 0; stage < 6; ++stage) {
                enter_htp();
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                leave_htp();
                if (stage < 5 && arbiter.should_yield_vision()) {
                    arbiter.yield_vision();
                    if (llm_unsynced.load(std::memory_order_acquire)) {
                        sync_violations.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
            arbiter.release_vision();
            vit_frames_done.fetch_add(1, std::memory_order_relaxed);
            if (stop_flag.load(std::memory_order_acquire)) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    });

    llm_thread.join();
    vit_thread.join();

    const auto s = arbiter.stats();
    CHECK(overlap_violations.load() == 0);
    CHECK(sync_violations.load() == 0);
    CHECK(arbiter.current_owner() == OmniHtpArbiter::Owner::NONE);
    CHECK(llm_prefills_done.load() == 6);
    CHECK(vit_frames_done.load() >= 4);
    CHECK(s.llm_bubble_yields > 0);
    CHECK(s.vit_stage_yields > 0);
    CHECK(s.vit_acquires == static_cast<uint64_t>(vit_frames_done.load()));
    return true;
}

static constexpr int kImgSize = 32;
static constexpr int kPatchSize = 4;
static constexpr int kEmbd = 32;
static constexpr float kMean[] = {0.25f, 0.5f, 0.75f};
static constexpr float kStd[] = {0.125f, 0.2f, 0.3f};

bool write_synthetic_vpm(const std::filesystem::path & path, int n_layers, int insert_layer, int scale, ggml_type matrix_type) {
    const gguf_context_ptr gguf(gguf_init_empty());
    const ggml_context_ptr weights(ggml_init({16 * 1024 * 1024, nullptr, false}));
    CHECK(gguf && weights);
    gguf_set_val_str(gguf.get(), "general.model_type", "MiniCPM-o-5.5");
    gguf_set_val_u32(gguf.get(), "clip.vision.image_size", kImgSize);
    gguf_set_val_u32(gguf.get(), "clip.vision.patch_size", kPatchSize);
    gguf_set_val_u32(gguf.get(), "clip.vision.embedding_length", kEmbd);
    gguf_set_val_u32(gguf.get(), "clip.vision.feed_forward_length", 2 * kEmbd);
    gguf_set_val_u32(gguf.get(), "clip.vision.projection_dim", kEmbd);
    gguf_set_val_u32(gguf.get(), "clip.vision.attention.head_count", 2);
    gguf_set_val_u32(gguf.get(), "clip.vision.block_count", n_layers);
    gguf_set_val_u32(gguf.get(), "clip.vision.projector.scale_factor", scale);
    gguf_set_val_f32(gguf.get(), "clip.vision.attention.layer_norm_epsilon", 1e-6f);
    gguf_set_arr_data(gguf.get(), "clip.vision.image_mean", GGUF_TYPE_FLOAT32, kMean, 3);
    gguf_set_arr_data(gguf.get(), "clip.vision.image_std", GGUF_TYPE_FLOAT32, kStd, 3);
    const int32_t insert_arr[] = {insert_layer};
    gguf_set_arr_data(gguf.get(), "clip.vision.wa_layer_indexes", GGUF_TYPE_INT32, insert_arr, 1);

    unsigned seed = 1337u;
    auto add = [&](const char * name, ggml_tensor * tensor, float bias = 0.0f) {
        ggml_set_name(tensor, name);
        std::vector<float> values(ggml_nelements(tensor));
        for (float & v : values) {
            seed = seed * 1664525u + 1013904223u;
            v = bias + ((float)(seed >> 24) / 128.0f - 1.0f) * 0.125f;
        }
        if (tensor->type == GGML_TYPE_Q8_0) {
            ggml_quantize_chunk(tensor->type, values.data(), tensor->data, 0, tensor->ne[1], tensor->ne[0], nullptr);
        } else if (tensor->type == GGML_TYPE_F16) {
            ggml_fp32_to_fp16_row(values.data(), static_cast<ggml_fp16_t *>(tensor->data), values.size());
        } else {
            std::memcpy(tensor->data, values.data(), ggml_nbytes(tensor));
        }
        gguf_add_tensor(gguf.get(), tensor);
    };
    auto matrix = [&](const char * name, int cols, int rows) {
        add(name, ggml_new_tensor_2d(weights.get(), matrix_type, cols, rows));
    };
    auto norm = [&](const char * name, int width, float bias) {
        add(name, ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, width), bias);
    };

    add("v.patch_embd.weight", ggml_new_tensor_4d(weights.get(), GGML_TYPE_F16, kPatchSize, kPatchSize, 3, kEmbd));
    add("v.position_embd.weight", ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kEmbd, 70 * 70));
    for (int il = 0; il < n_layers; ++il) {
        const std::string prefix = "v.blk." + std::to_string(il) + ".";
        for (const char * name : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_out.weight"}) {
            matrix((prefix + name).c_str(), kEmbd, kEmbd);
        }
        matrix((prefix + "ffn_up.weight").c_str(), kEmbd, 2 * kEmbd);
        matrix((prefix + "ffn_down.weight").c_str(), 2 * kEmbd, kEmbd);
    }
    if (scale == 4) {
        norm("v.vit_merger.ln1.weight", kEmbd, 1.0f);
        norm("v.vit_merger.ln1.bias", kEmbd, 0.0f);
        for (const char * name : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_out.weight"}) {
            matrix((std::string("v.vit_merger.") + name).c_str(), kEmbd, kEmbd);
        }
        norm("v.vit_merger.ds_ln.weight", 4 * kEmbd, 1.0f);
        norm("v.vit_merger.ds_ln.bias", 4 * kEmbd, 0.0f);
        matrix("v.vit_merger.ds_ffn_up.weight", 4 * kEmbd, 2 * kEmbd);
        matrix("v.vit_merger.ds_ffn_down.weight", 2 * kEmbd, kEmbd);
    }
    norm("mm.input_norm.weight", 4 * kEmbd, 1.0f);
    matrix("mm.up.weight", 4 * kEmbd, 2 * kEmbd);
    matrix("mm.down.weight", 2 * kEmbd, kEmbd);
    return gguf_write_to_file(gguf.get(), path.string().c_str(), false);
}

bool test_vision_staged_execution_bit_exact(const std::filesystem::path & dir, int scale, ggml_type mtype) {
    const int n_layers = 8;
    const int insert_layer = 5;
    const auto model_path = dir / ("vpm_s" + std::to_string(scale) + ".gguf");
    CHECK(write_synthetic_vpm(model_path, n_layers, insert_layer, scale, mtype));

    std::mutex legacy_mtx;
    vision_context_params params;
    params.use_gpu = false;
    params.verbosity = GGML_LOG_LEVEL_WARN;
    std::unique_ptr<vision_ctx, decltype(&vision_free)> ctx(
        vision_init(model_path.string().c_str(), params), vision_free);
    CHECK(ctx != nullptr);

    // Prepare deterministic test image
    vision_image_u8 src{29, 23, std::vector<uint8_t>(3 * 29 * 23)};
    for (size_t i = 0; i < src.buf.size(); ++i) {
        src.buf[i] = static_cast<uint8_t>((i * 37 + 13) & 0xFF);
    }
    vision_image_f32_batch prep;
    CHECK(vision_image_preprocess(ctx.get(), &src, &prep));
    CHECK(prep.entries.size() == 1);
    auto & img = *prep.entries[0];
    const int n_out = vision_n_output_tokens_for_image(ctx.get(), &img);
    CHECK(n_out > 0);
    std::vector<float> golden(static_cast<size_t>(n_out) * kEmbd, 0.0f);

    // 1. Legacy monolithic encode via compute_mtx (records lock wait stats)
    vision_set_compute_mutex(ctx.get(), &legacy_mtx);
    vision_reset_lock_wait_stats(ctx.get());
    CHECK(vision_image_encode(ctx.get(), 1, &img, golden.data()));
    vision_lock_wait_stats lw{};
    vision_get_lock_wait_stats(ctx.get(), &lw);
    CHECK(lw.acquires == 1);
    // Verify golden is non-trivial & finite
    bool has_nonzero = false;
    for (float v : golden) {
        CHECK(std::isfinite(v));
        if (v != 0.0f) {
            has_nonzero = true;
        }
    }
    CHECK(has_nonzero);

    // 2. Staged encode across stages = 1, 2, 4, 6, and clamped 99
    struct StageProbe {
        bool want_yield = true;
        int acquires = 0;
        int releases = 0;
        int should_calls = 0;
        int yields = 0;
    };
    const int max_cand_stages = n_layers + (scale == 4 ? 1 : 0) + 1;
    const int test_stages[] = {1, 2, 4, 6, 99};
    for (int stg : test_stages) {
        StageProbe probe{};
        vision_htp_yield_hooks hooks{};
        hooks.user_data = &probe;
        hooks.acquire = [](void * ud) { ++static_cast<StageProbe *>(ud)->acquires; };
        hooks.should_yield = [](void * ud) -> bool {
            auto * p = static_cast<StageProbe *>(ud);
            ++p->should_calls;
            return p->want_yield;
        };
        hooks.yield = [](void * ud) { ++static_cast<StageProbe *>(ud)->yields; };
        hooks.release = [](void * ud) { ++static_cast<StageProbe *>(ud)->releases; };
        hooks.max_stages = stg;

        vision_set_htp_yield_hooks(ctx.get(), &hooks);

        std::vector<float> staged_out(golden.size(), -1.0f);
        CHECK(vision_image_encode(ctx.get(), 1, &img, staged_out.data()));
        CHECK(probe.acquires == 1 && probe.releases == 1);
        const int eff_stages = std::min(stg, max_cand_stages);
        const int expected_cuts = eff_stages - 1;
        CHECK(probe.should_calls == expected_cuts);
        CHECK(probe.yields == expected_cuts);
        CHECK(std::memcmp(staged_out.data(), golden.data(), golden.size() * sizeof(float)) == 0);

        // Repeat with should_yield == false -> 0 yields, still bit-exact!
        probe.want_yield = false;
        probe.yields = 0;
        probe.should_calls = 0;
        std::fill(staged_out.begin(), staged_out.end(), -2.0f);
        CHECK(vision_image_encode(ctx.get(), 1, &img, staged_out.data()));
        CHECK(probe.acquires == 2 && probe.releases == 2);
        CHECK(probe.should_calls == expected_cuts);
        CHECK(probe.yields == 0);
        CHECK(std::memcmp(staged_out.data(), golden.data(), golden.size() * sizeof(float)) == 0);
    }

    // 3. Real concurrent vision_image_encode + simulated MoE bubble LLM via OmniHtpArbiter
    OmniHtpArbiter arbiter;
    vision_htp_yield_hooks arb_hooks{};
    arb_hooks.user_data = &arbiter;
    arb_hooks.acquire = [](void * ud) { static_cast<OmniHtpArbiter *>(ud)->acquire_vision(); };
    arb_hooks.should_yield = [](void * ud) -> bool { return static_cast<OmniHtpArbiter *>(ud)->should_yield_vision(); };
    arb_hooks.yield = [](void * ud) { static_cast<OmniHtpArbiter *>(ud)->yield_vision(); };
    arb_hooks.release = [](void * ud) { static_cast<OmniHtpArbiter *>(ud)->release_vision(); };
    arb_hooks.max_stages = 4;
    vision_set_htp_yield_hooks(ctx.get(), &arb_hooks);

    std::atomic<bool> vit_ok{true};
    std::atomic<bool> stop_llm{false};
    std::thread llm_sim([&]() {
        while (!stop_llm.load(std::memory_order_acquire)) {
            OmniHtpLlmGuard guard(&arbiter, true, true, []() {});
            for (int l = 0; l < 6 && !stop_llm.load(std::memory_order_acquire); ++l) {
                {
                    llama_moe_detail::moe_bubble_yield_guard bg(l, 8, true);
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                std::this_thread::sleep_for(std::chrono::microseconds(300));
            }
        }
    });

    for (int f = 0; f < 4; ++f) {
        std::vector<float> out(golden.size(), 0.0f);
        if (!vision_image_encode(ctx.get(), 1, &img, out.data()) ||
            std::memcmp(out.data(), golden.data(), golden.size() * sizeof(float)) != 0) {
            vit_ok.store(false, std::memory_order_release);
            break;
        }
    }
    stop_llm.store(true, std::memory_order_release);
    llm_sim.join();
    CHECK(vit_ok.load());
    CHECK(arbiter.current_owner() == OmniHtpArbiter::Owner::NONE);
    CHECK(arbiter.stats().vit_acquires == 4);

    // 4. Clearing hooks restores legacy path with zero callback leaks
    vision_set_htp_yield_hooks(ctx.get(), nullptr);
    vision_reset_lock_wait_stats(ctx.get());
    std::vector<float> after_clear(golden.size(), 0.0f);
    CHECK(vision_image_encode(ctx.get(), 1, &img, after_clear.data()));
    CHECK(std::memcmp(after_clear.data(), golden.data(), golden.size() * sizeof(float)) == 0);
    vision_get_lock_wait_stats(ctx.get(), &lw);
    CHECK(lw.acquires == 1);
    return true;
}

bool test_arbiter_bubble_steal_prevention() {
    OmniHtpArbiter arbiter;
    std::atomic<int> active_users{0};
    std::atomic<bool> overlap_detected{false};
    std::atomic<bool> vit1_done{false};
    std::atomic<bool> t2_acquired{false};
    std::atomic<bool> sync_saw_llm{false};

    arbiter.acquire_llm();
    CHECK(active_users.fetch_add(1, std::memory_order_acq_rel) == 0);

    std::thread vit1([&]() {
        arbiter.acquire_vision();
        if (active_users.fetch_add(1, std::memory_order_acq_rel) != 0) {
            overlap_detected.store(true, std::memory_order_release);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        active_users.fetch_sub(1, std::memory_order_acq_rel);
        arbiter.release_vision();
        vit1_done.store(true, std::memory_order_release);
    });

    while (!arbiter.has_vision_waiter()) {
        std::this_thread::yield();
    }

    // Thread 1 enters bubble; sync callback MUST execute while still holding Owner::LLM.
    active_users.fetch_sub(1, std::memory_order_acq_rel);
    const uint64_t tok = arbiter.begin_llm_bubble(0, 8, /*is_prefill=*/true, [&]() {
        if (arbiter.current_owner() == OmniHtpArbiter::Owner::LLM) {
            sync_saw_llm.store(true, std::memory_order_release);
        }
    });
    CHECK(tok != 0);
    CHECK(sync_saw_llm.load(std::memory_order_acquire));

    vit1.join();
    CHECK(vit1_done.load(std::memory_order_acquire));
    CHECK(arbiter.current_owner() == OmniHtpArbiter::Owner::NONE);

    // Concurrent Thread 2 calls acquire_llm() while Thread 1 is still inside its bubble.
    // Thread 2 MUST stay blocked until Thread 1 ends its bubble AND releases LLM ownership.
    std::thread llm2([&]() {
        arbiter.acquire_llm();
        t2_acquired.store(true, std::memory_order_release);
        if (active_users.fetch_add(1, std::memory_order_acq_rel) != 0) {
            overlap_detected.store(true, std::memory_order_release);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        active_users.fetch_sub(1, std::memory_order_acq_rel);
        arbiter.release_llm();
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    CHECK(!t2_acquired.load(std::memory_order_acquire));
    CHECK(arbiter.current_owner() == OmniHtpArbiter::Owner::NONE);

    // A second Vision frame arriving while Thread 2 is blocked on the active bubble
    // must NOT be starved by Thread 2.
    arbiter.acquire_vision();
    CHECK(!t2_acquired.load(std::memory_order_acquire));
    arbiter.release_vision();

    // Thread 1 ends its bubble and must reacquire sole LLM ownership without Thread 2 stealing it.
    arbiter.end_llm_bubble(tok);
    CHECK(arbiter.current_owner() == OmniHtpArbiter::Owner::LLM);
    CHECK(!t2_acquired.load(std::memory_order_acquire));
    CHECK(active_users.fetch_add(1, std::memory_order_acq_rel) == 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    active_users.fetch_sub(1, std::memory_order_acq_rel);
    arbiter.release_llm();

    llm2.join();
    CHECK(t2_acquired.load(std::memory_order_acquire));
    CHECK(!overlap_detected.load(std::memory_order_acquire));
    CHECK(arbiter.current_owner() == OmniHtpArbiter::Owner::NONE);
    return true;
}

bool test_nested_non_yieldable_guard_suppresses_outer_hooks() {
    OmniHtpArbiter arbiter;
    std::atomic<bool> vision_ran{false};
    std::atomic<int> bubble_sync_calls{0};
    std::atomic<bool> bubble_sync_owner_ok{true};

    std::thread vit_thread;
    {
        OmniHtpLlmGuard outer(
            &arbiter,
            /*enabled=*/true,
            /*enable_bubble_yield=*/true,
            []() {},
            [&]() {
                if (arbiter.current_owner() != OmniHtpArbiter::Owner::LLM) {
                    bubble_sync_owner_ok.store(false, std::memory_order_release);
                }
                bubble_sync_calls.fetch_add(1, std::memory_order_acq_rel);
            });

        vit_thread = std::thread([&]() {
            arbiter.acquire_vision();
            vision_ran.store(true, std::memory_order_release);
            arbiter.release_vision();
        });
        while (!arbiter.has_vision_waiter()) {
            std::this_thread::yield();
        }

        // Inner guard with enable_bubble_yield=false MUST suppress outer TLS hooks.
        {
            OmniHtpLlmGuard inner(&arbiter, /*enabled=*/true, /*enable_bubble_yield=*/false, []() {});
            CHECK(!llama_moe_detail::bubble_yield_wanted());
            llama_moe_detail::moe_bubble_yield_guard bg(0, 8, /*is_prefill=*/true, /*allow=*/true);
            CHECK(!bg.yielded());
            CHECK(!vision_ran.load(std::memory_order_acquire));
            CHECK(bubble_sync_calls.load(std::memory_order_acquire) == 0);
        }

        // After inner guard exits, outer TLS hooks must be restored cleanly.
        CHECK(llama_moe_detail::bubble_yield_wanted());
        {
            llama_moe_detail::moe_bubble_yield_guard bg(1, 8, /*is_prefill=*/true, /*allow=*/true);
            CHECK(bg.yielded());
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(vision_ran.load(std::memory_order_acquire));
        CHECK(bubble_sync_calls.load(std::memory_order_acquire) == 1);
        CHECK(bubble_sync_owner_ok.load(std::memory_order_acquire));
    }

    vit_thread.join();
    CHECK(arbiter.current_owner() == OmniHtpArbiter::Owner::NONE);
    return true;
}

bool test_can_yield_during_install_and_sync_api() {
    llama_moe_sync_htp_backends(nullptr);

    struct MockImpl {
        void * direct_buft = nullptr;
        bool pf_shared_routes_active = false;
        bool k8_live = false;
        bool k8_view_live(size_t) const { return k8_live; }
    };
    struct MockTiled {
        size_t stride = 0;
    };
    struct MockBinding {
        ggml_tensor * tensor = nullptr;
    };
    struct MockLayerState {
        MockTiled tiled{};
        MockTiled dec_tiled{};
        std::vector<MockBinding> bindings;
        std::vector<MockBinding> dec_bindings;
    };

    MockImpl rt{};
    MockLayerState st{};
    // Empty bindings and stride==0 -> disallowed
    CHECK(!llama_moe_detail::can_yield_during_install(rt, st, 0, /*window_mode=*/false));
    // Tiled prefill -> allowed
    st.tiled.stride = 4096;
    CHECK(llama_moe_detail::can_yield_during_install(rt, st, 0, /*window_mode=*/false));
    // Direct buffer type -> disallowed
    int dummy = 0;
    rt.direct_buft = &dummy;
    CHECK(!llama_moe_detail::can_yield_during_install(rt, st, 0, /*window_mode=*/false));
    rt.direct_buft = nullptr;
    // Shared prefill routes -> disallowed in prefill, allowed in window decode if tiled
    rt.pf_shared_routes_active = true;
    CHECK(!llama_moe_detail::can_yield_during_install(rt, st, 0, /*window_mode=*/false));
    st.dec_tiled.stride = 4096;
    CHECK(llama_moe_detail::can_yield_during_install(rt, st, 0, /*window_mode=*/true));
    // Live k8 view -> disallowed in window mode
    rt.k8_live = true;
    CHECK(!llama_moe_detail::can_yield_during_install(rt, st, 0, /*window_mode=*/true));
    return true;
}

bool test_sampling_and_kv_guard_sync_exclusivity() {
    OmniHtpArbiter arbiter;
    std::atomic<bool> stop{false};
    std::atomic<int> sync_while_vision{0};
    std::atomic<int> sync_while_none{0};
    std::atomic<int> llm_syncs{0};

    auto checked_sync = [&]() {
        const auto cur = arbiter.current_owner();
        if (cur == OmniHtpArbiter::Owner::VISION) {
            sync_while_vision.fetch_add(1, std::memory_order_relaxed);
        } else if (cur == OmniHtpArbiter::Owner::NONE) {
            sync_while_none.fetch_add(1, std::memory_order_relaxed);
        }
        llm_syncs.fetch_add(1, std::memory_order_relaxed);
    };

    std::thread vit([&]() {
        while (!stop.load(std::memory_order_acquire)) {
            arbiter.acquire_vision();
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            arbiter.release_vision();
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    });

    for (int iter = 0; iter < 40; ++iter) {
        // 1. Prefill (yieldable) + bubble sync
        {
            OmniHtpLlmGuard prefill_guard(&arbiter, true, true, checked_sync, checked_sync);
            llama_moe_detail::moe_bubble_yield_guard bg(iter, 4, true, true);
            std::this_thread::sleep_for(std::chrono::microseconds(150));
        }
        // 2. Sampling (non-yieldable) + nested KV slide (non-yieldable)
        {
            OmniHtpLlmGuard sample_guard(&arbiter, true, false, checked_sync, checked_sync);
            checked_sync();
            {
                OmniHtpLlmGuard kv_guard(&arbiter, true, false, checked_sync, checked_sync);
                checked_sync();
            }
        }
    }

    stop.store(true, std::memory_order_release);
    vit.join();
    CHECK(llm_syncs.load() > 100);
    CHECK(sync_while_vision.load() == 0);
    CHECK(sync_while_none.load() == 0);
    CHECK(arbiter.current_owner() == OmniHtpArbiter::Owner::NONE);
    return true;
}

} // namespace

int main() {
    if (!test_env_parsers()) {
        return 1;
    }
    if (!test_moe_yield_hooks_and_stage2_suppress()) {
        return 1;
    }
    if (!test_arbiter_reentrancy_and_exception_safety()) {
        return 1;
    }
    if (!test_arbiter_concurrent_bubble_interleaving()) {
        return 1;
    }
    if (!test_arbiter_bubble_steal_prevention()) {
        return 1;
    }
    if (!test_nested_non_yieldable_guard_suppresses_outer_hooks()) {
        return 1;
    }
    if (!test_can_yield_during_install_and_sync_api()) {
        return 1;
    }
    if (!test_sampling_and_kv_guard_sync_exclusivity()) {
        return 1;
    }

    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto temp_dir = std::filesystem::temp_directory_path() /
                          ("test-omni-htp-arbiter-" + std::to_string(stamp));
    std::error_code ec;
    std::filesystem::create_directories(temp_dir, ec);
    struct DirCleanup {
        std::filesystem::path p;
        ~DirCleanup() {
            std::error_code e;
            std::filesystem::remove_all(p, e);
        }
    } cleanup{temp_dir};

    if (!test_vision_staged_execution_bit_exact(temp_dir, /*scale=*/4, GGML_TYPE_Q8_0)) {
        return 1;
    }
    if (!test_vision_staged_execution_bit_exact(temp_dir, /*scale=*/2, GGML_TYPE_F32)) {
        return 1;
    }

    std::printf("test-omni-htp-arbiter: ALL PASSED\n");
    return 0;
}
