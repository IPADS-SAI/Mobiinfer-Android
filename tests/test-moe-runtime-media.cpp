// Exercise the production Android session with a generated CPU model and
// projector. HTP placement is irrelevant to media ownership and turn commit.
#include <array>
#include <atomic>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <cmath>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

#include "llama_shared_bridge.h"
#include "src/llama-kv-snapshot-store.h"
// Read-only observations; drive all state transitions through the public API.
#define private public
#include "moe_runtime.h"
#undef private
#include "moe_runtime_impl.h"
#include "ggml-cpp.h"
#include "llama-cpp.h"
#include "gguf.h"
#include "src/llama-model-saver.h"

#define REQUIRE(cond, msg) do { if (!(cond)) throw std::runtime_error(msg); } while (0)

// Android device policy probes; no worker/server/session behavior is mocked.
namespace mobiinfer {
bool low_vmem_required() { return false; }
int htp_session_count() { return 1; }
int hexagon_htp_arch() { return 0; }
}

namespace {

constexpr const char * kChatml =
    "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

constexpr llama_token kNewline  = 98;
constexpr llama_token kImEnd    = 100;
constexpr llama_token kWorld    = 105;
constexpr llama_token kReply    = 118;
constexpr llama_token kThinkEnd = 126;

constexpr const char * kTools =
    R"([{"type":"function","function":{"name":"test","description":"test","parameters":{"type":"object","properties":{}}}}])";

// Portable weights: std::hash and std::normal_distribution differ between
// standard libraries, so use FNV-1a and Box-Muller over std::mt19937 output.
uint64_t fnv1a(const char * s) {
    uint64_t h = 1469598103934665603ULL;
    for (; *s; ++s) {
        h = (h ^ static_cast<unsigned char>(*s)) * 1099511628211ULL;
    }
    return h;
}

void set_tensor_data(ggml_tensor * tensor, void * userdata) {
    const uint64_t seed = fnv1a(tensor->name) + *static_cast<size_t *>(userdata);
    std::mt19937 gen(static_cast<uint32_t>(seed ^ (seed >> 32)));
    const auto uniform = [&] { return ((gen() >> 8) + 0.5) * (1.0 / 16777216.0); };
    const auto dis = [&](std::mt19937 &) {
        return static_cast<float>(0.15 * std::sqrt(-2.0 * std::log(uniform())) * std::cos(6.283185307179586 * uniform()));
    };
    const int64_t n = ggml_nelements(tensor);
    if (tensor->type == GGML_TYPE_F32) {
        std::vector<float> data(n);
        for (auto & v : data) v = dis(gen);
        ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> data(n);
        for (auto & v : data) v = ggml_fp32_to_fp16(dis(gen));
        ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("unsupported synthetic tensor type");
    }
}

// Tiny llama model with a ChatML-capable SPM vocab and no space prefix, so
// decoded pieces concatenate to exactly the tokenized text.
void write_model(const std::string & path) {
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_LLAMA, gguf.get());
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              static_cast<uint32_t>(4096));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            static_cast<uint32_t>(64));
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 static_cast<uint32_t>(1));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         static_cast<uint32_t>(128));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        static_cast<uint32_t>(4));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_ROPE_FREQ_BASE,              10000.0f);

    constexpr size_t n_vocab = 128;
    ms.add_kv(LLM_KV_VOCAB_SIZE,       static_cast<uint32_t>(n_vocab));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,  "llama");
    ms.add_kv(LLM_KV_TOKENIZER_BOS_ID, static_cast<uint32_t>(1));
    ms.add_kv(LLM_KV_TOKENIZER_EOS_ID, static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_TOKENIZER_UNK_ID, static_cast<uint32_t>(0));
    ms.add_kv(LLM_KV_TOKENIZER_ADD_PREFIX, false);
    ms.add_kv(LLM_KV_TOKENIZER_CHAT_TEMPLATE, kChatml);

    std::vector<std::string> text(n_vocab);
    std::vector<float> scores(n_vocab, 0.0f);
    std::vector<int32_t> types(n_vocab, 1);
    text[0] = "<unk>"; types[0] = 2;
    text[1] = "<s>";   types[1] = 3;
    text[2] = "</s>";  types[2] = 3;
    text[3] = "\xe2\x96\x81";
    for (int ch = 33; ch <= 126; ++ch) {
        text[4 + ch - 33] = std::string(1, static_cast<char>(ch));
    }
    text[kNewline] = "\n";
    const char * extra[] = {
        "<|im_start|>", "<|im_end|>", "user", "assistant", "system", "hello", "world", "alpha", "beta",
        "gamma", "delta", "turn", "cache", "prefix", "paged", "spec", "smoke", "token", "query", "reply",
        "context", "memory", "server", "client", "status", "health", "<think>", "</think>", "tool",
    };
    for (size_t i = 0; i < std::size(extra); ++i) {
        text[99 + i] = extra[i];
        scores[99 + i] = 1.0f;
    }
    types[99] = types[100] = types[125] = types[126] = 3;
    std::vector<const char *> ptrs;
    for (const auto & t : text) ptrs.push_back(t.c_str());
    gguf_set_arr_str(gguf.get(), "tokenizer.ggml.tokens", ptrs.data(), ptrs.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());

    llama_model_params mparams = llama_model_default_params();
    std::vector<ggml_backend_dev_t> devs;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            devs.push_back(ggml_backend_dev_get(i));
            break;
        }
    }
    devs.push_back(nullptr);
    mparams.devices = devs.data();
    size_t seed = 17;
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data, &seed, mparams));
    REQUIRE(model, "synthetic model init failed");
    llama_model_save_to_file(model.get(), path.c_str());
}

float mmproj_value(uint32_t seed, size_t idx, float scale) {
    uint32_t x = seed * 2654435761u ^ static_cast<uint32_t>(idx * 2246822519u + 0x9e3779b9u);
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    return (static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f) * scale;
}

// Tiny qwen3vl_merger projector (the portable default dense model is Qwen3-VL).
void write_mmproj(const std::string & path) {
    constexpr int n_embd = 32, n_ff = 64, proj_dim = 64, patch = 4, merge = 2, side = 4;
    gguf_context_ptr gctx(gguf_init_empty());
    gguf_set_val_str (gctx.get(), "general.architecture", "clip");
    gguf_set_val_bool(gctx.get(), "clip.has_vision_encoder", true);
    gguf_set_val_str (gctx.get(), "clip.projector_type", "qwen3vl_merger");
    gguf_set_val_bool(gctx.get(), "clip.use_gelu", true);
    gguf_set_val_u32 (gctx.get(), "clip.vision.embedding_length", n_embd);
    gguf_set_val_u32 (gctx.get(), "clip.vision.attention.head_count", 2);
    gguf_set_val_u32 (gctx.get(), "clip.vision.feed_forward_length", n_ff);
    gguf_set_val_u32 (gctx.get(), "clip.vision.block_count", 1);
    gguf_set_val_u32 (gctx.get(), "clip.vision.projection_dim", proj_dim);
    gguf_set_val_f32 (gctx.get(), "clip.vision.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_u32 (gctx.get(), "clip.vision.image_size", side * patch);
    gguf_set_val_u32 (gctx.get(), "clip.vision.patch_size", patch);
    gguf_set_val_u32 (gctx.get(), "clip.vision.spatial_merge_size", merge);
    const float mean[3] = { 0.5f, 0.5f, 0.5f };
    gguf_set_arr_data(gctx.get(), "clip.vision.image_mean", GGUF_TYPE_FLOAT32, mean, 3);
    gguf_set_arr_data(gctx.get(), "clip.vision.image_std", GGUF_TYPE_FLOAT32, mean, 3);

    ggml_init_params params = { 4u * 1024u * 1024u, nullptr, false };
    ggml_context_ptr ctx(ggml_init(params));
    uint32_t seed = 17;
    auto add_f32 = [&](const char * name, int64_t ne0, int64_t ne1 = 1, float scale = 0.08f, float bias = 0.0f) {
        ggml_tensor * t = ne1 == 1 ? ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, ne0)
                                   : ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name);
        auto * data = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) data[i] = bias + mmproj_value(seed, i, scale);
        ++seed;
        gguf_add_tensor(gctx.get(), t);
    };
    auto add_conv = [&](const char * name) {
        ggml_tensor * t = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, patch, patch, 3, n_embd);
        ggml_set_name(t, name);
        auto * data = static_cast<ggml_fp16_t *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) data[i] = ggml_fp32_to_fp16(mmproj_value(seed, i, 0.1f));
        ++seed;
        gguf_add_tensor(gctx.get(), t);
    };
    add_conv("v.patch_embd.weight");
    add_conv("v.patch_embd.weight.1");
    add_f32("v.patch_embd.bias", n_embd);
    add_f32("v.position_embd.weight", n_embd, side * side, 0.15f);
    add_f32("v.blk.0.ln1.weight", n_embd, 1, 0.05f, 1.0f);
    add_f32("v.blk.0.ln1.bias", n_embd);
    add_f32("v.blk.0.attn_qkv.weight", n_embd, 3 * n_embd);
    add_f32("v.blk.0.attn_qkv.bias", 3 * n_embd);
    add_f32("v.blk.0.attn_out.weight", n_embd, n_embd);
    add_f32("v.blk.0.attn_out.bias", n_embd);
    add_f32("v.blk.0.ln2.weight", n_embd, 1, 0.05f, 1.0f);
    add_f32("v.blk.0.ln2.bias", n_embd);
    add_f32("v.blk.0.ffn_up.weight", n_embd, n_ff);
    add_f32("v.blk.0.ffn_up.bias", n_ff);
    add_f32("v.blk.0.ffn_down.weight", n_ff, n_embd);
    add_f32("v.blk.0.ffn_down.bias", n_embd);
    add_f32("v.post_ln.weight", n_embd, 1, 0.05f, 1.0f);
    add_f32("v.post_ln.bias", n_embd);
    add_f32("mm.0.weight", n_embd * merge * merge, n_embd * merge * merge);
    add_f32("mm.0.bias", n_embd * merge * merge);
    add_f32("mm.2.weight", n_embd * merge * merge, proj_dim);
    add_f32("mm.2.bias", proj_dim);
    REQUIRE(gguf_write_to_file(gctx.get(), path.c_str(), false), "cannot write mmproj");
}

std::vector<uint8_t> bmp16() {
    const int w = 16, h = 16, row = w * 3, size = 54 + row * h;
    std::vector<uint8_t> b(size, 0);
    auto put32 = [&](int off, uint32_t v) { for (int i = 0; i < 4; ++i) b[off + i] = (v >> (8 * i)) & 255; };
    b[0] = 'B'; b[1] = 'M'; put32(2, size); put32(10, 54); put32(14, 40); put32(18, w); put32(22, h);
    b[26] = 1; b[28] = 24; put32(34, row * h);
    for (int i = 54; i < size; ++i) b[i] = static_cast<uint8_t>(i * 37);
    return b;
}

struct test_context {
    int failed = 0;
    int passed = 0;

    template<typename F> void run(const char * name, MoeRuntime & runtime, F fn) {
        runtime.restore({});
        try {
            fn();
            ++passed;
            std::cout << "PASS " << name << std::endl;
        } catch (const std::exception & e) {
            ++failed;
            std::cerr << "FAIL " << name << ": " << e.what() << std::endl;
        }
        runtime.cancel();
    }
};

void check_clean(const MoeRuntime & runtime, size_t retained_files) {
    REQUIRE(!runtime.impl->pending_user_turn, "discarded turn remains pending");
    REQUIRE(runtime.impl->pending_media.empty(), "discarded media markers remain pending");
    REQUIRE(runtime.impl->files.size() == retained_files, "wrong retained image count");
}

void complete(MoeRuntime & runtime) {
    bool done = false;
    for (int i = 0; i < 128 && !done; ++i) runtime.next(done);
    REQUIRE(done, "generation did not finish");
}
} // namespace

int main() {
    ggml_backend_load_all();
    llama_backend_init();
    const auto dir = std::filesystem::temp_directory_path() /
        ("test-moe-runtime-media-" + std::to_string(getpid()));
    std::filesystem::create_directories(dir);
    test_context tests;
    try {
        write_model((dir / "model.gguf").string());
        write_mmproj((dir / "mmproj.gguf").string());
        DenseRuntimeOptions opts;
        opts.backend_code = "cpu";
        {
            // No projector configured: submit() fails before posting the request.
            MoeRuntime early((dir / "model.gguf").string(), "", 6000, 512, -1, -1, false, opts);
            REQUIRE(early.start(), early.lastError());
            tests.run("failed_submit_before_post_drops_media", early, [&] {
                const auto frame = bmp16();
                early.addImage(frame.data(), frame.size());
                bool threw = false;
                try {
                    early.submit("abandoned video", 1);
                } catch (const std::exception &) {
                    threw = true;
                }
                REQUIRE(threw, "missing projector should fail before the request is posted");
                early.cancel();
                check_clean(early, 0);
                early.setVisionPath((dir / "mmproj.gguf").string());
                early.submit("text followup", 1);
                REQUIRE(early.impl->pending_user_turn &&
                        early.impl->pending_user_turn->content == "text followup",
                        "failed submit attached its stale frame to the next prompt");
            });
        }
        {
            MoeRuntime runtime((dir / "model.gguf").string(), "", 6000, 512, -1, -1, false, opts);
            runtime.setVisionPath((dir / "mmproj.gguf").string());
            REQUIRE(runtime.start(), runtime.lastError());
            runtime.setSamplingTemperature(0.0f);
            const auto image = bmp16();
            auto second_image = image;
            second_image.back() ^= 0x7f;
            const auto add_image = [&](const std::vector<uint8_t> & bytes) {
                runtime.addImage(bytes.data(), bytes.size());
            };

            tests.run("borrow_cancels_only_submitted_media", runtime, [&] {
                runtime.restore({{"user", "history", {image}}, {"assistant", "reply", {}}});
                add_image(second_image);
                runtime.submit("abandoned video", 1);
                mobiinfer::BorrowedLlmHandles handles{};
                REQUIRE(runtime.acquireBorrowedLlm(handles, 0), "borrow failed");
                try {
                    check_clean(runtime, 1);
                } catch (...) {
                    runtime.releaseBorrowedLlm();
                    throw;
                }
                runtime.releaseBorrowedLlm();
                REQUIRE(runtime.impl->files.front() == image, "borrow discarded the history image");
            });
            tests.run("reset_and_restore_submitted_turns", runtime, [&] {
                add_image(image);
                runtime.submit("reset me", 1);
                runtime.reset();
                check_clean(runtime, 0);
                add_image(second_image);
                runtime.submit("restore over me", 1);
                runtime.restore({{"user", "history", {image}}, {"assistant", "reply", {}}});
                check_clean(runtime, 1);
                add_image(second_image);
                runtime.submit("discard new", 1);
                runtime.cancel();
                check_clean(runtime, 1);
                REQUIRE(runtime.impl->files.front() == image, "restore left a wrong pending count");
            });
            tests.run("cancel_before_submit_keeps_queued_frames", runtime, [&] {
                // Nothing was submitted yet: frames queued for the next prompt stay queued.
                add_image(image);
                runtime.cancel();
                runtime.cancel();
                REQUIRE(runtime.impl->files.size() == 1, "queued frame was dropped before submit");
                REQUIRE(runtime.impl->pending_media == get_media_marker(), "queued marker was dropped before submit");
                runtime.submit("question", 1);
                REQUIRE(runtime.impl->pending_user_turn &&
                        runtime.impl->pending_user_turn->content == get_media_marker() + std::string("question"),
                        "submitted turn lost its queued frame");
                runtime.cancel();
                check_clean(runtime, 0);
            });
            tests.run("cancel_before_first_result", runtime, [&] {
                add_image(image);
                runtime.submit("old question", 1);
                REQUIRE(runtime.impl->pending_user_turn, "turn was not queued");
                runtime.cancel();
                std::cout << "after cancel: pending_media_bytes=" << runtime.impl->pending_media.size()
                          << " retained_files=" << runtime.impl->files.size() << std::endl;
                check_clean(runtime, 0);
            });
            tests.run("next_video_excludes_cancelled_frames", runtime, [&] {
                add_image(image);
                runtime.submit("old video", 1);
                runtime.cancel();
                add_image(second_image);
                runtime.submit("new video", 1);
                REQUIRE(runtime.impl->pending_user_turn, "next turn was not queued");
                REQUIRE(runtime.impl->pending_user_turn->content == get_media_marker() + std::string("new video"),
                        "next turn inherited old media markers");
                REQUIRE(runtime.impl->files.size() == 1 &&
                        runtime.impl->files.front() == second_image, "next turn inherited old image bytes");
            });
            tests.run("restored_history_survives_cancel", runtime, [&] {
                runtime.restore({{"user", "historical video", {image}}, {"assistant", "reply", {}}});
                add_image(second_image);
                runtime.submit("cancel this", 1);
                runtime.cancel();
                check_clean(runtime, 1);
                REQUIRE(runtime.impl->files.front() == image, "committed image was lost or reordered");
                REQUIRE(runtime.impl->messages.size() == 2, "cancel committed a user turn");
                runtime.submit("text followup", 1);
                REQUIRE(runtime.impl->pending_user_turn->content == "text followup", "stale pending marker");
                complete(runtime);
                check_clean(runtime, 1);
            });
            tests.run("completed_media_turn_survives_cancel", runtime, [&] {
                add_image(image);
                runtime.submit("describe", 1);
                complete(runtime);
                runtime.cancel();
                check_clean(runtime, 1);
                REQUIRE(runtime.impl->messages.front().role == "user", "user turn was not committed");
                add_image(second_image);
                runtime.submit("discard", 1);
                runtime.cancel();
                check_clean(runtime, 1);
                REQUIRE(runtime.impl->files.front() == image, "completed image was replaced");
            });
            tests.run("partial_media_turn_survives_cancel", runtime, [&] {
                add_image(image);
                runtime.submit("describe", 8);
                bool done = false;
                const auto chunk = runtime.next(done);
                REQUIRE(!done && !chunk.empty(), "fixture did not produce a partial result");
                REQUIRE(!runtime.impl->pending_user_turn, "first output did not commit user");
                runtime.cancel();
                check_clean(runtime, 1);
            });
            tests.run("repeated_frame_cancellation", runtime, [&] {
                for (int turn = 0; turn < 16; ++turn) {
                    for (int frame = 0; frame < 64; ++frame) add_image(image);
                    runtime.submit("video", 1);
                    runtime.cancel();
                    check_clean(runtime, 0);
                }
            });
            tests.run("invalid_image_cleanup", runtime, [&] {
                const std::vector<uint8_t> invalid{1, 2, 3, 4};
                add_image(invalid);
                runtime.submit("invalid image", 1);
                bool threw = false;
                try {
                    complete(runtime);
                } catch (const std::exception &) {
                    threw = true;
                }
                REQUIRE(threw, "invalid image unexpectedly accepted");
                // next()'s error branch must clean up even before the caller's
                // redundant cancel() (as in the Kotlin exception handler).
                check_clean(runtime, 0);
            });
            tests.run("restore_and_reset_drop_pending_media", runtime, [&] {
                add_image(second_image);
                runtime.restore({{"user", "restored", {image}}, {"assistant", "reply", {}}});
                check_clean(runtime, 1);
                add_image(second_image);
                runtime.reset();
                check_clean(runtime, 0);
                REQUIRE(runtime.impl->messages.empty(), "reset retained history");
            });
        }
        std::filesystem::remove_all(dir);
        llama_backend_free();
        std::cout << "RESULT " << tests.passed << " passed, " << tests.failed << " failed" << std::endl;
        return tests.failed ? 1 : 0;
    } catch (const std::exception & e) {
        std::cerr << "HARNESS ERROR: " << e.what() << std::endl;
        std::filesystem::remove_all(dir);
        return 2;
    }
}
