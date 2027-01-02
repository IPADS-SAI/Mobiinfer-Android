// Real DenseSession / mtmd / llama_decode coverage, with a small CPU Qwen3-VL
// graph and the in-tree Qwen vocabulary. No network or downloaded weights.
// Only setup and inspection use private fields (-fno-access-control). Chat
// transitions call production methods; controlled logits select rare byte tokens.
#include "jni_dense_session.h"
#include "jni_utf8.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "src/llama-model-saver.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

#define REQUIRE(cond, msg) do { if (!(cond)) throw std::runtime_error(msg); } while (0)
#include "dense-jni-host/tiny-projector.h"

// The fixture never creates the optional portable MoE provider. Unused device
// policy and MoE sections in the production lifecycle TU are garbage-collected.
extern "C" [[noreturn]] void unused_provider_dtor() asm("_ZN12portable_moe8ProviderD1Ev");
extern "C" [[noreturn]] void unused_provider_dtor() { std::abort(); }

using namespace mobiinfer;
static constexpr llama_token kPartial = 136516; // "インター" + E3 83
static float temperature = kSamplingTempDefault;

static void tensor_data(ggml_tensor * t, void *) {
    REQUIRE(t->type == GGML_TYPE_F32, "unexpected fixture tensor type");
    std::vector<float> data(ggml_nelements(t), 0.0f);
    const std::string name(t->name);
    if (name == "token_embd.weight" || name.find("norm.weight") != std::string::npos) {
        std::fill(data.begin(), data.end(), 1.0f);
    } else if (name == "output.weight") {
        std::fill(data.begin() + kPartial * 64, data.begin() + (kPartial + 1) * 64, 10.0f);
    }
    ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
}

static llama_model_ptr make_model(const char * vocab_path) {
    gguf_context_ptr gguf(gguf_init_from_file(vocab_path, {true, nullptr}));
    REQUIRE(gguf, "missing in-tree Qwen vocabulary");
    llama_model_saver ms(LLM_ARCH_QWEN3VL, gguf.get());
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE, "qwen3vl");
    ms.add_kv(LLM_KV_CONTEXT_LENGTH, uint32_t(4096));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH, uint32_t(64));
    ms.add_kv(LLM_KV_BLOCK_COUNT, uint32_t(1));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, uint32_t(128));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, uint32_t(2));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-6f);
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT, uint32_t(32));
    const int32_t sections[] = {8, 4, 4, 0};
    gguf_set_arr_data(gguf.get(), "qwen3vl.rope.dimension_sections", GGUF_TYPE_INT32, sections, 4);
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    ggml_backend_dev_t devices[] = {nullptr};
    mp.devices = devices;
    llama_model_ptr model(llama_model_init_from_user(gguf.get(), tensor_data, nullptr, mp));
    REQUIRE(model, "tiny Qwen3-VL model init failed");
    return model;
}

static DenseSessionCallbacks callbacks() {
    DenseSessionCallbacks c;
    c.get_sampling_temperature = [] { return temperature; };
    c.make_cpu_openmp_blocktime_guard = [] { return ScopedOpenmpBlocktime(false, 0, 0, nullptr); };
    c.tight_htp_vmem = [] { return false; };
    return c;
}

struct FakeJString { std::vector<uint16_t> chars; };
struct FakeJniEnv {
    FakeJString result;
    FakeJString * NewString(const uint16_t * p, int32_t n) {
        result.chars.assign(p, p + n);
        return &result;
    }
};

class Session {
public:
    DenseSession s{callbacks()};
    std::string delivered;
    std::vector<uint16_t> java_text;

    Session(llama_model * model, mtmd_context * vision, int n_ctx = 512) {
        s.model_ = model;
        s.ctx_vision_ = vision;
        auto cp = llama_context_default_params();
        cp.n_ctx = n_ctx;
        cp.n_batch = cp.n_ubatch = 64;
        cp.n_threads = cp.n_threads_batch = 2;
        s.context_ = llama_init_from_model(model, cp);
        REQUIRE(s.context_, "context init failed");
        s.n_ctx_ = llama_n_ctx(s.context_);
        s.batch_size_ = 64;
        s.batch_ = llama_batch_init(64, 0, 1);
        s.chat_templates_ = common_chat_templates_init(model, "");
        s.sampler_ = s.new_sampler(temperature);
        s.sampler_applied_temp_ = temperature;
        REQUIRE(s.apply_system_prompt("system", false) == 0, "system prompt failed");
    }
    ~Session() {
        common_sampler_free(s.sampler_);
        llama_batch_free(s.batch_);
        llama_free(s.context_);
        s.ctx_vision_ = nullptr;
        s.model_ = nullptr;
    }
    void prompt(const std::string & text = "hello", int limit = 10) {
        std::string err;
        REQUIRE(s.process_user_prompt(text, limit, {}, err) == 0, "prompt failed: " + err);
    }
    llama_token token(const std::string & bytes) {
        const auto * vocab = llama_model_get_vocab(s.model_);
        for (int i = 0; i < llama_vocab_n_tokens(vocab); ++i) {
            if (common_token_to_piece(s.context_, i) == bytes) return i;
        }
        throw std::runtime_error("fixture vocabulary lacks requested piece");
    }
    DenseTokenStep next(llama_token selected = -1) {
        if (selected >= 0) {
            float * logits = llama_get_logits_ith(s.context_, -1);
            const int n = llama_vocab_n_tokens(llama_model_get_vocab(s.model_));
            std::fill(logits, logits + n, -1e6f);
            logits[selected] = 100;
        }
        const auto step = s.generate_next_token();
        // Same done gate and UTF-16 conversion as llama_jni.cpp.
        if (!step.done) {
            delivered += step.text;
            FakeJniEnv env;
            const auto * str = jni_utf8::new_jstring(&env, step.text);
            java_text.insert(java_text.end(), str->chars.begin(), str->chars.end());
        }
        return step;
    }
    void expect(const std::string & text) {
        REQUIRE(delivered == text, "delivered bytes differ: expected " + text + ", got " + delivered);
        REQUIRE(java_text == jni_utf8::utf8_to_utf16(text), "JNI UTF-16 text differs");
    }
};

int main(int argc, char ** argv) {
    int pass = 0, fail = 0;
    try {
        llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
        mtmd_helper_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
        ggml_backend_load_all();
        auto model = make_model(argc > 1 ? argv[1] : "models/ggml-vocab-qwen2.gguf");
        const auto tmp = std::filesystem::temp_directory_path() / ("dense-stream-" + std::to_string(getpid()) + ".gguf");
        write_mmproj(tmp.string());
        auto vp = mtmd_context_params_default();
        vp.use_gpu = false;
        vp.n_threads = 2;
        vp.print_timings = false;
        mtmd_context * vision = mtmd_init_from_file(tmp.c_str(), model.get(), vp);
        std::filesystem::remove(tmp);
        REQUIRE(vision, "projector init failed");
        const auto run = [&](const std::string & name, const std::function<void()> & fn) {
            try { fn(); ++pass; std::cout << "PASS " << name << '\n'; }
            catch (const std::exception & e) { ++fail; std::cout << "FAIL " << name << ": " << e.what() << '\n'; }
        };
        for (bool with_vision : {false, true}) {
            const std::string path = with_vision ? "mtmd/" : "text/";
            auto * v = with_vision ? vision : nullptr;
            for (const std::string end : {"limit", "cancel", "eog"}) {
                run(path + end + "-preserves-complete-prefix", [&] {
                    Session q(model.get(), v);
                    q.prompt("hello", end == "limit" ? 1 : 10);
                    REQUIRE(common_token_to_piece(q.s.context_, kPartial) == "インター\xe3\x83", "real Qwen token changed");
                    REQUIRE(!q.next().done, "first token unexpectedly done");
                    if (end == "cancel") q.s.cancel_generation();
                    else if (end == "eog") REQUIRE(q.next(llama_vocab_eos(llama_model_get_vocab(model.get()))).done, "EOG not done");
                    else REQUIRE(q.next().done, "limit not done");
                    q.expect("インター");
                });
            }
            run(path + "continuation-completes-tail", [&] {
                Session q(model.get(), v);
                q.prompt(); q.next(); q.next(q.token("\xb3"));
                q.expect("インターン");
                REQUIRE(q.s.cached_token_chars_.empty(), "completed tail retained");
            });
            for (const std::string word : {"é", "中", "😀"}) {
                run(path + "split-" + word, [&] {
                    Session q(model.get(), v); q.prompt();
                    for (size_t i = 0; i < word.size(); ++i) {
                        q.next(q.token(word.substr(i, 1)));
                        if (i + 1 < word.size()) q.expect("");
                    }
                    q.expect(word);
                });
            }
            run(path + "ascii-and-malformed-byte", [&] {
                Session q(model.get(), v); q.prompt();
                q.next(q.token("A")); q.next(q.token("\xff")); q.next(q.token("B"));
                REQUIRE(q.java_text == std::vector<uint16_t>({'A', 0xFFFD, 'B'}), "malformed byte conversion regressed");
            });
            run(path + "live-temperature", [&] {
                Session q(model.get(), v);
                temperature = 0.0f; q.prompt();
                REQUIRE(common_sampler_is_greedy_argmax_eligible(q.s.sampler_), "greedy UI temperature ignored");
                temperature = kSamplingTempDefault; q.prompt();
                REQUIRE(!common_sampler_is_greedy_argmax_eligible(q.s.sampler_), "interactive UI temperature ignored");
            });
        }
        run("mtmd/context-full-preserves-complete-prefix", [&] {
            Session q(model.get(), vision, 64);
            REQUIRE(!llama_memory_can_shift(llama_get_memory(q.s.context_)), "Qwen3-VL unexpectedly shiftable");
            std::string message;
            for (int i = 0; i < q.s.n_ctx_; ++i) {
                const auto formatted = "<|im_start|>user\n" + message + "<|im_end|>\n<|im_start|>assistant\n";
                const auto n = common_tokenize(q.s.context_, formatted, false, true).size();
                if (q.s.current_position_ + int(n) == q.s.n_ctx_ - DenseSession::kOverflowHeadroom - 1) break;
                message += " a";
            }
            q.prompt(message);
            REQUIRE(q.s.current_position_ == q.s.n_ctx_ - DenseSession::kOverflowHeadroom - 1, "fixture did not fill context: position=" + std::to_string(q.s.current_position_) + " capacity=" + std::to_string(q.s.n_ctx_));
            q.next();
            REQUIRE(q.next().done && q.s.was_context_truncated(), "context-full path not reached");
            q.expect("インター");
        });
        mtmd_free(vision);
    } catch (const std::exception & e) {
        ++fail;
        std::cerr << "FAIL fixture: " << e.what() << '\n';
    }
    std::cout << "RESULT " << pass << " passed, " << fail << " failed\n";
    return fail == 0 ? 0 : 1;
}
