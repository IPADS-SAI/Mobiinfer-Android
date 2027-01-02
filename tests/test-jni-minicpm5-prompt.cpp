// Host regression for the standard MiniCPM5 GGUF's direct JNI text path.
// Run via CTest or run-jni-minicpm5-prompt-test.sh (also supports dev A/B).
// A tiny real MiniCPM5 graph carries the checked-in model template in GGUF
// metadata. Decode/KV-clear wrappers observe the actual prompt token IDs;
// common_chat_templates_apply supplies the independent full-history oracle.
// Private access is limited to fixture setup and inspection. Conversation
// operations use the public session API. No Android runtime or sockets needed.
#include "jni_dense_session.h"
#include "ggml-cpp.h"
#include "llama-cpp.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>

using namespace mobiinfer;

static constexpr llama_token kAnswer = 4;
static constexpr llama_token kImEnd  = 8;
static std::map<llama_pos, llama_token> observed;

static void require(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// This fixture has no external expert provider. Unused device-policy sections
// are removed by the linker's section GC; trap accidental provider use.
extern "C" [[noreturn]] void unused_provider_dtor() asm("_ZN12portable_moe8ProviderD1Ev");
extern "C" [[noreturn]] void unused_provider_dtor() { std::abort(); }

extern "C" int __real_llama_decode(llama_context *, llama_batch);
extern "C" int __wrap_llama_decode(llama_context * ctx, llama_batch batch) {
    const int rc = __real_llama_decode(ctx, batch);
    if (!rc && batch.token) {
        for (int i = 0; i < batch.n_tokens; ++i) {
            observed[batch.pos[i]] = batch.token[i];
        }
    }
    return rc;
}

extern "C" void __real_llama_memory_clear(llama_memory_t, bool);
extern "C" void __wrap_llama_memory_clear(llama_memory_t memory, bool data) {
    __real_llama_memory_clear(memory, data);
    observed.clear();
}

static std::string escaped(const std::string & text) {
    std::string result;
    for (char c : text) {
        result += c == '\n' ? "\\n" : std::string(1, c);
    }
    return result;
}

static llama_model_ptr make_model(const std::string & source, const std::string & arch = "minicpm5_moe") {
    gguf_context_ptr gguf(gguf_init_empty());
    gguf_set_val_str(gguf.get(), "general.architecture", arch.c_str());
    const std::pair<const char *, uint32_t> dimensions[] = {
        {"context_length", 2048}, {"embedding_length", 32}, {"block_count", 1},
        {"feed_forward_length", 64}, {"attention.head_count", 1}, {"attention.head_count_kv", 1},
        {"leading_dense_block_count", 0}, {"expert_count", 2}, {"expert_used_count", 1},
        {"expert_feed_forward_length", 32},
    };
    for (const auto & [key, value] : dimensions) {
        gguf_set_val_u32(gguf.get(), (arch + "." + key).c_str(), value);
    }
    gguf_set_val_f32(gguf.get(), (arch + ".attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
    gguf_set_val_f32(gguf.get(), (arch + ".expert_weights_scale").c_str(), 1.0f);
    gguf_set_val_bool(gguf.get(), (arch + ".expert_weights_norm").c_str(), true);
    if (arch == "qwen35moe") {
        // One full-attention layer suffices for the image-rejection control.
        const std::pair<const char *, uint32_t> qwen_dimensions[] = {
            {"full_attention_interval", 1}, {"expert_shared_feed_forward_length", 32},
            {"ssm.conv_kernel", 4}, {"ssm.inner_size", 32}, {"ssm.state_size", 32},
            {"ssm.time_step_rank", 1}, {"ssm.group_count", 1},
        };
        for (const auto & [key, value] : qwen_dimensions) {
            gguf_set_val_u32(gguf.get(), (arch + "." + key).c_str(), value);
        }
        const uint32_t sections[] = {8, 8, 0, 0};
        gguf_set_arr_data(gguf.get(), (arch + ".rope.dimension_sections").c_str(), GGUF_TYPE_UINT32, sections, 4);
    }
    gguf_set_val_str(gguf.get(), "tokenizer.ggml.model", "llama");
    gguf_set_val_str(gguf.get(), "tokenizer.chat_template", source.c_str());
    // No SPM dummy space at independently tokenized fragment boundaries.
    gguf_set_val_bool(gguf.get(), "tokenizer.ggml.add_space_prefix", false);
    gguf_set_val_bool(gguf.get(), "tokenizer.ggml.add_bos_token", false);
    std::vector<const char *> tokens = {
        "<unk>", "<s>", "</s>", "▁", "a", "b", "c", "<|im_start|>", "<|im_end|>",
    };
    std::vector<int32_t> types = {2, 3, 3, 1, 1, 1, 1, 3, 3};
    std::array<std::array<char, 7>, 256> bytes{};
    for (unsigned i = 0; i < bytes.size(); ++i) {
        std::snprintf(bytes[i].data(), bytes[i].size(), "<0x%02X>", i);
        tokens.push_back(bytes[i].data());
        types.push_back(6);
    }
    const std::vector<float> scores(tokens.size(), 0.0f);
    gguf_set_val_u32(gguf.get(), (arch + ".vocab_size").c_str(), tokens.size());
    gguf_set_arr_str(gguf.get(), "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.eos_token_id", 2);
    gguf_set_val_u32(gguf.get(), "tokenizer.ggml.unknown_token_id", 0);
    ggml_backend_dev_t devices[] = {nullptr};
    auto params = llama_model_default_params();
    params.devices = devices;
    params.n_gpu_layers = 0;
    return llama_model_ptr(llama_model_init_from_user(gguf.get(), [](ggml_tensor * tensor, void *) {
        const std::vector<float> values(ggml_nelements(tensor), 0.03f);
        ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
    }, nullptr, params));
}

static DenseSessionCallbacks callbacks() {
    DenseSessionCallbacks cb;
    cb.get_sampling_temperature = [] { return 0.0f; };
    cb.make_cpu_openmp_blocktime_guard = [] { return ScopedOpenmpBlocktime(false, 0, 0, nullptr); };
    cb.tight_htp_vmem = [] { return false; };
    return cb;
}

struct Session {
    DenseSession s{callbacks()};
    Session(llama_model * model, bool thinking) {
        s.model_ = model;
        auto params = llama_context_default_params();
        params.n_ctx = 2048;
        params.n_batch = params.n_ubatch = 512;
        params.n_threads = params.n_threads_batch = 1;
        s.context_ = llama_init_from_model(model, params);
        require(s.context_, "context init failed");
        s.n_ctx_ = llama_n_ctx(s.context_);
        s.batch_size_ = 512;
        s.batch_ = llama_batch_init(512, 0, 1);
        s.chat_templates_ = common_chat_templates_init(model, "");
        s.sampler_ = s.new_sampler(0.0f);
        s.sampler_applied_temp_ = 0.0f;
        s.set_enable_thinking(thinking);
        observed.clear();
    }
    ~Session() {
        common_sampler_free(s.sampler_);
        s.sampler_ = nullptr;
        llama_batch_free(s.batch_);
        s.batch_ = {};
        llama_free(s.context_);
        s.context_ = nullptr;
        s.model_ = nullptr;
    }
    void user(const char * text, int limit = 16) {
        std::string error;
        require(s.process_user_prompt(text, limit, {}, error) == 0, "user prompt failed");
    }
    DenseTokenStep token(llama_token id) {
        float * logits = llama_get_logits_ith(s.context_, -1);
        const int count = llama_vocab_n_tokens(llama_model_get_vocab(s.model_));
        std::fill(logits, logits + count, -1000.0f);
        logits[id] = 1000.0f;
        return s.generate_next_token();
    }
};

static bool compare(Session & session, const char * name, const std::vector<RestoreTurn> & turns,
                    bool thinking, bool generate) {
    common_chat_templates_inputs inputs;
    inputs.use_jinja = true;
    inputs.enable_thinking = thinking;
    inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    inputs.add_generation_prompt = generate;
    for (const auto & turn : turns) {
        common_chat_msg message;
        message.role = turn.role;
        message.content = turn.text;
        inputs.messages.push_back(std::move(message));
    }
    auto & s = session.s;
    const std::string expected_text = common_chat_templates_apply(s.chat_templates_.get(), inputs).prompt;
    const auto expected = common_tokenize(s.context_, expected_text, true, true);
    std::vector<llama_token> actual;
    std::string actual_text;
    for (const auto & [position, token] : observed) {
        require(position == static_cast<llama_pos>(actual.size()), "non-contiguous KV observation");
        actual.push_back(token);
        actual_text += common_token_to_piece(s.context_, token, true);
    }
    require(s.current_position_ == static_cast<llama_pos>(actual.size()), "position counter mismatch");
    const bool ok = actual == expected;
    std::cout << (ok ? "PASS " : "FAIL ") << name << " thinking=" << thinking
              << " actual_tokens=" << actual.size() << " expected_tokens=" << expected.size() << '\n';
    if (!ok) {
        std::cout << "actual=" << escaped(actual_text) << "\nexpected=" << escaped(expected_text) << '\n';
    }
    return ok;
}

static void quiet_log(ggml_log_level, const char *, void *) {}

int main(int argc, char ** argv) {
    try {
        require(argc == 2, "usage: test-jni-minicpm5-prompt MODEL_TEMPLATE");
        std::ifstream input(argv[1]);
        require(input.good(), "template open failed");
        const std::string source((std::istreambuf_iterator<char>(input)), {});
        llama_log_set(quiet_log, nullptr);
        llama_backend_init();
        auto model = make_model(source);
        require(bool(model), "model init failed");
        int passed = 0;
        int failed = 0;
        const auto check = [&](Session & s, const char * name, const std::vector<RestoreTurn> & turns,
                               bool thinking, bool generate) {
            (compare(s, name, turns, thinking, generate) ? passed : failed)++;
        };
        for (bool thinking : {false, true}) {
            {
                Session s(model.get(), thinking);
                s.user("b");
                check(s, "fresh", {{"user", "b", {}}}, thinking, true);
            }
            {
                Session s(model.get(), thinking);
                require(s.s.apply_system_prompt("Short answers.", false) == 0, "system prompt failed");
                s.user("b");
                check(s, "system", {{"system", "Short answers.", {}}, {"user", "b", {}}}, thinking, true);
            }
            for (const char * answer : {"a", "<think>reasoning</think>\n\na"}) {
                Session s(model.get(), thinking);
                std::vector<RestoreTurn> turns = {
                    {"system", "Short answers.", {}}, {"user", "b", {}}, {"assistant", answer, {}},
                };
                require(s.s.restore_history(turns) == 0, "restore failed");
                check(s, "restore", turns, thinking, false);
                s.user("c");
                turns.push_back({"user", "c", {}});
                check(s, "restore-followup", turns, thinking, true);
            }
            {
                Session s(model.get(), thinking);
                require(s.s.restore_history({{"system", "Short answers.", {}}}) == 0, "system-only restore failed");
                s.user("b");
                check(s, "system-only-restore", {{"system", "Short answers.", {}}, {"user", "b", {}}}, thinking, true);
            }
            {
                // Tools and custom roles are off by default, so ordinary chat
                // may have no system message at all.
                Session s(model.get(), thinking);
                std::vector<RestoreTurn> turns = {{"user", "b", {}}, {"assistant", "a", {}}};
                require(s.s.restore_history(turns) == 0, "restore without system failed");
                check(s, "restore-no-system", turns, thinking, false);
                s.user("c");
                turns.push_back({"user", "c", {}});
                check(s, "restore-no-system-followup", turns, thinking, true);
            }
        }
        for (int ending = 0; ending < 3; ++ending) {
            Session s(model.get(), false);
            s.user("b", ending == 1 ? 1 : 16);
            require(!s.token(kAnswer).done, "answer stopped early");
            if (ending == 2) {
                s.s.cancel_generation();
            } else {
                require(s.token(kImEnd).done, "reply failed to stop");
            }
            s.user("c");
            check(s, ending == 0 ? "eog-followup" : ending == 1 ? "limit-followup" : "cancel-followup",
                  {{"user", "b", {}}, {"assistant", "a", {}}, {"user", "c", {}}}, false, true);
        }
        for (bool thinking : {false, true}) {
            for (const char * text : {"Describe this.", ""}) {
                Session s(model.get(), thinking);
                std::vector<RestoreTurn> turns = {
                    {"user", text, {{0x42}}}, {"assistant", "A cat.", {}},
                };
                const int rc = s.s.restore_history(turns);
                const bool ok = rc == 0;
                (ok ? passed : failed)++;
                std::cout << (ok ? "PASS " : "FAIL ") << "image-restore thinking=" << thinking
                          << " image_only=" << turns[0].text.empty() << " rc=" << rc << " expected_rc=0\n";
                // The generic no-projector path ignores images and uses a space
                // for an empty user message. Render that text-only history.
                turns[0].images.clear();
                if (turns[0].text.empty()) {
                    turns[0].text = " ";
                }
                check(s, "image-restore-text", turns, thinking, false);
                if (ok) {
                    s.user("c");
                    turns.push_back({"user", "c", {}});
                    check(s, "image-restore-followup", turns, thinking, true);
                }
            }
        }
        auto qwen_model = make_model(source, "qwen35moe");
        require(bool(qwen_model), "Qwen control model init failed");
        for (bool thinking : {false, true}) {
            Session s(qwen_model.get(), thinking);
            const int rc = s.s.restore_history({{"user", "Describe this.", {{0x42}}}, {"assistant", "A cat.", {}}});
            const bool ok = rc == 2 && observed.empty() && s.s.current_position_ == 0;
            (ok ? passed : failed)++;
            std::cout << (ok ? "PASS " : "FAIL ") << "qwen35moe-image-restore thinking=" << thinking
                      << " rc=" << rc << " expected_rc=2 tokens=" << observed.size() << '\n';
        }
        std::cout << "RESULT " << passed << " passed, " << failed << " failed\n";
        return failed ? 1 : 0;
    } catch (const std::exception & error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
