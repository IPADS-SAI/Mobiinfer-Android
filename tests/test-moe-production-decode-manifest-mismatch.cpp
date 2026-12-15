// Regression test for B04/C02,C17: production model loading must reject a
// mismatched external MoE expert manifest with a visible error, and a valid
// manifest restored in the SAME process must load and decode successfully.
//
// The original T0031 fixture is read-only.  The test copies manifest.json and
// layer_000.bin into the scratch directory passed as argv[3], mutates only that
// copy, and never writes to argv[2] (the fixture experts directory).
//
// From the repository root, set LIB to a production build's library directory.
// c++ -std=c++17 -Iinclude -Iggml/include tests/test-moe-production-decode-manifest-mismatch.cpp -L"$LIB" -lllama -lggml -lggml-base -o check-manifest
// LD_LIBRARY_PATH="$LIB" ./check-manifest "$MODEL" "$EXPERTS" "$(mktemp -d)/work"

#include "ggml-backend.h"
#include "llama.h"
#include "../vendor/nlohmann/json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
#include <unistd.h>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

struct log_line {
    ggml_log_level level;
    std::string text;
};

int g_failures = 0;

void fail(const char * what) {
    ++g_failures;
    std::fprintf(stderr, "FAIL: %s\n", what);
}

void expect_true(bool ok, const char * what) {
    if (!ok) {
        fail(what);
    }
}

std::string read_text(const fs::path & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("failed to open for read: " + path.string());
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void write_text(const fs::path & path, const std::string & text) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        throw std::runtime_error("failed to open for write: " + path.string());
    }
    out.write(text.data(), (std::streamsize) text.size());
    out.flush();
    if (!out.good()) {
        throw std::runtime_error("failed to write: " + path.string());
    }
}

void on_log(ggml_log_level level, const char * text, void * user_data) {
    auto * logs = static_cast<std::vector<log_line> *>(user_data);
    if (text != nullptr) {
        logs->push_back({level, std::string(text)});
    }
}

bool has_error(const std::vector<log_line> & logs, const std::string & needle) {
    for (const auto & entry : logs) {
        if (entry.level == GGML_LOG_LEVEL_ERROR &&
            entry.text.find(needle) != std::string::npos) {
            return true;
        }
    }
    return false;
}

void print_error(const std::vector<log_line> & logs, const std::string & needle) {
    for (const auto & entry : logs) {
        if (entry.level == GGML_LOG_LEVEL_ERROR &&
            entry.text.find(needle) != std::string::npos) {
            std::fprintf(stderr, "  visible_error: %s", entry.text.c_str());
            if (!entry.text.empty() && entry.text.back() != '\n') {
                std::fputc('\n', stderr);
            }
        }
    }
}

llama_model * load_experts_model(const char * model_path,
                                 const std::string & experts_dir,
                                 std::vector<log_line> & logs) {
    logs.clear();
    llama_model_params params = llama_model_default_params();
    params.n_gpu_layers = 0;
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    params.use_mmap = false;
    params.use_extra_bufts = false;
    params.moe_experts_path = experts_dir.c_str();
    params.moe_slot_bank = 4;
    return llama_model_load_from_file(model_path, params);
}

void expect_rejected(const char * model_path,
                     const std::string & work_experts,
                     const std::string & name,
                     const json & bad_manifest,
                     const std::string & expected_error,
                     std::vector<log_line> & logs) {
    write_text(fs::path(work_experts) / "manifest.json", bad_manifest.dump(2) + "\n");

    llama_model * model = load_experts_model(model_path, work_experts, logs);
    if (model != nullptr) {
        llama_model_free(model);
        std::fprintf(stderr, "FAIL mismatch=%s: model load unexpectedly succeeded\n", name.c_str());
        fail("mismatch unexpectedly accepted");
        return;
    }
    if (!has_error(logs, expected_error)) {
        std::fprintf(stderr, "FAIL mismatch=%s: visible error marker not found: %s\n",
                     name.c_str(), expected_error.c_str());
        std::fprintf(stderr, "  captured_log_count=%zu\n", logs.size());
        for (const auto & entry : logs) {
            if (entry.level == GGML_LOG_LEVEL_ERROR) {
                std::fprintf(stderr, "  error_log: %s", entry.text.c_str());
                if (!entry.text.empty() && entry.text.back() != '\n') {
                    std::fputc('\n', stderr);
                }
            }
        }
        fail("mismatch missing visible error");
        return;
    }
    std::printf("PASS mismatch=%s rejected with visible error\n", name.c_str());
    print_error(logs, expected_error);
}

bool select_greedy_token(llama_context * ctx, int32_t vocab_size, llama_token & out_token) {
    const float * logits = llama_get_logits_ith(ctx, -1);
    if (logits == nullptr) {
        return false;
    }
    llama_token best_id = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < vocab_size; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) {
            return false;
        }
        if (i == 0 || v > best_val) {
            best_val = v;
            best_id = (llama_token) i;
        }
    }
    out_token = best_id;
    return true;
}

void decode_after_recovery(llama_model * model) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 64;
    cparams.n_batch = 4;
    cparams.n_ubatch = 4;
    cparams.n_threads = 2;
    cparams.n_threads_batch = 2;
    cparams.offload_kqv = false;
    cparams.op_offload = false;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        fail("context init failed after valid manifest recovery");
        return;
    }

    const int32_t kVocabSize = llama_vocab_n_tokens(llama_model_get_vocab(model));
    if (kVocabSize != 32) {
        fail("expected a 32-token fixture vocabulary");
        llama_free(ctx);
        return;
    }
    constexpr int kDecodeSteps = 4;
    const llama_token expected[] = { 16, 31, 31, 31, 31 };

    llama_token prompt[2] = { 1, 2 };
    int32_t rc = llama_decode(ctx, llama_batch_get_one(prompt, 2));
    expect_true(rc == 0, "initial llama_decode failed after valid manifest recovery");

    std::vector<llama_token> generated;
    llama_token next = 0;
    if (rc == 0 && select_greedy_token(ctx, kVocabSize, next)) {
        generated.push_back(next);
        for (int step = 0; step < kDecodeSteps; ++step) {
            rc = llama_decode(ctx, llama_batch_get_one(&next, 1));
            if (rc != 0 || !select_greedy_token(ctx, kVocabSize, next)) {
                fail("llama_decode failed after valid manifest recovery");
                break;
            }
            generated.push_back(next);
        }
    } else {
        fail("logit selection failed after valid manifest recovery");
    }

    const auto total_unique = llama_moe_total_unique(ctx);
    const auto total_miss = llama_moe_total_miss(ctx);
    std::printf("recovered_decode pid=%d tokens:", (int) getpid());
    for (llama_token id : generated) {
        std::printf(" %d", (int) id);
    }
    std::printf(" moe_total_unique=%lld moe_total_miss=%lld\n",
                (long long) total_unique, (long long) total_miss);

    expect_true(generated.size() == 5, "expected 5 generated token ids");
    if (generated.size() == 5) {
        bool same = true;
        for (size_t i = 0; i < 5; ++i) {
            same = same && generated[i] == expected[i];
        }
        expect_true(same, "recovered decode token ids differ from T0031 baseline [16,31,31,31,31]");
    }
    expect_true((int64_t) total_unique > 0, "expected positive moe_total_unique");
    expect_true((int64_t) total_miss > 0, "expected positive moe_total_miss");

    llama_free(ctx);
}

} // namespace

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::fprintf(stderr,
                     "usage: %s <tiny-full.gguf> <source-experts-dir> <scratch-work-dir>\n",
                     argc > 0 ? argv[0] : "test");
        return 2;
    }

    const char * model_path = argv[1];
    const fs::path source_experts = argv[2];
    const fs::path work_experts = argv[3];

    try {
        if (!fs::create_directory(work_experts)) {
            std::fprintf(stderr, "scratch directory must be a new path\n");
            return 2;
        }
        fs::copy_file(source_experts / "manifest.json", work_experts / "manifest.json");
        fs::copy_file(source_experts / "layer_000.bin", work_experts / "layer_000.bin");

        const std::string valid_text = read_text(work_experts / "manifest.json");
        const json valid = json::parse(valid_text);
        const std::string work_dir = work_experts.string();

        std::printf("scratch_experts=%s pid=%d\n", work_dir.c_str(), (int) getpid());

        ggml_backend_load_all();
        llama_backend_init();

        std::vector<log_line> logs;
        llama_log_set(on_log, &logs);

        // 1) expert_used_count in manifest (3) does not match GGUF metadata (2).
        //    Keeping expert_count=4 and entry counts consistent drives the load
        //    to the production load_hparams count check.
        {
            json bad = valid;
            bad["model"]["expert_used_count"] = 3;
            expect_rejected(model_path, work_dir, "expert_used_count_mismatch", bad,
                            "MoE experts expert counts do not match model metadata",
                            logs);
        }

        // 2) bytes_per_expert/exact_byte_length disagree with the routed tensor
        //    shape/type in the GGUF (16384 bytes for 4 F32 experts).
        {
            json bad = valid;
            bool mutated = false;
            for (auto & entry : bad["entries"]) {
                if (entry.value("tensor_name", std::string()) == "blk.0.ffn_gate_exps.weight") {
                    entry["exact_byte_length"] = 8192;
                    entry["bytes_per_expert"] = 2048;
                    mutated = true;
                    break;
                }
            }
            expect_true(mutated, "fixture manifest missing blk.0.ffn_gate_exps.weight");
            expect_rejected(model_path, work_dir, "bytes_per_expert_mismatch", bad,
                            "expert tensor 'blk.0.ffn_gate_exps.weight' byte size mismatch",
                            logs);
        }

        // 3) manifest omits a routed tensor that the model requires.
        {
            json bad = valid;
            auto & entries = bad["entries"];
            size_t before = entries.size();
            entries.erase(std::remove_if(entries.begin(), entries.end(),
                [](const json & entry) {
                    return entry.value("tensor_name", std::string()) == "blk.0.ffn_up_exps.weight";
                }), entries.end());
            expect_true(entries.size() + 1 == before,
                        "fixture manifest missing blk.0.ffn_up_exps.weight");
            expect_rejected(model_path, work_dir, "missing_tensor_entry", bad,
                            "MoE experts is missing routed tensor 'blk.0.ffn_up_exps.weight'",
                            logs);
        }

        // Restore the valid manifest over the same temporary copy, in the same
        // process, and verify real production loading + fixed CPU decode.
        write_text(work_experts / "manifest.json", valid_text);

        llama_model * recovered = load_experts_model(model_path, work_dir, logs);
        if (recovered == nullptr) {
            fail("valid manifest restored in same process failed to load");
        } else {
            std::printf("PASS restored_valid_manifest loaded in same process\n");
            decode_after_recovery(recovered);
            llama_model_free(recovered);
        }

        llama_log_set(nullptr, nullptr);
        llama_backend_free();
    } catch (const std::exception & err) {
        std::fprintf(stderr, "FAIL exception: %s\n", err.what());
        ++g_failures;
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "RESULT: FAIL failures=%d\n", g_failures);
        return 1;
    }
    std::printf("RESULT: PASS\n");
    return 0;
}
