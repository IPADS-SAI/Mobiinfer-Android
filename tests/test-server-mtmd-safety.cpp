// Deterministic unit + ASan/UBSan regression tests for ARCH-07 (mtmd & server):
//   1. mtmd_encode_slices_sequential: heterogeneous variable-length slices
//      (ascending & descending sizes) packed contiguously with zero overlap and
//      zero heap buffer overflow.
//   2. mtmd_encode_slices_sequential: fail-fast error propagation on first,
//      middle, and last slice failures (previously overwritten by LLaVA loop).
//   3. mtmd_encode_slices_sequential: buffer bounds enforcement, size_t overflow
//      rejection, and invalid-argument rejection.
//   4. format_prompt_infill() cross-vocab isolation & concurrent safety: verifies
//      removal of process-global static token caches in server-common.cpp across
//      distinct GGUF vocabs (covering both fim_rep/fim_sep and fallback snippet paths).

#include "mtmd-encode-util.h"
#include "server-common.h"
#include "common.h"
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <iostream>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

std::atomic<int> g_failures{0};
std::mutex g_log_mtx;

void check_impl(bool cond, const char * expr, const std::string & msg, int line) {
    if (!cond) {
        std::lock_guard<std::mutex> lk(g_log_mtx);
        std::cerr << "[FAIL] line " << line << ": " << expr;
        if (!msg.empty()) {
            std::cerr << " (" << msg << ")";
        }
        std::cerr << "\n";
        g_failures.fetch_add(1, std::memory_order_relaxed);
    }
}

#define CHECK(cond)          check_impl((cond), #cond, "", __LINE__)
#define CHECK_MSG(cond, msg) check_impl((cond), #cond, (msg), __LINE__)

bool contains_subsequence(const llama_tokens & haystack, const llama_tokens & needle) {
    if (needle.empty()) {
        return true;
    }
    auto it = std::search(haystack.begin(), haystack.end(), needle.begin(), needle.end());
    return it != haystack.end();
}

// ----------------------------------------------------------------------------
// Case 1: Variable-length slices (ascending & descending) — no OOB, no overlap
// ----------------------------------------------------------------------------
void test_mtmd_variable_length_slices() {
    constexpr int kEmbd = 16;

    // Ascending: [64, 144, 256] -> old formula wrote slice 2 at 2*16*256=8192..12288 > 7424 (heap OOB!)
    {
        const std::vector<int> slice_tokens = {64, 144, 256};
        const size_t total_floats = static_cast<size_t>(64 + 144 + 256) * kEmbd;
        std::vector<float> buf(total_floats, -1.0f);
        std::string err;

        bool ok = mtmd_encode_slices_sequential(
            slice_tokens.size(),
            kEmbd,
            buf.data(),
            buf.size(),
            [&](size_t i) { return slice_tokens[i]; },
            [&](size_t i, float * dst) {
                const size_t count = static_cast<size_t>(slice_tokens[i]) * kEmbd;
                const float marker = static_cast<float>((i + 1) * 100);
                for (size_t k = 0; k < count; ++k) {
                    dst[k] = marker + static_cast<float>(k % 7);
                }
                return true;
            },
            &err);

        CHECK_MSG(ok, err);

        size_t off = 0;
        for (size_t i = 0; i < slice_tokens.size(); ++i) {
            const size_t count = static_cast<size_t>(slice_tokens[i]) * kEmbd;
            const float marker = static_cast<float>((i + 1) * 100);
            for (size_t k = 0; k < count; ++k) {
                if (std::fabs(buf[off + k] - (marker + static_cast<float>(k % 7))) > 1e-6f) {
                    CHECK_MSG(false, "ascending slice mismatch at slice " + std::to_string(i));
                    break;
                }
            }
            off += count;
        }
        CHECK(off == total_floats);
    }

    // Descending: [256, 64, 32] -> old formula overwrote slice 0's tail at offset 1*16*64=1024!
    {
        const std::vector<int> slice_tokens = {256, 64, 32};
        const size_t total_floats = static_cast<size_t>(256 + 64 + 32) * kEmbd;
        std::vector<float> buf(total_floats, -1.0f);
        std::string err;

        bool ok = mtmd_encode_slices_sequential(
            slice_tokens.size(),
            kEmbd,
            buf.data(),
            buf.size(),
            [&](size_t i) { return slice_tokens[i]; },
            [&](size_t i, float * dst) {
                const size_t count = static_cast<size_t>(slice_tokens[i]) * kEmbd;
                const float marker = static_cast<float>((i + 1) * 1000);
                std::fill(dst, dst + count, marker);
                return true;
            },
            &err);

        CHECK_MSG(ok, err);

        size_t off = 0;
        for (size_t i = 0; i < slice_tokens.size(); ++i) {
            const size_t count = static_cast<size_t>(slice_tokens[i]) * kEmbd;
            const float marker = static_cast<float>((i + 1) * 1000);
            for (size_t k = 0; k < count; ++k) {
                if (std::fabs(buf[off + k] - marker) > 1e-6f) {
                    CHECK_MSG(false, "descending slice overwritten at slice " + std::to_string(i));
                    break;
                }
            }
            off += count;
        }
    }
}

// ----------------------------------------------------------------------------
// Case 2: Fail-fast error propagation (no swallowed earlier slice failures)
// ----------------------------------------------------------------------------
void test_mtmd_fail_fast_error_propagation() {
    constexpr int kEmbd = 8;
    const std::vector<int> slice_tokens = {10, 20, 30};

    // Slice 0 fails, slices 1 & 2 would succeed -> must return false and stop at slice 0!
    {
        std::vector<float> buf(60 * kEmbd, 0.0f);
        std::vector<size_t> visited;
        std::string err;
        bool ok = mtmd_encode_slices_sequential(
            slice_tokens.size(), kEmbd, buf.data(), buf.size(),
            [&](size_t i) { return slice_tokens[i]; },
            [&](size_t i, float *) {
                visited.push_back(i);
                return i != 0;
            },
            &err);
        CHECK(!ok);
        CHECK(visited.size() == 1u && visited[0] == 0u);
    }

    // Slice 1 fails, slice 2 would succeed -> must return false and stop at slice 1!
    {
        std::vector<float> buf(60 * kEmbd, 0.0f);
        std::vector<size_t> visited;
        std::string err;
        bool ok = mtmd_encode_slices_sequential(
            slice_tokens.size(), kEmbd, buf.data(), buf.size(),
            [&](size_t i) { return slice_tokens[i]; },
            [&](size_t i, float *) {
                visited.push_back(i);
                return i != 1;
            },
            &err);
        CHECK(!ok);
        CHECK(visited.size() == 2u && visited[0] == 0u && visited[1] == 1u);
    }

    // Last slice fails -> must return false!
    {
        std::vector<float> buf(60 * kEmbd, 0.0f);
        std::string err;
        bool ok = mtmd_encode_slices_sequential(
            slice_tokens.size(), kEmbd, buf.data(), buf.size(),
            [&](size_t i) { return slice_tokens[i]; },
            [&](size_t i, float *) { return i != 2; },
            &err);
        CHECK(!ok);
    }
}

// ----------------------------------------------------------------------------
// Case 3: Buffer bounds, overflow, and degenerate input rejection
// ----------------------------------------------------------------------------
void test_mtmd_bounds_and_overflow_guards() {
    constexpr int kEmbd = 8;

    // Undersized buffer by 1 float: slice 1 must be rejected BEFORE encode_one writes!
    {
        const std::vector<int> slice_tokens = {16, 24};
        std::vector<float> buf((16 + 24) * kEmbd - 1, 0.0f);
        size_t calls = 0;
        std::string err;
        bool ok = mtmd_encode_slices_sequential(
            slice_tokens.size(), kEmbd, buf.data(), buf.size(),
            [&](size_t i) { return slice_tokens[i]; },
            [&](size_t i, float * dst) {
                ++calls;
                const size_t n = static_cast<size_t>(slice_tokens[i]) * kEmbd;
                std::fill(dst, dst + n, 1.0f);
                return true;
            },
            &err);
        CHECK(!ok);
        CHECK_MSG(calls == 1u, "must reject overflowing slice 1 before calling encode_one");
    }

    // Zero / negative slice token counts, zero entries, bad embd, null buf
    {
        std::vector<float> buf(64, 0.0f);
        CHECK(!mtmd_encode_slices_sequential(0, kEmbd, buf.data(), buf.size(),
                                              [](size_t) { return 1; },
                                              [](size_t, float *) { return true; }));
        CHECK(!mtmd_encode_slices_sequential(1, 0, buf.data(), buf.size(),
                                              [](size_t) { return 1; },
                                              [](size_t, float *) { return true; }));
        CHECK(!mtmd_encode_slices_sequential(1, -4, buf.data(), buf.size(),
                                              [](size_t) { return 1; },
                                              [](size_t, float *) { return true; }));
        CHECK(!mtmd_encode_slices_sequential(1, kEmbd, nullptr, buf.size(),
                                              [](size_t) { return 1; },
                                              [](size_t, float *) { return true; }));
        CHECK(!mtmd_encode_slices_sequential(1, kEmbd, buf.data(), buf.size(),
                                              [](size_t) { return 0; },
                                              [](size_t, float *) { return true; }));
        CHECK(!mtmd_encode_slices_sequential(1, kEmbd, buf.data(), buf.size(),
                                              [](size_t) { return -5; },
                                              [](size_t, float *) { return true; }));
        // Huge slice_floats exceeding small buffer
        CHECK(!mtmd_encode_slices_sequential(1, std::numeric_limits<int>::max(), buf.data(), buf.size(),
                                              [](size_t) { return std::numeric_limits<int>::max(); },
                                              [](size_t, float *) { return true; }));
    }
}

// ----------------------------------------------------------------------------
// Case 4: format_prompt_infill() cross-vocab isolation & concurrency safety
// ----------------------------------------------------------------------------
struct VocabFixture {
    llama_model * model = nullptr;
    const llama_vocab * vocab = nullptr;

    explicit VocabFixture(const char * path) {
        llama_model_params mparams = llama_model_default_params();
        mparams.vocab_only = true;
        model = llama_model_load_from_file(path, mparams);
        if (model) {
            vocab = llama_model_get_vocab(model);
        }
    }

    ~VocabFixture() {
        if (model) {
            llama_model_free(model);
        }
    }
};

void test_format_prompt_infill_cross_vocab_isolation() {
    llama_backend_init();

    // Two distinct FIM-capable vocabs (fim_rep + fim_sep) and two distinct
    // non-fim_sep vocabs (fallback k_chunk_prefix_tokens path).
    VocabFixture qwen("models/ggml-vocab-qwen2.gguf");
    VocabFixture starcoder("models/ggml-vocab-starcoder.gguf");
    VocabFixture spm("models/ggml-vocab-llama-spm.gguf");
    VocabFixture gpt2("models/ggml-vocab-gpt-2.gguf");

    CHECK_MSG(qwen.vocab != nullptr, "failed to load models/ggml-vocab-qwen2.gguf");
    CHECK_MSG(starcoder.vocab != nullptr, "failed to load models/ggml-vocab-starcoder.gguf");
    CHECK_MSG(spm.vocab != nullptr, "failed to load models/ggml-vocab-llama-spm.gguf");
    CHECK_MSG(gpt2.vocab != nullptr, "failed to load models/ggml-vocab-gpt-2.gguf");

    if (!qwen.vocab || !starcoder.vocab || !spm.vocab || !gpt2.vocab) {
        llama_backend_free();
        return;
    }

    const json extra = json::array({
        {{"filename", "a.cpp"}, {"text", "int x = 1;"}}
    });

    // 4A. Exercise fim_rep / fim_sep branches across two vocabs with different token IDs.
    {
        const auto qwen_repo = common_tokenize(qwen.vocab, "myproject\n", false, false);
        const auto star_repo = common_tokenize(starcoder.vocab, "myproject\n", false, false);
        const auto qwen_file = common_tokenize(qwen.vocab, "filename\n", false, false);
        const auto star_file = common_tokenize(starcoder.vocab, "filename\n", false, false);

        CHECK(qwen_repo != star_repo);
        CHECK(qwen_file != star_file);

        const auto toks_qwen = format_prompt_infill(
            qwen.vocab, "int main() {", "}", extra, 256, 32, 1024, false, {});
        const auto toks_star = format_prompt_infill(
            starcoder.vocab, "int main() {", "}", extra, 256, 32, 1024, false, {});

        if (llama_vocab_fim_rep(qwen.vocab) != LLAMA_TOKEN_NULL) {
            CHECK_MSG(contains_subsequence(toks_qwen, qwen_repo),
                      "qwen infill missing qwen repo tokens");
        }
        if (llama_vocab_fim_rep(starcoder.vocab) != LLAMA_TOKEN_NULL) {
            CHECK_MSG(contains_subsequence(toks_star, star_repo),
                      "starcoder infill must use starcoder repo tokens, not stale qwen static cache");
        }
        if (llama_vocab_fim_sep(starcoder.vocab) != LLAMA_TOKEN_NULL) {
            CHECK_MSG(contains_subsequence(toks_star, star_file),
                      "starcoder infill must use starcoder filename tokens, not stale qwen static cache");
        }
    }

    // 4B. Exercise fallback k_chunk_prefix_tokens branch (fim_sep == LLAMA_TOKEN_NULL) across two vocabs.
    {
        static constexpr char k_chunk_prefix_str[] = {
            0x0a, 0x0a, 0x2d, 0x2d, 0x2d, 0x20, 0x73, 0x6e, 0x69, 0x70,
            0x70, 0x65, 0x74, 0x20, 0x2d, 0x2d, 0x2d, 0x0a, 0x0a, 0x00
        };
        CHECK(llama_vocab_fim_sep(spm.vocab) == LLAMA_TOKEN_NULL);
        CHECK(llama_vocab_fim_sep(gpt2.vocab) == LLAMA_TOKEN_NULL);

        const auto spm_prefix  = common_tokenize(spm.vocab, k_chunk_prefix_str, false, false);
        const auto gpt2_prefix = common_tokenize(gpt2.vocab, k_chunk_prefix_str, false, false);
        CHECK(spm_prefix != gpt2_prefix);

        const auto toks_spm = format_prompt_infill(
            spm.vocab, "prefix ", " suffix", extra, 256, 32, 1024, false, {});
        const auto toks_gpt2 = format_prompt_infill(
            gpt2.vocab, "prefix ", " suffix", extra, 256, 32, 1024, false, {});

        CHECK_MSG(contains_subsequence(toks_spm, spm_prefix),
                  "spm infill missing spm snippet separator tokens");
        CHECK_MSG(contains_subsequence(toks_gpt2, gpt2_prefix),
                  "gpt2 infill must use gpt2 snippet separator tokens, not stale spm static cache");
        CHECK_MSG(!contains_subsequence(toks_gpt2, spm_prefix),
                  "gpt2 infill must not contain spm snippet separator tokens");

        // 4C. Concurrent calls across multiple vocabs under ASan+UBSan.
        std::vector<std::thread> workers;
        for (int t = 0; t < 4; ++t) {
            workers.emplace_back([&, t]() {
                for (int i = 0; i < 20; ++i) {
                    const bool use_gpt2 = ((t + i) % 2) == 0;
                    const llama_vocab * v = use_gpt2 ? gpt2.vocab : spm.vocab;
                    const auto & expected = use_gpt2 ? gpt2_prefix : spm_prefix;
                    const auto out = format_prompt_infill(
                        v, "prefix ", " suffix", extra, 256, 32, 1024, false, {});
                    CHECK(contains_subsequence(out, expected));
                }
            });
        }
        for (auto & th : workers) {
            th.join();
        }
    }

    llama_backend_free();
}

} // namespace

int main() {
    test_mtmd_variable_length_slices();
    test_mtmd_fail_fast_error_propagation();
    test_mtmd_bounds_and_overflow_guards();
    test_format_prompt_infill_cross_vocab_isolation();

    const int failures = g_failures.load(std::memory_order_relaxed);
    if (failures != 0) {
        std::cerr << "test-server-mtmd-safety FAILED (" << failures << " failures)\n";
        return 1;
    }
    std::cout << "test-server-mtmd-safety PASSED\n";
    return 0;
}
