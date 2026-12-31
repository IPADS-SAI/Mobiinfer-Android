// Host tests for ordered graph/runtime Stage-2 first-failure attribution.
#include "llama-moe-stage2-attribution.h"

#include <array>
#include <cstdio>
#include <cstring>

using namespace llama_moe;

int main() {
    int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); ++failures; } } while (0)
    constexpr size_t n = (size_t) stage2_reason::engaged;
    std::array<bool, n> pass;
    pass.fill(true);
    CHECK(stage2_first_failure([&](stage2_reason r) { return pass[(size_t) r]; }) == stage2_reason::engaged);
    // Every individual failure, every pair's precedence, and no accesses past
    // the first failure (in particular no invalid runtime/layer dereferences).
    for (size_t first = 0; first < n; ++first) {
        CHECK(std::strlen(stage2_reason_name((stage2_reason) first)) > 0);
        for (size_t second = first; second < n; ++second) {
            pass.fill(true);
            pass[first] = pass[second] = false;
            size_t reads = 0;
            const auto why = stage2_first_failure([&](stage2_reason r) {
                CHECK((size_t) r <= first);
                ++reads;
                return pass[(size_t) r];
            });
            CHECK(why == (stage2_reason) first);
            CHECK(reads == first + 1);
        }
    }
    // Boolean wrapper's runtime-only query must ignore graph gates, yet still
    // stop on each runtime reason in its original order.
    const size_t runtime = (size_t) stage2_reason::no_runtime;
    for (size_t first = runtime; first <= n; ++first) {
        pass.fill(false);
        for (size_t i = runtime; i < first; ++i) pass[i] = true;
        const auto why = stage2_first_failure([&](stage2_reason r) {
            CHECK((size_t) r >= runtime);
            return pass[(size_t) r];
        }, stage2_reason::no_runtime);
        CHECK(why == (stage2_reason) first);
    }
    CHECK(std::strcmp(stage2_reason_name(stage2_reason::engaged), "engaged") == 0);
    std::printf("test-moe-stage2-attribution: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
