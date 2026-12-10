// Host/device unit test for per-leaf unmap bookkeeping (no backend, no HTP).
//
// Covers the 2026-11-26 review blocker: after a partial multi-buffer unmap
// failure, only the failed leaf must be retried; successful leaves must not be
// unmapped again, and a successful retry must clear the failure record.

#include "../src/llama-moe-unmap-state.h"

#include <cstdio>

using llama_moe::unmap_leaf_state;

static int g_failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failures; \
    } \
} while (0)

int main() {
    const void * leaves[] = {
        (const void *) 0x10, (const void *) 0x20, (const void *) 0x30,
        (const void *) 0x40, (const void *) 0x50,
    };
    constexpr size_t n = sizeof(leaves) / sizeof(leaves[0]);

    {
        unmap_leaf_state st;
        CHECK(!st.done(leaves[0]));
        CHECK(!st.failed(leaves[0]));
        CHECK(!st.all_done(n));

        // 4/5 成功，1 个失败。
        for (size_t i = 0; i < n; ++i) {
            if (i == 2) {
                st.mark_failed(leaves[i]);
            } else {
                st.mark_done(leaves[i]);
            }
        }
        CHECK(st.done_count() == n - 1);
        CHECK(st.failed_count() == 1);
        CHECK(st.failed(leaves[2]));
        CHECK(!st.done(leaves[2]));
        CHECK(!st.all_done(n));

        // 重复标记成功必须幂等；失败记录不能被成功 leaf 清掉。
        st.mark_done(leaves[0]);
        CHECK(st.done_count() == n - 1);
        CHECK(st.failed(leaves[2]));

        // 下一次安全点只重试失败的 leaf，成功后清掉失败记录。
        CHECK(st.failed(leaves[2]));
        st.mark_done(leaves[2]);
        CHECK(!st.failed(leaves[2]));
        CHECK(st.done(leaves[2]));
        CHECK(st.done_count() == n);
        CHECK(st.failed_count() == 0);
        CHECK(st.all_done(n));
    }

    {
        // 失败可重复记录但只保留一份；再次失败不改变 done 集合。
        unmap_leaf_state st;
        st.mark_failed(leaves[1]);
        st.mark_failed(leaves[1]);
        CHECK(st.failed_count() == 1);
        CHECK(st.done_count() == 0);
        st.mark_done(leaves[1]);
        CHECK(st.failed_count() == 0);
        CHECK(st.done_count() == 1);
    }

    if (g_failures) {
        std::fprintf(stderr, "test-moe-unmap-state: %d failure(s)\n", g_failures);
        return 1;
    }
    std::fprintf(stderr, "test-moe-unmap-state: ok\n");
    return 0;
}
