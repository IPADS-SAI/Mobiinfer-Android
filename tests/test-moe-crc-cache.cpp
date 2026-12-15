// Unit tests for llama_moe::verified_crc_bitmap and LLAMA_MOE_VERIFY_CRC_ONCE.
//
// Verifies:
//   1. Footprint (~1.25 KiB for 40 x 256 experts) & bounds safety.
//   2. 1st read verifies full CRC32 and catches corruption without setting the bit.
//   3. 2nd read of an already-verified (layer, expert) skips redundant CRC32.
//   4. LLAMA_MOE_VERIFY_CRC_ONCE=0 forces full CRC32 verification on every read.
//   5. clear_layer() / clear_all() / init() (pack open/reopen/reload) reset bits.
//   6. Multi-threaded concurrent mark/read safety across all (layer, expert) pairs.

#include "llama-moe-crc-cache.h"
#include "llama-moe-env.h"
#include "llama-moe-experts.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

static int g_failures = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            ++g_failures;                                                                \
        }                                                                                \
    } while (0)

static void set_env(const char * k, const char * v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

static void unset_env(const char * k) {
#ifdef _WIN32
    _putenv_s(k, "");
#else
    unsetenv(k);
#endif
}

namespace {

struct mock_reader {
    llama_moe::verified_crc_bitmap bitmap;
    bool verify_crc = true;
    bool verify_crc_once = true;
    uint64_t crc_hashed = 0;
    uint64_t crc_skipped = 0;

    bool read_and_verify(int32_t layer, int32_t expert, const uint8_t * data, size_t len, uint32_t expected_crc) {
        if (!verify_crc) {
            return true;
        }
        if (verify_crc_once && bitmap.is_verified(layer, expert)) {
            ++crc_skipped;
            return true;
        }
        ++crc_hashed;
        const uint32_t got = llama_moe_expert_crc32(0u, data, len);
        if (got != expected_crc) {
            return false;
        }
        if (verify_crc_once) {
            bitmap.mark_verified(layer, expert);
        }
        return true;
    }
};

static void test_footprint_and_bounds() {
    llama_moe::verified_crc_bitmap bm;
    CHECK(bm.byte_size() == 0);
    CHECK(!bm.is_verified(0, 0));
    bm.mark_verified(0, 0);
    CHECK(!bm.is_verified(0, 0));

    bm.init(40, 256);
    CHECK(bm.n_layers() == 40);
    CHECK(bm.n_experts() == 256);
    CHECK(bm.byte_size() == 40u * 4u * sizeof(uint64_t)); // 1,280 B == 1.25 KiB

    // Out-of-bounds must be harmless no-ops.
    bm.mark_verified(-1, 0);
    bm.mark_verified(40, 0);
    bm.mark_verified(0, -1);
    bm.mark_verified(0, 256);
    CHECK(!bm.is_verified(-1, 0));
    CHECK(!bm.is_verified(40, 0));
    CHECK(!bm.is_verified(0, -1));
    CHECK(!bm.is_verified(0, 256));

    // Non-multiple-of-64 expert counts (e.g. 128, 129, 300).
    bm.init(8, 129);
    CHECK(bm.byte_size() == 8u * 3u * sizeof(uint64_t));
    bm.mark_verified(7, 128);
    CHECK(bm.is_verified(7, 128));
    CHECK(!bm.is_verified(7, 127));
    CHECK(!bm.is_verified(6, 128));
}

static void test_first_read_corruption_and_second_read_skip() {
    std::vector<uint8_t> payload(4096);
    for (size_t i = 0; i < payload.size(); ++i) {
        payload[i] = (uint8_t) ((i * 37u + 11u) & 0xFFu);
    }
    const uint32_t good_crc = llama_moe_expert_crc32(0u, payload.data(), payload.size());

    std::vector<uint8_t> corrupt = payload;
    corrupt[1234] ^= 0x01u;

    mock_reader rd;
    rd.bitmap.init(40, 256);

    // 1st read with corrupted bytes MUST fail and NOT set the verified bit.
    CHECK(!rd.read_and_verify(3, 42, corrupt.data(), corrupt.size(), good_crc));
    CHECK(rd.crc_hashed == 1);
    CHECK(rd.crc_skipped == 0);
    CHECK(!rd.bitmap.is_verified(3, 42));

    // Subsequent read with corrupted bytes still fails (never cached as verified).
    CHECK(!rd.read_and_verify(3, 42, corrupt.data(), corrupt.size(), good_crc));
    CHECK(rd.crc_hashed == 2);
    CHECK(!rd.bitmap.is_verified(3, 42));

    // 1st valid read verifies CRC32 and sets the bit.
    CHECK(rd.read_and_verify(3, 42, payload.data(), payload.size(), good_crc));
    CHECK(rd.crc_hashed == 3);
    CHECK(rd.crc_skipped == 0);
    CHECK(rd.bitmap.is_verified(3, 42));

    // 2nd & 3rd reads of (3, 42) skip redundant CRC32 hashing.
    CHECK(rd.read_and_verify(3, 42, payload.data(), payload.size(), good_crc));
    CHECK(rd.read_and_verify(3, 42, payload.data(), payload.size(), good_crc));
    CHECK(rd.crc_hashed == 3);
    CHECK(rd.crc_skipped == 2);

    // Different layer or expert still hashes on 1st read.
    CHECK(rd.read_and_verify(4, 42, payload.data(), payload.size(), good_crc));
    CHECK(rd.read_and_verify(3, 43, payload.data(), payload.size(), good_crc));
    CHECK(rd.crc_hashed == 5);
    CHECK(rd.crc_skipped == 2);

    // Per-layer reload/reopen resets ONLY that layer.
    rd.bitmap.clear_layer(3);
    CHECK(!rd.bitmap.is_verified(3, 42));
    CHECK(!rd.bitmap.is_verified(3, 43));
    CHECK(rd.bitmap.is_verified(4, 42));

    CHECK(rd.read_and_verify(3, 42, payload.data(), payload.size(), good_crc));
    CHECK(rd.crc_hashed == 6);
    CHECK(rd.read_and_verify(4, 42, payload.data(), payload.size(), good_crc));
    CHECK(rd.crc_skipped == 3);

    // Full reopen/reload resets all layers.
    rd.bitmap.clear_all();
    CHECK(!rd.bitmap.is_verified(3, 42));
    CHECK(!rd.bitmap.is_verified(4, 42));
    CHECK(rd.read_and_verify(4, 42, payload.data(), payload.size(), good_crc));
    CHECK(rd.crc_hashed == 7);

    // VERIFY_CRC_ONCE=0 forces full CRC32 on every read even if bit was set.
    rd.verify_crc_once = false;
    CHECK(rd.read_and_verify(4, 42, payload.data(), payload.size(), good_crc));
    CHECK(rd.crc_hashed == 8);
    CHECK(!rd.read_and_verify(4, 42, corrupt.data(), corrupt.size(), good_crc));
    CHECK(rd.crc_hashed == 9);
}

static void test_env_flag() {
    unset_env("LLAMA_MOE_VERIFY_CRC_ONCE");
    const auto dflt = llama_moe_env_config::from_env();
    CHECK(dflt.verify_crc_once == true);

    set_env("LLAMA_MOE_VERIFY_CRC_ONCE", "0");
    const auto off = llama_moe_env_config::from_env();
    CHECK(off.verify_crc_once == false);

    set_env("LLAMA_MOE_VERIFY_CRC_ONCE", "1");
    const auto on = llama_moe_env_config::from_env();
    CHECK(on.verify_crc_once == true);

    unset_env("LLAMA_MOE_VERIFY_CRC_ONCE");
}

static void test_multithreaded_concurrent_marks() {
    llama_moe::verified_crc_bitmap bm;
    constexpr int32_t kLayers  = 40;
    constexpr int32_t kExperts = 256;
    bm.init(kLayers, kExperts);

    constexpr int kThreads = 8;
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t]() {
            for (int32_t l = 0; l < kLayers; ++l) {
                for (int32_t e = t; e < kExperts; e += kThreads) {
                    bm.mark_verified(l, e);
                    if (!bm.is_verified(l, e)) {
                        ++g_failures;
                    }
                }
            }
        });
    }
    for (auto & th : threads) {
        th.join();
    }
    for (int32_t l = 0; l < kLayers; ++l) {
        for (int32_t e = 0; e < kExperts; ++e) {
            CHECK(bm.is_verified(l, e));
        }
    }
}

} // namespace

int main() {
    test_footprint_and_bounds();
    test_first_read_corruption_and_second_read_skip();
    test_env_flag();
    test_multithreaded_concurrent_marks();

    if (g_failures == 0) {
        std::printf("ALL test-moe-crc-cache checks PASSED\n");
        return 0;
    }
    std::printf("FAILED: %d check(s)\n", g_failures);
    return 1;
}
