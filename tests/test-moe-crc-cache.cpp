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

static uint32_t ref_crc32_bitwise(uint32_t checksum, const uint8_t * data, size_t len) {
    uint32_t crc = ~checksum;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ ((crc & 1u) ? 0xedb88320u : 0u);
        }
    }
    return ~crc;
}

static void gf2_clmul64(uint64_t a, uint64_t b, uint64_t & out_lo, uint64_t & out_hi) {
    uint64_t lo = 0;
    uint64_t hi = 0;
    for (int i = 0; i < 64; ++i) {
        if ((b >> i) & 1ull) {
            lo ^= (a << i);
            if (i > 0) {
                hi ^= (a >> (64 - i));
            }
        }
    }
    out_lo = lo;
    out_hi = hi;
}

static uint32_t sim_pmull_crc32(uint32_t checksum, const uint8_t * data, size_t size) {
    auto raw_crc32 = [](uint32_t crc, const uint8_t * p, size_t n) -> uint32_t {
        return ~ref_crc32_bitwise(~crc, p, n);
    };
    auto ld64 = [](const uint8_t * p) -> uint64_t {
        uint64_t w = 0;
        for (int i = 0; i < 8; ++i) {
            w |= (uint64_t) p[i] << (8 * i);
        }
        return w;
    };
    auto fold128 = [](uint64_t vlo, uint64_t vhi, uint64_t klo, uint64_t khi,
                      uint64_t & rlo, uint64_t & rhi) {
        uint64_t l0 = 0, h0 = 0, l1 = 0, h1 = 0;
        gf2_clmul64(vlo, klo, l0, h0);
        gf2_clmul64(vhi, khi, l1, h1);
        rlo = l0 ^ l1;
        rhi = h0 ^ h1;
    };

    uint32_t crc = ~checksum;
    if (size >= 64u) {
        uint64_t v0l = ld64(data) ^ (uint64_t) crc, v0h = ld64(data + 8);
        uint64_t v1l = ld64(data + 16),             v1h = ld64(data + 24);
        uint64_t v2l = ld64(data + 32),             v2h = ld64(data + 40);
        uint64_t v3l = ld64(data + 48),             v3h = ld64(data + 56);
        data += 64u;
        size -= 64u;
        constexpr uint64_t k64_lo = 0x154442bd4ull, k64_hi = 0x1c6e41596ull;
        constexpr uint64_t k48_lo = 0x03db1ecdcull, k48_hi = 0x174359406ull;
        constexpr uint64_t k32_lo = 0x0f1da05aaull, k32_hi = 0x15a546366ull;
        constexpr uint64_t k16_lo = 0x1751997d0ull, k16_hi = 0x0ccaa009eull;
        while (size >= 64u) {
            uint64_t fl = 0, fh = 0;
            fold128(v0l, v0h, k64_lo, k64_hi, fl, fh); v0l = fl ^ ld64(data);      v0h = fh ^ ld64(data + 8);
            fold128(v1l, v1h, k64_lo, k64_hi, fl, fh); v1l = fl ^ ld64(data + 16); v1h = fh ^ ld64(data + 24);
            fold128(v2l, v2h, k64_lo, k64_hi, fl, fh); v2l = fl ^ ld64(data + 32); v2h = fh ^ ld64(data + 40);
            fold128(v3l, v3h, k64_lo, k64_hi, fl, fh); v3l = fl ^ ld64(data + 48); v3h = fh ^ ld64(data + 56);
            data += 64u;
            size -= 64u;
        }
        uint64_t f0l = 0, f0h = 0, f1l = 0, f1h = 0, f2l = 0, f2h = 0;
        fold128(v0l, v0h, k48_lo, k48_hi, f0l, f0h);
        fold128(v1l, v1h, k32_lo, k32_hi, f1l, f1h);
        fold128(v2l, v2h, k16_lo, k16_hi, f2l, f2h);
        uint64_t vl = v3l ^ f0l ^ f1l ^ f2l;
        uint64_t vh = v3h ^ f0h ^ f1h ^ f2h;
        while (size >= 16u) {
            uint64_t fl = 0, fh = 0;
            fold128(vl, vh, k16_lo, k16_hi, fl, fh);
            vl = fl ^ ld64(data);
            vh = fh ^ ld64(data + 8);
            data += 16u;
            size -= 16u;
        }
        uint8_t fin[16];
        for (int i = 0; i < 8; ++i) {
            fin[i]     = (uint8_t) ((vl >> (8 * i)) & 0xffu);
            fin[8 + i] = (uint8_t) ((vh >> (8 * i)) & 0xffu);
        }
        crc = raw_crc32(0u, fin, 16u);
    }
    crc = raw_crc32(crc, data, size);
    return ~crc;
}

static void test_crc32_ieee_parity_and_pmull_constants() {
    // 1. Standard IEEE 802.3 check value & empty/null edge cases.
    const char * check_vec = "123456789";
    CHECK(llama_moe_expert_crc32(0u, check_vec, 9u) == 0xcbf43926u);
    CHECK(llama_moe_expert_crc32(0u, nullptr, 0u) == 0u);
    CHECK(llama_moe_expert_crc32(0x12345678u, check_vec, 0u) == 0x12345678u);
    CHECK(llama_moe_expert_crc32(0x12345678u, nullptr, 16u) == 0x12345678u);

    // 2. Deterministic pseudo-random buffer covering small, unaligned, multi-lane,
    //    Q2_K family (~356 KiB), and full Q2_K expert (~1.05 MiB) spans.
    std::vector<uint8_t> buf(1050000u);
    uint64_t rng = 0x9e3779b97f4a7c15ull;
    for (size_t i = 0; i < buf.size(); ++i) {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        buf[i] = (uint8_t) ((rng * 0x2545f4914f6cdd1dull) >> 56);
    }

    // Exact match vs bit-by-bit IEEE reference across lengths 0..192 and unaligned offsets 0..15.
    for (size_t off = 0; off < 16u; ++off) {
        for (size_t len : { (size_t) 0, (size_t) 1, (size_t) 7, (size_t) 8, (size_t) 15, (size_t) 16,
                            (size_t) 31, (size_t) 63, (size_t) 64, (size_t) 65, (size_t) 79, (size_t) 80,
                            (size_t) 127, (size_t) 128, (size_t) 191, (size_t) 4096, (size_t) 12288,
                            (size_t) 12301, (size_t) 32768 }) {
            const uint32_t init = (uint32_t) (0xa5a55a5au ^ (off * 0x01010101u) ^ len);
            const uint32_t ref  = ref_crc32_bitwise(init, buf.data() + off, len);
            const uint32_t got  = llama_moe_expert_crc32(init, buf.data() + off, len);
            CHECK(got == ref);
            if (len <= 4096u) {
                const uint32_t pmull_got = sim_pmull_crc32(init, buf.data() + off, len);
                CHECK(pmull_got == ref);
            }
        }
    }

    // 3. Multi-segment chained verification (3 family tensors matching real MoE expert layout).
    const size_t seg0 = 344064u; // ~336 KiB
    const size_t seg1 = 344064u;
    const size_t seg2 = 344064u;
    const size_t full = seg0 + seg1 + seg2;
    const uint32_t ref_full = ref_crc32_bitwise(0u, buf.data(), full);
    const uint32_t got_full = llama_moe_expert_crc32(0u, buf.data(), full);
    CHECK(got_full == ref_full);

    uint32_t chained = 0u;
    chained = llama_moe_expert_crc32(chained, buf.data(), seg0);
    chained = llama_moe_expert_crc32(chained, buf.data() + seg0, seg1);
    chained = llama_moe_expert_crc32(chained, buf.data() + seg0 + seg1, seg2);
    CHECK(chained == ref_full);
}

} // namespace

int main() {
    test_footprint_and_bounds();
    test_first_read_corruption_and_second_read_skip();
    test_env_flag();
    test_multithreaded_concurrent_marks();
    test_crc32_ieee_parity_and_pmull_constants();

    if (g_failures == 0) {
        std::printf("ALL test-moe-crc-cache checks PASSED\n");
        return 0;
    }
    std::printf("FAILED: %d check(s)\n", g_failures);
    return 1;
}
