#include "ggml.h"
#include "ggml-quants.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__has_feature)
#  if __has_feature(address_sanitizer) || __has_feature(memory_sanitizer) || __has_feature(thread_sanitizer)
#    define GGML_TEST_HAS_SHADOW_SANITIZER 1
#  endif
#endif
#if !defined(GGML_TEST_HAS_SHADOW_SANITIZER) && \
    (defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__))
#  define GGML_TEST_HAS_SHADOW_SANITIZER 1
#endif

#if defined(__linux__) && (UINTPTR_MAX > 0xffffffffu) && !defined(GGML_TEST_HAS_SHADOW_SANITIZER)
#include <sys/mman.h>
#include <unistd.h>
#define HAS_VIRTUAL_INT64_MMAP 1
#else
#define HAS_VIRTUAL_INT64_MMAP 0
#endif

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (cond) {                                                                \
            ++g_pass;                                                              \
        } else {                                                                   \
            ++g_fail;                                                              \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        }                                                                          \
    } while (0)

static double compute_sqnr_db(const float * ref, const float * test, size_t n) {
    double sig = 0.0;
    double err = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double r = ref[i];
        const double e = r - test[i];
        sig += r * r;
        err += e * e;
    }
    if (err <= 0.0) {
        return 120.0;
    }
    if (sig <= 0.0) {
        return -120.0;
    }
    return 10.0 * std::log10(sig / err);
}

static void fill_signal(float * dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        dst[i] = std::sin(static_cast<float>(i) * 0.0173f) * 1.75f +
                 std::cos(static_cast<float>(i) * 0.0531f) * 0.65f;
    }
}

static void test_standard_roundtrip_accuracy() {
    constexpr int64_t k = 4096;
    std::vector<float> src(k);
    std::vector<float> dst(k);
    fill_signal(src.data(), src.size());

    // Q4_0
    {
        std::vector<block_q4_0> q(k / QK4_0);
        quantize_row_q4_0_ref(src.data(), q.data(), k);
        dequantize_row_q4_0(q.data(), dst.data(), k);
        const double sqnr = compute_sqnr_db(src.data(), dst.data(), src.size());
        CHECK(sqnr > 18.0, "Q4_0 standard roundtrip SQNR > 18 dB");
    }

    // IQ4_NL
    {
        std::vector<block_iq4_nl> q(k / QK4_NL);
        quantize_row_iq4_nl_ref(src.data(), q.data(), k);
        dequantize_row_iq4_nl(q.data(), dst.data(), k);
        const double sqnr = compute_sqnr_db(src.data(), dst.data(), src.size());
        CHECK(sqnr > 18.0, "IQ4_NL standard roundtrip SQNR > 18 dB");
    }

    // Q8_0
    {
        std::vector<block_q8_0> q(k / QK8_0);
        quantize_row_q8_0_ref(src.data(), q.data(), k);
        dequantize_row_q8_0(q.data(), dst.data(), k);
        const double sqnr = compute_sqnr_db(src.data(), dst.data(), src.size());
        CHECK(sqnr > 40.0, "Q8_0 standard roundtrip SQNR > 40 dB");
    }

    // Q4_K / Q2_K / Q6_K
    {
        std::vector<block_q4_K> q4k(k / QK_K);
        quantize_row_q4_K_ref(src.data(), q4k.data(), k);
        dequantize_row_q4_K(q4k.data(), dst.data(), k);
        CHECK(compute_sqnr_db(src.data(), dst.data(), src.size()) > 20.0, "Q4_K standard roundtrip SQNR > 20 dB");

        std::vector<block_q6_K> q6k(k / QK_K);
        quantize_row_q6_K_ref(src.data(), q6k.data(), k);
        dequantize_row_q6_K(q6k.data(), dst.data(), k);
        CHECK(compute_sqnr_db(src.data(), dst.data(), src.size()) > 30.0, "Q6_K standard roundtrip SQNR > 30 dB");
    }
}

#if HAS_VIRTUAL_INT64_MMAP

// Maps a virtual buffer of `prefix_bytes + tail_bytes` using <= 2 MiB of
// physical RAM:
// - If `writable_prefix` is false, the prefix is PROT_READ anonymous zero pages
//   (0 bytes RSS).
// - If `writable_prefix` is true, every 2 MiB slice of the prefix aliases the
//   same 2 MiB temporary file (2 MiB RSS total), while the tail is a private
//   unique RW mapping.
// A 2 MiB PROT_NONE guard is placed immediately before the returned pointer so
// any signed 32-bit index wrap-around (negative offset) traps deterministically.
struct SparseLargeBuffer {
    uint8_t * raw_base   = nullptr;
    size_t    raw_len    = 0;
    uint8_t * data       = nullptr;
    int       scratch_fd = -1;

    static constexpr size_t kChunkBytes = 2u * 1024u * 1024u;

    bool init(size_t prefix_bytes, size_t tail_bytes, bool writable_prefix) {
        if (prefix_bytes % kChunkBytes != 0 || tail_bytes == 0) {
            return false;
        }
        const long page_sz = ::sysconf(_SC_PAGESIZE);
        if (page_sz <= 0) {
            return false;
        }
        const size_t tail_aligned = ((tail_bytes + static_cast<size_t>(page_sz) - 1) / static_cast<size_t>(page_sz)) *
                                    static_cast<size_t>(page_sz);
        const size_t guard_bytes = kChunkBytes;
        raw_len = guard_bytes + prefix_bytes + tail_aligned;

        void * base = ::mmap(nullptr, raw_len, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (base == MAP_FAILED) {
            return false;
        }
        raw_base = static_cast<uint8_t *>(base);
        data     = raw_base + guard_bytes;

        if (!writable_prefix) {
            void * p = ::mmap(data, prefix_bytes, PROT_READ,
                              MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0);
            if (p == MAP_FAILED) {
                destroy();
                return false;
            }
        } else {
            char tmpl[] = "/tmp/ggml-quant-int64-XXXXXX";
            scratch_fd = ::mkstemp(tmpl);
            if (scratch_fd < 0) {
                destroy();
                return false;
            }
            ::unlink(tmpl);
            if (::ftruncate(scratch_fd, static_cast<off_t>(kChunkBytes)) != 0) {
                destroy();
                return false;
            }
            for (size_t off = 0; off < prefix_bytes; off += kChunkBytes) {
                void * p = ::mmap(data + off, kChunkBytes, PROT_READ | PROT_WRITE,
                                  MAP_SHARED | MAP_FIXED, scratch_fd, 0);
                if (p == MAP_FAILED) {
                    destroy();
                    return false;
                }
            }
        }

        void * tail_p = ::mmap(data + prefix_bytes, tail_aligned, PROT_READ | PROT_WRITE,
                               MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
        if (tail_p == MAP_FAILED) {
            destroy();
            return false;
        }
        return true;
    }

    void destroy() {
        if (raw_base != nullptr) {
            ::munmap(raw_base, raw_len);
            raw_base = nullptr;
            data     = nullptr;
            raw_len  = 0;
        }
        if (scratch_fd >= 0) {
            ::close(scratch_fd);
            scratch_fd = -1;
        }
    }

    ~SparseLargeBuffer() { destroy(); }
};

template <typename BlockT, int QK, typename QuantFn, typename DequantFn>
static void test_int64_overflow_for_type(const char * name, double min_sqnr_db,
                                         QuantFn quant_fn, DequantFn dequant_fn) {
    // k = 2^31 + 4096 elements (> INT32_MAX):
    // For QK=32, prefix_blocks = 2^26 = 67,108,864.
    // prefix_blocks * sizeof(BlockT) is always an exact multiple of 2 MiB
    // because 2^26 = 32 * 2^21.
    constexpr int64_t kPrefixElems  = INT64_C(1) << 31;
    constexpr int64_t kTailElems    = 4096;
    constexpr int64_t kTotalElems   = kPrefixElems + kTailElems;
    constexpr int64_t kPrefixBlocks = kPrefixElems / QK;
    constexpr int64_t kTailBlocks   = kTailElems / QK;

    const size_t in_prefix_bytes  = static_cast<size_t>(kPrefixElems) * sizeof(float);
    const size_t in_tail_bytes    = static_cast<size_t>(kTailElems) * sizeof(float);
    const size_t q_prefix_bytes   = static_cast<size_t>(kPrefixBlocks) * sizeof(BlockT);
    const size_t q_tail_bytes     = static_cast<size_t>(kTailBlocks) * sizeof(BlockT);

    std::vector<float> src_tail_copy(static_cast<size_t>(kTailElems));
    fill_signal(src_tail_copy.data(), src_tail_copy.size());

    SparseLargeBuffer src_buf;
    SparseLargeBuffer q_buf;
    if (!src_buf.init(in_prefix_bytes, in_tail_bytes, /*writable_prefix=*/false) ||
        !q_buf.init(q_prefix_bytes, q_tail_bytes, /*writable_prefix=*/true)) {
        std::fprintf(stderr, "SKIP %s: sparse virtual mapping unavailable\n", name);
        return;
    }

    float * src_all  = reinterpret_cast<float *>(src_buf.data);
    float * src_tail = src_all + kPrefixElems;
    std::memcpy(src_tail, src_tail_copy.data(), in_tail_bytes);

    BlockT * q_all  = reinterpret_cast<BlockT *>(q_buf.data);
    BlockT * q_tail = q_all + kPrefixBlocks;

    // 1. Quantize across the 2^31 boundary (int32 i*qk would wrap to INT32_MIN).
    quant_fn(src_all, q_all, kTotalElems);
    src_buf.destroy();

    // Compare tail quantized blocks against direct quantization of the 4096-element tail.
    std::vector<BlockT> q_ref(kTailBlocks);
    quant_fn(src_tail_copy.data(), q_ref.data(), kTailElems);
    CHECK(std::memcmp(q_tail, q_ref.data(), static_cast<size_t>(kTailBlocks) * sizeof(BlockT)) == 0,
          (std::string(name) + " quantize past INT32_MAX matches direct tail bit-for-bit").c_str());

    // Copy quantized tail and release q_buf before mapping dequant buffers so
    // peak concurrent MAP_FIXED VMAs stay bounded to a single phase.
    std::vector<BlockT> q_tail_copy(static_cast<size_t>(kTailBlocks));
    std::memcpy(q_tail_copy.data(), q_tail, q_tail_bytes);
    q_buf.destroy();

    // 2. Dequantize across the 2^31 boundary into a sparse output buffer.
    SparseLargeBuffer q_ro_buf;
    SparseLargeBuffer dst_buf;
    if (!q_ro_buf.init(q_prefix_bytes, q_tail_bytes, /*writable_prefix=*/false) ||
        !dst_buf.init(in_prefix_bytes, in_tail_bytes, /*writable_prefix=*/true)) {
        std::fprintf(stderr, "SKIP %s dequant: sparse virtual mapping unavailable\n", name);
        return;
    }
    std::memcpy(q_ro_buf.data + q_prefix_bytes, q_tail_copy.data(), q_tail_bytes);

    float * dst_all  = reinterpret_cast<float *>(dst_buf.data);
    float * dst_tail = dst_all + kPrefixElems;
    dequant_fn(reinterpret_cast<const BlockT *>(q_ro_buf.data), dst_all, kTotalElems);

    std::vector<float> dst_ref(kTailElems);
    dequant_fn(q_ref.data(), dst_ref.data(), kTailElems);
    CHECK(std::memcmp(dst_tail, dst_ref.data(), static_cast<size_t>(kTailElems) * sizeof(float)) == 0,
          (std::string(name) + " dequantize past INT32_MAX matches direct tail bit-for-bit").c_str());

    const double sqnr = compute_sqnr_db(src_tail_copy.data(), dst_tail, static_cast<size_t>(kTailElems));
    CHECK(sqnr > min_sqnr_db, (std::string(name) + " past-INT32_MAX tail SQNR above threshold").c_str());
}

static void test_bf16_to_fp32_past_int32_max() {
    constexpr int64_t kPrefixElems = INT64_C(1) << 31;
    constexpr int64_t kTailElems   = 4096;
    constexpr int64_t kTotalElems  = kPrefixElems + kTailElems;

    const size_t bf16_prefix_bytes = static_cast<size_t>(kPrefixElems) * sizeof(ggml_bf16_t);
    const size_t bf16_tail_bytes   = static_cast<size_t>(kTailElems) * sizeof(ggml_bf16_t);
    const size_t f32_prefix_bytes  = static_cast<size_t>(kPrefixElems) * sizeof(float);
    const size_t f32_tail_bytes    = static_cast<size_t>(kTailElems) * sizeof(float);

    SparseLargeBuffer bf16_buf;
    SparseLargeBuffer f32_buf;
    if (!bf16_buf.init(bf16_prefix_bytes, bf16_tail_bytes, /*writable_prefix=*/false) ||
        !f32_buf.init(f32_prefix_bytes, f32_tail_bytes, /*writable_prefix=*/true)) {
        std::fprintf(stderr, "SKIP bf16_to_fp32: sparse virtual mapping unavailable\n");
        return;
    }

    std::vector<float> src_tail(kTailElems);
    fill_signal(src_tail.data(), src_tail.size());
    ggml_bf16_t * bf16_all  = reinterpret_cast<ggml_bf16_t *>(bf16_buf.data);
    ggml_bf16_t * bf16_tail = bf16_all + kPrefixElems;
    ggml_fp32_to_bf16_row(src_tail.data(), bf16_tail, kTailElems);

    float * f32_all  = reinterpret_cast<float *>(f32_buf.data);
    float * f32_tail = f32_all + kPrefixElems;
    ggml_bf16_to_fp32_row(bf16_all, f32_all, kTotalElems);

    std::vector<float> f32_ref(kTailElems);
    ggml_bf16_to_fp32_row(bf16_tail, f32_ref.data(), kTailElems);
    CHECK(std::memcmp(f32_tail, f32_ref.data(), static_cast<size_t>(kTailElems) * sizeof(float)) == 0,
          "ggml_bf16_to_fp32_row past INT32_MAX matches direct tail bit-for-bit");
}

#endif // HAS_VIRTUAL_INT64_MMAP

int main() {
    test_standard_roundtrip_accuracy();

#if HAS_VIRTUAL_INT64_MMAP
    test_int64_overflow_for_type<block_q4_0, QK4_0>(
        "q4_0", 18.0, quantize_row_q4_0_ref, dequantize_row_q4_0);
    test_int64_overflow_for_type<block_iq4_nl, QK4_NL>(
        "iq4_nl", 18.0, quantize_row_iq4_nl_ref, dequantize_row_iq4_nl);
    test_int64_overflow_for_type<block_q8_0, QK8_0>(
        "q8_0", 40.0, quantize_row_q8_0_ref, dequantize_row_q8_0);
    test_bf16_to_fp32_past_int32_max();
#endif

    std::printf("test-quant-int64-offsets: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
