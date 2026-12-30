// Host unit tests for the Hexagon process-wide permanent rpcmem quarantine
// ledger, unconfirmed teardown accounting/deduplication, reload-gate policy,
// and RTLD_LOCAL dynamic symbol resolution (ggml-hexagon-rpcmem-quarantine.h).

#include "ggml-hexagon-rpcmem-quarantine.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <thread>
#include <vector>

#if defined(__linux__) || defined(__ANDROID__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        ++g_fail; \
    } else { \
        ++g_pass; \
    } \
} while (0)

struct FakeRpcmemBlock {
    size_t            size = 0;
    std::atomic<bool> leak_on_destroy{false};

    explicit FakeRpcmemBlock(size_t sz) : size(sz) {}
};

void test_initial_state_and_confirmed_close_stays_zero() {
    ggml_hexagon_rpcmem_quarantine_ledger ledger;
    const auto init = ledger.snapshot();
    CHECK(init.bytes == 0, "new ledger starts at 0 bytes");
    CHECK(init.count == 0, "new ledger starts at 0 count");
    CHECK(!init.unrecoverable, "new ledger starts recoverable");
    CHECK(!ggml_hexagon_rpcmem_quarantine_should_block_reload(init),
          "clean ledger allows reload");

    // Normal confirmed DSP close (valid handle, close_err == 0, no unconfirmed direct HAP)
    // must NOT be classified as unconfirmed and must leave the ledger strictly at zero.
    CHECK(!ggml_hexagon_quarantine_close_is_unconfirmed(
              /*valid_handle=*/true, /*close_err=*/0, /*direct_hap_unconfirmed=*/false),
          "confirmed close is not unconfirmed");

    auto blk = std::make_shared<FakeRpcmemBlock>(512ULL * 1024ULL * 1024ULL);
    std::vector<std::shared_ptr<FakeRpcmemBlock>> quarantined{blk};
    if (ggml_hexagon_quarantine_close_is_unconfirmed(true, 0, false)) {
        (void) ggml_hexagon_account_unconfirmed_quarantine_blocks(ledger, quarantined);
    }
    CHECK(!blk->leak_on_destroy.load(std::memory_order_acquire),
          "confirmed close leaves block freeable (leak_on_destroy=false)");
    CHECK(ledger.bytes() == 0 && ledger.count() == 0 && !ledger.has_unrecoverable(),
          "confirmed close keeps ledger strictly zero");
}

void test_unconfirmed_close_variants_and_cross_session_dedup() {
    // Verify every unconfirmed teardown condition.
    CHECK(ggml_hexagon_quarantine_close_is_unconfirmed(false, 0, false),
          "invalid handle makes close unconfirmed");
    CHECK(ggml_hexagon_quarantine_close_is_unconfirmed(true, 0x27, false),
          "non-zero close_err (0x27) makes close unconfirmed");
    CHECK(ggml_hexagon_quarantine_close_is_unconfirmed(true, static_cast<int>(0x8000040Du), false),
          "FastRPC 0x8000040d close_err makes close unconfirmed");
    CHECK(ggml_hexagon_quarantine_close_is_unconfirmed(true, 0, true),
          "unconfirmed direct-HAP flag makes close unconfirmed");

    ggml_hexagon_rpcmem_quarantine_ledger ledger;

    constexpr uint64_t kTwoGiB  = 2ULL * 1024ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kHalfGiB = 512ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kOverflowBytes = 128ULL * 1024ULL * 1024ULL;

    auto shared_weights = std::make_shared<FakeRpcmemBlock>(kTwoGiB);
    auto kv_buf         = std::make_shared<FakeRpcmemBlock>(kHalfGiB);
    auto overflow_buf   = std::make_shared<FakeRpcmemBlock>(kOverflowBytes);
    auto zero_buf       = std::make_shared<FakeRpcmemBlock>(0);

    // Path 1: quarantine-list overflow path in ggml_hexagon_shared_buffer::free()
    // marks leak_on_destroy and accounts the block immediately.
    CHECK(ledger.record_permanent_once(overflow_buf->leak_on_destroy, overflow_buf->size),
          "first overflow record accounts block");
    CHECK(!ledger.record_permanent_once(overflow_buf->leak_on_destroy, overflow_buf->size),
          "repeated overflow record on same block is deduplicated");
    CHECK(overflow_buf->leak_on_destroy.load(std::memory_order_acquire),
          "overflow path latches leak_on_destroy");
    CHECK(ledger.bytes() == kOverflowBytes && ledger.count() == 1 && ledger.has_unrecoverable(),
          "overflow path updates bytes, count, and unrecoverable latch");

    // Path 2: HTP0 unconfirmed close with shared_weights, kv_buf, a null entry,
    // zero_buf, and an already-accounted overflow_buf clone.
    std::vector<std::shared_ptr<FakeRpcmemBlock>> htp0_q{
        shared_weights, nullptr, kv_buf, overflow_buf, zero_buf
    };
    uint64_t htp0_new_count = 0;
    const uint64_t htp0_new_bytes = ggml_hexagon_account_unconfirmed_quarantine_blocks(
            ledger, htp0_q, &htp0_new_count);
    CHECK(htp0_new_bytes == kTwoGiB + kHalfGiB,
          "HTP0 newly accounted bytes = 2.5 GiB (got %llu)",
          (unsigned long long) htp0_new_bytes);
    CHECK(htp0_new_count == 3,
          "HTP0 newly accounted count = 3 (shared_weights, kv_buf, zero_buf; got %llu)",
          (unsigned long long) htp0_new_count);
    CHECK(shared_weights->leak_on_destroy.load(std::memory_order_acquire),
          "unconfirmed close sets leak_on_destroy on leaked block");

    // Path 3: HTP1 unconfirmed close holding a cloned shared_ptr to shared_weights
    // must NOT double-count it.
    std::vector<std::shared_ptr<FakeRpcmemBlock>> htp1_q{shared_weights};
    uint64_t htp1_new_count = 99;
    const uint64_t htp1_new_bytes = ggml_hexagon_account_unconfirmed_quarantine_blocks(
            ledger, htp1_q, &htp1_new_count);
    CHECK(htp1_new_bytes == 0 && htp1_new_count == 0,
          "cloned shared_ptr across HTP0+HTP1 is never double-counted");

    const auto snap = ledger.snapshot();
    CHECK(snap.bytes == kOverflowBytes + kTwoGiB + kHalfGiB,
          "ledger total bytes exact after dedup (got %llu)",
          (unsigned long long) snap.bytes);
    CHECK(snap.count == 4, "ledger total count exact after dedup (got %llu)",
          (unsigned long long) snap.count);
    CHECK(snap.unrecoverable, "ledger remains unrecoverable");
    CHECK(ggml_hexagon_rpcmem_quarantine_should_block_reload(snap),
          "multi-GiB permanent quarantine blocks reload");
}

void test_saturation_and_threshold_policy() {
    ggml_hexagon_rpcmem_quarantine_ledger ledger;
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    ledger.record_permanent(kMax - 128);
    ledger.record_permanent(4096);
    CHECK(ledger.bytes() == kMax, "byte counter saturates at UINT64_MAX");
    CHECK(ledger.count() == 2, "block count increments accurately");
    CHECK(ledger.has_unrecoverable(), "saturated ledger stays unrecoverable");
    CHECK(ggml_hexagon_rpcmem_quarantine_should_block_reload(ledger.snapshot()),
          "saturated ledger blocks reload");

    constexpr uint64_t kThresh = GGML_HEXAGON_RPCMEM_QUARANTINE_RELOAD_THRESHOLD_BYTES;
    CHECK(kThresh == 64ULL * 1024ULL * 1024ULL, "default threshold is 64 MiB");

    // Below threshold with known exact byte count -> allow.
    const ggml_hexagon_rpcmem_quarantine_snapshot below{kThresh - 1, 1, true};
    CHECK(!ggml_hexagon_rpcmem_quarantine_should_block_reload(below, kThresh),
          "quarantine strictly below threshold allows reload");

    // Cumulative leaks crossing threshold -> block.
    ggml_hexagon_rpcmem_quarantine_ledger accum;
    accum.record_permanent(kThresh / 2);
    CHECK(!ggml_hexagon_rpcmem_quarantine_should_block_reload(accum.snapshot(), kThresh),
          "first half-threshold leak stays below gate");
    accum.record_permanent(kThresh / 2);
    CHECK(ggml_hexagon_rpcmem_quarantine_should_block_reload(accum.snapshot(), kThresh),
          "cumulative leaks reaching threshold trigger gate");

    // Partial-ABI fail-closed: unrecoverable=true with unknown bytes (bytes=0, count=0).
    const ggml_hexagon_rpcmem_quarantine_snapshot partial_abi{0, 0, true};
    CHECK(ggml_hexagon_rpcmem_quarantine_should_block_reload(partial_abi, kThresh),
          "unrecoverable flag without byte telemetry fails closed");

    // Defensive clamping: threshold == 0 clamps to 1 byte (never blocks clean state).
    const ggml_hexagon_rpcmem_quarantine_snapshot clean{0, 0, false};
    const ggml_hexagon_rpcmem_quarantine_snapshot one_byte{1, 1, true};
    CHECK(!ggml_hexagon_rpcmem_quarantine_should_block_reload(clean, 0),
          "threshold 0 still allows clean state");
    CHECK(ggml_hexagon_rpcmem_quarantine_should_block_reload(one_byte, 0),
          "threshold 0 clamps to 1 and blocks 1-byte leak");
}

void test_concurrent_writers_and_acquire_ordering() {
    ggml_hexagon_rpcmem_quarantine_ledger ledger;
    constexpr uint64_t kWriters          = 8;
    constexpr uint64_t kRecordsPerWriter = 1000;
    constexpr uint64_t kBytesPerRecord   = 4096;

    std::atomic<bool> done{false};
    std::atomic<uint64_t> torn_reads{0};
    std::atomic<uint64_t> non_monotonic_reads{0};

    std::vector<std::thread> readers;
    for (int r = 0; r < 4; ++r) {
        readers.emplace_back([&]() {
            uint64_t prev_bytes = 0;
            uint64_t prev_count = 0;
            bool     prev_unrec = false;
            while (!done.load(std::memory_order_acquire)) {
                const auto s = ledger.snapshot();
                if (s.unrecoverable && (s.bytes == 0 || s.count == 0)) {
                    torn_reads.fetch_add(1, std::memory_order_relaxed);
                }
                if (s.bytes < prev_bytes || s.count < prev_count || (prev_unrec && !s.unrecoverable)) {
                    non_monotonic_reads.fetch_add(1, std::memory_order_relaxed);
                }
                prev_bytes = s.bytes;
                prev_count = s.count;
                prev_unrec = s.unrecoverable;
            }
        });
    }

    std::vector<std::thread> writers;
    for (uint64_t w = 0; w < kWriters; ++w) {
        writers.emplace_back([&]() {
            for (uint64_t i = 0; i < kRecordsPerWriter; ++i) {
                ledger.record_permanent(kBytesPerRecord);
            }
        });
    }

    for (auto & t : writers) t.join();
    done.store(true, std::memory_order_release);
    for (auto & t : readers) t.join();

    const auto final_snap = ledger.snapshot();
    CHECK(torn_reads.load() == 0,
          "concurrent snapshot never observed torn unrecoverable=true with zero bytes/count");
    CHECK(non_monotonic_reads.load() == 0,
          "concurrent snapshot remained strictly monotonic");
    CHECK(final_snap.bytes == kWriters * kRecordsPerWriter * kBytesPerRecord,
          "all concurrent byte records retained (got %llu)",
          (unsigned long long) final_snap.bytes);
    CHECK(final_snap.count == kWriters * kRecordsPerWriter,
          "all concurrent block counts retained (got %llu)",
          (unsigned long long) final_snap.count);
    CHECK(final_snap.unrecoverable, "concurrent writes latch unrecoverable");
}

#if defined(__linux__) || defined(__ANDROID__) || defined(__APPLE__)
void test_rtld_local_dynamic_resolution_and_legacy_abi_mismatch() {
    // 1. Absent plugin / CPU-only device: never loads library, returns clean snapshot.
    bool resolved = true;
    const auto absent = ggml_hexagon_query_rpcmem_quarantine_dl(
            nullptr, /*settle_quiescent_fatal=*/true, "libnonexistent-ggml-hexagon-probe.so", &resolved);
    CHECK(!resolved, "absent plugin reports resolved=false");
    CHECK(absent.bytes == 0 && absent.count == 0 && !absent.unrecoverable,
          "absent plugin returns clean snapshot");

#if defined(TEST_QUARANTINE_MODERN_PLUGIN_PATH)
    // 2. Modern ABI plugin loaded with RTLD_NOW | RTLD_LOCAL (mirrors ggml-backend-dl.cpp).
    void * modern = dlopen(TEST_QUARANTINE_MODERN_PLUGIN_PATH, RTLD_NOW | RTLD_LOCAL);
    CHECK(modern != nullptr, "dlopen modern plugin with RTLD_LOCAL succeeded: %s",
          modern ? "ok" : dlerror());
    if (modern) {
        // Confirm RTLD_LOCAL hides symbols from RTLD_DEFAULT (proving why dladdr+RTLD_NOLOAD is needed).
        CHECK(dlsym(RTLD_DEFAULT, "ggml_hexagon_get_quarantined_rpcmem_bytes") == nullptr,
              "RTLD_LOCAL plugin symbols are hidden from RTLD_DEFAULT");

        void * anchor = dlsym(modern, "test_quarantine_plugin_anchor");
        auto stage_fn = reinterpret_cast<void (*)(uint64_t)>(
                dlsym(modern, "test_quarantine_plugin_stage_fatal_leak"));
        auto retire_calls_fn = reinterpret_cast<uint64_t (*)(void)>(
                dlsym(modern, "test_quarantine_plugin_retire_calls"));
        CHECK(anchor != nullptr && stage_fn != nullptr && retire_calls_fn != nullptr,
              "modern plugin exported test control symbols");

        if (anchor && stage_fn && retire_calls_fn) {
            constexpr uint64_t kStagedLeak = 256ULL * 1024ULL * 1024ULL;
            stage_fn(kStagedLeak);

            // Read-only query (settle=false) must resolve via dladdr+RTLD_NOLOAD
            // without triggering retire_quiescent_fatal_sessions().
            bool res_ro = false;
            const auto snap_ro = ggml_hexagon_query_rpcmem_quarantine_dl(
                    anchor, /*settle_quiescent_fatal=*/false, "libnonexistent-ggml-hexagon-probe.so", &res_ro);
            CHECK(res_ro, "dladdr+RTLD_NOLOAD resolved RTLD_LOCAL plugin on read-only query");
            CHECK(retire_calls_fn() == 0, "settle=false did not invoke retire hook");
            CHECK(snap_ro.bytes == 0 && snap_ro.count == 0 && !snap_ro.unrecoverable,
                  "before retiring fatal session, permanent ledger is still 0");

            // Reload-gate query (settle=true) retires the quiescent fatal session
            // and immediately observes the newly committed 256 MiB permanent leak.
            bool res_settle = false;
            const auto snap_settled = ggml_hexagon_query_rpcmem_quarantine_dl(
                    anchor, /*settle_quiescent_fatal=*/true, "libnonexistent-ggml-hexagon-probe.so", &res_settle);
            CHECK(res_settle, "dladdr+RTLD_NOLOAD resolved RTLD_LOCAL plugin on settle query");
            CHECK(retire_calls_fn() == 1, "settle=true invoked retire hook exactly once");
            CHECK(snap_settled.bytes == kStagedLeak && snap_settled.count == 1 && snap_settled.unrecoverable,
                  "settle query observed committed 256 MiB permanent leak");
            CHECK(ggml_hexagon_rpcmem_quarantine_should_block_reload(snap_settled),
                  "256 MiB settled leak triggers reload block");

            // Subsequent read-only query continues seeing the committed permanent leak.
            bool res_after = false;
            const auto snap_after = ggml_hexagon_query_rpcmem_quarantine_dl(
                    anchor, /*settle_quiescent_fatal=*/false, "libnonexistent-ggml-hexagon-probe.so", &res_after);
            CHECK(res_after && snap_after.bytes == kStagedLeak && snap_after.count == 1 && snap_after.unrecoverable,
                  "subsequent read-only query observes persisted permanent leak");
            CHECK(retire_calls_fn() == 1, "subsequent read-only query did not re-invoke retire");
        }
        CHECK(dlclose(modern) == 0, "dlclose modern plugin succeeded cleanly");
    }
#endif

#if defined(TEST_QUARANTINE_LEGACY_PLUGIN_PATH)
    // 3. Legacy/mismatched ABI plugin lacking the new C API exports degrades cleanly.
    void * legacy = dlopen(TEST_QUARANTINE_LEGACY_PLUGIN_PATH, RTLD_NOW | RTLD_LOCAL);
    CHECK(legacy != nullptr, "dlopen legacy plugin with RTLD_LOCAL succeeded: %s",
          legacy ? "ok" : dlerror());
    if (legacy) {
        void * anchor = dlsym(legacy, "test_quarantine_plugin_anchor");
        CHECK(anchor != nullptr, "legacy plugin exported anchor");
        bool res_legacy = true;
        const auto snap_legacy = ggml_hexagon_query_rpcmem_quarantine_dl(
                anchor, /*settle_quiescent_fatal=*/true, "libnonexistent-ggml-hexagon-probe.so", &res_legacy);
        CHECK(!res_legacy, "legacy ABI plugin reports resolved=false");
        CHECK(snap_legacy.bytes == 0 && snap_legacy.count == 0 && !snap_legacy.unrecoverable,
              "legacy ABI plugin degrades to clean snapshot without crashing");
        CHECK(dlclose(legacy) == 0, "dlclose legacy plugin succeeded cleanly");
    }
#endif
}
#endif

} // namespace

int main() {
    test_initial_state_and_confirmed_close_stays_zero();
    test_unconfirmed_close_variants_and_cross_session_dedup();
    test_saturation_and_threshold_policy();
    test_concurrent_writers_and_acquire_ordering();
#if defined(__linux__) || defined(__ANDROID__) || defined(__APPLE__)
    test_rtld_local_dynamic_resolution_and_legacy_abi_mismatch();
#endif

    if (g_fail != 0) {
        std::fprintf(stderr, "FAILED: %d passed, %d failed\n", g_pass, g_fail);
        return 1;
    }
    std::printf("PASS: %d check(s) passed\n", g_pass);
    return 0;
}
