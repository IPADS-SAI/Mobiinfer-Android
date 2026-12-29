// Shared-library test fixtures for validating RTLD_LOCAL dynamic symbol
// resolution of Hexagon rpcmem quarantine C APIs (both modern ABI and legacy
// ABI mismatch).

#include "ggml-hexagon-rpcmem-quarantine.h"

#include <atomic>
#include <cstdint>

#if defined(_WIN32)
#define TEST_PLUGIN_EXPORT __declspec(dllexport)
#else
#define TEST_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

extern "C" {

TEST_PLUGIN_EXPORT void test_quarantine_plugin_anchor(void);
TEST_PLUGIN_EXPORT void test_quarantine_plugin_anchor(void) {}

#if defined(TEST_QUARANTINE_PLUGIN_MODERN_ABI)

static ggml_hexagon_rpcmem_quarantine_ledger g_plugin_ledger;
static std::atomic<uint64_t>                 g_pending_fatal_bytes{0};
static std::atomic<uint64_t>                 g_retire_calls{0};

TEST_PLUGIN_EXPORT void     test_quarantine_plugin_stage_fatal_leak(uint64_t bytes);
TEST_PLUGIN_EXPORT uint64_t test_quarantine_plugin_retire_calls(void);
TEST_PLUGIN_EXPORT uint64_t ggml_hexagon_get_quarantined_rpcmem_bytes(void);
TEST_PLUGIN_EXPORT uint64_t ggml_hexagon_get_quarantined_rpcmem_count(void);
TEST_PLUGIN_EXPORT bool     ggml_hexagon_has_unrecoverable_quarantine(void);
TEST_PLUGIN_EXPORT void     ggml_hexagon_retire_quiescent_fatal_sessions(void);

TEST_PLUGIN_EXPORT void test_quarantine_plugin_stage_fatal_leak(uint64_t bytes) {
    g_pending_fatal_bytes.store(bytes, std::memory_order_release);
}

TEST_PLUGIN_EXPORT uint64_t test_quarantine_plugin_retire_calls(void) {
    return g_retire_calls.load(std::memory_order_acquire);
}

TEST_PLUGIN_EXPORT uint64_t ggml_hexagon_get_quarantined_rpcmem_bytes(void) {
    return g_plugin_ledger.bytes();
}

TEST_PLUGIN_EXPORT uint64_t ggml_hexagon_get_quarantined_rpcmem_count(void) {
    return g_plugin_ledger.count();
}

TEST_PLUGIN_EXPORT bool ggml_hexagon_has_unrecoverable_quarantine(void) {
    return g_plugin_ledger.has_unrecoverable();
}

TEST_PLUGIN_EXPORT void ggml_hexagon_retire_quiescent_fatal_sessions(void) {
    g_retire_calls.fetch_add(1, std::memory_order_acq_rel);
    const uint64_t staged = g_pending_fatal_bytes.exchange(0, std::memory_order_acq_rel);
    if (staged > 0) {
        g_plugin_ledger.record_permanent(staged);
    }
}

#endif // defined(TEST_QUARANTINE_PLUGIN_MODERN_ABI)

} // extern "C"
