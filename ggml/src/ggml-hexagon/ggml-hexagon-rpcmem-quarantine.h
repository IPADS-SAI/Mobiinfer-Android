#pragma once

// Process-wide permanent rpcmem quarantine ledger and reload-gate policy for
// the Hexagon backend.
//
// Pure C++17 header (zero Hexagon SDK or Android NDK dependencies) so host
// CTests and ASan/UBSan exercise the exact production accounting, deduplication,
// saturation, and dynamic-resolution logic used by ggml-hexagon and JNI.

#include <atomic>
#include <cstdint>
#include <limits>

#if defined(__linux__) || defined(__ANDROID__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

// Default threshold of permanently quarantined (leaked) Hexagon rpcmem bytes
// at or above which in-process model reloads are rejected to avoid stacking
// multi-GiB weights on top of unrecoverable ION/DMA-BUF allocations.
inline constexpr uint64_t GGML_HEXAGON_RPCMEM_QUARANTINE_RELOAD_THRESHOLD_BYTES =
    64ULL * 1024ULL * 1024ULL;

struct ggml_hexagon_rpcmem_quarantine_snapshot {
    uint64_t bytes         = 0;
    uint64_t count         = 0;
    bool     unrecoverable = false;
};

class ggml_hexagon_rpcmem_quarantine_ledger {
public:
    // Atomically mark a single rpcmem block as permanently leaked and account
    // its byte size once. Uses the block's own `leak_on_destroy` atomic flag so
    // cloned shared_ptr blocks referenced by multiple HTP sessions (e.g. HTP0 +
    // HTP1) or overflow + session-close paths are never double-counted.
    bool record_permanent_once(std::atomic<bool> & leak_on_destroy, uint64_t bytes) noexcept {
        if (leak_on_destroy.exchange(true, std::memory_order_acq_rel)) {
            return false;
        }
        record_permanent(bytes);
        return true;
    }

    // Unconditionally record a permanently leaked rpcmem block with saturating
    // arithmetic. Updates bytes and count before publishing `unrecoverable_`
    // with release ordering so readers that acquire `unrecoverable_` first
    // never observe a torn `{unrecoverable=true, bytes=0, count=0}` snapshot.
    void record_permanent(uint64_t bytes) noexcept {
        constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
        if (bytes > 0) {
            uint64_t cur = bytes_.load(std::memory_order_relaxed);
            for (;;) {
                const uint64_t next = (kMax - cur < bytes) ? kMax : (cur + bytes);
                if (bytes_.compare_exchange_weak(
                        cur, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                    break;
                }
            }
        }
        uint64_t cur_cnt = count_.load(std::memory_order_relaxed);
        for (;;) {
            const uint64_t next_cnt = (cur_cnt == kMax) ? kMax : (cur_cnt + 1);
            if (count_.compare_exchange_weak(
                    cur_cnt, next_cnt, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                break;
            }
        }
        unrecoverable_.store(true, std::memory_order_release);
    }

    uint64_t bytes() const noexcept {
        if (!unrecoverable_.load(std::memory_order_acquire)) {
            return 0;
        }
        return bytes_.load(std::memory_order_acquire);
    }

    uint64_t count() const noexcept {
        if (!unrecoverable_.load(std::memory_order_acquire)) {
            return 0;
        }
        return count_.load(std::memory_order_acquire);
    }

    bool has_unrecoverable() const noexcept {
        return unrecoverable_.load(std::memory_order_acquire);
    }

    ggml_hexagon_rpcmem_quarantine_snapshot snapshot() const noexcept {
        ggml_hexagon_rpcmem_quarantine_snapshot out{};
        // Acquire `unrecoverable_` first. `record_permanent` updates `bytes_`
        // and `count_` before publishing `unrecoverable_=true` with release
        // ordering, so readers never observe a half-published first record.
        if (!unrecoverable_.load(std::memory_order_acquire)) {
            return out;
        }
        out.unrecoverable = true;
        out.count         = count_.load(std::memory_order_acquire);
        out.bytes         = bytes_.load(std::memory_order_acquire);
        return out;
    }

private:
    std::atomic<uint64_t> bytes_{0};
    std::atomic<uint64_t> count_{0};
    std::atomic<bool>     unrecoverable_{false};
};

// Shared process-wide ledger owned by ggml-hexagon-buffer.cpp.
ggml_hexagon_rpcmem_quarantine_ledger & ggml_hexagon_rpcmem_quarantine_global() noexcept;

// Returns true iff session close failed to confirm DSP unmaps, requiring the
// session's quarantined_rpcmem vector to be permanently leaked.
inline bool ggml_hexagon_quarantine_close_is_unconfirmed(
        bool valid_handle,
        int  close_err,
        bool direct_hap_unconfirmed) noexcept {
    return !valid_handle || close_err != 0 || direct_hap_unconfirmed;
}

// Accounts every not-yet-leaked block in a session's quarantined_rpcmem range
// before `quarantined_rpcmem.release()` leaks the backing vector.
template <typename BlockPtrRange>
inline uint64_t ggml_hexagon_account_unconfirmed_quarantine_blocks(
        ggml_hexagon_rpcmem_quarantine_ledger & ledger,
        const BlockPtrRange &                   blocks,
        uint64_t *                              out_newly_accounted_count = nullptr) noexcept {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    uint64_t newly_bytes = 0;
    uint64_t newly_count = 0;
    for (const auto & blk : blocks) {
        if (!blk) {
            continue;
        }
        const uint64_t sz = static_cast<uint64_t>(blk->size);
        if (ledger.record_permanent_once(blk->leak_on_destroy, sz)) {
            newly_bytes = (kMax - newly_bytes < sz) ? kMax : (newly_bytes + sz);
            ++newly_count;
        }
    }
    if (out_newly_accounted_count) {
        *out_newly_accounted_count = newly_count;
    }
    return newly_bytes;
}

// Single-source reload admission predicate mirrored in HexagonQuarantineGate.kt.
// - Healthy state (0 bytes, 0 blocks, not unrecoverable) always allows reload.
// - Permanently quarantined bytes >= effective threshold blocks reload.
// - Fail-closed if an older/partial backend reports `unrecoverable=true` without
//   byte/count telemetry (`bytes == 0 && count == 0`).
inline bool ggml_hexagon_rpcmem_quarantine_should_block_reload(
        const ggml_hexagon_rpcmem_quarantine_snapshot & snap,
        uint64_t threshold_bytes = GGML_HEXAGON_RPCMEM_QUARANTINE_RELOAD_THRESHOLD_BYTES) noexcept {
    const uint64_t effective_threshold = threshold_bytes == 0 ? 1ULL : threshold_bytes;
    if (!snap.unrecoverable && snap.bytes == 0 && snap.count == 0) {
        return false;
    }
    if (snap.bytes >= effective_threshold) {
        return true;
    }
    if (snap.unrecoverable && snap.bytes == 0 && snap.count == 0) {
        return true;
    }
    return false;
}

#if defined(__linux__) || defined(__ANDROID__) || defined(__APPLE__)
// Queries the loaded Hexagon backend's exported C API symbols without directly
// linking libggml-hexagon.so and without modifying ggml-hexagon-procs.cpp.
//
// Because ggml-backend-dl loads backend plugins with RTLD_LOCAL, `dlsym(RTLD_DEFAULT, ...)`
// cannot see plugin symbols on Android/Linux. When an `anchor_addr` inside the
// loaded Hexagon plugin (e.g. a proc pointer or `ggml_backend_reg_t`) is
// available, `dladdr()` locates the already-loaded DSO path and `dlopen(..., RTLD_NOLOAD)`
// retrieves its handle without loading a second copy or leaking a refcount.
// Falls back to `RTLD_NOLOAD` on `fallback_soname` and finally `RTLD_DEFAULT`
// (for statically linked builds). Never loads libggml-hexagon.so if absent.
inline ggml_hexagon_rpcmem_quarantine_snapshot ggml_hexagon_query_rpcmem_quarantine_dl(
        const void * anchor_addr,
        bool         settle_quiescent_fatal,
        const char * fallback_soname = "libggml-hexagon.so",
        bool *       out_resolved    = nullptr) noexcept {
    if (out_resolved) {
        *out_resolved = false;
    }

    using get_bytes_fn  = uint64_t (*)(void);
    using get_count_fn  = uint64_t (*)(void);
    using has_unrec_fn  = bool (*)(void);
    using retire_fn     = void (*)(void);

    struct scoped_dl_handle {
        void * h = nullptr;
        explicit scoped_dl_handle(void * handle) noexcept : h(handle) {}
        scoped_dl_handle(const scoped_dl_handle &) = delete;
        scoped_dl_handle & operator=(const scoped_dl_handle &) = delete;
        ~scoped_dl_handle() noexcept {
            if (h) {
                (void) dlclose(h);
            }
        }
    };

    auto try_query_handle = [&](void * sym_handle, ggml_hexagon_rpcmem_quarantine_snapshot & out) noexcept -> bool {
        if (settle_quiescent_fatal) {
            auto retire = reinterpret_cast<retire_fn>(
                dlsym(sym_handle, "ggml_hexagon_retire_quiescent_fatal_sessions"));
            if (retire) {
                retire();
            }
        }
        auto has_unrec = reinterpret_cast<has_unrec_fn>(
            dlsym(sym_handle, "ggml_hexagon_has_unrecoverable_quarantine"));
        auto get_bytes = reinterpret_cast<get_bytes_fn>(
            dlsym(sym_handle, "ggml_hexagon_get_quarantined_rpcmem_bytes"));
        auto get_count = reinterpret_cast<get_count_fn>(
            dlsym(sym_handle, "ggml_hexagon_get_quarantined_rpcmem_count"));
        if (!has_unrec && !get_bytes && !get_count) {
            return false;
        }
        // Acquire unrecoverable before count/bytes (matches ledger release order).
        if (has_unrec) {
            out.unrecoverable = has_unrec();
            if (!out.unrecoverable) {
                return true;
            }
        }
        if (get_count) {
            out.count = get_count();
        }
        if (get_bytes) {
            out.bytes = get_bytes();
        }
        if (out.bytes > 0 || out.count > 0) {
            out.unrecoverable = true;
        }
        return true;
    };

    ggml_hexagon_rpcmem_quarantine_snapshot snap{};

    // 1. Exact DSO path from an address inside the loaded Hexagon plugin.
    if (anchor_addr != nullptr) {
        Dl_info info{};
        if (dladdr(anchor_addr, &info) != 0 && info.dli_fname != nullptr && info.dli_fname[0] != '\0') {
            (void) dlerror();
            scoped_dl_handle handle(dlopen(info.dli_fname, RTLD_NOLOAD | RTLD_LAZY));
            if (handle.h != nullptr && try_query_handle(handle.h, snap)) {
                if (out_resolved) {
                    *out_resolved = true;
                }
                return snap;
            }
        }
    }

    // 2. Already-loaded SONAME lookup (never loads if absent).
    if (fallback_soname != nullptr && fallback_soname[0] != '\0') {
        (void) dlerror();
        scoped_dl_handle handle(dlopen(fallback_soname, RTLD_NOLOAD | RTLD_LAZY));
        if (handle.h != nullptr && try_query_handle(handle.h, snap)) {
            if (out_resolved) {
                *out_resolved = true;
            }
            return snap;
        }
    }

    // 3. Global/static-link symbol namespace fallback.
    (void) dlerror();
    if (try_query_handle(RTLD_DEFAULT, snap)) {
        if (out_resolved) {
            *out_resolved = true;
        }
        return snap;
    }

    return snap;
}
#endif
