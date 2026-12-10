#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "llama-impl.h"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Default-off debug readback for the Qwen4 recurrent rollback ring.
//
// Enable at runtime with LLAMA_Q4_RS_DUMP=1 (the Android JNI bridge sets this
// from debug.mobiinfer.q4_rs_dump).  The graph builder registers each snapshot
// plane it writes; after the graph has completed we read both the destination
// plane and the side-op source plane back to the host and print a hash plus the
// first float.  This is diagnostic only: when the environment variable is off
// every helper below returns immediately, so the only cost is one cached bool
// check per registered copy.
//
// The readback comparison itself is compile-time optional as well.  Build with
// -DQ4_RS_SNAP_READBACK=0 to compile it out entirely.
//
// NOTE on linkage: refs() and pending_planes() must be the *same* object in
// every translation unit.  An earlier version used `static inline` here, which
// gives the function (and its function-local static) internal linkage, so the
// graph builders (qwen4exp.cpp / delta-net-base.cpp) appended to one vector
// while llama-context.cpp cleared/read another one.  The result was zero
// `match=` lines on device even though add_plane() had registered planes.
// Keep these as C++17 inline functions with external linkage.
#ifndef Q4_RS_SNAP_READBACK
#define Q4_RS_SNAP_READBACK 1
#endif

namespace q4rsdump {

inline bool enabled() {
    static const bool on = []() {
        const char * v = std::getenv("LLAMA_Q4_RS_DUMP");
        return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
    }();
    return on;
}

struct plane_ref {
    const char * kind;
    ggml_tensor * dst;
    ggml_tensor * src;
    int32_t il;
    int32_t slot;
    int64_t elems;
    int64_t src_col; // conv: column selected from conv_input; ssm: snapshot slot
};

// One registry shared by all TUs that include this header (llama-context.cpp,
// models/qwen4exp.cpp, models/delta-net-base.cpp, llama-memory-recurrent.cpp).
inline std::vector<plane_ref> & refs() {
    static std::vector<plane_ref> r;
    return r;
}

inline size_t count() {
    return refs().size();
}

inline void begin_graph() {
    if (enabled()) {
        refs().clear();
    }
}

inline void add_plane(const char * kind, ggml_tensor * dst, ggml_tensor * src,
                      int32_t il, int32_t slot, int64_t elems, int64_t src_col = -1) {
#if Q4_RS_SNAP_READBACK
    if (!enabled() || dst == nullptr || src == nullptr || elems <= 0) {
        return;
    }
    // add_plane runs while the graph is being built; buffers do not exist yet.
    // Only reject tensors that can never carry data (non-F32 planes).
    if (dst->type != GGML_TYPE_F32 || src->type != GGML_TYPE_F32) {
        return;
    }
    for (const auto & it : refs()) {
        if (it.dst == dst && it.il == il && it.slot == slot &&
                std::strcmp(it.kind, kind) == 0) {
            return;
        }
    }
    refs().push_back({kind, dst, src, il, slot, elems, src_col});
#else
    GGML_UNUSED(kind); GGML_UNUSED(dst); GGML_UNUSED(src);
    GGML_UNUSED(il);   GGML_UNUSED(slot); GGML_UNUSED(elems); GGML_UNUSED(src_col);
#endif
}

inline uint64_t fnv1a(const void * data, size_t size) {
    const uint8_t * p = (const uint8_t *) data;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < size; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

// ---------------------------------------------------------------------------
// Plane-3 lifetime probe (default off; active only with LLAMA_Q4_RS_DUMP=1).
//
// seq_rm() remembers the first 64 bytes of the rollback plane it selects.
// Right before the next graph compute we read the same row again and compare:
// match=0 means something overwrote the plane between seq_rm and the graph,
// match=1 means the rollback state survived to the next compute.  The check is
// repeated after the compute; a T=1 continuation graph writes only slot 0, so
// a mismatch there is itself a finding (a T>1 graph is expected to rewrite it).
// ---------------------------------------------------------------------------
struct plane_bytes {
    char kind[16];
    ggml_tensor * t;
    size_t off;
    size_t bytes;
    int32_t il;
    int32_t slot;
    uint8_t data[64];
};

inline std::vector<plane_bytes> & pending_planes() {
    static std::vector<plane_bytes> r;
    return r;
}

inline void remember_plane(const char * kind, ggml_tensor * t, size_t off,
                           size_t bytes, int32_t il, int32_t slot) {
#if Q4_RS_SNAP_READBACK
    if (!enabled() || t == nullptr || bytes == 0) {
        return;
    }
    if (t->type != GGML_TYPE_F32 || t->buffer == nullptr) {
        return;
    }
    if (bytes > sizeof(plane_bytes::data)) {
        bytes = sizeof(plane_bytes::data);
    }
    if (off > ggml_nbytes(t) || bytes > ggml_nbytes(t) - off) {
        return;
    }
    if (pending_planes().size() >= 64) {
        return;
    }
    plane_bytes p = {};
    std::snprintf(p.kind, sizeof(p.kind), "%s", kind);
    p.t     = t;
    p.off   = off;
    p.bytes = bytes;
    p.il    = il;
    p.slot  = slot;
    ggml_backend_tensor_get(t, p.data, off, bytes);
    pending_planes().push_back(p);
#else
    GGML_UNUSED(kind); GGML_UNUSED(t); GGML_UNUSED(off);
    GGML_UNUSED(bytes); GGML_UNUSED(il); GGML_UNUSED(slot);
#endif
}

inline void check_pending(const char * stage) {
#if Q4_RS_SNAP_READBACK
    if (!enabled()) {
        return;
    }
    auto & v = pending_planes();
    for (const auto & p : v) {
        if (p.t == nullptr || p.t->buffer == nullptr) {
            LLAMA_LOG_INFO("Qwen4 RS dump: plane3 stage=%s kind=%s il=%d slot=%d "
                    "unavailable (buffer freed)\n",
                    stage, p.kind, (int) p.il, (int) p.slot);
            continue;
        }
        uint8_t now[sizeof(plane_bytes::data)] = {};
        ggml_backend_tensor_get(p.t, now, p.off, p.bytes);
        const bool match = std::memcmp(now, p.data, p.bytes) == 0;
        float f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        std::memcpy(f, now, p.bytes < sizeof(f) ? p.bytes : sizeof(f));
        LLAMA_LOG_INFO("Qwen4 RS dump: plane3 stage=%s kind=%s il=%d slot=%d "
                "off=%zu bytes=%zu match=%d first4=%.9g,%.9g,%.9g,%.9g "
                "hash_rm=%016" PRIx64 " hash_now=%016" PRIx64 "\n",
                stage, p.kind, (int) p.il, (int) p.slot, p.off, p.bytes,
                match ? 1 : 0, (double) f[0], (double) f[1], (double) f[2], (double) f[3],
                fnv1a(p.data, p.bytes), fnv1a(now, p.bytes));
    }
    if (std::strcmp(stage, "post_compute") == 0) {
        v.clear();
    }
#else
    GGML_UNUSED(stage);
#endif
}

inline void after_compute() {
#if Q4_RS_SNAP_READBACK
    if (!enabled()) {
        return;
    }
    // Always print the registry size.  If this is 0 while the graph builder
    // registered planes, the cross-TU registry is broken again.
    LLAMA_LOG_INFO("Qwen4 RS dump: after_compute refs=%zu\n", refs().size());
    for (const auto & r : refs()) {
        if (r.elems <= 0 || r.dst == nullptr || r.src == nullptr ||
                r.dst->type != GGML_TYPE_F32 || r.src->type != GGML_TYPE_F32 ||
                r.dst->buffer == nullptr || r.src->buffer == nullptr) {
            LLAMA_LOG_INFO("Qwen4 RS dump: %s il=%d slot=%d unavailable "
                    "(dst_buffer=%d src_buffer=%d)\n",
                    r.kind, (int) r.il, (int) r.slot,
                    r.dst != nullptr && r.dst->buffer != nullptr,
                    r.src != nullptr && r.src->buffer != nullptr);
            continue;
        }
        std::vector<float> dst((size_t) r.elems);
        std::vector<float> src((size_t) r.elems);
        const size_t bytes = (size_t) r.elems * sizeof(float);
        ggml_backend_tensor_get(r.dst, dst.data(), 0, bytes);
        ggml_backend_tensor_get(r.src, src.data(), 0, bytes);
        const bool match = std::memcmp(dst.data(), src.data(), bytes) == 0;
        LLAMA_LOG_INFO("Qwen4 RS dump: %s il=%d slot=%d src_col=%" PRId64
                " elems=%" PRId64 " dst_first=%.9g src_first=%.9g dst_hash=%016" PRIx64
                " src_hash=%016" PRIx64 " match=%d\n",
                r.kind, (int) r.il, (int) r.slot, r.src_col, r.elems,
                (double) dst[0], (double) src[0],
                fnv1a(dst.data(), bytes), fnv1a(src.data(), bytes), match ? 1 : 0);
    }
    check_pending("post_compute");
#endif
}

// Read one float from a tensor row/plane.  Used by seq_rm where the row is the
// rollback plane selected by rs_idx.  Returns false if the tensor is not F32 or
// the offset is out of bounds.
inline bool tensor_float_at(ggml_tensor * t, size_t offset, float & out) {
    if (t == nullptr || t->type != GGML_TYPE_F32 || t->buffer == nullptr) {
        return false;
    }
    if (offset > ggml_nbytes(t) || sizeof(float) > ggml_nbytes(t) - offset) {
        return false;
    }
    out = 0.0f;
    ggml_backend_tensor_get(t, &out, offset, sizeof(float));
    return true;
}

} // namespace q4rsdump
