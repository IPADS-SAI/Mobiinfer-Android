#pragma once
#include "ggml-backend.h"
#include "llama-impl.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <vector>

// Default-off, bounded state capture. Each inference worker owns its registry;
// target/draft contexts have separate keys, including across graph reuse.
namespace q4gdnstate {
inline bool enabled() {
    static const bool on = [] {
        const char * p = std::getenv("LLAMA_Q4_GDN_STATE_DUMP");
        return p && std::strcmp(p, "1") == 0;
    }();
    return on;
}
struct plane { ggml_tensor * base; size_t offset; size_t bytes; int32_t layer; int32_t slot; };
struct registration { std::vector<plane> planes; unsigned captures = 0; };
inline auto & registry() { static thread_local std::map<const void *, registration> r; return r; }
inline const void * & active() { static thread_local const void * p = nullptr; return p; }
struct graph_binding {
    const void * previous = nullptr;
    explicit graph_binding(const void * owner) {
        if (enabled()) { previous = active(); active() = owner; registry()[owner].planes.clear(); }
    }
    ~graph_binding() { if (enabled()) active() = previous; }
};
inline void add(ggml_tensor * base, size_t offset, size_t bytes, int32_t layer, int32_t slot) {
    if (!enabled() || !active()) return; // Ignore reserve graphs without an owner.
    if (!base || base->type != GGML_TYPE_F32 || !bytes || offset > ggml_nbytes(base) || bytes > ggml_nbytes(base)-offset) {
        throw std::runtime_error("Q4 GDN state capture invalid plane");
    }
    registry()[active()].planes.push_back({base,offset,bytes,layer,slot});
}
inline bool needs_readback(const void * owner) {
    if (!enabled()) return false;
    const auto it = registry().find(owner);
    return it != registry().end() && !it->second.planes.empty() && it->second.captures < 2;
}
inline void after_compute(const void * owner, int64_t tokens, int64_t position) {
    if (!needs_readback(owner)) return;
    auto & r = registry().at(owner);
    const char * dir = std::getenv("LLAMA_Q4_GDN_STATE_DIR");
    if (!dir || !*dir) throw std::runtime_error("Q4 GDN state capture requires output directory");
    char path[1024];
    const int n = std::snprintf(path,sizeof(path),"%s/q4-gdn-state-%u.bin",dir,r.captures);
    if (n < 0 || size_t(n) >= sizeof(path)) throw std::runtime_error("Q4 GDN state path too long");
    FILE * f = std::fopen(path,"wb");
    if (!f) throw std::runtime_error("Q4 GDN state capture open failed");
    bool ok = true; size_t total = 0;
    for (const auto & p : r.planes) {
        if (!p.base->buffer) { ok = false; break; }
        std::vector<uint8_t> bytes(p.bytes);
        ggml_backend_tensor_get(p.base,bytes.data(),p.offset,p.bytes);
        const uint64_t size = p.bytes;
        ok = std::fwrite(&p.layer,sizeof(p.layer),1,f)==1 &&
             std::fwrite(&p.slot,sizeof(p.slot),1,f)==1 &&
             std::fwrite(&size,sizeof(size),1,f)==1 &&
             std::fwrite(bytes.data(),1,bytes.size(),f)==bytes.size();
        if (!ok) break;
        total += p.bytes;
    }
    if (std::fclose(f) != 0) ok = false;
    if (!ok) throw std::runtime_error("Q4 GDN state capture incomplete");
    LLAMA_LOG_INFO("Q4GDNSTATE capture=%u T=%lld pos=%lld planes=%zu bytes=%zu file=%s\n",
            r.captures,(long long)tokens,(long long)position,r.planes.size(),total,path);
    ++r.captures;
}
} // namespace q4gdnstate
