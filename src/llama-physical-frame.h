#pragma once

#include "ggml-cpp.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <cstring>
#include <memory>
#include <vector>

namespace llama_physical {
using buffer = ggml_backend_buffer_t;
using type = ggml_backend_buffer_type_t;

template<class Fn> inline Fn proc(type bt, const char * name) {
    auto * dev = ggml_backend_buft_get_device(bt);
    return dev ? reinterpret_cast<Fn>(ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), name)) : nullptr;
}

inline bool handoff(buffer b, type bt) {
    auto fn = proc<bool(*)(buffer,type)>(bt, "ggml_backend_hexagon_handoff");
    return fn && fn(b,bt);
}

struct frame;
struct slice {
    std::shared_ptr<frame> owner;
    size_t offset;
    size_t bytes;
};

// Mutated only by the context thread at a synchronized graph boundary.
// Tensor buffers point at the parent (DSP offsets are relative to the fd).
// KV grows from the front. Discardable Engram rows grow from the end.
struct frame {
    buffer buf = nullptr;
    type requested_type = nullptr;
    int32_t home_layer = -1;
    int32_t home_chunk = -1;
    size_t capacity = 0;
    bool verify = false;
    std::vector<std::weak_ptr<slice>> spans;
    std::vector<int32_t> tags;
    size_t row_bytes = 0;

    // Explicit trim and teardown share the same fail-closed unmap.
    // Never credit a failed RPC or a transfer to another pool owner.
    size_t release() {
        if (!buf || live()) return 0;
        auto drop = proc<bool(*)(buffer)>(ggml_backend_buffer_get_type(buf), "ggml_backend_extended_unmap_buffer");
        const bool confirmed = drop && drop(buf);
        if (confirmed) ggml_backend_buffer_free(buf);
        else fprintf(stderr, "physical quarantine: unconfirmed DSP unmap, %zu bytes retained\n",capacity);
        buf = nullptr;
        return confirmed ? capacity : 0;
    }
    ~frame() { release(); }
    size_t live() const {
        size_t n = 0;
        for (const auto & ref : spans) if (auto s = ref.lock()) n += s->bytes;
        return n;
    }
    size_t end() const {
        size_t n = 0;
        for (const auto & ref : spans) if (auto s = ref.lock()) n = std::max(n, s->offset+s->bytes);
        return n;
    }
    static std::shared_ptr<slice> reserve(const std::shared_ptr<frame> & f, size_t bytes) {
        if (!bytes || bytes > f->capacity) return {};
        size_t off = 0;
        auto & spans = f->spans;
        spans.erase(std::remove_if(spans.begin(),spans.end(),[](const std::weak_ptr<slice> & w){return w.expired();}),spans.end());
        auto it = spans.begin();
        for (;it != spans.end();++it) {
            const auto s = it->lock();
            if (s->offset-off >= bytes) break;
            off = s->offset+s->bytes;
        }
        if (bytes > f->capacity-off) return {};
        auto result = std::make_shared<slice>(slice{f,off,bytes});
        spans.insert(it,result);
        if (f->row_bytes) f->tags.resize(std::min(f->tags.size(),(f->capacity-off-bytes)/f->row_bytes));
        return result;
    }
};

// Until peer publication succeeds, the frame is the sole owner. On an
// early return, disarm the staging arena before its destructor frees buffers.
struct staged_return {
    frame * source;
    buffer & staging;
    staged_return(frame * f, buffer & b) : source(f), staging(b) {}
    staged_return(const staged_return &) = delete;
    ~staged_return() { if (source) staging = nullptr; }
    void publish() {
        if (!source) return;
        source->buf = nullptr;
        source = nullptr;
    }
};

// The pager reads this pointer only during a synchronous handoff.
struct transfer_scope {
    frame *& slot;
    transfer_scope(frame *& slot, frame & f) : slot(slot) {
        GGML_ASSERT(!slot);
        slot = &f;
    }
    transfer_scope(const transfer_scope &) = delete;
    ~transfer_scope() { slot = nullptr; }
};

// Keep the ordinary owning allocation as a fallback. Clearing a sublease
// must never zero the rest of the parent, even on context reset.
struct storage {
    ggml_backend_buffer_ptr owned;
    std::shared_ptr<slice> part;
    buffer get() const { return part ? part->owner->buf : owned.get(); }
    explicit operator bool() const { return get() != nullptr; }
    size_t size() const { return part ? part->bytes : ggml_backend_buffer_get_size(get()); }
    size_t owned_bytes() const { return owned ? ggml_backend_buffer_get_size(owned.get()) : 0; }
    void reset() { owned.reset(); part.reset(); }
    void clear() {
        if (part) memset(static_cast<char *>(ggml_backend_buffer_get_base(get()))+part->offset,0,part->bytes);
        else ggml_backend_buffer_clear(get(),0);
    }
};

inline bool bind(ggml_context * ctx, buffer b, size_t off, size_t bytes) {
    auto alloc = ggml_tallocr_new(b);
    if (alloc.offset || off % alloc.alignment || off > ggml_backend_buffer_get_size(b) ||
        bytes > ggml_backend_buffer_get_size(b)-off) return false;
    alloc.offset = off;
    for (auto * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx,t)) {
        if (t->data) continue;
        if (!t->view_src && GGML_PAD(ggml_backend_buffer_get_alloc_size(b,t),alloc.alignment) > off+bytes-alloc.offset) return false;
        if ((t->view_src ? ggml_backend_view_init(t) : ggml_tallocr_alloc(&alloc,t)) != GGML_STATUS_SUCCESS) return false;
    }
    return true;
}
}
