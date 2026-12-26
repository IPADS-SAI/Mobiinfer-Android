// Device test, run as a fresh process for each pair of modes. For example,
// export GGML_HEXAGON_DEVICES=2 GGML_HEXAGON_SYNC_VIRTUAL_COPY=2
// GGML_HEXAGON_VIRTUAL_EVENT_SEQ=1 ./test-hexagon-virtual-copy
// Requires two virtual sessions on one physical HTP. No model is needed.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <array>
#include <cstdio>
#include <cstring>

namespace {
using Row = std::array<float, 256>;
static void fill(ggml_tensor * t, float v) {
    Row row{};
    row.fill(v);
    ggml_backend_tensor_set(t, row.data(), 0, sizeof row);
}
static int check(const char * name, ggml_tensor * t, float expect, bool mapped = false) {
    Row row{};
    // Hexagon's normal untiled F32 buffer is shared host memory. tensor_get()
    // would itself flush pending peers, masking an early event completion.
    if (mapped) {
        std::memcpy(row.data(), t->data, sizeof row);
    } else {
        ggml_backend_tensor_get(t, row.data(), 0, sizeof row);
    }
    int bad = 0;
    for (const auto value : row) bad += value != expect;
    std::printf("CHECK %s expected=%.0f first=%.0f mismatches=%d/256\n", name, expect, row[0], bad);
    return bad != 0;
}
struct Side {
    Side() = default;
    Side(const Side &) = delete;
    Side & operator=(const Side &) = delete;

    ggml_backend_t backend = nullptr;
    ggml_context * context = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ggml_tensor * current = nullptr;
    ggml_tensor * saved = nullptr;
    ggml_backend_event_t ev = nullptr;

    bool init(const char * name) {
        backend = ggml_backend_init_by_name(name, nullptr);
        if (!backend) return false;
        context = ggml_init({65536, nullptr, true});
        if (!context) return false;
        current = ggml_new_tensor_1d(context, GGML_TYPE_F32, 256);
        saved = ggml_new_tensor_1d(context, GGML_TYPE_F32, 256);
        buffer = ggml_backend_alloc_ctx_tensors(context, backend);
        ev = ggml_backend_event_new(ggml_backend_get_device(backend));
        return buffer && ggml_backend_buffer_is_host_addressable(buffer) && ev && current->data && saved->data;
    }
    ~Side() {
        if (ev) ggml_backend_event_free(ev);
        if (buffer) ggml_backend_buffer_free(buffer);
        if (context) ggml_free(context);
        if (backend) ggml_backend_free(backend);
    }
};
static int once(Side & a, Side & b) {
    std::printf("DIRECTION %s -> %s\n", ggml_backend_name(a.backend), ggml_backend_name(b.backend));
    int failures = 0;

    // An event on an otherwise idle destination must include the copy.
    fill(a.current, 7);
    fill(b.current, 3);
    fill(b.saved, -1);
    ggml_backend_tensor_copy_async(a.backend, b.backend, a.current, b.current);
    ggml_backend_event_record(b.ev, b.backend);
    ggml_backend_event_synchronize(b.ev);
    failures += check("copy_event", b.current, 7, true);
    ggml_backend_synchronize(b.backend);
    ggml_backend_synchronize(a.backend);
    failures += check("copy_drained", b.current, 7);

    // Save the old value before the other session overwrites it.
    fill(b.current, 3);
    ggml_backend_tensor_copy_async(b.backend, b.backend, b.current, b.saved);
    ggml_backend_tensor_copy_async(a.backend, b.backend, a.current, b.current);
    ggml_backend_synchronize(b.backend);
    ggml_backend_synchronize(a.backend);
    failures += check("read_before_overwrite", b.saved, 3);
    failures += check("write_after_read", b.current, 7);

    // The most recently queued write must win.
    fill(b.saved, 11);
    fill(b.current, 3);
    ggml_backend_tensor_copy_async(b.backend, b.backend, b.saved, b.current);
    ggml_backend_tensor_copy_async(a.backend, b.backend, a.current, b.current);
    ggml_backend_synchronize(b.backend);
    ggml_backend_synchronize(a.backend);
    failures += check("last_write_wins", b.current, 7);
    return failures;
}
} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    ggml_backend_load_all();
    Side a, b;
    if (!a.init("HTP0") || !b.init("HTP1") || ggml_backend_get_device(a.backend) == ggml_backend_get_device(b.backend)) {
        std::puts("SKIP two distinct HTP devices, buffers and events required");
        return 77;
    }
    int failures = once(a, b);
    failures += once(b, a);
    std::printf("RESULT checks=10 failures=%d\n", failures);
    return failures != 0;
}
