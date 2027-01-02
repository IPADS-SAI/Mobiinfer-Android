#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend-impl.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

namespace {

void require(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

struct BackendState {
    size_t live = 0;
    size_t peak = 0;
    size_t allocations = 0;
    size_t fail_at = 0;
};

const char * name(ggml_backend_buffer_type_t) { return "test-limited-buffer"; }
size_t alignment(ggml_backend_buffer_type_t) { return 16; }
size_t max_size(ggml_backend_buffer_type_t) { return 128; }

void release_buffer(ggml_backend_buffer_t buffer) {
    auto & state = *static_cast<BackendState *>(buffer->buft->context);
    state.live -= buffer->size;
    std::free(buffer->context);
}

void * buffer_base(ggml_backend_buffer_t buffer) {
    return buffer->context;
}

ggml_backend_buffer_t allocate(ggml_backend_buffer_type_t type, size_t bytes) {
    auto & state = *static_cast<BackendState *>(type->context);
    if (state.fail_at != 0 && bytes >= state.fail_at) {
        return nullptr;
    }
    void * storage = std::malloc(std::max<size_t>(bytes, 1));
    require(storage != nullptr, "test backing store allocation failed");
    state.live += bytes;
    state.peak = std::max(state.peak, state.live);
    ++state.allocations;
    ggml_backend_buffer_i iface{};
    iface.free_buffer = release_buffer;
    iface.get_base = buffer_base;
    return ggml_backend_buffer_init(type, iface, storage, bytes);
}

ggml_cgraph * graph_for(ggml_context * context, std::initializer_list<size_t> leaf_sizes) {
    auto * graph = ggml_new_graph_custom(context, 16, false);
    for (const size_t bytes : leaf_sizes) {
        auto * tensor = ggml_new_tensor_1d(context, GGML_TYPE_F32, bytes / sizeof(float));
        ggml_set_input(tensor);
        ggml_build_forward_expand(graph, tensor);
    }
    return graph;
}

} // namespace

int main() {
    BackendState state;
    ggml_backend_buffer_type type{};
    type.iface.get_name = name;
    type.iface.alloc_buffer = allocate;
    type.iface.get_alignment = alignment;
    type.iface.get_max_size = max_size;
    type.context = &state;

    auto * context = ggml_init({256 * 1024, nullptr, true});
    require(context != nullptr, "could not create graph context");
    auto * allocator = ggml_gallocr_new(&type);
    require(allocator != nullptr, "could not create graph allocator");
    auto * initial = graph_for(context, {80, 80});
    require(ggml_gallocr_reserve(allocator, initial), "initial reserve failed");
    require(state.live == 160 && state.allocations == 2, "initial graph did not allocate two chunks");

    auto * grown = graph_for(context, {112, 80});
    require(ggml_gallocr_reserve(allocator, grown), "growing one chunk failed");
    require(state.live == 192 && state.peak == 192 && state.allocations == 3,
            "growth did not release the old chunk first or reused the wrong chunks");

    auto * smaller = graph_for(context, {80});
    require(ggml_gallocr_reserve(allocator, smaller), "shrinking the chunk count failed");
    require(state.live == 112 && ggml_gallocr_get_buffer_size(allocator, 0) == 112,
            "reserve retained a trailing chunk");
    require(ggml_gallocr_reserve(allocator, grown), "restoring the second chunk failed");

    auto * failing = graph_for(context, {112, 128});
    state.fail_at = 128;
    require(!ggml_gallocr_reserve(allocator, failing), "reserve did not report allocation failure");
    require(state.live == 0 && ggml_gallocr_get_buffer_size(allocator, 0) == 0,
            "failed reserve left backing buffers installed");
    state.fail_at = 0;
    require(ggml_gallocr_alloc_graph(allocator, failing), "failed reserve prevented retry");
    require(state.live == 240, "retry did not restore both chunks");

    ggml_gallocr_free(allocator);
    ggml_free(context);
    require(state.live == 0, "allocator leaked backing buffers");
    return EXIT_SUCCESS;
}
