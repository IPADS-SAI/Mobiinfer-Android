// Offline, host-only Hexagon tiled-pack shim.
//
// A100/x86 hosts cannot load the Android Hexagon backend, but the tiled layout
// converter itself is plain C++ (ggml/src/ggml-hexagon/htp-repack.cpp).  This
// shim exposes the same `ggml_backend_pack_moe_expert` entry point as the real
// backend so tools/moe/pack_hexagon.py can generate deployment assets on a
// build host.  It intentionally exposes no devices and is not a runtime
// backend.
//
// Build (from the repository root, after configuring a build directory):
//   g++ -O2 -fPIC -shared -std=c++17 \
//       -I ggml/include -I ggml/src -I ggml/src/ggml-hexagon \
//       -I ggml/src/ggml-hexagon/htp \
//       tools/moe/host_pack.cpp ggml/src/ggml-hexagon/htp-repack.cpp \
//       -o "$BUILD_DIR/bin/libggml-hexagon.so" \
//       -L "$BUILD_DIR/bin" -lggml-base -Wl,-rpath,'$ORIGIN'
//
// The Q5_K path is the same code the device backend runs: htp_is_tiled_weight_type()
// accepts type 13 and htp_repack_tensor_tiled() uses HTP_TENSOR_TILE_SIZE_Q5_K (768).

#include "ggml-backend-impl.h"
#include "htp-repack.h"

#include <cstdint>
#include <cstring>

namespace {
int64_t round_up(int64_t n, int64_t m) { return ((n + m - 1) / m) * m; }

size_t pack_moe_expert(void * dst, const void * src, int type, int64_t ne0, int64_t ne1) {
    if (ne0 <= 0 || ne1 <= 0 || !htp_is_tiled_weight_type((ggml_type) type) ||
            ne0 % ggml_blck_size((ggml_type) type) != 0) return 0;
    const int64_t tile_k = ggml_is_quantized((ggml_type) type) ? (int64_t) htp_tensor_get_tile_k(type) : 32;
    if (ggml_is_quantized((ggml_type) type) && (ne0 % tile_k != 0)) return 0;
    const int64_t ne0_pad = round_up(ne0, tile_k);
    const int64_t ne1_pad = round_up(ne1, 32);
    const size_t bytes = htp_tiled_row_size((ggml_type) type, ne0_pad) * ne1_pad;
    if (dst && src) {
        ggml_tensor tensor = {};
        tensor.type = (ggml_type) type;
        tensor.ne[0] = ne0; tensor.ne[1] = ne1; tensor.ne[2] = tensor.ne[3] = 1;
        tensor.nb[0] = ggml_type_size(tensor.type);
        tensor.nb[1] = ggml_row_size(tensor.type, ne0);
        tensor.nb[2] = tensor.nb[3] = tensor.nb[1] * (size_t) ne1;
        tensor.data = dst;
        htp_repack_tensor_tiled_st(&tensor, src, tensor.nb[2]);
    }
    return bytes;
}

size_t pack_moe_expert_compact(void * dst, const void * src, int type, int64_t ne0, int64_t ne1) {
    if (type != GGML_TYPE_Q3_K) return pack_moe_expert(dst, src, type, ne0, ne1);
    if (ne0 <= 0 || ne0 > UINT32_MAX || ne0 % 256 || ne1 <= 0) return 0;
    const size_t slab = htp_q3k_compact_slab_size((uint32_t) ne0);
    const uint64_t rows = ((uint64_t) ne1 + 31) / 32;
    if (!slab || rows > SIZE_MAX / slab) return 0;
    if (dst && src) htp_repack_q3k_compact(dst, src, ne0, ne1);
    return rows * slab;
}

const char * reg_name(ggml_backend_reg_t) { return "hexagon-host-pack"; }
size_t reg_device_count(ggml_backend_reg_t) { return 0; }
ggml_backend_dev_t reg_device(ggml_backend_reg_t, size_t) { return nullptr; }
void * reg_proc(ggml_backend_reg_t, const char * name) {
    if (std::strcmp(name, "ggml_backend_pack_moe_expert") == 0) return (void *) pack_moe_expert;
    if (std::strcmp(name, "ggml_backend_pack_moe_expert_compact") == 0) return (void *) pack_moe_expert_compact;
    return nullptr;
}
ggml_backend_reg reg = {
    GGML_BACKEND_API_VERSION,
    { reg_name, reg_device_count, reg_device, reg_proc },
    nullptr,
};
}

extern "C" ggml_backend_reg_t ggml_backend_hexagon_reg(void) { return &reg; }

// Host validation helper: recover the exact original GGUF bytes.
extern "C" size_t ggml_host_unpack_q3k_compact(void * dst, const void * src, int64_t ne0, int64_t ne1) {
    if (!pack_moe_expert_compact(nullptr, nullptr, GGML_TYPE_Q3_K, ne0, ne1)) return 0;
    ggml_tensor tensor = {};
    tensor.type = GGML_TYPE_Q3_K;
    tensor.ne[0] = ne0; tensor.ne[1] = ne1; tensor.ne[2] = tensor.ne[3] = 1;
    tensor.nb[0] = ggml_type_size(tensor.type);
    tensor.nb[1] = ggml_row_size(tensor.type, ne0);
    tensor.nb[2] = tensor.nb[3] = tensor.nb[1] * ne1;
    tensor.data = const_cast<void *>(src);
    const size_t bytes = tensor.nb[2];
    if (dst && src) htp_unpack_q3k_compact(dst, &tensor, 0, bytes);
    return bytes;
}
