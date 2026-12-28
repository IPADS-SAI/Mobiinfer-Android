#pragma once

#include "ggml-backend.h"

#include <cstdint>

struct ggml_backend_vk_probe_info {
    uint32_t struct_size;
    uint32_t api_version;
    uint32_t driver_version;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t driver_id;
    uint32_t extension_count;
};

using ggml_backend_vk_get_probe_info_fn = bool (*)(
        ggml_backend_dev_t dev, ggml_backend_vk_probe_info * out);
