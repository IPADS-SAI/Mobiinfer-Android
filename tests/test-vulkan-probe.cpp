#include "ggml-backend-impl.h"

namespace {

const char * test_backend_name(ggml_backend_reg_t) {
    return "Vulkan-shaped test backend";
}

size_t test_backend_device_count(ggml_backend_reg_t) {
    return 0;
}

ggml_backend_reg test_backend_reg = {
    GGML_BACKEND_API_VERSION,
    {
        test_backend_name,
        test_backend_device_count,
        nullptr,
        nullptr,
    },
    nullptr,
};

} // namespace

static ggml_backend_reg_t test_backend_reg_fn(void) {
    return &test_backend_reg;
}

GGML_BACKEND_DL_IMPL(test_backend_reg_fn)
