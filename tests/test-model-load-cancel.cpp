#include "llama.h"
#include "get-model.h"

#include <cstdio>
#include <cstdlib>

int main(int argc, char * argv[]) {
    const char * model_path = get_model_or_exit(argc, argv);
    std::fprintf(stderr, "using '%s'\n", model_path);

    llama_backend_init();

    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    params.use_mmap = false;

    bool cancel_requested = false;
    params.progress_callback_user_data = &cancel_requested;
    params.progress_callback = [](float progress, void * user_data) -> bool {
        if (progress < 0.5f) {
            return true;
        }
        *static_cast<bool *>(user_data) = true;
        return false;
    };

    auto * model = llama_model_load_from_file(model_path, params);
    if (model != nullptr) {
        std::fprintf(stderr, "error: expected model load to be cancelled\n");
        llama_model_free(model);
        llama_backend_free();
        return EXIT_FAILURE;
    }
    if (!cancel_requested) {
        std::fprintf(stderr, "error: model load failed before cancellation was requested\n");
        llama_backend_free();
        return EXIT_FAILURE;
    }

    params.progress_callback = nullptr;
    params.progress_callback_user_data = nullptr;

    model = llama_model_load_from_file(model_path, params);
    if (model == nullptr) {
        std::fprintf(stderr, "error: expected subsequent model load to succeed\n");
        llama_backend_free();
        return EXIT_FAILURE;
    }

    llama_model_free(model);
    llama_backend_free();
    return EXIT_SUCCESS;
}
