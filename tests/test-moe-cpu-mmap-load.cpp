// The oversized Android CPU plan must not populate all routed weights at load.
// Pagemap measures this process's PTEs, independent of a warm filesystem cache.
#include "llama.h"
#include "llama-cpp.h"
#include "../src/llama-model.h"
#include "ggml-backend.h"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <fcntl.h>
#include <unistd.h>

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <model.gguf>\n", argv[0]);
        return 2;
    }
    ggml_backend_load_all();
    llama_backend_init();
    auto p = llama_model_default_params();
    ggml_backend_dev_t devices[] = { nullptr };
    p.n_gpu_layers = 0;
    p.devices = devices;
    p.use_mmap = true;
    p.load_mode = LLAMA_LOAD_MODE_MMAP;
    p.use_extra_bufts = false;
    p.no_host = true;
    const long page = sysconf(_SC_PAGESIZE);
    const int fd = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
    if (fd < 0 || page <= 0) {
        std::fprintf(stderr, "SKIP: /proc/self/pagemap is unavailable\n");
        if (fd >= 0) close(fd);
        return 77;
    }
    int prefaulted = 0;
    bool control_eager = false;
    // Two loads with the Android CPU plan, then a control load with host
    // buffers enabled, which must still prefetch the mapping.
    for (int pass = 0; pass < 3; ++pass) {
        p.no_host = pass < 2;
        const auto start = std::chrono::steady_clock::now();
        llama_model_ptr model(llama_model_load_from_file(argv[1], p));
        if (!model) {
            close(fd);
            return 1;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        size_t present = 0, pages = 0;
        for (const auto & item : llama_internal_get_tensor_map(model.get())) {
            if (item.first.find("_exps.weight") == std::string::npos) {
                continue;
            }
            const ggml_tensor * t = item.second;
            const uintptr_t start_addr = (uintptr_t(t->data) + page - 1) / page;
            const uintptr_t end_addr = (uintptr_t(t->data) + ggml_nbytes(t)) / page;
            for (uintptr_t i = start_addr; i < end_addr; ++i) {
                uint64_t bits = 0;
                if (pread(fd, &bits, sizeof(bits), off_t(i * sizeof(bits))) != sizeof(bits)) {
                    std::fprintf(stderr, "SKIP: cannot read /proc/self/pagemap\n");
                    close(fd);
                    return 77;
                }
                present += (bits >> 63) & 1;
                ++pages;
            }
        }
        std::printf("load=%d%s expert_pages=%zu present=%zu load_ms=%.3f\n", pass + 1,
                    p.no_host ? "" : " (control)", pages, present, ms);
        if (!p.no_host) {
            control_eager = pages && present > pages / 2;
            continue;
        }
        // Boundary-page metadata reads are harmless; an eager full-file fault is not.
        if (!pages || present > pages / 8) {
            ++prefaulted;
        }
    }
    close(fd);
    llama_backend_free();
    if (prefaulted) {
        std::fprintf(stderr, "FAIL: CPU mmap eagerly populated unused expert weights\n");
    }
    if (!control_eager) {
        std::fprintf(stderr, "FAIL: control load with host buffers did not prefetch the mapping\n");
    }
    return prefaulted || !control_eager ? 1 : 0;
}
