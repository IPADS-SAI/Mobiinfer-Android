#pragma once

// Internal hardware/FastRPC/backend probe and one-time JNI process-init
// property-bridge helpers shared by llama_jni.cpp and moe_runtime.cpp.

#include "ggml-backend.h"

#include <cstdint>
#include <string>

namespace mobiinfer {

// Runtime accelerator selection: Qualcomm Hexagon NPU -> Mobile Vulkan GPU -> CPU.
enum class RuntimeBackend {
    NPU_HEXAGON,
    GPU_VULKAN,
    CPU,
};

const char * runtime_backend_code(RuntimeBackend b);

// Total physical device RAM in bytes via sysconf(_SC_PHYS_PAGES * _SC_PAGESIZE), or 0.
int64_t read_total_physical_ram_bytes();

// Probe FastRPC NSP (CDSP/HTP) domain count and DSP architecture via libcdsprpc.so.
// Returns 1 or 2 when FastRPC reports active domains, or 0 when FastRPC is
// unavailable (caller should fall back to SoC/arch heuristic).
// Always populates `probed_arch_out` (>0 if DSPRPC_GET_DSP_INFO succeeded, else 0).
// When non-null, `fastrpc_library_loaded_out` is set to true iff `dlopen("libcdsprpc.so")`
// succeeded, distinguishing missing FastRPC on non-Qualcomm devices from transient
// CDSP handshake failures.
int probe_fastrpc_nsp_domains(int & probed_arch_out, bool * fastrpc_library_loaded_out = nullptr);

// Query the registered Hexagon backend for DSP arch / GDN select / DMA pace mode.
int  query_hexagon_arch();
int  query_hexagon_gdn_select();
void set_hexagon_dma_pace_mode(int mode);
int  get_hexagon_dma_pace_mode();

// Locate the first usable mobile Vulkan GPU ggml backend device, or nullptr.
ggml_backend_dev_t find_vulkan_gpu_device();

// Unbuffered HTP crash-guard probe file scoped to the synchronous init thread.
class ScopedHtpProbeFile {
public:
    explicit ScopedHtpProbeFile(const char * probe_path);
    ~ScopedHtpProbeFile();

    ScopedHtpProbeFile(const ScopedHtpProbeFile &) = delete;
    ScopedHtpProbeFile & operator=(const ScopedHtpProbeFile &) = delete;

    void finish(const char * backend_code) noexcept;

private:
    void finalize(const char * outcome) noexcept;

    std::string path_;
    std::string done_path_;
};

// Emit an htp-probe line if the current thread has an active ScopedHtpProbeFile.
void htp_probe_log_raw_if_prefixed(const char * text);
void htp_probe_log_detect_sessions_begin();
void htp_probe_log_detect_sessions_done(int sessions);

// Probe whether HTP0 can open a FastRPC session (cached across calls).
bool probe_hexagon_session_usable(ggml_backend_dev_t htp0);

// Resolve effective runtime backend (honoring debug.mobiinfer.force_backend
// first, then optional app_backend_pref from `<cache_dir>/inference_backend.pref`)
// and populate a human-readable description.
RuntimeBackend resolve_runtime_backend(
        bool allow_htp,
        std::string & desc_out,
        const std::string & app_backend_pref = {});

// Dense VLM architectures supported for Hexagon HTP vision offloading.
bool is_htp_dense_vlm_arch(const char * architecture);

// Result of applying one-time process-init debug properties and environment
// defaults before ggml backend registration.
struct JniInitBridgeResult {
    int  q4_gdn_effective = 2;
    bool htp_profile      = false;
    bool dma_pace_pinned  = false;
};

// Apply all one-time process-init HTP/Qwen4/DMA/mbuf debug properties via
// android_prop_registry.h and android_env_guard.h (zero bare setenv/unsetenv).
JniInitBridgeResult apply_jni_init_env_and_props(
        const std::string & app_files_dir,
        int64_t phys_bytes,
        int64_t ram_tier_12gb_bytes);

} // namespace mobiinfer
