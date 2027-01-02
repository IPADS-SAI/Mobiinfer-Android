#include "jni_device_probe.h"

#include "android_env_guard.h"
#include "android_prop_registry.h"
#include "hexagon_arch.h"
#include "logging.h"
#include "q4-diag.h"
#include "q4-trace.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <exception>
#include <mutex>
#include <optional>
#include <string>
#include <unistd.h>
#include <vector>

namespace mobiinfer {

namespace {

// Minimal copies of the Hexagon SDK fastrpc structs (remote.h) needed to issue
// FASTRPC_GET_DOMAINS and DSPRPC_GET_DSP_INFO(ARCH_VER). Kept local so this
// module needs no SDK include path.
namespace htp_probe {
    constexpr int      MAX_DOMAIN_NAMELEN  = 30;
    constexpr int      FASTRPC_GET_DOMAINS = 0;   // system_req_id
    constexpr int      FASTRPC_NSP         = 1;   // fastrpc_domain_type
    constexpr int      TYPE_POS            = 5;
    constexpr uint32_t CDSP_DOMAIN_ID      = 3;   // remote.h CDSP_DOMAIN_ID
    constexpr uint32_t ARCH_VER            = 6;   // remote_dsp_attributes::ARCH_VER
    constexpr uint32_t DSPRPC_GET_DSP_INFO = 2;   // handle_control_req_id::DSPRPC_GET_DSP_INFO

    struct dsp_capability {
        uint32_t domain;
        uint32_t attribute_ID;
        uint32_t capability;
    };

    struct domain {
        int          id;
        int          instance_id;
        char         name[MAX_DOMAIN_NAMELEN];
        int          type;       // fastrpc_domain_type
        int          status;     // 0 = down, non-zero = up
        unsigned int card;
        unsigned int soc_id;
        unsigned int reserved[10];
    };

    struct domains_info {
        domain *           domains;
        int                max_domains;
        int                num_domains;
        unsigned long long flags;
    };

    struct system_req_payload {
        int          id;
        domains_info sys;
    };

    inline unsigned long long nsp_flag() {
        return static_cast<unsigned long long>(FASTRPC_NSP & ((1 << TYPE_POS) - 1));
    }
} // namespace htp_probe

// Guard the local copies against accidental divergence from the SDK ABI
// (verified against remote.h: 12 / 96 / 24 / 32 bytes, sys at offset 8).
static_assert(sizeof(htp_probe::dsp_capability)     == 12, "remote_dsp_capability ABI");
static_assert(sizeof(htp_probe::domain)             == 96, "fastrpc_domain ABI");
static_assert(sizeof(htp_probe::domains_info)       == 24, "fastrpc_domains_info ABI");
static_assert(sizeof(htp_probe::system_req_payload) == 32, "system_req_payload ABI");

// Only the thread running the synchronous HTP init/probe records fixed-format events.
thread_local FILE * g_htp_probe_file = nullptr;

// Safely query the hardware Hexagon HTP architecture via FastRPC
// remote_handle_control(DSPRPC_GET_DSP_INFO, ARCH_VER) before ggml-hexagon
// loads. Returns 0 when unavailable (non-Qualcomm or unsupported FastRPC).
int probe_fastrpc_hexagon_arch(void * lib) {
    if (!lib) {
        return 0;
    }
    using rhc_t = int (*)(uint32_t, void *, uint32_t);
    auto rhc = reinterpret_cast<rhc_t>(dlsym(lib, "remote_handle_control"));
    if (!rhc) {
        return 0;
    }
    htp_probe::dsp_capability cap = {};
    cap.domain       = htp_probe::CDSP_DOMAIN_ID;
    cap.attribute_ID = htp_probe::ARCH_VER;
    cap.capability   = 0;
    if (rhc(htp_probe::DSPRPC_GET_DSP_INFO, &cap, sizeof(cap)) != 0) {
        return 0;
    }
    return decode_fastrpc_arch_ver(cap.capability);
}

// Default-off speculative-decoder property bridge. Only "1" enables;
// unset/empty/"0"/invalid -> unsetenv so an unset property matches pre-bridge.
bool apply_q4_debug_flag(const PropDebugFlagMapping & item) {
    const std::string value = android_prop_get(item.prop);
    const bool on = q4diag::apply_debug_flag(value.c_str(), item.env);
    LOGi("%s: %s=%s -> %s=%s", item.label, item.prop,
         !value.empty() ? value.c_str() : "(unset)", item.env, on ? "1" : "(unset)");
    return on;
}

} // namespace

const char * runtime_backend_code(RuntimeBackend b) {
    switch (b) {
        case RuntimeBackend::NPU_HEXAGON: return "NPU_HEXAGON";
        case RuntimeBackend::GPU_VULKAN:  return "GPU_VULKAN";
        case RuntimeBackend::CPU:         return "CPU";
    }
    return "CPU";
}

int64_t read_total_physical_ram_bytes() {
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long page_size = sysconf(_SC_PAGESIZE);
    if (pages > 0 && page_size > 0) {
        return static_cast<int64_t>(pages) * static_cast<int64_t>(page_size);
    }
    return 0;
}

int probe_fastrpc_nsp_domains(int & probed_arch_out, bool * fastrpc_library_loaded_out) {
    probed_arch_out = 0;
    if (fastrpc_library_loaded_out) {
        *fastrpc_library_loaded_out = false;
    }

    void * lib = dlopen("libcdsprpc.so", RTLD_NOW);
    if (!lib) {
        LOGi("libcdsprpc.so not loadable - using fallback HTP sessions");
        return 0;
    }
    if (fastrpc_library_loaded_out) {
        *fastrpc_library_loaded_out = true;
    }

    probed_arch_out = probe_fastrpc_hexagon_arch(lib);

    using rsr_t = int (*)(htp_probe::system_req_payload *);
    auto rsr = reinterpret_cast<rsr_t>(dlsym(lib, "remote_system_request"));
    if (!rsr) {
        LOGi("remote_system_request symbol absent - using fallback HTP sessions");
        return 0;
    }

    htp_probe::system_req_payload req = {};
    req.id              = htp_probe::FASTRPC_GET_DOMAINS;
    req.sys.domains     = nullptr;
    req.sys.max_domains = 0;
    req.sys.flags       = htp_probe::nsp_flag();

    if (rsr(&req) != 0 || req.sys.num_domains <= 0) {
        LOGw("FastRPC FASTRPC_GET_DOMAINS query failed - using fallback HTP sessions");
        return 0;
    }

    int active_nsp = 0;
    std::vector<htp_probe::domain> domains(static_cast<size_t>(req.sys.num_domains));
    req.sys.domains     = domains.data();
    req.sys.max_domains = static_cast<int>(domains.size());
    if (rsr(&req) == 0) {
        const int count = std::min(req.sys.num_domains, static_cast<int>(domains.size()));
        for (int i = 0; i < count; ++i) {
            if (domains[i].type == htp_probe::FASTRPC_NSP && domains[i].status != 0) {
                ++active_nsp;
            }
        }
        LOGi("FastRPC reports %d active NSP domain(s) (total=%d)", active_nsp, count);
        return active_nsp >= 2 ? 2 : 1;
    }

    const int n = req.sys.num_domains;
    LOGi("FastRPC reports %d NSP domain(s) (status detail unavailable)", n);
    return n >= 2 ? 2 : 1;
}

int query_hexagon_arch() {
    using get_arch_fn = int (*)(ggml_backend_reg_t);
    const auto reg = ggml_backend_reg_by_name("HTP");
    if (!reg) {
        return -1;
    }
    auto get_arch = reinterpret_cast<get_arch_fn>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_get_arch"));
    if (!get_arch) {
        return -1;
    }
    return get_arch(reg);
}

int query_hexagon_gdn_select() {
    using get_gdn_fn = int (*)(ggml_backend_reg_t);
    const auto reg = ggml_backend_reg_by_name("HTP");
    if (!reg) {
        return -1;
    }
    auto get_gdn = reinterpret_cast<get_gdn_fn>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_gdn_select"));
    if (!get_gdn) {
        return -2;
    }
    return get_gdn(reg);
}

void set_hexagon_dma_pace_mode(int mode) {
    using set_mode_fn = void (*)(int);
    const auto reg = ggml_backend_reg_by_name("HTP");
    if (!reg) {
        return;
    }
    auto fn = reinterpret_cast<set_mode_fn>(
            ggml_backend_reg_get_proc_address(reg, "ggml_hexagon_set_dma_pace_mode"));
    if (fn) {
        fn(mode);
    }
}

int get_hexagon_dma_pace_mode() {
    using get_mode_fn = int (*)(void);
    const auto reg = ggml_backend_reg_by_name("HTP");
    if (!reg) {
        return 0;
    }
    auto fn = reinterpret_cast<get_mode_fn>(
            ggml_backend_reg_get_proc_address(reg, "ggml_hexagon_get_dma_pace_mode"));
    return fn ? fn() : 0;
}

ggml_backend_dev_t find_vulkan_gpu_device() {
    ggml_backend_dev_t vk0 = ggml_backend_dev_by_name("Vulkan0");
    if (vk0) {
        return vk0;
    }
    const size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) continue;
        const char * name = ggml_backend_dev_name(dev);
        const auto type = ggml_backend_dev_type(dev);
        if (name && std::strncmp(name, "Vulkan", 6) == 0 &&
            (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU)) {
            return dev;
        }
    }
    return nullptr;
}

ScopedHtpProbeFile::ScopedHtpProbeFile(const char * probe_path) {
    if (!probe_path || !*probe_path) {
        return;
    }
    path_ = probe_path;
    done_path_ = path_ + ".done";
    FILE * f = std::fopen(path_.c_str(), "w");
    if (!f) {
        path_.clear();
        done_path_.clear();
        return;
    }
    std::setvbuf(f, nullptr, _IONBF, 0);
    std::fputs("HTP0 probe begin\n", f);
    g_htp_probe_file = f;
}

ScopedHtpProbeFile::~ScopedHtpProbeFile() {
    finalize("exception");
}

void ScopedHtpProbeFile::finish(const char * backend_code) noexcept {
    finalize(backend_code ? backend_code : "unknown");
}

void ScopedHtpProbeFile::finalize(const char * outcome) noexcept {
    if (!g_htp_probe_file) {
        return;
    }
    std::fprintf(g_htp_probe_file, "HTP0 probe finish backend=%s\n", outcome);
    std::fclose(g_htp_probe_file);
    g_htp_probe_file = nullptr;
    if (!path_.empty()) {
        if (std::rename(path_.c_str(), done_path_.c_str()) != 0) {
            LOGw("Failed to finalize HTP probe log");
            std::remove(path_.c_str());
        }
        path_.clear();
        done_path_.clear();
    }
}

void htp_probe_log_raw_if_prefixed(const char * text) {
    if (g_htp_probe_file && text && std::strncmp(text, "htp-probe ", 10) == 0) {
        std::fputs(text, g_htp_probe_file);
    }
}

void htp_probe_log_detect_sessions_begin() {
    if (g_htp_probe_file) {
        std::fputs("htp-probe detect-sessions begin\n", g_htp_probe_file);
    }
}

void htp_probe_log_detect_sessions_done(int sessions) {
    if (g_htp_probe_file) {
        std::fprintf(g_htp_probe_file, "htp-probe detect-sessions done sessions=%d\n", sessions);
    }
}

bool probe_hexagon_session_usable(ggml_backend_dev_t htp0) {
    if (!htp0) {
        return false;
    }
    static std::mutex probe_mu;
    static std::optional<bool> cached;
    std::lock_guard<std::mutex> lk(probe_mu);
    if (cached.has_value()) {
        if (g_htp_probe_file) {
            std::fprintf(g_htp_probe_file, "HTP0 usable=%d (cached)\n", *cached ? 1 : 0);
        }
        return *cached;
    }
    bool usable = false;
    try {
        ggml_backend_t b = ggml_backend_dev_init(htp0, nullptr);
        if (b != nullptr) {
            usable = true;
            ggml_backend_free(b);
        }
    } catch (const std::exception & e) {
        LOGw("Hexagon HTP0 session probe failed (%s); falling back to GPU/CPU", e.what());
        usable = false;
    } catch (...) {
        LOGw("Hexagon HTP0 session probe failed (unknown exception); falling back to GPU/CPU");
        usable = false;
    }
    if (g_htp_probe_file) {
        std::fprintf(g_htp_probe_file, "HTP0 usable=%d\n", usable ? 1 : 0);
    }
    cached = usable;
    return usable;
}

RuntimeBackend resolve_runtime_backend(
        bool allow_htp,
        std::string & desc_out,
        const std::string & app_backend_pref) {
    std::string force = read_android_force_backend_prop();
    if (force.empty()) {
        force = app_backend_pref;
    }
    std::transform(force.begin(), force.end(), force.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });

    ggml_backend_dev_t htp0 = allow_htp ? ggml_backend_dev_by_name("HTP0") : nullptr;
    ggml_backend_dev_t vk0  = find_vulkan_gpu_device();

    auto make_htp_desc = [&]() -> std::string {
        const int arch = query_hexagon_arch();
        const char * dev_desc = htp0 ? ggml_backend_dev_description(htp0) : nullptr;
        if (arch > 0) {
            return std::string("Hexagon NPU (v") + std::to_string(arch) + ")";
        }
        return (dev_desc && *dev_desc) ? std::string("Hexagon NPU (") + dev_desc + ")" : "Hexagon NPU";
    };
    auto make_vk_desc = [&]() -> std::string {
        const char * dev_desc = vk0 ? ggml_backend_dev_description(vk0) : nullptr;
        return (dev_desc && *dev_desc) ? std::string("Vulkan GPU (") + dev_desc + ")" : "Vulkan GPU";
    };
    auto make_cpu_desc = [&]() -> std::string {
        return "CPU (ARM KleidiAI)";
    };

    if (force == "cpu") {
        desc_out = make_cpu_desc();
        return RuntimeBackend::CPU;
    }
    if (force == "vulkan" || force == "gpu") {
        if (vk0) {
            desc_out = make_vk_desc();
            return RuntimeBackend::GPU_VULKAN;
        }
        LOGw("force_backend=%s requested, but no Vulkan GPU device is available; falling back to CPU", force.c_str());
        desc_out = make_cpu_desc();
        return RuntimeBackend::CPU;
    }
    if (force == "htp" || force == "npu") {
        if (probe_hexagon_session_usable(htp0)) {
            desc_out = make_htp_desc();
            return RuntimeBackend::NPU_HEXAGON;
        }
        LOGw("force_backend=%s requested, but HTP0 session is unavailable; probing GPU/CPU", force.c_str());
    }

    if (probe_hexagon_session_usable(htp0)) {
        desc_out = make_htp_desc();
        return RuntimeBackend::NPU_HEXAGON;
    }
    if (vk0) {
        desc_out = make_vk_desc();
        return RuntimeBackend::GPU_VULKAN;
    }
    desc_out = make_cpu_desc();
    return RuntimeBackend::CPU;
}

bool is_htp_dense_vlm_arch(const char * architecture) {
    if (!architecture || architecture[0] == '\0') {
        return false;
    }
    return std::strcmp(architecture, "qwen3vl")  == 0 ||
           std::strcmp(architecture, "qwen35")   == 0 ||
           std::strcmp(architecture, "qwen2vl")  == 0 ||
           std::strcmp(architecture, "minicpmv") == 0 ||
           std::strcmp(architecture, "internvl") == 0;
}

JniInitBridgeResult apply_jni_init_env_and_props(
        const std::string & app_files_dir,
        int64_t phys_bytes,
        int64_t ram_tier_12gb_bytes) {
    JniInitBridgeResult out{};
    const char * kAppFilesDir = app_files_dir.empty() ? nullptr : app_files_dir.c_str();

    // Default to polling via the dedicated nonblocking DSP queue API.
    // Read before backend registration, which caches this setting once.
    const bool poll = read_android_htp_poll_enabled();
    android_set_or_unset_env("GGML_HEXAGON_OPPOLL", true, poll ? "1" : "0");
    LOGi("HTP response wait: %s", poll ? "poll" : "blocking");

    const bool profile = read_android_htp_profile_enabled();
    out.htp_profile = profile;
    android_set_or_unset_env("GGML_HEXAGON_PROFILE", true, profile ? "1" : "0");
    android_set_or_unset_env("LLAMA_PROFILE_TARGET", true, profile ? "1" : "0");

    // Qwen4 rollback and trace switches.
    const std::string q4_rs_property =
        android_bridge_prop_to_env(prop_keys::kQwen4Rs, "LLAMA_QWEN4_RS");
    LOGi("Qwen4 RS switch: LLAMA_QWEN4_RS=%s",
         !q4_rs_property.empty() ? q4_rs_property.c_str() : "(unset)");
    const std::string q4_ckpt_property =
        android_bridge_prop_to_env(prop_keys::kQ4CkptTrace, "LLAMA_Q4_CKPT_TRACE");
    LOGi("Qwen4 ckpt trace: LLAMA_Q4_CKPT_TRACE=%s",
         !q4_ckpt_property.empty() ? q4_ckpt_property.c_str() : "(unset)");
    const std::string q4_trace_property =
        android_bridge_prop_to_env(prop_keys::kQ4Trace, "LLAMA_Q4_TRACE");
    LOGi("Qwen4 trace: LLAMA_Q4_TRACE=%s",
         !q4_trace_property.empty() ? q4_trace_property.c_str() : "(unset)");
    q4trace::init_from_env();

    // Direct (prop -> env) bridges declared centrally in android_prop_registry.h.
    android_bridge_props_to_env(kJniInitDirectPropBridges);

    const auto q4_target_sync =
        android_bridge_prop_to_env(prop_keys::kQ4TargetSyncScope, "LLAMA_Q4_TARGET_SYNC_SCOPE");
    const bool q4_target_sync_on =
        (q4_target_sync == "0" || q4_target_sync == "1" || q4_target_sync == "2" || q4_target_sync == "3") &&
        !q4_trace_property.empty() && q4_trace_property[0] == '1';
    android_set_or_unset_env("LLAMA_Q4_TARGET_SYNC_DIR", q4_target_sync_on, kAppFilesDir);

    const auto q4_fa_num =
        android_bridge_prop_to_env(prop_keys::kQ4FaNumerics, "LLAMA_Q4_FA_NUMERICS");
    android_set_or_unset_env("LLAMA_Q4_FA_NUMERICS_DIR", q4_fa_num == "1" || q4_fa_num == "2", kAppFilesDir);

    const auto q4_hc_dump =
        android_bridge_prop_to_env(prop_keys::kQ4HcNormDump, "LLAMA_Q4_HC_NORM_DUMP");
    android_set_or_unset_env("LLAMA_Q4_HC_NORM_DIR", q4_hc_dump == "1", kAppFilesDir);

    const auto q4_indexer_num =
        android_bridge_prop_to_env(prop_keys::kQ4IndexerNumerics, "LLAMA_Q4_INDEXER_NUMERICS");
    android_set_or_unset_env("LLAMA_Q4_INDEXER_NUMERICS_DIR",
                             q4_indexer_num == "1" || q4_indexer_num == "2", kAppFilesDir);

    const auto q4_state_dump =
        android_bridge_prop_to_env(prop_keys::kQ4GdnStateDump, "LLAMA_Q4_GDN_STATE_DUMP");
    android_set_or_unset_env("LLAMA_Q4_GDN_STATE_DIR", q4_state_dump == "1", kAppFilesDir);

    const std::string q4_dsp_profile_prop = android_prop_get(prop_keys::kQ4DspProfile);
    if (!q4_dsp_profile_prop.empty()) {
        android_set_or_unset_env("GGML_HEXAGON_PROFILE", true, q4_dsp_profile_prop.c_str());
    }
    const std::string q4_ops_path = app_files_dir.empty()
        ? std::string()
        : app_files_dir + "/q4-ops.tsv";
    android_set_or_unset_env("LLAMA_Q4_DSP_PROFILE_PATH", q4_dsp_profile_prop == "1", q4_ops_path.c_str());

    // Qwen4 probe bridges declared centrally in kJniInitQ4ProbePropBridges.
    android_bridge_props_to_env(kJniInitQ4ProbePropBridges);
    const std::string q4_probe       = android_env_get_string("LLAMA_Q4_PROBE");
    const std::string q4_probe_cases = android_env_get_string("LLAMA_Q4_PROBE_CASES");
    const std::string q4_probe_refs  = android_env_get_string("LLAMA_Q4_PROBE_REFS");
    const std::string q4_probe_rep   = android_env_get_string("LLAMA_Q4_PROBE_REPEAT");
    const std::string q4_apk_sha     = android_env_get_string("LLAMA_Q4_APK_SHA256");
    const std::string q4_model_sha   = android_env_get_string("LLAMA_Q4_MODEL_SHA256");
    LOGi("Qwen4 probe: LLAMA_Q4_PROBE=%s cases=%s refs=%s repeat=%s",
         q4_probe.empty() ? "(unset)" : q4_probe.c_str(),
         q4_probe_cases.empty() ? "(unset)" : q4_probe_cases.c_str(),
         q4_probe_refs.empty() ? "(unset)" : q4_probe_refs.c_str(),
         q4_probe_rep.empty() ? "(unset)" : q4_probe_rep.c_str());
    if (!q4_apk_sha.empty()) {
        LOGi("Qwen4 probe APK SHA-256: %s", q4_apk_sha.c_str());
    }
    if (!q4_model_sha.empty()) {
        LOGi("Qwen4 probe model SHA-256: %s", q4_model_sha.c_str());
    }

    // Qwen4 rollback diagnostics: GDN select must be exported before backend load.
    const std::string q4_gdn_select_property = android_prop_get(prop_keys::kQ4GdnSelect);
    const q4diag::gdn_select_decision q4_gdn = q4diag::resolve_gdn_select(q4_gdn_select_property.c_str());
    out.q4_gdn_effective = q4_gdn.effective;
    std::string q4_gdn_env = "(unset, library default 2)";
    if (q4_gdn.set_env) {
        q4_gdn_env = std::to_string(q4_gdn.effective);
    }
    android_set_or_unset_env("GGML_HEXAGON_GDN_SELECT", q4_gdn.set_env, q4_gdn_env.c_str());
    LOGi("Qwen4 GDN select: %s=%s -> GGML_HEXAGON_GDN_SELECT=%s effective=%d (%s)%s",
         prop_keys::kQ4GdnSelect,
         !q4_gdn_select_property.empty() ? q4_gdn_select_property.c_str() : "(unset)",
         q4_gdn_env.c_str(), q4_gdn.effective, q4diag::gdn_select_mode(q4_gdn.effective),
         (!q4_gdn_select_property.empty() && !q4_gdn.valid) ? " [invalid value, using library default]" : "");

    const std::string q4_force_ckpt_property = android_prop_get(prop_keys::kQ4ForceCkpt);
    const bool q4_force_ckpt = q4diag::parse_force_ckpt(q4_force_ckpt_property.c_str());
    android_set_or_unset_env("LLAMA_Q4_FORCE_CKPT", q4_force_ckpt, "1");
    LOGi("Qwen4 force checkpoint: %s=%s -> LLAMA_Q4_FORCE_CKPT=%s",
         prop_keys::kQ4ForceCkpt,
         !q4_force_ckpt_property.empty() ? q4_force_ckpt_property.c_str() : "(unset)",
         q4_force_ckpt ? "1" : "(unset)");

    const std::string q4_rs_dump_property = android_prop_get(prop_keys::kQ4RsDump);
    const bool q4_rs_dump = !q4_rs_dump_property.empty() && q4_rs_dump_property != "0";
    android_set_or_unset_env("LLAMA_Q4_RS_DUMP", q4_rs_dump, "1");
    LOGi("Qwen4 RS dump: %s=%s -> LLAMA_Q4_RS_DUMP=%s",
         prop_keys::kQ4RsDump,
         !q4_rs_dump_property.empty() ? q4_rs_dump_property.c_str() : "(unset)",
         q4_rs_dump ? "1" : "(unset)");

    // Default-off speculative-decoder diagnostic switches (strict-"1" table).
    bool q4_spec_margin = false;
    bool q4_a4_hash     = false;
    bool q4_rs_sync     = false;
    bool q4_a4_force    = false;
    for (const auto & item : kJniInitQ4DebugFlagProps) {
        const bool on = apply_q4_debug_flag(item);
        if (std::strcmp(item.env, "LLAMA_SPEC_MARGIN_DBG") == 0) {
            q4_spec_margin = on;
        } else if (std::strcmp(item.env, "LLAMA_A4_STATE_HASH") == 0) {
            q4_a4_hash = on;
        } else if (std::strcmp(item.env, "LLAMA_Q4_RS_SYNC") == 0) {
            q4_rs_sync = on;
        } else if (std::strcmp(item.env, "LLAMA_Q4_A4_FORCE") == 0) {
            q4_a4_force = on;
        }
    }
    LOGi("Q4TRACE init trace=%d ckpt_trace=%d spec_margin=%d a4_hash=%d rs_sync=%d a4_force=%d",
         q4trace::enabled() ? 1 : 0, q4trace::ckpt_enabled() ? 1 : 0,
         q4_spec_margin ? 1 : 0, q4_a4_hash ? 1 : 0,
         q4_rs_sync ? 1 : 0, q4_a4_force ? 1 : 0);

    // Adaptive DMA transfer pacing.
    const std::string dma_pace_prop =
        android_bridge_prop_to_env(prop_keys::kDmaPaceMode, "GGML_HEXAGON_DMA_PACE_MODE");
    out.dma_pace_pinned = !dma_pace_prop.empty();
    android_bridge_props_to_env(kJniInitDmaPacePropBridges);
    LOGi("HTP adaptive DMA pacing: %s=%s (pinned=%d)",
         prop_keys::kDmaPaceMode,
         !dma_pace_prop.empty() ? dma_pace_prop.c_str() : "(unset, lifecycle-managed)",
         out.dma_pace_pinned ? 1 : 0);

    // Hexagon static/dynamic memory buffer sizing.
    if (!android_env_is_set("GGML_HEXAGON_MBUF")) {
        const std::string mbuf_prop = read_android_hexagon_mbuf_prop();
        if (!mbuf_prop.empty()) {
            android_set_or_unset_env("GGML_HEXAGON_MBUF", true, mbuf_prop.c_str());
        } else {
            // On 12 GB+ devices, raise opt_mbuf_static to 1536M so a 1M Q8_0 streaming KV
            // staging layer (~1,088 MiB) fits in a single Hexagon static buffer plan, and
            // opt_mbuf_dyn=512M matches ggml-hexagon's native default for long-context compute.
            const char * default_mbuf = (phys_bytes >= ram_tier_12gb_bytes)
                ? "512M,1536M,4G"
                : "256M,512M,4G";
            android_set_or_unset_env("GGML_HEXAGON_MBUF", true, default_mbuf);
        }
    }

    return out;
}

} // namespace mobiinfer
