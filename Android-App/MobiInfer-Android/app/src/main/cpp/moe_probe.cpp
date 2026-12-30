#include "moe_probe.h"

#include "android_env_guard.h"
#include "gguf.h"
#include "jni_device_probe.h"
#include "logging.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string_view>
#include <tuple>
#include <unistd.h>

#ifdef __ANDROID__
#include <sched.h>
#endif

namespace mobiinfer {

int minicpm5_vulkan_ubatch(const std::string & model_path) {
    auto * device = find_vulkan_gpu_device();
    const char * description = device ? ggml_backend_dev_description(device) : nullptr;
    if (!description || std::string_view(description) != "Adreno (TM) 750") {
        return 0;
    }

    const gguf_init_params params{true, nullptr};
    const std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(
        gguf_init_from_file(model_path.c_str(), params), &gguf_free);
    if (!gguf) {
        return 0;
    }
    const int64_t arch_key = gguf_find_key(gguf.get(), "general.architecture");
    if (arch_key < 0 || gguf_get_kv_type(gguf.get(), arch_key) != GGUF_TYPE_STRING ||
        std::string_view(gguf_get_val_str(gguf.get(), arch_key)) != "minicpm5_moe") {
        return 0;
    }
    int expert_tensors = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(gguf.get()); ++i) {
        const std::string_view name = gguf_get_tensor_name(gguf.get(), i);
        if (name.find("_exps.weight") != std::string_view::npos) {
            if (gguf_get_tensor_type(gguf.get(), i) != GGML_TYPE_Q3_K) {
                return 0;
            }
            ++expert_tensors;
        }
    }
    // Eight token rows stay on the indexed matvec path for these Q3_K experts.
    return expert_tensors == 27 * 3 ? 8 : 0;
}

int64_t probe_gguf_resident_dense_bytes(const std::string & model_path, bool has_external_experts,
                                        uint32_t & qwen35_35b_file_type) {
    qwen35_35b_file_type = 0;
    if (model_path.empty()) {
        return 0;
    }
    struct gguf_init_params gparams = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ nullptr,
    };
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gctx(
        gguf_init_from_file(model_path.c_str(), gparams), &gguf_free);
    if (!gctx) {
        return 0;
    }
    int effective_layers = -1;
    const int64_t arch_key = gguf_find_key(gctx.get(), "general.architecture");
    if (arch_key >= 0 && gguf_get_kv_type(gctx.get(), arch_key) == GGUF_TYPE_STRING) {
        const char * arch = gguf_get_val_str(gctx.get(), arch_key);
        if (arch && arch[0] != '\0') {
            const std::string blk_key_name = std::string(arch) + ".block_count";
            const std::string nextn_key_name = std::string(arch) + ".nextn_predict_layers";
            const int64_t blk_key = gguf_find_key(gctx.get(), blk_key_name.c_str());
            const int64_t nextn_key = gguf_find_key(gctx.get(), nextn_key_name.c_str());
            if (has_external_experts && std::string_view(arch) == "qwen35moe") {
                const auto size = gguf_find_key(gctx.get(), "general.size_label");
                const auto type = gguf_find_key(gctx.get(), "general.file_type");
                if (size >= 0 && gguf_get_kv_type(gctx.get(), size) == GGUF_TYPE_STRING &&
                    std::string_view(gguf_get_val_str(gctx.get(), size)) == "35B-A3B" &&
                    type >= 0 && gguf_get_kv_type(gctx.get(), type) == GGUF_TYPE_UINT32) {
                    qwen35_35b_file_type = gguf_get_val_u32(gctx.get(), type);
                }
            }
            if (blk_key >= 0 && gguf_get_kv_type(gctx.get(), blk_key) == GGUF_TYPE_UINT32 &&
                nextn_key >= 0 && gguf_get_kv_type(gctx.get(), nextn_key) == GGUF_TYPE_UINT32) {
                const uint32_t blk_cnt = gguf_get_val_u32(gctx.get(), blk_key);
                const uint32_t nextn_cnt = gguf_get_val_u32(gctx.get(), nextn_key);
                if (nextn_cnt > 0 && blk_cnt > nextn_cnt && blk_cnt <= 4096u) {
                    effective_layers = static_cast<int>(blk_cnt - nextn_cnt);
                }
            }
        }
    }
    int64_t total = 0;
    const int64_t n_tensors = gguf_get_n_tensors(gctx.get());
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gctx.get(), i);
        if (!moe_should_count_resident_dense_tensor(name, has_external_experts, effective_layers)) {
            continue;
        }
        const size_t sz = gguf_get_tensor_size(gctx.get(), i);
        if (sz > static_cast<size_t>(std::numeric_limits<int64_t>::max() - total)) {
            return 0;
        }
        total += static_cast<int64_t>(sz);
    }
    return total;
}

DraftGgufMeta probe_gguf_draft_meta(const std::string & draft_path) {
    DraftGgufMeta meta{};
    if (draft_path.empty()) {
        return meta;
    }
    struct gguf_init_params gparams = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ nullptr,
    };
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gctx(
        gguf_init_from_file(draft_path.c_str(), gparams), &gguf_free);
    if (!gctx) {
        return meta;
    }
    const int64_t arch_key = gguf_find_key(gctx.get(), "general.architecture");
    if (arch_key >= 0 && gguf_get_kv_type(gctx.get(), arch_key) == GGUF_TYPE_STRING) {
        const char * s = gguf_get_val_str(gctx.get(), arch_key);
        if (s && s[0] != '\0') {
            meta.arch = s;
        }
    }
    if (meta.arch.empty()) {
        return meta;
    }
    auto read_u32_key = [&](const std::string & key) -> uint32_t {
        const int64_t k = gguf_find_key(gctx.get(), key.c_str());
        if (k < 0) {
            return 0u;
        }
        const gguf_type t = gguf_get_kv_type(gctx.get(), k);
        if (t == GGUF_TYPE_UINT32) {
            return gguf_get_val_u32(gctx.get(), k);
        }
        if (t == GGUF_TYPE_INT32) {
            const int32_t v = gguf_get_val_i32(gctx.get(), k);
            return v > 0 ? static_cast<uint32_t>(v) : 0u;
        }
        return 0u;
    };

    if (meta.arch == "dspine") {
        const uint32_t bs = read_u32_key("dspine.block_size");
        if (bs >= 2u && bs <= 64u) {
            meta.dspine_block_size = static_cast<int>(bs);
        }
        return meta;
    }

    uint32_t n_swa = read_u32_key(meta.arch + ".attention.sliding_window");
    const uint32_t n_ctx_train = read_u32_key(meta.arch + ".context_length");

    // Mirror llama-model-config.h / llama-model.cpp LLAMA_DFLASH_SWA runtime override so memory
    // planning and auto-Q8_0 draft KV selection match the effective runtime SWA window.
    if (meta.arch == "dflash") {
        if (const char * env_swa = android_env_get("LLAMA_DFLASH_SWA"); env_swa && *env_swa) {
            errno = 0;
            char * end = nullptr;
            const long long v = std::strtoll(env_swa, &end, 10);
            if (end != env_swa) {
                while (*end && std::isspace(static_cast<unsigned char>(*end))) {
                    ++end;
                }
            }
            if (errno == 0 && end != env_swa && *end == '\0' &&
                v > 0 && v <= std::numeric_limits<int32_t>::max()) {
                uint64_t req = static_cast<uint64_t>(v);
                if (n_ctx_train > 0 && req > static_cast<uint64_t>(n_ctx_train)) {
                    req = static_cast<uint64_t>(n_ctx_train);
                }
                n_swa = static_cast<uint32_t>(req);
            }
        }
    }
    meta.n_swa = n_swa > static_cast<uint32_t>(std::numeric_limits<int>::max())
        ? std::numeric_limits<int>::max()
        : static_cast<int>(n_swa);
    return meta;
}

std::string probe_experts_bundle(const std::string & experts_dir,
                                 MoeMemoryProbe & probe,
                                 int & min_quant_group_layers,
                                 nlohmann::json & qwen_entries,
                                 bool & compact_q3k) {
    std::string arch;
    min_quant_group_layers = 0;
    std::error_code ec;
    const std::filesystem::path root(experts_dir);
    if (!std::filesystem::is_directory(root, ec)) {
        return arch;
    }
    // 1. Read arch, expert_count, expert_used_count & quant-group sizes from manifest.json if present.
    {
        std::ifstream mf(root / "manifest.json");
        if (mf) {
            try {
                auto j = nlohmann::json::parse(mf);
                const auto layout = j.find("backend_layout");
                compact_q3k = layout != j.end() && *layout == "hexagon-tiled-q3k-compact-v1";
                if (j.contains("model") && j["model"].is_object()) {
                    const auto & m = j["model"];
                    if (m.contains("arch") && m["arch"].is_string()) {
                        arch = m["arch"].get<std::string>();
                    }
                    if (m.contains("expert_count") && m["expert_count"].is_number_integer()) {
                        probe.n_expert = m["expert_count"].get<int>();
                    }
                    if (m.contains("expert_used_count") && m["expert_used_count"].is_number_integer()) {
                        probe.n_expert_used = m["expert_used_count"].get<int>();
                    }
                }
                if (j.contains("entries") && j["entries"].is_array()) {
                    // Mirror llama-model.cpp quant grouping: (tensor_family, bytes_per_expert, quant_type).
                    using group_key = std::tuple<std::string, int64_t, std::string>;
                    std::map<group_key, std::set<int>> group_layers;
                    for (const auto & item : j["entries"]) {
                        if (!item.is_object()) continue;
                        const std::string fam = item.value("tensor_family", std::string());
                        if (fam != "ffn_gate_up_exps" && fam != "ffn_gate_exps" &&
                            fam != "ffn_up_exps" && fam != "ffn_down_exps") {
                            continue;
                        }
                        const int layer = item.value("layer", -1);
                        const int64_t bpe = item.value("bytes_per_expert", int64_t(0));
                        const std::string qtype = item.value("quant_type", std::string());
                        if (layer < 0 || bpe <= 0 || qtype.empty()) continue;
                        group_layers[{fam, bpe, qtype}].insert(layer);
                    }
                    if ((arch == "qwen3moe" || arch == "qwen35moe") &&
                        j.value("backend_layout", "") == "hexagon-tiled-v1") {
                        qwen_entries = std::move(j["entries"]);
                    }
                    if (!group_layers.empty()) {
                        int min_cnt = INT32_MAX;
                        for (const auto & kv : group_layers) {
                            min_cnt = std::min(min_cnt, static_cast<int>(kv.second.size()));
                        }
                        if (min_cnt != INT32_MAX && min_cnt > 0) {
                            min_quant_group_layers = min_cnt;
                        }
                    }
                }
            } catch (...) {
                // Non-fatal: keep defaults if manifest.json cannot be parsed.
            }
        }
    }
    // 2. Measure actual on-disk layer_NNN.bin sizes (handles Q2_K/Q3_K/Q4_K_M & mixed quant).
    // llama-moe-slot skips trailing nextn_predict_layers (e.g. layer_040.bin on 41-layer
    // Qwen3.5 / Sage MTP bundles) in non-MTP contexts, so exclude that unused MTP file
    // from active layer count and expert RAM accounting.
    int n_files = 0;
    int64_t total_bytes = 0;
    int64_t layer0_bytes = 0;
    int64_t layer40_bytes = 0;
    for (const auto & entry : std::filesystem::directory_iterator(root, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const std::string name = entry.path().filename().string();
        if (name.size() < 10 || name.rfind("layer_", 0) != 0 ||
            name.substr(name.size() - 4) != ".bin") {
            continue;
        }
        const auto sz = static_cast<int64_t>(entry.file_size(ec));
        if (ec || sz <= 0) continue;
        ++n_files;
        total_bytes += sz;
        if (name == "layer_000.bin") {
            layer0_bytes = sz;
        } else if (name == "layer_040.bin") {
            layer40_bytes = sz;
        }
    }
    if (n_files > 0) {
        int active_files = n_files;
        int64_t active_bytes = total_bytes;
        if (n_files == 41 && layer40_bytes > 0 && (arch == "qwen35moe" || arch == "qwen4exp")) {
            active_files = 40;
            active_bytes = std::max<int64_t>(layer0_bytes, total_bytes - layer40_bytes);
        }
        probe.n_active_layers = active_files;
        probe.total_expert_bytes = active_bytes;
        probe.layer0_bytes = layer0_bytes > 0 ? layer0_bytes : (probe.total_expert_bytes / probe.n_active_layers);
    }
    return arch;
}

bool parse_htp_kv_cache_type(const std::string & raw, ggml_type & out) {
    std::string low = raw;
    std::transform(low.begin(), low.end(), low.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (low == "f16" || low == "fp16") {
        out = GGML_TYPE_F16;
        return true;
    }
    if (low == "q8_0" || low == "q8") {
        out = GGML_TYPE_Q8_0;
        return true;
    }
    if (low == "tq4_0" || low == "tq4") {
        out = GGML_TYPE_TQ4_0;
        return true;
    }
    return false;
}

bool probe_gguf_supports_tq4_kv(const std::string & model_path) {
    if (model_path.empty()) {
        return false;
    }
    struct gguf_init_params gparams = {
        /*.no_alloc =*/ true,
        /*.ctx      =*/ nullptr,
    };
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gctx(
        gguf_init_from_file(model_path.c_str(), gparams), &gguf_free);
    if (!gctx) {
        return false;
    }
    const int64_t arch_key = gguf_find_key(gctx.get(), "general.architecture");
    if (arch_key < 0 || gguf_get_kv_type(gctx.get(), arch_key) != GGUF_TYPE_STRING) {
        return false;
    }
    const char * arch_cstr = gguf_get_val_str(gctx.get(), arch_key);
    if (!arch_cstr || arch_cstr[0] == '\0') {
        return false;
    }
    const std::string arch(arch_cstr);

    auto read_u32_scalar = [&](const std::string & key, uint32_t & out) -> bool {
        const int64_t id = gguf_find_key(gctx.get(), key.c_str());
        if (id < 0) return false;
        const enum gguf_type t = gguf_get_kv_type(gctx.get(), id);
        if (t == GGUF_TYPE_UINT32) {
            out = gguf_get_val_u32(gctx.get(), id);
            return true;
        }
        if (t == GGUF_TYPE_INT32) {
            const int32_t v = gguf_get_val_i32(gctx.get(), id);
            if (v > 0) {
                out = static_cast<uint32_t>(v);
                return true;
            }
        }
        return false;
    };

    uint32_t embd = 0;
    uint32_t heads = 0;
    uint32_t fallback_dim = 0;
    if (read_u32_scalar(arch + ".embedding_length", embd) &&
        read_u32_scalar(arch + ".attention.head_count", heads) &&
        heads > 0 && embd % heads == 0) {
        fallback_dim = embd / heads;
    }

    auto dim_valid_128 = [](uint32_t d) -> bool {
        return d >= 128u && (d % 128u) == 0u;
    };

    auto check_dim_key = [&](const std::string & key) -> bool {
        const int64_t id = gguf_find_key(gctx.get(), key.c_str());
        if (id < 0) {
            return dim_valid_128(fallback_dim);
        }
        const enum gguf_type t = gguf_get_kv_type(gctx.get(), id);
        if (t == GGUF_TYPE_UINT32) {
            return dim_valid_128(gguf_get_val_u32(gctx.get(), id));
        }
        if (t == GGUF_TYPE_INT32) {
            const int32_t v = gguf_get_val_i32(gctx.get(), id);
            return v > 0 && dim_valid_128(static_cast<uint32_t>(v));
        }
        if (t == GGUF_TYPE_ARRAY) {
            const enum gguf_type arr_t = gguf_get_arr_type(gctx.get(), id);
            const size_t n = gguf_get_arr_n(gctx.get(), id);
            if (n == 0) return false;
            const void * data = gguf_get_arr_data(gctx.get(), id);
            if (!data) return false;
            bool saw_nonzero = false;
            for (size_t i = 0; i < n; ++i) {
                int64_t v = -1;
                if (arr_t == GGUF_TYPE_UINT32) {
                    v = static_cast<const uint32_t *>(data)[i];
                } else if (arr_t == GGUF_TYPE_INT32) {
                    v = static_cast<const int32_t *>(data)[i];
                } else {
                    return false;
                }
                if (v == 0) continue; // non-attention layer slot
                if (v < 128 || (v % 128) != 0) return false;
                saw_nonzero = true;
            }
            return saw_nonzero;
        }
        return false;
    };

    return check_dim_key(arch + ".attention.key_length") &&
           check_dim_key(arch + ".attention.value_length");
}

bool split_thinking_content(const std::string & raw, std::string & reasoning, std::string & content) {
    const auto think_start = raw.find(kThinkOpen);
    if (think_start == std::string::npos) {
        return false;
    }
    const std::string body = raw.substr(think_start + kThinkOpen.size());
    const auto think_end = body.find(kThinkClose);
    if (think_end == std::string::npos) {
        reasoning = body;
        content.clear();
    } else {
        reasoning = body.substr(0, think_end);
        content = body.substr(think_end + kThinkClose.size());
        const auto first = content.find_first_not_of("\r\n");
        content.erase(0, first == std::string::npos ? content.size() : first);
    }
    return true;
}

#ifdef __ANDROID__
namespace {

// Detect heterogeneous non-prime cores (e.g. cpu0..5 on 6+2 Snapdragon SoCs)
// so MobiInfer's background HTP dispatch/poll & CPU helper threads leave prime
// cores dedicated to foreground UI and co-resident app rendering.
struct NonPrimeCpuTopology {
    bool cpumask[GGML_MAX_N_THREADS] = {false};
    cpu_set_t set;
    int non_prime_count = 0;

    NonPrimeCpuTopology() {
        CPU_ZERO(&set);
        const long conf_cpus = sysconf(_SC_NPROCESSORS_CONF);
        if (conf_cpus < 6 || conf_cpus > 64 || conf_cpus > CPU_SETSIZE || conf_cpus > GGML_MAX_N_THREADS) {
            return;
        }
        long freqs[64] = {0};
        long max_freq = 0;
        int n_cpus = 0;
        for (int c = 0; c < static_cast<int>(conf_cpus); ++c) {
            char path[128];
            std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
            FILE * fp = std::fopen(path, "rb");
            if (!fp) continue;
            long f = 0;
            if (std::fscanf(fp, "%ld", &f) == 1 && f > 0) {
                freqs[c] = f;
                if (f > max_freq) max_freq = f;
                ++n_cpus;
            }
            std::fclose(fp);
        }
        // Require frequencies for every configured CPU so transiently offline
        // prime cores at startup can never be misclassified as homogeneous.
        if (n_cpus == static_cast<int>(conf_cpus) && max_freq > 0) {
            for (int c = 0; c < static_cast<int>(conf_cpus); ++c) {
                if (freqs[c] > 0 && freqs[c] < max_freq) {
                    cpumask[c] = true;
                    CPU_SET(c, &set);
                    ++non_prime_count;
                }
            }
        }
    }
};

const NonPrimeCpuTopology & get_non_prime_topology() {
    static const NonPrimeCpuTopology topo;
    return topo;
}

} // namespace

bool pin_non_prime_enabled() {
    return android_env_flag_default_true("LLAMA_MOE_PIN_NON_PRIME");
}

void apply_non_prime_cpumask(common_cpu_params & cp) {
    if (!pin_non_prime_enabled()) {
        return;
    }
    const auto & topo = get_non_prime_topology();
    if (topo.non_prime_count < 4) {
        return;
    }
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
        return;
    }
    cpu_set_t effective;
    CPU_ZERO(&effective);
    CPU_AND(&effective, &topo.set, &allowed);

    bool merged[GGML_MAX_N_THREADS] = {false};
    int merged_count = 0;
    for (int i = 0; i < GGML_MAX_N_THREADS && i < CPU_SETSIZE; ++i) {
        if (CPU_ISSET(i, &effective) && (!cp.mask_valid || cp.cpumask[i])) {
            merged[i] = true;
            ++merged_count;
        }
    }
    const int min_required = std::max(4, cp.n_threads);
    if (merged_count < min_required) {
        return;
    }
    for (int i = 0; i < GGML_MAX_N_THREADS; ++i) {
        cp.cpumask[i] = merged[i];
    }
    cp.mask_valid = true;
}

void pin_current_thread_non_prime() {
    if (!pin_non_prime_enabled()) {
        return;
    }
    const auto & topo = get_non_prime_topology();
    if (topo.non_prime_count < 4) {
        return;
    }
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
        return;
    }
    cpu_set_t effective;
    CPU_ZERO(&effective);
    CPU_AND(&effective, &topo.set, &allowed);
    const int eff_count = CPU_COUNT(&effective);
    if (eff_count >= 4) {
        const int rc = sched_setaffinity(0, sizeof(effective), &effective);
        LOGi("MoE runtime: inference worker pinned to %d non-prime CPUs (rc=%d)",
             eff_count, rc);
    }
}
#endif

} // namespace mobiinfer
