#include "moe_runtime.h"
#include "moe_runtime_impl.h"
#include "moe_probe.h"
#include "jni_device_probe.h"
#include "local_api_status.h"
#include "local_api_telemetry.h"
#include "moe_kvsnap.h"
#include "moe_pressure_bridge.h"
#include "android_env_guard.h"
#include "android_openmp.h"
#include "android_prop_bridge.h"
#include "src/llama-thread-affinity.h"
#include "moe_memory.h"
#include "moe_qwen3_static.h"
#include "moe_config.h"
#include "logging.h"
#include "server-common.h"
#include "server-context.h"
#include "server-http.h"
#include "speculative.h"
#include "q4-diag.h"
#include "chat.h"
#include "log.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <sys/stat.h>
#include <unistd.h>

#ifdef __ANDROID__
#include <dlfcn.h>
#include <pthread.h>
#endif

// Defined in tools/server/server-context-kvsnap.cpp (moe_server_core).
std::string server_kv_snapshot_experts_identity(const std::string & path);

static std::atomic<int64_t> last_moe_release_ms{0};

using mobiinfer::DraftGgufMeta;
using mobiinfer::env_flag_enabled;
using mobiinfer::probe_experts_bundle;
using mobiinfer::probe_gguf_draft_meta;
using mobiinfer::probe_gguf_resident_dense_bytes;
#ifdef __ANDROID__
using mobiinfer::apply_non_prime_cpumask;
using mobiinfer::pin_current_thread_non_prime;
#endif

/// Map a GGML KV cache tensor type to its planner MoeKvType byte-rate category.
static MoeKvType to_moe_kv_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_TQ3_0: return MoeKvType::TQ3_0;
        case GGML_TYPE_TQ4_0: return MoeKvType::TQ4_0;
        case GGML_TYPE_Q4_0:  return MoeKvType::Q4_0;
        case GGML_TYPE_Q8_0:  return MoeKvType::Q8_0;
        default:              return MoeKvType::F16;
    }
}

static ggml_type from_moe_kv_type(MoeKvType type) {
    switch (type) {
        case MoeKvType::TQ3_0: return GGML_TYPE_TQ3_0;
        case MoeKvType::TQ4_0: return GGML_TYPE_TQ4_0;
        case MoeKvType::Q4_0:  return GGML_TYPE_Q4_0;
        case MoeKvType::Q8_0:  return GGML_TYPE_Q8_0;
        case MoeKvType::F16:
        case MoeKvType::DEFAULT:
        default:               return GGML_TYPE_F16;
    }
}

static bool apply_kv_type_pair_override(const std::string & raw,
                                        std::string &       cfg_k,
                                        std::string &       cfg_v,
                                        bool                only_if_empty = false) {
    MoeKvType pk = MoeKvType::DEFAULT;
    MoeKvType pv = MoeKvType::DEFAULT;
    if (!moe_parse_kv_type_pair(raw, pk, pv)) {
        return false;
    }
    if (!only_if_empty || cfg_k.empty()) cfg_k = moe_kv_type_canonical_name(pk);
    if (!only_if_empty || cfg_v.empty()) cfg_v = moe_kv_type_canonical_name(pv);
    return true;
}

static void log_debug_env_override(const char * prop,
                                   const char * env,
                                   const std::string & value) {
    if (value == "unset") {
        LOGi("debug env override: unset %s (from %s)", env, prop);
    } else {
        LOGi("debug env override: %s=%s (from %s)", env, value.c_str(), prop);
    }
}

// Debug-only env overrides: some dynamic-window/slab/paging paths are env-gated
// and must be set before the model/slot runtime initializes. Defaults stay off;
// `unset` removes an inherited env var. Every change is tracked by `guard` so
// teardown restores the exact pre-load process environment.
static void apply_debug_env_override(mobiinfer::ScopedEnvGuard & guard,
                                     const char * prop,
                                     const char * env) {
    std::string value;
    if (!mobiinfer::android_apply_prop_override(guard, prop, env, &value)) {
        return;
    }
    log_debug_env_override(prop, env, value);
}

static void mobiinfer_pressure_owner_cb(llama_context * ctx, bool all_slots_idle) {
    mobiinfer::pressure_controller().worker_step(ctx, all_slots_idle);
}

static_assert(mobiinfer::kSamplingRandomSeed == LLAMA_DEFAULT_SEED,
              "kSamplingRandomSeed must match LLAMA_DEFAULT_SEED");

static bool apply_planned_window_envs(mobiinfer::ScopedEnvGuard & env_guard,
                                      int & cache_slots, int & prefetch,
                                      const MoeChunkGeometry & chunk,
                                      bool chunk_paging_on,
                                      bool explicit_chunk_slots,
                                      bool explicit_k8_backings,
                                      bool explicit_budget_chunks = false,
                                      int min_cache_slots = 8) {
    const int min_slots = std::max(8, min_cache_slots);
    if (!explicit_budget_chunks) {
        env_guard.unset("LLAMA_MOE_CHUNK_BUDGET_CHUNKS");
    }
    const bool any_chunk_override = explicit_chunk_slots || explicit_k8_backings;
    if (chunk_paging_on && any_chunk_override) {
        // Respect ONLY explicitly supplied overrides and stay within the planned
        // total_w budget (falling back to disabling chunk_paging if both cs and K
        // were explicitly pinned to a layout larger than the vision budget).
        const int cs = explicit_chunk_slots
            ? mobiinfer::android_env_get_int_bounded("LLAMA_MOE_CHUNK_SLOTS", 0, 1, INT32_MAX)
            : 0;
        const int k8 = explicit_k8_backings
            ? mobiinfer::android_env_get_int_bounded("LLAMA_MOE_K8_BACKINGS", 0, 1, INT32_MAX)
            : 0;
        const int budget_w = cache_slots + prefetch;
        if (explicit_chunk_slots && explicit_k8_backings) {
            if (cs >= min_slots && cs <= 64 && k8 >= 2 && k8 <= 8 && cs * k8 <= budget_w) {
                const int adj_w = cs * k8;
                if (adj_w - prefetch < min_slots) prefetch = 0;
                cache_slots = std::max(min_slots, adj_w - prefetch);
            } else {
                env_guard.unset("LLAMA_MOE_CHUNK_PAGING");
                env_guard.unset("LLAMA_MOE_K8_BACKINGS");
                env_guard.unset("LLAMA_MOE_CHUNK_SLOTS");
                chunk_paging_on = false;
            }
        } else if (explicit_chunk_slots && cs >= min_slots && cs <= 64) {
            const int k = budget_w / cs;
            if (k >= 2 && k <= 8 && k * cs - prefetch >= min_slots) {
                cache_slots = k * cs - prefetch;
                env_guard.set_int("LLAMA_MOE_K8_BACKINGS", k);
            } else if (k >= 2 && k <= 8 && k * cs >= min_slots) {
                prefetch = 0;
                cache_slots = k * cs;
                env_guard.set_int("LLAMA_MOE_K8_BACKINGS", k);
            } else {
                env_guard.unset("LLAMA_MOE_CHUNK_PAGING");
                env_guard.unset("LLAMA_MOE_K8_BACKINGS");
                env_guard.unset("LLAMA_MOE_CHUNK_SLOTS");
                chunk_paging_on = false;
            }
        } else if (explicit_k8_backings && k8 >= 2 && k8 <= 8) {
            const int adj_cs = budget_w / k8;
            if (adj_cs >= min_slots && adj_cs <= 64 && k8 * adj_cs - prefetch >= min_slots) {
                cache_slots = k8 * adj_cs - prefetch;
                env_guard.set_int("LLAMA_MOE_CHUNK_SLOTS", adj_cs);
            } else if (adj_cs >= min_slots && adj_cs <= 64 && k8 * adj_cs >= min_slots) {
                prefetch = 0;
                cache_slots = k8 * adj_cs;
                env_guard.set_int("LLAMA_MOE_CHUNK_SLOTS", adj_cs);
            } else {
                env_guard.unset("LLAMA_MOE_CHUNK_PAGING");
                env_guard.unset("LLAMA_MOE_K8_BACKINGS");
                env_guard.unset("LLAMA_MOE_CHUNK_SLOTS");
                chunk_paging_on = false;
            }
        }
    }
    env_guard.set_int("LLAMA_MOE_DECODE_WINDOW", cache_slots);
    env_guard.set_bool("LLAMA_MOE_LOOKAHEAD_PREFETCH", prefetch > 0);
    env_guard.set_int("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH", prefetch);
    if (chunk_paging_on && !any_chunk_override) {
        if (chunk.k > 0 && chunk.chunk_slots > 0) {
            env_guard.set_int("LLAMA_MOE_K8_BACKINGS", chunk.k);
            env_guard.set_int("LLAMA_MOE_CHUNK_SLOTS", chunk.chunk_slots);
        } else {
            env_guard.unset("LLAMA_MOE_CHUNK_PAGING");
            env_guard.unset("LLAMA_MOE_K8_BACKINGS");
            env_guard.unset("LLAMA_MOE_CHUNK_SLOTS");
            return false;
        }
    }
    return chunk_paging_on;
}

MoeRuntime::MoeRuntime(const std::string & model, const std::string & experts, int memory_budget_mb,
                                   int context_size, int image_min_tokens, int image_max_tokens,
                                   bool elastic_resize, DenseRuntimeOptions dense_opts)
    : impl(std::make_unique<Impl>()) {
    auto & p = impl->params;
    const bool is_moe = !experts.empty();
    impl->is_moe = is_moe;
    impl->backend_code = is_moe
        ? std::string("hexagon")
        : mobiinfer::normalize_dense_backend_code(dense_opts.backend_code);
    impl->image_min_tokens = image_min_tokens;
    impl->image_max_tokens = image_max_tokens;
    const auto slash = model.find_last_of('/');
    const auto dir = (slash == std::string::npos) ? std::string(".") : model.substr(0, slash);
    impl->directory = dir;

    const bool hyperos_cap = mobiinfer::is_hyperos_dmabuf_capped();
    const int unload_after_encode_env = mobiinfer::android_env_tribool("MOBI_MMPROJ_UNLOAD_AFTER_ENCODE");
    const bool unload_after_encode = (unload_after_encode_env == 0)
        ? false
        : (hyperos_cap || unload_after_encode_env == 1);
    impl->unload_mmproj_after_encode = unload_after_encode;
    impl->image_max_slice_nums = mobiinfer::resolve_hyperos_image_max_slice_nums(-1, hyperos_cap);

    // Dense Server-First path (#292 PR-C, empty experts_dir): skip all MoE
    // expert-dir/window/slot/chunk/draft setup and configure `server_context`
    // cleanly for the dense GGUF on the active backend (HTP / Vulkan / CPU).
    if (!is_moe) {
        auto & env = impl->env_guard;
        mobiinfer::apply_idle_snapshot_default(env);
        env.unset("LLAMA_MOE_HTP_PACKED_DIR");

        const bool low_vmem = (impl->backend_code == "hexagon") && mobiinfer::low_vmem_required();
        impl->dspark = false;
        impl->elastic_active = false;
        impl->chunk_paging_active = false;
        impl->kv_paged_active = false;
        impl->kv_streaming_upfront = false;
        impl->memory_budget_mb = memory_budget_mb;
        impl->cache_slots = 0;
        impl->prefetch = 0;

        bool vision_use_gpu = (impl->backend_code == "hexagon")
            ? mobiinfer::resolve_default_vision_htp(low_vmem, hyperos_cap)
            : (impl->backend_code == "vulkan");
        impl->vision_htp.store(vision_use_gpu, std::memory_order_release);

        int cfg_ctx_size = 0;
        int cfg_batch = 0;
        int cfg_ubatch = -1;
        int cfg_ctx_checkpoints = 1;
        int cfg_cache_ram_mib = 0;
        bool config_had_cache_ram_mib = false;
        std::string cfg_cache_type_k;
        std::string cfg_cache_type_v;

        nlohmann::json config;
        std::string runtime_json_err;
        if (mobiinfer::load_runtime_json_file(dir, config, &runtime_json_err)) {
            impl->runtime_sampling_override = mobiinfer::parse_runtime_sampling_override(config);
            impl->label = config.value("label", std::string());
            impl->benchmark_max_tokens = config.value("max_tokens", 0);
            impl->benchmark_eager_mmproj = config.value("eager_mmproj", impl->benchmark_eager_mmproj);
            vision_use_gpu = config.value("vision_htp", vision_use_gpu);
            impl->vision_htp.store(vision_use_gpu, std::memory_order_release);
            if (config.contains("image_max_slice_nums") && config["image_max_slice_nums"].is_number_integer()) {
                impl->image_max_slice_nums = mobiinfer::resolve_hyperos_image_max_slice_nums(
                    config["image_max_slice_nums"].get<int>(), hyperos_cap);
            }
            cfg_ctx_size = config.value("ctx_size", cfg_ctx_size);
            cfg_batch = config.value("batch", cfg_batch);
            if (config.contains("ubatch")) {
                cfg_ubatch = config.value("ubatch", -1);
            }
            cfg_cache_type_k = config.value("cache_type_k", cfg_cache_type_k);
            cfg_cache_type_v = config.value("cache_type_v", cfg_cache_type_v);
            cfg_ctx_checkpoints = config.value("ctx_checkpoints", cfg_ctx_checkpoints);
            mobiinfer::parse_json_bool_or_int(config, "kvsnap", impl->kvsnap_enabled);
            if (config.contains("cache_ram_mib") && config["cache_ram_mib"].is_number_integer()) {
                config_had_cache_ram_mib = true;
                cfg_cache_ram_mib = std::max(0, config["cache_ram_mib"].get<int>());
            }
            if (config.contains("benchmark_prompt_files") && config["benchmark_prompt_files"].is_array()) {
                for (const auto & item : config["benchmark_prompt_files"]) {
                    if (item.is_string() && !item.get<std::string>().empty()) {
                        impl->benchmark_prompt_files.push_back(item.get<std::string>());
                    }
                }
            } else if (config.contains("benchmark_prompt_file") && config["benchmark_prompt_file"].is_string()) {
                const auto pf = config["benchmark_prompt_file"].get<std::string>();
                if (!pf.empty()) impl->benchmark_prompt_files.push_back(pf);
            }
        } else if (!runtime_json_err.empty()) {
            LOGw("Dense server runtime: ignoring invalid runtime.json (%s)", runtime_json_err.c_str());
        }

        const auto common_props = mobiinfer::read_android_runtime_common_props();
        int prop_cache_ram_mib = common_props.cache_ram_mib;
        if (common_props.ubatch > 0) {
            cfg_ubatch = common_props.ubatch;
        }
        if (!common_props.kv_type.empty()) {
            if (!apply_kv_type_pair_override(common_props.kv_type, cfg_cache_type_k, cfg_cache_type_v)) {
                LOGw("Dense server runtime: ignoring unsupported kv_type override='%s'",
                     common_props.kv_type.c_str());
            }
        }
        if (cfg_cache_type_k.empty() || cfg_cache_type_v.empty()) {
            const std::string app_kv = mobiinfer::read_app_kv_cache_pref(
                mobiinfer::pressure_controller().get_cache_dir());
            if (!app_kv.empty()) {
                if (!apply_kv_type_pair_override(app_kv, cfg_cache_type_k, cfg_cache_type_v, /*only_if_empty=*/true)) {
                    LOGw("Dense server runtime: ignoring unsupported app kv_cache_type pref='%s'",
                         app_kv.c_str());
                }
            }
        }
        if (common_props.has_kvsnap) {
            impl->kvsnap_enabled = common_props.kvsnap;
        }

        struct stat st{};
        if (stat(model.c_str(), &st) == 0 && st.st_size > 0) {
            impl->model_file_size = static_cast<uint64_t>(st.st_size);
            impl->model_file_mtime_ns =
                static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL +
                static_cast<int64_t>(st.st_mtim.tv_nsec);
        }

        const int resolved_ctx = cfg_ctx_size > 0
            ? cfg_ctx_size
            : (context_size > 0 ? context_size : kDefaultContextSize);
        const bool is_vulkan = (mobiinfer::normalize_dense_backend_code(impl->backend_code) == "vulkan");
        const MoeKvType dense_default_kv = (resolved_ctx > 32768 && !dense_opts.tight_vmem)
            ? MoeKvType::Q8_0
            : MoeKvType::F16;
        const MoeKvTypeResolution dense_kv = moe_resolve_kv_types(
            cfg_cache_type_k, cfg_cache_type_v, dense_default_kv,
            resolved_ctx, dense_opts.tight_vmem, is_vulkan,
            /*allow_ultralong_f16_upgrade=*/true,
            [&]() { return mobiinfer::probe_gguf_supports_tq4_kv(model); });
        if (dense_kv.invalid_k) {
            LOGw("Dense server runtime: unsupported cache_type_k='%s'; using %s",
                 cfg_cache_type_k.c_str(), moe_kv_type_canonical_name(dense_kv.type_k));
        }
        if (dense_kv.invalid_v) {
            LOGw("Dense server runtime: unsupported cache_type_v='%s'; using %s",
                 cfg_cache_type_v.c_str(), moe_kv_type_canonical_name(dense_kv.type_v));
        }
        if (dense_kv.tq_fallback) {
            LOGw("Dense server runtime: TurboQuant KV cache unsupported (%s); falling back to %s/%s",
                 is_vulkan ? "Vulkan backend" : "unaligned or unavailable GGUF attention/indexer dimensions",
                 moe_kv_type_canonical_name(dense_kv.type_k),
                 moe_kv_type_canonical_name(dense_kv.type_v));
        }
        if (dense_kv.ultralong_upgraded_f16) {
            LOGw("Dense server runtime: upgrading F16 KV cache to Q8_0 for ultra-long context (%d)",
                 resolved_ctx);
        }
        const ggml_type resolved_kv_k = from_moe_kv_type(dense_kv.type_k);
        const ggml_type resolved_kv_v = from_moe_kv_type(dense_kv.type_v);
        const int default_batch = dense_opts.tight_vmem ? 256 : 2048;
        const int resolved_batch = cfg_batch > 0 ? cfg_batch : default_batch;
        const int resolved_ubatch = cfg_ubatch > 0
            ? std::min(cfg_ubatch, resolved_batch)
            : std::min(resolved_batch, 512);

        p.model.path = model;
        p.moe_experts.clear();
        p.moe_slot_bank = 0;
        p.n_ctx = resolved_ctx;
        p.cache_type_k = resolved_kv_k;
        p.cache_type_v = resolved_kv_v;
        p.kv_paged = false;
        p.kv_paged_explicit = true;
        p.n_batch = resolved_batch;
        p.n_ubatch = resolved_ubatch;
        p.n_ctx_checkpoints = std::max(0, cfg_ctx_checkpoints);
        p.cache_ram_mib = mobiinfer::resolve_android_cache_ram_mib(
            config_had_cache_ram_mib, cfg_cache_ram_mib, prop_cache_ram_mib);
        p.n_parallel = 1;
        p.use_mmap = true;
        p.fit_params = false;
        p.warmup = false;
        p.ctx_shift = false;

        auto select_cpu_dense = [&]() {
            impl->backend_code = "cpu";
            p.n_gpu_layers = 0;
            p.devices = {nullptr};
            if (dense_opts.pure_mmap) {
                p.load_mode = LLAMA_LOAD_MODE_MMAP;
                p.no_extra_bufts = true;
                p.no_host = true;
            }
            impl->vision_htp.store(false, std::memory_order_release);
            p.mmproj_use_gpu = false;
            env.unset("MTMD_BACKEND_DEVICE");
        };

        if (impl->backend_code == "hexagon") {
            ggml_backend_dev_t htp0 = ggml_backend_dev_by_name("HTP0");
            if (htp0) {
                p.devices = {htp0, nullptr};
                p.n_gpu_layers = dense_opts.n_gpu_layers;
                p.no_host = dense_opts.no_host;
                p.mmproj_use_gpu = vision_use_gpu;
                if (vision_use_gpu) {
                    env.set("MTMD_BACKEND_DEVICE", "HTP0");
                } else {
                    env.unset("MTMD_BACKEND_DEVICE");
                }
            } else {
                LOGw("Dense server runtime: HTP0 unavailable; falling back to CPU");
                select_cpu_dense();
            }
        } else if (impl->backend_code == "vulkan") {
            ggml_backend_dev_t vk0 = mobiinfer::find_vulkan_gpu_device();
            if (vk0) {
                p.devices = {vk0, nullptr};
                p.n_gpu_layers = dense_opts.n_gpu_layers;
                p.mmproj_use_gpu = vision_use_gpu;
                if (vision_use_gpu) {
                    const char * vk_name = ggml_backend_dev_name(vk0);
                    if (vk_name && vk_name[0] != '\0') {
                        env.set("MTMD_BACKEND_DEVICE", vk_name);
                    } else {
                        env.unset("MTMD_BACKEND_DEVICE");
                    }
                } else {
                    env.unset("MTMD_BACKEND_DEVICE");
                }
            } else {
                LOGw("Dense server runtime: Vulkan GPU unavailable; falling back to CPU");
                select_cpu_dense();
            }
        } else {
            select_cpu_dense();
        }

        const auto cpu_pol = mobiinfer::android_resolve_dense_cpu_thread_policy(
            impl->backend_code,
            mobiinfer::read_android_cpu_poll_prop());
        p.cpuparams.n_threads = p.cpuparams_batch.n_threads = cpu_pol.n_threads;
        p.cpuparams.poll = p.cpuparams_batch.poll = cpu_pol.poll;
#ifdef __ANDROID__
        if (cpu_pol.pin_non_prime) {
            apply_non_prime_cpumask(p.cpuparams);
            apply_non_prime_cpumask(p.cpuparams_batch);
        }
#endif
        const int eff_max_tokens = impl->image_max_tokens > 0 ? impl->image_max_tokens : 64;
        const int eff_min_tokens = impl->image_min_tokens > 0
            ? std::min(impl->image_min_tokens, eff_max_tokens)
            : -1;
        if (eff_min_tokens > 0) p.image_min_tokens = eff_min_tokens;
        p.image_max_tokens = eff_max_tokens;
        p.enable_reasoning = impl->thinking.load(std::memory_order_acquire) ? -1 : 0;
        impl->apply_server_baseline_sampling(p.sampling);
        p.sampling.no_perf = false;
        p.image_max_slice_nums = impl->image_max_slice_nums;
        env.set("MB_MEDIA_EMBD_BATCH", "1");
        if (unload_after_encode) {
            env.set_if_unset("MOBI_MMPROJ_UNLOAD_AFTER_ENCODE", "1");
        }

        LOGi("Dense server runtime: backend=%s ngl=%d ctx=%d batch=%d ubatch=%d kv=%s/%s vision_gpu=%d hyperos_cap=%d slice_cap=%d unload_after_encode=%d",
             impl->backend_code.c_str(), p.n_gpu_layers, p.n_ctx, p.n_batch, p.n_ubatch,
             ggml_type_name(p.cache_type_k), ggml_type_name(p.cache_type_v),
             p.mmproj_use_gpu ? 1 : 0, hyperos_cap ? 1 : 0,
             impl->image_max_slice_nums, unload_after_encode ? 1 : 0);
        return;
    }

    // Hexagon v73 and older (8 Gen 2 / 8 Gen 1) map the DSP session through a
    // 32-bit window; the normal layout does not fit. Pick the low-VMEM and
    // HyperOS DMA-BUF-cap defaults first, then let runtime.json override them.
    const bool low_vmem = mobiinfer::low_vmem_required();
    impl->vision_htp.store(
        mobiinfer::resolve_default_vision_htp(low_vmem, hyperos_cap),
        std::memory_order_release);
    if (low_vmem) {
        impl->dspark = false;
    }

    const std::string model_filename = std::filesystem::path(model).filename().string();
    const bool qwen4  = model_filename == "qwen4-les-hexagon.gguf";
    const bool qwen35 = model_filename == "qwen35-les-hexagon.gguf";
    const bool sage   = model_filename == "sage-a1.5-les-hexagon.gguf";

    // Read device physical RAM and main GGUF size.
    const long phys_pages = sysconf(_SC_PHYS_PAGES);
    const long page_size  = sysconf(_SC_PAGE_SIZE);
    const int64_t phys_bytes = (phys_pages > 0 && page_size > 0)
        ? (int64_t) phys_pages * (int64_t) page_size : 0;

    int io_threads = 8;
    int benchmark_cache_slots = -1;
    int cfg_draft_n_max = -1;
    float cfg_draft_p_min = -1.0f;
    bool has_cfg_spec_ddtree = false;
    bool cfg_spec_ddtree = false;
    bool has_cfg_spec_io_adaptive = false;
    bool cfg_spec_io_adaptive = true;
    int  cfg_spec_io_adaptive_min = -1;
    int cfg_spec_ddtree_rows = -1;
    float cfg_spec_ddtree_temp = -1.0f;
    int cfg_spec_ddtree_top_k = -1;
    int cfg_batch = 0;
    bool config_had_batch = false;
    int cfg_ubatch = -1;
    int cfg_bank = -1;
    int cfg_ctx_size = 0;
    std::string cfg_cache_type_k;
    std::string cfg_cache_type_v;
    std::string cfg_draft_cache_type_k;
    std::string cfg_draft_cache_type_v;
    mobiinfer::RuntimeKvPagedConfig cfg_kv_paged_opt{};
    int cfg_lookahead_horizon = 2;
    int cfg_hc_fused = 1;
    int cfg_hc_group_norm = 2;
    bool config_had_prefill_warm_rows = false;
    bool config_had_prefill_warm_rank_first = false;
    int cfg_prefill_warm_rows = (qwen4 && !low_vmem) ? 1024 : 0;
    int cfg_prefill_warm_rank_first = (qwen4 && !low_vmem) ? 1 : 0;
    int cfg_prefill_warm_threads = -1;
    int cfg_prefill_warm_pace_us = 0;
    int cfg_merge_reads = -1;
    int cfg_merge_max_experts = 0;
    int cfg_mm_dense_hvx_max_rows = -1;
    int cfg_moe_hvx_first_max_nrows = -1;
    bool config_had_prefill_banks = false;
    int cfg_prefill_banks = -1;
    bool config_had_prefill_prefetch = false;
    bool config_had_prefill_prefetch_topk = false;
    bool config_had_prefill_prefetch_all_rows = false;
    int cfg_prefill_prefetch = (qwen4 && !low_vmem) ? 1 : 0;
    int cfg_prefill_prefetch_topk = 0;
    int cfg_prefill_prefetch_all_rows = mobiinfer::default_prefill_prefetch_all_rows;
    int cfg_prefill_dec_ram_hit = 1;
    int cfg_prefill_split = 0;
    int cfg_moe_hmx_pipeline = 1;
    int cfg_dflash_sel_cpu = qwen4 ? 1 : 0;
    int cfg_ctx_checkpoints = 1;
    bool config_had_ctx_checkpoints = false;
    int cfg_cache_ram_mib = 0;
    bool config_had_cache_ram_mib = false;
    int prop_cache_ram_mib = -1;
    mobiinfer::LayerWindows layer_windows;
    std::string cfg_prewarm;
    bool cfg_prewarm_fill_empty = true;
    bool has_cfg_prewarm_fill_empty = false;
    std::string cfg_hot_cache_path;
    bool has_cfg_hot_cache_path = false;
    bool phase_reuse = true;
    bool config_had_phase_reuse = false;
    int cfg_prefetch = -1;
    bool config_had_prefetch = false;
    std::string draft_path_cfg;
    std::string spec_override_cfg;

    // All runtime-scoped env vars are written through `env` (ScopedEnvGuard) so
    // teardown or constructor exceptions automatically restore every touched var.
    auto & env = impl->env_guard;
    mobiinfer::apply_idle_snapshot_default(env);
    env.set("LLAMA_MOE_HTP_PACKED_DIR", experts);
    env.set("LLAMA_MOE_IO_POOL", "1");
    bool dynamic_window = elastic_resize;
    if (elastic_resize) {
        env.set("LLAMA_MOE_OWNERSHIP_GROUP", "1");
        env.set("LLAMA_MOE_CHUNK_PAGING", "1");
    }
    bool has_cfg_dynamic_window = false;
    bool cfg_baseless_pool = false;
    bool has_cfg_baseless_pool = false;
    bool cfg_baseless_direct = false;
    bool has_cfg_baseless_direct = false;
    bool cfg_chunk_paging = false;
    bool has_cfg_chunk_paging = false;
    bool cfg_progressive_boot = false;
    bool has_cfg_progressive_boot = false;
    int  cfg_boot_window = -1;
    int  cfg_boot_step_chunks = -1;
    bool cfg_shared_pf_dec_pool = false;
    bool has_cfg_shared_pf_dec_pool = false;

    // Optional local benchmark overrides. Normal use defaults to HTP + DSpark/DFlash
    // with deferred mmproj (loads only when an image is attached).
    nlohmann::json config;
    std::string runtime_json_err;
    const bool has_runtime_config = mobiinfer::load_runtime_json_file(dir, config, &runtime_json_err);
    if (!runtime_json_err.empty()) {
        LOGw("MoE runtime: ignoring invalid runtime.json (%s)", runtime_json_err.c_str());
    }
    if (has_runtime_config) {
        impl->runtime_sampling_override = mobiinfer::parse_runtime_sampling_override(config);
        impl->vision_htp.store(
            config.value("vision_htp", impl->vision_htp.load(std::memory_order_acquire)),
            std::memory_order_release);
        if (config.contains("image_max_slice_nums") && config["image_max_slice_nums"].is_number_integer()) {
            impl->image_max_slice_nums = mobiinfer::resolve_hyperos_image_max_slice_nums(
                config["image_max_slice_nums"].get<int>(), hyperos_cap);
        }
        impl->dspark = config.value("dspark", impl->dspark);
        impl->label = config.value("label", std::string());
        impl->benchmark_max_tokens = config.value("max_tokens", 0);
        impl->benchmark_eager_mmproj = config.value("eager_mmproj", impl->benchmark_eager_mmproj);
        draft_path_cfg = config.value("draft", std::string());
        spec_override_cfg = config.value("speculative_type", std::string());
        cfg_draft_n_max = config.value("draft_n_max", cfg_draft_n_max);
        if (config.contains("draft_p_min")) {
            cfg_draft_p_min = config.value("draft_p_min", -1.0f);
        }
        has_cfg_spec_io_adaptive = mobiinfer::parse_json_bool_or_int(
                config, "spec_io_adaptive", cfg_spec_io_adaptive);
        if (config.contains("spec_io_adaptive_min") && config["spec_io_adaptive_min"].is_number_integer()) {
            const int64_t v = config["spec_io_adaptive_min"].get<int64_t>();
            if (v >= 0 && v <= 16) {
                cfg_spec_io_adaptive_min = static_cast<int>(v);
            }
        }
        has_cfg_spec_ddtree = mobiinfer::parse_json_bool_or_int(
                config, "spec_ddtree", cfg_spec_ddtree);
        if (config.contains("spec_ddtree_rows") && config["spec_ddtree_rows"].is_number_integer()) {
            const int64_t v = config["spec_ddtree_rows"].get<int64_t>();
            if (v >= 2 && v <= 8) {
                cfg_spec_ddtree_rows = static_cast<int>(v);
            }
        }
        if (config.contains("spec_ddtree_temp") && config["spec_ddtree_temp"].is_number()) {
            const float v = config["spec_ddtree_temp"].get<float>();
            if (std::isfinite(v) && v > 1e-4f) {
                cfg_spec_ddtree_temp = v;
            }
        }
        if (config.contains("spec_ddtree_top_k") && config["spec_ddtree_top_k"].is_number_integer()) {
            const int64_t v = config["spec_ddtree_top_k"].get<int64_t>();
            if (v >= 1 && v <= 16) {
                cfg_spec_ddtree_top_k = static_cast<int>(v);
            }
        }
        if (config.contains("batch")) {
            config_had_batch = true;
            cfg_batch = config.value("batch", 0);
        }
        cfg_ctx_size = config.value("ctx_size", cfg_ctx_size);
        cfg_cache_type_k = config.value("cache_type_k", cfg_cache_type_k);
        cfg_cache_type_v = config.value("cache_type_v", cfg_cache_type_v);
        cfg_draft_cache_type_k = config.value("draft_cache_type_k", cfg_draft_cache_type_k);
        cfg_draft_cache_type_v = config.value("draft_cache_type_v", cfg_draft_cache_type_v);
        cfg_kv_paged_opt = mobiinfer::parse_runtime_kv_paged_json(config);
        cfg_lookahead_horizon = config.value("lookahead_horizon", cfg_lookahead_horizon);
        cfg_hc_fused = config.value("hc_fused", cfg_hc_fused);
        cfg_hc_group_norm = config.value("hc_group_norm", cfg_hc_group_norm);
        if (config.contains("prefill_warm_rows")) {
            config_had_prefill_warm_rows = true;
            cfg_prefill_warm_rows = config.value("prefill_warm_rows", cfg_prefill_warm_rows);
        }
        if (config.contains("prefill_warm_rank_first")) {
            config_had_prefill_warm_rank_first = true;
            cfg_prefill_warm_rank_first = config.value("prefill_warm_rank_first", cfg_prefill_warm_rank_first);
        }
        cfg_prefill_warm_threads = config.value("prefill_warm_threads", cfg_prefill_warm_threads);
        cfg_prefill_warm_pace_us = config.value("prefill_warm_pace_us", cfg_prefill_warm_pace_us);
        if (config.contains("merge_reads")) {
            cfg_merge_reads = config.value("merge_reads", cfg_merge_reads);
        }
        if (config.contains("merge_max_experts")) {
            cfg_merge_max_experts = config.value("merge_max_experts", cfg_merge_max_experts);
        }
        cfg_mm_dense_hvx_max_rows = config.value("mm_dense_hvx_max_rows", cfg_mm_dense_hvx_max_rows);
        cfg_moe_hvx_first_max_nrows = config.value("moe_hvx_first_max_nrows", cfg_moe_hvx_first_max_nrows);
        if (config.contains("prefill_banks")) {
            config_had_prefill_banks = true;
            cfg_prefill_banks = config.value("prefill_banks", 1);
        }
        if (config.contains("prefill_prefetch")) {
            config_had_prefill_prefetch = true;
            cfg_prefill_prefetch = config.value("prefill_prefetch", cfg_prefill_prefetch);
        }
        if (config.contains("prefill_prefetch_topk")) {
            config_had_prefill_prefetch_topk = true;
            cfg_prefill_prefetch_topk = config.value("prefill_prefetch_topk", cfg_prefill_prefetch_topk);
        }
        if (config.contains("prefill_prefetch_all_rows")) {
            config_had_prefill_prefetch_all_rows = true;
            cfg_prefill_prefetch_all_rows = mobiinfer::prefill_prefetch_all_rows(config);
        }
        cfg_prefill_dec_ram_hit = config.value("prefill_dec_ram_hit", cfg_prefill_dec_ram_hit);
        cfg_prefill_split = config.value("prefill_split", cfg_prefill_split);
        cfg_moe_hmx_pipeline = config.value("moe_hmx_pipeline", cfg_moe_hmx_pipeline);
        cfg_dflash_sel_cpu = config.value("dflash_sel_cpu", cfg_dflash_sel_cpu);
        mobiinfer::parse_json_bool_or_int(config, "kvsnap", impl->kvsnap_enabled);
        if (config.contains("kvsnap_max_entries") && config["kvsnap_max_entries"].is_number_integer()) {
            const int v = config["kvsnap_max_entries"].get<int>();
            if (v >= 1 && v <= 32) impl->kvsnap_max_entries = static_cast<size_t>(v);
        }
        if (config.contains("kvsnap_max_mb") && config["kvsnap_max_mb"].is_number_integer()) {
            const int v = config["kvsnap_max_mb"].get<int>();
            if (v >= 1 && v <= 1024) impl->kvsnap_max_bytes = static_cast<uint64_t>(v) * 1024ULL * 1024ULL;
        }
        if (config.contains("ctx_checkpoints")) {
            config_had_ctx_checkpoints = true;
            cfg_ctx_checkpoints = config.value("ctx_checkpoints", cfg_ctx_checkpoints);
        }
        if (config.contains("cache_ram_mib") && config["cache_ram_mib"].is_number_integer()) {
            config_had_cache_ram_mib = true;
            cfg_cache_ram_mib = std::max(0, config["cache_ram_mib"].get<int>());
        }
        if (config.contains("benchmark_prompt_files") && config["benchmark_prompt_files"].is_array()) {
            for (const auto & item : config["benchmark_prompt_files"]) {
                if (item.is_string() && !item.get<std::string>().empty()) {
                    impl->benchmark_prompt_files.push_back(item.get<std::string>());
                }
            }
        } else if (config.contains("benchmark_prompt_file") && config["benchmark_prompt_file"].is_string()) {
            const auto pf = config["benchmark_prompt_file"].get<std::string>();
            if (!pf.empty()) impl->benchmark_prompt_files.push_back(pf);
        }
        impl->ready   = config.value("ready", 1);
        impl->refresh = config.value("refresh", 1);
        if (impl->ready != 0 && impl->ready != 1) {
            throw std::invalid_argument("runtime.json ready must be 0 or 1");
        }
        if (impl->refresh != 0 && impl->refresh != 1) {
            throw std::invalid_argument("runtime.json refresh must be 0 or 1");
        }
        if (impl->refresh && !impl->ready) {
            throw std::invalid_argument("runtime.json refresh=1 requires ready=1");
        }
        layer_windows = mobiinfer::LayerWindows::from_config(config);
        cfg_prewarm = config.value("prewarm", std::string());
        has_cfg_prewarm_fill_empty = mobiinfer::parse_json_bool_or_int(
                config, "prewarm_fill_empty", cfg_prewarm_fill_empty);
        if (config.contains("hot_cache_path") && config["hot_cache_path"].is_string()) {
            has_cfg_hot_cache_path = true;
            cfg_hot_cache_path = config["hot_cache_path"].get<std::string>();
        }
        if (config.contains("phase_reuse")) {
            config_had_phase_reuse = true;
            phase_reuse = config.value("phase_reuse", true);
        }
        if (config.contains("dynamic_window")) {
            has_cfg_dynamic_window = true;
            dynamic_window = config.value("dynamic_window", false);
        }
        if (config.contains("baseless_pool")) {
            has_cfg_baseless_pool = true;
            cfg_baseless_pool = config.value("baseless_pool", false);
        }
        if (config.contains("baseless_direct")) {
            has_cfg_baseless_direct = true;
            cfg_baseless_direct = config.value("baseless_direct", false);
        }
        if (config.contains("chunk_paging")) {
            has_cfg_chunk_paging = true;
            cfg_chunk_paging = config.value("chunk_paging", false);
        }
        has_cfg_progressive_boot = mobiinfer::parse_json_bool_or_int(
                config, "progressive_boot", cfg_progressive_boot);
        if (config.contains("boot_window") && config["boot_window"].is_number_integer()) {
            cfg_boot_window = config["boot_window"].get<int>();
        }
        if (config.contains("boot_step_chunks") && config["boot_step_chunks"].is_number_integer()) {
            cfg_boot_step_chunks = config["boot_step_chunks"].get<int>();
        }
        if (config.contains("shared_pf_dec_pool")) {
            has_cfg_shared_pf_dec_pool = true;
            cfg_shared_pf_dec_pool = config.value("shared_pf_dec_pool", false);
        }
        if (config.contains("prefetch")) {
            config_had_prefetch = true;
            cfg_prefetch = config.value("prefetch", 0);
        }
        io_threads = config.value("io_threads", io_threads);
        benchmark_cache_slots = config.value("cache_slots", -1);
        if (config.contains("ubatch")) {
            cfg_ubatch = config.value("ubatch", -1);
        }
        if (config.contains("bank") || config.contains("moe_slot_bank")) {
            cfg_bank = config.value("bank", config.value("moe_slot_bank", -1));
        }
        if (cfg_bank != -1 && (cfg_bank < 8 || cfg_bank > 256)) {
            throw std::invalid_argument("Benchmark bank must be 8..256");
        }
        if (benchmark_cache_slots != -1 && (benchmark_cache_slots < 8 || benchmark_cache_slots > 256)) {
            throw std::invalid_argument("Benchmark cache_slots must be 8..256");
        }
        if (cfg_lookahead_horizon < 0 || cfg_lookahead_horizon > 4) {
            throw std::invalid_argument("Benchmark lookahead_horizon must be 0..4");
        }
        if ((config_had_prefetch && (cfg_prefetch < 0 || cfg_prefetch > 16)) ||
            io_threads < 1 || io_threads > 32) {
            throw std::invalid_argument("Benchmark prefetch must be 0..16 and io_threads 1..32");
        }
    }

    // Apply Android debug overrides for draft_n_max, draft_p_min, cache_slots, and elastic toggles.
    const auto moe_props = mobiinfer::read_android_moe_runtime_props();
    {
        if (moe_props.draft_n_max > 0) {
            cfg_draft_n_max = moe_props.draft_n_max;
            LOGi("debug override: draft_n_max=%d", cfg_draft_n_max);
        }
        if (moe_props.draft_p_min >= 0.0f) {
            cfg_draft_p_min = moe_props.draft_p_min;
            LOGi("debug override: draft_p_min=%.3f", cfg_draft_p_min);
        }
        if (moe_props.cache_slots > 0) {
            benchmark_cache_slots = moe_props.cache_slots;
            LOGi("debug override: cache_slots=%d", benchmark_cache_slots);
        }
        if (moe_props.common.ubatch > 0) {
            cfg_ubatch = moe_props.common.ubatch;
            LOGi("debug override: ubatch=%d", cfg_ubatch);
        }
        if (!moe_props.common.kv_type.empty()) {
            if (apply_kv_type_pair_override(moe_props.common.kv_type, cfg_cache_type_k, cfg_cache_type_v)) {
                LOGi("debug override: kv_type=%s (%s/%s)",
                     moe_props.common.kv_type.c_str(), cfg_cache_type_k.c_str(), cfg_cache_type_v.c_str());
            } else {
                LOGw("debug override: ignoring unsupported kv_type='%s'", moe_props.common.kv_type.c_str());
            }
        }
        if (!moe_props.draft_kv_type.empty()) {
            if (apply_kv_type_pair_override(moe_props.draft_kv_type, cfg_draft_cache_type_k, cfg_draft_cache_type_v)) {
                LOGi("debug override: draft_kv_type=%s (%s/%s)",
                     moe_props.draft_kv_type.c_str(), cfg_draft_cache_type_k.c_str(), cfg_draft_cache_type_v.c_str());
            } else {
                LOGw("debug override: ignoring unsupported draft_kv_type='%s'", moe_props.draft_kv_type.c_str());
            }
        }
        if (moe_props.common.has_kvsnap) {
            impl->kvsnap_enabled = moe_props.common.kvsnap;
            LOGi("debug override: kvsnap=%d", impl->kvsnap_enabled ? 1 : 0);
        }
        if (moe_props.kvsnap_max_entries > 0) {
            impl->kvsnap_max_entries = moe_props.kvsnap_max_entries;
            LOGi("debug override: kvsnap_max_entries=%zu", impl->kvsnap_max_entries);
        }
        if (moe_props.kvsnap_max_mb > 0) {
            impl->kvsnap_max_bytes = static_cast<uint64_t>(moe_props.kvsnap_max_mb) * 1024ULL * 1024ULL;
            LOGi("debug override: kvsnap_max_mb=%d", moe_props.kvsnap_max_mb);
        }
        if (!moe_props.kvsnap_dir.empty()) {
            impl->kvsnap_dir_override = moe_props.kvsnap_dir;
            LOGi("debug override: kvsnap_dir=%s", moe_props.kvsnap_dir.c_str());
        }
        if (moe_props.common.cache_ram_mib >= 0) {
            prop_cache_ram_mib = moe_props.common.cache_ram_mib;
            LOGi("debug override: cache_ram_mib=%d", prop_cache_ram_mib);
        }
    }

    // Apply runtime.json elastic settings first (honoring explicit false), then
    // let Android debug properties override for debug runs.
    if (has_cfg_baseless_pool) {
        if (cfg_baseless_pool) env.set("LLAMA_MOE_BASELESS_POOL", "1");
        else env.unset("LLAMA_MOE_BASELESS_POOL");
    }
    if (has_cfg_baseless_direct) {
        if (cfg_baseless_direct) env.set("LLAMA_MOE_BASELESS_DIRECT", "1");
        else env.unset("LLAMA_MOE_BASELESS_DIRECT");
    }
    if (has_cfg_chunk_paging) {
        if (cfg_chunk_paging) env.set("LLAMA_MOE_CHUNK_PAGING", "1");
        else env.unset("LLAMA_MOE_CHUNK_PAGING");
    }
    const bool inherited_shared_pf_env = mobiinfer::android_env_is_set("LLAMA_MOE_SHARED_PF_DEC_POOL");
    if (has_cfg_shared_pf_dec_pool) {
        if (cfg_shared_pf_dec_pool) env.set("LLAMA_MOE_SHARED_PF_DEC_POOL", "1");
        else env.set("LLAMA_MOE_SHARED_PF_DEC_POOL", "0");
    }
    if (moe_props.has_dynamic_window) {
        dynamic_window = moe_props.dynamic_window;
    }
    (void) has_cfg_dynamic_window;
    if (!dynamic_window) {
        env.unset("LLAMA_MOE_SLAB_EXPERIMENT");
        env.unset("LLAMA_MOE_CHUNK_PAGING");
        env.unset("LLAMA_MOE_OWNERSHIP_GROUP");
        env.unset("LLAMA_MOE_SHARED_PF_DEC_POOL");
    }
    bool explicit_shared_pf_prop = false;
    bool explicit_chunk_paging_prop = false;
    mobiinfer::android_apply_prop_overrides(
        env, mobiinfer::kMoePreSlabPropOverrides,
        [&](const char * prop, const char * env_name, const std::string & val) {
            if (std::strcmp(prop, mobiinfer::prop_keys::kSharedPfDecPool) == 0) {
                explicit_shared_pf_prop = true;
            } else if (std::strcmp(prop, mobiinfer::prop_keys::kChunkPaging) == 0) {
                explicit_chunk_paging_prop = true;
            }
            log_debug_env_override(prop, env_name, val);
        });
    if (env_flag_enabled("LLAMA_MOE_SLAB_EXPERIMENT") && !has_cfg_chunk_paging && !explicit_chunk_paging_prop) {
        env.unset("LLAMA_MOE_CHUNK_PAGING");
    }
    mobiinfer::android_apply_prop_overrides(
        env, mobiinfer::kMoeChunkPropOverrides, log_debug_env_override);
    if (has_cfg_spec_io_adaptive) {
        env.set("LLAMA_SPEC_IO_ADAPTIVE", cfg_spec_io_adaptive ? "1" : "0");
    }
    if (cfg_spec_io_adaptive_min >= 0) {
        env.set("LLAMA_SPEC_IO_ADAPTIVE_MIN", std::to_string(cfg_spec_io_adaptive_min));
    }
    mobiinfer::android_apply_prop_overrides(
        env, mobiinfer::kMoeSpecAndRuntimePropOverrides, log_debug_env_override);
    mobiinfer::apply_greedy_spec_io_default(env, impl->runtime_sampling_override);
    const bool baseless_pool_on = env_flag_enabled("LLAMA_MOE_BASELESS_POOL");
    bool chunk_paging_on = env_flag_enabled("LLAMA_MOE_CHUNK_PAGING");

    // Detect speculative draft before planning memory so draft size and verify_rows
    // feed directly into the unified physical memory formula.
    std::string spec_probe_low = spec_override_cfg;
    std::transform(spec_probe_low.begin(), spec_probe_low.end(), spec_probe_low.begin(),
                   [](unsigned char c) { return (char) std::tolower(c); });
    const bool mtp_self = impl->dspark && draft_path_cfg.empty() &&
                          spec_probe_low.find("mtp") != std::string::npos;
    std::string resolved_draft_path = draft_path_cfg;
    bool draft_scan_failed = false;
    if (impl->dspark && !mtp_self && resolved_draft_path.empty()) {
        // Deterministically prefer DSpine over DSpark over legacy DFlash and
        // Q4_0 over legacy Q8_0 if multiple drafts reside in `dir` after an
        // incremental upgrade.
        std::vector<std::string> draft_candidates;
        std::error_code ec;
        std::filesystem::directory_iterator it(dir, ec), end;
        for (; !ec && it != end; it.increment(ec)) {
            const auto & entry = *it;
            const std::string fname = entry.path().filename().string();
            if (mobiinfer::is_draft_gguf_filename(fname)) {
                std::error_code candidate_ec;
                if (!entry.is_regular_file(candidate_ec)) {
                    if (candidate_ec) {
                        draft_scan_failed = true;
                        LOGw("MoE runtime: cannot inspect draft candidate '%s': %s (code=%d)",
                             entry.path().c_str(), candidate_ec.message().c_str(), candidate_ec.value());
                    } else {
                        LOGw("MoE runtime: draft candidate '%s' is not a regular file", entry.path().c_str());
                    }
                    continue;
                }
                draft_candidates.push_back(fname);
            }
        }
        resolved_draft_path = mobiinfer::select_preferred_draft(draft_candidates);
        if (ec) {
            draft_scan_failed = true;
            LOGw("MoE runtime: cannot scan draft directory '%s': %s (code=%d)",
                 dir.c_str(), ec.message().c_str(), ec.value());
        }
    }
    if (!resolved_draft_path.empty() && resolved_draft_path.front() != '/') {
        resolved_draft_path = dir + "/" + resolved_draft_path;
    }

    // Build physical memory probe from actual on-disk bundle files.
    MoeMemoryProbe probe{};
    probe.phys_ram_bytes = phys_bytes;
    probe.is_qwen4 = qwen4;
    probe.eager_mmproj = impl->benchmark_eager_mmproj;
    probe.low_vmem = low_vmem;
    {
        struct stat st{};
        if (stat(model.c_str(), &st) == 0 && st.st_size > 0) {
            probe.dense_bytes = (int64_t) st.st_size;
            impl->model_file_size = static_cast<uint64_t>(st.st_size);
            impl->model_file_mtime_ns =
                static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL +
                static_cast<int64_t>(st.st_mtim.tv_nsec);
        }
        std::error_code ec;
        if (probe.dense_bytes <= 0) {
            const auto m_sz = std::filesystem::file_size(model, ec);
            if (!ec && m_sz > 0) {
                probe.dense_bytes = (int64_t) m_sz;
                impl->model_file_size = static_cast<uint64_t>(m_sz);
            }
        }
        const int64_t probed_dense = probe_gguf_resident_dense_bytes(model, !experts.empty());
        if (probed_dense > 0) {
            probe.resident_dense_bytes = probed_dense;
        }
        if (impl->dspark && !resolved_draft_path.empty()) {
            struct stat dst{};
            if (stat(resolved_draft_path.c_str(), &dst) == 0 && dst.st_size > 0) {
                probe.draft_bytes = (int64_t) dst.st_size;
                impl->draft_file_size = static_cast<uint64_t>(dst.st_size);
                impl->draft_file_mtime_ns =
                    static_cast<int64_t>(dst.st_mtim.tv_sec) * 1000000000LL +
                    static_cast<int64_t>(dst.st_mtim.tv_nsec);
            } else {
                const auto d_sz = std::filesystem::file_size(resolved_draft_path, ec);
                if (ec) {
                    LOGw("MoE runtime: cannot determine draft GGUF size '%s': %s (code=%d)",
                         resolved_draft_path.c_str(), ec.message().c_str(), ec.value());
                } else if (d_sz == 0) {
                    LOGw("MoE runtime: draft GGUF is empty: '%s'", resolved_draft_path.c_str());
                } else {
                    probe.draft_bytes = (int64_t) d_sz;
                    impl->draft_file_size = static_cast<uint64_t>(d_sz);
                }
            }
            if (access(resolved_draft_path.c_str(), R_OK) != 0) {
                const int error = errno;
                LOGw("MoE runtime: draft GGUF read-access check failed for '%s': %s (errno=%d)",
                     resolved_draft_path.c_str(), std::strerror(error), error);
            }
        }
    }
    int min_quant_group_layers = 0;
    nlohmann::json qwen3_entries;
    const std::string expert_arch = probe_experts_bundle(experts, probe, min_quant_group_layers, qwen3_entries);
    const bool is_minicpm5 = (model_filename == "minicpm5-les-hexagon.gguf") ||
                             (expert_arch == "minicpm5_moe");
    const int requested_ctx = cfg_ctx_size > 0 ? cfg_ctx_size : (context_size > 0 ? context_size : kDefaultContextSize);
    probe.context_size = moe_clamp_context_size(
            requested_ctx, qwen4, qwen35, low_vmem, phys_bytes, is_minicpm5);
    if (probe.context_size != requested_ctx) {
        LOGw("MoE runtime: clamping context_size %d -> %d (qwen4=%d qwen35=%d minicpm5=%d low_vmem=%d ram_gb=%.1f)",
             requested_ctx, probe.context_size, qwen4 ? 1 : 0, qwen35 ? 1 : 0, is_minicpm5 ? 1 : 0,
             low_vmem ? 1 : 0, phys_bytes / (1024.0 * 1024.0 * 1024.0));
    }
    probe.is_minicpm5 = is_minicpm5;
    const bool prefill_accel_arch = qwen4 || expert_arch == "qwen35moe" ||
                                    expert_arch == "qwen4exp" || is_minicpm5;
    if (prefill_accel_arch && !low_vmem) {
        if (!config_had_prefill_warm_rows) {
            cfg_prefill_warm_rows = 1024;
        }
        if (!config_had_prefill_warm_rank_first) {
            cfg_prefill_warm_rank_first = 1;
        }
        if (!config_had_prefill_prefetch) {
            cfg_prefill_prefetch = 1;
        }
        if (!config_had_prefill_prefetch_all_rows && expert_arch == "qwen35moe") {
            // Keep router lookahead at u512 as well as at narrower RAM fallbacks.
            config_had_prefill_prefetch_all_rows = true;
            cfg_prefill_prefetch_all_rows = 0;
        }
    }
    // qwen35moe, qwen4exp, and minicpm5_moe all declare dynamic_window, phase_reuse,
    // shared_pf_dec_pool, and chunk_paging in src/llama-moe-model-spec.h (qwen3moe
    // does not). Keep hybrid-GDN KV geometry distinct from elastic capability so
    // all-attention minicpm5_moe (28 full-attn layers, 2x128=256 KV dim) accounts
    // for its real attention layer count instead of n/4.
    const bool is_hybrid_gdn_arch =
        (!is_minicpm5 && expert_arch.empty()) || expert_arch == "qwen35moe" || expert_arch == "qwen4exp";
    const bool arch_supports_elastic = is_hybrid_gdn_arch || is_minicpm5;
    if (!arch_supports_elastic) {
        if (dynamic_window || chunk_paging_on) {
            LOGi("MoE runtime: disabling elastic/chunk_paging for arch=%s (unsupported)",
                 expert_arch.c_str());
        }
        dynamic_window = false;
        chunk_paging_on = false;
        phase_reuse = false;
        env.unset("LLAMA_MOE_DYNAMIC_WINDOW");
        env.unset("LLAMA_MOE_CHUNK_PAGING");
        env.unset("LLAMA_MOE_OWNERSHIP_GROUP");
        env.unset("LLAMA_MOE_SLAB_EXPERIMENT");
    }
    const int requested_htp = mobiinfer::htp_session_count();
    ggml_backend_dev_t htp0 = ggml_backend_dev_by_name("HTP0");
    ggml_backend_dev_t htp1 = requested_htp > 1 ? ggml_backend_dev_by_name("HTP1") : nullptr;
    if (!htp0) {
        throw std::runtime_error("MoE runtime requires HTP0, but Hexagon backend did not expose HTP0");
    }
    int n_htp = requested_htp;
    if (n_htp > 1 && !htp1) {
        LOGw("MiniCPM47 runtime: requested %d HTP sessions but HTP1 is unavailable; falling back to single HTP0", n_htp);
        n_htp = 1;
    }
    // Chunk paging requires all three expert tensor families to share one HTP buffer
    // type; dual-HTP layer splitting (e.g. SM8750 HTP0+HTP1) splits layers across two
    // buffer types, so force LLAMA_MOE_CHUNK_PAGING=0 (blocking llama-moe-slot's
    // unset-env default_global auto-enable too) and fall back to standard dynamic window.
    // Even single-HTP v79 cannot premap a base chunk: extended_prepare
    // rejects buffers before the first DSP call when DMA64 is disabled.
    const auto reg = ggml_backend_dev_backend_reg(htp0);
    using has_dma64_fn = bool (*)(ggml_backend_reg_t);
    const auto has_dma64 = reg ? reinterpret_cast<has_dma64_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_has_dma64")) : nullptr;
    const bool dma64 = has_dma64 && has_dma64(reg);
    if (!dma64 || !mobiinfer::supports_chunk_paging(arch_supports_elastic, n_htp)) {
        if (chunk_paging_on) {
            LOGw("MoE runtime: disabling chunk_paging (n_htp=%d dma64=%d), using standard dynamic window",
                 n_htp, (int) dma64);
            chunk_paging_on = false;
        }
        env.set("LLAMA_MOE_CHUNK_PAGING", "0");
        env.unset("LLAMA_MOE_K8_BACKINGS");
        env.unset("LLAMA_MOE_CHUNK_SLOTS");
        env.unset("LLAMA_MOE_CHUNK_BUDGET_CHUNKS");
    }
    // Resolve the physical budget before choosing KV, draft, batch and slot
    // geometry. A paged session can instead grow into its virtual ceiling.
    const bool static_qwen3 = expert_arch == "qwen3moe" && !low_vmem;
    if (static_qwen3) {
        const auto pack = reg ? reinterpret_cast<mobiinfer::pack_expert_fn>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_pack_moe_expert")) : nullptr;
        probe.layout = mobiinfer::qwen3_static_layout(probe, qwen3_entries, htp0, htp1, pack);
        const int64_t released_ms = last_moe_release_ms.load(std::memory_order_relaxed);
        int64_t available_mib = mobiinfer::read_proc_mem_available_mb();
        int startup_mb = mobiinfer::qwen3_static_budget_mb(memory_budget_mb, available_mib, phys_bytes);
        int polls = 0;
        while (released_ms > 0 && available_mib >= 0) {
            const int wait_ms = mobiinfer::qwen3_release_poll_ms(
                    ggml_time_ms() - released_ms, memory_budget_mb, startup_mb);
            if (wait_ms == 0) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(wait_ms));
            available_mib = mobiinfer::read_proc_mem_available_mb();
            startup_mb = mobiinfer::qwen3_static_budget_mb(memory_budget_mb, available_mib, phys_bytes);
            ++polls;
        }
        LOGi("MoE runtime: static Qwen3 requested=%dMB available=%lldMiB budget=%dMB groups=%zu polls=%d",
             memory_budget_mb, (long long) available_mib, startup_mb, probe.layout.groups.size(), polls);
        if (startup_mb < kLowRamSlimmingMinMb) {
            throw std::runtime_error("Out of memory: too little free RAM for the static Qwen3 expert window");
        }
        memory_budget_mb = startup_mb;
    } else if (dynamic_window && !chunk_paging_on) {
        const int64_t available_mib = mobiinfer::read_proc_mem_available_mb();
        const int startup_mb = moe_nonpaged_startup_budget_mb(memory_budget_mb, available_mib, phys_bytes);
        LOGi("MoE runtime: nonpaged elastic startup requested=%dMB available=%lldMiB ram_gb=%.1f budget=%dMB",
             memory_budget_mb, (long long) available_mib,
             phys_bytes / (1024.0 * 1024.0 * 1024.0), startup_mb);
        memory_budget_mb = startup_mb;
    }
    impl->memory_budget_mb = memory_budget_mb;
    probe.budget_mb = memory_budget_mb;
    // Budget against the effective engine layout: llama_model::moe_phase_reuse()
    // disables phase reuse whenever dynamic_window is active or arch is unsupported.
    const bool explicit_shared_pf = has_cfg_shared_pf_dec_pool || explicit_shared_pf_prop || inherited_shared_pf_env;
    const bool shared_pf_eligible = mobiinfer::supports_shared_pf_dec_pool(
        chunk_paging_on, low_vmem, baseless_pool_on, arch_supports_elastic, n_htp);
    bool shared_pf_dec_pool_on = shared_pf_eligible &&
        (explicit_shared_pf ? env_flag_enabled("LLAMA_MOE_SHARED_PF_DEC_POOL") : true);
    probe.is_hybrid_gdn = is_hybrid_gdn_arch;
    if (is_minicpm5 && probe.n_attention_layers < 0 && probe.n_active_layers > 0) {
        // MiniCPM5-15B-A2.5B: 1 leading dense attention layer (blk.0) + n_active_layers (27) MoE layers = 28.
        probe.n_attention_layers = probe.n_active_layers + 1;
    }
    probe.phase_reuse = phase_reuse && !dynamic_window && !chunk_paging_on && arch_supports_elastic;
    probe.chunk_paging = chunk_paging_on;
    probe.shared_pf_dec_pool = shared_pf_dec_pool_on;
    probe.low_ram_slimming = !low_vmem && memory_budget_mb <= kLowRamSlimmingMaxBudgetMb;
    probe.auto_minicpm_o55_prefill =
        model_filename == "minicpm-o55-les-hexagon.gguf" && expert_arch == "qwen35moe" &&
        n_htp == 1 && !baseless_pool_on && !layer_windows.custom() &&
        !config_had_prefill_banks && (!config_had_batch || cfg_batch == kMoeDefaultBatch) &&
        (cfg_bank == -1 || cfg_bank == probe.n_expert) &&
        cfg_ubatch == -1 && benchmark_cache_slots == -1 &&
        (!probe.phase_reuse || min_quant_group_layers > 0);
    probe.min_phase_reuse_group_layers = probe.phase_reuse ? min_quant_group_layers : 0;

    // Resolve target KV cache quantization (F16 for <8K on hybrid GDN models, auto Q8_0
    // for >=8K or >=4K on all-attention MiniCPM5 on non-low-VMEM HTP). App settings
    // preference (`<cache_dir>/kv_cache_type.pref`) applies when neither runtime.json
    // nor debug system properties explicitly override cache_type_k/v. Non-SWA DSpark/DFlash
    // draft KV remains independent so DFlash stays F16.
    if (cfg_cache_type_k.empty() || cfg_cache_type_v.empty()) {
        const std::string app_kv = mobiinfer::read_app_kv_cache_pref(
            mobiinfer::pressure_controller().get_cache_dir());
        if (!app_kv.empty()) {
            if (!apply_kv_type_pair_override(app_kv, cfg_cache_type_k, cfg_cache_type_v, /*only_if_empty=*/true)) {
                LOGw("MoE runtime: ignoring unsupported app kv_cache_type pref='%s'", app_kv.c_str());
            }
        }
    }
    const MoeKvType default_kv_type = moe_should_use_q8_kv(probe.context_size, low_vmem, is_minicpm5)
        ? MoeKvType::Q8_0
        : MoeKvType::F16;
    const MoeKvTypeResolution tgt_kv = moe_resolve_kv_types(
        cfg_cache_type_k, cfg_cache_type_v, default_kv_type,
        probe.context_size, low_vmem, /*is_vulkan=*/false,
        /*allow_ultralong_f16_upgrade=*/true,
        [&]() { return mobiinfer::probe_gguf_supports_tq4_kv(model); });
    if (tgt_kv.invalid_k) {
        LOGw("MoE runtime: unsupported Hexagon cache_type_k='%s'; using %s",
             cfg_cache_type_k.c_str(), moe_kv_type_canonical_name(tgt_kv.type_k));
    }
    if (tgt_kv.invalid_v) {
        LOGw("MoE runtime: unsupported Hexagon cache_type_v='%s'; using %s",
             cfg_cache_type_v.c_str(), moe_kv_type_canonical_name(tgt_kv.type_v));
    }
    if (tgt_kv.tq_fallback) {
        LOGw("MoE runtime: TurboQuant KV cache requires 128-aligned GGUF attention/indexer dimensions; falling back to %s/%s",
             moe_kv_type_canonical_name(tgt_kv.type_k),
             moe_kv_type_canonical_name(tgt_kv.type_v));
    }
    if (tgt_kv.ultralong_upgraded_f16) {
        LOGw("MoE runtime: upgrading F16 KV cache to Q8_0 for ultra-long context (%d)", probe.context_size);
    }
    const ggml_type resolved_kv_k = from_moe_kv_type(tgt_kv.type_k);
    const ggml_type resolved_kv_v = from_moe_kv_type(tgt_kv.type_v);
    probe.kv_q8_0 = moe_kv_type_is_quantized(tgt_kv.type_k) && moe_kv_type_is_quantized(tgt_kv.type_v);
    // Unified paged KV policy (respects runtime.json, env, low_vmem, and >32K safety gate).
    const KvPagedPolicy kv_paged_policy = mobiinfer::resolve_runtime_kv_paged_policy(
            probe.context_size, cfg_kv_paged_opt, low_vmem, memory_budget_mb);
    probe.kv_type_k = to_moe_kv_type(resolved_kv_k);
    probe.kv_type_v = to_moe_kv_type(resolved_kv_v);
    probe.kv_paged = kv_paged_policy.enabled;
    probe.kv_streaming = moe_should_use_streaming_kv(probe.context_size, qwen4, low_vmem) && probe.kv_paged;
    impl->kv_streaming_upfront = probe.kv_streaming;
    const int htp_arch = mobiinfer::hexagon_htp_arch();
    const bool gsq_q3k = qwen4 && mobiinfer::is_qwen4_gsq_q3k(model);
    const bool gsq_v81 = mobiinfer::use_gsq_v81_profile(gsq_q3k, htp_arch);
    const bool is_q2k_layer = mobiinfer::use_q2k_layer_defaults(
        probe.layer0_bytes, gsq_q3k, probe.total_expert_bytes, probe.n_active_layers);
    const bool is_16g_device = mobiinfer::ram_tier_from_bytes(
        static_cast<uint64_t>(std::max<int64_t>(0, phys_bytes))) >= mobiinfer::RamTier::RAM_16G;
    const bool qwen4_q2k_16g = qwen4 && !low_vmem && is_q2k_layer &&
        (memory_budget_mb >= 12000 || (is_16g_device && memory_budget_mb >= 10200));

    // Resolve speculative type and draft_n_max so verify_rows enters the memory plan.
    common_speculative_type spec_type = COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
    DraftGgufMeta draft_meta{};
    int resolved_n_max = 0;
    int resolved_n_base = 0;
    float resolved_p_min_ext = -1.0f;
    bool resolved_adaptive = false;
    if (impl->dspark) {
        if (mtp_self) {
            spec_type = COMMON_SPECULATIVE_TYPE_DRAFT_MTP;
            resolved_n_max = cfg_draft_n_max > 0 ? cfg_draft_n_max : kMoeDefaultDraft;
            resolved_n_base = resolved_n_max;
        } else if (resolved_draft_path.empty()) {
            LOGw("MoE runtime: %s in %s; disabling speculative decoding",
                 draft_scan_failed ? "draft GGUF scan failed" : "no matching draft GGUF found", dir.c_str());
            impl->dspark = false;
        } else {
            draft_meta = probe_gguf_draft_meta(resolved_draft_path);
            const std::string draft_filename =
                std::filesystem::path(resolved_draft_path).filename().string();
            switch (mobiinfer::classify_draft_spec_kind(spec_override_cfg, draft_meta.arch, draft_filename)) {
                case mobiinfer::DraftSpecKind::DSPINE:
                    spec_type = COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE;
                    break;
                case mobiinfer::DraftSpecKind::DFLASH:
                    spec_type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;
                    break;
                case mobiinfer::DraftSpecKind::DSPARK:
                    spec_type = COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
                    break;
                case mobiinfer::DraftSpecKind::EAGLE3:
                    spec_type = COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3;
                    break;
                case mobiinfer::DraftSpecKind::MTP:
                    spec_type = COMMON_SPECULATIVE_TYPE_DRAFT_MTP;
                    break;
                case mobiinfer::DraftSpecKind::SIMPLE:
                    spec_type = COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE;
                    break;
                case mobiinfer::DraftSpecKind::UNKNOWN:
                    break;
            }
            mobiinfer::DraftDefaultsInput dft_in{};
            dft_in.is_dflash         = (spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH);
            dft_in.is_dspark         = (spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK);
            dft_in.is_dspine         = (spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE);
            dft_in.dspine_block_size = draft_meta.dspine_block_size;
            dft_in.qwen4             = qwen4;
            dft_in.qwen35            = qwen35;
            dft_in.minicpm5          = is_minicpm5;
            dft_in.sage              = sage;
            dft_in.is_q2k_layer      = is_q2k_layer;
            dft_in.fallback_draft    = kMoeDefaultDraft;
            if (!config.contains("hc_group_norm")) {
                cfg_hc_group_norm = mobiinfer::default_hc_group_norm(dft_in);
            }
            const int default_n_base = mobiinfer::default_draft_n_max(dft_in);
            const int adapt_tri = mobiinfer::android_env_tribool("LLAMA_SPEC_ADAPTIVE");
            const bool adapt_disabled = (adapt_tri == 0);
            const bool adapt_forced = (adapt_tri == 1);
            const bool auto_adapt = !adapt_disabled && cfg_draft_n_max <= 0 &&
                                    mobiinfer::default_adaptive_draft_enabled(dft_in, gsq_v81);
            if (cfg_draft_n_max > 0) {
                resolved_n_max = cfg_draft_n_max;
                resolved_n_base = cfg_draft_n_max;
                resolved_adaptive = false;
            } else if (auto_adapt || adapt_forced) {
                resolved_n_base = mobiinfer::default_adaptive_draft_n_base(dft_in, memory_budget_mb);
                resolved_n_max = mobiinfer::default_adaptive_draft_n_max_cap(dft_in, memory_budget_mb);
                resolved_p_min_ext = mobiinfer::default_adaptive_draft_p_min_ext(dft_in);
                resolved_adaptive = true;
            } else {
                resolved_n_base = default_n_base;
                resolved_n_max = default_n_base;
                resolved_adaptive = false;
            }
        }
    }
    probe.draft_n_max = resolved_n_max;
    probe.draft_zero_kv = impl->dspark &&
        (spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE ||
         spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP);
    const bool draft_is_dspark_or_dflash =
        impl->dspark && !mtp_self &&
        (spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK ||
         spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH);
    probe.draft_n_swa = draft_is_dspark_or_dflash ? draft_meta.n_swa : 0;
    probe.draft_swa = (probe.draft_n_swa > 0) ||
        (qwen4 && impl->dspark && spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH);
    const MoeKvType default_draft_kv_type =
        (draft_is_dspark_or_dflash &&
         moe_should_use_q8_draft_kv(probe.context_size, probe.draft_swa, low_vmem, probe.kv_q8_0, probe.draft_n_swa))
        ? MoeKvType::Q8_0
        : MoeKvType::F16;
    const MoeKvTypeResolution dft_kv = moe_resolve_kv_types(
        cfg_draft_cache_type_k, cfg_draft_cache_type_v, default_draft_kv_type,
        probe.context_size, low_vmem, /*is_vulkan=*/false,
        /*allow_ultralong_f16_upgrade=*/false,
        [&]() { return !resolved_draft_path.empty() && mobiinfer::probe_gguf_supports_tq4_kv(resolved_draft_path); });
    if (dft_kv.invalid_k) {
        LOGw("MoE runtime: unsupported Hexagon draft_cache_type_k='%s'; using %s",
             cfg_draft_cache_type_k.c_str(), moe_kv_type_canonical_name(dft_kv.type_k));
    }
    if (dft_kv.invalid_v) {
        LOGw("MoE runtime: unsupported Hexagon draft_cache_type_v='%s'; using %s",
             cfg_draft_cache_type_v.c_str(), moe_kv_type_canonical_name(dft_kv.type_v));
    }
    if (dft_kv.tq_fallback) {
        LOGw("MoE runtime: draft TurboQuant KV cache requires 128-aligned GGUF attention/indexer dimensions; falling back to %s/%s",
             moe_kv_type_canonical_name(dft_kv.type_k),
             moe_kv_type_canonical_name(dft_kv.type_v));
    }
    const ggml_type resolved_draft_kv_k = from_moe_kv_type(dft_kv.type_k);
    const ggml_type resolved_draft_kv_v = from_moe_kv_type(dft_kv.type_v);
    probe.draft_kv_q8_0 = !probe.draft_zero_kv &&
        (resolved_draft_kv_k == GGML_TYPE_Q8_0 && resolved_draft_kv_v == GGML_TYPE_Q8_0);
    if (!probe.draft_zero_kv) {
        probe.draft_kv_type_k = to_moe_kv_type(resolved_draft_kv_k);
        probe.draft_kv_type_v = to_moe_kv_type(resolved_draft_kv_v);
    }
    {
        mobiinfer::DraftDefaultsInput dft_dd{};
        dft_dd.is_dflash    = (spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH);
        dft_dd.is_dspark    = (spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK);
        dft_dd.is_dspine    = (spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE);
        dft_dd.qwen4        = qwen4;
        dft_dd.qwen35       = qwen35;
        dft_dd.minicpm5     = is_minicpm5;
        dft_dd.sage         = sage;
        dft_dd.is_q2k_layer = is_q2k_layer;
        common_params_speculative_draft tmp_dd{};
        tmp_dd.ddtree_enabled = has_cfg_spec_ddtree
            ? cfg_spec_ddtree
            : mobiinfer::default_spec_ddtree_enabled(dft_dd, low_vmem);
        tmp_dd.ddtree_max_rows = mobiinfer::resolve_spec_ddtree_max_rows(
            cfg_spec_ddtree_rows, resolved_n_max);
        probe.ddtree_enabled = common_speculative_resolve_ddtree_config(tmp_dd).enabled;
    }

    // Unified physical memory derivation across all models, quants, and RAM tiers.
    MoeMemoryPlan plan = moe_plan_memory(probe);
    // For top-16 MiniCPM5 under elastic chunk paging, keep adaptive n_max_cap=7 (8-row FRID
    // verify on full-resident K=4x40, base=3) gated on a full-resident K<=4 window and step
    // down cleanly (7 -> 4 -> 3) so extreme long-context / tight budgets never lose K=4 SLAB_NX fusion.
    if (resolved_adaptive && cfg_draft_n_max <= 0 &&
        spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK && is_minicpm5) {
        if (resolved_n_max > 4 &&
            (plan.total_slots < plan.n_expert || (chunk_paging_on && (plan.chunk.k == 0 || plan.chunk.k > 4)))) {
            resolved_n_base = std::min(resolved_n_base, 4);
            resolved_n_max  = std::min(resolved_n_max, 4);
            probe.draft_n_max = resolved_n_max;
            plan = moe_plan_memory(probe);
        }
        if (resolved_n_max > 3 && chunk_paging_on && (plan.chunk.k == 0 || plan.chunk.k > 4)) {
            resolved_n_base = std::min(resolved_n_base, 3);
            resolved_n_max  = std::min(resolved_n_max, 3);
            probe.draft_n_max = resolved_n_max;
            plan = moe_plan_memory(probe);
        }
    }
    // Keep 12 GB Qwen4 Q3_K adaptive speculative expansion gated on a healthy decode cache
    // (>= 48 cache slots) so long-context / tight-window setups never over-verify on narrow windows.
    if (resolved_adaptive && cfg_draft_n_max <= 0 &&
        spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH && qwen4 && !is_q2k_layer &&
        plan.cache_slots < 48) {
        resolved_n_base = std::min(resolved_n_base, 3);
        resolved_n_max  = std::min(resolved_n_max, 3);
    }
    shared_pf_dec_pool_on = plan.shared_pf_dec_pool;
    probe.shared_pf_dec_pool = shared_pf_dec_pool_on;
    impl->memory_probe = probe;
    impl->cache_slots = plan.cache_slots;
    // Keep this default local to the tested Hexagon v81 elastic Q2_K profile.
    // Explicit runtime overrides, including zero, always take precedence.
    const bool v81_prefetch_profile = mobiinfer::use_v81_16g_q2k_prefetch_profile(
        qwen4_q2k_16g, is_16g_device, chunk_paging_on,
        memory_budget_mb, probe.context_size, htp_arch);
    const int default_prefetch = v81_prefetch_profile ? 8 : plan.prefetch;
    int prefetch = config_had_prefetch ? cfg_prefetch : default_prefetch;
    if (prefetch != plan.prefetch) {
        // Keep the total decode window within the budget when comparing prefetch depths.
        impl->cache_slots += plan.prefetch - prefetch;
    }
    if (benchmark_cache_slots != -1) {
        impl->cache_slots = benchmark_cache_slots;
    }
    const int eff_expert = std::max(1, plan.n_expert);
    const int eff_expert_used = std::max(1, plan.n_expert_used);
    const int min_cache_slots = std::min(eff_expert, std::max(8, eff_expert_used));
    if (impl->cache_slots < min_cache_slots) {
        throw std::invalid_argument("MoE cache window leaves fewer than required expert cache slots");
    }
    if (impl->cache_slots + prefetch > eff_expert) {
        if (benchmark_cache_slots != -1) {
            throw std::invalid_argument("MoE cache window exceeds model expert count");
        }
        impl->cache_slots = std::max(min_cache_slots, eff_expert - prefetch);
    }
    impl->prefetch = prefetch;
    impl->custom_cache_override = (benchmark_cache_slots != -1);
    impl->custom_ubatch_override = (cfg_ubatch != -1);
    impl->custom_prefetch_override = config_had_prefetch;

    int benchmark_bank = cfg_bank != -1 ? cfg_bank : plan.bank;
    int benchmark_batch = config_had_batch ? cfg_batch : plan.batch;
    int benchmark_ubatch = cfg_ubatch != -1 ? cfg_ubatch : plan.ubatch;
    if (cfg_ubatch == -1 && benchmark_batch > 0 && benchmark_ubatch > benchmark_batch) {
        benchmark_ubatch = benchmark_batch;
    }
    if (benchmark_ubatch < 1 || benchmark_ubatch > std::max(kMoeDefaultBatch, benchmark_batch)) {
        throw std::invalid_argument("Benchmark ubatch must be 1..batch");
    }
    if (benchmark_bank < eff_expert && benchmark_ubatch > benchmark_bank / eff_expert_used) {
        throw std::invalid_argument("MoE runtime: ubatch exceeds the expert bank capacity");
    }
    if (benchmark_batch < 0 || (benchmark_batch > 0 && benchmark_batch < benchmark_ubatch)) {
        throw std::invalid_argument("Benchmark batch must be >= ubatch");
    }
    if (!config_had_prefill_banks) {
        cfg_prefill_banks = plan.prefill_banks;
    }
    if (!config_had_phase_reuse) {
        phase_reuse = plan.phase_reuse;
    }
    if (prefetch <= 0 && impl->refresh) {
        LOGi("MoE runtime: refresh disabled: prefetch=%d (small-budget config)", prefetch);
        impl->refresh = 0;
    }
    if (!impl->ready && impl->refresh) {
        impl->refresh = 0;
    }
    MoeWindowEstimate estimate{prefetch, plan.pool_bytes, plan.estimated_bytes, plan.decode_estimated_bytes};
    if (low_vmem && impl->custom_cache_override && !dynamic_window && !chunk_paging_on &&
            !baseless_pool_on && !layer_windows.custom()) {
        estimate = moe_low_vmem_window_estimate(plan, impl->cache_slots, prefetch, benchmark_bank);
        LOGi("MoE static cache override: cache=%d bank=%d requested_prefetch=%d effective_prefetch=%d",
             impl->cache_slots, benchmark_bank, prefetch, estimate.prefetch);
        if (estimate.estimated_bytes > int64_t(plan.budget_mb) * 1000000) {
            LOGw("MoE static cache estimate %lld bytes exceeds budget %dMB, keeping explicit window",
                 (long long) estimate.estimated_bytes, plan.budget_mb);
        }
    }
    LOGi("MoE memory plan: budget=%dMB ctx=%d kv=%s/%s dkv=%s/%s kv_paged=%d(%u/%u) kv_stream=%d extra_ctx=%.1fMiB layers=%d n_expert=%d slot=%.1fMiB dense=%.2fGiB fixed=%.2fGiB "
         "pool=%.2fGiB est=%.2fGiB dec_est=%.2fGiB shared_pf=%d -> W=%d (cache=%d + prefetch=%d) ubatch=%d batch=%d banks=%d",
         plan.budget_mb, probe.context_size, ggml_type_name(resolved_kv_k), ggml_type_name(resolved_kv_v),
         ggml_type_name(resolved_draft_kv_k), ggml_type_name(resolved_draft_kv_v),
         kv_paged_policy.enabled ? 1 : 0, kv_paged_policy.page_size, kv_paged_policy.init_pages,
         plan.kv_streaming ? 1 : 0,
         plan.extra_ctx_bytes / (1024.0 * 1024.0),
         plan.n_active_layers, plan.n_expert,
         plan.slot_bytes / (1024.0 * 1024.0),
         (probe.resident_dense_bytes > 0 ? probe.resident_dense_bytes : probe.dense_bytes) / (1024.0 * 1024.0 * 1024.0),
         plan.fixed_bytes / (1024.0 * 1024.0 * 1024.0),
         estimate.pool_bytes / (1024.0 * 1024.0 * 1024.0),
         estimate.estimated_bytes / (1024.0 * 1024.0 * 1024.0),
         estimate.decode_estimated_bytes / (1024.0 * 1024.0 * 1024.0),
         plan.shared_pf_dec_pool ? 1 : 0,
         impl->cache_slots + estimate.prefetch, impl->cache_slots, estimate.prefetch,
         benchmark_ubatch, benchmark_batch, cfg_prefill_banks);

    p.model.path = model;
    p.moe_experts = experts;
    impl->experts_file_identity = server_kv_snapshot_experts_identity(experts);
    p.moe_slot_bank = benchmark_bank;
    p.n_ctx = probe.context_size;
    p.cache_type_k = resolved_kv_k;
    p.cache_type_v = resolved_kv_v;
    p.kv_paged = kv_paged_policy.enabled;
    p.kv_paged_explicit = true;
    p.kv_page_size = kv_paged_policy.page_size;
    p.kv_paged_init_pages = kv_paged_policy.init_pages;
    impl->kv_paged_active = kv_paged_policy.enabled;
    p.n_batch = benchmark_batch > 0 ? benchmark_batch : kMoeDefaultBatch;
    p.n_ubatch = benchmark_ubatch;
    impl->elastic_active = dynamic_window || baseless_pool_on || chunk_paging_on;
    if (cfg_ubatch == -1 && benchmark_ubatch >= 128 &&
            (benchmark_ubatch == 1024 || impl->elastic_active)) {
        // Reuse the elastic memory plan's allocation ceiling (typically 256).
        p.prefill_short_batch = benchmark_ubatch / 2;
    }
    p.n_ctx_checkpoints = cfg_ctx_checkpoints;
    // Disable upstream's 8 GiB RAM prompt cache by default on Android so
    // serialized KV+GDN states cannot accumulate outside moe_memory budgets;
    // explicit runtime.json (`cache_ram_mib`) or cache_ram_mib debug property
    // overrides still take precedence.
    p.cache_ram_mib = mobiinfer::resolve_android_cache_ram_mib(
            config_had_cache_ram_mib, cfg_cache_ram_mib, prop_cache_ram_mib);
    if (probe.low_ram_slimming || probe.kv_streaming) {
        // Avoid retaining 63-400+ MiB of serialized GDN/KV state in per-slot
        // context checkpoints under tight budgets or ultra-long (>128K)
        // streaming KV contexts.
        if (!config_had_ctx_checkpoints) {
            p.n_ctx_checkpoints = 0;
        }
    }
    p.n_parallel = 1;
    p.n_gpu_layers = 99;
    p.devices = {htp0, htp1, nullptr};
    if (n_htp > 1) {
        p.split_mode = LLAMA_SPLIT_MODE_LAYER;
        p.tensor_split[0] = p.tensor_split[1] = 1.0f;
    }
    p.fit_params = false;
    p.warmup = false;
    p.ctx_shift = false;
    const uint32_t cpu_poll = mobiinfer::read_android_cpu_poll_clamped();
    p.cpuparams.n_threads = p.cpuparams_batch.n_threads = 4;
    p.cpuparams.poll = p.cpuparams_batch.poll = cpu_poll;
#ifdef __ANDROID__
    apply_non_prime_cpumask(p.cpuparams);
    apply_non_prime_cpumask(p.cpuparams_batch);
#endif
    const bool use_vision_htp = impl->vision_htp.load(std::memory_order_acquire);
    p.mmproj_use_gpu = use_vision_htp;
    p.image_max_slice_nums = impl->image_max_slice_nums;
    if (use_vision_htp) {
        // Pin vision explicitly to HTP0 so a co-registered Vulkan GPU never steals
        // vision offloading away from Hexagon on Snapdragon devices.
        env.set("MTMD_BACKEND_DEVICE", "HTP0");
    } else {
        env.unset("MTMD_BACKEND_DEVICE");
    }
    const int eff_max_tokens = impl->image_max_tokens > 0 ? impl->image_max_tokens : 64;
    const int eff_min_tokens = impl->image_min_tokens > 0
        ? std::min(impl->image_min_tokens, eff_max_tokens)
        : -1;
    if (eff_min_tokens > 0) p.image_min_tokens = eff_min_tokens;
    p.image_max_tokens = eff_max_tokens;
    p.enable_reasoning = impl->thinking.load(std::memory_order_acquire) ? -1 : 0;
    impl->apply_server_baseline_sampling(p.sampling);
    p.sampling.no_perf = false;

    common_speculative_ddtree_config eff_ddtree{};
    if (impl->dspark) {
        if (mtp_self) {
            p.speculative.types = {COMMON_SPECULATIVE_TYPE_DRAFT_MTP};
            p.speculative.draft.mparams.path.clear();
            p.speculative.draft.n_max = resolved_n_max;
            p.speculative.draft.n_max_explicit = (cfg_draft_n_max > 0);
            p.speculative.draft.cpuparams.n_threads = p.speculative.draft.cpuparams_batch.n_threads = 4;
            p.speculative.draft.cpuparams.poll = p.speculative.draft.cpuparams_batch.poll = cpu_poll;
#ifdef __ANDROID__
            apply_non_prime_cpumask(p.speculative.draft.cpuparams);
            apply_non_prime_cpumask(p.speculative.draft.cpuparams_batch);
#endif
            LOGi("MoE runtime: speculative type = draft-mtp (target MTP head, no draft model, n_max=%d)",
                 p.speculative.draft.n_max);
        } else if (!resolved_draft_path.empty()) {
            p.speculative.types = {spec_type};
            LOGi("MoE runtime: speculative type = %s",
                 common_speculative_type_to_str(spec_type).c_str());
            if (q4diag::env_a4_force()) {
                const bool shape_present = p.speculative.draft.block_rows > 0 &&
                                           p.speculative.draft.pool_size > 0;
                const bool type_compatible = spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
                LOGi("MoE runtime: A4 force diagnostic: spec_type=%s block_rows=%d "
                     "proposal_k=%d head_k=%d aux_rows=%d pool_size=%d shape_present=%d "
                     "type_compatible=%d",
                     common_speculative_type_to_str(spec_type).c_str(),
                     p.speculative.draft.block_rows, p.speculative.draft.proposal_k,
                     p.speculative.draft.head_k, p.speculative.draft.aux_rows,
                     p.speculative.draft.pool_size, shape_present ? 1 : 0,
                     type_compatible ? 1 : 0);
                if (!shape_present || !type_compatible) {
                    LOGw("MoE runtime: A4 force diagnostic: not arming A4 pool "
                         "(App has no block_rows/pool_size source; A4 also requires "
                         "draft-dspark + qwen35moe). Selected path stays %s.",
                         common_speculative_type_to_str(spec_type).c_str());
                } else {
                    LOGi("MoE runtime: A4 force diagnostic: A4 shape already "
                         "present; existing selection left unchanged");
                }
            }
            p.speculative.draft.mparams.path = resolved_draft_path;
            p.speculative.draft.n_gpu_layers = 99;
            if (mobiinfer::should_pin_draft_to_upper_htp(
                    spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE,
                    spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,
                    n_htp, htp1 != nullptr, probe.draft_bytes)) {
                p.speculative.draft.devices = {htp1, nullptr};
                LOGi("MoE runtime: pinning %s to HTP1 (single-device fastpath on %d-HTP split)",
                     common_speculative_type_to_str(spec_type).c_str(), n_htp);
            } else {
                p.speculative.draft.devices = p.devices;
            }
            p.speculative.draft.cache_type_k = resolved_draft_kv_k;
            p.speculative.draft.cache_type_v = resolved_draft_kv_v;
            p.speculative.draft.cache_type_k_explicit = true;
            p.speculative.draft.cache_type_v_explicit = true;
            p.speculative.draft.n_max = resolved_n_max;
            p.speculative.draft.n_max_explicit = (cfg_draft_n_max > 0);
            p.speculative.draft.n_base = resolved_n_base;
            p.speculative.draft.p_min_ext = resolved_p_min_ext;
            p.speculative.draft.adaptive = resolved_adaptive;
            if (cfg_draft_p_min >= 0.0f && cfg_draft_p_min <= 1.0f) {
                p.speculative.draft.p_min = cfg_draft_p_min;
            }
            {
                mobiinfer::DraftDefaultsInput dft_ddtree{};
                dft_ddtree.is_dflash    = (spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH);
                dft_ddtree.is_dspark    = (spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK);
                dft_ddtree.is_dspine    = (spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE);
                dft_ddtree.qwen4        = qwen4;
                dft_ddtree.qwen35       = qwen35;
                dft_ddtree.minicpm5     = is_minicpm5;
                dft_ddtree.sage         = sage;
                dft_ddtree.is_q2k_layer = is_q2k_layer;
                const bool default_ddtree = mobiinfer::default_spec_ddtree_enabled(dft_ddtree, low_vmem);
                p.speculative.draft.ddtree_enabled = has_cfg_spec_ddtree ? cfg_spec_ddtree : default_ddtree;
                p.speculative.draft.ddtree_max_rows = mobiinfer::resolve_spec_ddtree_max_rows(
                        cfg_spec_ddtree_rows, p.speculative.draft.n_max);
                if (cfg_spec_ddtree_temp > 1e-4f) {
                    p.speculative.draft.ddtree_temp = cfg_spec_ddtree_temp;
                }
                if (cfg_spec_ddtree_top_k >= 1) {
                    p.speculative.draft.ddtree_top_k = cfg_spec_ddtree_top_k;
                }
                eff_ddtree = common_speculative_resolve_ddtree_config(p.speculative.draft);
            }
            if (qwen4) {
                auto set_default_env = [&](const char * name, const char * val) {
                    if (env.set_if_unset(name, val)) {
                        LOGi("MoE runtime: auto-enabled %s=%s for Qwen4", name, val);
                    }
                };
                const std::string rs_str = std::to_string(p.speculative.draft.n_max);
                set_default_env("LLAMA_QWEN4_RS", rs_str.c_str());
                if (cfg_dflash_sel_cpu && spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) {
                    // Whole-graph batched DFlash2 execution (no per-node selector cb_eval split;
                    // safe on v81+ with 64B dcache flush stride and dst dirty overlap handling).
                    set_default_env("LLAMA_Q4_DFLASH_SYNC_SCOPE", "7");
                }
                set_default_env("LLAMA_Q4_FUSED_RS_VERIFY", "2");
                set_default_env("LLAMA_Q4_RS_HOST_BUFFER", "1");
                mobiinfer::apply_qwen4_target_sync_default(env, gsq_v81);
                if (probe.low_ram_slimming && p.speculative.draft.n_max >= 2 && !eff_ddtree.enabled) {
                    set_default_env("LLAMA_GDN_DEFERRED_COMMIT", "1");
                }
                apply_debug_env_override(env, mobiinfer::prop_keys::kGdnDeferredCommit, "LLAMA_GDN_DEFERRED_COMMIT");
            }
            const int req_verify_rows = mobiinfer::resolve_effective_verify_rows(
                p.speculative.draft.n_max, eff_ddtree.enabled, eff_ddtree.effective_max_rows());
            if ((spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK ||
                 spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH ||
                 spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE) &&
                req_verify_rows > p.n_ubatch) {
                if (!low_vmem) {
                    p.n_ubatch = std::max<int32_t>(p.n_ubatch, req_verify_rows);
                    if (p.n_batch < p.n_ubatch) {
                        p.n_batch = p.n_ubatch;
                    }
                    LOGw("MoE runtime: bumped n_ubatch=%d to satisfy verify_rows=%d (n_max=%d ddtree=%d)",
                         p.n_ubatch, req_verify_rows, p.speculative.draft.n_max, eff_ddtree.enabled ? 1 : 0);
                } else {
                    throw std::invalid_argument("Speculative decoding requires ubatch >= draft length + 1");
                }
            }
            p.speculative.draft.cpuparams.n_threads = p.speculative.draft.cpuparams_batch.n_threads = 4;
            p.speculative.draft.cpuparams.poll = p.speculative.draft.cpuparams_batch.poll = cpu_poll;
#ifdef __ANDROID__
            apply_non_prime_cpumask(p.speculative.draft.cpuparams);
            apply_non_prime_cpumask(p.speculative.draft.cpuparams_batch);
#endif
        }
    }

    const int verify_rows = (!p.speculative.types.empty() && p.speculative.draft.n_max > 0)
        ? mobiinfer::resolve_effective_verify_rows(
              p.speculative.draft.n_max, eff_ddtree.enabled, eff_ddtree.effective_max_rows())
        : 1;
    int physical_cache_slots = impl->cache_slots;
    if (chunk_paging_on) {
        dynamic_window = true;
        env.unset("LLAMA_MOE_SLAB_EXPERIMENT");
        if (!mobiinfer::android_env_is_set("LLAMA_MOE_OWNERSHIP_GROUP")) {
            env.set("LLAMA_MOE_OWNERSHIP_GROUP", "1");
        }
        if (!mobiinfer::android_env_is_set("LLAMA_MOE_CHUNK_PREALLOC")) {
            env.set("LLAMA_MOE_CHUNK_PREALLOC", "1");
        }
        if (!mobiinfer::android_env_is_set("LLAMA_MOE_PROGRESSIVE_BOOT")) {
            const bool enable_pb = has_cfg_progressive_boot ? cfg_progressive_boot : true;
            env.set_bool("LLAMA_MOE_PROGRESSIVE_BOOT", enable_pb);
        }
        const int phys_avg_w = impl->cache_slots + prefetch;
        if (!mobiinfer::android_env_is_set("LLAMA_MOE_BOOT_WINDOW")) {
            if (cfg_boot_window >= 16 && cfg_boot_window <= eff_expert) {
                env.set_int("LLAMA_MOE_BOOT_WINDOW", cfg_boot_window);
            } else {
                // Start boot_window higher (min(phys_avg_W, min(n_expert, 160))) for snappy out-of-the-box
                // R1 warm-up; try_prealloc_one()'s 1200 MiB RAM safety reserve still halts
                // synchronously if device MemAvailable is tight.
                const int boot_lo = std::min(eff_expert, std::max(16, min_cache_slots));
                const int auto_boot_w = std::clamp(std::min(phys_avg_w, std::min(eff_expert, 160)), boot_lo, eff_expert);
                env.set_int("LLAMA_MOE_BOOT_WINDOW", auto_boot_w);
            }
        }
        if (cfg_boot_step_chunks >= 1 && cfg_boot_step_chunks <= 32 &&
            !mobiinfer::android_env_is_set("LLAMA_MOE_BOOT_STEP_CHUNKS")) {
            env.set_int("LLAMA_MOE_BOOT_STEP_CHUNKS", cfg_boot_step_chunks);
        }
        if (!mobiinfer::android_env_is_set("LLAMA_MOE_PF_PROBATION")) {
            if (mobiinfer::should_default_enable_pf_probation(impl->ready != 0, prefetch)) {
                env.set("LLAMA_MOE_PF_PROBATION", "1");
            } else {
                env.unset("LLAMA_MOE_PF_PROBATION");
            }
        }
        if (!mobiinfer::android_env_is_set("LLAMA_MOE_CHUNK_EVICT_WEIGHTS")) {
            if (qwen4) {
                env.set("LLAMA_MOE_CHUNK_EVICT_WEIGHTS", mobiinfer::kQwen4ChunkEvictWeights);
            } else if (qwen35) {
                env.set("LLAMA_MOE_CHUNK_EVICT_WEIGHTS", mobiinfer::kQwen35ChunkEvictWeights);
            }
        }
        impl->custom_chunk_slots_override = mobiinfer::android_env_is_nonempty("LLAMA_MOE_CHUNK_SLOTS");
        impl->custom_k8_backings_override = mobiinfer::android_env_is_nonempty("LLAMA_MOE_K8_BACKINGS");
        impl->custom_budget_chunks_override = mobiinfer::android_env_is_nonempty("LLAMA_MOE_CHUNK_BUDGET_CHUNKS");
        const bool any_chunk_override = impl->custom_chunk_slots_override || impl->custom_k8_backings_override;
        const bool any_budget_override = mobiinfer::android_env_is_nonempty("LLAMA_MOE_CHUNK_BUDGET_MB") ||
                                         impl->custom_budget_chunks_override;
        const bool has_evict_weights = mobiinfer::android_env_is_nonempty("LLAMA_MOE_CHUNK_EVICT_WEIGHTS");
        const int total_w = impl->cache_slots + prefetch;
        if (!any_chunk_override) {
            int nonunif_budget_chunks = 0;
            MoeChunkGeometry geom{};
            const bool allow_nonunif = (qwen4 || qwen35) && !any_budget_override &&
                                       has_evict_weights;
            if (allow_nonunif) {
                geom = moe_select_nonuniform_chunk_geometry(
                    total_w, prefetch, verify_rows, probe.n_expert_used,
                    probe.n_expert, probe.n_active_layers, nonunif_budget_chunks);
            }
            if (geom.k > 0 && geom.chunk_slots > 0 && nonunif_budget_chunks > 0) {
                physical_cache_slots = std::max(min_cache_slots, total_w - prefetch);
                impl->cache_slots = geom.total_slots - prefetch;
                env.set_int("LLAMA_MOE_K8_BACKINGS", geom.k);
                env.set_int("LLAMA_MOE_CHUNK_SLOTS", geom.chunk_slots);
                env.set_int("LLAMA_MOE_CHUNK_BUDGET_CHUNKS", nonunif_budget_chunks);
                LOGi("MoE runtime: chunk_paging non-uniform geometry: virt_W=%d (cache=%d + prefetch=%d) phys_avg_W=%d rows=%d K=%d chunk_slots=%d base=%d budget_chunks=%d",
                     geom.total_slots, impl->cache_slots, prefetch, total_w, verify_rows,
                     geom.k, geom.chunk_slots, geom.base_chunks, nonunif_budget_chunks);
            } else {
                geom = moe_select_chunk_geometry(
                    total_w, prefetch, verify_rows, probe.n_expert_used, probe.n_expert);
                if (geom.k > 0 && geom.chunk_slots > 0) {
                    impl->cache_slots = geom.total_slots - prefetch;
                    physical_cache_slots = impl->cache_slots;
                    env.set_int("LLAMA_MOE_K8_BACKINGS", geom.k);
                    env.set_int("LLAMA_MOE_CHUNK_SLOTS", geom.chunk_slots);
                    LOGi("MoE runtime: chunk_paging auto-geometry: W=%d (cache=%d + prefetch=%d) rows=%d K=%d chunk_slots=%d base=%d",
                         geom.total_slots, impl->cache_slots, prefetch, verify_rows,
                         geom.k, geom.chunk_slots, geom.base_chunks);
                } else {
                    const int need_base = std::min(verify_rows * probe.n_expert_used, probe.n_expert) + prefetch;
                    LOGw("MoE runtime: chunk_paging: no valid K for W=%d (need_base=%d, rows=%d); falling back to standard dynamic window",
                         total_w, need_base, verify_rows);
                    chunk_paging_on = false;
                    env.unset("LLAMA_MOE_CHUNK_PAGING");
                }
            }
        } else if (impl->custom_chunk_slots_override && !impl->custom_k8_backings_override) {
            const int cs = mobiinfer::android_env_get_int_bounded("LLAMA_MOE_CHUNK_SLOTS", 0, min_cache_slots, 64);
            if (cs >= min_cache_slots && cs <= 64) {
                int k = std::max(2, std::min(8, total_w / cs));
                const int adj_w = k * cs;
                if (adj_w - prefetch >= min_cache_slots) {
                    impl->cache_slots = adj_w - prefetch;
                    physical_cache_slots = impl->cache_slots;
                    env.set_int("LLAMA_MOE_K8_BACKINGS", k);
                    LOGi("MoE runtime: chunk_paging matched K=%d for chunk_slots=%d -> W=%d (cache=%d + prefetch=%d)",
                         k, cs, adj_w, impl->cache_slots, prefetch);
                }
            }
        }
    }
    impl->chunk_paging_active = chunk_paging_on;
    impl->memory_probe.chunk_paging = chunk_paging_on;
    if (chunk_paging_on) {
        // Apply RAM-tiered default watermarks across all chunk_paging models (4K/13K/128K/1M)
        // so init prealloc, progressive boot, and post-load/post-generate pressure recovery
        // share one ZRAM-safe floor above OEM lmkd thresholds. Explicit user/prop overrides win
        // while preserving strict shrink_low < grow_high hysteresis on partial overrides.
        const bool reserve_q3k_prefill = shared_pf_dec_pool_on && gsq_v81 && memory_budget_mb >= 12000;
        const auto wm = mobiinfer::resolve_default_chunk_watermarks(
            phys_bytes, probe.kv_streaming, reserve_q3k_prefill);
        const bool has_low  = mobiinfer::android_env_is_set("LLAMA_MOE_CHUNK_SHRINK_LOW_MB");
        const bool has_high = mobiinfer::android_env_is_set("LLAMA_MOE_CHUNK_GROW_HIGH_MB");
        int32_t eff_low  = wm.shrink_low_mb;
        int32_t eff_high = wm.grow_high_mb;
        if (!has_low && !has_high) {
            env.set_int("LLAMA_MOE_CHUNK_SHRINK_LOW_MB", eff_low);
            env.set_int("LLAMA_MOE_CHUNK_GROW_HIGH_MB",  eff_high);
        } else if (!has_low && has_high) {
            eff_high = mobiinfer::android_env_get_int_bounded("LLAMA_MOE_CHUNK_GROW_HIGH_MB", wm.grow_high_mb, 1, 65536);
            eff_low  = std::min<int32_t>(wm.shrink_low_mb, std::max<int32_t>(1, eff_high - 256));
            if (eff_low < eff_high) {
                env.set_int("LLAMA_MOE_CHUNK_SHRINK_LOW_MB", eff_low);
            }
        } else if (has_low && !has_high) {
            eff_low  = mobiinfer::android_env_get_int_bounded("LLAMA_MOE_CHUNK_SHRINK_LOW_MB", wm.shrink_low_mb, 1, 65536);
            eff_high = std::max<int32_t>(wm.grow_high_mb, std::min<int32_t>(65536, eff_low + 256));
            env.set_int("LLAMA_MOE_CHUNK_GROW_HIGH_MB", eff_high);
        } else {
            eff_low  = mobiinfer::android_env_get_int_bounded("LLAMA_MOE_CHUNK_SHRINK_LOW_MB", wm.shrink_low_mb, 1, 65536);
            eff_high = mobiinfer::android_env_get_int_bounded("LLAMA_MOE_CHUNK_GROW_HIGH_MB",  wm.grow_high_mb,  1, 65536);
        }
        LOGi("MoE runtime: chunk_paging watermarks: shrink_low=%dMB grow_high=%dMB (ram_gb=%.1f kv_streaming=%d)",
             (int) eff_low, (int) eff_high, phys_bytes / (1024.0 * 1024.0 * 1024.0),
             probe.kv_streaming ? 1 : 0);
    } else {
        shared_pf_dec_pool_on = false;
    }
    impl->memory_probe.shared_pf_dec_pool = shared_pf_dec_pool_on;
    if (shared_pf_dec_pool_on) {
        env.set("LLAMA_MOE_SHARED_PF_DEC_POOL", "1");
    } else {
        env.unset("LLAMA_MOE_SHARED_PF_DEC_POOL");
    }
    const int ec_cap = (chunk_paging_on && plan.elastic_compute_cap > 0 && p.n_ubatch > plan.elastic_compute_cap)
        ? plan.elastic_compute_cap
        : 0;
    if (ec_cap > 0) {
        env.set_int("LLAMA_ELASTIC_COMPUTE_UBATCH", ec_cap);
        LOGi("MoE runtime: elastic HTP compute buffer enabled (resident_cap=%d, burst_ubatch=%d)", ec_cap, p.n_ubatch);
    } else {
        env.unset("LLAMA_ELASTIC_COMPUTE_UBATCH");
    }
    if (impl->dspark && !mtp_self && !resolved_draft_path.empty()) {
        mobiinfer::DraftDefaultsInput dft_in{};
        dft_in.is_dflash   = (spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH);
        dft_in.is_dspark   = (spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK);
        dft_in.is_dspine   = (spec_type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE);
        dft_in.qwen4       = qwen4;
        dft_in.qwen35      = qwen35;
        dft_in.minicpm5    = is_minicpm5;
        dft_in.sage        = sage;
        dft_in.is_q2k_layer = is_q2k_layer;
        dft_in.cache_slots = physical_cache_slots;
        const float auto_p_min = mobiinfer::default_draft_p_min(dft_in);
        const float eff_p_min  = mobiinfer::resolve_draft_p_min(cfg_draft_p_min, auto_p_min);
        if (eff_p_min != p.speculative.draft.p_min) {
            p.speculative.draft.p_min = eff_p_min;
            LOGi("MoE runtime: auto draft_p_min=%.2f (cache_slots=%d)",
                 p.speculative.draft.p_min, physical_cache_slots);
        }
        LOGi("MoE runtime: draft = %s (n_max=%d p_min=%.2f ddtree=%d rows=%d temp=%.2f top_k=%d)",
             resolved_draft_path.c_str(), p.speculative.draft.n_max, p.speculative.draft.p_min,
             eff_ddtree.enabled ? 1 : 0, eff_ddtree.effective_max_rows(),
             (double) eff_ddtree.effective_temp(), eff_ddtree.effective_top_k());
        if (eff_ddtree.enabled && qwen4 &&
            eff_ddtree.effective_max_rows() - 1 > p.speculative.draft.n_max) {
            LOGw("MoE runtime: DDTree max_rows=%d exceeds draft n_max+1=%d (RS ring depth); "
                 "DDTree will fall back to linear verification unless LLAMA_QWEN4_RS >= %d",
                 eff_ddtree.effective_max_rows(), p.speculative.draft.n_max + 1,
                 eff_ddtree.effective_max_rows() - 1);
        }
    }
    if (baseless_pool_on) {
        // READY/REFRESH slot-manager is incompatible with baseless direct pool;
        // force both off cleanly instead of crashing at init.
        // Note: chunk_paging now supports READY=1 / REFRESH=1 via sparse backed
        // slot ranges in slot_manager.
        if (impl->ready || impl->refresh) {
            LOGi("MoE runtime: forcing READY=0 REFRESH=0 (baseless_pool=1)");
            impl->ready = 0;
            impl->refresh = 0;
        }
        if (cfg_prefill_banks > 1) {
            LOGi("MoE runtime: forcing single prefill bank for baseless_pool=1 (was %d)",
                 cfg_prefill_banks);
            cfg_prefill_banks = 1;
            cfg_prefill_prefetch = 0;
            cfg_prefill_dec_ram_hit = 0;
            cfg_prefill_split = 0;
        }
    } else if (chunk_paging_on && !config_had_prefill_banks && cfg_prefill_banks > 1 && plan.prefill_banks <= 1) {
        // Under dynamic_window/chunk_paging, prefill banks cannot phase-reuse the decode pool.
        // Only downgrade when moe_plan_memory() did not explicitly budget 2 banks for this tier.
        LOGi("MoE runtime: using single prefill bank for chunk_paging=1 (was %d, saves 252 MiB)",
             cfg_prefill_banks);
        cfg_prefill_banks = 1;
        cfg_prefill_prefetch = 0;
        cfg_prefill_split = 0;
    }
    // Must be set before server_context::load_model(): the model captures the
    // dynamic-window mode once and allocates its own arena on that basis.
    if (dynamic_window) {
        env.set("LLAMA_MOE_DYNAMIC_WINDOW", "1");
    } else {
        env.unset("LLAMA_MOE_DYNAMIC_WINDOW");
    }
    env.set_int("LLAMA_MOE_DECODE_WINDOW", impl->cache_slots);
    env.set_bool("LLAMA_MOE_PHASE_REUSE", phase_reuse);
    // Optional per-layer decode windows ("llama,windows" style: "0:16,1:19,...").
    // Overrides the uniform DECODE_WINDOW above; needed to reallocate the same
    // RAM across layers (dispersed early layers need bigger windows than
    // concentrated late layers).
    const bool allow_default_lw = mobiinfer::android_env_leading_one("LLAMA_MOE_DEFAULT_LAYER_WINDOWS");
    impl->custom_layer_windows = layer_windows.custom();
    const std::string resolved_layer_windows = layer_windows.resolve(
            qwen4_q2k_16g, benchmark_cache_slots, config_had_prefetch,
            impl->cache_slots, prefetch, n_htp, allow_default_lw);
    if (mobiinfer::apply_layer_windows(env, resolved_layer_windows, chunk_paging_on)) {
        LOGi("MoE runtime: layer windows: %s (cache=%d prefetch=%d n_htp=%d)",
             impl->custom_layer_windows ? "custom" : "qwen4-16g-nonuniform",
             impl->cache_slots, prefetch, n_htp);
    }
    // Optional static hot-expert table (one layer per line, expert ids).
    // Default LLAMA_MOE_PREWARM_PIN=0 so prewarm warms the initial window
    // without permanently pinning slots against LRU eviction across language
    // or domain shifts (unless overridden by env or prewarm_pin debug property).
    // Relative paths resolve against the model directory.
    if (!cfg_prewarm.empty()) {
        const std::string p = cfg_prewarm.front() == '/'
                ? cfg_prewarm : impl->directory + "/" + cfg_prewarm;
        env.set("LLAMA_MOE_PREWARM", p);
    } else {
        env.unset("LLAMA_MOE_PREWARM");
    }
    env.set_if_unset("LLAMA_MOE_PREWARM_PIN", "0");
    apply_debug_env_override(env, mobiinfer::prop_keys::kPrewarmPin, "LLAMA_MOE_PREWARM_PIN");
    // Scheme A: synchronous empty-slot pre-fill at model load (prioritizing static
    // prewarm -> persisted hot-expert history -> sequential 0..n_expert-1, PIN=0 so
    // normal LRU/LRFU evicts cleanly on domain shifts). Default ON in Android App.
    if (has_cfg_prewarm_fill_empty) {
        env.set_bool("LLAMA_MOE_PREWARM_FILL_EMPTY", cfg_prewarm_fill_empty);
    } else {
        env.set_if_unset("LLAMA_MOE_PREWARM_FILL_EMPTY", "1");
    }
    apply_debug_env_override(env, mobiinfer::prop_keys::kPrewarmFillEmpty, "LLAMA_MOE_PREWARM_FILL_EMPTY");
    if (has_cfg_hot_cache_path) {
        std::string lower_hc = cfg_hot_cache_path;
        std::transform(lower_hc.begin(), lower_hc.end(), lower_hc.begin(),
                       [](unsigned char c) { return (char) std::tolower(c); });
        if (lower_hc.empty() || lower_hc == "0" || lower_hc == "false" ||
            lower_hc == "off" || lower_hc == "no" || lower_hc == "none") {
            env.set("LLAMA_MOE_HOT_CACHE_PATH", "off");
        } else {
            const std::string resolved_hc = cfg_hot_cache_path.front() == '/'
                    ? cfg_hot_cache_path : impl->directory + "/" + cfg_hot_cache_path;
            env.set("LLAMA_MOE_HOT_CACHE_PATH", resolved_hc);
        }
    } else if (!mobiinfer::android_env_is_set("LLAMA_MOE_HOT_CACHE_PATH")) {
        if (access(impl->directory.c_str(), W_OK) == 0) {
            const std::string model_stem = std::filesystem::path(model).stem().string();
            const std::string hc_filename = (!model_stem.empty() && model_stem != "." && model_stem != "..")
                    ? (model_stem + ".moe_hot_experts.v1.prewarm")
                    : std::string("moe_hot_experts.v1.prewarm");
            env.set("LLAMA_MOE_HOT_CACHE_PATH", impl->directory + "/" + hc_filename);
        }
    }
    apply_debug_env_override(env, mobiinfer::prop_keys::kHotCachePath, "LLAMA_MOE_HOT_CACHE_PATH");
    env.set_int("LLAMA_MOE_IO_THREADS", io_threads);
    env.set_bool("LLAMA_MOE_LOOKAHEAD_PREFETCH", prefetch > 0);
    env.set_int("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH", prefetch);
    // bench v3 default (fastest arm, 2026-11-10): H2/Q4/MAX_ROWS 8,
    // IO8/W80/P8, READY=1/REFRESH=1 (bench measured 21.9 t/s). Human asked
    // the App default to match the bench default, so enable the ready/refresh
    // pair here; it needs READY=1, H2, prefetch/read>0, window/depth>0 and
    // bank>=2*depth+8, all of which hold for the defaults above.
    env.set_int("LLAMA_MOE_LOOKAHEAD_HORIZON", cfg_lookahead_horizon);
    env.set_bool("LLAMA_Q4_HC_FUSED", cfg_hc_fused != 0);
    env.set_int("LLAMA_Q4_HC_GROUP_NORM", cfg_hc_group_norm);
    env.set("LLAMA_MOE_PREFETCH_QUEUE", "4");
    env.set_int("LLAMA_MOE_WINDOW_MAX_ROWS", chunk_paging_on ? verify_rows : 8);
    env.set_bool("LLAMA_MOE_EXPERT_READY", impl->ready != 0);
    env.set_bool("LLAMA_MOE_PREFETCH_REFRESH", impl->refresh != 0);
    LOGi("MoE runtime: expert configuration: cache=%d prefetch=%d io_threads=%d dynamic_window=%d baseless=%d chunk_paging=%d",
         impl->cache_slots, prefetch, io_threads, dynamic_window ? 1 : 0,
         baseless_pool_on ? 1 : 0, chunk_paging_on ? 1 : 0);
    if (mobiinfer::android_env_is_one("LLAMA_Q4_TRACE")) {
        const auto ms=std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        nlohmann::json config={{"version",1},{"cache_slots",impl->cache_slots},{"prefetch",prefetch},
            {"io_threads",io_threads},{"ready",impl->ready},{"refresh",impl->refresh},{"configured_ms",ms},{"complete",true}};
        const std::string files_dir = mobiinfer::pressure_controller().get_files_dir();
        if (files_dir.empty()) {
            LOG_WRN("MoE trace output skipped because Context.filesDir was not injected");
        } else {
            const std::string trace_cfg_path = files_dir + "/q4-expert-config.json";
            std::ofstream config_file(trace_cfg_path, std::ios::trunc);
            config_file << config.dump() << "\n";config_file.close();
            if (!config_file)throw std::runtime_error("failed to persist traced expert configuration");
        }
    }
    env.set_int("LLAMA_MOE_PREFILL_WARM_ROWS", cfg_prefill_warm_rows);
    if (cfg_prefill_warm_rank_first) {
        env.set("LLAMA_MOE_PREFILL_WARM_RANK_FIRST", "1");
    } else {
        env.unset("LLAMA_MOE_PREFILL_WARM_RANK_FIRST");
    }
    if (cfg_prefill_warm_threads > 0) {
        env.set_int("LLAMA_MOE_PREFILL_WARM_THREADS", cfg_prefill_warm_threads);
    } else {
        env.unset("LLAMA_MOE_PREFILL_WARM_THREADS");
    }
    if (cfg_prefill_warm_pace_us > 0) {
        env.set_int("LLAMA_MOE_PREFILL_WARM_PACE_US", cfg_prefill_warm_pace_us);
    } else {
        env.unset("LLAMA_MOE_PREFILL_WARM_PACE_US");
    }
    if (cfg_mm_dense_hvx_max_rows >= 0) {
        env.set_int("GGML_HEXAGON_MM_DENSE_HVX_MAX_ROWS", cfg_mm_dense_hvx_max_rows);
    } else {
        env.unset("GGML_HEXAGON_MM_DENSE_HVX_MAX_ROWS");
    }
    if (cfg_moe_hvx_first_max_nrows >= 4) {
        env.set_int("GGML_HEXAGON_MOE_HVX_FIRST_MAX_NROWS", cfg_moe_hvx_first_max_nrows);
    } else {
        env.unset("GGML_HEXAGON_MOE_HVX_FIRST_MAX_NROWS");
    }
    impl->min_quant_group_layers = min_quant_group_layers;
    impl->auto_prefill_banks_eligible =
        !config_had_prefill_banks && !impl->custom_layer_windows &&
        prefill_accel_arch && !low_vmem &&
        phase_reuse && !dynamic_window && !chunk_paging_on && !baseless_pool_on &&
        n_htp == 1 && probe.n_expert > 0 && min_quant_group_layers > 0;
    const int resolved_prefill_banks =
        impl->resolve_auto_prefill_banks(cfg_prefill_banks, impl->cache_slots + prefetch);
    if (resolved_prefill_banks != cfg_prefill_banks) {
        cfg_prefill_banks = resolved_prefill_banks;
        LOGi("MoE runtime: enabling %d-bank phase-reuse prefill prefetch for arch=%s "
             "(W=%d, min_group_layers=%d, 0 extra RAM)",
             cfg_prefill_banks, expert_arch.empty() ? "qwen4" : expert_arch.c_str(),
             impl->cache_slots + prefetch, min_quant_group_layers);
    }
    if (static_qwen3 && !mobiinfer::qwen3_static_fits(
            probe, plan, impl->cache_slots + prefetch, benchmark_bank, cfg_prefill_banks)) {
        throw std::runtime_error("Out of memory: static Qwen3 weights, KV and expert window exceed budget");
    }
    impl->custom_prefill_banks_override = config_had_prefill_banks;
    impl->prefill_banks = cfg_prefill_banks;
    env.set_int("LLAMA_MOE_PREFILL_BANKS", cfg_prefill_banks);
    env.set_bool("LLAMA_MOE_PREFILL_PREFETCH", cfg_prefill_prefetch != 0);
    if (cfg_merge_reads >= 0) {
        env.set_int("LLAMA_MOE_MERGE_READS", cfg_merge_reads);
    } else {
        env.unset("LLAMA_MOE_MERGE_READS");
    }
    if (cfg_merge_max_experts > 0) {
        env.set_int("LLAMA_MOE_MERGE_MAX_EXPERTS", cfg_merge_max_experts);
    } else {
        env.unset("LLAMA_MOE_MERGE_MAX_EXPERTS");
    }
    if (config_had_prefill_prefetch_topk && cfg_prefill_prefetch_topk > 0) {
        env.set_int("LLAMA_MOE_PREFILL_PREFETCH_TOPK", cfg_prefill_prefetch_topk);
    } else {
        env.unset("LLAMA_MOE_PREFILL_PREFETCH_TOPK");
    }
    if (config_had_prefill_prefetch_all_rows) {
        mobiinfer::apply_prefetch_all_rows(env, cfg_prefill_prefetch_all_rows);
    } else {
        env.unset("LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS");
    }
    env.set_bool("LLAMA_MOE_PREFILL_DEC_RAM_HIT", cfg_prefill_dec_ram_hit != 0);
    env.set_int("LLAMA_MOE_PREFILL_SPLIT", cfg_prefill_split);
    env.set_bool("GGML_HEXAGON_MOE_HMX_PIPELINE", cfg_moe_hmx_pipeline != 0);
    env.set_bool("LLAMA_Q4_DFLASH_SEL_CPU", cfg_dflash_sel_cpu != 0);
    env.set("LLAMA_MOE_PREFETCH_MAX_ROWS", "8");
    if (mobiinfer::should_default_decode_split_io_overlap(
            qwen4, n_htp, impl->cache_slots, probe.n_expert, prefetch)) {
        env.set_if_unset("LLAMA_MOE_DECODE_SPLIT_OVERLAP", "1");
        env.set_if_unset("LLAMA_MOE_DSP_SLOT_MAP_STAGE2", "0");
        env.set_if_unset("LLAMA_MOE_IO_SUBEXPERT_SPLIT", "2");
        env.set_if_unset("LLAMA_MOE_IO_CHUNK_STEAL", "2");
    } else if (mobiinfer::should_default_hybrid_stage2_overlap(
            qwen4, n_htp, impl->cache_slots, probe.n_expert, prefetch)) {
        env.set_if_unset("LLAMA_MOE_DSP_SLOT_MAP_STAGE2", "1");
        env.set_if_unset("LLAMA_MOE_DSP_STAGE2_STREAK", "2");
        env.set_if_unset("LLAMA_MOE_DSP_STAGE2_WARM_PROMOTE", "0");
        env.set_if_unset("LLAMA_MOE_IO_SUBEXPERT_SPLIT", "2");
        env.set_if_unset("LLAMA_MOE_IO_CHUNK_STEAL", "2");
    }
    env.set("LLAMA_MOE_PREFILL_SORT_READS", "1");
    env.set("MB_MEDIA_EMBD_BATCH", "1");
    env.set("LLAMA_DSPARK_MEDIA_FEATURES", "1");
    env.set("LLAMA_DSPARK_TARGET_POSITIONS", "1");
    if (unload_after_encode) {
        env.set_if_unset("MOBI_MMPROJ_UNLOAD_AFTER_ENCODE", "1");
    }
}

MoeRuntime::~MoeRuntime() {
    // Stop and join the loopback HTTP server first so every in-flight request
    // drains and cancels cleanly before server_context terminates.
    impl->cancel_requested.store(true, std::memory_order_release);
    if (impl->server) impl->server->wakeup();
    stopLocalApi();
    impl->stop_boot_pacer();
    // Disarm pressure first (waking any waiter) and stop the decode owner
    // before unregistering the callback or restoring runtime-managed env vars.
    auto & pressure = mobiinfer::pressure_controller();
    pressure.set_elastic(false);
    pressure.set_kv_paged(false);
    pressure.set_kv_streaming_pinned(false);
    impl->reader.reset();
    if (impl->server) {
        impl->server->terminate();
    }
    if (impl->worker.joinable()) impl->worker.join();
    if (impl->server) {
        impl->server->set_moe_pressure_owner_cb(nullptr);
    }
    const bool released_moe = impl->is_moe && impl->server != nullptr;
    impl->reset_server_safely();
    if (released_moe) last_moe_release_ms.store(ggml_time_ms(), std::memory_order_relaxed);
    impl->env_guard.restore();
}

bool MoeRuntime::Impl::apply_vision_memory_budget(
        const char * reason,
        bool require_known_mmproj_bytes,
        MoeMemoryProbe & out_probe,
        MoeMemoryPlan & out_plan) {
    if (!is_moe || custom_cache_override || custom_prefetch_override) {
        return false;
    }
    if (require_known_mmproj_bytes && memory_probe.mmproj_bytes <= 0) {
        return false;
    }
    out_probe = memory_probe;
    if (!require_known_mmproj_bytes && out_probe.mmproj_bytes <= 0 && !vision_path.empty()) {
        std::error_code ec;
        const auto mm_sz = std::filesystem::file_size(vision_path, ec);
        if (!ec && mm_sz > 0) {
            out_probe.mmproj_bytes = (int64_t) mm_sz;
        }
    }
    out_probe.eager_mmproj = true;
    out_plan = moe_plan_memory(out_probe);
    int vcache = out_plan.cache_slots;
    int vpref = out_plan.prefetch;
    const int min_vcache = std::min(std::max(1, out_plan.n_expert), std::max(8, out_plan.n_expert_used));
    chunk_paging_active = apply_planned_window_envs(
        env_guard, vcache, vpref, out_plan.chunk, chunk_paging_active,
        custom_chunk_slots_override, custom_k8_backings_override,
        custom_budget_chunks_override, min_vcache);
    if (out_plan.shared_pf_dec_pool && chunk_paging_active) {
        env_guard.set("LLAMA_MOE_SHARED_PF_DEC_POOL", "1");
    } else {
        env_guard.unset("LLAMA_MOE_SHARED_PF_DEC_POOL");
    }
    cache_slots = vcache;
    prefetch = vpref;
    if (!custom_ubatch_override && out_plan.ubatch > 0 && out_plan.ubatch != params.n_ubatch) {
        const int min_ubatch = std::max(1, params.speculative.draft.n_max + 1);
        const int max_ubatch = std::max(min_ubatch, std::max(params.n_batch, out_plan.batch));
        const int vubatch = std::clamp(out_plan.ubatch, min_ubatch, max_ubatch);
        params.n_ubatch = vubatch;
        if (out_plan.batch > 0) {
            params.n_batch = std::max(vubatch, out_plan.batch);
        }
        params.prefill_short_batch = (vubatch >= 128 && (vubatch == 1024 || elastic_active))
            ? (vubatch / 2)
            : 0;
        LOGi("MoE runtime: %s updated n_ubatch=%d n_batch=%d prefill_short_batch=%d",
             reason, params.n_ubatch, params.n_batch, params.prefill_short_batch);
    }
    const int resize_ec_cap = (chunk_paging_active && out_plan.elastic_compute_cap > 0 && params.n_ubatch > out_plan.elastic_compute_cap)
        ? out_plan.elastic_compute_cap
        : 0;
    if (resize_ec_cap > 0) {
        env_guard.set_int("LLAMA_ELASTIC_COMPUTE_UBATCH", resize_ec_cap);
    } else {
        env_guard.unset("LLAMA_ELASTIC_COMPUTE_UBATCH");
    }
    if (!custom_prefill_banks_override) {
        const int vbanks = auto_prefill_banks_eligible
            ? resolve_auto_prefill_banks(out_plan.prefill_banks, cache_slots + prefetch)
            : out_plan.prefill_banks;
        if (vbanks != prefill_banks) {
            prefill_banks = vbanks;
            env_guard.set_int("LLAMA_MOE_PREFILL_BANKS", vbanks);
            if (vbanks <= 1) {
                env_guard.set("LLAMA_MOE_PREFILL_PREFETCH", "0");
            }
            LOGi("MoE runtime: %s updated LLAMA_MOE_PREFILL_BANKS=%d (W=%d, min_group_layers=%d)",
                 reason, vbanks, cache_slots + prefetch, min_quant_group_layers);
        }
    }
    if (prefetch <= 0 && refresh) {
        refresh = 0;
        env_guard.set("LLAMA_MOE_PREFETCH_REFRESH", "0");
    }
    mobiinfer::reset_vision_layer_windows(env_guard, custom_layer_windows);
    return true;
}

void MoeRuntime::setVisionPath(const std::string & path) {
    impl->vision_path = path;
    std::error_code ec;
    const auto mm_sz = std::filesystem::file_size(path, ec);
    if (!ec && mm_sz > 0) {
        impl->memory_probe.mmproj_bytes = (int64_t) mm_sz;
    }
    if (impl->benchmark_eager_mmproj) {
        impl->params.mmproj.path = path;
        MoeMemoryProbe vp{};
        MoeMemoryPlan vplan{};
        if (impl->apply_vision_memory_budget("eager mmproj", /*require_known_mmproj_bytes=*/true, vp, vplan)) {
            LOGi("MoE runtime: eager mmproj plan (%.1f MiB): W=%d (cache=%d + prefetch=%d) K=%d cs=%d",
                 vp.mmproj_bytes / (1024.0 * 1024.0), impl->cache_slots + impl->prefetch,
                 impl->cache_slots, impl->prefetch, vplan.chunk.k, vplan.chunk.chunk_slots);
        }
    }
}

void MoeRuntime::setSessionKvSnapshotStore(
        std::shared_ptr<llama_kv_snapshot_store> store,
        std::shared_ptr<std::atomic<bool>>       enabled_flag,
        uint32_t                                 min_tokens) {
    std::shared_ptr<llama_kv_snapshot_store> old_store;
    std::shared_ptr<std::atomic<bool>>       old_flag;
    bool attached_live = false;
    bool enabled_now   = false;
    bool store_open    = false;
    uint64_t max_mib   = 0;
    size_t entry_count = 0;
    {
        std::lock_guard<std::mutex> lock(impl->kv_snapshot_mtx);
        old_store = std::move(impl->session_kv_snapshot_store);
        old_flag  = std::move(impl->session_kv_snapshot_enabled_flag);
        impl->session_kv_snapshot_store        = std::move(store);
        impl->session_kv_snapshot_enabled_flag = std::move(enabled_flag);
        impl->session_kv_snapshot_min_tokens   = min_tokens;
        enabled_now = impl->session_kv_snapshot_enabled_flag &&
            impl->session_kv_snapshot_enabled_flag->load(std::memory_order_acquire);
        store_open = impl->session_kv_snapshot_store && impl->session_kv_snapshot_store->is_open();
        if (store_open) {
            const auto st = impl->session_kv_snapshot_store->stats();
            max_mib = st.max_bytes / (1024ULL * 1024ULL);
            entry_count = st.entry_count;
        }
        if (impl->kv_snap_server) {
            impl->kv_snap_server->set_kv_snapshot_store(
                impl->session_kv_snapshot_store,
                impl->session_kv_snapshot_enabled_flag,
                impl->session_kv_snapshot_min_tokens);
            attached_live = true;
        }
    }
    if (attached_live) {
        LOGi("[kv-snapshot] attached: enabled=%d store_open=%d attached_live=1 min_tokens=%u max_mib=%llu entries=%zu",
             enabled_now ? 1 : 0, store_open ? 1 : 0,
             min_tokens, (unsigned long long) max_mib, entry_count);
    } else {
        LOGd("[kv-snapshot] staged: enabled=%d store_open=%d attached_live=0 min_tokens=%u max_mib=%llu entries=%zu",
             enabled_now ? 1 : 0, store_open ? 1 : 0,
             min_tokens, (unsigned long long) max_mib, entry_count);
    }
}

void MoeRuntime::invalidateKvSnapPreload() {
    impl->slot_external_seq.fetch_add(1, std::memory_order_acq_rel);
}

bool MoeRuntime::start() {
    impl->last_error.clear();
    common_log_set_file(common_log_main(), (impl->directory + "/runtime.log").c_str());
    common_log_set_timestamps(common_log_main(), true);
    // Avoid starting a retry late in LlamaEngine's 120s prepare window.
    // These admission limits do not interrupt a synchronous model load.
    constexpr int64_t kStartRetryBudgetMs  = 60'000;
    constexpr int64_t kStartMaxEstimatedMs = 95'000;
    using steady_clock = std::chrono::steady_clock;
    const auto start_tp = steady_clock::now();
    const auto elapsed_ms_since = [](steady_clock::time_point since) -> int64_t {
        return std::chrono::duration_cast<std::chrono::milliseconds>(steady_clock::now() - since).count();
    };

    const bool initial_dspark = impl->dspark;
    const bool initial_vision_htp = impl->vision_htp.load(std::memory_order_acquire);
    const bool has_mmproj = !impl->params.mmproj.path.empty();
    int attempts = 0;
    bool retry_budget_exceeded = false;
    std::string skipped_retry_reason;

    auto run_attempt = [&]() -> std::pair<bool, int64_t> {
        ++attempts;
        const auto attempt_tp = steady_clock::now();
        impl->server = std::make_unique<server_context>();
        if (!impl->params.moe_experts.empty() && impl->params.n_ctx_checkpoints > 0) {
            const auto & probe = impl->memory_probe;
            const auto wm = mobiinfer::resolve_default_chunk_watermarks(probe.phys_ram_bytes, probe.kv_streaming);
            const int32_t reserve = impl->chunk_paging_active
                ? mobiinfer::android_env_get_int_bounded("LLAMA_MOE_CHUNK_SHRINK_LOW_MB", wm.shrink_low_mb, 1, 65536)
                : wm.shrink_low_mb;
            impl->server->set_checkpoint_budget_cb([reserve]() {
                return mobiinfer::prompt_checkpoint_budget_bytes(mobiinfer::read_proc_mem_available_mb(), reserve);
            });
        }
        impl->server->set_kv_diag_log_cb([](const char * line) {
            if (line && line[0] != '\0') {
                LOGi("%s", line);
            }
        });
        {
            bool enabled_now   = false;
            bool store_open    = false;
            uint32_t min_tok   = k_llama_kv_snapshot_default_min_tokens;
            uint64_t max_mib   = 0;
            size_t entry_count = 0;
            bool attached      = false;
            {
                std::lock_guard<std::mutex> lock(impl->kv_snapshot_mtx);
                impl->kv_snap_server = impl->server.get();
                if (impl->session_kv_snapshot_store || impl->session_kv_snapshot_enabled_flag) {
                    impl->kv_snap_server->set_kv_snapshot_store(
                        impl->session_kv_snapshot_store,
                        impl->session_kv_snapshot_enabled_flag,
                        impl->session_kv_snapshot_min_tokens);
                    attached = true;
                    enabled_now = impl->session_kv_snapshot_enabled_flag &&
                        impl->session_kv_snapshot_enabled_flag->load(std::memory_order_acquire);
                    store_open = impl->session_kv_snapshot_store && impl->session_kv_snapshot_store->is_open();
                    min_tok = impl->session_kv_snapshot_min_tokens;
                    if (store_open) {
                        const auto st = impl->session_kv_snapshot_store->stats();
                        max_mib = st.max_bytes / (1024ULL * 1024ULL);
                        entry_count = st.entry_count;
                    }
                }
            }
            if (attached) {
                LOGi("[kv-snapshot] attached: enabled=%d store_open=%d attached_live=1 min_tokens=%u max_mib=%llu entries=%zu",
                     enabled_now ? 1 : 0, store_open ? 1 : 0,
                     min_tok, (unsigned long long) max_mib, entry_count);
            }
        }
        const auto mmproj_retry_until = impl->vision_htp.load(std::memory_order_acquire)
            ? start_tp + std::chrono::milliseconds(kStartRetryBudgetMs)
            : steady_clock::time_point{};
        impl->params.enable_reasoning =
            impl->thinking.load(std::memory_order_acquire) ? -1 : 0;
        impl->apply_server_baseline_sampling(impl->params.sampling);
        const bool ok = impl->server->load_model(impl->params, mmproj_retry_until);
        if (ok && has_mmproj) {
            impl->vision_htp.store(impl->params.mmproj_use_gpu, std::memory_order_release);
        }
        return { ok, elapsed_ms_since(attempt_tp) };
    };

    auto within_retry_budget = [&](int64_t last_attempt_ms, const char * label) -> bool {
        const int64_t total_ms = elapsed_ms_since(start_tp);
        if (total_ms >= kStartRetryBudgetMs || total_ms + last_attempt_ms > kStartMaxEstimatedMs) {
            retry_budget_exceeded = true;
            skipped_retry_reason = label;
            LOGw("MoE runtime: skipping %s retry (elapsed=%lldms, last_attempt=%lldms, budget=%lldms/%lldms)",
                 label, (long long) total_ms, (long long) last_attempt_ms,
                 (long long) kStartRetryBudgetMs, (long long) kStartMaxEstimatedMs);
            return false;
        }
        return true;
    };

    LOGi("MoE runtime: mmproj: %s", has_mmproj ? "loading" : "deferred until image input");
    LOGi("MoE runtime: vision=%s dspark=%d bank=%d batch=%d ubatch=%d n_max=%d budget=%dMB cache=%d image_tokens=%d..%d temp=0 seed=42",
         impl->vision_htp.load(std::memory_order_acquire) ? "HTP" : "CPU", impl->dspark, impl->params.moe_slot_bank,
         impl->params.n_batch, impl->params.n_ubatch, impl->params.speculative.draft.n_max,
         impl->memory_budget_mb, impl->cache_slots, impl->params.image_min_tokens,
         impl->params.image_max_tokens);
    auto [loaded, last_attempt_ms] = run_attempt();
    if (!loaded && impl->dspark && !impl->server->mmproj_load_failed() &&
        within_retry_budget(last_attempt_ms, "no-draft")) {
        LOGw("MoE runtime: model initialization failed with speculative decoding enabled; "
             "retrying without it (see preceding loader errors for cause)");
        impl->reset_server_safely();
        impl->dspark = false;
        impl->params.speculative.types.clear();
        impl->params.speculative.draft.mparams.path.clear();
        impl->draft_file_size = 0;
        impl->draft_file_mtime_ns = 0;
        std::tie(loaded, last_attempt_ms) = run_attempt();
    }
    if (!loaded && !impl->is_moe && impl->backend_code == "vulkan" &&
        !impl->server->mmproj_load_failed() &&
        within_retry_budget(last_attempt_ms, "cpu-fallback")) {
        LOGw("Dense server runtime: Vulkan model load failed; retrying on CPU fallback");
        impl->reset_server_safely();
        impl->backend_code = "cpu";
        impl->params.devices = {nullptr};
        impl->params.n_gpu_layers = 0;
        impl->params.mmproj_use_gpu = false;
        impl->vision_htp.store(false, std::memory_order_release);
        impl->env_guard.unset("MTMD_BACKEND_DEVICE");
        std::tie(loaded, last_attempt_ms) = run_attempt();
    }
    if (!loaded) {
        impl->reset_server_safely();
        const int64_t total_ms = elapsed_ms_since(start_tp);
        const char * init_vis  = !has_mmproj ? "none" : (initial_vision_htp ? "HTP" : "CPU");
        const char * final_vis = !has_mmproj ? "none" : (impl->vision_htp.load(std::memory_order_acquire) ? "HTP" : "CPU");
        std::ostringstream oss;
        oss << "server_context::load_model failed (model="
            << std::filesystem::path(impl->params.model.path).filename().string()
            << ", budget=" << impl->memory_budget_mb << "MB"
            << ", cache=" << impl->cache_slots
            << ", vision=" << init_vis;
        if (std::strcmp(init_vis, final_vis) != 0) {
            oss << "->" << final_vis;
        }
        oss << ", dspark=" << (initial_dspark ? 1 : 0);
        if (initial_dspark != impl->dspark) {
            oss << "->" << (impl->dspark ? 1 : 0);
        }
        oss << ", attempts=" << attempts
            << ", elapsed=" << (total_ms / 1000) << "." << ((total_ms % 1000) / 100) << "s";
        if (retry_budget_exceeded) {
            oss << ", retry_budget_exceeded=" << skipped_retry_reason;
        }
        oss << ")";
        impl->last_error = oss.str();
        LOGe("MoE runtime: %s", impl->last_error.c_str());
        impl->env_guard.restore();
        return false;
    }
    impl->vision_loaded.store(!impl->params.mmproj.path.empty(), std::memory_order_release);
    if (!impl->vision_loaded.load(std::memory_order_acquire) && !impl->vision_path.empty()) {
        std::error_code ec;
        const bool readable_file =
            std::filesystem::is_regular_file(impl->vision_path, ec) && !ec &&
            std::filesystem::file_size(impl->vision_path, ec) > 0 && !ec &&
            std::ifstream(impl->vision_path, std::ios::binary).good();
        if (readable_file) {
            server_deferred_mmproj_config deferred{};
            deferred.path                 = impl->vision_path;
            deferred.use_gpu              = impl->vision_htp.load(std::memory_order_acquire);
            // Respect the configured warmup policy even for picker prewarm.
            // With warmup off, the first real image sizes CLIP compute buffers.
            deferred.warmup               = impl->params.warmup;
            deferred.allow_image          = true;
            deferred.allow_audio          = false;
            deferred.image_min_tokens     = impl->params.image_min_tokens;
            deferred.image_max_tokens     = impl->params.image_max_tokens;
            deferred.image_max_slice_nums = impl->params.image_max_slice_nums;
            deferred.unload_after_encode  = impl->unload_mmproj_after_encode;
            deferred.retry_timeout_ms     = kStartRetryBudgetMs;
            const auto projector_mib = [impl_ptr = impl.get()] {
                int64_t mm_bytes = impl_ptr->memory_probe.mmproj_bytes;
                if (mm_bytes <= 0 && !impl_ptr->vision_path.empty()) {
                    std::error_code sz_ec;
                    const auto sz = std::filesystem::file_size(impl_ptr->vision_path, sz_ec);
                    if (!sz_ec && sz > 0) {
                        mm_bytes = (int64_t) sz;
                    }
                }
                return static_cast<int32_t>(std::clamp<int64_t>(
                    (mm_bytes + (1024 * 1024 - 1)) / (1024 * 1024), 256, 2048));
            };
            const bool can_reclaim = impl->elastic_active || impl->kv_paged_active || impl->chunk_paging_active;
            deferred.can_prewarm = [projector_mib, can_reclaim](llama_context * ctx, bool use_cpu) {
                // The full demand path may offload live KV. Optional work can
                // only shrink excess MoE and compute growth on the idle worker.
                const int32_t low_mb = moe_mmproj_low_watermark_mib(projector_mib(), use_cpu);
                return moe_can_prewarm_mmproj(low_mb, ctx && can_reclaim, mobiinfer::read_proc_mem_available_mb,
                    [ctx](int32_t low) { llama_moe_reclaim_growth(ctx, low); });
            };
            deferred.before_load = [projector_mib, can_reclaim](llama_context * ctx, bool is_cpu_fallback) {
                if (!ctx || !can_reclaim) {
                    return;
                }
                const int32_t mm_mb = projector_mib();
                // Reserve headroom for mmproj weights + capped clip warmup compute buffers (~130 MiB)
                // + shared-pf-pool low-memory floor (~944 MiB) + photo picker RAM overhead.
                const int32_t low_mb  = moe_mmproj_low_watermark_mib(mm_mb, is_cpu_fallback);
                const int32_t high_mb = low_mb + 512;
                const int32_t need_mb = mm_mb + 512;
                const int64_t delta = llama_moe_pressure_step(ctx, low_mb, high_mb, need_mb, /*cooldown_ms=*/0);
                if (delta > 0) {
                    LOGi("MoE runtime: lazy mmproj pre-load reclaimed %.1f MiB (cpu_fallback=%d)",
                         delta / (1024.0 * 1024.0), is_cpu_fallback ? 1 : 0);
                }
            };
            deferred.on_loaded = [impl_ptr = impl.get()](bool actual_use_gpu) {
                impl_ptr->vision_htp.store(actual_use_gpu, std::memory_order_release);
                impl_ptr->vision_loaded.store(true, std::memory_order_release);
                impl_ptr->slot_external_seq.fetch_add(1, std::memory_order_acq_rel);
                LOGi("MoE runtime: lazy mmproj ready on demand (vision=%s)",
                     actual_use_gpu ? "HTP" : "CPU");
            };
            deferred.on_unloaded = [impl_ptr = impl.get()]() {
                impl_ptr->vision_loaded.store(false, std::memory_order_release);
                impl_ptr->slot_external_seq.fetch_add(1, std::memory_order_acq_rel);
                LOGi("MoE runtime: deferred mmproj unloaded back to lazy mode");
            };
            impl->server->set_deferred_mmproj(std::move(deferred));
            LOGi("MoE runtime: registered deferred mmproj for Local API (%s)", impl->vision_path.c_str());
        } else {
            LOGw("MoE runtime: deferred mmproj path unreadable, keeping text-only capabilities: %s",
                 impl->vision_path.c_str());
        }
    }
    // Capture this once on the server owner thread, after all load retries.
    const auto & speculation = impl->params.speculative;
    impl->active_draft_family = mobiinfer::active_draft_family(
        impl->dspark, impl->server->get_draft_context() != nullptr, speculation.draft.n_max,
        speculation.types.empty() ? "" : common_speculative_type_to_str(speculation.types.front()),
        speculation.draft.mparams.path);
    llama_context * loaded_ctx = impl->server->get_llama_context();
    auto & pressure = mobiinfer::pressure_controller();
    pressure.apply_kv_offload_dir(loaded_ctx);
    if (impl->kv_streaming_upfront && loaded_ctx) {
        const size_t saved = llama_context_kv_flash_offload(loaded_ctx, /*idle_full_evict=*/false);
        const llama_pressure_stats ps = llama_context_get_pressure_stats(loaded_ctx);
        LOGi("MoE runtime: upfront streaming KV offload for ctx=%d: mode=%d saved=%.2f MiB (%zu bytes)",
             impl->params.n_ctx, (int) ps.kv_offload_mode,
             saved / (1024.0 * 1024.0), saved);
    }
    // Register the worker-thread pressure hook when elastic resize or paged KV
    // is active; default-off (4K non-elastic) has strictly zero callback overhead.
    pressure.set_elastic(impl->elastic_active);
    pressure.set_kv_paged(impl->kv_paged_active);
    pressure.set_kv_streaming_pinned(impl->kv_streaming_upfront);
    impl->server->set_moe_pressure_owner_cb(
            (impl->elastic_active || impl->kv_paged_active) ? &mobiinfer_pressure_owner_cb : nullptr);
    {
        const auto window = moeWindowStats();
        const int64_t ready_ms = elapsed_ms_since(start_tp);
        LOGi("MoE runtime: expert window: ready=%d dynamic_env=%d width=%d window_mib=%.1f "
             "full_mib=%.1f pool_mib=%.1f generation=%llu load_ready_ms=%lld",
             window.has_context ? 1 : 0, window.dynamic_window_env ? 1 : 0, window.width,
             window.window_bytes / 1024.0 / 1024.0, window.full_bytes / 1024.0 / 1024.0,
             window.pool_bytes / 1024.0 / 1024.0, (unsigned long long) window.generation,
             (long long) ready_ms);
    }
    {
        mobiinfer::AndroidEffectiveConfigSummary summary{};
        summary.runtime_mode  = impl->is_moe ? "moe" : "dense-server";
        summary.backend       = impl->backend_code.c_str();
        summary.budget_mb     = impl->memory_budget_mb;
        summary.context_size  = impl->params.n_ctx;
        summary.kv_type_k     = ggml_type_name(impl->params.cache_type_k);
        summary.kv_type_v     = ggml_type_name(impl->params.cache_type_v);
        summary.kv_paged      = impl->kv_paged_active;
        summary.kv_page_size  = impl->params.kv_page_size;
        summary.kv_init_pages = impl->params.kv_paged_init_pages;
        summary.kv_streaming  = impl->kv_streaming_upfront;
        summary.thinking      = impl->thinking.load(std::memory_order_acquire);
        summary.elastic       = impl->elastic_active;
        summary.chunk_paging  = impl->chunk_paging_active;
        summary.cache_slots   = impl->cache_slots;
        summary.prefetch      = impl->prefetch;
        summary.ubatch        = impl->params.n_ubatch;
        summary.draft_n_max   = impl->active_draft_family.empty() ? 0 : speculation.draft.n_max;
        summary.guarded_envs  = impl->env_guard.size();
        LOGi("%s", mobiinfer::format_android_effective_config(summary).c_str());
    }
    impl->worker = std::thread([this] {
#ifdef __ANDROID__
        pthread_setname_np(pthread_self(), "mobiinfer-infer");
        // Resolve on the worker after any Vulkan/HTP fallback. The embedded
        // server has no attached ggml threadpool, so cpuparams.poll alone
        // cannot set libomp's per-thread wait policy.
        const auto cpu_policy = mobiinfer::android_resolve_dense_cpu_thread_policy(
            impl->backend_code, mobiinfer::read_android_cpu_poll_prop());
        const int blocktime_ms = mobiinfer::android_worker_blocktime_ms(
            cpu_policy, !mobiinfer::read_android_kmp_blocktime_prop().empty(),
            mobiinfer::android_env_get("OMP_WAIT_POLICY"));
        const mobiinfer::ScopedOpenmpBlocktime worker_blocktime(
            blocktime_ms > 0, blocktime_ms, 0,
            reinterpret_cast<mobiinfer::ScopedOpenmpBlocktime::SetFn>(dlsym(RTLD_DEFAULT, "kmp_set_blocktime")),
            reinterpret_cast<mobiinfer::ScopedOpenmpBlocktime::GetFn>(dlsym(RTLD_DEFAULT, "kmp_get_blocktime")));
        if (cpu_policy.pin_non_prime) {
            pin_current_thread_non_prime();
        }
#endif
        try {
            impl->server->start_loop();
        } catch (const std::exception & e) {
            impl->fail_worker(e.what());
        } catch (...) {
            impl->fail_worker("Unknown native error");
        }
    });
    impl->kvsnap_fresh_conversation = impl->messages.empty();
    impl->kvsnap_preloaded_key.clear();
    impl->kvsnap_preloaded_prefix.clear();
    {
        std::string rp_path;
        float rp_scale = 0.0f;
        {
            std::lock_guard<std::mutex> lock(impl->residual_proj_mtx);
            rp_path = impl->residual_proj_path;
            rp_scale = impl->residual_proj_scale;
        }
        if (rp_scale > 0.0f && !rp_path.empty()) {
            if (!impl->run_set_residual_proj_sync(rp_path, rp_scale)) {
                LOGw("MoE runtime: persisted residual projection failed on start; continuing with base model");
            }
        }
    }
    if (!impl->vision_loaded) {
        impl->init_kvsnap_store();
    }
    impl->start_boot_pacer_if_needed();
    return true;
}

