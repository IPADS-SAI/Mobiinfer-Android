#include "jni_dense_session.h"

#include "android_env_guard.h"
#include "android_prop_bridge.h"
#include "llama-moe-portable/placement.hpp"
#include "logging.h"
#include "local_api_telemetry.h"
#include "moe_memory.h"
#include "moe_pressure_bridge.h"
#include "moe_probe.h"

#include <algorithm>
#include <cmath>

namespace mobiinfer {

DenseSession::DenseSession(DenseSessionCallbacks callbacks)
    : callbacks_(callbacks) {}

bool DenseSession::has_loaded_state() const {
    return model_ != nullptr || context_ != nullptr || ctx_vision_ != nullptr;
}

int DenseSession::effective_context_size() const {
    return context_ ? static_cast<int>(llama_n_ctx(context_)) : 0;
}

void DenseSession::set_minicpmv_version(int version) {
    minicpmv_version_ = version;
    LOGi("setMinicpmvVersionNative: minicpmv_version set to %d", minicpmv_version_);
}

void DenseSession::set_image_max_slice_nums(int n) {
    image_max_slice_nums_ = n;
    if (ctx_vision_) {
        mtmd_set_image_max_slice_nums(ctx_vision_, image_max_slice_nums_);
        LOGi("setImageMaxSliceNumsNative: image_max_slice_nums set to %d (applied)", image_max_slice_nums_);
    } else {
        LOGi("setImageMaxSliceNumsNative: image_max_slice_nums set to %d (stored)", image_max_slice_nums_);
    }
}

std::pair<int, int> DenseSession::set_image_token_limits(int min_tokens, int max_tokens) {
    image_min_tokens_ = min_tokens;
    image_max_tokens_ = max_tokens;
    int eff_min = image_min_tokens_;
    int eff_max = image_max_tokens_;
    const bool tight_vmem = (callbacks_.get_active_backend() == RuntimeBackend::NPU_HEXAGON) &&
                            callbacks_.tight_htp_vmem();
    if (tight_vmem) {
        eff_max = (eff_max > 0)
            ? std::min(eff_max, kTightVmemImageMaxTokens)
            : kTightVmemImageMaxTokens;
        if (eff_min > eff_max) {
            eff_min = eff_max;
        }
    }
    if (ctx_vision_) {
        mtmd_set_image_token_limits(ctx_vision_, eff_min, eff_max);
    }
    LOGi("setImageTokenLimitsNative: image_tokens=%d..%d (effective=%d..%d, tight_vmem=%d)",
         image_min_tokens_, image_max_tokens_, eff_min, eff_max, tight_vmem ? 1 : 0);
    return { eff_min, eff_max };
}

void DenseSession::set_enable_thinking(bool enable) {
    enable_thinking_ = enable;
}

void DenseSession::configure_cpu_params(llama_model_params & p, bool pure_mmap) {
    p.n_gpu_layers = 0;
    p.devices = cpu_only_devices_;
    p.use_mmap = true;
    if (pure_mmap) {
        // Large standard MoE GGUFs (12-23 GiB) must stay clean file-backed mmap
        // with weight repacking disabled; otherwise CPU_REPACK allocates a full
        // anonymous copy on the heap and triggers Android lmkd OOM kills.
        p.load_mode = LLAMA_LOAD_MODE_MMAP;
        p.use_extra_bufts = false;
        p.no_host = true;
    }
}

// Only direct, oversized standard GGUFs reach this probe. HTP bundles and
// server_context retain their own weight layout, budget and execution policy.
static StandardMoePlan inspect_standard_moe(const std::string & path, uint64_t ram,
                                             size_t vk_free, int context) {
    try {
        constexpr size_t mib = 1024 * 1024;
        portable_moe::ExpertIndex index(path.c_str());
        const int64_t available = read_proc_mem_available_mb();
        StandardMoeConstraints constraints{};
        constraints.hyperos_dmabuf_cap = is_hyperos_dmabuf_capped();
        if (constraints.hyperos_dmabuf_cap) {
            constraints.dmabuf_hard_cap_mib = kHyperOsDmaBufHardCapMib;
        }
        constraints.co_resident = pressure_controller().is_co_resident();
        auto result = plan_standard_moe(ram / mib, available, vk_free / mib,
                                        index.resident_bytes, context, index.max_experts,
                                        index.max_expert_bytes,
                                        portable_moe::ProviderOptions{}.prefetch_limit,
                                        constraints);
        const auto tier_sv = ram_tier_name(result.ram_tier);
        LOGi("Standard MoE: tier=%.*s hyperos_cap=%d co_resident=%d layers=%zu resident=%zuMiB "
             "available=%lldMiB vk_free=%zuMiB context=%d cache=%zuMiB plan=%s",
             static_cast<int>(tier_sv.size()), tier_sv.data(),
             constraints.hyperos_dmabuf_cap ? 1 : 0,
             constraints.co_resident ? 1 : 0,
             index.layers.size(), index.resident_bytes / mib, (long long) available, vk_free / mib,
             context, result.cache_mib, result.vulkan ? "vulkan+cpu" : result.cache_mib ? "cpu" : "mmap");
        return result;
    } catch (const std::exception & e) {
        LOGi("Standard MoE cache unavailable, keeping mmap: %s", e.what());
        return {};
    }
}

int DenseSession::build_backend_load_plan(
        const std::string & model_path,
        bool direct_load,
        int64_t file_size,
        bool is_moe,
        RuntimeBackend active_backend,
        BackendLoadPlan & plan) {
    plan = BackendLoadPlan{};
    plan.active_backend = active_backend;
    const uint64_t phys_ram = static_cast<uint64_t>(std::max<int64_t>(0, read_total_physical_ram_bytes()));
    plan.large_file_mmap = phys_ram > 0 && file_size > 0 &&
        static_cast<uint64_t>(file_size) >= (phys_ram * 50ULL) / 100ULL;

    if (active_backend == RuntimeBackend::NPU_HEXAGON) {
        // v73 shares a narrow IOVA window between weights, KV and scratch.
        const int arch = query_hexagon_arch();
        const bool limit_dense_offload = !is_moe && arch > 0 && arch <= 73;
        plan.model_params.n_gpu_layers = limit_dense_offload ? 16 : 99;
        if (limit_dense_offload) {
            plan.model_params.no_host = true;
        }
        bool dual_htp = is_moe && callbacks_.htp_session_count() > 1;
        plan.devices[0] = ggml_backend_dev_by_name("HTP0");
        plan.devices[1] = dual_htp ? ggml_backend_dev_by_name("HTP1") : nullptr;
        if (!plan.devices[0]) {
            LOGe("Hexagon backend did not expose HTP0");
            callbacks_.set_last_error("Hexagon backend did not expose HTP0");
            return 3;
        }
        if (dual_htp && !plan.devices[1]) {
            LOGw("Requested dual HTP sessions but HTP1 is unavailable; falling back to single HTP0");
            dual_htp = false;
        }
        plan.model_params.devices = plan.devices;
        if (dual_htp) {
            // Two physical CDSP cores available: layer-split the MoE model.
            plan.model_params.split_mode = LLAMA_SPLIT_MODE_LAYER;
            plan.model_params.tensor_split = plan.tensor_split;
        }
    } else if (active_backend == RuntimeBackend::GPU_VULKAN) {
        ggml_backend_dev_t vk0 = find_vulkan_gpu_device();
        size_t free_mem = 0, total_mem = 0;
        if (vk0) {
            ggml_backend_dev_memory(vk0, &free_mem, &total_mem);
        }
        const uint64_t effective_budget = (phys_ram > 0 && free_mem > 0)
            ? std::min<uint64_t>(static_cast<uint64_t>(free_mem), phys_ram)
            : (phys_ram > 0 ? phys_ram : static_cast<uint64_t>(free_mem));
        const bool exceeds_gpu_budget = effective_budget > 0 && file_size > 0 &&
            static_cast<uint64_t>(file_size) >= (effective_budget * 50ULL) / 100ULL;

        if (direct_load && exceeds_gpu_budget) {
            plan.standard_moe = inspect_standard_moe(model_path, phys_ram, free_mem, requested_context_size_);
            // Keep the original mmap decision for non-MoE models.
            if (plan.standard_moe.cache_mib) plan.large_file_mmap = true;
        }
        if (vk0 && plan.standard_moe.vulkan) {
            // Keep expert matrices and large token-indexed tables file-backed.
            // The ordinary graph still owns routing, activation and reduction.
            configure_cpu_params(plan.model_params, true);
            plan.host_weights[0] = {portable_moe::expert_pattern, ggml_backend_cpu_buffer_type()};
            plan.host_weights[1] = {portable_moe::ple_pattern, ggml_backend_cpu_buffer_type()};
            plan.devices[0] = vk0;
            plan.model_params.devices = plan.devices;
            plan.model_params.n_gpu_layers = 999;
            plan.model_params.tensor_buft_overrides = plan.host_weights;
            callbacks_.set_active_backend(RuntimeBackend::GPU_VULKAN,
                std::string("Vulkan GPU (") + ggml_backend_dev_name(vk0) + ") + MoE cache");
        } else if (!vk0 || exceeds_gpu_budget) {
            // Oversized, unrecognized or memory-constrained models stay on mmap.
            configure_cpu_params(plan.model_params, plan.large_file_mmap || exceeds_gpu_budget);
            callbacks_.set_active_backend(
                RuntimeBackend::CPU,
                (plan.large_file_mmap || exceeds_gpu_budget)
                    ? "CPU (ARM KleidiAI, mmap)"
                    : "CPU (ARM KleidiAI)");
            plan.active_backend = RuntimeBackend::CPU;
            LOGi("Large-model CPU mmap dispatch: file=%.2fGiB vk_free=%.2fGiB phys_ram=%.2fGiB -> pure_mmap=%d (bypassing Vulkan unified-memory limit)",
                 file_size / (1024.0 * 1024.0 * 1024.0),
                 free_mem / (1024.0 * 1024.0 * 1024.0),
                 phys_ram / (1024.0 * 1024.0 * 1024.0),
                 (plan.large_file_mmap || exceeds_gpu_budget) ? 1 : 0);
        } else {
            plan.devices[0] = vk0;
            plan.model_params.devices = plan.devices;
            plan.model_params.n_gpu_layers = 99;
            plan.model_params.use_mmap = true;
            LOGi("Vulkan GPU full-offload mode: dev=%s file=%.2fGiB vk_free=%.2fGiB phys_ram=%.2fGiB ngl=%d",
                 ggml_backend_dev_description(vk0),
                 file_size / (1024.0 * 1024.0 * 1024.0),
                 free_mem / (1024.0 * 1024.0 * 1024.0),
                 phys_ram / (1024.0 * 1024.0 * 1024.0),
                 plan.model_params.n_gpu_layers);
        }
    } else {
        // Pure CPU fallback (ARMv8.6 KleidiAI / NEON).
        // Pass an explicit empty device list so llama.cpp excludes registered
        // HTP/Vulkan accelerators rather than auto-initializing them.
        configure_cpu_params(plan.model_params, plan.large_file_mmap);
        if (direct_load && plan.large_file_mmap) {
            plan.standard_moe = inspect_standard_moe(model_path, phys_ram, 0, requested_context_size_);
        }
        LOGi("CPU fallback load: n_gpu_layers=0 use_mmap=1 pure_mmap=%d devices=CPU_ONLY",
             plan.large_file_mmap ? 1 : 0);
    }

    return 0;
}

int DenseSession::load_direct_model(const std::string & model_path, BackendLoadPlan & plan) {
    auto * model = llama_model_load_from_file(model_path.c_str(), plan.model_params);
    if (!model && plan.active_backend == RuntimeBackend::NPU_HEXAGON && !is_moe_) {
        // Externally imported GGUFs may use quantization types (e.g. Q5_K/Q6_K/IQ4_XS)
        // or ops unsupported by Hexagon HTP. Fall back to Vulkan GPU then CPU instead
        // of failing with error code 2.
        ggml_backend_dev_t vk0 = find_vulkan_gpu_device();
        if (vk0 && !plan.large_file_mmap) {
            LOGw("Hexagon NPU direct model load failed; retrying on Vulkan GPU fallback");
            llama_model_params vk_params = llama_model_default_params();
            ggml_backend_dev_t vk_devs[2] = { vk0, nullptr };
            vk_params.devices = vk_devs;
            vk_params.n_gpu_layers = 99;
            vk_params.use_mmap = true;
            model = llama_model_load_from_file(model_path.c_str(), vk_params);
            if (model) {
                plan.active_backend = RuntimeBackend::GPU_VULKAN;
                callbacks_.set_active_backend(
                    RuntimeBackend::GPU_VULKAN,
                    std::string("Vulkan GPU (") + ggml_backend_dev_name(vk0) + ")");
            }
        }
        if (!model) {
            LOGw("Hexagon NPU direct model load failed; retrying on CPU fallback");
            llama_model_params cpu_params = llama_model_default_params();
            configure_cpu_params(cpu_params, plan.large_file_mmap);
            model = llama_model_load_from_file(model_path.c_str(), cpu_params);
            if (model) {
                plan.active_backend = RuntimeBackend::CPU;
                plan.standard_moe.vulkan = false;
                callbacks_.set_active_backend(
                    RuntimeBackend::CPU,
                    plan.large_file_mmap ? "CPU (ARM KleidiAI, mmap)" : "CPU (ARM KleidiAI)");
            }
        }
    } else if (!model && plan.active_backend == RuntimeBackend::GPU_VULKAN) {
        LOGw("Vulkan GPU model load failed; retrying on CPU fallback");
        llama_model_params cpu_params = llama_model_default_params();
        configure_cpu_params(cpu_params, plan.large_file_mmap);
        model = llama_model_load_from_file(model_path.c_str(), cpu_params);
        if (model) {
            plan.active_backend = RuntimeBackend::CPU;
            plan.standard_moe.vulkan = false;
            callbacks_.set_active_backend(
                RuntimeBackend::CPU,
                plan.large_file_mmap ? "CPU (ARM KleidiAI, mmap)" : "CPU (ARM KleidiAI)");
        }
    }
    if (!model) {
        LOGe("%s: llama_model_load_from_file returned null! Check logcat for llama.cpp internal errors.", __func__);
        callbacks_.set_last_error("llama_model_load_from_file returned null");
        return 2;
    }
    model_ = model;
    hybrid_moe_ = plan.standard_moe.vulkan && callbacks_.get_active_backend() == RuntimeBackend::GPU_VULKAN;
    if (plan.standard_moe.cache_mib) {
        try {
            portable_moe::ProviderOptions options;
            options.cache_mib = plan.standard_moe.cache_mib;
#ifdef LLAMA_MOE_PORTABLE_VULKAN
            if (hybrid_moe_) {
                // Split execution is opt-in until there is cross-device latency data.
                const auto policy = read_android_moe_vulkan_experts_prop();
                if (policy.empty() || policy == "fused") options.vulkan = portable_moe::VulkanMode::fused;
                if (policy == "overlap") options.vulkan = portable_moe::VulkanMode::overlap;
            }
#endif
            auto provider = std::make_unique<portable_moe::Provider>(model_path.c_str(), options);
            const size_t projections = provider->bind(model_);
            if (projections) {
                experts_ = std::move(provider);
                batch_size_ = std::min(batch_size_, 32);
                LOGi("Standard MoE: bound=%zu budget=%zuMiB readers=%zu prefetch=%zu vulkan_experts=%s",
                     projections, options.cache_mib, options.readers, options.prefetch_limit,
                     options.vulkan == portable_moe::VulkanMode::overlap ? "overlap" :
                     options.vulkan == portable_moe::VulkanMode::fused ? "fused" : "off");
            } else {
                LOGw("Standard MoE CPU: incompatible projections, using original mmap weights");
            }
        } catch (const std::exception & e) {
            LOGw("Standard MoE CPU: using original mmap weights: %s", e.what());
        }
    }
    loaded_model_path_ = model_path;
    loaded_mmproj_path_.clear();
    LOGi("%s: Model loaded successfully on %s!", __func__,
         runtime_backend_code(callbacks_.get_active_backend()));
    return 0;
}

int DenseSession::load_mmproj(const std::string & mmproj_path, int image_max_slice_nums) {
    if (!model_) {
        LOGe("%s: Base model must be loaded first!", __func__);
        callbacks_.set_last_error("Base model must be loaded first");
        return 1;
    }

    LOGd("%s: Loading mmproj from: \n%s\n", __func__, mmproj_path.c_str());

    mtmd_context_params mparams = mtmd_context_params_default();
    char architecture[64] = {};
    llama_model_meta_val_str(model_, "general.architecture", architecture, sizeof(architecture));
    const RuntimeBackend active_backend = callbacks_.get_active_backend();
    const bool tight_vmem = (active_backend == RuntimeBackend::NPU_HEXAGON) && callbacks_.tight_htp_vmem();
    const bool hyperos_cap = is_hyperos_dmabuf_capped();
    ScopedEnvGuard mtmd_env_guard;
    if (active_backend == RuntimeBackend::NPU_HEXAGON) {
        const bool htp0_available = (ggml_backend_dev_by_name("HTP0") != nullptr);
        mparams.use_gpu = is_htp_dense_vlm_arch(architecture) &&
                          resolve_default_vision_htp(tight_vmem, hyperos_cap) &&
                          htp0_available;
        mtmd_env_guard.set_or_unset("MTMD_BACKEND_DEVICE", mparams.use_gpu, "HTP0");
    } else if (active_backend == RuntimeBackend::GPU_VULKAN) {
        ggml_backend_dev_t vk0 = find_vulkan_gpu_device();
        mparams.use_gpu = (vk0 != nullptr);
        mtmd_env_guard.set_or_unset("MTMD_BACKEND_DEVICE", vk0 != nullptr,
                                    vk0 ? ggml_backend_dev_name(vk0) : nullptr);
    } else {
        mparams.use_gpu = false;
        mtmd_env_guard.unset("MTMD_BACKEND_DEVICE");
    }
    LOGi("Vision backend request: architecture=%s tight_vmem=%d hyperos_cap=%d active=%s use_gpu=%d",
         architecture, tight_vmem ? 1 : 0, hyperos_cap ? 1 : 0,
         runtime_backend_code(active_backend), mparams.use_gpu ? 1 : 0);
    mparams.print_timings = false;
    mparams.media_marker = media_marker_ = dense_media_marker();

    image_max_slice_nums_        = (image_max_slice_nums > 0)
        ? image_max_slice_nums
        : resolve_hyperos_image_max_slice_nums(image_max_slice_nums, hyperos_cap);
    mparams.image_max_slice_nums = image_max_slice_nums_;

    mparams.n_threads = kNumThreads;
    if (image_max_tokens_ > 0) mparams.image_max_tokens = image_max_tokens_;
    if (image_min_tokens_ > 0) {
        mparams.image_min_tokens = (image_max_tokens_ > 0)
            ? std::min(image_min_tokens_, image_max_tokens_)
            : image_min_tokens_;
    }
    if (tight_vmem) {
        const int capped_max = (mparams.image_max_tokens > 0)
            ? std::min(mparams.image_max_tokens, kTightVmemImageMaxTokens)
            : kTightVmemImageMaxTokens;
        mparams.image_max_tokens = capped_max;
        if (mparams.image_min_tokens > capped_max) {
            mparams.image_min_tokens = -1;
        }
        LOGi("Tight-VMEM vision: image_max_tokens capped to %d",
             mparams.image_max_tokens);
    }

    ctx_vision_ = mtmd_init_from_file(mmproj_path.c_str(), model_, mparams);
    if (!ctx_vision_ && mparams.use_gpu &&
        (active_backend == RuntimeBackend::GPU_VULKAN ||
         active_backend == RuntimeBackend::NPU_HEXAGON)) {
        LOGw("%s: %s vision init failed; retrying mmproj on CPU",
             __func__, runtime_backend_code(active_backend));
        mparams.use_gpu = false;
        mtmd_env_guard.unset("MTMD_BACKEND_DEVICE");
        ctx_vision_ = mtmd_init_from_file(mmproj_path.c_str(), model_, mparams);
    }
    mtmd_env_guard.restore();

    if (!ctx_vision_) {
        LOGe("%s: Failed to load mmproj model!", __func__);
        callbacks_.set_last_error("mtmd_init_from_file failed");
        return 2;
    }
    loaded_mmproj_path_ = mmproj_path;

    LOGi("%s: mmproj model loaded successfully! Vision: %s, slice-cap: %d (applied)",
         __func__,
         mtmd_support_vision(ctx_vision_) ? "yes" : "no",
         image_max_slice_nums_);
    return 0;
}

llama_context * DenseSession::init_context(llama_model * model, int n_ctx) {
    if (!model) {
        LOGe("%s: model cannot be null", __func__);
        return nullptr;
    }

    LOGi("%s: Using %d threads (aligned with iOS demo MTMDParams)", __func__, kNumThreads);

    llama_context_params ctx_params = llama_context_default_params();
    const int trained_context_size = llama_model_n_ctx_train(model);
    const RuntimeBackend active_backend = callbacks_.get_active_backend();
    const bool low_vmem = (active_backend == RuntimeBackend::NPU_HEXAGON) && callbacks_.tight_htp_vmem();
    int effective_n_ctx = n_ctx;
    if (trained_context_size > 0 && effective_n_ctx > trained_context_size) {
        LOGw("%s: requested n_ctx=%d exceeds model n_ctx_train=%d; clamping to %d",
             __func__, effective_n_ctx, trained_context_size, trained_context_size);
        effective_n_ctx = trained_context_size;
    }
    if (low_vmem && effective_n_ctx > kTightVmemContextSize) {
        LOGw("%s: clamping dense n_ctx=%d -> %d on low-VMEM Hexagon device",
             __func__, effective_n_ctx, kTightVmemContextSize);
        effective_n_ctx = kTightVmemContextSize;
    }
    ctx_params.n_ctx = effective_n_ctx;
    ctx_params.n_batch = batch_size_;
    ctx_params.n_ubatch = (active_backend == RuntimeBackend::NPU_HEXAGON)
        ? batch_size_
        : std::min(batch_size_, 256);
    if (active_backend != RuntimeBackend::NPU_HEXAGON) {
        ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    }
    const MoeKvType default_kv = moe_should_use_q8_kv(effective_n_ctx, low_vmem)
        ? MoeKvType::Q8_0
        : MoeKvType::F16;
    std::string kv_pref = read_android_kv_type_prop();
    if (kv_pref.empty()) {
        kv_pref = read_app_kv_cache_pref(pressure_controller().get_cache_dir());
    }
    const bool is_vulkan = (active_backend == RuntimeBackend::GPU_VULKAN);
    const MoeKvTypeResolution resolved_kv = moe_resolve_kv_type_pair_pref(
        kv_pref,
        default_kv,
        effective_n_ctx,
        low_vmem,
        is_vulkan,
        /*allow_ultralong_f16_upgrade=*/true,
        [&]() { return probe_gguf_supports_tq4_kv(loaded_model_path_); });
    if (resolved_kv.invalid_k || resolved_kv.invalid_v) {
        LOGw("%s: unsupported KV cache preference '%s'; using %s/%s",
             __func__, kv_pref.c_str(),
             moe_kv_type_canonical_name(resolved_kv.type_k),
             moe_kv_type_canonical_name(resolved_kv.type_v));
    }
    if (resolved_kv.tq_fallback) {
        LOGw("%s: TurboQuant KV cache unsupported (%s); falling back to %s/%s",
             __func__,
             is_vulkan ? "Vulkan backend" : "model head_dim not multiple of 128",
             moe_kv_type_canonical_name(resolved_kv.type_k),
             moe_kv_type_canonical_name(resolved_kv.type_v));
    }
    if (resolved_kv.ultralong_upgraded_f16) {
        LOGw("%s: upgrading F16 KV cache to %s/%s for ultra-long context (%d)",
             __func__,
             moe_kv_type_canonical_name(resolved_kv.type_k),
             moe_kv_type_canonical_name(resolved_kv.type_v),
             effective_n_ctx);
    }
    const ggml_type kv_type_k = moe_kv_type_to_ggml(resolved_kv.type_k);
    const ggml_type kv_type_v = moe_kv_type_to_ggml(resolved_kv.type_v);
    if (kv_type_k != GGML_TYPE_F16 || kv_type_v != GGML_TYPE_F16) {
        ctx_params.type_k = kv_type_k;
        ctx_params.type_v = kv_type_v;
        ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    }
    if (hybrid_moe_) {
        // Prevent MUL_MAT_ID from migrating the mapped expert tensors to Vulkan.
        ctx_params.op_offload = false;
        // Quantized V still requires flash attention after KV preference resolution.
        if (ctx_params.type_v == GGML_TYPE_F16) ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }
    RuntimeKvPagedConfig kv_paged_cfg{};
    dense_sampling_override_ = {};
    if (!loaded_model_path_.empty()) {
        const size_t slash = loaded_model_path_.find_last_of('/');
        const std::string model_dir = (slash == std::string::npos)
            ? std::string(".")
            : loaded_model_path_.substr(0, slash);
        std::string parse_err;
        kv_paged_cfg = load_runtime_kv_paged_config(model_dir, &parse_err);
        if (!parse_err.empty()) {
            LOGw("%s: ignoring malformed runtime.json in %s: %s",
                 __func__, model_dir.c_str(), parse_err.c_str());
        } else {
            dense_sampling_override_ = load_runtime_sampling_override(model_dir);
        }
    }
    const KvPagedPolicy kv_paged = resolve_runtime_kv_paged_policy(
            effective_n_ctx, kv_paged_cfg, low_vmem);
    ctx_params.kv_paged            = kv_paged.enabled;
    ctx_params.kv_paged_explicit   = true;
    ctx_params.kv_page_size        = kv_paged.page_size;
    ctx_params.kv_paged_init_pages = kv_paged.init_pages;
    LOGi("%s: n_ctx=%d n_batch=%d n_ubatch=%d kv_type=%s/%s kv_paged=%d(%u/%u)",
         __func__, effective_n_ctx, ctx_params.n_batch, ctx_params.n_ubatch,
         ggml_type_name(ctx_params.type_k), ggml_type_name(ctx_params.type_v),
         kv_paged.enabled ? 1 : 0, kv_paged.page_size, kv_paged.init_pages);
    ctx_params.n_threads = kNumThreads;
    ctx_params.n_threads_batch = kNumThreads;
    ctx_params.no_perf = false;
    auto * context = llama_init_from_model(model_, ctx_params);
    auto & pressure = pressure_controller();
    if (context == nullptr) {
        LOGe("%s: llama_new_context_with_model() returned null)", __func__);
        pressure.set_kv_paged(false);
        pressure.set_kv_streaming_pinned(false);
    } else {
        pressure.apply_kv_offload_dir(context);
        const bool streaming_upfront = kv_paged.enabled && !low_vmem &&
            effective_n_ctx > kUltraLongStreamingCtxThreshold;
        if (streaming_upfront) {
            const size_t saved = llama_context_kv_flash_offload(context, /*idle_full_evict=*/false);
            LOGi("%s: upfront streaming KV offload for n_ctx=%d: saved=%.2f MiB (%zu bytes)",
                 __func__, effective_n_ctx, saved / (1024.0 * 1024.0), saved);
        }
        pressure.set_kv_paged(kv_paged.enabled);
        pressure.set_kv_streaming_pinned(streaming_upfront);
        {
            AndroidEffectiveConfigSummary summary{};
            summary.runtime_mode  = "dense";
            summary.backend       = runtime_backend_code(active_backend);
            summary.budget_mb     = 0;
            summary.context_size  = effective_n_ctx;
            summary.kv_type_k     = ggml_type_name(ctx_params.type_k);
            summary.kv_type_v     = ggml_type_name(ctx_params.type_v);
            summary.kv_paged      = kv_paged.enabled;
            summary.kv_page_size  = kv_paged.page_size;
            summary.kv_init_pages = kv_paged.init_pages;
            summary.kv_streaming  = streaming_upfront;
            summary.thinking      = enable_thinking_;
            summary.elastic       = false;
            summary.chunk_paging  = false;
            summary.cache_slots   = 0;
            summary.prefetch      = 0;
            summary.ubatch        = ctx_params.n_ubatch;
            summary.draft_n_max   = 0;
            summary.guarded_envs  = 0;
            LOGi("%s", format_android_effective_config(summary).c_str());
        }
    }
    return context;
}

common_sampler * DenseSession::new_sampler(float temp) {
    const auto eff = resolve_effective_sampling(temp, dense_sampling_override_);
    common_params_sampling sparams;
    sparams.temp = eff.temp;
    sparams.top_k = eff.top_k;
    sparams.top_p = eff.top_p;
    sparams.penalty_repeat = eff.penalty_repeat;
    sparams.seed = eff.seed;
    sparams.user_sampling_config |=
        COMMON_PARAMS_SAMPLING_CONFIG_TEMP |
        COMMON_PARAMS_SAMPLING_CONFIG_TOP_K |
        COMMON_PARAMS_SAMPLING_CONFIG_TOP_P |
        COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_REPEAT;
    return common_sampler_init(model_, sparams);
}

int DenseSession::prepare() {
    const bool is_v46 = (minicpmv_version_ == 46) ||
                        (minicpmv_version_ == 460) ||
                        (minicpmv_version_ == 461);
    const int n_ctx = requested_context_size_ > 0
                      ? requested_context_size_
                      : (is_moe_ ? 2048 : (is_v46 ? kV46ContextSize : kDefaultContextSize));
    LOGi("%s: minicpmv_version=%d -> n_ctx=%d", __func__, minicpmv_version_, n_ctx);

    auto * context = init_context(model_, n_ctx);
    const auto cur_backend = callbacks_.get_active_backend();
    if (!context && !is_moe_ &&
        (cur_backend == RuntimeBackend::GPU_VULKAN || cur_backend == RuntimeBackend::NPU_HEXAGON) &&
        !loaded_model_path_.empty()) {
        LOGw("%s: %s context prepare failed (n_ctx=%d); reloading model on CPU fallback",
             __func__, runtime_backend_code(cur_backend), n_ctx);
        if (ctx_vision_) {
            mtmd_free(ctx_vision_);
            ctx_vision_ = nullptr;
        }
        if (model_) {
            experts_.reset();
            llama_model_free(model_);
            model_ = nullptr;
        }
        callbacks_.set_active_backend(RuntimeBackend::CPU, "CPU (ARM KleidiAI)");
        llama_model_params cpu_params = llama_model_default_params();
        configure_cpu_params(cpu_params, hybrid_moe_);
        hybrid_moe_ = false;
        model_ = llama_model_load_from_file(loaded_model_path_.c_str(), cpu_params);
        if (model_) {
            if (!loaded_mmproj_path_.empty()) {
                ScopedEnvGuard cpu_mtmd_guard;
                mtmd_context_params mparams = mtmd_context_params_default();
                mparams.use_gpu = false;
                cpu_mtmd_guard.unset("MTMD_BACKEND_DEVICE");
                mparams.print_timings = false;
                mparams.media_marker = media_marker_ = dense_media_marker();
                mparams.image_max_slice_nums = image_max_slice_nums_;
                mparams.n_threads = kNumThreads;
                if (image_max_tokens_ > 0) mparams.image_max_tokens = image_max_tokens_;
                if (image_min_tokens_ > 0) {
                    mparams.image_min_tokens = (image_max_tokens_ > 0)
                        ? std::min(image_min_tokens_, image_max_tokens_)
                        : image_min_tokens_;
                }
                ctx_vision_ = mtmd_init_from_file(loaded_mmproj_path_.c_str(), model_, mparams);
                cpu_mtmd_guard.restore();
                if (!ctx_vision_) {
                    LOGe("%s: CPU fallback failed to reload mmproj", __func__);
                    callbacks_.set_last_error("CPU fallback failed to reload mmproj");
                    return 1;
                }
            }
            context = init_context(model_, n_ctx);
        }
    }
    if (!context) {
        callbacks_.set_last_error("llama_init_from_model returned null");
        return 1;
    }
    context_ = context;
    n_ctx_ = static_cast<int>(llama_n_ctx(context));
    batch_ = llama_batch_init(batch_size_, 0, 1);
    chat_templates_ = common_chat_templates_init(model_, "");
    const float initial_temp = callbacks_.get_sampling_temperature();
    sampler_ = new_sampler(initial_temp);
    sampler_applied_temp_ = initial_temp;
    return 0;
}

bool DenseSession::full_reset(std::string & out_error) {
    if (!model_ || !context_) {
        out_error = "Model is not loaded; reload before resetting the conversation";
        return false;
    }
    // Synchronize the backend before clearing KV/recurrent buffers in place so
    // model weights, HTP/Vulkan sessions, and llama_context remain hot without
    // risking fragmentation OOM from tearing down and recreating llama_context.
    llama_synchronize(context_);
    size_t kv_trimmed = 0;
    if (llama_memory_t mem = llama_get_memory(context_)) {
        const size_t kv_before = llama_memory_size_bytes(mem);
        llama_memory_clear(mem, true);
        kv_trimmed = llama_memory_trim(mem);
        const size_t kv_after = llama_memory_size_bytes(mem);
        if (kv_before > kv_after) {
            kv_trimmed = std::max(kv_trimmed, kv_before - kv_after);
        }
    }
    llama_perf_context_reset(context_);

    reset_long_term_states(/*clear_kv_cache=*/false);
    reset_short_term_states();
    reset_dense_diagnostics();

    std::vector<common_chat_msg>().swap(chat_msgs_);
    // The tool schema is NOT conversation state: it describes the model's
    // capabilities and stays valid across a reset.
    std::vector<common_chat_msg>().swap(tool_history_);
    std::string().swap(system_prompt_text_);
    std::string().swap(cached_token_chars_);
    assistant_ss_.str("");
    assistant_ss_.clear();
    generation_start_position_ = 0;

    common_batch_clear(batch_);
    if (!chat_templates_) {
        chat_templates_ = common_chat_templates_init(model_, "");
    }
    common_sampler_free(sampler_);
    const float reset_temp = callbacks_.get_sampling_temperature();
    sampler_ = new_sampler(reset_temp);
    sampler_applied_temp_ = reset_temp;

    LOGi("fullReset: In-place conversation reset complete (kv_trimmed=%.2f MiB, context preserved)",
         (double) kv_trimmed / (1024.0 * 1024.0));
    return true;
}

void DenseSession::cancel_generation() {
    common_sampler_reset(sampler_);
    if (!vision_reply_open_) {
        // An open vision reply keeps its text until the next turn records it.
        assistant_ss_.str("");
        assistant_ss_.clear();
    }
    cached_token_chars_.clear();
    LOGi("nativeCancelGeneration: Generation cancelled, sampler reset, KV cache preserved at position %d",
         current_position_);
}

void DenseSession::unload() {
    reset_long_term_states();
    reset_short_term_states();
    reset_dense_diagnostics();

    if (ctx_vision_) {
        mtmd_free(ctx_vision_);
        ctx_vision_ = nullptr;
    }

    common_sampler_free(sampler_);
    chat_templates_.reset();
    tool_schemas_json_.clear();
    tool_schemas_pending_json_.clear();
    tool_history_.clear();
    llama_batch_free(batch_);
    batch_ = {};
    llama_free(context_);
    if (experts_) {
        const auto c = experts_->counters();
        LOGi("Standard MoE stats: groups=%llu selected=%llu hits=%llu demand=%llu predicted=%llu "
             "useful=%llu reads=%llu errors=%llu fallbacks=%llu wait_ms=%.2f",
             (unsigned long long) c.groups, (unsigned long long) c.selected, (unsigned long long) c.hits,
             (unsigned long long) c.demand, (unsigned long long) c.predictions, (unsigned long long) c.useful,
             (unsigned long long) c.reads, (unsigned long long) c.errors, (unsigned long long) c.fallbacks,
             c.wait_us / 1000);
        const auto & gpu = c.gpu;
        LOGi("Vulkan MoE stats: fused=%llu split=%llu early=%llu checks=%llu max_relative_l2=%.7g "
             "declined=%llu errors=%llu submissions=%llu waits=%llu uploaded_bytes=%llu",
             (unsigned long long) gpu.fused, (unsigned long long) gpu.split,
             (unsigned long long) gpu.early_experts, (unsigned long long) gpu.checks, gpu.max_relative_l2,
             (unsigned long long) gpu.declined, (unsigned long long) gpu.errors,
             (unsigned long long) gpu.submissions, (unsigned long long) gpu.waits, (unsigned long long) gpu.bytes);
        experts_.reset();
    }
    last_expert_trim_stats_ = {};
    hybrid_moe_ = false;
    llama_model_free(model_);
    context_ = nullptr;
    model_ = nullptr;
    sampler_ = nullptr;
    sampler_applied_temp_ = -1.0f;
    dense_sampling_override_ = {};
    pressure_controller().set_kv_paged(false);
    minicpmv_version_ = 0;
    is_moe_ = false;
    loaded_model_path_.clear();
    loaded_mmproj_path_.clear();
    android_set_or_unset_env("MTMD_BACKEND_DEVICE", false, nullptr);
}

bool DenseSession::apply_residual_projection(const std::string & path, float scale) {
    if (!model_) {
        return true;
    }
    if (scale == 0.0f) {
        return llama_model_set_residual_proj_scale(model_, 0.0f) == 0;
    }
    return llama_model_load_residual_proj(model_, path.c_str(), scale) == 0;
}

void DenseSession::reset_dense_diagnostics() {
    dense_diag_.reset();
}

void DenseSession::reset_performance_stats() {
    if (context_) {
        llama_perf_context_reset(context_);
    }
    reset_dense_diagnostics();
}

void DenseSession::read_performance_stats(double out_values[5]) const {
    if (!context_) {
        return;
    }
    const auto perf = llama_perf_context(context_);
    out_values[0] = perf.t_p_eval_ms;
    out_values[1] = perf.n_p_eval;
    out_values[2] = perf.t_eval_ms;
    out_values[3] = perf.n_eval;
    const double pf_tps = (perf.t_p_eval_ms > 0.0 && perf.n_p_eval > 0)
        ? perf.n_p_eval * 1000.0 / perf.t_p_eval_ms : 0.0;
    const double dec_tps = (perf.t_eval_ms > 0.0 && perf.n_eval > 0)
        ? perf.n_eval * 1000.0 / perf.t_eval_ms : 0.0;
    LOGi("perf [%s]: prefill=%.1f t/s (%d tok / %.1f ms) | decode=%.2f t/s (%d tok / %.1f ms)",
         runtime_backend_code(callbacks_.get_active_backend()),
         pf_tps, perf.n_p_eval, perf.t_p_eval_ms,
         dec_tps, perf.n_eval, perf.t_eval_ms);
}

std::string DenseSession::read_last_request_diagnostics(bool snap_enabled, uint32_t snap_min_tokens) const {
    return format_dense_diagnostics_json(
        context_,
        dense_diag_,
        context_truncated_,
        static_cast<int32_t>(current_position_),
        static_cast<int32_t>(n_ctx_),
        snap_enabled,
        snap_min_tokens);
}

namespace {

portable_moe::TrimLevel to_portable_trim_level(StandardMoeTrimLevel level) noexcept {
    switch (level) {
        case StandardMoeTrimLevel::moderate: return portable_moe::TrimLevel::moderate;
        case StandardMoeTrimLevel::low:      return portable_moe::TrimLevel::low;
        case StandardMoeTrimLevel::critical: return portable_moe::TrimLevel::critical;
    }
    return portable_moe::TrimLevel::critical;
}

const char * portable_trim_level_name(portable_moe::TrimLevel level) noexcept {
    switch (level) {
        case portable_moe::TrimLevel::moderate: return "moderate";
        case portable_moe::TrimLevel::low:      return "low";
        case portable_moe::TrimLevel::critical: return "critical";
    }
    return "critical";
}

} // namespace

size_t DenseSession::pressure_trim(int64_t requested_at_ms) {
    if (!context_ && !experts_) {
        return 0;
    }
    const uint64_t phys_bytes = static_cast<uint64_t>(std::max<int64_t>(0, read_total_physical_ram_bytes()));
    const int64_t avail_mib = read_proc_mem_available_mb();
    const bool hyperos_cap = is_hyperos_dmabuf_capped();
    const auto level = to_portable_trim_level(
        resolve_dense_pressure_trim_level(avail_mib, phys_bytes, hyperos_cap));
    return pressure_trim(requested_at_ms, level);
}

size_t DenseSession::pressure_trim(int64_t requested_at_ms, portable_moe::TrimLevel level) {
    if (!context_ && !experts_) {
        return 0;
    }
    size_t kv_freed = 0;
    if (context_) {
        llama_synchronize(context_);
        if (llama_memory_t mem = llama_get_memory(context_)) {
            kv_freed = llama_memory_trim(mem);
        }
    }
    portable_moe::TrimStats expert_stats{};
    if (experts_) {
        expert_stats = experts_->trim(level);
        last_expert_trim_stats_ = expert_stats;
    } else {
        last_expert_trim_stats_ = {};
    }
    if (requested_at_ms > 0) {
        pressure_controller().record_handled_ms(requested_at_ms);
    }
    if (kv_freed > 0) {
        LOGi("dense-pressure: trimmed paged KV cache, reclaimed %.2f MiB (%zu bytes)",
             static_cast<double>(kv_freed) / (1024.0 * 1024.0), kv_freed);
    }
    if (expert_stats.bytes_before > 0 || expert_stats.reclaimed_bytes > 0) {
        LOGi("dense-pressure: trimmed portable MoE cache (level=%s) before=%.2fMiB after=%.2fMiB "
             "reclaimed=%.2fMiB (cpu=%.2fMiB vulkan=%.2fMiB slots_evicted=%zu scratch_released=%zu remaining=%zu)",
             portable_trim_level_name(level),
             static_cast<double>(expert_stats.bytes_before) / (1024.0 * 1024.0),
             static_cast<double>(expert_stats.bytes_after) / (1024.0 * 1024.0),
             static_cast<double>(expert_stats.reclaimed_bytes) / (1024.0 * 1024.0),
             static_cast<double>(expert_stats.cpu_reclaimed) / (1024.0 * 1024.0),
             static_cast<double>(expert_stats.vulkan_reclaimed) / (1024.0 * 1024.0),
             expert_stats.slots_evicted,
             expert_stats.scratch_released,
             expert_stats.slots_remaining);
    }
    const size_t expert_freed = expert_stats.reclaimed_bytes;
    return (kv_freed > std::numeric_limits<size_t>::max() - expert_freed)
        ? std::numeric_limits<size_t>::max()
        : (kv_freed + expert_freed);
}

void DenseSession::set_tool_schemas(const std::string & schemas_json) {
    tool_schemas_pending_json_.clear();
    if (schemas_json != "[]" && !schemas_json.empty()) {
        tool_schemas_pending_json_ = schemas_json;
    }
    LOGi("setToolSchemasNative: %zu chars of tool schemas queued for the next system prompt",
         tool_schemas_pending_json_.size());
}

const char * DenseSession::chat_template() const {
    if (!model_) {
        return nullptr;
    }
    return llama_model_chat_template(model_, /*name=*/nullptr);
}

void DenseSession::record_image_tool_turn(const std::string & prompt, const std::string & file_name) {
    if (!chat_templates_) {
        return;
    }
    append_image_tool_turn(tool_history_, prompt, file_name);
    LOGi("recordImageToolTurnNative: recorded image turn, history now %zu messages", tool_history_.size());
}

void DenseSession::begin_tool_history(const std::vector<RestoreTurn> & turns) {
    build_tool_history_from_restore_turns(turns, tool_history_);
}

} // namespace mobiinfer
