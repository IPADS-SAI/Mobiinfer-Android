#include "server-context-impl.h"
#include "server-media-embd-batch.h"
#include "src/llama-ext.h"
#include "q4-diag.h"
#include "q4-rs-probe.h"

#include "build-info.h"
#include "fit.h"
#include "gguf.h"
#include "log.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <memory>
#include <utility>

server_context_impl::server_context_impl() {
    mtmd_helper_log_set_default(common_log_default_callback, nullptr);
    // Read once after the JNI/init environment is final.  The switch only
    // inserts a synchronization for a live RS ring; it never changes which
    // rollback path is chosen.
    q4_rs_sync = q4diag::env_rs_sync();
}

server_context_impl::~server_context_impl() {
    if (!sleeping) {
        // destroy() is already called when entering sleeping state
        // we don't call it again here to avoid double free
        destroy();
    }
}

result_mobi_diagnostics server_context_impl::build_slot_diagnostics(
        const server_slot & slot,
        const char        * overflow_override) const {
    result_mobi_diagnostics d{};
    d.present = true;

    const int32_t task_tokens = slot.task ? slot.task->n_tokens() : (int32_t) slot.prompt.tokens.size();
    d.prompt_tokens_total = std::max<int32_t>(0, task_tokens);
    d.cached_tokens       = std::max<int32_t>(0, slot.n_prompt_tokens_cache);
    d.eval_tokens         = std::max<int32_t>(0, slot.n_prompt_tokens_processed);
    d.predicted_tokens    = std::max<int32_t>(0, slot.n_decoded);

    d.prefill_ms          = std::max(0.0, slot.t_prompt_processing);
    d.snapshot_restore_ms = std::max(0.0, slot.diag_snapshot_restore_ms);
    d.snapshot_save_ms    = std::max(0.0, slot.diag_snapshot_save_ms);
    d.vision_encode_ms    = std::max(0.0, slot.t_vision_encode);
    d.prompt_eval_ms      = std::max(0.0, d.prefill_ms - d.snapshot_restore_ms - d.vision_encode_ms);
    d.ttft_ms             = slot.diag_ttft_ms > 0.0 ? slot.diag_ttft_ms : d.prefill_ms;
    d.decode_ms           = std::max(0.0, slot.t_token_generation);

    if (d.cached_tokens > 0) {
        if (slot.diag_disk_snapshot_restored) {
            d.prefix_cache_source = "disk_snapshot";
        } else if (slot.diag_loaded_from_ram_prompt_cache) {
            d.prefix_cache_source = "ram_prompt_cache";
        } else {
            d.prefix_cache_source = "ram_slot";
        }
    } else {
        d.prefix_cache_source = "none";
    }

    d.kv_used_tokens         = std::max<int32_t>(0, slot.prompt.n_tokens());
    d.kv_capacity_tokens     = std::max<int32_t>(0, slot.n_ctx);
    d.cache_prompt_requested = slot.task ? slot.task->params.cache_prompt : true;

    if (overflow_override != nullptr) {
        d.kv_overflow = overflow_override;
    } else if (slot.diag_context_shifted) {
        d.kv_overflow = "context_shifted";
    } else if (slot.truncated) {
        d.kv_overflow = "context_limit_truncated";
    } else {
        d.kv_overflow = "none";
    }

    if (ctx_tgt) {
        const auto pstats = llama_context_get_pressure_stats(ctx_tgt);
        d.kv_offload_mode = kv_offload_mode_to_str(pstats.kv_offload_mode);
    }

    const auto snap_state = inspect_kv_snapshot_state();
    d.kv_snap_enabled         = snap_state.enabled;
    d.kv_snap_propagated      = snap_state.propagated;
    d.kv_snap_min_tokens      = snap_state.min_tokens;
    d.kv_snap_restore_status  = slot.diag_kv_snap_restore_status;
    d.kv_snap_restored_tokens = slot.diag_kv_snap_restored_tokens;
    d.kv_snap_save_status     = slot.diag_kv_snap_save_status;
    d.kv_snap_saved_tokens    = slot.diag_kv_snap_saved_tokens;
    d.kv_snap_invalidation    = slot.diag_kv_snap_invalidation;
    if (snap_state.propagated && snap_state.store) {
        const auto st = snap_state.store->stats();
        d.kv_snap_store_hits      = st.hits;
        d.kv_snap_store_misses    = st.misses;
        d.kv_snap_store_saves     = st.saves;
        d.kv_snap_store_evictions = st.evictions;
        d.kv_snap_store_corrupt   = st.corrupt_removed;
    }

    d.slot_kv_reused    = (d.cached_tokens > 0);
    d.slot_reset_forced = slot.diag_slot_reset_forced;
    d.slot_reset_reason = slot.diag_slot_reset_reason;
    return d;
}

void server_context_impl::record_last_request_diagnostics(const result_mobi_diagnostics & diag) {
    std::lock_guard<std::mutex> lock(last_request_diag_mtx);
    last_request_diag = diag;
}

void server_context_impl::set_deferred_mmproj(server_deferred_mmproj_config config) {
    deferred_mmproj = std::move(config);
    const bool enabled = !deferred_mmproj.path.empty() || static_cast<bool>(deferred_mmproj.custom_loader);
    deferred_mmproj_configured.store(enabled, std::memory_order_release);
    if (!mtmd_ready.load(std::memory_order_acquire)) {
        const bool allow_img = enabled && deferred_mmproj.allow_image;
        const bool allow_aud = enabled && deferred_mmproj.allow_audio;
        chat_params.allow_image = allow_img;
        chat_params.allow_audio = allow_aud;
        mtmd_allow_image.store(allow_img, std::memory_order_release);
        mtmd_allow_audio.store(allow_aud, std::memory_order_release);
    }
}

void server_context_impl::destroy() {
    if (ctx_tgt) {
        llama_context_set_kv_restore_priority(ctx_tgt, false);
    }
    spec.reset();
    ctx_dft.reset();
    model_dft.reset();
    dft_n_swa_active = 0;
    dft_all_swa = 0;
    dft_swa_sink = 0;
    dft_swa_full = false;
    dft_ctx_type = LLAMA_CONTEXT_TYPE_DEFAULT;
    dft_type_k = GGML_TYPE_F16;
    dft_type_v = GGML_TYPE_F16;
    dft_is_dflash_non_a4 = false;
    dft_is_dspine = false;

    llama_init.reset();

    ctx_tgt = nullptr;
    model_tgt = nullptr;
    kv_trim_pending = false;
    mmproj_unload_pending = false;

    publish_mctx(nullptr);
    mtmd_ready.store(false, std::memory_order_release);
    batch_pos_cap_mult = 1;

    llama_batch_free(batch);
}

std::string server_kv_snapshot_file_identity(const std::string & path);
std::string server_kv_snapshot_experts_identity(const std::string & path);

bool server_context_impl::load_model(common_params & params, std::chrono::steady_clock::time_point mmproj_retry_until) {
    bool is_resume = sleeping;
    mmproj_load_failed = false;
    kv_trim_pending = false;
    mmproj_unload_pending = false;

    SRV_INF("loading model '%s'\n", params.model.path.c_str());

    runtime_cfg = server_runtime_config::from_env();
    thermal_guard.set_config(server_thermal_guard_config::from_runtime_config(runtime_cfg));
    if (const std::string summary = runtime_cfg.format_summary(); !summary.empty()) {
        SRV_INF("[server-cfg] %s\n", summary.c_str());
    }

    params_base = params;

    // Identity of the weight files about to be loaded; persisted KV snapshots are keyed on it.
    kv_snapshot_experts_drift.clear();
    kv_snapshot_weights_drifted.store(false, std::memory_order_release);
    kv_snapshot_model_fid   = server_kv_snapshot_file_identity(params_base.model.path);
    kv_snapshot_experts_fid = server_kv_snapshot_experts_identity(params_base.moe_experts);
    kv_snapshot_draft_fid   = server_kv_snapshot_file_identity(params_base.speculative.draft.mparams.path);

    // Auto-detect CLSM-DFlash / DSpine2 draft GGUFs before creating ctx_tgt so
    // llama-server --model <target> --model-draft <clsm.gguf> works out of the box
    // with draft-dspine, default n_max=6 (m=7 verify rows matching MoE
    // window_max_rows=7), and properly sized target recurrent rollback snapshots
    // (n_rs_seq == n_max) even when --spec-type draft-dspine / --spec-draft-n-max
    // are omitted. Explicit --spec-draft-n-max 7 still overrides up to block_size - 1.
    if (params_base.speculative.has_dft()) {
        const std::string & dft_path = params_base.speculative.draft.mparams.path;
        gguf_init_params gparams = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
        gguf_context * dft_gguf = gguf_init_from_file(dft_path.c_str(), gparams);
        if (dft_gguf != nullptr) {
            const int64_t arch_kid = gguf_find_key(dft_gguf, "general.architecture");
            if (arch_kid >= 0 && gguf_get_kv_type(dft_gguf, arch_kid) == GGUF_TYPE_STRING) {
                const char * dft_arch = gguf_get_val_str(dft_gguf, arch_kid);
                if (dft_arch != nullptr && std::strcmp(dft_arch, "dspine") == 0) {
                    const bool has_explicit_spec = std::any_of(
                        params_base.speculative.types.begin(),
                        params_base.speculative.types.end(),
                        [](common_speculative_type t) { return t != COMMON_SPECULATIVE_TYPE_NONE; });
                    if (!has_explicit_spec) {
                        params_base.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE };
                    }
                    if (!params_base.speculative.draft.n_max_explicit) {
                        uint32_t block_size = 8;
                        const int64_t bs_kid = gguf_find_key(dft_gguf, "dspine.block_size");
                        if (bs_kid >= 0 && gguf_get_kv_type(dft_gguf, bs_kid) == GGUF_TYPE_UINT32) {
                            const uint32_t bs = gguf_get_val_u32(dft_gguf, bs_kid);
                            if (bs >= 2) {
                                block_size = bs;
                            }
                        }
                        params_base.speculative.draft.n_max = std::min<int32_t>((int32_t) (block_size - 1), 6);
                    }
                    SRV_INF("auto-configured CLSM-DFlash/DSpine2 draft '%s' (spec_type=%s, n_max=%d, n_rs_seq=%u)\n",
                            dft_path.c_str(),
                            common_speculative_type_name_str(params_base.speculative.types).c_str(),
                            params_base.speculative.draft.n_max,
                            params_base.speculative.need_n_rs_seq());
                }
            }
            gguf_free(dft_gguf);
        }
    }

    std::string & mmproj_path = params_base.mmproj.path;
    bool has_mmproj = !mmproj_path.empty();
    mtmd_context_params mparams = mtmd_context_params_default();
    if (has_mmproj) {
        mparams.use_gpu          = params_base.mmproj_use_gpu;
        mparams.print_timings    = false;
        mparams.n_threads        = params_base.cpuparams.n_threads;
        mparams.flash_attn_type  = params_base.flash_attn_type;
        mparams.warmup           = params_base.warmup;
        mparams.image_min_tokens = params_base.image_min_tokens;
        mparams.image_max_tokens = params_base.image_max_tokens;
        mparams.image_max_slice_nums = params_base.image_max_slice_nums;
        mparams.media_marker     = get_media_marker();
    }

    // optionally get the memory usage of mmproj
    if (has_mmproj && params_base.fit_params) {
        auto mmproj_mem = mtmd_get_memory_usage(mmproj_path.c_str(), mparams);
        if (!mmproj_mem.empty()) {
            size_t total = 0;
            for (auto & [dev, size] : mmproj_mem) {
                total += size;
            }
            SRV_INF("[mtmd] estimated worst-case memory usage of mmproj is %.2f MiB\n", total / (1024.0 * 1024.0));
            GGML_ASSERT(!params_base.fit_params_target.empty());
            for (auto & [dev, size] : mmproj_mem) {
                for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                    if (ggml_backend_dev_get(i) == dev) {
                        if (i < params_base.fit_params_target.size()) {
                            SRV_DBG("[mtmd] adding %.2f MiB to fit_params_target for device %s\n", size / (1024.0 * 1024.0), ggml_backend_dev_name(dev));
                            params_base.fit_params_target[i] += size;
                        }
                        break;
                    }
                }
            }
        } else {
            SRV_ERR("%s", "[mtmd] failed to get memory usage of mmproj\n");
        }
    }

    // optionally reserve VRAM for the draft / MTP context before fitting the target model
    if (params_base.fit_params) {
        const bool spec_mtp = std::find(params_base.speculative.types.begin(),
                                        params_base.speculative.types.end(),
                                        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end();
        const bool has_draft = params_base.speculative.has_dft();

        if (has_draft || spec_mtp) {
            common_params params_dft = params_base;
            bool measure_model_bytes = true;

            if (has_draft) {
                const auto & params_spec = params_base.speculative.draft;
                params_dft.devices               = params_spec.devices;
                params_dft.model                 = params_spec.mparams;
                params_dft.n_gpu_layers          = params_spec.n_gpu_layers;
                params_dft.cache_type_k          = params_spec.cache_type_k;
                params_dft.cache_type_v          = params_spec.cache_type_v;
                params_dft.tensor_buft_overrides = params_spec.tensor_buft_overrides;

                // draft models (DFlash/DSpark/EAGLE3) are dense, not the qwen35moe target
                params_dft.moe_experts.clear();
                params_dft.moe_slot_bank = 0;
                params_dft.moe_k_prefill = 0;
                params_dft.moe_k_decode  = 0;
                params_dft.moe_k_decode_cycle.clear();
                params_dft.moe_k_decode_schedule.clear();
            } else {
                // MTP draft context lives on the target model, only context+compute are new
                measure_model_bytes = false;
            }

            auto mparams_dft = common_model_params_to_llama(params_dft);
            auto cparams_dft = common_context_params_to_llama(params_dft);
            // Cap draft batch/ubatch to 128 (or max(32, n_seq_max * (n_max + 1)) for non-A4 DFlash)
            // so large target prefill ubatches (288/512/1024) do not waste HTP compute buffer.
            const bool fit_dflash_non_a4 =
                !params_base.speculative.a4_selected() &&
                std::find(params_base.speculative.types.begin(),
                          params_base.speculative.types.end(),
                          COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) != params_base.speculative.types.end();
            const bool fit_dspine =
                std::find(params_base.speculative.types.begin(),
                          params_base.speculative.types.end(),
                          COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE) != params_base.speculative.types.end();
            const uint64_t fit_dft_n_par = std::max<uint32_t>(1u, cparams_dft.n_seq_max);
            const uint64_t fit_dft_block = (uint64_t) std::max<int32_t>(1, params_base.speculative.draft.n_max) + 1u;
            const uint32_t fit_dft_cap = fit_dspine
                ? (uint32_t) std::min<uint64_t>(32u, std::max<uint64_t>(8u, fit_dft_block))
                : (fit_dflash_non_a4
                    ? (uint32_t) std::min<uint64_t>(128u, std::max<uint64_t>(32u, fit_dft_n_par * fit_dft_block))
                    : 128u);
            if (cparams_dft.n_ubatch > fit_dft_cap) {
                cparams_dft.n_ubatch = fit_dft_cap;
            }
            if (cparams_dft.n_batch > fit_dft_cap) {
                cparams_dft.n_batch = fit_dft_cap;
            }
            if (spec_mtp) {
                cparams_dft.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
                cparams_dft.type_k   = params_base.speculative.draft.cache_type_k;
                cparams_dft.type_v   = params_base.speculative.draft.cache_type_v;
            }
            cparams_dft.n_rs_seq = 0;

            std::vector<ggml_backend_dev_t> devs;
            uint32_t hp_ngl = 0;
            uint32_t hp_nct = 0;
            uint32_t hp_nex = 0;
            try {
                auto dmd = common_get_device_memory_data(
                    params_dft.model.path.c_str(), &mparams_dft, &cparams_dft,
                    devs, hp_ngl, hp_nct, hp_nex, GGML_LOG_LEVEL_ERROR);

                GGML_ASSERT(!params_base.fit_params_target.empty());
                size_t total = 0;

                std::vector<ggml_backend_dev_t> tgt_devices = params.devices;

                if (tgt_devices.empty()) {
                    for(size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                       tgt_devices.push_back(ggml_backend_dev_get(i));
                    }
                }

                for (size_t j = 0; j < devs.size(); ++j) {
                    const size_t bytes =
                        (measure_model_bytes ? dmd[j].mb.model : 0) +
                        dmd[j].mb.context +
                        dmd[j].mb.compute;
                    total += bytes;
                    for (size_t i = 0; i < tgt_devices.size(); i++) {
                        if (tgt_devices[i] == devs[j]) {
                            SRV_DBG("[spec] adding %.2f MiB to fit_params_target for device %s\n",
                                    bytes / (1024.0 * 1024.0), ggml_backend_dev_name(devs[j]));
                            params_base.fit_params_target[i] += bytes;
                            break;
                        }
                    }
                }
                SRV_INF("[spec] estimated memory usage of %s is %.2f MiB\n",
                        has_draft ? "draft model" : "MTP context",
                        total / (1024.0 * 1024.0));
            } catch (const std::exception & e) {
                SRV_ERR("[spec] failed to measure %s memory: %s\n",
                        has_draft ? "draft model" : "MTP context", e.what());
            }
        }
    }

    llama_init = common_init_from_params(params_base);

    // If a weight file changed while it was being loaded, the identity captured above may
    // not describe the weights now in memory: use a key no persisted snapshot can match.
    if (kv_snapshot_model_fid   != server_kv_snapshot_file_identity(params_base.model.path) ||
        kv_snapshot_experts_fid != server_kv_snapshot_experts_identity(params_base.moe_experts)) {
        SRV_WRN("%s", "model files changed while loading; persisted KV snapshots disabled for this model\n");
        const std::string unstable = "|fid=unstable-" + std::to_string(ggml_time_us());
        kv_snapshot_model_fid += unstable;
        kv_snapshot_experts_fid += unstable;
        kv_snapshot_draft_fid += unstable;
    }

    model_tgt = llama_init->model();
    ctx_tgt   = llama_init->context();

    if (model_tgt == nullptr) {
        SRV_ERR("failed to load model, '%s'\n", params_base.model.path.c_str());
        return false;
    }
    if (llama_model_has_residual_proj(model_tgt) && !params_base.residual_proj_path.empty()) {
        loaded_residual_proj_path = params_base.residual_proj_path;
    } else {
        loaded_residual_proj_path.clear();
    }

    // A model can load while its first context still fails (e.g. an MoE slot-bank
    // configuration rejected during llama_context construction). Dereferencing the
    // null context here would crash instead of reporting the load error.
    if (ctx_tgt == nullptr) {
        SRV_ERR("failed to create context, '%s'\n", params_base.model.path.c_str());
        return false;
    }

    vocab = llama_model_get_vocab(model_tgt);

    n_ctx = llama_n_ctx(ctx_tgt);

    add_bos_token = llama_vocab_get_add_bos(vocab);

    if (params_base.speculative.has_dft()) {
        // TODO speculative: move to common/speculative.cpp?
        const auto & params_spec = params_base.speculative.draft;

        SRV_INF("loading draft model '%s'\n", params_spec.mparams.path.c_str());

        auto params_dft = params_base;

        params_dft.devices      = params_spec.devices;
        params_dft.model        = params_spec.mparams;
        params_dft.n_gpu_layers = params_spec.n_gpu_layers;
        params_dft.cache_type_k = params_spec.cache_type_k;
        params_dft.cache_type_v = params_spec.cache_type_v;

        if (params_spec.cpuparams.n_threads > 0) {
            params_dft.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
            params_dft.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }

        params_dft.tensor_buft_overrides = params_spec.tensor_buft_overrides;

        // draft models (DFlash/DSpark/EAGLE3) are dense, not the qwen35moe target;
        // inheriting --moe-experts would try to open the target expert bank on the draft GGUF
        params_dft.moe_experts.clear();
        params_dft.moe_slot_bank = 0;
        params_dft.moe_k_prefill = 0;
        params_dft.moe_k_decode  = 0;
        params_dft.moe_k_decode_cycle.clear();
        params_dft.moe_k_decode_schedule.clear();

        auto mparams_dft = common_model_params_to_llama(params_dft);

        model_dft.reset(llama_model_load_from_file(params_dft.model.path.c_str(), mparams_dft));
        if (model_dft == nullptr) {
            SRV_ERR("failed to load draft model, '%s'\n", params_dft.model.path.c_str());
            return false;
        }
        // Same check as for the target, once the draft's weights are actually loaded.
        if (kv_snapshot_draft_fid != server_kv_snapshot_file_identity(params_base.speculative.draft.mparams.path)) {
            SRV_WRN("%s", "draft model files changed while loading; persisted draft KV snapshots disabled\n");
            kv_snapshot_draft_fid += "|fid=unstable-" + std::to_string(ggml_time_us());
        }

        try {
            common_speculative_validate_a4_models(params_base.speculative, model_tgt, model_dft.get());
        } catch (const std::exception & e) {
            SRV_ERR("A4 draft/target model pairing rejected: %s\n", e.what());
            return false;
        }

        auto cparams = common_context_params_to_llama(params_dft);
        // A4 reads the draft pre-norm channel per token; any pooling mode other than NONE
        // makes llama_context skip that readback and leave stale/zero bytes in the buffer.
        if (params_base.speculative.a4_selected()) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        }

        const bool spec_mtp = std::find(params_base.speculative.types.begin(),
                                        params_base.speculative.types.end(),
                                        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end();
        if (spec_mtp) {
            cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        }

        // note: for small models maybe we can set this to the maximum possible draft from all speculative types
        //       the extra memory for small models is likely negligible?
        cparams.n_rs_seq = 0;
        const bool is_dflash_non_a4 =
            !params_base.speculative.a4_selected() &&
            std::find(params_base.speculative.types.begin(),
                      params_base.speculative.types.end(),
                      COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) != params_base.speculative.types.end();
        const bool is_dspine_draft = llama_model_is_dspine(model_dft.get());
        const uint64_t dft_n_par = std::max<uint32_t>(1u, cparams.n_seq_max);
        const uint64_t dft_block = (uint64_t) std::max<int32_t>(1, params_base.speculative.draft.n_max) + 1u;
        const uint32_t dft_min_cap = (uint32_t) std::min<uint64_t>(
            128u, std::max<uint64_t>(32u, dft_n_par * dft_block));
        const uint32_t dft_ubatch_cap = is_dspine_draft
            ? (uint32_t) std::min<uint64_t>(32u, std::max<uint64_t>(8u, dft_block))
            : (is_dflash_non_a4 ? dft_min_cap : 128u);
        if (cparams.n_ubatch > dft_ubatch_cap) {
            cparams.n_ubatch = dft_ubatch_cap;
        }
        if (cparams.n_batch > dft_ubatch_cap) {
            cparams.n_batch = dft_ubatch_cap;
        }
        // Protect draft context at ultra-long target contexts (64K-128K):
        // - Never exceed the draft model's native n_ctx_train.
        // - Non-SWA drafts (e.g. DSpark / simple draft) scale linearly with context
        //   (at 32K: 85 MiB Q8_0 / 160 MiB F16 for 5L MiniCPM5 DSpark, or 170/320 MiB
        //   for 512-dim); cap their per-slot context at 32K (or LLAMA_DRAFT_MAX_CTX)
        //   so speculative decoding smoothly falls back to lossless target decoding
        //   past the safe ceiling. SWA drafts (e.g. Qwen4 DFlash2 with n_swa=2048)
        //   keep a constant ~11 MiB KV cache and stay full.
        {
            const uint32_t dft_n_ctx_train = (uint32_t) llama_model_n_ctx_train(model_dft.get());
            const bool dft_has_swa = llama_model_n_swa(model_dft.get()) > 0 && !cparams.swa_full;
            const uint32_t n_par = std::max<uint32_t>(1u, cparams.n_seq_max);
            uint32_t dft_slot_ctx = cparams.n_ctx > 0 ? (cparams.n_ctx / n_par) : 0;
            uint32_t dft_cap = dft_slot_ctx;
            if (dft_n_ctx_train > 0 && dft_cap > dft_n_ctx_train) {
                dft_cap = dft_n_ctx_train;
            }
            if (!dft_has_swa && dft_cap > 32768u) {
                dft_cap = std::min(dft_cap, runtime_cfg.draft_max_ctx);
            }
            if (dft_cap > 0 && dft_cap < dft_slot_ctx) {
                SRV_INF("capping draft context size %u -> %u per slot (n_ctx_train=%u, swa=%d); "
                        "speculative decoding will auto-fallback past draft limit\n",
                        dft_slot_ctx, dft_cap, dft_n_ctx_train, dft_has_swa ? 1 : 0);
                cparams.n_ctx = dft_cap * n_par;
                dft_slot_ctx = dft_cap;
            }

            // Auto-enable Hadamard-rotated Q8_0 draft KV for wide-SWA DFlash drafts
            // (n_swa >= 8192 when effective per-slot context >= 8192) when target KV is Q8_0
            // and -ctkd/-ctvd were not explicitly overridden. Narrow SWA (<= 4096) stays F16.
            const int32_t eff_dft_n_swa = !cparams.swa_full ? llama_model_n_swa(model_dft.get()) : 0;
            char dft_arch_buf[64] = {};
            const bool is_dflash_arch =
                llama_model_meta_val_str(model_dft.get(), "general.architecture", dft_arch_buf, sizeof(dft_arch_buf)) > 0 &&
                std::strcmp(dft_arch_buf, "dflash") == 0;
            uint32_t dft_head_k = 0;
            uint32_t dft_head_v = 0;
            if (is_dflash_arch) {
                const int32_t n_embd_d = llama_model_n_embd(model_dft.get());
                const int32_t n_head_d = llama_model_n_head(model_dft.get());
                const uint32_t default_head = (n_embd_d > 0 && n_head_d > 0)
                    ? static_cast<uint32_t>(n_embd_d / n_head_d)
                    : 0u;
                auto parse_meta_u32 = [&](const char * key, uint32_t fallback) -> uint32_t {
                    char vbuf[32] = {};
                    if (llama_model_meta_val_str(model_dft.get(), key, vbuf, sizeof(vbuf)) > 0) {
                        char * end = nullptr;
                        const long long v = std::strtoll(vbuf, &end, 10);
                        if (end != vbuf && *end == '\0' && v > 0 && v <= 65536) {
                            return static_cast<uint32_t>(v);
                        }
                    }
                    return fallback;
                };
                dft_head_k = parse_meta_u32("dflash.attention.key_length", default_head);
                dft_head_v = parse_meta_u32("dflash.attention.value_length", default_head);
            }
            const uint32_t eff_dft_slot_ctx = dft_slot_ctx > 0 ? dft_slot_ctx : (dft_n_ctx_train / n_par);
            if (server_dflash_should_auto_q8_draft_kv(
                    is_dflash_arch, eff_dft_n_swa, eff_dft_slot_ctx,
                    params_base.cache_type_k, params_base.cache_type_v,
                    params_spec.cache_type_k_explicit, params_spec.cache_type_v_explicit,
                    cparams.type_k, cparams.type_v,
                    dft_head_k, dft_head_v)) {
                cparams.type_k = GGML_TYPE_Q8_0;
                cparams.type_v = GGML_TYPE_Q8_0;
                SRV_INF("auto-enabling Hadamard-rotated Q8_0 draft KV for wide-SWA draft "
                        "(n_swa=%d, slot_ctx=%u, head_k=%u, head_v=%u)\n",
                        eff_dft_n_swa, eff_dft_slot_ctx, dft_head_k, dft_head_v);
            }
        }
        // a DFlash/DSpark draft ships no token embedding or lm head of its own and reads both
        // from the target model through this link
        cparams.ctx_other = ctx_tgt;
        ctx_dft.reset(llama_init_from_model(model_dft.get(), cparams));
        if (ctx_dft == nullptr) {
            SRV_ERR("%s", "failed to create draft context\n");
            return false;
        }

        ctx_dft_seq_rm_type = common_context_can_seq_rm(ctx_dft.get());
        dft_is_dflash_non_a4 = is_dflash_non_a4;
        dft_is_dspine = llama_model_is_dspine(model_dft.get());
        dft_swa_full = cparams.swa_full;
        dft_ctx_type = cparams.ctx_type;
        dft_type_k   = cparams.type_k;
        dft_type_v   = cparams.type_v;
        dft_is_feature_draft =
            dft_is_dspine ||
            std::find(params_base.speculative.types.begin(),
                      params_base.speculative.types.end(),
                      COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) != params_base.speculative.types.end() ||
            std::find(params_base.speculative.types.begin(),
                      params_base.speculative.types.end(),
                      COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) != params_base.speculative.types.end() ||
            std::find(params_base.speculative.types.begin(),
                      params_base.speculative.types.end(),
                      COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE) != params_base.speculative.types.end();
        const int32_t dft_n_swa = !cparams.swa_full ? llama_model_n_swa(model_dft.get()) : 0;
        dft_n_swa_active = dft_n_swa;
        dft_all_swa = (dft_n_swa > 0 && llama_model_is_all_swa(model_dft.get()))
            ? dft_n_swa
            : 0;
        dft_swa_sink = dft_n_swa > 0
            ? llama_model_n_swa_sink(model_dft.get())
            : 0;
        if (dft_swa_sink < 0 || dft_swa_sink >= dft_n_swa) {
            dft_swa_sink = 0;
        }

        params_base.speculative.draft.ctx_tgt = ctx_tgt;
        params_base.speculative.draft.ctx_dft = ctx_dft.get();
    } else if (std::find(params_base.speculative.types.begin(), params_base.speculative.types.end(),
                         COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end()) {
        SRV_INF("creating MTP draft context against the target model '%s'\n",
                params_base.model.path.c_str());

        auto cparams_mtp = common_context_params_to_llama(params_base);
        cparams_mtp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        cparams_mtp.type_k   = params_base.speculative.draft.cache_type_k;
        cparams_mtp.type_v   = params_base.speculative.draft.cache_type_v;
        cparams_mtp.n_rs_seq = 0;

        ctx_dft.reset(llama_init_from_model(model_tgt, cparams_mtp));
        if (ctx_dft == nullptr) {
            SRV_ERR("%s", "failed to create MTP context\n");
            return false;
        }

        ctx_dft_seq_rm_type = common_context_can_seq_rm(ctx_dft.get());
        dft_is_dflash_non_a4 = false;
        dft_is_dspine = false;
        dft_swa_full = cparams_mtp.swa_full;
        dft_ctx_type = cparams_mtp.ctx_type;
        dft_type_k   = cparams_mtp.type_k;
        dft_type_v   = cparams_mtp.type_v;
        dft_n_swa_active = 0;
        dft_is_feature_draft = false;
        dft_all_swa = 0;
        dft_swa_sink = 0;

        params_base.speculative.draft.ctx_tgt = ctx_tgt;
        params_base.speculative.draft.ctx_dft = ctx_dft.get();
    }

    if (has_mmproj) {
        if (!is_resume) {
            mtmd_helper_log_set_default(common_log_default_callback, nullptr);
        }

        mctx = mtmd_init_from_file(mmproj_path.c_str(), model_tgt, mparams);
        if (mctx == nullptr && mparams.use_gpu && std::chrono::steady_clock::now() < mmproj_retry_until) {
            SRV_WRN("%s\n", "retrying multimodal projector on CPU with the loaded text and draft models");
            mparams.use_gpu = false;
            mctx = mtmd_init_from_file(mmproj_path.c_str(), model_tgt, mparams);
            if (mctx != nullptr) {
                params_base.mmproj_use_gpu = false;
                params.mmproj_use_gpu = false;
            }
        }
        if (mctx == nullptr) {
            mmproj_load_failed = true;
            SRV_ERR("failed to load multimodal model, '%s'\n", mmproj_path.c_str());
            return false;
        }
        SRV_INF("loaded multimodal model, '%s'\n", mmproj_path.c_str());

        publish_mctx(mctx);
        mtmd_allow_image.store(mtmd_support_vision(mctx), std::memory_order_release);
        mtmd_allow_audio.store(mtmd_support_audio(mctx), std::memory_order_release);
        mtmd_ready.store(true, std::memory_order_release);

        if (params_base.ctx_shift) {
            params_base.ctx_shift = false;
            SRV_WRN("%s\n", "ctx_shift is not supported by multimodal, it will be disabled");
        }

        if (params_base.n_cache_reuse) {
            params_base.n_cache_reuse = 0;
            SRV_WRN("%s\n", "cache_reuse is not supported by multimodal, it will be disabled");
        }
    }

    if (!llama_memory_can_shift(llama_get_memory(ctx_tgt))) {
        if (params_base.ctx_shift) {
            params_base.ctx_shift = false;
            SRV_WRN("%s\n", "ctx_shift is not supported by this context, it will be disabled");
        }

        if (params_base.n_cache_reuse) {
            params_base.n_cache_reuse = 0;
            SRV_WRN("%s\n", "cache_reuse is not supported by this context, it will be disabled");
        }
    }

    if (llama_model_n_swa(model_tgt) == 0) {
        if (params_base.swa_full) {
            params_base.swa_full = false;
            SRV_WRN("%s\n", "swa_full is not supported by this model, it will be disabled");
        }
    }

    n_swa = params_base.swa_full ? 0 : llama_model_n_swa(model_tgt);
    n_swa_sink = n_swa > 0 ? llama_model_n_swa_sink(model_tgt) : 0;
    if (n_swa_sink < 0 || n_swa_sink >= n_swa) {
        n_swa_sink = 0;
    }

    // Necessary similarity of prompt for slot selection
    slot_prompt_similarity = params_base.slot_prompt_similarity;

    // setup slots
    SRV_INF("initializing slots, n_slots = %d\n", params_base.n_parallel);

    const int n_ctx_train = llama_model_n_ctx_train(model_tgt);

    int n_ctx_slot = llama_n_ctx_seq(ctx_tgt);
    if (n_ctx_slot > n_ctx_train) {
        SRV_WRN("the slot context (%d) exceeds the training context of the model (%d) - capping\n", n_ctx_slot, n_ctx_train);
        n_ctx_slot = n_ctx_train;
    }

    slots.clear();

    ctx_tgt_seq_rm_type = common_context_can_seq_rm(ctx_tgt);
    if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
        SRV_WRN("%s", "speculative decoding not supported by this context\n");
    }

    if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
        SRV_WRN("%s", "speculative decoding will use checkpoints\n");
    }

    // Qwen4 diagnostic (debug.mobiinfer.q4_force_ckpt=1):
    // force the target checkpoint path even when RS rollback is available.
    // This separates ring/snapshot state from kernel/graph behaviour.
    const bool q4_force_ckpt = q4diag::env_force_ckpt();
    if (q4_force_ckpt) {
        SRV_INF("%s", "Qwen4 diagnostic: force target checkpoints (LLAMA_Q4_FORCE_CKPT=1)\n");
    }

    // Qwen4 diagnostic (debug.mobiinfer.q4_rs_sync=1): add the per-cycle
    // target synchronization that the RS=0/checkpoint path gets implicitly
    // from update_tgt()/load_tgt().  It is a no-op when n_rs_seq == 0.
    if (q4_rs_sync) {
        SRV_INF("Qwen4 diagnostic: RS sync enabled (LLAMA_Q4_RS_SYNC=1, n_rs_seq=%u; "
                "synchronize after each target decode)\n", llama_n_rs_seq(ctx_tgt));
    }

    // initialize slots
    for (int i = 0; i < params_base.n_parallel; i++) {
        slots.emplace_back();
    }

    // G2-A4 (draft-pool) prototype: the pool ids live in the draft context and assume a
    // single drafting sequence. Refuse multi-slot servers here instead of aborting in the
    // middle of a decode.
    // TODO(G2-A4): per-seq pool slots + multi-sequence aux grouping.
    const bool a4_pool_arm = params_base.speculative.a4_selected();
    if (a4_pool_arm && params_base.n_parallel != 1) {
        SRV_ERR("G2-A4 (--spec-pool-size %d) currently supports --parallel 1 only (n_parallel = %d) - "
                "disabling speculative decoding\n", (int) params_base.speculative.draft.pool_size,
                (int) params_base.n_parallel);
    }

    if (!is_resume) {
        // q4-rs-probe (experimental, default off): run the rollback logits
        // matrix on this target context before speculative state is created
        // and before start_loop().  The probe restores seq 0 before
        // returning; failures never fail model loading.
        q4_rs_probe_run(model_tgt, ctx_tgt, params_base.model.path.c_str());
    }

    // try speculative decoding
    if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO && !(a4_pool_arm && params_base.n_parallel != 1)) {
        try {
            spec.reset(common_speculative_init(params_base.speculative, params_base.n_parallel));
        } catch (const std::exception & e) {
            SRV_ERR("failed to initialize speculative decoding context: %s\n", e.what());
        }
    }

    if (spec) {
        SRV_INF("%s", "speculative decoding context initialized\n");
        if (model_dft) {
            llama_model_compact_draft_vocab(model_dft.get());
        }
    } else {
        ctx_dft.reset();
        dft_n_swa_active = 0;
        dft_all_swa = 0;
        dft_swa_sink = 0;
        dft_swa_full = false;
        dft_ctx_type = LLAMA_CONTEXT_TYPE_DEFAULT;
        dft_type_k   = GGML_TYPE_F16;
        dft_type_v   = GGML_TYPE_F16;
        dft_is_dflash_non_a4 = false;
        dft_is_dspine = false;
        dft_is_feature_draft = false;
    }

    if (ctx_tgt) {
        llama_context_set_kv_restore_priority(ctx_tgt, spec != nullptr && ctx_dft != nullptr);
    }

    for (int i = 0; i < params_base.n_parallel; i++) {
        server_slot & slot = slots[i];

        slot.id      = i;
        slot.ctx_tgt = ctx_tgt;
        slot.ctx_dft = ctx_dft.get();
        slot.spec    = spec.get();
        slot.n_ctx   = n_ctx_slot;

        slot.mctx                   = mctx;
        slot.prompt.tokens.has_mtmd = mctx != nullptr;

        SLT_INF(slot, "new slot, n_ctx = %d\n", slot.n_ctx);

        slot.callback_on_release = [this](int id_slot) {
            kv_trim_pending = true;
            if (should_unload_mmproj_after_encode() && mtmd_ready.load(std::memory_order_acquire)) {
                mmproj_unload_pending = true;
            }
            queue_tasks.pop_deferred_task(id_slot);
        };

        slot.reset();
    }

    trace = runtime_cfg.trace;
    if (trace) {
        SRV_WRN("LLAMA_TRACE = %d\n", trace);
    }

    slots_debug = runtime_cfg.slots_debug;
    if (slots_debug) {
        SRV_WRN("LLAMA_SERVER_SLOTS_DEBUG = %d\n", slots_debug);
    }

    // the update_slots() logic will always submit a maximum of n_batch or n_parallel tokens
    // note that n_batch can be > n_ctx (e.g. for non-causal attention models such as BERT where the KV cache is not used)
    {
        const int32_t n_batch = llama_n_batch(ctx_tgt);
        batch_cap = std::max(n_batch, params_base.n_parallel);
        // 分配 embd 缓冲：路线 A 会把「文本 + 图像」整段当 embedding 送（见
        // prefill_media_embd_batch）。纯文本批次仍走 token 路径，不碰这块缓冲。
        // 代价 = batch_cap × n_embd × 4 字节。
        batch = llama_batch_init(batch_cap, llama_model_n_embd(model_tgt), 1);

        // llama_batch_init() 在 embd != 0 时**不分配 token 缓冲**（两者二选一），
        // 但服务器的正常解码走的正是 token 路径，所以这里把 token 缓冲补上。
        // 两段内存不会同时被使用：路线 A 的 embedding 批次不看 token，普通批次不看 embd。
        batch.token = (llama_token *) malloc(sizeof(llama_token) * (size_t) batch_cap);

        // llama_batch_init() 只按 n_tokens 分配 pos，但 M-RoPE 的 **embedding** 批次
        // 每个 token 要 n_pos_per_embd 个位置（见 llama-batch.cpp 的 ubatch_add：
        // 源偏移 = j*n_tokens）。路线 A 正好用得到，所以这里按 n_tokens*n_pos_per_embd
        // 重新分配。（mtmd-helper 的 decode_embd_batch 也是自己另开 pos 数组，同理。）
        const int32_t n_pos_per_embd = (mctx != nullptr) ? 4 : 1;
        batch_pos_cap_mult = 1;
        if (n_pos_per_embd > 1) {
            free(batch.pos);
            batch.pos = (llama_pos *) malloc(sizeof(llama_pos) * (size_t) batch_cap * n_pos_per_embd);
            batch_pos_cap_mult = n_pos_per_embd;
        }
    }

    if (params_base.cache_ram_mib != 0) {
        if (params_base.cache_ram_mib < 0) {
            SRV_INF("prompt cache is enabled, size limit: %s\n", "no limit");
        } else {
            SRV_INF("prompt cache is enabled, size limit: %d MiB\n", params_base.cache_ram_mib);
        }
        SRV_INF("%s", "use `--cache-ram 0` to disable the prompt cache\n");

        prompt_cache = std::make_unique<server_prompt_cache>(params_base.cache_ram_mib, n_ctx);
    } else {
        SRV_INF("%s", "prompt cache is disabled - use `--cache-ram N` to enable it\n");
    }
    SRV_INF("%s", "for more info see https://github.com/ggml-org/llama.cpp/pull/16391\n");

    if (params_base.n_ctx_checkpoints > 0) {
        SRV_INF("context checkpoints enabled, max = %d, min spacing = %d\n",
                params_base.n_ctx_checkpoints, params_base.checkpoint_min_step);
    } else {
        SRV_INF("%s", "context checkpoints disabled\n");
    }

    if (!params_base.model_alias.empty()) {
        // backward compat: use first alias as model name
        model_name = *params_base.model_alias.begin();
    } else if (!params_base.model.name.empty()) {
        model_name = params_base.model.name;
    } else {
        // fallback: derive model name from file name
        auto model_path = std::filesystem::path(params_base.model.path);
        model_name = model_path.filename().string();
    }

    model_aliases = params_base.model_alias;
    model_tags    = params_base.model_tags;

    // propagate new defaults back to caller
    params = params_base;

    if (!is_resume) {
        return init();
    }

    return true;
}

// unlike load_model(), this is only called once during initialization
bool server_context_impl::init() {
    GGML_ASSERT(ctx_tgt   != nullptr);
    GGML_ASSERT(model_tgt != nullptr);

    GGML_ASSERT(!sleeping);

    // wiring up server queues
    queue_tasks.on_new_task([this](server_task && task) {
        process_single_task(std::move(task));
    });
    queue_tasks.on_update_slots([this]() {
        update_slots();
    });
    queue_tasks.on_sleeping_state([this](bool sleeping) {
        handle_sleeping_state(sleeping);
    });

    metrics.init();

    if (params_base.cache_idle_slots) {
        if (!params_base.kv_unified) {
            SRV_WRN("%s", "--cache-idle-slots requires --kv-unified, disabling\n");
            params_base.cache_idle_slots = false;
        } else if (params_base.cache_ram_mib == 0) {
            SRV_WRN("%s", "--cache-idle-slots requires --cache-ram, disabling\n");
            params_base.cache_idle_slots = false;
        } else {
            SRV_INF("%s", "idle slots will be saved to prompt cache and cleared upon starting a new task\n");
            SRV_DBG("%s", "__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__\n");
        }
    }

    // populate UI settings (from either new ui_config_json or deprecated webui_config_json)
    {
        const std::string & cfg = !params_base.ui_config_json.empty()
            ? params_base.ui_config_json
            : params_base.webui_config_json;
        if (!cfg.empty()) {
            try {
                json json_settings = json::parse(cfg);
                json_ui_settings = json_settings;
                json_webui_settings = json_settings; // deprecated: keep in sync
            } catch (const std::exception & e) {
                SRV_ERR("%s: failed to parse UI config: %s\n", __func__, e.what());
                return false;
            }
        }
    }

    // populate chat template params
    {
        common_chat_templates_ptr chat_templates;

        try {
            chat_templates = common_chat_templates_init(model_tgt, params_base.chat_template);

            LOG_INF("%s: chat template, example_format: '%s'\n", __func__,
                common_chat_format_example(chat_templates.get(), params_base.use_jinja, params_base.default_template_kwargs).c_str());

        } catch (const std::exception & e) {
            SRV_ERR("%s: chat template parsing error: %s\n", __func__, e.what());
            SRV_ERR("%s: please consider disabling jinja via --no-jinja, or use a custom chat template via --chat-template\n", __func__);
            SRV_ERR("%s: for example: --no-jinja --chat-template chatml\n", __func__);
            return false;
        }

        // thinking is enabled if:
        // 1. It's not explicitly disabled via --reasoning off
        // 2. The chat template supports it
        const bool template_supports_thinking = params_base.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
        const bool enable_thinking = params_base.enable_reasoning != 0 && template_supports_thinking;
        SRV_INF("%s: chat template, thinking = %d\n", __func__, enable_thinking);

        chat_params = {
            /* use_jinja             */ params_base.use_jinja,
            /* prefill_assistant     */ params_base.prefill_assistant,
            /* reasoning_format      */ params_base.reasoning_format,
            /* chat_template_kwargs  */ params_base.default_template_kwargs,
            /* tmpls                 */ std::move(chat_templates),
            /* allow_image           */ mctx ? mtmd_support_vision(mctx) : false,
            /* allow_audio           */ mctx ? mtmd_support_audio (mctx) : false,
            /* enable_thinking       */ enable_thinking,
            /* reasoning_budget      */ params_base.sampling.reasoning_budget_tokens,
            /* reasoning_budget_msg  */ params_base.sampling.reasoning_budget_message,
            /* media_path            */ params_base.media_path,
            /* force_pure_content    */ params_base.force_pure_content_parser
        };
    }

    return true;
}

//
// server_context (public API)
//

server_context::server_context() : impl(new server_context_impl()) {}
server_context::~server_context() = default;

bool server_context::load_model(common_params & params, std::chrono::steady_clock::time_point mmproj_retry_until) {
    return impl->load_model(params, mmproj_retry_until);
}

bool server_context::mmproj_load_failed() const {
    return impl->mmproj_load_failed;
}

void server_context::set_deferred_mmproj(server_deferred_mmproj_config config) {
    impl->set_deferred_mmproj(std::move(config));
}

bool server_context::has_deferred_mmproj() const {
    return impl->has_deferred_mmproj();
}

bool server_context::is_mmproj_loaded() const {
    return impl->is_mtmd_ready();
}

bool server_context::has_mmproj_context() const {
    return impl->get_mctx() != nullptr;
}

void server_context::start_loop() {
    auto & params = impl->params_base;
    impl->queue_tasks.start_loop(params.sleep_idle_seconds * 1000);
}

void server_context::terminate() {
    impl->queue_tasks.terminate();
    impl->queue_results.wakeup();
}

void server_context::restart_after_park() {
    if (!impl) {
        return;
    }
    impl->queue_tasks.restart_after_park();
    impl->queue_results.restart_after_park();
    impl->batch_is_embd = false;
    if (impl->batch.token != nullptr || impl->batch.embd != nullptr) {
        common_batch_clear(impl->batch);
    }
    impl->next_draft_slot     = 0;
    impl->n_empty_consecutive = 0;
    impl->kv_trim_pending     = false;
    impl->mmproj_unload_pending = false;
    impl->thermal_guard.reset_streak();
    for (auto & slot : impl->slots) {
        slot.state = SLOT_STATE_IDLE;
        if (impl->ctx_tgt != nullptr) {
            slot.prompt_clear(/*allow_processing=*/true);
            slot.reset();
        }
        slot.spec_ckpt.data_tgt.shrink_to_fit();
        slot.spec_ckpt.data_dft.shrink_to_fit();
    }
    if (impl->prompt_cache) {
        impl->prompt_cache->states.clear();
    }
    if (impl->ctx_tgt != nullptr) {
        (void) llama_context_kv_ensure_resident(impl->ctx_tgt);
        (void) llama_context_kv_restore_streaming_if_unpinned(impl->ctx_tgt);
    }
    if (impl->ctx_dft) {
        (void) llama_context_kv_ensure_resident(impl->ctx_dft.get());
        (void) llama_context_kv_restore_streaming_if_unpinned(impl->ctx_dft.get());
    }
}

void server_context::wakeup() {
    impl->queue_tasks.wakeup();
}

void server_context::wakeup_responses() {
    impl->queue_results.wakeup();
}

llama_model * server_context::get_llama_model() const {
    return (impl && !impl->sleeping) ? impl->model_tgt : nullptr;
}

llama_context * server_context::get_llama_context() const {
    return (impl && !impl->sleeping) ? impl->ctx_tgt : nullptr;
}

size_t server_context::kv_flash_offload(
        bool                          idle_full_evict,
        const std::function<bool()> & should_stop) {
    if (!impl || impl->queue_tasks.is_terminated()) {
        return 0;
    }
    auto rd = impl->get_response_reader();
    server_task task(SERVER_TASK_TYPE_KV_FLASH_OFFLOAD);
    task.id                               = rd.get_new_id();
    task.kv_flash_offload.idle_full_evict = idle_full_evict;
    rd.post_task(std::move(task));
    auto res = rd.next([this, &should_stop]() {
        return impl->queue_tasks.is_terminated() || (should_stop && should_stop());
    });
    if (!res || res->is_error()) {
        return 0;
    }
    auto * off_res = dynamic_cast<server_task_result_kv_flash_offload *>(res.get());
    return off_res ? off_res->freed_bytes : 0;
}

server_reset_conversation_result server_context::reset_conversation(
        int32_t                       reclaim_moe_low_mb,
        int32_t                       unload_mmproj_low_mb,
        bool                          wait_if_busy,
        const std::function<bool()> & should_stop,
        std::chrono::steady_clock::time_point deadline) {
    server_reset_conversation_result out{};
    if (!impl || impl->queue_tasks.is_terminated() || std::chrono::steady_clock::now() >= deadline) {
        return out;
    }
    auto abandoned = std::make_shared<std::atomic<bool>>(false);
    auto rd = impl->get_response_reader();
    server_task task(SERVER_TASK_TYPE_RESET_CONVERSATION);
    task.id                                      = rd.get_new_id();
    task.reset_conversation.reclaim_moe_low_mb   = reclaim_moe_low_mb;
    task.reset_conversation.unload_mmproj_low_mb = unload_mmproj_low_mb;
    task.reset_conversation.wait_if_busy         = wait_if_busy;
    task.reset_conversation.abandoned            = abandoned;
    rd.post_task(std::move(task));
    auto res = rd.next([this, &should_stop]() {
        return impl->queue_tasks.is_terminated() || (should_stop && should_stop());
    }, deadline);
    if (!res) {
        abandoned->store(true, std::memory_order_release);
        return out;
    }
    if (std::chrono::steady_clock::now() >= deadline) {
        // next() returns a received result even if its wait limit expired meanwhile;
        // do not acknowledge success once the caller's deadline has expired
        return out;
    }
    if (res->is_error()) {
        return out;
    }
    if (auto * reset_res = dynamic_cast<server_task_result_reset_conversation *>(res.get())) {
        out.ok                           = reset_res->ok;
        out.skipped_busy                 = reset_res->skipped_busy;
        out.mmproj_unloaded              = reset_res->mmproj_unloaded;
        out.erased_tokens                = reset_res->erased_tokens;
        out.cleared_checkpoints          = reset_res->cleared_checkpoints;
        out.cleared_prompt_cache_entries = reset_res->cleared_prompt_cache_entries;
        out.kv_trimmed_bytes             = reset_res->kv_trimmed_bytes;
        out.moe_freed_bytes              = reset_res->moe_freed_bytes;
    }
    return out;
}

llama_context * server_context::get_draft_context() const {
    return impl->ctx_dft.get();
}

server_response_reader server_context::get_response_reader() {
    return impl->get_response_reader();
}

server_context_meta server_context::get_meta() const {
    auto bos_id = llama_vocab_bos(impl->vocab);
    auto eos_id = llama_vocab_eos(impl->vocab);
    auto bos_token_str = bos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, bos_id, true) : "";
    auto eos_token_str = eos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, eos_id, true) : "";

    const bool has_mtmd = impl->is_mtmd_ready() || impl->can_load_or_reload_mmproj();
    return server_context_meta {
        /* build_info             */ std::string(llama_build_info()),
        /* model_name             */ impl->model_name,
        /* model_aliases          */ impl->model_aliases,
        /* model_tags             */ impl->model_tags,
        /* model_path             */ impl->params_base.model.path,
        /* has_mtmd               */ has_mtmd,
        /* has_inp_image          */ impl->allows_image(),
        /* has_inp_audio          */ impl->allows_audio(),
        /* json_ui_settings       */ impl->json_ui_settings,
        /* json_webui_settings    */ impl->json_webui_settings,  // Deprecated
        /* slot_n_ctx             */ impl->get_slot_n_ctx(),
        /* pooling_type           */ llama_pooling_type(impl->ctx_tgt),

        /* chat_params            */ impl->chat_params,
        /* chat_template_caps     */ common_chat_templates_get_caps(impl->chat_params.tmpls.get()),

        /* bos_token_str          */ bos_token_str,
        /* eos_token_str          */ eos_token_str,
        /* fim_pre_token          */ llama_vocab_fim_pre(impl->vocab),
        /* fim_sub_token          */ llama_vocab_fim_suf(impl->vocab),
        /* fim_mid_token          */ llama_vocab_fim_mid(impl->vocab),
        /* fim_pad_token          */ llama_vocab_fim_pad(impl->vocab),
        /* fim_rep_token          */ llama_vocab_fim_rep(impl->vocab),
        /* fim_sep_token          */ llama_vocab_fim_sep(impl->vocab),

        /* logit_bias_eog         */ impl->params_base.sampling.logit_bias_eog,

        /* model_vocab_type       */ llama_vocab_type(impl->vocab),
        /* model_vocab_n_tokens   */ llama_vocab_n_tokens(impl->vocab),
        /* model_n_ctx_train      */ llama_model_n_ctx_train(impl->model_tgt),
        /* model_n_embd_inp       */ llama_model_n_embd(impl->model_tgt),
        /* model_n_params         */ llama_model_n_params(impl->model_tgt),
        /* model_size             */ llama_model_size(impl->model_tgt),
    };
}

void server_context::on_sleeping_changed(std::function<void(bool)> callback) {
    impl->queue_tasks.on_sleeping_state(std::move(callback));
}

void server_context::set_moe_pressure_owner_cb(moe_pressure_owner_cb_t cb) {
    impl->moe_pressure_owner_cb.store(cb, std::memory_order_release);
}

void server_context::configure_kv_snapshot_store(
        const std::string & snapshot_dir,
        bool                enabled,
        uint64_t            max_bytes,
        size_t              max_entries,
        uint32_t            min_tokens) {
    std::shared_ptr<llama_kv_snapshot_store> new_store;
    if (!snapshot_dir.empty()) {
        llama_kv_snapshot_store_config cfg{};
        cfg.snapshot_dir = snapshot_dir;
        cfg.max_bytes    = max_bytes;
        cfg.max_entries  = max_entries;
        new_store = std::make_shared<llama_kv_snapshot_store>(cfg);
    }
    std::shared_ptr<llama_kv_snapshot_store> old_store;
    {
        std::lock_guard<std::mutex> lock(impl->kv_snapshot_mtx);
        impl->kv_snapshot_min_tokens = min_tokens;
        if (!impl->kv_snapshot_enabled_flag) {
            impl->kv_snapshot_enabled_flag = std::make_shared<std::atomic<bool>>(enabled);
        } else {
            impl->kv_snapshot_enabled_flag->store(enabled, std::memory_order_release);
        }
        old_store = std::move(impl->kv_snapshot_store);
        impl->kv_snapshot_store = std::move(new_store);
    }
}

void server_context::set_kv_snapshot_store(
        std::shared_ptr<llama_kv_snapshot_store> store,
        std::shared_ptr<std::atomic<bool>>       enabled_flag,
        uint32_t                                 min_tokens) {
    auto next_flag = enabled_flag
        ? std::move(enabled_flag)
        : std::make_shared<std::atomic<bool>>(false);
    std::shared_ptr<llama_kv_snapshot_store> old_store;
    std::shared_ptr<std::atomic<bool>>       old_flag;
    {
        std::lock_guard<std::mutex> lock(impl->kv_snapshot_mtx);
        old_store = std::move(impl->kv_snapshot_store);
        old_flag  = std::move(impl->kv_snapshot_enabled_flag);
        impl->kv_snapshot_store        = std::move(store);
        impl->kv_snapshot_enabled_flag = std::move(next_flag);
        impl->kv_snapshot_min_tokens   = min_tokens;
    }
}

void server_context::set_kv_snapshot_enabled(bool enabled) {
    std::shared_ptr<std::atomic<bool>> flag;
    {
        std::lock_guard<std::mutex> lock(impl->kv_snapshot_mtx);
        flag = impl->kv_snapshot_enabled_flag;
    }
    if (flag) {
        flag->store(enabled, std::memory_order_release);
    }
}

server_kv_snapshot_stats server_context::get_kv_snapshot_stats() const {
    std::shared_ptr<llama_kv_snapshot_store> store;
    {
        std::lock_guard<std::mutex> lock(impl->kv_snapshot_mtx);
        store = impl->kv_snapshot_store;
    }
    server_kv_snapshot_stats out{};
    if (store && store->is_open()) {
        const auto st = store->stats();
        out.total_bytes = st.total_bytes;
        out.max_bytes   = st.max_bytes;
        out.entry_count = st.entry_count;
        out.max_entries = st.max_entries;
        out.hits            = st.hits;
        out.misses          = st.misses;
        out.saves           = st.saves;
        out.evictions       = st.evictions;
        out.corrupt_removed = st.corrupt_removed;
    }
    return out;
}

void server_context::clear_kv_snapshots() {
    std::shared_ptr<llama_kv_snapshot_store> store;
    {
        std::lock_guard<std::mutex> lock(impl->kv_snapshot_mtx);
        store = impl->kv_snapshot_store;
    }
    if (store && store->is_open()) {
        store->clear_all();
    }
}

void server_context::set_checkpoint_budget_cb(checkpoint_budget_cb_t cb) {
    impl->checkpoint_budget_cb = std::move(cb);
}

void server_context::set_kv_diag_log_cb(kv_diag_log_cb_t cb) {
    std::lock_guard<std::mutex> lock(impl->kv_snapshot_mtx);
    impl->kv_diag_log_cb = std::move(cb);
}

result_mobi_diagnostics server_context::get_last_request_diagnostics() const {
    std::lock_guard<std::mutex> lock(impl->last_request_diag_mtx);
    return impl->last_request_diag;
}

void server_context::clear_last_request_diagnostics() {
    impl->record_last_request_diagnostics(result_mobi_diagnostics{});
}
