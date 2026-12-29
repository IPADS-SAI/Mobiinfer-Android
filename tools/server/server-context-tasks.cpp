#include "server-context-impl.h"

#include "log.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <utility>

// An older target-only client could save an independent slot using a .dft
// suffix. Before retiring a companion, compare the two sequence file headers
// and their complete prompts without allocating storage for the full prefix.
static bool slot_files_share_prompt(const std::string & target, const std::string & draft) {
    std::ifstream a(target, std::ios::binary);
    std::ifstream b(draft, std::ios::binary);
    auto read_equal = [&](auto & x, auto & y, size_t count) {
        const auto bytes = static_cast<std::streamsize>(count * sizeof(x[0]));
        return a.read(reinterpret_cast<char *>(x.data()), bytes) &&
               b.read(reinterpret_cast<char *>(y.data()), bytes) &&
               std::equal(x.begin(), x.begin() + count, y.begin());
    };
    std::array<uint32_t, 3> header_a, header_b;
    if (!read_equal(header_a, header_b, header_a.size()) ||
        header_a[0] != LLAMA_STATE_SEQ_MAGIC || header_a[1] != LLAMA_STATE_SEQ_VERSION) {
        return false;
    }
    std::array<llama_token, 256> tokens_a, tokens_b;
    size_t remaining = header_a[2];
    while (remaining) {
        const size_t n = std::min(remaining, tokens_a.size());
        if (!read_equal(tokens_a, tokens_b, n)) {
            return false;
        }
        remaining -= n;
    }
    return a.peek() != std::char_traits<char>::eof() && b.peek() != std::char_traits<char>::eof();
}

// The sequence writer publishes a single file by rename. When a draft is
// involved, keep the original target and draft recoverable until both writes
// have succeeded. Slot actions are serialized by the server worker.
static size_t save_slot_files(const server_slot & slot, const std::string & path, bool save_draft, bool require_draft) {
    namespace fs = std::filesystem;
    const auto & tokens = slot.prompt.tokens.get_tokens();
    const auto write = [&](llama_context * ctx, const std::string & file) {
        return llama_state_seq_save_file(ctx, file.c_str(), slot.id, tokens.data(), tokens.size());
    };

    const std::string draft = path + ".dft";
    std::error_code ec;
    const auto status = fs::symlink_status(draft, ec);
    if (ec && ec != std::errc::no_such_file_or_directory) {
        return 0;
    }
    const bool had_draft = fs::exists(status);
    if (!save_draft && !had_draft) {
        return write(slot.ctx_tgt, path);
    }
    if (had_draft && !fs::is_regular_file(status)) {
        return 0;
    }
    if (had_draft && !slot.ctx_dft &&
        (!fs::is_regular_file(path, ec) || !slot_files_share_prompt(path, draft))) {
        return 0;
    }

    const auto dir = fs::path(path).parent_path() / (".slot-save-" + std::to_string(ggml_time_us()));
    const auto staged = (dir / "target").string();
    const auto previous = dir / "previous";
    if (!fs::create_directory(dir, ec)) {
        return 0;
    }
    const size_t bytes = write(slot.ctx_tgt, staged);
    if (!bytes) {
        fs::remove(dir, ec);
        return 0;
    }

    if (had_draft) {
        fs::rename(draft, previous, ec);
        if (ec) {
            fs::remove(staged, ec);
            fs::remove(dir, ec);
            return 0;
        }
    }
    const bool wrote_draft = save_draft && write(slot.ctx_dft, draft) != 0;
    bool published = false;
    if (wrote_draft || !require_draft) {
        fs::rename(staged, path, ec);
        published = !ec;
    }
    if (published) {
        if (had_draft) {
            fs::remove(previous, ec);
        }
    } else {
        if (wrote_draft) {
            fs::remove(draft, ec);
        }
        if (had_draft) {
            fs::rename(previous, draft, ec);
            if (ec) {
                SRV_ERR("could not restore previous draft from %s\n", previous.string().c_str());
            }
        }
        fs::remove(staged, ec);
    }
    fs::remove(dir, ec); // keep the backup if rollback failed
    return published ? bytes : 0;
}

bool server_context_impl::reload_mmproj_weights_worker(std::string & err_msg) {
    if (mctx == nullptr) {
        err_msg = "multimodal projector is not initialized";
        return false;
    }
    if (mtmd_ready.load(std::memory_order_acquire) && mtmd_vision_loaded(mctx)) {
        mmproj_unload_pending = false;
        return true;
    }
    bool reloaded = false;
    try {
        if (deferred_mmproj_configured.load(std::memory_order_acquire) && deferred_mmproj.before_load) {
            deferred_mmproj.before_load(ctx_tgt, !params_base.mmproj_use_gpu);
        }
        reloaded = mtmd_vision_reload(mctx);
    } catch (const std::exception & e) {
        err_msg = std::string("failed to reload multimodal projector: ") + e.what();
        reloaded = false;
    } catch (...) {
        err_msg = "failed to reload multimodal projector: unknown error";
        reloaded = false;
    }
    if (!reloaded) {
        mmproj_load_failed = true;
        if (err_msg.empty()) {
            const std::string & path = !deferred_mmproj.path.empty() ? deferred_mmproj.path : params_base.mmproj.path;
            err_msg = path.empty()
                ? "failed to reload multimodal projector"
                : ("failed to reload multimodal projector: " + path);
        }
        SRV_ERR("%s\n", err_msg.c_str());
        return false;
    }
    const bool allow_img = mtmd_support_vision(mctx);
    const bool allow_aud = mtmd_support_audio(mctx);
    {
        std::lock_guard<std::mutex> lock(mctx_mtx);
        mmproj_load_failed = false;
        mmproj_unload_pending = false;
        mtmd_allow_image.store(allow_img, std::memory_order_release);
        mtmd_allow_audio.store(allow_aud, std::memory_order_release);
        mtmd_ready.store(true, std::memory_order_release);
    }
    SRV_INF("reloaded multimodal encoder weights on demand (use_gpu=%d, vision=%d, audio=%d)\n",
            params_base.mmproj_use_gpu ? 1 : 0, allow_img ? 1 : 0, allow_aud ? 1 : 0);
    if (deferred_mmproj_configured.load(std::memory_order_acquire) && deferred_mmproj.on_loaded) {
        deferred_mmproj.on_loaded(params_base.mmproj_use_gpu);
    }
    return true;
}

void server_context_impl::try_unload_mmproj_after_encode(bool allow_generating_slots) {
    if (!mmproj_unload_pending || !should_unload_mmproj_after_encode()) {
        return;
    }
    if (!mtmd_ready.load(std::memory_order_acquire)) {
        mmproj_unload_pending = false;
        return;
    }

    const bool has_real_mctx = (mctx != nullptr);
    const bool can_keep_shell_during_gen = has_real_mctx && allow_generating_slots;
    for (const auto & slot : slots) {
        if (slot.state == SLOT_STATE_IDLE) {
            continue;
        }
        if (can_keep_shell_during_gen && slot.state == SLOT_STATE_GENERATING) {
            continue;
        }
        return;
    }

    bool unloaded = false;
    bool dropped_shell = false;
    std::shared_ptr<mtmd_context> old_mctx;
    {
        std::lock_guard<std::mutex> lock(mctx_mtx);
        if (!mtmd_ready.load(std::memory_order_acquire)) {
            mmproj_unload_pending = false;
            return;
        }
        // Check queue_tasks.has_pending_work_tasks() while holding mctx_mtx so an
        // HTTP handler that pinned mctx_shared across rd.post_tasks() is guaranteed
        // to be observed either via use_count() > 1 or via its queued work task.
        if (queue_tasks.has_pending_work_tasks() ||
            (mctx_shared && mctx_shared.use_count() > 1)) {
            return;
        }

        if (mctx != nullptr) {
            mtmd_ready.store(false, std::memory_order_release);
            mtmd_vision_unload(mctx);
            unloaded = true;
        } else if (deferred_mmproj_configured.load(std::memory_order_acquire)) {
            mtmd_ready.store(false, std::memory_order_release);
            mtmd_allow_image.store(deferred_mmproj.allow_image, std::memory_order_release);
            mtmd_allow_audio.store(deferred_mmproj.allow_audio, std::memory_order_release);
            params_base.mmproj.path.clear();
            old_mctx = std::move(mctx_shared);
            mctx = nullptr;
            mctx_atomic.store(nullptr, std::memory_order_release);
            for (auto & slot : slots) {
                slot.mctx                   = nullptr;
                slot.prompt.tokens.has_mtmd = false;
            }
            unloaded = true;
            dropped_shell = true;
        }
        mmproj_unload_pending = false;
    }
    old_mctx.reset();

    if (unloaded) {
        SRV_INF("unloaded multimodal encoder weights after vision encode (shell_retained=%d)\n",
                dropped_shell ? 0 : 1);
        if (deferred_mmproj_configured.load(std::memory_order_acquire) && deferred_mmproj.on_unloaded) {
            deferred_mmproj.on_unloaded();
        }
    }
}

void server_context_impl::process_single_task(server_task && task) {
    switch (task.type) {
        case SERVER_TASK_TYPE_COMPLETION:
        case SERVER_TASK_TYPE_INFILL:
        case SERVER_TASK_TYPE_EMBEDDING:
        case SERVER_TASK_TYPE_RERANK:
            {
                // special case: if input is provided via CLI, tokenize it first
                // otherwise, no need to tokenize as it's already done inside the HTTP thread
                if (task.cli) {
                    if (!tokenize_cli_input(task)) {
                        break;
                    }
                }

                const int id_slot = task.id_slot;
                const int id_task = task.id;

                server_slot * slot = id_slot != -1 ? get_slot_by_id(id_slot) : get_available_slot(task);

                //
                // slot scheduling logic
                //

                if (slot == nullptr) {
                    // if no slot is available, we defer this task for processing later
                    SRV_DBG("no slot is available, defer task, id_task = %d\n", id_task);
                    queue_tasks.defer(std::move(task));
                    break;
                }

                if (slot->is_processing()) {
                    // if requested slot is unavailable, we defer this task for processing later
                    SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", id_task);
                    queue_tasks.defer(std::move(task));
                    break;
                }

                if (task.is_parent()) {
                    // try getting free slots for all child tasks
                    size_t n_child_tasks = task.child_tasks.size();
                    std::vector<server_slot *> child_slots = get_free_slots(n_child_tasks, slot->id);
                    if (child_slots.size() < n_child_tasks) {
                        SRV_DBG("not enough free slots for child tasks, n_free = %zu, n_children = %zu, defer task, id_task = %d\n", child_slots.size(), n_child_tasks, id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }
                    if (!launch_slots_with_parent_task(*slot, child_slots, std::move(task))) {
                        SRV_ERR("failed to launch slot with parent task, id_task = %d\n", id_task);
                        break; // drop the task
                    }
                } else if (!launch_slot_with_task(*slot, std::move(task))) {
                    SRV_ERR("failed to launch slot with task, id_task = %d\n", id_task);
                    break; // drop the task
                }

                if (params_base.cache_idle_slots) {
                    for (auto & s : slots) {
                        if (!s.is_processing()) {
                            slot_save_and_clear(s);
                        }
                    }
                }
            } break;
        case SERVER_TASK_TYPE_CANCEL:
            {
                // release slot linked with the task id
                for (auto & slot : slots) {
                    if (slot.task && slot.task->id == task.id_target) {
                        if (slot.is_processing()) {
                            record_last_request_diagnostics(build_slot_diagnostics(slot));
                        }
                        slot.release();
                        break;
                    }
                }
            } break;
        case SERVER_TASK_TYPE_NEXT_RESPONSE:
            {
                // do nothing
            } break;
        case SERVER_TASK_TYPE_METRICS:
            {
                json slots_data = json::array();

                int n_idle_slots       = 0;
                int n_processing_slots = 0;

                for (server_slot & slot : slots) {
                    json slot_data = slot.to_json(slots_debug == 0);

                    if (slot.is_processing()) {
                        n_processing_slots++;
                    } else {
                        n_idle_slots++;
                    }

                    slots_data.push_back(slot_data);
                }
                SRV_DBG("n_idle_slots = %d, n_processing_slots = %d\n", n_idle_slots, n_processing_slots);

                auto res = std::make_unique<server_task_result_metrics>();
                res->id                  = task.id;
                res->slots_data          = std::move(slots_data);
                res->n_idle_slots        = n_idle_slots;
                res->n_processing_slots  = n_processing_slots;
                res->n_tasks_deferred    = queue_tasks.queue_tasks_deferred_size();
                res->t_start             = metrics.t_start;

                res->n_prompt_tokens_processed_total = metrics.n_prompt_tokens_processed_total;
                res->t_prompt_processing_total       = metrics.t_prompt_processing_total;
                res->n_tokens_predicted_total        = metrics.n_tokens_predicted_total;
                res->t_tokens_generation_total       = metrics.t_tokens_generation_total;

                res->n_tokens_max = metrics.n_tokens_max;

                res->n_prompt_tokens_processed = metrics.n_prompt_tokens_processed;
                res->t_prompt_processing       = metrics.t_prompt_processing;
                res->n_tokens_predicted        = metrics.n_tokens_predicted;
                res->t_tokens_generation       = metrics.t_tokens_generation;

                res->n_decode_total          = metrics.n_decode_total;
                res->n_busy_slots_total      = metrics.n_busy_slots_total;

                if (task.metrics_reset_bucket) {
                    metrics.reset_bucket();
                }
                queue_results.send(std::move(res));
            } break;
        case SERVER_TASK_TYPE_SLOT_SAVE:
            {
                if (!check_no_mtmd(task.id)) {
                    break;
                }

                const int id_slot = task.slot_action.id_slot;
                server_slot * slot = get_slot_by_id(id_slot);
                if (slot == nullptr) {
                    send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                    break;
                }
                if (slot->is_processing()) {
                    // if requested slot is unavailable, we defer this task for processing later
                    SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                    queue_tasks.defer(std::move(task));
                    break;
                }

                if (!ensure_kv_resident_for_server("slot_save")) {
                    send_error(task, "Unable to save slot: failed to restore idle-offloaded KV cache", ERROR_TYPE_SERVER);
                    break;
                }

                const size_t token_count = slot->prompt.tokens.size();
                const int64_t t_start = ggml_time_us();

                std::string filename = task.slot_action.filename;
                std::string filepath = task.slot_action.filepath;

                const bool stateful_draft = ctx_dft && !dft_is_dspine && llama_get_memory(ctx_dft.get());
                const bool require_draft = stateful_draft && token_count > 0 && draft_requires_kv_snapshot(token_count);
                const bool save_draft = stateful_draft && draft_state_ready_for_snapshot(*slot, token_count);
                if (require_draft && !save_draft) {
                    send_error(task, "Unable to save slot: required draft state is incomplete", ERROR_TYPE_SERVER);
                    break;
                }

                const size_t nwrite = save_slot_files(*slot, filepath, save_draft, require_draft);
                if (nwrite == 0) {
                    send_error(task, "Unable to save slot: failed to write the sequence state", ERROR_TYPE_SERVER);
                    break;
                }

                const int64_t t_end = ggml_time_us();
                const double t_save_ms = (t_end - t_start) / 1000.0;

                auto res = std::make_unique<server_task_result_slot_save_load>();
                res->id       = task.id;
                res->id_slot  = id_slot;
                res->filename = filename;
                res->is_save  = true;
                res->n_tokens = token_count;
                res->n_bytes  = nwrite;
                res->t_ms     = t_save_ms;
                queue_results.send(std::move(res));
            } break;
        case SERVER_TASK_TYPE_SLOT_RESTORE:
            {
                if (!check_no_mtmd(task.id)) break;
                const int id_slot = task.slot_action.id_slot;
                server_slot * slot = get_slot_by_id(id_slot);
                if (slot == nullptr) {
                    send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                    break;
                }
                if (slot->is_processing()) {
                    // if requested slot is unavailable, we defer this task for processing later
                    SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                    queue_tasks.defer(std::move(task));
                    break;
                }

                // If other slots hold cached prompts under IDLE_EVICT, restore them first
                // (or cleanly reset stale slots if restore fails) before overwriting this slot.
                (void) ensure_kv_resident_for_server("slot_restore");

                const int64_t t_start = ggml_time_us();

                std::string filename = task.slot_action.filename;
                std::string filepath = task.slot_action.filepath;

                // Clear any prior KV / indexer / recurrent / draft state on this slot BEFORE
                // loading the snapshot so dirty cells or non-zero ring heads from a previous
                // conversation (e.g. an in-session New Chat under paged KV) can never linger
                // alongside restored prefix cells.
                if (slots.size() == 1) {
                    llama_memory_clear(llama_get_memory(ctx_tgt), true);
                    if (ctx_dft) {
                        llama_memory_clear(llama_get_memory(ctx_dft.get()), true);
                    }
                } else {
                    common_context_seq_rm(ctx_tgt, slot->id, -1, -1);
                    if (ctx_dft) {
                        common_context_seq_rm(ctx_dft.get(), slot->id, -1, -1);
                    }
                }

                llama_tokens tokens;
                tokens.resize(slot->n_ctx);
                size_t token_count = 0;
                size_t nread = llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->id, tokens.data(), tokens.size(), &token_count);
                bool invalid_draft = false;
                if (nread > 0 && ctx_dft && !dft_is_dspine && llama_get_memory(ctx_dft.get()) != nullptr) {
                    const std::string dft_path = filepath + ".dft";
                    std::error_code dft_ec;
                    if (std::filesystem::is_regular_file(dft_path, dft_ec)) {
                        llama_tokens dft_tokens(slot->n_ctx);
                        size_t dft_token_count = 0;
                        const size_t dft_nread = llama_state_seq_load_file(
                                ctx_dft.get(), dft_path.c_str(), slot->id,
                                dft_tokens.data(), dft_tokens.size(), &dft_token_count);
                        // The target and draft are separate files. An interrupted save can
                        // leave a valid draft for a different prompt of the same length.
                        invalid_draft = dft_nread == 0 || dft_token_count != token_count ||
                            !std::equal(tokens.begin(), tokens.begin() + token_count, dft_tokens.begin()) ||
                            (token_count > 0 && !draft_state_ready_for_snapshot(*slot, token_count));
                    } else {
                        invalid_draft = token_count > 0 && draft_requires_kv_snapshot(token_count);
                    }
                }
                if (nread == 0 || invalid_draft) {
                    common_context_seq_rm(ctx_tgt, slot->id, -1, -1);
                    if (ctx_dft) {
                        common_context_seq_rm(ctx_dft.get(), slot->id, -1, -1);
                    }
                    if (spec) {
                        common_speculative_begin(spec.get(), slot->id, {});
                    }
                    slot->prompt.tokens.clear(); // KV may already been invalidated?
                    slot->prompt.checkpoints.clear();
                    slot->spec_ckpt.clear();
                    slot->prompt_cacheable           = false;
                    slot->kv_snapshot_prefix_pending = false;
                    send_error(task, invalid_draft
                            ? "Unable to restore slot: missing or mismatched draft state"
                            : "Unable to restore slot, no available space in KV cache or invalid slot save file",
                            ERROR_TYPE_INVALID_REQUEST);
                    break;
                }
                if (spec) {
                    common_speculative_begin(spec.get(), slot->id, {});
                }
                tokens.resize(token_count);
                slot->prompt.tokens.clear();
                slot->prompt.checkpoints.clear();
                slot->spec_ckpt.clear();
                slot->prompt_cacheable           = true;
                slot->kv_snapshot_prefix_pending = false;
                slot->prompt.tokens.insert(tokens);

                const int64_t t_end = ggml_time_us();
                const double t_restore_ms = (t_end - t_start) / 1000.0;

                auto res = std::make_unique<server_task_result_slot_save_load>();
                res->id       = task.id;
                res->id_slot  = id_slot;
                res->filename = filename;
                res->is_save  = false;
                res->n_tokens = token_count;
                res->n_bytes  = nread;
                res->t_ms     = t_restore_ms;
                queue_results.send(std::move(res));
            } break;
        case SERVER_TASK_TYPE_SLOT_ERASE:
            {
                if (!check_no_mtmd(task.id)) {
                    break;
                }
                const int id_slot = task.slot_action.id_slot;
                server_slot * slot = get_slot_by_id(id_slot);
                if (slot == nullptr) {
                    send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                    break;
                }
                if (slot->is_processing()) {
                    // if requested slot is unavailable, we defer this task for processing later
                    SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                    queue_tasks.defer(std::move(task));
                    break;
                }

                // Erase token cache
                const size_t n_erased = slot->prompt.tokens.size();

                bool other_slots_have_cache = false;
                for (const auto & s : slots) {
                    if (s.id != slot->id && (s.prompt.n_tokens() > 0 || !s.prompt.checkpoints.empty())) {
                        other_slots_have_cache = true;
                        break;
                    }
                }
                if (other_slots_have_cache) {
                    // In multi-slot mode, restore IDLE_EVICT first so erasing one slot
                    // does not bump clear_gen and invalidate sibling slots' snapshot.
                    (void) ensure_kv_resident_for_server("slot_erase");
                }

                slot->prompt_clear(false);
                if (!other_slots_have_cache) {
                    // Single-slot (or all other slots empty): drop any stale IDLE_EVICT
                    // snapshot without reading it back from Flash.
                    if (ctx_tgt) {
                        (void) llama_context_kv_ensure_resident(ctx_tgt);
                    }
                    if (ctx_dft) {
                        (void) llama_context_kv_ensure_resident(ctx_dft.get());
                    }
                }
                kv_trim_pending = true;
                if (are_all_slots_idle()) {
                    maybe_trim_kv_memory();
                }

                auto res = std::make_unique<server_task_result_slot_erase>();
                res->id       = task.id;
                res->id_slot  = id_slot;
                res->n_erased = n_erased;
                queue_results.send(std::move(res));
            } break;
        case SERVER_TASK_TYPE_GET_LORA:
            {
                // TODO @ngxson : make lora_adapters a dedicated member of server_context
                auto & loras = params_base.lora_adapters;
                auto res = std::make_unique<server_task_result_get_lora>();
                res->id = task.id;
                for (size_t i = 0; i < loras.size(); ++i) {
                    auto & lora = loras[i];
                    std::string alora_invocation_string = "";
                    const uint64_t n_alora_tokens = llama_adapter_get_alora_n_invocation_tokens(lora.ptr);
                    llama_tokens alora_invocation_tokens;
                    if (n_alora_tokens) {
                        const llama_token * alora_tokens = llama_adapter_get_alora_invocation_tokens(lora.ptr);
                        for (uint64_t j = 0; j < n_alora_tokens; ++j) {
                            alora_invocation_string += common_token_to_piece(vocab, alora_tokens[j]);
                            alora_invocation_tokens.push_back(alora_tokens[j]);
                        }
                    }
                    res->loras.push_back(server_task_result_get_lora::lora{
                        lora,
                        alora_invocation_string,
                        alora_invocation_tokens,
                    });
                }
                queue_results.send(std::move(res));
            } break;
        case SERVER_TASK_TYPE_SET_LORA:
            {
                auto new_loras = construct_lora_list(task.set_lora);
                // logging
                for (size_t i = 0; i < new_loras.size(); ++i) {
                    SRV_INF("set lora adapter idx=%zu scale=%f\n", i, new_loras[i].scale);
                }
                // TODO @ngxson : make lora_adapters a dedicated member of server_context
                params_base.lora_adapters = new_loras;
                auto res = std::make_unique<server_task_result_apply_lora>();
                res->id = task.id;
                queue_results.send(std::move(res));
            } break;
        case SERVER_TASK_TYPE_SET_RESIDUAL_PROJ:
            {
                // Serialize HTP0/backend buffer allocation and scale mutations strictly at
                // a turn boundary when all slots are idle (never concurrent with llama_decode).
                if (!are_all_slots_idle()) {
                    SRV_DBG("slots busy, deferring SET_RESIDUAL_PROJ task, id_task = %d\n", task.id);
                    queue_tasks.defer(std::move(task));
                    break;
                }
                const std::string & path  = task.residual_proj.path;
                const float         scale = task.residual_proj.scale;

                const bool prev_active = model_tgt != nullptr &&
                    llama_model_has_residual_proj(model_tgt) &&
                    llama_model_get_residual_proj_scale(model_tgt) > 0.0f;
                const float prev_scale = model_tgt ? llama_model_get_residual_proj_scale(model_tgt) : 0.0f;
                const std::string prev_path = loaded_residual_proj_path;

                bool ok = false;
                if (model_tgt && std::isfinite(scale) && scale >= 0.0f) {
                    if (scale == 0.0f) {
                        ok = (llama_model_set_residual_proj_scale(model_tgt, 0.0f) == 0);
                    } else if (!path.empty()) {
                        if (loaded_residual_proj_path == path && llama_model_has_residual_proj(model_tgt)) {
                            ok = (llama_model_set_residual_proj_scale(model_tgt, scale) == 0);
                        } else {
                            ok = (llama_model_load_residual_proj(model_tgt, path.c_str(), scale) == 0);
                            if (ok) {
                                loaded_residual_proj_path = path;
                            }
                        }
                    }
                }

                const bool next_active = model_tgt != nullptr &&
                    llama_model_has_residual_proj(model_tgt) &&
                    llama_model_get_residual_proj_scale(model_tgt) > 0.0f;
                const float next_scale = model_tgt ? llama_model_get_residual_proj_scale(model_tgt) : 0.0f;
                const bool state_changed = ok && (
                    prev_active != next_active ||
                    (next_active && (prev_scale != next_scale || prev_path != loaded_residual_proj_path)));

                if (state_changed) {
                    // Erase all slots' RAM KV/GDN caches so stock and adapted prefixes never mix.
                    for (auto & slot : slots) {
                        slot.prompt_clear(false);
                    }
                    if (ctx_tgt) {
                        (void) llama_context_kv_ensure_resident(ctx_tgt);
                    }
                    if (ctx_dft) {
                        (void) llama_context_kv_ensure_resident(ctx_dft.get());
                    }
                    kv_trim_pending = true;
                    maybe_trim_kv_memory();
                    SRV_INF("residual projection state changed (active=%d, scale=%.2f); cleared slot KV caches\n",
                            next_active ? 1 : 0, (double) next_scale);
                }

                auto res = std::make_unique<server_task_result_set_residual_proj>();
                res->id            = task.id;
                res->ok            = ok;
                res->state_changed = state_changed;
                queue_results.send(std::move(res));
            } break;
        case SERVER_TASK_TYPE_ENSURE_MMPROJ:
            {
                // Serialize lazy multimodal projector loading and slot/batch
                // mutation strictly at an idle turn boundary (never concurrent
                // with llama_decode).
                if (!are_all_slots_idle()) {
                    SRV_DBG("slots busy, deferring ENSURE_MMPROJ task, id_task = %d\n", task.id);
                    queue_tasks.defer(std::move(task));
                    break;
                }

                auto res = std::make_unique<server_task_result_ensure_mmproj>();
                res->id = task.id;

                if (mtmd_ready.load(std::memory_order_acquire)) {
                    mmproj_unload_pending = false;
                    res->ok          = true;
                    res->allow_image = mtmd_allow_image.load(std::memory_order_acquire);
                    res->allow_audio = mtmd_allow_audio.load(std::memory_order_acquire);
                    queue_results.send(std::move(res));
                    queue_tasks.pop_deferred_task(-2);
                    break;
                }

                if (task.prewarm_mmproj && should_unload_mmproj_after_encode()) {
                    res->prewarm_skip_reason = "unload_after_encode";
                    queue_results.send(std::move(res));
                    queue_tasks.pop_deferred_task(-2);
                    break;
                }

                // Weight-only reload path: when encoder weights were previously
                // unloaded after encoding, reload them into the retained shell
                // without discarding existing slot KV caches.
                if (mctx != nullptr) {
                    if (task.prewarm_mmproj && deferred_mmproj_configured.load(std::memory_order_acquire) &&
                        deferred_mmproj.can_prewarm && !deferred_mmproj.can_prewarm(ctx_tgt, !params_base.mmproj_use_gpu)) {
                        res->prewarm_skip_reason = "insufficient_headroom";
                        queue_results.send(std::move(res));
                        queue_tasks.pop_deferred_task(-2);
                        break;
                    }
                    std::string reload_err;
                    if (reload_mmproj_weights_worker(reload_err)) {
                        res->ok          = true;
                        res->allow_image = mtmd_allow_image.load(std::memory_order_acquire);
                        res->allow_audio = mtmd_allow_audio.load(std::memory_order_acquire);
                    } else {
                        res->ok    = false;
                        res->error = reload_err.empty() ? "failed to reload multimodal projector" : reload_err;
                    }
                    queue_results.send(std::move(res));
                    queue_tasks.pop_deferred_task(-2);
                    break;
                }

                if (!deferred_mmproj_configured.load(std::memory_order_acquire)) {
                    res->ok    = false;
                    res->error = "image input is not supported - hint: if this is unexpected, you may need to provide the mmproj";
                    queue_results.send(std::move(res));
                    queue_tasks.pop_deferred_task(-2);
                    break;
                }

                // Publishing a projector clears every text slot and the RAM
                // prompt cache. Only an actual media request may discard them.
                if (task.prewarm_mmproj && ((prompt_cache && !prompt_cache->states.empty()) ||
                        std::any_of(slots.begin(), slots.end(), [](const server_slot & slot) {
                            return !slot.prompt.tokens.empty() || !slot.prompt.checkpoints.empty();
                        }))) {
                    res->prewarm_skip_reason = "cached_prompt";
                    queue_results.send(std::move(res));
                    queue_tasks.pop_deferred_task(-2);
                    break;
                }

                mtmd_context * new_mctx = nullptr;
                bool actual_use_gpu = deferred_mmproj.use_gpu;
                bool allow_img = false;
                bool allow_aud = false;
                bool loaded_ok = false;
                std::string load_err;

                auto prepare_load = [&](bool is_cpu_fallback) {
                    const bool use_cpu = is_cpu_fallback || !actual_use_gpu;
                    if (task.prewarm_mmproj) {
                        if (deferred_mmproj.can_prewarm && !deferred_mmproj.can_prewarm(ctx_tgt, use_cpu)) {
                            res->prewarm_skip_reason = "insufficient_headroom";
                            return false;
                        }
                    } else if (deferred_mmproj.before_load) {
                        deferred_mmproj.before_load(ctx_tgt, use_cpu);
                    }
                    return true;
                };

                try {
                    if (deferred_mmproj.custom_loader) {
                        if (prepare_load(/*is_cpu_fallback=*/false)) {
                            const auto custom_res = deferred_mmproj.custom_loader(
                                    ctx_tgt, deferred_mmproj.path, actual_use_gpu);
                            loaded_ok = custom_res.ok;
                            allow_img = custom_res.allow_image;
                            allow_aud = custom_res.allow_audio;
                            load_err  = custom_res.error;
                        }
                    } else {
                        if (deferred_mmproj.path.empty()) {
                            load_err = "deferred mmproj path is empty";
                        } else {
                            std::ifstream probe_file(deferred_mmproj.path, std::ios::binary);
                            if (!probe_file) {
                                load_err = "failed to open multimodal projector: " + deferred_mmproj.path;
                            } else {
                                probe_file.close();
                                mtmd_context_params mparams = mtmd_context_params_default();
                                mparams.use_gpu          = deferred_mmproj.use_gpu;
                                mparams.print_timings    = false;
                                mparams.n_threads        = params_base.cpuparams.n_threads;
                                mparams.flash_attn_type  = params_base.flash_attn_type;
                                mparams.warmup           = deferred_mmproj.warmup;
                                mparams.image_min_tokens = deferred_mmproj.image_min_tokens > 0
                                    ? deferred_mmproj.image_min_tokens
                                    : params_base.image_min_tokens;
                                mparams.image_max_tokens = deferred_mmproj.image_max_tokens > 0
                                    ? deferred_mmproj.image_max_tokens
                                    : params_base.image_max_tokens;
                                mparams.image_max_slice_nums = deferred_mmproj.image_max_slice_nums != 0
                                    ? deferred_mmproj.image_max_slice_nums
                                    : params_base.image_max_slice_nums;
                                mparams.media_marker     = get_media_marker();

                                const auto retry_until = (mparams.use_gpu && deferred_mmproj.retry_timeout_ms > 0)
                                    ? std::chrono::steady_clock::now() + std::chrono::milliseconds(deferred_mmproj.retry_timeout_ms)
                                    : std::chrono::steady_clock::time_point{};

                                if (prepare_load(/*is_cpu_fallback=*/false)) {
                                    new_mctx = mtmd_init_from_file(deferred_mmproj.path.c_str(), model_tgt, mparams);
                                    if (!new_mctx && mparams.use_gpu && std::chrono::steady_clock::now() < retry_until &&
                                            prepare_load(/*is_cpu_fallback=*/true)) {
                                        SRV_WRN("%s\n", "lazy mmproj: retrying multimodal projector on CPU with the loaded text and draft models");
                                        mparams.use_gpu = false;
                                        new_mctx = mtmd_init_from_file(deferred_mmproj.path.c_str(), model_tgt, mparams);
                                    }
                                }
                                if (new_mctx != nullptr) {
                                    loaded_ok      = true;
                                    actual_use_gpu = mparams.use_gpu;
                                    allow_img      = mtmd_support_vision(new_mctx);
                                    allow_aud      = mtmd_support_audio(new_mctx);
                                } else if (res->prewarm_skip_reason.empty()) {
                                    load_err = "failed to load multimodal projector: " + deferred_mmproj.path;
                                }
                            }
                        }
                    }
                } catch (const std::exception & e) {
                    if (new_mctx != nullptr) {
                        mtmd_free(new_mctx);
                        new_mctx = nullptr;
                    }
                    loaded_ok = false;
                    load_err  = std::string("failed to load multimodal projector: ") + e.what();
                } catch (...) {
                    if (new_mctx != nullptr) {
                        mtmd_free(new_mctx);
                        new_mctx = nullptr;
                    }
                    loaded_ok = false;
                    load_err  = "failed to load multimodal projector: unknown error";
                }

                if (!res->prewarm_skip_reason.empty()) {
                    queue_results.send(std::move(res));
                    queue_tasks.pop_deferred_task(-2);
                    break;
                }

                if (!loaded_ok) {
                    mmproj_load_failed = true;
                    SRV_ERR("%s\n", load_err.c_str());
                    res->ok    = false;
                    res->error = load_err.empty() ? "failed to load multimodal projector" : load_err;
                    queue_results.send(std::move(res));
                    queue_tasks.pop_deferred_task(-2);
                    break;
                }

                // Ensure batch.pos has 4x M-RoPE/media-embd-batch capacity before publishing mctx.
                if (batch_pos_cap_mult < 4) {
                    llama_pos * new_pos = (llama_pos *) std::malloc(sizeof(llama_pos) * (size_t) batch_cap * 4);
                    if (new_pos == nullptr) {
                        if (new_mctx != nullptr) {
                            mtmd_free(new_mctx);
                            new_mctx = nullptr;
                        }
                        mmproj_load_failed = true;
                        res->ok    = false;
                        res->error = "failed to allocate multimodal batch positions";
                        queue_results.send(std::move(res));
                        queue_tasks.pop_deferred_task(-2);
                        break;
                    }
                    std::free(batch.pos);
                    batch.pos = new_pos;
                    batch_pos_cap_mult = 4;
                }

                params_base.mmproj.path    = deferred_mmproj.path;
                params_base.mmproj_use_gpu = actual_use_gpu;
                if (params_base.ctx_shift) {
                    params_base.ctx_shift = false;
                    SRV_WRN("%s\n", "ctx_shift is not supported by multimodal, it will be disabled");
                }
                if (params_base.n_cache_reuse) {
                    params_base.n_cache_reuse = 0;
                    SRV_WRN("%s\n", "cache_reuse is not supported by multimodal, it will be disabled");
                }
                if (prompt_cache) {
                    prompt_cache->states.clear();
                }
                for (auto & slot : slots) {
                    slot.prompt_clear(false);
                    slot.mctx                   = new_mctx;
                    slot.prompt.tokens.has_mtmd = true;
                }
                if (ctx_tgt) {
                    (void) llama_context_kv_ensure_resident(ctx_tgt);
                }
                if (ctx_dft) {
                    (void) llama_context_kv_ensure_resident(ctx_dft.get());
                }
                kv_trim_pending = true;
                maybe_trim_kv_memory();

                publish_mctx(new_mctx);
                mmproj_load_failed = false;
                mmproj_unload_pending = false;
                mtmd_allow_image.store(allow_img, std::memory_order_release);
                mtmd_allow_audio.store(allow_aud, std::memory_order_release);
                mtmd_ready.store(true, std::memory_order_release);

                SRV_INF("lazily loaded multimodal model, '%s' (use_gpu=%d, vision=%d, audio=%d)\n",
                        deferred_mmproj.path.c_str(),
                        actual_use_gpu ? 1 : 0,
                        allow_img ? 1 : 0,
                        allow_aud ? 1 : 0);

                if (deferred_mmproj.on_loaded) {
                    deferred_mmproj.on_loaded(actual_use_gpu);
                }

                res->ok          = true;
                res->allow_image = allow_img;
                res->allow_audio = allow_aud;
                queue_results.send(std::move(res));
                queue_tasks.pop_deferred_task(-2);
            } break;
        case SERVER_TASK_TYPE_SET_IMAGE_TOKEN_LIMITS:
            {
                if (!are_all_slots_idle()) {
                    SRV_DBG("slots busy, deferring SET_IMAGE_TOKEN_LIMITS task, id_task = %d\n", task.id);
                    queue_tasks.defer(std::move(task));
                    break;
                }

                const int next_min = task.image_token_limits.min_tokens;
                const int next_max = task.image_token_limits.max_tokens;
                const int next_slice = task.image_token_limits.max_slice_nums;
                params_base.image_min_tokens = next_min;
                params_base.image_max_tokens = next_max;
                if (next_slice != 0) {
                    params_base.image_max_slice_nums = next_slice;
                }
                if (deferred_mmproj_configured.load(std::memory_order_acquire)) {
                    deferred_mmproj.image_min_tokens = next_min;
                    deferred_mmproj.image_max_tokens = next_max;
                    if (next_slice != 0) {
                        deferred_mmproj.image_max_slice_nums = next_slice;
                    }
                }
                bool applied_live = false;
                if (mctx != nullptr) {
                    mtmd_set_image_token_limits(mctx, next_min, next_max);
                    if (next_slice != 0) {
                        mtmd_set_image_max_slice_nums(mctx, next_slice);
                    }
                    if (prompt_cache) {
                        prompt_cache->states.clear();
                    }
                    applied_live = true;
                }
                SRV_INF("updated image token limits: min=%d max=%d slice=%d (live_mctx=%d)\n",
                        next_min, next_max, params_base.image_max_slice_nums, applied_live ? 1 : 0);

                auto res = std::make_unique<server_task_result_set_image_token_limits>();
                res->id           = task.id;
                res->ok           = true;
                res->applied_live = applied_live;
                queue_results.send(std::move(res));
                queue_tasks.pop_deferred_task(-2);
            } break;
        case SERVER_TASK_TYPE_KV_FLASH_OFFLOAD:
            {
                // Serialize KV buffer release / flash offload strictly on the sole
                // start_loop() owner thread. Full IDLE_EVICT defers until every slot
                // is idle (including after any pending SERVER_TASK_TYPE_CANCEL drains).
                if (task.kv_flash_offload.idle_full_evict && !are_all_slots_idle()) {
                    SRV_DBG("slots busy, deferring KV_FLASH_OFFLOAD task, id_task = %d\n", task.id);
                    queue_tasks.defer(std::move(task));
                    break;
                }

                size_t freed_bytes = 0;
                if (ctx_tgt) {
                    if (task.kv_flash_offload.idle_full_evict) {
                        maybe_trim_kv_memory();
                    }
                    freed_bytes = llama_context_kv_flash_offload(
                            ctx_tgt, task.kv_flash_offload.idle_full_evict);
                }

                auto res = std::make_unique<server_task_result_kv_flash_offload>();
                res->id          = task.id;
                res->freed_bytes = freed_bytes;
                queue_results.send(std::move(res));
                queue_tasks.pop_deferred_task(-2);
            } break;
        case SERVER_TASK_TYPE_RESET_CONVERSATION:
            {
                if (task.reset_conversation.abandoned &&
                    task.reset_conversation.abandoned->load(std::memory_order_acquire)) {
                    queue_tasks.pop_deferred_task(-2);
                    break;
                }
                if (!are_all_slots_idle()) {
                    if (task.reset_conversation.wait_if_busy) {
                        SRV_DBG("slots busy, deferring RESET_CONVERSATION task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }
                    auto res = std::make_unique<server_task_result_reset_conversation>();
                    res->id           = task.id;
                    res->ok           = false;
                    res->skipped_busy = true;
                    queue_results.send(std::move(res));
                    queue_tasks.pop_deferred_task(-2);
                    break;
                }

                if (ctx_tgt) {
                    llama_synchronize(ctx_tgt);
                }
                if (ctx_dft) {
                    llama_synchronize(ctx_dft.get());
                }

                size_t kv_bytes_before = 0;
                if (ctx_tgt) {
                    kv_bytes_before += llama_memory_size_bytes(llama_get_memory(ctx_tgt));
                }
                if (ctx_dft) {
                    kv_bytes_before += llama_memory_size_bytes(llama_get_memory(ctx_dft.get()));
                }

                size_t erased_tokens       = 0;
                size_t cleared_checkpoints = 0;
                for (auto & slot : slots) {
                    erased_tokens       += slot.prompt.tokens.size();
                    cleared_checkpoints += slot.prompt.checkpoints.size();
                    slot.prompt_clear(false);
                    slot.spec_ckpt.data_tgt.shrink_to_fit();
                    slot.spec_ckpt.data_dft.shrink_to_fit();
                }

                size_t cleared_prompt_cache_entries = 0;
                if (prompt_cache) {
                    cleared_prompt_cache_entries = prompt_cache->states.size();
                    prompt_cache->states.clear();
                }

                // Clear any remaining KV/recurrent/flash-streaming backing storage across all
                // sequences, discard any stale IDLE_EVICT flash snapshot without reading it back,
                // and exit pressure-triggered Flash KV streaming (keeping 1M auto-streaming pinned)
                // so subsequent conversations regain full resident KV + speculative decoding speed.
                if (ctx_tgt) {
                    if (llama_memory_t mem = llama_get_memory(ctx_tgt)) {
                        llama_memory_clear(mem, false);
                    }
                    (void) llama_context_kv_ensure_resident(ctx_tgt);
                    (void) llama_context_kv_restore_streaming_if_unpinned(ctx_tgt);
                }
                if (ctx_dft) {
                    if (llama_memory_t mem = llama_get_memory(ctx_dft.get())) {
                        llama_memory_clear(mem, false);
                    }
                    (void) llama_context_kv_ensure_resident(ctx_dft.get());
                    (void) llama_context_kv_restore_streaming_if_unpinned(ctx_dft.get());
                }

                size_t kv_trimmed = 0;
                kv_trim_pending = false;
                if (ctx_tgt) {
                    kv_trimmed += llama_memory_trim(llama_get_memory(ctx_tgt));
                }
                if (ctx_dft) {
                    kv_trimmed += llama_memory_trim(llama_get_memory(ctx_dft.get()));
                }
                size_t kv_bytes_after = 0;
                if (ctx_tgt) {
                    kv_bytes_after += llama_memory_size_bytes(llama_get_memory(ctx_tgt));
                }
                if (ctx_dft) {
                    kv_bytes_after += llama_memory_size_bytes(llama_get_memory(ctx_dft.get()));
                }
                if (kv_bytes_before > kv_bytes_after) {
                    kv_trimmed = std::max(kv_trimmed, kv_bytes_before - kv_bytes_after);
                }

                auto is_abandoned = [&]() {
                    return task.reset_conversation.abandoned &&
                           task.reset_conversation.abandoned->load(std::memory_order_acquire);
                };

                size_t moe_freed = 0;
                const int32_t reclaim_low_mb = task.reset_conversation.reclaim_moe_low_mb;
                if (reclaim_low_mb > 0 && ctx_tgt && !is_abandoned()) {
                    // Dedicated shrink-only watermark reclaim: shrinks elastic compute and
                    // excess chunk-paging decode growth slabs above base without ever growing,
                    // touching non-paging base windows, or triggering Tier-2 Flash KV offload.
                    moe_freed = llama_moe_reclaim_growth(ctx_tgt, reclaim_low_mb);
                }

                // Release lazily loaded mmproj (or its retained shell) back to
                // deferred mode when post-encode unload is enabled or live
                // MemAvailable sits below unload_mmproj_low_mb.
                bool mmproj_unloaded = false;
                const int32_t unload_mmproj_low_mb = task.reset_conversation.unload_mmproj_low_mb;
                const bool unload_by_policy = should_unload_mmproj_after_encode();
                if ((unload_by_policy || unload_mmproj_low_mb > 0) &&
                    !is_abandoned() &&
                    deferred_mmproj_configured.load(std::memory_order_acquire) &&
                    (mtmd_ready.load(std::memory_order_acquire) || mctx != nullptr)) {
                    bool should_release = unload_by_policy;
                    if (!should_release) {
                        int32_t avail_mb = -1;
#if defined(__linux__)
                        if (FILE * f = std::fopen("/proc/meminfo", "r")) {
                            char line[128];
                            while (std::fgets(line, sizeof(line), f)) {
                                long kb = 0;
                                if (std::sscanf(line, "MemAvailable: %ld kB", &kb) == 1) {
                                    avail_mb = static_cast<int32_t>(kb / 1024);
                                    break;
                                }
                            }
                            std::fclose(f);
                        }
#endif
                        should_release = (avail_mb >= 0 && avail_mb < unload_mmproj_low_mb);
                    }
                    if (should_release) {
                        std::shared_ptr<mtmd_context> old_mctx;
                        {
                            std::lock_guard<std::mutex> lock(mctx_mtx);
                            // Check queue_tasks.has_pending_tasks() while holding mctx_mtx so
                            // an HTTP handler that pinned mctx_shared across rd.post_tasks()
                            // is guaranteed to be observed either via use_count() > 1 or via
                            // the enqueued task.
                            if (!queue_tasks.has_pending_tasks() &&
                                (!mctx_shared || mctx_shared.use_count() == 1)) {
                                old_mctx = std::move(mctx_shared);
                                mctx = nullptr;
                                mctx_atomic.store(nullptr, std::memory_order_release);
                                mtmd_ready.store(false, std::memory_order_release);
                                mmproj_unload_pending = false;
                                mtmd_allow_image.store(deferred_mmproj.allow_image, std::memory_order_release);
                                mtmd_allow_audio.store(deferred_mmproj.allow_audio, std::memory_order_release);
                                params_base.mmproj.path.clear();
                                for (auto & slot : slots) {
                                    slot.mctx                   = nullptr;
                                    slot.prompt.tokens.has_mtmd = false;
                                }
                                mmproj_unloaded = true;
                            }
                        }
                        old_mctx.reset();
                        if (mmproj_unloaded && deferred_mmproj.on_unloaded) {
                            deferred_mmproj.on_unloaded();
                        }
                    }
                }

                if (erased_tokens > 0 || cleared_checkpoints > 0 || cleared_prompt_cache_entries > 0 ||
                    kv_trimmed > 0 || moe_freed > 0 || mmproj_unloaded) {
                    SRV_INF("conversation reset: erased_tokens=%zu cleared_checkpoints=%zu "
                            "cleared_prompt_cache=%zu kv_trimmed=%.2f MiB moe_freed=%.2f MiB mmproj_unloaded=%d\n",
                            erased_tokens, cleared_checkpoints, cleared_prompt_cache_entries,
                            (double) kv_trimmed / (1024.0 * 1024.0),
                            (double) moe_freed / (1024.0 * 1024.0),
                            mmproj_unloaded ? 1 : 0);
                }

                auto res = std::make_unique<server_task_result_reset_conversation>();
                res->id                           = task.id;
                res->ok                           = true;
                res->skipped_busy                 = false;
                res->mmproj_unloaded              = mmproj_unloaded;
                res->erased_tokens                = erased_tokens;
                res->cleared_checkpoints          = cleared_checkpoints;
                res->cleared_prompt_cache_entries = cleared_prompt_cache_entries;
                res->kv_trimmed_bytes             = kv_trimmed;
                res->moe_freed_bytes              = moe_freed;
                queue_results.send(std::move(res));
                queue_tasks.pop_deferred_task(-2);
            } break;
    }
}
