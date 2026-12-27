#include "jni_dense_session.h"

#include "jni_utf8.h"
#include "logging.h"
#include "mtmd-helper.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <chrono>

namespace mobiinfer {

namespace {

constexpr const char * kRoleSystem    = "system";
constexpr const char * kRoleUser      = "user";
constexpr const char * kRoleAssistant = "assistant";

} // namespace

void DenseSession::reset_long_term_states(bool clear_kv_cache) {
    chat_msgs_.clear();
    system_prompt_position_ = 0;
    current_position_ = 0;
    context_truncated_ = false;
    image_prefilled_ = false;
    vision_mode_ = false;
    dense_turn_active_ = false;
    dense_turn_kv_written_ = false;
    dense_turn_context_shifted_ = false;
    native_reload_required_.store(false, std::memory_order_release);

    if (clear_kv_cache && context_) {
        llama_memory_clear(llama_get_memory(context_), false);
    }
}

void DenseSession::reset_short_term_states() {
    stop_generation_position_ = 0;
    cached_token_chars_.clear();
    assistant_ss_.str("");
    assistant_ss_.clear();
}

namespace {

std::string dense_visible_answer(const std::string & raw) {
    const size_t open = raw.find("<think>");
    if (open == std::string::npos) {
        return raw;
    }
    const size_t close = raw.find("</think>", open + 7);
    if (close == std::string::npos) {
        return {};
    }
    std::string answer = raw.substr(0, open) + raw.substr(close + 8);
    while (!answer.empty() && (answer.front() == '\n' || answer.front() == '\r')) {
        answer.erase(answer.begin());
    }
    return answer;
}

} // namespace

void DenseSession::begin_dense_turn_transaction() {
    dense_turn_active_ = true;
    dense_turn_kv_written_ = false;
    dense_turn_context_shifted_ = false;
    dense_turn_chat_msgs_before_ = chat_msgs_.size();
    dense_turn_prefix_position_ = current_position_;
    dense_turn_image_prefilled_before_ = image_prefilled_;
    native_reload_required_.store(false, std::memory_order_release);
}

bool DenseSession::rollback_dense_turn_transaction() {
    if (!dense_turn_active_) {
        return true;
    }
    if (dense_turn_context_shifted_) {
        LOGe("%s: cancellation followed context compaction; model reload required", __func__);
        native_reload_required_.store(true, std::memory_order_release);
        return false;
    }
    if (dense_turn_kv_written_) {
        llama_memory_t memory = context_ ? llama_get_memory(context_) : nullptr;
        if (!memory || !llama_memory_seq_rm(memory, 0, dense_turn_prefix_position_, -1)) {
            LOGe("%s: KV rollback rejected at prefix %d; model reload required",
                 __func__, static_cast<int>(dense_turn_prefix_position_));
            native_reload_required_.store(true, std::memory_order_release);
            return false;
        }
        current_position_ = dense_turn_prefix_position_;
    }
    if (chat_msgs_.size() > dense_turn_chat_msgs_before_) {
        chat_msgs_.resize(dense_turn_chat_msgs_before_);
    }
    cached_token_chars_.clear();
    assistant_ss_.str("");
    assistant_ss_.clear();
    image_prefilled_ = dense_turn_image_prefilled_before_;
    generation_start_position_ = current_position_;
    stop_generation_position_ = current_position_;
    dense_turn_active_ = false;
    dense_turn_kv_written_ = false;
    dense_turn_context_shifted_ = false;
    return true;
}

void DenseSession::commit_dense_partial_assistant_turn() {
    if (!dense_turn_active_) {
        return;
    }
    if (dense_turn_context_shifted_) {
        LOGe("%s: partial answer followed context compaction; model reload required", __func__);
        native_reload_required_.store(true, std::memory_order_release);
        return;
    }
    const std::string assistant_content = dense_visible_answer(assistant_ss_.str());
    if (assistant_content.empty()) {
        rollback_dense_turn_transaction();
        return;
    }
    chat_add_and_format(kRoleAssistant, assistant_content);
    cached_token_chars_.clear();
    assistant_ss_.str("");
    assistant_ss_.clear();
    dense_turn_active_ = false;
    dense_turn_kv_written_ = false;
}

const char * DenseSession::assistant_turn_prefix() const {
    return mobiinfer::assistant_turn_prefix(minicpmv_version_, enable_thinking_);
}

bool DenseSession::shift_context(int required) {
    llama_memory_t memory = llama_get_memory(context_);
    // Multi-position RoPE cannot shift. Check before removing any history.
    if (!memory || !llama_memory_can_shift(memory) || current_position_ - system_prompt_position_ < required) {
        LOGw("%s: cannot free %d context positions", __func__, required);
        return false;
    }
    int n_discard = (current_position_ - system_prompt_position_) / 2;
    // The system block (which carries the tools when a template renders them)
    // must survive as long as possible: only drop conversation history.
    n_discard = std::max(n_discard, required);
    if (!llama_memory_seq_rm(memory, 0, system_prompt_position_, system_prompt_position_ + n_discard)) {
        return false;
    }
    llama_memory_seq_add(memory, 0, system_prompt_position_ + n_discard, current_position_, -n_discard);
    current_position_ -= n_discard;
    LOGi("%s: Context shifting done! Current position: %d", __func__, current_position_);
    return true;
}

std::string DenseSession::chat_add_and_format(
        const std::string & role,
        const std::string & content,
        bool exclude_from_template) {
    common_chat_msg new_msg;
    new_msg.role = role;
    new_msg.content = content;

    common_chat_templates_inputs inputs;
    inputs.add_generation_prompt = (role == kRoleUser);
    inputs.use_jinja = true;
    inputs.enable_thinking = enable_thinking_;
    inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    for (const auto & msg : chat_msgs_) {
        inputs.messages.push_back(msg);
    }
    if (!exclude_from_template) {
        inputs.messages.push_back(new_msg);
    }

    std::string formatted;
    const bool tools = (role == kRoleSystem) && !tool_schemas_pending_json_.empty();
    if (tools) {
        try {
            const auto parsed = nlohmann::ordered_json::parse(tool_schemas_pending_json_);
            inputs.tools = common_chat_tools_parse_oaicompat(parsed);
        } catch (const std::exception & e) {
            LOGe("%s: bad tool schema JSON: %s", __func__, e.what());
        }
    }
    if (role == kRoleSystem) {
        if (!inputs.tools.empty()) {
            std::vector<common_chat_msg> messages;
            messages.push_back(new_msg);
            messages.insert(messages.end(), tool_history_.begin(), tool_history_.end());
            inputs.messages = std::move(messages);
            inputs.add_generation_prompt = false;
        }
        const auto applied = safe_chat_templates_apply(chat_templates_.get(), inputs);
        formatted = applied.prompt;
        LOGi("%s: system turn rendered with %zu tool(s), %zu history message(s); starts with: %.400s",
             __func__, inputs.tools.size(), inputs.messages.size(), formatted.c_str());
        if (!inputs.tools.empty() && formatted.find("\"generate_image\"") == std::string::npos) {
            LOGe("%s: tool schema was passed but the system block has no generate_image "
                 "definition - this model's template does not render tools; the text "
                 "instructions are the only guidance", __func__);
        }
    } else if (role == kRoleUser) {
        if (tool_schemas_json_.empty()) {
            formatted = ctx_vision_
                ? std::string("<|im_start|>user\n") + content + "<|im_end|>\n" + assistant_turn_prefix()
                : content;
            common_chat_msg user_msg;
            user_msg.role = kRoleUser;
            user_msg.content = content;
            chat_msgs_.push_back(user_msg);
            LOGi("%s: user turn formatted WITHOUT tools (schema empty)", __func__);
            return formatted;
        }
        std::vector<common_chat_msg> messages;
        common_chat_msg system;
        system.role = kRoleSystem;
        system.content = system_prompt_text_;
        messages.push_back(std::move(system));
        messages.insert(messages.end(), tool_history_.begin(), tool_history_.end());
        messages.push_back(new_msg);
        inputs.messages = std::move(messages);
        inputs.add_generation_prompt = true;
        try {
            const auto parsed_tools = nlohmann::ordered_json::parse(tool_schemas_json_);
            inputs.tools = common_chat_tools_parse_oaicompat(parsed_tools);
        } catch (const std::exception & e) {
            LOGe("%s: bad tool schema JSON: %s", __func__, e.what());
        }
        formatted = safe_chat_templates_apply(chat_templates_.get(), inputs).prompt;
        LOGi("%s: user turn rendered with %zu tool(s) and %zu history message(s)",
             __func__, inputs.tools.size(), inputs.messages.size());
    } else {
        formatted = safe_chat_format_single(
                chat_templates_.get(), chat_msgs_, new_msg, role == kRoleUser, true);
    }
    chat_msgs_.push_back(new_msg);
    LOGi("%s: Formatted and added %s message: \n%s\n", __func__, role.c_str(), formatted.c_str());
    return formatted;
}

int DenseSession::decode_tokens_in_batches(
        const llama_tokens & tokens,
        llama_pos start_pos,
        bool compute_last_logit,
        const std::function<void(int32_t, int32_t, int64_t)> & on_progress,
        bool check_cancel) {
    const int total_tokens = static_cast<int>(tokens.size());
    const int required = start_pos + total_tokens - (n_ctx_ - kOverflowHeadroom);
    if (required > 0) {
        if (!shift_context(required)) {
            return 1;
        }
        start_pos = current_position_;
        if (dense_turn_active_) {
            dense_turn_context_shifted_ = true;
        }
    }
    const int step_size = (on_progress && total_tokens > 512)
        ? std::min(batch_size_, 512)
        : batch_size_;
    const auto t_start = std::chrono::steady_clock::now();
    if (on_progress && total_tokens > 0) {
        on_progress(0, total_tokens, 0);
        if (check_cancel && cancel_requested_.load(std::memory_order_acquire)) {
            return 3;
        }
    }
    LOGd("%s: Decode %d tokens starting at position %d", __func__, total_tokens, start_pos);
    for (int i = 0; i < total_tokens; i += step_size) {
        if (check_cancel && cancel_requested_.load(std::memory_order_acquire)) {
            return 3;
        }
        const int cur_batch_size = std::min(total_tokens - i, step_size);
        common_batch_clear(batch_);
        LOGv("%s: Preparing a batch size of %d starting at: %d", __func__, cur_batch_size, i);

        for (int j = 0; j < cur_batch_size; j++) {
            const llama_token token_id = tokens[i + j];
            const llama_pos position = start_pos + i + j;
            const bool want_logit = compute_last_logit && (i + j == total_tokens - 1);
            common_batch_add(batch_, token_id, position, {0}, want_logit);
        }

        const int decode_result = llama_decode(context_, batch_);
        if (decode_result) {
            LOGe("%s: llama_decode failed w/ %d", __func__, decode_result);
            return 1;
        }
        dense_turn_kv_written_ = dense_turn_active_;
        if (on_progress) {
            const int64_t elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t_start).count();
            on_progress(i + cur_batch_size, total_tokens, elapsed_ms);
            if (check_cancel && cancel_requested_.load(std::memory_order_acquire)) {
                LOGi("%s: cancellation observed after progress callback at %d/%d",
                     __func__, i + cur_batch_size, total_tokens);
                return 3;
            }
        }
    }
    return 0;
}

int DenseSession::apply_system_prompt(const std::string & prompt, bool keep_state) {
    if (!context_ || !chat_templates_) {
        LOGe("%s: engine not ready (context=%p templates=%p); refusing system prompt",
             __func__, (void *) context_, (void *) chat_templates_.get());
        return 3;
    }
    const auto omp_bt_guard = callbacks_.make_cpu_openmp_blocktime_guard();
    if (!keep_state) {
        reset_short_term_states();
    }

    LOGd("%s: System prompt received: \n%s", __func__, prompt.c_str());
    std::string formatted_system_prompt = prompt;

    const bool has_chat_template = common_chat_templates_was_explicit(chat_templates_.get());
    if (has_chat_template) {
        chat_msgs_.clear();
        const std::string text = formatted_system_prompt;
        system_prompt_text_ = text;
        // Render FIRST, swap after so chat_add_and_format() sees pending tool schemas.
        formatted_system_prompt = chat_add_and_format(kRoleSystem, text);
        tool_schemas_json_.swap(tool_schemas_pending_json_);
    }

    if (ctx_vision_) {
        mtmd_input_text input_text;
        input_text.text = formatted_system_prompt.c_str();
        input_text.add_special = current_position_ == 0;
        input_text.parse_special = true;

        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        const int32_t res = mtmd_tokenize(ctx_vision_, chunks, &input_text, nullptr, 0);
        if (res != 0) {
            LOGe("%s: mtmd_tokenize failed with code %d", __func__, res);
            mtmd_input_chunks_free(chunks);
            return 2;
        }

        llama_pos new_n_past;
        if (mtmd_helper_eval_chunks(ctx_vision_, context_, chunks,
                                    current_position_, 0, batch_size_,
                                    true, &new_n_past)) {
            LOGe("%s: mtmd_helper_eval_chunks failed!", __func__);
            mtmd_input_chunks_free(chunks);
            return 2;
        }

        current_position_ = new_n_past;
        generation_start_position_ = current_position_;
        mtmd_input_chunks_free(chunks);
    } else {
        const auto system_tokens = common_tokenize(context_, formatted_system_prompt,
                                                   current_position_ == 0, true);
        for (auto id : system_tokens) {
            LOGv("token: `%s`\t -> `%d`", common_token_to_piece(context_, id).c_str(), id);
        }

        const int max_batch_size = n_ctx_ - kOverflowHeadroom;
        if (static_cast<int>(system_tokens.size()) > max_batch_size) {
            LOGe("%s: System prompt too long for context! %d tokens, max: %d",
                 __func__, static_cast<int>(system_tokens.size()), max_batch_size);
            return 1;
        }

        if (decode_tokens_in_batches(system_tokens, current_position_, true)) {
            LOGe("%s: llama_decode() failed!", __func__);
            return 2;
        }

        current_position_ += static_cast<int>(system_tokens.size());
    }

    system_prompt_position_ = current_position_;

    if (!tool_schemas_json_.empty()) {
        common_chat_templates_inputs inputs;
        inputs.use_jinja = true;
        inputs.enable_thinking = enable_thinking_;
        inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        inputs.add_generation_prompt = true;
        common_chat_msg system;
        system.role = kRoleSystem;
        system.content = system_prompt_text_;
        inputs.messages.push_back(std::move(system));
        try {
            inputs.tools = common_chat_tools_parse_oaicompat(
                nlohmann::ordered_json::parse(tool_schemas_json_));
        } catch (const std::exception & e) {
            LOGe("%s: bad tool schema JSON: %s", __func__, e.what());
        }
        if (!inputs.tools.empty()) {
            const auto applied = safe_chat_templates_apply(chat_templates_.get(), inputs);
            if (applied.prompt.find(formatted_system_prompt) == 0) {
                const std::string tail = applied.prompt.substr(formatted_system_prompt.size());
                if (!tail.empty()) {
                    if (ctx_vision_) {
                        mtmd_input_text gen_text;
                        gen_text.text          = tail.c_str();
                        gen_text.add_special   = false;
                        gen_text.parse_special = true;
                        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
                        if (mtmd_tokenize(ctx_vision_, chunks, &gen_text, nullptr, 0) != 0) {
                            mtmd_input_chunks_free(chunks);
                            LOGe("%s: mtmd_tokenize failed for the generation prompt", __func__);
                            return 2;
                        }
                        llama_pos new_n_past;
                        if (mtmd_helper_eval_chunks(ctx_vision_, context_, chunks,
                                                    current_position_, 0, batch_size_,
                                                    false, &new_n_past)) {
                            mtmd_input_chunks_free(chunks);
                            LOGe("%s: failed to decode the generation prompt", __func__);
                            return 2;
                        }
                        current_position_ = new_n_past;
                        mtmd_input_chunks_free(chunks);
                    } else {
                        const auto tokens = common_tokenize(context_, tail, false, true);
                        if (decode_tokens_in_batches(tokens, current_position_, false)) {
                            LOGe("%s: failed to decode the generation prompt", __func__);
                            return 2;
                        }
                        current_position_ += static_cast<int>(tokens.size());
                    }
                    LOGi("%s: generation prompt decoded at position %d: %.80s",
                         __func__, current_position_, tail.c_str());
                }
            } else {
                LOGw("%s: tool-aware apply() differs from the formatted system turn; "
                     "keeping the per-message variant", __func__);
            }
        }
    }
    return 0;
}

int DenseSession::prefill_image_bitmap(mtmd_bitmap * bitmap, const char * caller) {
    if (!bitmap) {
        LOGe("%s: null bitmap", caller);
        return 3;
    }

    mtmd_input_text text;
    const std::string image_prompt =
        std::string(is_moe_ && !image_prefilled_ ? "<|im_start|>user\n" : "") + mtmd_default_marker();
    text.text = image_prompt.c_str();
    text.add_special = current_position_ == 0;
    text.parse_special = true;

    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const mtmd_bitmap * bitmaps_cptr[] = { bitmap };
    const int32_t res = mtmd_tokenize(ctx_vision_, chunks, &text, bitmaps_cptr, 1);

    mtmd_bitmap_free(bitmap);

    if (res != 0) {
        LOGe("%s: mtmd_tokenize failed with code %d", caller, res);
        mtmd_input_chunks_free(chunks);
        return 4;
    }

    const bool tight_vmem = callbacks_.tight_htp_vmem();
    auto reclaim_vision_context = [&]() {
        LOGi("%s: reclaiming vision KV: position %d -> %d (n_ctx=%d)",
             caller, static_cast<int>(current_position_), static_cast<int>(system_prompt_position_), n_ctx_);
        llama_memory_seq_rm(llama_get_memory(context_), 0, system_prompt_position_, -1);
        current_position_ = system_prompt_position_;
    };
    if (tight_vmem && current_position_ > system_prompt_position_ + 1) {
        reclaim_vision_context();
    }

    llama_pos new_n_past;
    bool eval_failed = mtmd_helper_eval_chunks(ctx_vision_, context_, chunks,
                                               current_position_, 0, batch_size_,
                                               false, &new_n_past);
    if (eval_failed && tight_vmem) {
        LOGw("%s: image eval failed; retrying once after a full KV reclaim", caller);
        reclaim_vision_context();
        eval_failed = mtmd_helper_eval_chunks(ctx_vision_, context_, chunks,
                                              current_position_, 0, batch_size_,
                                              false, &new_n_past);
    }
    if (eval_failed) {
        LOGe("%s: mtmd_helper_eval_chunks failed!", caller);
        mtmd_input_chunks_free(chunks);
        return 5;
    }

    current_position_ = new_n_past;
    mtmd_input_chunks_free(chunks);
    image_prefilled_ = true;
    vision_mode_ = true;

    LOGi("%s: Image prefilled, current_position: %d", caller, current_position_);
    return 0;
}

int DenseSession::prefill_image_encoded(const uint8_t * data, size_t size) {
    if (!ctx_vision_) {
        LOGe("prefillImage: mmproj not loaded!");
        return 1;
    }
    if (!context_) {
        LOGe("prefillImage: context not initialised!");
        return 1;
    }
    const auto omp_bt_guard = callbacks_.make_cpu_openmp_blocktime_guard();

    auto * bitmap = mtmd_helper_bitmap_init_from_buf(
        ctx_vision_,
        reinterpret_cast<const unsigned char *>(data),
        size);
    if (!bitmap) {
        LOGe("prefillImage: Failed to create bitmap from image buffer");
        return 3;
    }
    return prefill_image_bitmap(bitmap, "prefillImage");
}

int DenseSession::prefill_image_rgb(const uint8_t * data, int width, int height) {
    if (!ctx_vision_) {
        LOGe("prefillImageRgb: mmproj not loaded!");
        return 1;
    }
    if (!context_) {
        LOGe("prefillImageRgb: context not initialised!");
        return 1;
    }
    auto * bitmap = mtmd_bitmap_init(
        static_cast<uint32_t>(width),
        static_cast<uint32_t>(height),
        reinterpret_cast<const unsigned char *>(data));
    if (!bitmap) {
        LOGe("prefillImageRgb: mtmd_bitmap_init failed for %dx%d", width, height);
        return 3;
    }
    return prefill_image_bitmap(bitmap, "prefillImageRgb");
}

int DenseSession::process_user_prompt(
        const std::string & prompt,
        int n_predict,
        const DensePrefillProgressFn & on_progress,
        std::string & out_illegal_state_err) {
    context_truncated_ = false;
    reset_dense_diagnostics();

    if (!model_ || !context_ || !chat_templates_ || !sampler_) {
        out_illegal_state_err = "Model is not ready; reload before sending a prompt";
        return 1;
    }
    const auto omp_bt_guard = callbacks_.make_cpu_openmp_blocktime_guard();
    const float desired_temp = callbacks_.get_sampling_temperature();
    if (desired_temp != sampler_applied_temp_) {
        common_sampler * updated = new_sampler(desired_temp);
        if (updated) {
            common_sampler_free(sampler_);
            sampler_ = updated;
            sampler_applied_temp_ = desired_temp;
            LOGi("%s: live-updated dense sampler temperature to %.1f", __func__, static_cast<double>(desired_temp));
        }
    }
    reset_short_term_states();

    LOGd("%s: User prompt received: \n%s", __func__, prompt.c_str());

    std::string content_for_format = prompt.empty() ? std::string(" ") : prompt;
    begin_dense_turn_transaction();

    std::string formatted_user_prompt;
    const bool tool_turn = !tool_schemas_json_.empty() || !tool_schemas_pending_json_.empty();
    if (ctx_vision_ && tool_turn) {
        formatted_user_prompt = chat_add_and_format(kRoleUser, content_for_format);
        LOGi("%s: vision user turn rendered through the tool template (%zu chars)",
             __func__, formatted_user_prompt.size());
        image_prefilled_ = false;
    } else if (ctx_vision_) {
        if (!(is_moe_ && image_prefilled_)) formatted_user_prompt += "<|im_start|>user\n";
        formatted_user_prompt += content_for_format + "<|im_end|>\n";
        formatted_user_prompt += assistant_turn_prefix();

        common_chat_msg new_msg;
        new_msg.role = kRoleUser;
        new_msg.content = content_for_format;
        chat_msgs_.push_back(new_msg);

        LOGi("%s: Formatted user prompt (mtmd, image=%s, minicpmv=%d): \n%s\n",
             __func__,
             image_prefilled_ ? "yes" : "no",
             minicpmv_version_,
             formatted_user_prompt.c_str());

        image_prefilled_ = false;
    } else {
        const bool has_chat_template = common_chat_templates_was_explicit(chat_templates_.get());
        if (has_chat_template) {
            formatted_user_prompt = chat_add_and_format(kRoleUser, content_for_format);
        } else {
            formatted_user_prompt = content_for_format;
        }
        apply_minicpm5_thinking_suffix(formatted_user_prompt, enable_thinking_);
    }

    if (formatted_user_prompt.size() >= 8 &&
        formatted_user_prompt.compare(formatted_user_prompt.size() - 8, 8, "<think>\n") == 0) {
        cached_token_chars_ = "<think>\n";
    }

    const int64_t dense_req_start_us = ggml_time_us();
    const int32_t dense_pos_before   = std::max<int32_t>(0, static_cast<int32_t>(current_position_));
    dense_diag_.request_start_us     = dense_req_start_us;
    dense_diag_.first_tok_seen       = false;
    dense_diag_.ctx_shifted          = false;
    dense_diag_.ttft_ms              = 0.0;

    if (ctx_vision_) {
        mtmd_input_text text;
        text.text          = formatted_user_prompt.c_str();
        text.add_special   = current_position_ == 0;
        text.parse_special = true;

        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        const int32_t res = mtmd_tokenize(ctx_vision_, chunks, &text, nullptr, 0);
        if (res != 0) {
            LOGe("%s: mtmd_tokenize failed with code %d", __func__, res);
            mtmd_input_chunks_free(chunks);
            return rollback_dense_turn_transaction() ? 2 : 4;
        }

        llama_pos new_n_past;
        if (mtmd_helper_eval_chunks(ctx_vision_, context_, chunks,
                                    current_position_, 0, batch_size_,
                                    true, &new_n_past)) {
            LOGe("%s: mtmd_helper_eval_chunks failed!", __func__);
            mtmd_input_chunks_free(chunks);
            return rollback_dense_turn_transaction() ? 2 : 4;
        }

        dense_turn_kv_written_ = true;
        current_position_ = new_n_past;
        generation_start_position_ = current_position_;
        mtmd_input_chunks_free(chunks);
    } else {
        auto user_tokens = common_tokenize(context_, formatted_user_prompt, current_position_ == 0, true);
        for (auto id : user_tokens) {
            LOGv("token: `%s`\t -> `%d`", common_token_to_piece(context_, id).c_str(), id);
        }

        const int user_prompt_size = static_cast<int>(user_tokens.size());
        const int max_batch_size = n_ctx_ - kOverflowHeadroom;
        if (user_prompt_size > max_batch_size) {
            const int skipped_tokens = user_prompt_size - max_batch_size;
            user_tokens.resize(max_batch_size);
            LOGw("%s: User prompt too long! Skipped %d tokens!", __func__, skipped_tokens);
        }

        const int base_pos = static_cast<int>(current_position_);
        const int decode_rc = decode_tokens_in_batches(
                user_tokens, current_position_, true,
                [&](int32_t evaluated, int32_t total, int64_t elapsed_ms) {
                    if (on_progress) {
                        on_progress(base_pos + evaluated, base_pos + total, base_pos, elapsed_ms);
                    }
                }, true);
        if (decode_rc != 0) {
            if (decode_rc == 3) {
                LOGi("%s: prompt cancelled during prefill", __func__);
                return rollback_dense_turn_transaction() ? 3 : 4;
            }
            LOGe("%s: llama_decode() failed!", __func__);
            return rollback_dense_turn_transaction() ? 2 : 4;
        }

        current_position_ += static_cast<int>(user_tokens.size());
        generation_start_position_ = current_position_;
    }

    dense_diag_.cached_tokens = dense_pos_before;
    dense_diag_.eval_tokens   = std::max<int32_t>(0, static_cast<int32_t>(current_position_) - dense_pos_before);
    dense_diag_.prompt_tokens = std::max<int32_t>(0, static_cast<int32_t>(current_position_));
    dense_diag_.prefill_ms    = std::max(0.0, (ggml_time_us() - dense_req_start_us) / 1000.0);
    dense_diag_.has_turn      = true;

    stop_generation_position_ = current_position_ + n_predict;
    return 0;
}

DenseTokenStep DenseSession::generate_next_token() {
    if (cancel_requested_.exchange(false, std::memory_order_acq_rel)) {
        if (dense_turn_active_) {
            if (!assistant_ss_.str().empty()) {
                commit_dense_partial_assistant_turn();
            } else {
                rollback_dense_turn_transaction();
            }
        }
        if (sampler_) {
            common_sampler_reset(sampler_);
        }
        return { true, {} };
    }
    if (!context_ || !model_ || !sampler_ || !batch_.token) {
        LOGe("generateNextToken: engine not ready (context=%p model=%p sampler=%p); stopping",
             (void *) context_, (void *) model_, (void *) sampler_);
        return { true, {} };
    }
    const auto omp_bt_guard = callbacks_.make_cpu_openmp_blocktime_guard();
    if (current_position_ >= stop_generation_position_) {
        return { true, {} };
    }
    const int required = current_position_ + 1 - (n_ctx_ - kOverflowHeadroom);
    if (required > 0) {
        const llama_pos before = current_position_;
        if (!shift_context(required)) {
            context_truncated_ = true;
            return { true, {} };
        }
        dense_diag_.ctx_shifted = true;
        stop_generation_position_ -= before - current_position_;
    }

    const auto new_token_id = common_sampler_sample(sampler_, context_, -1);
    if (!dense_diag_.first_tok_seen && dense_diag_.request_start_us > 0) {
        dense_diag_.first_tok_seen = true;
        dense_diag_.ttft_ms = std::max(0.0, (ggml_time_us() - dense_diag_.request_start_us) / 1000.0);
    }
    common_sampler_accept(sampler_, new_token_id, true);

    const bool is_eog = llama_vocab_is_eog(llama_model_get_vocab(model_), new_token_id);

    common_batch_clear(batch_);
    common_batch_add(batch_, new_token_id, current_position_, {0}, true);
    if (llama_decode(context_, batch_) != 0) {
        LOGe("generateNextToken: llama_decode() failed for generated token");
        return { true, {} };
    }

    current_position_++;

    if (is_eog) {
        LOGd("id: %d,\tIS EOG!\nSTOP.", new_token_id);
        std::string assistant_content = assistant_ss_.str();
        const auto think_end = assistant_content.find("</think>");
        if (think_end != std::string::npos) {
            assistant_content = assistant_content.substr(think_end + 8);
            while (!assistant_content.empty() && assistant_content[0] == '\n') {
                assistant_content.erase(0, 1);
            }
        }
        chat_add_and_format(kRoleAssistant, assistant_content);
        dense_turn_active_ = false;
        dense_turn_kv_written_ = false;
        dense_turn_context_shifted_ = false;
        return { true, {} };
    }

    auto new_token_chars = common_token_to_piece(context_, new_token_id);
    cached_token_chars_ += new_token_chars;

    if (jni_utf8::is_valid_utf8(cached_token_chars_) ||
        !jni_utf8::has_incomplete_utf8_tail(cached_token_chars_)) {
        std::string emitted = cached_token_chars_;
        LOGv("id: %d,\tcached: `%s`,\tnew: `%s`", new_token_id, cached_token_chars_.c_str(), new_token_chars.c_str());
        assistant_ss_ << cached_token_chars_;
        cached_token_chars_.clear();
        return { false, std::move(emitted) };
    }

    LOGv("id: %d,\tappend to cache", new_token_id);
    return { false, {} };
}

int DenseSession::generic_restore_prefill_image(const std::vector<uint8_t> & image) {
    if (!ctx_vision_ || image.empty()) {
        return 0;
    }
    const auto omp_bt_guard = callbacks_.make_cpu_openmp_blocktime_guard();

    auto * bitmap = mtmd_helper_bitmap_init_from_buf(
        ctx_vision_, image.data(), image.size());
    if (!bitmap) {
        return 3;
    }

    mtmd_input_text text;
    const std::string image_prompt =
        std::string(!image_prefilled_ ? "<|im_start|>user\n" : "") + mtmd_default_marker();
    text.text          = image_prompt.c_str();
    text.add_special   = current_position_ == 0;
    text.parse_special = true;

    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const mtmd_bitmap * bitmaps_cptr[] = { bitmap };
    const int32_t res = mtmd_tokenize(ctx_vision_, chunks, &text, bitmaps_cptr, 1);
    mtmd_bitmap_free(bitmap);
    if (res != 0) {
        mtmd_input_chunks_free(chunks);
        return 4;
    }

    llama_pos new_n_past;
    if (mtmd_helper_eval_chunks(ctx_vision_, context_, chunks,
                                current_position_, 0, batch_size_, false, &new_n_past)) {
        mtmd_input_chunks_free(chunks);
        return 5;
    }
    current_position_ = new_n_past;
    mtmd_input_chunks_free(chunks);
    image_prefilled_ = true;
    vision_mode_ = true;
    return 0;
}

int DenseSession::generic_restore_eval_text(const std::string & formatted) {
    if (formatted.empty()) {
        return 0;
    }
    const auto omp_bt_guard = callbacks_.make_cpu_openmp_blocktime_guard();
    if (ctx_vision_) {
        mtmd_input_text text;
        text.text          = formatted.c_str();
        text.add_special   = current_position_ == 0;
        text.parse_special = true;

        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        const int32_t res = mtmd_tokenize(ctx_vision_, chunks, &text, nullptr, 0);
        if (res != 0) {
            mtmd_input_chunks_free(chunks);
            return 2;
        }
        llama_pos new_n_past;
        if (mtmd_helper_eval_chunks(ctx_vision_, context_, chunks,
                                    current_position_, 0, batch_size_, false, &new_n_past)) {
            mtmd_input_chunks_free(chunks);
            return 2;
        }
        current_position_ = new_n_past;
        mtmd_input_chunks_free(chunks);
    } else {
        auto tokens = common_tokenize(context_, formatted, current_position_ == 0, true);
        const int max_batch_size = n_ctx_ - kOverflowHeadroom;
        if (static_cast<int>(tokens.size()) > max_batch_size) {
            tokens.resize(max_batch_size);
        }
        if (decode_tokens_in_batches(tokens, current_position_, false)) {
            return 2;
        }
        current_position_ += static_cast<int>(tokens.size());
    }
    return 0;
}

int DenseSession::generic_restore(const std::vector<RestoreTurn> & turns) {
    if (!context_) {
        LOGe("%s: context not initialised", __func__);
        return 2;
    }
    if (!ctx_vision_ && !chat_templates_) {
        LOGe("%s: chat templates not initialised", __func__);
        return 2;
    }
    reset_long_term_states();

    for (const auto & turn : turns) {
        if (turn.role == kRoleUser) {
            for (const auto & image : turn.images) {
                const int ir = generic_restore_prefill_image(image);
                if (ir != 0) {
                    LOGe("%s: image prefill failed (%d)", __func__, ir);
                    return ir;
                }
            }

            const std::string content = turn.text.empty() ? " " : turn.text;
            std::string formatted;
            if (ctx_vision_) {
                if (!image_prefilled_) {
                    formatted += "<|im_start|>user\n";
                }
                formatted += content + "<|im_end|>\n";
                formatted += assistant_turn_prefix();

                common_chat_msg msg;
                msg.role = kRoleUser;
                msg.content = content;
                chat_msgs_.push_back(msg);
                image_prefilled_ = false;
            } else {
                const bool has_tmpl = common_chat_templates_was_explicit(chat_templates_.get());
                formatted = has_tmpl ? chat_add_and_format(kRoleUser, content, true) : content;
                apply_minicpm5_thinking_suffix(formatted, enable_thinking_);
            }
            if (generic_restore_eval_text(formatted) != 0) {
                return 2;
            }
        } else if (turn.role == kRoleAssistant) {
            if (turn.text.empty()) {
                continue;
            }
            std::string formatted;
            if (ctx_vision_) {
                formatted = turn.text + "<|im_end|>\n";
                common_chat_msg msg;
                msg.role = kRoleAssistant;
                msg.content = turn.text;
                chat_msgs_.push_back(msg);
            } else {
                const bool has_tmpl = common_chat_templates_was_explicit(chat_templates_.get());
                formatted = has_tmpl ? chat_add_and_format(kRoleAssistant, turn.text, true) : turn.text;
            }
            if (generic_restore_eval_text(formatted) != 0) {
                return 2;
            }
        } else if (turn.role == kRoleSystem) {
            std::string formatted = turn.text;
            if (common_chat_templates_was_explicit(chat_templates_.get())) {
                formatted = chat_add_and_format(kRoleSystem, turn.text);
            }
            if (generic_restore_eval_text(formatted) != 0) {
                return 2;
            }
            system_prompt_position_ = current_position_;
        }
    }

    reset_short_term_states();
    image_prefilled_ = false;
    generation_start_position_ = current_position_;
    stop_generation_position_ = current_position_;
    LOGi("%s: replayed %d turns into the generic context, position %d",
         __func__, static_cast<int>(turns.size()), current_position_);
    return 0;
}

int DenseSession::restore_history(const std::vector<RestoreTurn> & turns) {
    return generic_restore(turns);
}

} // namespace mobiinfer
