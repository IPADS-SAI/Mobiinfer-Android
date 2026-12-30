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
constexpr const char * kVisionUserHeader = "<|im_start|>user\n";
constexpr const char * kVisionTurnEnd = "<|im_end|>\n";
// JNI status codes consumed by the Android prompt and media coordinators.
constexpr int kPromptContextFull = 3;
constexpr int kPromptContextFullReload = 4;
constexpr int kImageContextFull = 6;

llama_tokens qwen_start_tokens(llama_context * ctx, const std::string & prompt, llama_pos & system) {
    return tokenize_qwen_start(prompt, system, [ctx](const std::string & text, bool first) {
        return common_tokenize(ctx, text, first, true);
    });
}

} // namespace

void DenseSession::reset_long_term_states(bool clear_kv_cache) {
    chat_msgs_.clear();
    qwen_text_tail_ = QwenTextTail::fresh;
    system_prompt_position_ = 0;
    current_position_ = 0;
    context_truncated_ = false;
    image_prefilled_ = false;
    vision_mode_ = false;
    vision_extra_kv_cells_ = 0;
    vision_assistant_end_ = "";
    vision_restore_overflow_ = false;

    if (clear_kv_cache && context_) {
        llama_memory_clear(llama_get_memory(context_), false);
    }
}

void DenseSession::reset_short_term_states() {
    stop_generation_position_ = 0;
    cached_token_chars_.clear();
    assistant_ss_.str("");
}

const char * DenseSession::assistant_turn_prefix() const {
    return mobiinfer::assistant_turn_prefix(minicpmv_version_, enable_thinking_);
}

bool DenseSession::use_qwen_text_template() const {
    if (!model_ || is_moe_ || ctx_vision_ || !chat_templates_ ||
        !tool_schemas_json_.empty() || !tool_schemas_pending_json_.empty() ||
        !common_chat_templates_was_explicit(chat_templates_.get())) {
        return false;
    }
    char arch[32] = {};
    const auto n = llama_model_meta_val_str(model_, "general.architecture", arch, sizeof(arch));
    return n > 0 && size_t(n) < sizeof(arch) && qwen_text_arch(std::string_view(arch, n));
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
            if (!ctx_vision_) {
                messages.insert(messages.end(), tool_history_.begin(), tool_history_.end());
            }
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

std::string DenseSession::format_vision_tool_messages(
        const std::vector<common_chat_msg> & messages, bool include_assistant) const {
    common_chat_templates_inputs inputs;
    inputs.add_generation_prompt = false;
    inputs.use_jinja = true;
    inputs.enable_thinking = enable_thinking_;
    inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    inputs.tools = common_chat_tools_parse_oaicompat(nlohmann::ordered_json::parse(tool_schemas_json_));
    common_chat_msg system;
    system.role = kRoleSystem;
    system.content = system_prompt_text_;
    inputs.messages.push_back(std::move(system));
    common_chat_msg user;
    user.role = kRoleUser;
    user.content = " ";
    inputs.messages.push_back(std::move(user));
    // A live tool call already has its assistant output in KV. On replay,
    // both the call and its result have to be encoded.
    auto first = messages.begin();
    if (!include_assistant) {
        inputs.messages.push_back(*first++);
    }
    const auto prefix = safe_chat_templates_apply(chat_templates_.get(), inputs).prompt;
    inputs.messages.insert(inputs.messages.end(), first, messages.end());
    const auto prompt = safe_chat_templates_apply(chat_templates_.get(), inputs).prompt;
    if (prompt.compare(0, prefix.size(), prefix) != 0) {
        LOGw("%s: could not append the image tool result with this template", __func__);
        return {};
    }
    return prompt.substr(prefix.size());
}

std::string DenseSession::vision_turn_boundary() const {
    std::string boundary = vision_assistant_end_;
    if (!tool_history_.empty()) {
        boundary += format_vision_tool_messages(tool_history_, boundary.empty());
    }
    return boundary;
}

bool DenseSession::vision_prompt_fits(
        const mtmd_input_chunks * chunks, int reply_reserve, bool system_prefix_only) const {
    const auto positions = mtmd_helper_get_n_pos(chunks);
    const auto cells = static_cast<int64_t>(mtmd_helper_get_n_tokens(chunks));
    const auto position = system_prefix_only ? system_prompt_position_ : current_position_;
    const auto extra_cells = system_prefix_only ? 0 : vision_extra_kv_cells_;
    const auto remaining = static_cast<int64_t>(n_ctx_) - kOverflowHeadroom - position - reply_reserve;
    if (positions > remaining || extra_cells + cells > remaining) {
        LOGw("%s: context full (position=%d, extra_cells=%lld, incoming_cells=%lld, context=%d)",
             __func__, position, static_cast<long long>(extra_cells),
             static_cast<long long>(cells), n_ctx_);
        return false;
    }
    return true;
}

int DenseSession::decode_tokens_in_batches(
        const llama_tokens & tokens,
        llama_pos start_pos,
        bool compute_last_logit,
        const std::function<void(int32_t, int32_t, int64_t)> & on_progress) {
    const int total_tokens = static_cast<int>(tokens.size());
    const int required = start_pos + total_tokens - (n_ctx_ - kOverflowHeadroom);
    if (required > 0) {
        if (!shift_context(required)) {
            return 1;
        }
        start_pos = current_position_;
    }
    const int step_size = (on_progress && total_tokens > 512)
        ? std::min(batch_size_, 512)
        : batch_size_;
    const auto t_start = std::chrono::steady_clock::now();
    if (on_progress && total_tokens > 0) {
        on_progress(0, total_tokens, 0);
    }
    LOGd("%s: Decode %d tokens starting at position %d", __func__, total_tokens, start_pos);
    for (int i = 0; i < total_tokens; i += step_size) {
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
        if (on_progress) {
            const int64_t elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t_start).count();
            on_progress(i + cur_batch_size, total_tokens, elapsed_ms);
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

    if (current_position_ == 0 && use_qwen_text_template()) {
        // Qwen3.5 requires a user message. Render both together on the first
        // turn so Qwen4's effort header is emitted exactly once as well.
        system_prompt_text_ = prompt;
        chat_msgs_.clear();
        common_chat_msg system;
        system.role = kRoleSystem;
        system.content = prompt;
        chat_msgs_.push_back(std::move(system));
        return 0;
    }

    LOGd("%s: System prompt received: \n%s", __func__, prompt.c_str());
    std::string formatted_system_prompt = prompt;

    const bool has_chat_template = common_chat_templates_was_explicit(chat_templates_.get());
    if (has_chat_template) {
        chat_msgs_.clear();
        const std::string text = formatted_system_prompt;
        system_prompt_text_ = text;
        // Consume the pending schemas after chat_add_and_format() sees them.
        formatted_system_prompt = chat_add_and_format(kRoleSystem, text);
        tool_schemas_json_ = std::exchange(tool_schemas_pending_json_, {});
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

    // MTMD opens the assistant turn when the first user prompt arrives.
    if (!ctx_vision_ && !tool_schemas_json_.empty()) {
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
                    const auto tokens = common_tokenize(context_, tail, false, true);
                    if (decode_tokens_in_batches(tokens, current_position_, false)) {
                        LOGe("%s: failed to decode the generation prompt", __func__);
                        return 2;
                    }
                    current_position_ += static_cast<int>(tokens.size());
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
    if (vision_restore_overflow_) {
        mtmd_bitmap_free(bitmap);
        return kImageContextFull;
    }

    mtmd_input_text text;
    const bool tools = !tool_schemas_json_.empty();
    const bool tight_vmem = callbacks_.tight_htp_vmem();
    const bool reclaim_history = tight_vmem && (!image_prefilled_ || !tools) &&
        current_position_ > system_prompt_position_ + 1;
    std::string image_prompt;
    if (!image_prefilled_) {
        if (tools) {
            if (!reclaim_history) {
                image_prompt = vision_turn_boundary();
            } else if (!tool_history_.empty()) {
                image_prompt = format_vision_tool_messages(tool_history_, /*include_assistant=*/true);
            }
        }
        if (tools || is_moe_) {
            image_prompt += kVisionUserHeader;
        }
    }
    image_prompt += mtmd_default_marker();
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

    if (!vision_prompt_fits(chunks, 1, reclaim_history)) {
        mtmd_input_chunks_free(chunks);
        return kImageContextFull;
    }
    if (reclaim_history) {
        LOGi("%s: reclaiming vision KV: position %d -> %d (n_ctx=%d)",
             caller, static_cast<int>(current_position_), static_cast<int>(system_prompt_position_), n_ctx_);
        if (!llama_memory_seq_rm(llama_get_memory(context_), 0, system_prompt_position_, -1)) {
            mtmd_input_chunks_free(chunks);
            return 5;
        }
        current_position_ = system_prompt_position_;
        vision_extra_kv_cells_ = 0;
        vision_assistant_end_ = "";
    }

    llama_pos new_n_past;
    int eval_result = mtmd_helper_eval_chunks(ctx_vision_, context_, chunks,
                                             current_position_, 0, batch_size_,
                                             false, &new_n_past);
    if (eval_result != 0 && tight_vmem && !image_prefilled_ &&
        llama_memory_seq_rm(llama_get_memory(context_), 0, current_position_, -1)) {
        LOGw("%s: retrying image eval after rolling back partial KV", caller);
        eval_result = mtmd_helper_eval_chunks(ctx_vision_, context_, chunks,
                                              current_position_, 0, batch_size_,
                                              false, &new_n_past);
    }
    if (eval_result != 0) {
        LOGe("%s: mtmd_helper_eval_chunks failed!", caller);
        mtmd_input_chunks_free(chunks);
        return 5;
    }

    vision_extra_kv_cells_ += static_cast<int64_t>(mtmd_helper_get_n_tokens(chunks)) -
        mtmd_helper_get_n_pos(chunks);
    current_position_ = new_n_past;
    mtmd_input_chunks_free(chunks);
    if (tools) {
        tool_history_.clear();
        vision_assistant_end_ = "";
    }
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

    std::string formatted_user_prompt;
    const bool vision_tools = ctx_vision_ && !tool_schemas_json_.empty();
    const bool qwen_text = use_qwen_text_template();
    const bool qwen_start = qwen_text && current_position_ == 0;
    llama_pos qwen_system = 0;
    llama_tokens qwen_tokens;
    if (qwen_text) {
        std::vector<common_chat_msg> messages;
        if (qwen_start) {
            messages = chat_msgs_;
        }
        common_chat_msg user;
        user.role = kRoleUser;
        user.content = content_for_format;
        messages.push_back(std::move(user));
        try {
            formatted_user_prompt = render_qwen_text(chat_templates_.get(), std::move(messages),
                                                     enable_thinking_, true, qwen_text_tail_);
            qwen_tokens = qwen_start ? qwen_start_tokens(context_, formatted_user_prompt, qwen_system)
                                     : common_tokenize(context_, formatted_user_prompt, false, true);
        } catch (const std::exception & e) {
            LOGe("%s: Qwen chat template failed: %s", __func__, e.what());
            return 2;
        }
        if (!qwen_prompt_fits(qwen_tokens.size(), n_ctx_ - kOverflowHeadroom, system_prompt_position_)) {
            out_illegal_state_err = "Qwen prompt exceeds the available context. Shorten the message or system prompt.";
            return 1;
        }
    } else if (ctx_vision_) {
        if (vision_restore_overflow_) {
            return image_prefilled_ ? kPromptContextFullReload : kPromptContextFull;
        }
        // The system turn already contains the tool definitions. Append only
        // the current ChatML turn to the resident multimodal KV cache.
        if (vision_tools && !image_prefilled_) {
            formatted_user_prompt = vision_turn_boundary();
        }
        if (!(image_prefilled_ && (vision_tools || is_moe_))) {
            formatted_user_prompt += kVisionUserHeader;
        }
        formatted_user_prompt += content_for_format;
        formatted_user_prompt += kVisionTurnEnd;
        formatted_user_prompt += assistant_turn_prefix();
    } else {
        const bool has_chat_template = common_chat_templates_was_explicit(chat_templates_.get());
        if (has_chat_template) {
            formatted_user_prompt = chat_add_and_format(kRoleUser, content_for_format);
        } else {
            formatted_user_prompt = content_for_format;
        }
        apply_minicpm5_thinking_suffix(formatted_user_prompt, enable_thinking_);
    }

    if (qwen_text && formatted_user_prompt.size() >= 7 &&
        formatted_user_prompt.compare(formatted_user_prompt.size() - 7, 7, "<think>") == 0) {
        cached_token_chars_ = "<think>";
    } else if (formatted_user_prompt.size() >= 8 &&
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
            return 2;
        }
        if (!vision_prompt_fits(chunks, 1)) {
            mtmd_input_chunks_free(chunks);
            return image_prefilled_ ? kPromptContextFullReload : kPromptContextFull;
        }

        llama_pos new_n_past;
        const int eval_result = mtmd_helper_eval_chunks(ctx_vision_, context_, chunks,
                                                      current_position_, 0, batch_size_,
                                                      true, &new_n_past);
        mtmd_input_chunks_free(chunks);
        if (eval_result == 1) {
            // The helper may already have decoded earlier batches.
            const bool rolled_back = llama_memory_seq_rm(
                llama_get_memory(context_), 0, current_position_, -1);
            return rolled_back && !image_prefilled_ ? kPromptContextFull : kPromptContextFullReload;
        }
        if (eval_result != 0) {
            LOGe("%s: mtmd_helper_eval_chunks failed!", __func__);
            return 2;
        }

        current_position_ = new_n_past;
        generation_start_position_ = current_position_;
        common_chat_msg new_msg;
        new_msg.role = kRoleUser;
        new_msg.content = std::move(content_for_format);
        chat_msgs_.push_back(std::move(new_msg));
        image_prefilled_ = false;
        if (vision_tools) {
            tool_history_.clear();
            vision_assistant_end_ = kVisionTurnEnd;
        }
    } else {
        auto user_tokens = qwen_text ? std::move(qwen_tokens)
                                     : common_tokenize(context_, formatted_user_prompt, current_position_ == 0, true);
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
        if (decode_tokens_in_batches(
                user_tokens, current_position_, true,
                [&](int32_t evaluated, int32_t total, int64_t elapsed_ms) {
                    if (on_progress) {
                        on_progress(base_pos + evaluated, base_pos + total, base_pos, elapsed_ms);
                    }
                })) {
            LOGe("%s: llama_decode() failed!", __func__);
            return 2;
        }

        current_position_ += static_cast<int>(user_tokens.size());
        generation_start_position_ = current_position_;
    }

    dense_diag_.cached_tokens = dense_pos_before;
    dense_diag_.eval_tokens   = std::max<int32_t>(0, static_cast<int32_t>(current_position_) - dense_pos_before);
    dense_diag_.prompt_tokens = std::max<int32_t>(0, static_cast<int32_t>(current_position_));
    dense_diag_.prefill_ms    = std::max(0.0, (ggml_time_us() - dense_req_start_us) / 1000.0);
    dense_diag_.has_turn      = true;

    if (qwen_text) {
        if (qwen_start) {
            system_prompt_position_ = qwen_system;
        }
        qwen_text_tail_ = QwenTextTail::open;
    }
    stop_generation_position_ = current_position_ + n_predict;
    return 0;
}

DenseTokenStep DenseSession::generate_next_token() {
    if (!context_ || !model_ || !sampler_ || !batch_.token) {
        LOGe("generateNextToken: engine not ready (context=%p model=%p sampler=%p); stopping",
             (void *) context_, (void *) model_, (void *) sampler_);
        return { true, {} };
    }
    const auto omp_bt_guard = callbacks_.make_cpu_openmp_blocktime_guard();
    if (current_position_ >= stop_generation_position_) {
        return { true, {} };
    }
    const auto required = current_position_ + std::max<int64_t>(0, vision_extra_kv_cells_) +
        1 - (n_ctx_ - kOverflowHeadroom);
    if (required > 0) {
        const llama_pos before = current_position_;
        if (!shift_context(static_cast<int>(required))) {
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
    const int decode_result = llama_decode(context_, batch_);
    if (decode_result != 0) {
        LOGe("generateNextToken: llama_decode() failed for generated token");
        context_truncated_ = decode_result == 1;
        return { true, {} };
    }

    current_position_++;

    if (is_eog) {
        // Set only after the EOG token decoded successfully. Other done
        // paths (limit, cancellation or failure) must not confirm a reply.
        dense_diag_.dense_eog = true;
        LOGd("id: %d,\tIS EOG!\nSTOP.", new_token_id);
        if (qwen_text_tail_ == QwenTextTail::open) {
            qwen_text_tail_ = QwenTextTail::eog;
            return { true, {} };
        }
        if (ctx_vision_ && !tool_schemas_json_.empty() &&
            common_token_to_piece(context_, new_token_id, true) == "<|im_end|>") {
            vision_assistant_end_ = "\n";
        }
        std::string assistant_content = assistant_ss_.str();
        const auto think_end = assistant_content.find("</think>");
        if (think_end != std::string::npos) {
            assistant_content = assistant_content.substr(think_end + 8);
            while (!assistant_content.empty() && assistant_content[0] == '\n') {
                assistant_content.erase(0, 1);
            }
        }
        chat_add_and_format(kRoleAssistant, assistant_content);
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
    if (!vision_prompt_fits(chunks)) {
        mtmd_input_chunks_free(chunks);
        return kImageContextFull;
    }

    llama_pos new_n_past;
    const int eval_result = mtmd_helper_eval_chunks(ctx_vision_, context_, chunks,
                                                   current_position_, 0, batch_size_, false, &new_n_past);
    if (eval_result != 0) {
        mtmd_input_chunks_free(chunks);
        return 5;
    }
    vision_extra_kv_cells_ += static_cast<int64_t>(mtmd_helper_get_n_tokens(chunks)) -
        mtmd_helper_get_n_pos(chunks);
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
        if (!vision_prompt_fits(chunks)) {
            mtmd_input_chunks_free(chunks);
            return kPromptContextFull;
        }
        llama_pos new_n_past;
        const int eval_result = mtmd_helper_eval_chunks(ctx_vision_, context_, chunks,
                                                       current_position_, 0, batch_size_, false, &new_n_past);
        mtmd_input_chunks_free(chunks);
        if (eval_result != 0) {
            return eval_result == 1 ? kPromptContextFull : 2;
        }
        current_position_ = new_n_past;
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
    if (use_qwen_text_template()) {
        // A replay already contains the assistant turns, including their
        // boundaries. Rendering a generation prompt per user would duplicate them.
        std::vector<common_chat_msg> messages;
        bool has_user = false;
        for (const auto & turn : turns) {
            if (!turn.images.empty() ||
                (turn.role != kRoleSystem && turn.role != kRoleUser && turn.role != kRoleAssistant)) {
                LOGe("%s: cannot replay non-text history with a text-only Qwen model", __func__);
                return 2;
            }
            if (turn.role == kRoleAssistant && turn.text.empty()) {
                continue;
            }
            common_chat_msg msg;
            msg.role = turn.role;
            msg.content = turn.text;
            has_user |= turn.role == kRoleUser;
            messages.push_back(std::move(msg));
        }
        llama_tokens tokens;
        llama_pos system = 0;
        if (has_user) {
            try {
                const auto prompt = render_qwen_text(chat_templates_.get(), std::move(messages), enable_thinking_, false);
                tokens = qwen_start_tokens(context_, prompt, system);
            } catch (const std::exception & e) {
                LOGe("%s: Qwen history template failed: %s", __func__, e.what());
                return 2;
            }
            if (!qwen_prompt_fits(tokens.size(), n_ctx_ - kOverflowHeadroom)) {
                LOGe("%s: Qwen history is too long (%zu tokens), retaining the current KV", __func__, tokens.size());
                return 1;
            }
        }
        reset_long_term_states();
        if (has_user) {
            const auto omp_bt_guard = callbacks_.make_cpu_openmp_blocktime_guard();
            if (decode_tokens_in_batches(tokens, 0, false) != 0) {
                return 2;
            }
            current_position_ = static_cast<llama_pos>(tokens.size());
            system_prompt_position_ = system;
            qwen_text_tail_ = QwenTextTail::replayed;
        } else {
            chat_msgs_ = std::move(messages);
        }
        reset_short_term_states();
        generation_start_position_ = current_position_;
        stop_generation_position_ = current_position_;
        return 0;
    }

    const bool vision_tools = ctx_vision_ && !tool_schemas_json_.empty();
    const bool has_saved_system = std::any_of(turns.begin(), turns.end(), [](const RestoreTurn & turn) {
        return turn.role == kRoleSystem;
    });
    // The caller applies the current system prompt before replaying a saved
    // conversation. Keep that prefix while rebuilding the message KV.
    const bool preserve_system = ctx_vision_ && system_prompt_position_ > 0 && !has_saved_system;
    if (preserve_system &&
        llama_memory_seq_rm(llama_get_memory(context_), 0, system_prompt_position_, -1)) {
        const auto system_position = system_prompt_position_;
        reset_long_term_states(/*clear_kv_cache=*/false);
        system_prompt_position_ = system_position;
        current_position_ = system_position;
    } else {
        reset_long_term_states();
        if (preserve_system && vision_tools) {
            tool_schemas_pending_json_ = tool_schemas_json_;
            if (apply_system_prompt(system_prompt_text_, /*keep_state=*/false) != 0) {
                return 2;
            }
        }
    }

    auto replay_text = [&](const std::string & formatted) {
        const int result = generic_restore_eval_text(formatted);
        if (result == kPromptContextFull) {
            vision_restore_overflow_ = true;
        }
        return result;
    };

    for (const auto & turn : turns) {
        if (turn.role == kRoleUser) {
            for (const auto & image : turn.images) {
                const int ir = generic_restore_prefill_image(image);
                if (ir != 0) {
                    vision_restore_overflow_ = ir == kImageContextFull;
                    LOGe("%s: image prefill failed (%d)", __func__, ir);
                    return ir;
                }
            }

            const std::string content = turn.text.empty() ? " " : turn.text;
            std::string formatted;
            if (ctx_vision_) {
                if (!image_prefilled_) {
                    formatted += kVisionUserHeader;
                }
                formatted += content;
                formatted += kVisionTurnEnd;
                if (!vision_tools) {
                    formatted += assistant_turn_prefix();
                }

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
            if (replay_text(formatted) != 0) {
                return 2;
            }
        } else if (turn.role == kRoleAssistant) {
            if (turn.text.empty()) {
                continue;
            }
            std::string formatted;
            const auto image_ack = vision_tools ? parse_image_acknowledgement(turn.text) : std::nullopt;
            if (image_ack) {
                std::vector<common_chat_msg> image_turn;
                build_tool_history_from_restore_turns({ turn }, image_turn);
                formatted = format_vision_tool_messages(image_turn, /*include_assistant=*/true);
                if (formatted.empty()) {
                    formatted = std::string(assistant_turn_prefix()) + turn.text + kVisionTurnEnd;
                } else if (!image_ack->continuation.empty()) {
                    formatted += assistant_turn_prefix();
                    formatted += image_ack->continuation;
                    formatted += kVisionTurnEnd;
                }
            } else if (ctx_vision_) {
                if (vision_tools) {
                    formatted = assistant_turn_prefix();
                }
                formatted += turn.text;
                formatted += kVisionTurnEnd;
                common_chat_msg msg;
                msg.role = kRoleAssistant;
                msg.content = turn.text;
                chat_msgs_.push_back(msg);
            } else {
                const bool has_tmpl = common_chat_templates_was_explicit(chat_templates_.get());
                formatted = has_tmpl ? chat_add_and_format(kRoleAssistant, turn.text, true) : turn.text;
            }
            if (replay_text(formatted) != 0) {
                return 2;
            }
        } else if (turn.role == kRoleSystem) {
            if (vision_tools) {
                tool_schemas_pending_json_ = tool_schemas_json_;
                if (apply_system_prompt(turn.text, /*keep_state=*/true) != 0) {
                    return 2;
                }
                continue;
            }
            std::string formatted = turn.text;
            if (common_chat_templates_was_explicit(chat_templates_.get())) {
                formatted = chat_add_and_format(kRoleSystem, turn.text);
            }
            if (replay_text(formatted) != 0) {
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
