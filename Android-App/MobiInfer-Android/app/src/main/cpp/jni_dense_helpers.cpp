#include "jni_dense_helpers.h"

#include "logging.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <exception>
#include <random>
#include <sstream>

namespace mobiinfer {

namespace {

constexpr const char * kRoleSystem    = "system";
constexpr const char * kRoleUser      = "user";
constexpr const char * kRoleAssistant = "assistant";

} // namespace

std::string format_jni_last_error(
        const std::string & primary,
        const std::string & backend_err,
        const std::string & log_err,
        const std::string & soc,
        int arch,
        int htp_sessions) {
    const std::string & effective_log = !backend_err.empty() ? backend_err : log_err;
    std::ostringstream oss;
    oss << "[soc=" << (soc.empty() ? "unknown" : soc)
        << ", arch=" << (arch > 0 ? ("v" + std::to_string(arch)) : "unavailable")
        << ", htp=" << htp_sessions << "] ";
    if (!primary.empty()) {
        oss << primary;
        if (!effective_log.empty() && primary.find(effective_log) == std::string::npos) {
            oss << " | " << effective_log;
        }
    } else if (!effective_log.empty()) {
        oss << effective_log;
    } else {
        return {};
    }
    return oss.str();
}

void apply_minicpm5_thinking_suffix(std::string & prompt, bool enable_thinking) {
    static const char kAss[] = "<|im_start|>assistant\n";
    static const char kOpen[] = "<think>\n";
    static const char kClosed[] = "<think>\n\n</think>\n\n";
    const size_t ass_len = sizeof(kAss) - 1;
    const auto pos = prompt.rfind(kAss);
    if (pos != std::string::npos) {
        const std::string rest = prompt.substr(pos + ass_len);
        if (rest.empty() || rest == kOpen || rest == kClosed) {
            prompt.resize(pos);
        }
    }
    prompt += kAss;
    prompt += enable_thinking ? kOpen : kClosed;
}

const char * assistant_turn_prefix(int minicpmv_version, bool enable_thinking) {
    switch (minicpmv_version) {
        case 46:
        case 460:
        case 461:
        case 47:
            return enable_thinking
                ? "<|im_start|>assistant\n<think>\n"
                : "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        default:
            return "<|im_start|>assistant\n";
    }
}

common_chat_params safe_chat_templates_apply(
        const struct common_chat_templates * tmpls,
        common_chat_templates_inputs inputs) {
    try {
        return common_chat_templates_apply(tmpls, inputs);
    } catch (const std::exception & e) {
        if (inputs.use_jinja) {
            LOGw("common_chat_templates_apply(jinja) failed (%s); falling back to legacy template", e.what());
            inputs.use_jinja = false;
            inputs.tools.clear();
            inputs.reasoning_format = COMMON_REASONING_FORMAT_NONE;
            return common_chat_templates_apply(tmpls, inputs);
        }
        throw;
    }
}

std::string safe_chat_format_single(
        const struct common_chat_templates * tmpls,
        const std::vector<common_chat_msg> & past_msg,
        const common_chat_msg & new_msg,
        bool add_ass,
        bool use_jinja) {
    try {
        return common_chat_format_single(tmpls, past_msg, new_msg, add_ass, use_jinja);
    } catch (const std::exception & e) {
        if (use_jinja) {
            LOGw("common_chat_format_single(jinja) failed (%s); falling back to legacy template", e.what());
            return common_chat_format_single(tmpls, past_msg, new_msg, add_ass, false);
        }
        throw;
    }
}

std::optional<ImageAck> parse_image_acknowledgement(const std::string & text) {
    // Machine form first: one JSON object holding the whole payload, so a
    // prompt containing ']', quotes, backslashes or newlines cannot truncate
    // it. The marker is versioned so the format can change without guessing.
    static const std::string json_prefix = "\x01image-gen:v1:";
    const size_t json_at = text.find(json_prefix);
    if (json_at != std::string::npos) {
        const size_t begin = json_at + json_prefix.size();
        const size_t end   = text.find('\x01', begin);
        const std::string payload =
            text.substr(begin, end == std::string::npos ? std::string::npos : end - begin);
        try {
            const auto obj = nlohmann::ordered_json::parse(payload);
            ImageAck ack;
            ack.prompt = obj.value("prompt", std::string{});
            ack.result = obj.value("result", std::string{"The image was generated and shown to the user."});
            if (!ack.prompt.empty()) {
                return ack;
            }
        } catch (const std::exception & e) {
            LOGe("%s: bad image-gen payload: %s", __func__, e.what());
        }
    }

    // Legacy text form, kept for conversations written before the JSON bridge.
    static const std::string prefix = "[image generated: ";
    const size_t at = text.rfind(prefix);
    if (at == std::string::npos) {
        return std::nullopt;
    }
    const size_t end = text.find(']', at + prefix.size());
    if (end == std::string::npos) {
        return std::nullopt;
    }
    ImageAck ack;
    ack.prompt = text.substr(at + prefix.size(), end - at - prefix.size());
    ack.result = "The image was generated and shown to the user.";
    return ack;
}

void append_image_tool_turn(
        std::vector<common_chat_msg> & tool_history,
        const std::string & prompt,
        const std::string & file_name) {
    common_chat_tool_call call;
    call.id        = "call_live_" + std::to_string(tool_history.size());
    call.name      = "generate_image";
    call.arguments = nlohmann::ordered_json{{"prompt", prompt}}.dump();

    common_chat_msg assistant;
    assistant.role = kRoleAssistant;
    assistant.tool_calls.push_back(call);
    tool_history.push_back(std::move(assistant));

    common_chat_msg result;
    result.role         = "tool";
    result.tool_call_id = call.id;
    result.tool_name    = call.name;
    result.content      = "The image \"" + file_name + "\" was generated and shown to the user.";
    tool_history.push_back(std::move(result));
}

void build_tool_history_from_restore_turns(
        const std::vector<RestoreTurn> & turns,
        std::vector<common_chat_msg> & out_tool_history) {
    out_tool_history.clear();
    int seq = 0;
    for (const auto & turn : turns) {
        if (turn.role == kRoleSystem) {
            continue;  // the system prompt is prepended separately
        }
        common_chat_msg msg;
        msg.role = turn.role;
        const auto parsed = turn.role == kRoleAssistant
            ? parse_image_acknowledgement(turn.text)
            : std::nullopt;
        if (turn.role == kRoleAssistant && parsed) {
            common_chat_tool_call call;
            ++seq;
            call.id        = "call_img" + std::to_string(seq);
            call.name      = "generate_image";
            call.arguments = nlohmann::ordered_json{{"prompt", parsed->prompt}}.dump();
            msg.tool_calls.push_back(call);
            out_tool_history.push_back(std::move(msg));

            common_chat_msg result;
            result.role         = "tool";
            result.tool_call_id = call.id;
            result.tool_name    = call.name;
            result.content      = parsed->result;
            out_tool_history.push_back(std::move(result));
            continue;
        }
        std::string content = turn.text;
        if (turn.role == kRoleAssistant) {
            // Split <think>...</think> the same way the live path does, so the
            // template can place reasoning_content where it expects it.
            const size_t open = content.find("<think" ">");
            const size_t close = content.find("</think" ">");
            if (open != std::string::npos && close != std::string::npos && close > open) {
                msg.reasoning_content = content.substr(open + 7, close - open - 7);
                content = content.substr(close + 8);
            }
        }
        if (turn.role == kRoleUser && !turn.images.empty()) {
            // The template handles text only; drop the picture but say it
            // was part of the turn instead of replaying a question that
            // looks self-contained.
            content = "(a picture was attached) " + content;
        }
        msg.content = std::move(content);
        out_tool_history.push_back(std::move(msg));
    }
    LOGi("%s: %zu template message(s) for the tool-aware prompt", __func__, out_tool_history.size());
}

std::string format_dense_diagnostics_json(
        llama_context * ctx,
        const DenseTurnDiagnostics & diag,
        bool context_truncated,
        int32_t current_position,
        int32_t n_ctx,
        bool kv_snapshot_enabled,
        uint32_t kv_snapshot_min_tokens) {
    if (!ctx || !diag.has_turn) {
        return "{}";
    }
    const auto perf = llama_perf_context(ctx);
    const double prefill_ms = perf.t_p_eval_ms > 0.0 ? perf.t_p_eval_ms : diag.prefill_ms;
    const double decode_ms  = perf.t_eval_ms >= 0.0 ? perf.t_eval_ms : 0.0;
    const int32_t eval_tok  = diag.eval_tokens > 0
        ? diag.eval_tokens
        : std::max<int32_t>(0, perf.n_p_eval);
    const int32_t cached_tok = std::max<int32_t>(0, diag.cached_tokens);
    const int32_t total_tok  = std::max<int32_t>(diag.prompt_tokens, cached_tok + eval_tok);
    const char * overflow = context_truncated
        ? "context_limit_truncated"
        : (diag.ctx_shifted ? "context_shifted" : "none");
    const auto pstats = llama_context_get_pressure_stats(ctx);
    const char * offload_mode =
        pstats.kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_IDLE_EVICT ? "idle_evict" :
        (pstats.kv_offload_mode == LLAMA_KV_OFFLOAD_MODE_STREAMING ? "streaming" : "resident");
    const nlohmann::ordered_json j = {
        {"prompt_tokens_total",    total_tok},
        {"cached_tokens",          cached_tok},
        {"eval_tokens",            eval_tok},
        {"predicted_tokens",       std::max<int32_t>(0, perf.n_eval)},
        {"dense_eog",              diag.dense_eog},
        {"prefill_ms",             prefill_ms},
        {"prompt_eval_ms",         prefill_ms},
        {"snapshot_restore_ms",    0.0},
        {"snapshot_save_ms",       0.0},
        {"ttft_ms",                diag.ttft_ms > 0.0 ? diag.ttft_ms : prefill_ms},
        {"decode_ms",              decode_ms},
        {"vision_encode_ms",       0.0},
        {"prefix_cache_source",    cached_tok > 0 ? "ram_slot" : "none"},
        {"kv_used_tokens",         std::max<int32_t>(0, current_position)},
        {"kv_capacity_tokens",     std::max<int32_t>(0, n_ctx)},
        {"kv_overflow",            overflow},
        {"kv_offload_mode",        offload_mode},
        {"cache_prompt_requested", true},
        {"slot_kv_reused",         cached_tok > 0},
        {"slot_reset_forced",      false},
        {"slot_reset_reason",      "none"},
        {"kv_snapshot", {
            {"enabled",         kv_snapshot_enabled},
            {"propagated",      false},
            {"min_tokens",      kv_snapshot_min_tokens},
            {"restore_status",  "skip_unattached"},
            {"restored_tokens", 0},
            {"restore_ms",      0.0},
            {"save_status",     "skip_unattached"},
            {"saved_tokens",    0},
            {"save_ms",         0.0},
            {"invalidation",    "none"},
            {"store_hits",      0},
            {"store_misses",    0},
            {"store_saves",     0},
            {"store_evictions", 0},
            {"store_corrupt",   0},
        }},
    };
    return j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

const char * dense_media_marker() {
    static const std::string marker = [] {
        uint64_t bits = static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        try {
            std::random_device rd;
            bits ^= (static_cast<uint64_t>(rd()) << 32) ^ rd();
        } catch (...) {
            // Keep the clock-derived value; never throw across JNI.
        }
        char hex[17];
        std::snprintf(hex, sizeof(hex), "%016" PRIx64, bits);
        return std::string("<__media_") + hex + "__>";
    }();
    return marker.c_str();
}

} // namespace mobiinfer
