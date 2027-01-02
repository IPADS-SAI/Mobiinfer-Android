#pragma once

// Internal dense-path chat formatting, tool-history restore, error formatting,
// and turn-diagnostics JSON helpers extracted from llama_jni.cpp.

#include "chat.h"
#include "llama.h"
#include "moe_runtime.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace mobiinfer {

// Format last JNI error with SoC/arch/HTP context.
std::string format_jni_last_error(
        const std::string & primary,
        const std::string & backend_err,
        const std::string & log_err,
        const std::string & soc,
        int arch,
        int htp_sessions);

// MiniCPM5 / V-4.6 thinking prompt suffix & assistant turn header helpers.
void apply_minicpm5_thinking_suffix(std::string & prompt, bool enable_thinking);
const char * assistant_turn_prefix(int minicpmv_version, bool enable_thinking);

// Chat template formatters with safe Jinja -> legacy fallback.
common_chat_params safe_chat_templates_apply(
        const struct common_chat_templates * tmpls,
        common_chat_templates_inputs inputs);

std::string safe_chat_format_single(
        const struct common_chat_templates * tmpls,
        const std::vector<common_chat_msg> & past_msg,
        const common_chat_msg & new_msg,
        bool add_ass,
        bool use_jinja);

// Parsed assistant acknowledgement for a completed generate_image tool turn.
struct ImageAck {
    std::string prompt;
    std::string result;
};

std::optional<ImageAck> parse_image_acknowledgement(const std::string & text);

// Append a completed live generate_image turn to the tool-aware history.
void append_image_tool_turn(
        std::vector<common_chat_msg> & tool_history,
        const std::string & prompt,
        const std::string & file_name);

// Rebuild the tool-aware template message list from saved conversation turns.
void build_tool_history_from_restore_turns(
        const std::vector<RestoreTurn> & turns,
        std::vector<common_chat_msg> & out_tool_history);

// Per-turn diagnostic state for Direct-JNI dense path (non-MoeRuntime).
struct DenseTurnDiagnostics {
    int32_t prompt_tokens    = 0;
    int32_t cached_tokens    = 0;
    int32_t eval_tokens      = 0;
    double  prefill_ms       = 0.0;
    double  ttft_ms          = 0.0;
    int64_t request_start_us = 0;
    bool    first_tok_seen   = false;
    bool    ctx_shifted      = false;
    bool    has_turn         = false;
    bool    dense_eog        = false;

    void reset() {
        *this = DenseTurnDiagnostics{};
    }
};

// Serialize Direct-JNI dense turn diagnostics to the JSON payload returned by
// LlamaEngine.nativeReadLastRequestDiagnostics.
std::string format_dense_diagnostics_json(
        llama_context * ctx,
        const DenseTurnDiagnostics & diag,
        bool context_truncated,
        int32_t current_position,
        int32_t n_ctx,
        bool kv_snapshot_enabled,
        uint32_t kv_snapshot_min_tokens);

// Per-process random image marker (like, but distinct from, the server's), so
// chat text containing mtmd's default "<__media__>" is not taken as an image slot.
const char * dense_media_marker();

} // namespace mobiinfer
