#pragma once

#include <string>
#include <string_view>
#include <vector>
#include <functional>
#include <memory>
#include <mutex>

struct omni_context;
struct common_params;
struct llama_model;
struct llama_context;
class SessionManager;

namespace httplib {
namespace ws { class WebSocket; }
}

// ============================================================================
// Shared MiniCPM-o 5.5 + 4.5 model path & duplex configuration helpers
// ============================================================================

// Resolve the first existing component path relative to model_root in priority
// order; falls back to model_root + "/" + candidates.front() when none exist
// so callers receive a descriptive path for validation/error reporting.
std::string resolve_omni_component_path(const std::string & model_root,
                                        const std::vector<std::string> & candidates);

// Derive unset vision/audio/TTS sub-model paths and tts_bin_dir from -m
// (supports both MiniCPM-o 5.5 and MiniCPM-o 4.5 directory layouts).
// Returns false if params.model.path is empty.
bool ensure_omni_model_paths(common_params & params);

// Snapshot / forget post-omni_init defaults (prompts + duplex decision knobs)
// so reusing a shared omni_context across sessions never leaks overrides.
void snapshot_omni_defaults(omni_context * octx);
void forget_omni_defaults(const omni_context * octx);

// Apply MiniCPM-o 5.5 duplex listen/speak decision & slot protocol knobs onto
// omni_context (safe no-op for optional fields not present on older omni.h).
void apply_omni_duplex_config(omni_context * octx,
                              const std::string & ls_decision_mode,
                              bool has_ls_decision_mode,
                              float ls_speak_threshold,
                              bool has_ls_speak_threshold,
                              int duplex_slot_protocol,
                              bool has_duplex_slot_protocol);

// Apply a custom system_prompt cleanly alongside ref_audio and prompt_cache.gguf
// for both full-duplex and turn-based/simplex sessions (sets both omni_* and audio_*).
void apply_omni_system_prompt(omni_context * octx,
                              const std::string & system_prompt,
                              bool duplex_mode,
                              bool use_ref_audio_slot);

// ============================================================================
// WS /backend handler — main entry point called from server-omni.cpp
// ============================================================================

void handle_ws_backend(httplib::ws::WebSocket & ws,
                       SessionManager & session_mgr,
                       common_params & params_base,
                       llama_model * model,
                       llama_context * ctx,
                       std::shared_ptr<omni_context> & shared_octx,  // server-owned, reused across sessions
                       std::mutex & octx_mutex);

// ============================================================================
// Helpers: base64 audio/JPEG → temp files
// ============================================================================

struct TempMediaFiles {
    std::string audio_path;      // WAV file path (empty if no audio)
    std::string image_path;      // PNG/JPEG file path (empty if no image)

    // Write base64 float32 PCM to a temp WAV file
    // Returns empty string on failure
    static std::string write_audio_wav(const std::string & b64, const std::string & temp_dir, int counter);

    // Write base64 JPEG/PNG bytes to a temp file
    // Returns empty string on failure
    static std::string write_image_jpeg(const std::string & b64, const std::string & temp_dir, int counter);

    // Create a temp file from raw bytes
    static std::string write_temp_file(const std::string & temp_dir, const std::string & prefix,
                                       const std::string & suffix, const void * data, size_t len);

    // Clean up temp files
    void cleanup();
};
