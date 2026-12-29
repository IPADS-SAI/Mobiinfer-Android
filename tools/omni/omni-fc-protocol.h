#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

struct llama_vocab;

namespace omni_fc {

constexpr int kDefaultListenNonSpokenBudget = 45;
constexpr int kDefaultSpeakNonSpokenBudget  = 25;
constexpr int kAudioSampleRate              = 16000;

// ============================================================================
// Exceptions
// ============================================================================

class OmniFcError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class OmniFcToolValidationError : public OmniFcError {
public:
    using OmniFcError::OmniFcError;
};

class OmniFcToolDeserializeError : public OmniFcError {
public:
    using OmniFcError::OmniFcError;
};

class OmniFcPayloadSpecialTokenError : public OmniFcError {
public:
    using OmniFcError::OmniFcError;
};

class OmniFcProtocolViolation : public OmniFcError {
public:
    OmniFcProtocolViolation(std::string code_in, const std::string & message)
        : OmniFcError(message), code(std::move(code_in)) {}

    std::string code;
};

// ============================================================================
// Tool Formats & Special Token Registry (FDB v3)
// ============================================================================

enum class ToolFormat : int {
    MINICPM4_XML = 0,
    OPENAI_JSON  = 1,
};

ToolFormat   parse_tool_format(std::string_view name);
const char * tool_format_name(ToolFormat fmt);

enum class SpecialTokenKey : int {
    IM_START = 0,
    IM_END,
    AUDIO_START,
    AUDIO_END,
    UNIT_START,
    UNIT_END,
    USER_VIDEO_SLOT_START,
    USER_VIDEO_SLOT_END,
    IMAGE_START,
    IMAGE_PLACEHOLDER,
    IMAGE_END,
    SLICE_START,
    SLICE_END,
    USER_AUDIO_SLOT_START,
    AUDIO_PLACEHOLDER,
    USER_AUDIO_SLOT_END,
    INPUT_EVENT_SLOT_START,
    INPUT_EVENT_SLOT_END,
    TOOL_RESPONSE_START,
    TOOL_RESPONSE_END,
    TOOL_RESPONSE_EVENT_START,
    TOOL_RESPONSE_EVENT_END,
    STANDALONE_EVENT_START,
    STANDALONE_EVENT_END,
    TOOL_CALL_ID_START,
    TOOL_CALL_ID_END,
    TOOL_STARTED,
    EVENT_BUDGET_REACHED,
    TOOL_RESPONSE_STREAMING,
    AI_SPOKEN_SLOT_START,
    AI_SPOKEN_SLOT_END,
    LISTEN,
    SPEAK,
    SPOKEN_SLOT_EOS,
    SPOKEN_TURN_EOS,
    TTS_PAD,
    AI_NON_SPOKEN_SLOT_START,
    AI_NON_SPOKEN_SLOT_END,
    NO_ACTION,
    THINK_START,
    THINK_END,
    TOOL_CALL_START,
    TOOL_CALL_END,
    NON_SPOKEN_EOS,
    NON_SPOKEN_BUDGET_REACHED,
    NON_SPOKEN_HOLD,
    NON_SPOKEN_ABORT,
    COUNT
};

const char *              special_token_key_name(SpecialTokenKey key);
const char *              special_token_display_name(SpecialTokenKey key);
std::vector<const char *> special_token_candidates(SpecialTokenKey key);

using OmniFcEncodeFn = std::function<std::vector<int32_t>(const std::string &)>;
using OmniFcDecodeFn = std::function<std::string(const std::vector<int32_t> &)>;

class OmniFcTokenTable {
public:
    OmniFcTokenTable();

    static OmniFcTokenTable from_lookup(
        const std::function<int32_t(const std::string &)> & lookup_fn,
        bool strict = false);

    static OmniFcTokenTable from_vocab(
        const struct llama_vocab * vocab,
        bool strict = false);

    // Deterministic MiniCPM-o 5.5 control-token table for offline unit tests.
    static OmniFcTokenTable make_o55_default();

    void set_token(SpecialTokenKey key, int32_t token_id, std::string display = "");
    void add_extra_control_token(int32_t token_id, std::string literal = "");

    int32_t id(SpecialTokenKey key) const;
    int32_t require_id(SpecialTokenKey key) const;

    bool is_special(int32_t token_id) const;
    bool is_control(int32_t token_id) const;
    bool is_ordinary(int32_t token_id, int32_t vocab_size = -1) const;

    std::optional<SpecialTokenKey> key_of(int32_t token_id) const;
    std::string                    display_of(int32_t token_id) const;

    bool                         has_fc_duplex_tokens() const;
    std::vector<SpecialTokenKey> missing_fc_duplex_keys() const;

    // Encodes ordinary payload text and rejects any control/special token injection.
    std::vector<int32_t> encode_ordinary_checked(
        const std::string & text,
        const OmniFcEncodeFn & raw_encode) const;

    std::string render_token_stream(
        const std::vector<int32_t> & token_ids,
        const OmniFcDecodeFn & decode_ordinary) const;

private:
    std::vector<int32_t>                        key_to_id_;
    std::vector<std::string>                    key_to_display_;
    std::unordered_map<int32_t, SpecialTokenKey> id_to_key_;
    std::unordered_map<int32_t, std::string>    id_to_display_;
    std::unordered_set<int32_t>                 extra_control_ids_;
    std::vector<std::string>                    control_literals_;
};

// ============================================================================
// (1) System Prompt & Tool Serialization (`minicpm4_xml` and `openai_json`)
// ============================================================================

struct OmniFcToolDefinition {
    std::string                name;
    std::optional<std::string> description;
    std::string                parameters_json = "{}";
    std::optional<bool>        strict;
};

struct OmniFcToolCall {
    std::string id;
    std::string name;
    std::string arguments_json = "{}";
};

struct OmniFcToolCallParseResult {
    std::string wire;
    std::string id;
    std::string name;
    std::string arguments_json;
    std::string error;

    bool ok() const { return error.empty(); }
};

struct OmniFcToolSystemBlock {
    std::string preamble;
    std::string definitions;
    std::string guidelines;

    std::string combined() const { return preamble + definitions + guidelines; }
};

enum class SystemSegmentKind : int {
    TEXT  = 0,
    AUDIO = 1,
};

struct OmniFcSystemSegment {
    SystemSegmentKind kind = SystemSegmentKind::TEXT;
    std::string       text;
    std::string       audio_ref;

    static OmniFcSystemSegment make_text(std::string text_in);
    static OmniFcSystemSegment make_audio(std::string audio_ref_in = "");
};

struct OmniFcSystemContent {
    std::vector<OmniFcSystemSegment>  segments;
    std::vector<OmniFcToolDefinition> tools;
};

struct OmniFcPrefillPart {
    bool                 is_audio = false;
    std::vector<int32_t> token_ids;
    std::string          audio_ref;
};

struct OmniFcSystemPrefillPlan {
    std::vector<OmniFcPrefillPart> parts;
    std::vector<int32_t>           audit_token_ids;
    int                            audio_segment_count = 0;
    std::string                    rendered_prompt;
};

std::vector<OmniFcToolDefinition> parse_and_validate_tools_json(
    const std::string & tools_json,
    bool validate_schema = true);

std::string serialize_tool_definitions(
    const std::vector<OmniFcToolDefinition> & tools,
    bool validate_schema = true);

OmniFcToolSystemBlock render_tool_system_block(
    const std::vector<OmniFcToolDefinition> & tools,
    ToolFormat format = ToolFormat::MINICPM4_XML,
    bool validate_schema = true);

std::string build_fc_system_prompt(
    const OmniFcSystemContent & system,
    ToolFormat format = ToolFormat::MINICPM4_XML,
    bool validate_schema = true);

std::string build_fc_system_prompt(
    const std::string & prefix_text,
    bool has_ref_audio,
    const std::string & task_text,
    const std::vector<OmniFcToolDefinition> & tools,
    ToolFormat format = ToolFormat::MINICPM4_XML,
    bool validate_schema = true);

std::string build_fc_system_prompt_from_json(
    const std::string & prefix_text,
    const std::string & tools_json,
    ToolFormat format = ToolFormat::MINICPM4_XML,
    bool has_ref_audio = false,
    const std::string & task_text = "",
    bool validate_schema = true);

OmniFcSystemPrefillPlan build_fc_system_prefill_plan(
    const OmniFcSystemContent & system,
    const OmniFcTokenTable & tokens,
    const OmniFcEncodeFn & encode_ordinary,
    ToolFormat format = ToolFormat::MINICPM4_XML,
    bool validate_schema = true);

std::string serialize_tool_call(
    const OmniFcToolCall & call,
    ToolFormat format = ToolFormat::MINICPM4_XML,
    const OmniFcToolDefinition * definition = nullptr,
    bool validate = true);

OmniFcToolCall deserialize_tool_call(
    const std::string & wire,
    const OmniFcToolDefinition & definition,
    ToolFormat format = ToolFormat::MINICPM4_XML);

OmniFcToolCallParseResult safe_deserialize_tool_call(
    const std::string & wire,
    const std::vector<OmniFcToolDefinition> & definitions,
    ToolFormat format = ToolFormat::MINICPM4_XML);

// ============================================================================
// (2) `<input_event_slot>` Builder
// ============================================================================

enum class InputEventKind : int {
    TOOL_RESPONSE    = 0,
    TOOL_STARTED     = 1,
    STANDALONE_EVENT = 2,
};

struct OmniFcInputEvent {
    InputEventKind kind = InputEventKind::TOOL_RESPONSE;
    std::string    tool_call_id;
    std::string    content;
    bool           content_is_null = false;

    static OmniFcInputEvent make_tool_started(std::string call_id);
    static OmniFcInputEvent make_tool_response(std::string call_id, std::string text_content);
    static OmniFcInputEvent make_tool_response_null(std::string call_id);
    static OmniFcInputEvent make_tool_response_json(std::string call_id, const std::string & json_payload);
    static OmniFcInputEvent make_standalone_event(std::string event_content);
};

std::string normalize_tool_response_json(const std::string & raw_json);

std::string build_input_event_slot(const std::vector<OmniFcInputEvent> & events);

std::string build_input_event_slot_from_json(const std::string & events_json);

std::vector<int32_t> build_input_event_slot_tokens(
    const std::vector<OmniFcInputEvent> & events,
    const OmniFcTokenTable & tokens,
    const OmniFcEncodeFn & encode_ordinary);

// ============================================================================
// (3) FDB v3 Protocol FSM & Cross-Unit `<ai_non_spoken_slot>` Budget Controller
// ============================================================================

enum class FsmPhase : int {
    BEFORE_SYSTEM = 0,
    BETWEEN_UNITS,
    UNIT_OPEN,
    PREFILLED,
    SPOKEN,
    SPOKEN_DONE,
    SPOKEN_CLOSED,
    NON_SPOKEN,
    NON_SPOKEN_DONE,
    NON_SPOKEN_CLOSED,
    ENDED
};

enum class SpokenStep : int {
    FIRST = 0,
    SPEAK_NO_TEXT,
    SPEAK_TEXT,
    AFTER_TURN_EOS,
    AFTER_PAD
};

enum class TtsPadProtocol : int {
    REVISED = 0,
    LEGACY  = 1,
};

enum class NonSpokenWrapper : int {
    NONE      = 0,
    THINK     = 1,
    TOOL_CALL = 2,
};

enum class NonSpokenCloseReason : int {
    NONE = 0,
    NO_ACTION,
    EOS,
    BUDGET_REACHED,
    HOLD,
    ABORT
};

const char * non_spoken_close_reason_name(NonSpokenCloseReason reason);
const char * non_spoken_wrapper_name(NonSpokenWrapper wrapper);

struct OmniFcFsmConfig {
    bool           allow_multi_wrapper_per_slot = true;
    bool           allow_thinking               = true;
    TtsPadProtocol tts_pad_protocol             = TtsPadProtocol::REVISED;
};

struct OmniFcStepOptions {
    bool                         is_frame_track      = false;
    bool                         is_spoken_track     = false;
    bool                         is_non_spoken_track = false;
    bool                         allow_ordinary      = false;
    bool                         allow_system_prefill = false;
    bool                         allow_unit_prefill   = false;
    std::vector<SpecialTokenKey> model_special_keys;
    std::vector<SpecialTokenKey> framework_special_keys;
};

class OmniFcProtocolFsm {
public:
    explicit OmniFcProtocolFsm(OmniFcFsmConfig config = {});

    void reset();

    const OmniFcFsmConfig & config() const { return config_; }

    OmniFcStepOptions options() const;
    bool              can_end_session() const;
    std::string       state_label() const;

    void advance_system_prefill();
    void advance_unit_prefill();
    void advance_session_end();
    void advance_ordinary(bool check_actor = false, bool is_model_actor = true);
    void advance_special(SpecialTokenKey key, bool check_actor = false, bool is_model_actor = true);
    void advance_token(int32_t token_id, const OmniFcTokenTable & tokens, int32_t vocab_size = -1);

    // Framework-forced non-spoken close (supports BUDGET_REACHED, HOLD, ABORT even at 0 decoded tokens).
    void force_close_non_spoken(NonSpokenCloseReason reason);

    // Applies protocol constraints to raw LLM logits in-place (`-INFINITY` for disallowed tokens).
    // If exactly one non-ordinary model token is forced, returns that token ID without needing sampling.
    std::optional<int32_t> apply_logit_mask(
        float * logits,
        int32_t n_vocab,
        const OmniFcTokenTable & tokens) const;

    FsmPhase         phase() const { return phase_; }
    int              unit_index() const { return unit_index_; }
    bool             turn_open() const { return turn_open_; }
    NonSpokenWrapper active_wrapper() const;
    int              wrapper_payload_tokens() const { return wrapper_payload_; }
    bool             eos_owed() const { return eos_owed_; }
    SpokenStep       spoken_step() const { return spoken_step_; }
    int              slot_decoded_tokens() const { return ns_n_decode_; }
    int              slot_closed_wrappers() const { return ns_closed_; }

private:
    std::vector<SpecialTokenKey> spoken_model_keys(bool & out_allow_ordinary) const;
    std::vector<SpecialTokenKey> non_spoken_model_keys(bool & out_allow_ordinary) const;
    std::string                  classify_special_violation(
        SpecialTokenKey key,
        const OmniFcStepOptions & opts,
        bool check_actor,
        bool is_model_actor) const;

    OmniFcFsmConfig  config_;
    FsmPhase         phase_                    = FsmPhase::BEFORE_SYSTEM;
    int              unit_index_               = -1;
    bool             turn_open_                = false;
    NonSpokenWrapper persistent_wrapper_       = NonSpokenWrapper::NONE;
    int              wrapper_payload_          = 0;
    bool             eos_owed_                 = false;
    SpokenStep       spoken_step_              = SpokenStep::FIRST;
    bool             turn_open_at_slot_start_  = false;

    bool             ns_first_                 = true;
    NonSpokenWrapper ns_cur_                   = NonSpokenWrapper::NONE;
    int              ns_closed_                = 0;
    int              ns_n_decode_              = 0;
};

struct OmniFcBudgetConfig {
    int listen_budget = kDefaultListenNonSpokenBudget; // 45
    int speak_budget  = kDefaultSpeakNonSpokenBudget;  // 25

    int budget_for_unit(bool is_listen) const {
        return is_listen ? listen_budget : speak_budget;
    }
};

enum class ClosedSpanKind : int {
    THINK     = 0,
    TOOL_CALL = 1,
};

struct OmniFcClosedSpan {
    ClosedSpanKind            kind             = ClosedSpanKind::THINK;
    int                       start_unit_index = 0;
    int                       end_unit_index   = 0;
    std::string               text;
    OmniFcToolCallParseResult tool_call;
};

struct OmniFcUnitNonSpokenResult {
    int                           unit_index           = 0;
    bool                          is_listen            = true;
    int                           budget_limit         = 0;
    int                           decoded_tokens       = 0;
    bool                          terminated           = false;
    bool                          budget_reached       = false;
    NonSpokenCloseReason          close_reason         = NonSpokenCloseReason::NONE;
    NonSpokenWrapper              carry_over_wrapper   = NonSpokenWrapper::NONE;
    bool                          eos_owed             = false;
    std::vector<int32_t>          slot_token_ids;
    std::vector<int32_t>          full_framed_token_ids;
    std::string                   ordinary_text;
    std::vector<OmniFcClosedSpan> closed_spans;
};

struct OmniFcControllerConfig {
    OmniFcBudgetConfig budget;
    OmniFcFsmConfig    fsm;
    ToolFormat         tool_format     = ToolFormat::MINICPM4_XML;
    bool               strict_protocol = true;
    std::string        call_id_prefix  = "call_";
};

class OmniFcNonSpokenController {
public:
    OmniFcNonSpokenController(
        OmniFcTokenTable tokens,
        OmniFcControllerConfig config = {},
        std::vector<OmniFcToolDefinition> tools = {},
        OmniFcDecodeFn decode_ordinary = nullptr);

    void reset();

    void set_tools(
        std::vector<OmniFcToolDefinition> tools,
        ToolFormat format = ToolFormat::MINICPM4_XML);

    void set_decode_fn(OmniFcDecodeFn decode_ordinary);

    // Opens `<ai_non_spoken_slot>` for the current unit and returns `<ai_non_spoken_slot>` token ID.
    // Selects `listen_budget` (default 45) when `is_listen == true`, else `speak_budget` (default 25),
    // unless `override_budget > 0` is supplied.
    int32_t begin_unit(bool is_listen, int override_budget = -1);

    bool slot_open() const { return slot_open_; }
    bool slot_terminated() const { return slot_terminated_; }
    int  current_unit_budget() const { return current_budget_; }
    int  decoded_in_unit() const { return unit_decoded_count_; }
    int  remaining_budget() const;
    bool can_decode_more() const;
    bool needs_budget_cutoff() const;

    OmniFcStepOptions      allowed_options() const;
    std::optional<int32_t> mask_logits(float * logits, int32_t n_vocab) const;

    // Feeds one generated token inside `<ai_non_spoken_slot>`.
    // Returns true if the slot remains open AND still has remaining token budget for this unit;
    // returns false when the slot naturally terminated (`<|no_action|>`, `<|non_spoken_eos|>`, `<|non_spoken_abort|>`)
    // or reached the unit budget limit (call `finalize_unit()` next to emit `<|non_spoken_budget_reached|>` + `</ai_non_spoken_slot>`).
    bool step_token(int32_t token_id, std::string_view piece = "");

    // Closes `<ai_non_spoken_slot>` for this unit. If the slot is still open (e.g. budget reached),
    // automatically appends `<|non_spoken_budget_reached|>` (or `forced_reason`) and `</ai_non_spoken_slot>`,
    // preserving open `<think>` / `<tool_call>` buffers across units.
    OmniFcUnitNonSpokenResult finalize_unit(
        std::optional<NonSpokenCloseReason> forced_reason = std::nullopt);

    NonSpokenWrapper                       active_wrapper() const;
    bool                                   eos_owed() const { return fsm_.eos_owed(); }
    int                                    completed_units() const { return next_unit_index_; }
    bool                                   can_end_session() const;
    const std::vector<OmniFcClosedSpan> &  all_closed_spans() const { return all_closed_spans_; }
    std::vector<OmniFcToolCallParseResult> all_tool_calls() const;
    std::string                            accumulated_think_text() const;

private:
    std::string flush_buffer(
        const std::vector<int32_t> & ids,
        const std::string & raw_pieces) const;

    void advance_fsm_to_non_spoken_start();

    OmniFcTokenTable                  tokens_;
    OmniFcControllerConfig            config_;
    std::vector<OmniFcToolDefinition> tools_;
    OmniFcDecodeFn                    decode_ordinary_;
    OmniFcProtocolFsm                 fsm_;

    bool                          system_initialized_     = false;
    int                           next_unit_index_        = 0;
    int                           current_unit_index_     = 0;
    bool                          current_is_listen_      = true;
    int                           current_budget_         = 0;
    int                           unit_decoded_count_     = 0;
    bool                          slot_open_              = false;
    bool                          slot_terminated_        = false;
    bool                          slot_end_already_fed_   = false;
    NonSpokenCloseReason          current_close_reason_   = NonSpokenCloseReason::NONE;

    int                           wrapper_start_unit_     = 0;
    std::vector<int32_t>          think_token_buf_;
    std::string                   think_piece_buf_;
    std::vector<int32_t>          tool_call_token_buf_;
    std::string                   tool_call_piece_buf_;

    std::vector<int32_t>          unit_slot_token_ids_;
    std::vector<int32_t>          unit_ordinary_ids_;
    std::string                   unit_ordinary_pieces_;
    std::vector<OmniFcClosedSpan> unit_closed_spans_;
    std::vector<OmniFcClosedSpan> all_closed_spans_;
    int                           next_call_seq_          = 1;
};

// ============================================================================
// Offline / Trace Stream Decoder (`decode_output_ids` counterpart)
// ============================================================================

struct OmniFcDecodedUnit {
    bool                 is_listen            = false;
    std::string          spoken_text;
    NonSpokenCloseReason non_spoken_terminator = NonSpokenCloseReason::NONE;
    std::string          raw_non_spoken;
};

struct OmniFcDecodedSession {
    std::vector<OmniFcDecodedUnit>          units;
    std::string                             spoken_text;
    std::string                             think_text;
    std::vector<OmniFcToolCallParseResult>  tool_calls;
    std::string                             output_render;
};

OmniFcDecodedSession decode_fc_output_tokens(
    const std::vector<int32_t> & output_ids,
    const OmniFcTokenTable & tokens,
    const OmniFcDecodeFn & decode_ordinary,
    const std::vector<OmniFcToolDefinition> & tools = {},
    ToolFormat format = ToolFormat::MINICPM4_XML,
    TtsPadProtocol tts_pad_protocol = TtsPadProtocol::REVISED);

} // namespace omni_fc
