#include "omni-fc-protocol.h"

#if !defined(OMNI_FC_NO_LLAMA)
#include "llama.h"
#endif

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>

namespace omni_fc {

namespace {

using ordered_json = nlohmann::ordered_json;

struct SpecialTokenSpec {
    SpecialTokenKey key;
    const char *    key_name;
    const char *    canonical_display;
    const char *    candidates[4];
    int32_t         default_o55_id;
};

// Complete 47-entry FDB v3 special token table aligned with MiniCPM-o 5.5 `fc_protocol.py`.
constexpr SpecialTokenSpec kSpecialTokenSpecs[] = {
    {SpecialTokenKey::IM_START,                  "im_start",                  "<|im_start|>",                  {"<|im_start|>", nullptr, nullptr, nullptr},                                   248045},
    {SpecialTokenKey::IM_END,                    "im_end",                    "<|im_end|>",                    {"<|im_end|>", nullptr, nullptr, nullptr},                                     248044},
    {SpecialTokenKey::AUDIO_START,               "audio_start",               "<|audio_start|>",               {"<|audio_start|>", "<audio>", nullptr, nullptr},                              248094},
    {SpecialTokenKey::AUDIO_END,                 "audio_end",                 "<|audio_end|>",                 {"<|audio_end|>", "</audio>", nullptr, nullptr},                               248095},
    {SpecialTokenKey::UNIT_START,                "unit_start",                "<unit>",                        {"<unit>", "<|unit|>", "<|unit_start|>", nullptr},                             248085},
    {SpecialTokenKey::UNIT_END,                  "unit_end",                  "</unit>",                       {"</unit>", "<|unit_end|>", nullptr, nullptr},                                 248086},
    {SpecialTokenKey::USER_VIDEO_SLOT_START,     "user_video_slot_start",     "<user_video_slot>",             {"<user_video_slot>", "<|user_video_slot|>", nullptr, nullptr},                248144},
    {SpecialTokenKey::USER_VIDEO_SLOT_END,       "user_video_slot_end",       "</user_video_slot>",            {"</user_video_slot>", "<|user_video_slot_end|>", nullptr, nullptr},           248145},
    {SpecialTokenKey::IMAGE_START,               "image_start",               "<image>",                       {"<image>", "<|image|>", "<|image_start|>", nullptr},                          248075},
    {SpecialTokenKey::IMAGE_PLACEHOLDER,         "image_placeholder",         "<|image_placeholder|>",         {"<|image_placeholder|>", "<|image_pad|>", nullptr, nullptr},                  248077},
    {SpecialTokenKey::IMAGE_END,                 "image_end",                 "</image>",                      {"</image>", "<|image_end|>", nullptr, nullptr},                               248076},
    {SpecialTokenKey::SLICE_START,               "slice_start",               "<slice>",                       {"<slice>", "<|slice|>", nullptr, nullptr},                                    248078},
    {SpecialTokenKey::SLICE_END,                 "slice_end",                 "</slice>",                      {"</slice>", "<|slice_end|>", nullptr, nullptr},                               248079},
    {SpecialTokenKey::USER_AUDIO_SLOT_START,     "user_audio_slot_start",     "<user_audio_slot>",             {"<user_audio_slot>", "<|user_audio_slot|>", nullptr, nullptr},                248146},
    {SpecialTokenKey::AUDIO_PLACEHOLDER,         "audio_placeholder",         "<|audio_placeholder|>",         {"<|audio_placeholder|>", "<|audio_pad|>", nullptr, nullptr},                  248096},
    {SpecialTokenKey::USER_AUDIO_SLOT_END,       "user_audio_slot_end",       "</user_audio_slot>",            {"</user_audio_slot>", "<|user_audio_slot_end|>", nullptr, nullptr},           248147},
    {SpecialTokenKey::INPUT_EVENT_SLOT_START,    "input_event_slot_start",    "<input_event_slot>",            {"<input_event_slot>", "<|input_event_slot|>", nullptr, nullptr},              248148},
    {SpecialTokenKey::INPUT_EVENT_SLOT_END,      "input_event_slot_end",      "</input_event_slot>",           {"</input_event_slot>", "<|input_event_slot_end|>", nullptr, nullptr},         248149},
    {SpecialTokenKey::TOOL_RESPONSE_START,       "tool_response_start",       "<tool_response>",               {"<tool_response>", "<|tool_response|>", nullptr, nullptr},                    248066},
    {SpecialTokenKey::TOOL_RESPONSE_END,         "tool_response_end",         "</tool_response>",              {"</tool_response>", "<|tool_response_end|>", nullptr, nullptr},               248067},
    {SpecialTokenKey::TOOL_RESPONSE_EVENT_START, "tool_response_event_start", "<tool_response_event>",         {"<tool_response_event>", "<|tool_response_event|>", nullptr, nullptr},        248150},
    {SpecialTokenKey::TOOL_RESPONSE_EVENT_END,   "tool_response_event_end",   "</tool_response_event>",        {"</tool_response_event>", "<|tool_response_event_end|>", nullptr, nullptr},   248151},
    {SpecialTokenKey::STANDALONE_EVENT_START,    "standalone_event_start",    "<standalone_event>",            {"<standalone_event>", "<|standalone_event|>", nullptr, nullptr},              248152},
    {SpecialTokenKey::STANDALONE_EVENT_END,      "standalone_event_end",      "</standalone_event>",           {"</standalone_event>", "<|standalone_event_end|>", nullptr, nullptr},         248153},
    {SpecialTokenKey::TOOL_CALL_ID_START,        "tool_call_id_start",        "<tool_call_id>",                {"<tool_call_id>", "<|tool_call_id|>", nullptr, nullptr},                      248154},
    {SpecialTokenKey::TOOL_CALL_ID_END,          "tool_call_id_end",          "</tool_call_id>",               {"</tool_call_id>", "<|tool_call_id_end|>", nullptr, nullptr},                 248155},
    {SpecialTokenKey::TOOL_STARTED,              "tool_started",              "<|tool_started|>",              {"<|tool_started|>", "<tool_started>", nullptr, nullptr},                      248156},
    {SpecialTokenKey::EVENT_BUDGET_REACHED,      "event_budget_reached",      "<|event_budget_reached|>",      {"<|event_budget_reached|>", "<event_budget_reached>", nullptr, nullptr},      248157},
    {SpecialTokenKey::TOOL_RESPONSE_STREAMING,   "tool_response_streaming",   "<|tool_response_streaming|>",   {"<|tool_response_streaming|>", "<tool_response_streaming>", nullptr, nullptr}, 248158},
    {SpecialTokenKey::AI_SPOKEN_SLOT_START,      "ai_spoken_slot_start",      "<ai_spoken_slot>",              {"<ai_spoken_slot>", "<|ai_spoken_slot|>", nullptr, nullptr},                  248159},
    {SpecialTokenKey::AI_SPOKEN_SLOT_END,        "ai_spoken_slot_end",        "</ai_spoken_slot>",             {"</ai_spoken_slot>", "<|ai_spoken_slot_end|>", nullptr, nullptr},             248160},
    {SpecialTokenKey::LISTEN,                    "listen",                    "<|listen|>",                    {"<|listen|>", "<listen>", nullptr, nullptr},                                  248080},
    {SpecialTokenKey::SPEAK,                     "speak",                     "<|speak|>",                     {"<|speak|>", "<speak>", nullptr, nullptr},                                    248081},
    {SpecialTokenKey::SPOKEN_SLOT_EOS,           "spoken_slot_eos",           "<|spoken_slot_eos|>",           {"<|spoken_slot_eos|>", "<|chunk_eos|>", nullptr, nullptr},                    248114},
    {SpecialTokenKey::SPOKEN_TURN_EOS,           "spoken_turn_eos",           "<|spoken_turn_eos|>",           {"<|spoken_turn_eos|>", "<|turn_eos|>", nullptr, nullptr},                     248143},
    {SpecialTokenKey::TTS_PAD,                   "tts_pad",                   "<|tts_pad|>",                   {"<|tts_pad|>", "<tts_pad>", nullptr, nullptr},                                248084},
    {SpecialTokenKey::AI_NON_SPOKEN_SLOT_START,  "ai_non_spoken_slot_start",  "<ai_non_spoken_slot>",          {"<ai_non_spoken_slot>", "<|ai_non_spoken_slot|>", "<ai_fc_slot>", nullptr},   248161},
    {SpecialTokenKey::AI_NON_SPOKEN_SLOT_END,    "ai_non_spoken_slot_end",    "</ai_non_spoken_slot>",         {"</ai_non_spoken_slot>", "<|ai_non_spoken_slot_end|>", "</ai_fc_slot>", nullptr}, 248162},
    {SpecialTokenKey::NO_ACTION,                 "no_action",                 "<|no_action|>",                 {"<|no_action|>", "<no_action>", nullptr, nullptr},                            248163},
    {SpecialTokenKey::THINK_START,               "think_start",               "<think>",                       {"<think>", "<|think|>", "<|think_start|>", nullptr},                          248068},
    {SpecialTokenKey::THINK_END,                 "think_end",                 "</think>",                      {"</think>", "<|think_end|>", nullptr, nullptr},                               248069},
    {SpecialTokenKey::TOOL_CALL_START,           "tool_call_start",           "<tool_call>",                   {"<tool_call>", "<|tool_call|>", "<|tool_call_start|>", nullptr},              248064},
    {SpecialTokenKey::TOOL_CALL_END,             "tool_call_end",             "</tool_call>",                  {"</tool_call>", "<|tool_call_end|>", nullptr, nullptr},                       248065},
    {SpecialTokenKey::NON_SPOKEN_EOS,            "non_spoken_eos",            "<|non_spoken_eos|>",            {"<|non_spoken_eos|>", "<non_spoken_eos>", nullptr, nullptr},                  248164},
    {SpecialTokenKey::NON_SPOKEN_BUDGET_REACHED, "non_spoken_budget_reached", "<|non_spoken_budget_reached|>", {"<|non_spoken_budget_reached|>", "<non_spoken_budget_reached>", nullptr, nullptr}, 248165},
    {SpecialTokenKey::NON_SPOKEN_HOLD,           "non_spoken_hold",           "<|non_spoken_hold|>",           {"<|non_spoken_hold|>", "<non_spoken_hold>", nullptr, nullptr},                248166},
    {SpecialTokenKey::NON_SPOKEN_ABORT,          "non_spoken_abort",          "<|non_spoken_abort|>",          {"<|non_spoken_abort|>", "<non_spoken_abort>", nullptr, nullptr},              248167},
};

static_assert(sizeof(kSpecialTokenSpecs) / sizeof(kSpecialTokenSpecs[0]) ==
                  static_cast<size_t>(SpecialTokenKey::COUNT),
              "kSpecialTokenSpecs must cover every SpecialTokenKey");

const SpecialTokenSpec & spec_for(SpecialTokenKey key) {
    const int idx = static_cast<int>(key);
    if (idx < 0 || idx >= static_cast<int>(SpecialTokenKey::COUNT)) {
        throw OmniFcError("invalid SpecialTokenKey index");
    }
    return kSpecialTokenSpecs[idx];
}

constexpr SpecialTokenKey kRequiredFcDuplexKeys[] = {
    SpecialTokenKey::IM_START,
    SpecialTokenKey::IM_END,
    SpecialTokenKey::UNIT_START,
    SpecialTokenKey::UNIT_END,
    SpecialTokenKey::USER_AUDIO_SLOT_START,
    SpecialTokenKey::USER_AUDIO_SLOT_END,
    SpecialTokenKey::INPUT_EVENT_SLOT_START,
    SpecialTokenKey::INPUT_EVENT_SLOT_END,
    SpecialTokenKey::TOOL_RESPONSE_START,
    SpecialTokenKey::TOOL_RESPONSE_END,
    SpecialTokenKey::TOOL_RESPONSE_EVENT_START,
    SpecialTokenKey::TOOL_RESPONSE_EVENT_END,
    SpecialTokenKey::STANDALONE_EVENT_START,
    SpecialTokenKey::STANDALONE_EVENT_END,
    SpecialTokenKey::TOOL_CALL_ID_START,
    SpecialTokenKey::TOOL_CALL_ID_END,
    SpecialTokenKey::TOOL_STARTED,
    SpecialTokenKey::AI_SPOKEN_SLOT_START,
    SpecialTokenKey::AI_SPOKEN_SLOT_END,
    SpecialTokenKey::LISTEN,
    SpecialTokenKey::SPEAK,
    SpecialTokenKey::SPOKEN_SLOT_EOS,
    SpecialTokenKey::SPOKEN_TURN_EOS,
    SpecialTokenKey::TTS_PAD,
    SpecialTokenKey::AI_NON_SPOKEN_SLOT_START,
    SpecialTokenKey::AI_NON_SPOKEN_SLOT_END,
    SpecialTokenKey::NO_ACTION,
    SpecialTokenKey::THINK_START,
    SpecialTokenKey::THINK_END,
    SpecialTokenKey::TOOL_CALL_START,
    SpecialTokenKey::TOOL_CALL_END,
    SpecialTokenKey::NON_SPOKEN_EOS,
    SpecialTokenKey::NON_SPOKEN_BUDGET_REACHED,
};

// Python `json.dumps(..., ensure_ascii=False, allow_nan=False)` compatible serializer.
void ensure_json_no_nan(const ordered_json & j, const std::string & what) {
    if (j.is_number_float()) {
        const double v = j.get<double>();
        if (!std::isfinite(v)) {
            throw OmniFcToolValidationError(what + " is not JSON-serializable: Out of range float values are not JSON compliant");
        }
    } else if (j.is_array()) {
        for (const auto & item : j) {
            ensure_json_no_nan(item, what);
        }
    } else if (j.is_object()) {
        for (auto it = j.begin(); it != j.end(); ++it) {
            ensure_json_no_nan(it.value(), what);
        }
    }
}

void dump_json_python_style_impl(const ordered_json & j, std::string & out) {
    if (j.is_null()) {
        out += "null";
    } else if (j.is_boolean()) {
        out += j.get<bool>() ? "true" : "false";
    } else if (j.is_number_integer() || j.is_number_unsigned()) {
        out += j.dump();
    } else if (j.is_number_float()) {
        const double v = j.get<double>();
        if (!std::isfinite(v)) {
            throw OmniFcToolValidationError("NaN/Infinity is not valid JSON");
        }
        out += j.dump();
    } else if (j.is_string()) {
        out += j.dump(-1, ' ', false);
    } else if (j.is_array()) {
        out.push_back('[');
        bool first = true;
        for (const auto & elem : j) {
            if (!first) {
                out += ", ";
            }
            first = false;
            dump_json_python_style_impl(elem, out);
        }
        out.push_back(']');
    } else if (j.is_object()) {
        out.push_back('{');
        bool first = true;
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (!first) {
                out += ", ";
            }
            first = false;
            ordered_json key_j = it.key();
            out += key_j.dump(-1, ' ', false);
            out += ": ";
            dump_json_python_style_impl(it.value(), out);
        }
        out.push_back('}');
    }
}

std::string dump_json_python_style(const ordered_json & j) {
    std::string out;
    dump_json_python_style_impl(j, out);
    return out;
}

// ---- UTF-8 & XML 1.0 helpers ----

bool decode_next_utf8(std::string_view s, size_t & pos, uint32_t & cp) {
    if (pos >= s.size()) {
        return false;
    }
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80) {
        cp = b0;
        pos += 1;
        return true;
    }
    if ((b0 & 0xE0) == 0xC0) {
        if (pos + 1 >= s.size()) return false;
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        if ((b1 & 0xC0) != 0x80) return false;
        cp = ((static_cast<uint32_t>(b0 & 0x1F)) << 6) | static_cast<uint32_t>(b1 & 0x3F);
        if (cp < 0x80) return false;
        pos += 2;
        return true;
    }
    if ((b0 & 0xF0) == 0xE0) {
        if (pos + 2 >= s.size()) return false;
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80) return false;
        cp = ((static_cast<uint32_t>(b0 & 0x0F)) << 12) |
             ((static_cast<uint32_t>(b1 & 0x3F)) << 6) |
             static_cast<uint32_t>(b2 & 0x3F);
        if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
        pos += 3;
        return true;
    }
    if ((b0 & 0xF8) == 0xF0) {
        if (pos + 3 >= s.size()) return false;
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        const uint8_t b3 = static_cast<uint8_t>(s[pos + 3]);
        if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80) return false;
        cp = ((static_cast<uint32_t>(b0 & 0x07)) << 18) |
             ((static_cast<uint32_t>(b1 & 0x3F)) << 12) |
             ((static_cast<uint32_t>(b2 & 0x3F)) << 6) |
             static_cast<uint32_t>(b3 & 0x3F);
        if (cp < 0x10000 || cp > 0x10FFFF) return false;
        pos += 4;
        return true;
    }
    return false;
}

bool is_valid_xml_codepoint(uint32_t cp) {
    if (cp == 0x09 || cp == 0x0A || cp == 0x0D) {
        return true;
    }
    if ((cp >= 0x20 && cp <= 0xD7FF) ||
        (cp >= 0xE000 && cp <= 0xFFFD) ||
        (cp >= 0x10000 && cp <= 0x10FFFF)) {
        return true;
    }
    return false;
}

bool has_xml_illegal_char(std::string_view text) {
    size_t pos = 0;
    while (pos < text.size()) {
        uint32_t cp = 0;
        if (!decode_next_utf8(text, pos, cp) || !is_valid_xml_codepoint(cp)) {
            return true;
        }
    }
    return false;
}

void append_utf8_codepoint(std::string & out, uint32_t cp) {
    if (!is_valid_xml_codepoint(cp)) {
        throw OmniFcToolDeserializeError("XML numeric entity references illegal XML codepoint");
    }
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

std::string xml_escape_text(std::string_view text) {
    std::string out;
    out.reserve(text.size() + 16);
    for (char c : text) {
        switch (c) {
            case '&':  out += "&amp;"; break;
            case '<':  out += "&lt;"; break;
            case '>':  out += "&gt;"; break;
            case '\r': out += "&#13;"; break;
            default:   out.push_back(c); break;
        }
    }
    return out;
}

std::string xml_quote_attr(std::string_view text) {
    const bool has_dquote = text.find('"') != std::string_view::npos;
    const bool has_squote = text.find('\'') != std::string_view::npos;
    const char quote = (has_dquote && !has_squote) ? '\'' : '"';

    std::string out;
    out.reserve(text.size() + 8);
    out.push_back(quote);
    for (char c : text) {
        switch (c) {
            case '&':  out += "&amp;"; break;
            case '<':  out += "&lt;"; break;
            case '>':  out += "&gt;"; break;
            case '\r': out += "&#13;"; break;
            case '\n': out += "&#10;"; break;
            case '\t': out += "&#9;"; break;
            case '"':
                if (quote == '"') out += "&quot;";
                else out.push_back('"');
                break;
            default:
                out.push_back(c);
                break;
        }
    }
    out.push_back(quote);
    return out;
}

std::string encode_xml_param_body(std::string_view text) {
    if (text.find('\r') != std::string_view::npos ||
        text.find("]]>") != std::string_view::npos) {
        return xml_escape_text(text);
    }
    if (text.find('<') != std::string_view::npos ||
        text.find('&') != std::string_view::npos ||
        text.find('\n') != std::string_view::npos) {
        std::string out = "<![CDATA[";
        out.append(text.data(), text.size());
        out += "]]>";
        return out;
    }
    return std::string(text);
}

std::string xml_unescape_entities(std::string_view s, bool normalize_attr_ws) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        const char c = s[i];
        if (c == '\r') {
            if (i + 1 < s.size() && s[i + 1] == '\n') {
                ++i;
            }
            out.push_back(normalize_attr_ws ? ' ' : '\n');
            ++i;
            continue;
        }
        if (normalize_attr_ws && (c == '\n' || c == '\t')) {
            out.push_back(' ');
            ++i;
            continue;
        }
        if (c != '&') {
            if (c == '<') {
                throw OmniFcToolDeserializeError("unescaped '<' inside XML text/attribute");
            }
            out.push_back(c);
            ++i;
            continue;
        }
        const size_t semi = s.find(';', i + 1);
        if (semi == std::string_view::npos || semi == i + 1) {
            throw OmniFcToolDeserializeError("unterminated XML entity reference");
        }
        const std::string_view ent = s.substr(i + 1, semi - (i + 1));
        if (ent == "lt") {
            out.push_back('<');
        } else if (ent == "gt") {
            out.push_back('>');
        } else if (ent == "amp") {
            out.push_back('&');
        } else if (ent == "quot") {
            out.push_back('"');
        } else if (ent == "apos") {
            out.push_back('\'');
        } else if (!ent.empty() && ent[0] == '#') {
            uint64_t val = 0;
            if (ent.size() >= 2 && (ent[1] == 'x' || ent[1] == 'X')) {
                if (ent.size() == 2) {
                    throw OmniFcToolDeserializeError("empty hex XML character reference");
                }
                for (size_t k = 2; k < ent.size(); ++k) {
                    const char hc = ent[k];
                    uint64_t d = 0;
                    if (hc >= '0' && hc <= '9') d = static_cast<uint64_t>(hc - '0');
                    else if (hc >= 'a' && hc <= 'f') d = static_cast<uint64_t>(10 + (hc - 'a'));
                    else if (hc >= 'A' && hc <= 'F') d = static_cast<uint64_t>(10 + (hc - 'A'));
                    else throw OmniFcToolDeserializeError("invalid hex digit in XML character reference");
                    val = (val << 4) | d;
                    if (val > 0x10FFFF) throw OmniFcToolDeserializeError("XML character reference out of range");
                }
            } else {
                if (ent.size() == 1) {
                    throw OmniFcToolDeserializeError("empty decimal XML character reference");
                }
                for (size_t k = 1; k < ent.size(); ++k) {
                    const char dc = ent[k];
                    if (dc < '0' || dc > '9') {
                        throw OmniFcToolDeserializeError("invalid decimal digit in XML character reference");
                    }
                    val = val * 10 + static_cast<uint64_t>(dc - '0');
                    if (val > 0x10FFFF) throw OmniFcToolDeserializeError("XML character reference out of range");
                }
            }
            append_utf8_codepoint(out, static_cast<uint32_t>(val));
        } else {
            throw OmniFcToolDeserializeError("unknown XML entity '&" + std::string(ent) + ";'");
        }
        i = semi + 1;
    }
    return out;
}

bool is_xml_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

bool is_xml_name_char(char c) {
    const unsigned char uc = static_cast<unsigned char>(c);
    return std::isalnum(uc) || c == '_' || c == '-' || c == ':' || c == '.' || uc >= 0x80;
}

struct ParsedXmlParam {
    std::string                name;
    std::optional<std::string> text;
};

struct ParsedXmlFunction {
    std::string                 name;
    std::vector<ParsedXmlParam> params;
};

void skip_xml_ws_and_comments(std::string_view src, size_t & pos) {
    while (pos < src.size()) {
        while (pos < src.size() && is_xml_space(src[pos])) {
            ++pos;
        }
        if (src.substr(pos, 4) == "<!--") {
            const size_t end_c = src.find("-->", pos + 4);
            if (end_c == std::string_view::npos) {
                throw OmniFcToolDeserializeError("tool call XML has unterminated comment");
            }
            pos = end_c + 3;
            continue;
        }
        break;
    }
}

std::string parse_xml_name(std::string_view src, size_t & pos) {
    const size_t start = pos;
    while (pos < src.size() && is_xml_name_char(src[pos])) {
        ++pos;
    }
    if (pos == start) {
        throw OmniFcToolDeserializeError("tool call is not valid XML: expected tag or attribute name");
    }
    return std::string(src.substr(start, pos - start));
}

std::unordered_map<std::string, std::string> parse_xml_attributes(
    std::string_view src,
    size_t & pos,
    bool & out_self_closing) {
    std::unordered_map<std::string, std::string> attrs;
    out_self_closing = false;
    while (true) {
        while (pos < src.size() && is_xml_space(src[pos])) {
            ++pos;
        }
        if (pos >= src.size()) {
            throw OmniFcToolDeserializeError("tool call is not valid XML: unexpected EOF inside tag");
        }
        if (src[pos] == '>') {
            ++pos;
            return attrs;
        }
        if (src.substr(pos, 2) == "/>") {
            out_self_closing = true;
            pos += 2;
            return attrs;
        }
        const std::string attr_name = parse_xml_name(src, pos);
        while (pos < src.size() && is_xml_space(src[pos])) {
            ++pos;
        }
        if (pos >= src.size() || src[pos] != '=') {
            throw OmniFcToolDeserializeError("tool call is not valid XML: expected '=' after attribute " + attr_name);
        }
        ++pos;
        while (pos < src.size() && is_xml_space(src[pos])) {
            ++pos;
        }
        if (pos >= src.size() || (src[pos] != '"' && src[pos] != '\'')) {
            throw OmniFcToolDeserializeError("tool call is not valid XML: expected quoted value for attribute " + attr_name);
        }
        const char quote = src[pos++];
        const size_t val_start = pos;
        const size_t val_end = src.find(quote, val_start);
        if (val_end == std::string_view::npos) {
            throw OmniFcToolDeserializeError("tool call is not valid XML: unterminated attribute quote");
        }
        pos = val_end + 1;
        if (attrs.find(attr_name) != attrs.end()) {
            throw OmniFcToolDeserializeError("tool call is not valid XML: duplicate attribute " + attr_name);
        }
        attrs.emplace(attr_name, xml_unescape_entities(src.substr(val_start, val_end - val_start), true));
    }
}

ParsedXmlFunction parse_minicpm4_xml_function(std::string_view content) {
    if (has_xml_illegal_char(content)) {
        throw OmniFcToolDeserializeError("tool call is not valid XML: illegal control or UTF-8 character");
    }
    size_t pos = 0;
    skip_xml_ws_and_comments(content, pos);
    if (pos >= content.size() || content[pos] != '<') {
        throw OmniFcToolDeserializeError("tool call is not valid XML: expected opening '<'");
    }
    ++pos;
    const std::string root_tag = parse_xml_name(content, pos);
    bool root_self_closing = false;
    const auto root_attrs = parse_xml_attributes(content, pos, root_self_closing);
    if (root_tag != "function") {
        throw OmniFcToolDeserializeError("tool call root tag must be <function>, got <" + root_tag + ">");
    }
    const auto it_name = root_attrs.find("name");
    if (it_name == root_attrs.end()) {
        throw OmniFcToolDeserializeError("<function> is missing the name attribute");
    }

    ParsedXmlFunction fn;
    fn.name = it_name->second;

    if (!root_self_closing) {
        while (true) {
            skip_xml_ws_and_comments(content, pos);
            if (pos >= content.size()) {
                throw OmniFcToolDeserializeError("tool call is not valid XML: missing </function>");
            }
            if (content.substr(pos, 2) == "</") {
                pos += 2;
                const std::string close_tag = parse_xml_name(content, pos);
                while (pos < content.size() && is_xml_space(content[pos])) {
                    ++pos;
                }
                if (close_tag != "function" || pos >= content.size() || content[pos] != '>') {
                    throw OmniFcToolDeserializeError("tool call is not valid XML: mismatched closing tag </" + close_tag + ">");
                }
                ++pos;
                break;
            }
            if (content[pos] != '<') {
                throw OmniFcToolDeserializeError("tool call is not valid XML: unexpected character data outside <param>");
            }
            ++pos;
            const std::string child_tag = parse_xml_name(content, pos);
            bool child_self_closing = false;
            const auto child_attrs = parse_xml_attributes(content, pos, child_self_closing);
            if (child_tag != "param") {
                throw OmniFcToolDeserializeError("only <param> is allowed inside <function>, got <" + child_tag + ">");
            }
            const auto it_pname = child_attrs.find("name");
            if (it_pname == child_attrs.end()) {
                throw OmniFcToolDeserializeError("<param> is missing the name attribute");
            }

            ParsedXmlParam param;
            param.name = it_pname->second;
            if (!child_self_closing) {
                std::string body;
                bool had_any_content = false;
                while (true) {
                    if (pos >= content.size()) {
                        throw OmniFcToolDeserializeError("tool call is not valid XML: missing </param>");
                    }
                    if (content.substr(pos, 9) == "<![CDATA[") {
                        const size_t cdata_end = content.find("]]>", pos + 9);
                        if (cdata_end == std::string_view::npos) {
                            throw OmniFcToolDeserializeError("tool call is not valid XML: unterminated CDATA section");
                        }
                        body.append(content.data() + pos + 9, cdata_end - (pos + 9));
                        had_any_content = true;
                        pos = cdata_end + 3;
                        continue;
                    }
                    if (content.substr(pos, 4) == "<!--") {
                        const size_t end_c = content.find("-->", pos + 4);
                        if (end_c == std::string_view::npos) {
                            throw OmniFcToolDeserializeError("tool call is not valid XML: unterminated comment");
                        }
                        pos = end_c + 3;
                        continue;
                    }
                    if (content.substr(pos, 2) == "</") {
                        pos += 2;
                        const std::string close_param = parse_xml_name(content, pos);
                        while (pos < content.size() && is_xml_space(content[pos])) {
                            ++pos;
                        }
                        if (close_param != "param" || pos >= content.size() || content[pos] != '>') {
                            throw OmniFcToolDeserializeError("tool call is not valid XML: mismatched </" + close_param + ">");
                        }
                        ++pos;
                        break;
                    }
                    if (content[pos] == '<') {
                        throw OmniFcToolDeserializeError("tool call is not valid XML: unexpected nested tag inside <param>");
                    }
                    const size_t next_lt = content.find('<', pos);
                    if (next_lt == std::string_view::npos) {
                        throw OmniFcToolDeserializeError("tool call is not valid XML: missing </param>");
                    }
                    const std::string_view chunk = content.substr(pos, next_lt - pos);
                    if (chunk.find("]]>") != std::string_view::npos) {
                        throw OmniFcToolDeserializeError("tool call is not valid XML: ']]>' is not allowed in element text");
                    }
                    body += xml_unescape_entities(chunk, false);
                    had_any_content = true;
                    pos = next_lt;
                }
                if (had_any_content) {
                    param.text = std::move(body);
                }
            }
            fn.params.push_back(std::move(param));
        }
    }

    skip_xml_ws_and_comments(content, pos);
    if (pos != content.size()) {
        throw OmniFcToolDeserializeError("tool call is not valid XML: trailing data after </function>");
    }
    return fn;
}

// ---- JSON Schema validation & schema-guided casting ----

std::string decode_json_pointer_part(std::string part) {
    size_t pos = 0;
    while ((pos = part.find("~1", pos)) != std::string::npos) {
        part.replace(pos, 2, "/");
        pos += 1;
    }
    pos = 0;
    while ((pos = part.find("~0", pos)) != std::string::npos) {
        part.replace(pos, 2, "~");
        pos += 1;
    }
    return part;
}

const ordered_json & resolve_local_schema_ref(
    const ordered_json & root_schema,
    const ordered_json & ref_val,
    const std::string & path,
    bool for_deserialize) {
    auto fail = [&](const std::string & msg) -> void {
        if (for_deserialize) {
            throw OmniFcToolDeserializeError(msg);
        }
        throw OmniFcToolValidationError(msg);
    };
    const std::string loc = path.empty() ? "/" : path;
    if (!ref_val.is_string()) {
        fail("$ref at '" + loc + "' must be a string");
    }
    const std::string ref = ref_val.get<std::string>();
    if (ref.rfind("#/", 0) != 0) {
        fail("$ref at '" + loc + "' only supports local JSON Pointer '#/...', got '" + ref + "'");
    }
    const ordered_json * node = &root_schema;
    size_t cur = 2;
    while (cur <= ref.size()) {
        const size_t slash = ref.find('/', cur);
        const std::string raw_part = (slash == std::string::npos)
            ? ref.substr(cur)
            : ref.substr(cur, slash - cur);
        const std::string part = decode_json_pointer_part(raw_part);
        if (!node->is_object() || !node->contains(part)) {
            fail("cannot resolve $ref '" + ref + "' at '" + loc + "'");
        }
        node = &((*node)[part]);
        if (slash == std::string::npos) {
            break;
        }
        cur = slash + 1;
    }
    if (!node->is_object()) {
        fail("$ref '" + ref + "' at '" + loc + "' does not point to a schema object");
    }
    return *node;
}

bool is_valid_json_schema_type_name(const std::string & t) {
    return t == "object" || t == "array" || t == "string" ||
           t == "integer" || t == "number" || t == "boolean" || t == "null";
}

std::vector<std::string> extract_schema_types(
    const ordered_json & type_field,
    const std::string & path,
    bool for_deserialize) {
    auto fail = [&](const std::string & msg) {
        if (for_deserialize) throw OmniFcToolDeserializeError(msg);
        throw OmniFcToolValidationError(msg);
    };
    std::vector<std::string> types;
    if (type_field.is_string()) {
        const std::string t = type_field.get<std::string>();
        if (!is_valid_json_schema_type_name(t)) {
            fail("invalid JSON Schema type '" + t + "' at '" + (path.empty() ? "/" : path) + "'");
        }
        types.push_back(t);
    } else if (type_field.is_array() && !type_field.empty()) {
        for (const auto & item : type_field) {
            if (!item.is_string()) {
                fail("type list element must be string at '" + (path.empty() ? "/" : path) + "'");
            }
            const std::string t = item.get<std::string>();
            if (!is_valid_json_schema_type_name(t)) {
                fail("invalid JSON Schema type '" + t + "' at '" + (path.empty() ? "/" : path) + "'");
            }
            types.push_back(t);
        }
    } else {
        fail("invalid 'type' field at '" + (path.empty() ? "/" : path) + "'");
    }
    return types;
}

void walk_check_schema_completeness(
    const ordered_json & node,
    const ordered_json & root_schema,
    const std::string & tool_name,
    const std::string & path,
    std::vector<std::string> & seen_refs) {
    const std::string loc = path.empty() ? "/" : path;
    if (!node.is_object()) {
        throw OmniFcToolValidationError(
            "schema node '" + loc + "' of tool '" + tool_name + "' is not an object");
    }
    if (node.contains("$ref")) {
        const auto & ref_val = node["$ref"];
        if (ref_val.is_string()) {
            const std::string ref_s = ref_val.get<std::string>();
            if (std::find(seen_refs.begin(), seen_refs.end(), ref_s) != seen_refs.end()) {
                throw OmniFcToolValidationError(
                    "schema node '" + loc + "' of tool '" + tool_name + "' has circular $ref: " + ref_s);
            }
            const ordered_json & resolved = resolve_local_schema_ref(root_schema, ref_val, path, false);
            seen_refs.push_back(ref_s);
            walk_check_schema_completeness(resolved, root_schema, tool_name, path, seen_refs);
            seen_refs.pop_back();
            return;
        }
        (void) resolve_local_schema_ref(root_schema, ref_val, path, false);
        return;
    }

    const bool has_type = node.contains("type");
    const bool has_combinator = node.contains("anyOf") || node.contains("oneOf");
    if (!has_type && !has_combinator) {
        throw OmniFcToolValidationError(
            "schema node '" + loc + "' of tool '" + tool_name +
            "' is missing a 'type' hint (and anyOf/oneOf)");
    }

    for (const char * comb_key : {"anyOf", "oneOf"}) {
        if (node.contains(comb_key)) {
            const auto & subs = node[comb_key];
            if (!subs.is_array() || subs.empty()) {
                throw OmniFcToolValidationError(
                    "'" + path + "/" + comb_key + "' of tool '" + tool_name + "' must be a non-empty array");
            }
            for (size_t i = 0; i < subs.size(); ++i) {
                walk_check_schema_completeness(
                    subs[i], root_schema, tool_name,
                    path + "/" + comb_key + "/" + std::to_string(i), seen_refs);
            }
        }
    }

    if (node.contains("required")) {
        const auto & req = node["required"];
        if (!req.is_array()) {
            throw OmniFcToolValidationError("'required' of tool '" + tool_name + "' must be an array");
        }
        for (const auto & r : req) {
            if (!r.is_string()) {
                throw OmniFcToolValidationError("'required' elements of tool '" + tool_name + "' must be strings");
            }
        }
    }

    if (has_type) {
        const auto types = extract_schema_types(node["type"], path, false);
        if (std::find(types.begin(), types.end(), "object") != types.end() && node.contains("properties")) {
            const auto & props = node["properties"];
            if (!props.is_object()) {
                throw OmniFcToolValidationError(
                    "'" + path + "/properties' of tool '" + tool_name + "' must be an object");
            }
            for (auto it = props.begin(); it != props.end(); ++it) {
                walk_check_schema_completeness(
                    it.value(), root_schema, tool_name, path + "/properties/" + it.key(), seen_refs);
            }
        }
        if (std::find(types.begin(), types.end(), "array") != types.end() && node.contains("items")) {
            const auto & items = node["items"];
            if (items.is_array()) {
                for (size_t i = 0; i < items.size(); ++i) {
                    walk_check_schema_completeness(
                        items[i], root_schema, tool_name, path + "/items/" + std::to_string(i), seen_refs);
                }
            } else {
                walk_check_schema_completeness(
                    items, root_schema, tool_name, path + "/items", seen_refs);
            }
        }
    }
}

bool value_matches_single_type(const ordered_json & val, const std::string & t) {
    if (t == "null") return val.is_null();
    if (t == "boolean") return val.is_boolean();
    if (t == "string") return val.is_string();
    if (t == "integer") {
        return val.is_number_integer() || val.is_number_unsigned();
    }
    if (t == "number") {
        return val.is_number();
    }
    if (t == "array") return val.is_array();
    if (t == "object") return val.is_object();
    return false;
}

void validate_value_against_schema(
    const ordered_json & val,
    const ordered_json & schema,
    const ordered_json & root_schema,
    const std::string & tool_name,
    const std::string & path,
    std::vector<std::string> & seen_refs) {
    if (!schema.is_object() || schema.empty()) {
        return;
    }
    if (schema.contains("$ref")) {
        const auto & ref_val = schema["$ref"];
        const std::string ref_s = ref_val.is_string() ? ref_val.get<std::string>() : "";
        if (!ref_s.empty() && std::find(seen_refs.begin(), seen_refs.end(), ref_s) != seen_refs.end()) {
            throw OmniFcToolValidationError("circular $ref while validating arguments of tool '" + tool_name + "'");
        }
        const ordered_json & resolved = resolve_local_schema_ref(root_schema, ref_val, path, false);
        if (!ref_s.empty()) seen_refs.push_back(ref_s);
        validate_value_against_schema(val, resolved, root_schema, tool_name, path, seen_refs);
        if (!ref_s.empty()) seen_refs.pop_back();
        return;
    }

    if (schema.contains("anyOf")) {
        bool matched = false;
        for (const auto & sub : schema["anyOf"]) {
            try {
                validate_value_against_schema(val, sub, root_schema, tool_name, path, seen_refs);
                matched = true;
                break;
            } catch (const OmniFcError &) {
            }
        }
        if (!matched) {
            throw OmniFcToolValidationError(
                "arguments of tool '" + tool_name + "' failed anyOf at '" + (path.empty() ? "/" : path) + "'");
        }
    }

    if (schema.contains("oneOf")) {
        int match_count = 0;
        for (const auto & sub : schema["oneOf"]) {
            try {
                validate_value_against_schema(val, sub, root_schema, tool_name, path, seen_refs);
                ++match_count;
            } catch (const OmniFcError &) {
            }
        }
        if (match_count != 1) {
            throw OmniFcToolValidationError(
                "arguments of tool '" + tool_name + "' failed oneOf at '" + (path.empty() ? "/" : path) + "'");
        }
    }

    if (schema.contains("type")) {
        const auto types = extract_schema_types(schema["type"], path, false);
        bool ok_type = false;
        for (const auto & t : types) {
            if (value_matches_single_type(val, t)) {
                ok_type = true;
                break;
            }
        }
        if (!ok_type) {
            throw OmniFcToolValidationError(
                "arguments of tool '" + tool_name + "' have wrong type at '" + (path.empty() ? "/" : path) + "'");
        }
    }

    if (schema.contains("enum") && schema["enum"].is_array()) {
        bool found = false;
        for (const auto & e : schema["enum"]) {
            if (val == e) {
                found = true;
                break;
            }
        }
        if (!found) {
            throw OmniFcToolValidationError(
                "arguments of tool '" + tool_name + "' violated enum constraint at '" + (path.empty() ? "/" : path) + "'");
        }
    }

    if (schema.contains("const") && val != schema["const"]) {
        throw OmniFcToolValidationError(
            "arguments of tool '" + tool_name + "' violated const constraint at '" + (path.empty() ? "/" : path) + "'");
    }

    if (val.is_number()) {
        const double dv = val.get<double>();
        if (schema.contains("minimum") && schema["minimum"].is_number() && dv < schema["minimum"].get<double>()) {
            throw OmniFcToolValidationError("arguments of tool '" + tool_name + "' below minimum");
        }
        if (schema.contains("maximum") && schema["maximum"].is_number() && dv > schema["maximum"].get<double>()) {
            throw OmniFcToolValidationError("arguments of tool '" + tool_name + "' above maximum");
        }
        if (schema.contains("exclusiveMinimum") && schema["exclusiveMinimum"].is_number() &&
            !(dv > schema["exclusiveMinimum"].get<double>())) {
            throw OmniFcToolValidationError("arguments of tool '" + tool_name + "' violated exclusiveMinimum");
        }
        if (schema.contains("exclusiveMaximum") && schema["exclusiveMaximum"].is_number() &&
            !(dv < schema["exclusiveMaximum"].get<double>())) {
            throw OmniFcToolValidationError("arguments of tool '" + tool_name + "' violated exclusiveMaximum");
        }
    }

    if (val.is_object()) {
        if (schema.contains("required") && schema["required"].is_array()) {
            for (const auto & req : schema["required"]) {
                if (req.is_string() && !val.contains(req.get<std::string>())) {
                    throw OmniFcToolValidationError(
                        "arguments of tool '" + tool_name + "' missing required property '" +
                        req.get<std::string>() + "'");
                }
            }
        }
        const ordered_json empty_obj = ordered_json::object();
        const ordered_json & props = (schema.contains("properties") && schema["properties"].is_object())
            ? schema["properties"]
            : empty_obj;
        const bool disallow_additional =
            schema.contains("additionalProperties") &&
            schema["additionalProperties"].is_boolean() &&
            !schema["additionalProperties"].get<bool>();
        const ordered_json * add_schema =
            (schema.contains("additionalProperties") && schema["additionalProperties"].is_object())
                ? &schema["additionalProperties"]
                : nullptr;

        for (auto it = val.begin(); it != val.end(); ++it) {
            if (props.contains(it.key())) {
                validate_value_against_schema(
                    it.value(), props[it.key()], root_schema, tool_name,
                    path + "/" + it.key(), seen_refs);
            } else if (disallow_additional) {
                throw OmniFcToolValidationError(
                    "arguments of tool '" + tool_name + "' contain unexpected property '" + it.key() + "'");
            } else if (add_schema != nullptr) {
                validate_value_against_schema(
                    it.value(), *add_schema, root_schema, tool_name,
                    path + "/" + it.key(), seen_refs);
            }
        }
    }

    if (val.is_array()) {
        if (schema.contains("minItems") && schema["minItems"].is_number_integer() &&
            static_cast<int64_t>(val.size()) < schema["minItems"].get<int64_t>()) {
            throw OmniFcToolValidationError("arguments of tool '" + tool_name + "' below minItems");
        }
        if (schema.contains("maxItems") && schema["maxItems"].is_number_integer() &&
            static_cast<int64_t>(val.size()) > schema["maxItems"].get<int64_t>()) {
            throw OmniFcToolValidationError("arguments of tool '" + tool_name + "' above maxItems");
        }
        if (schema.contains("items")) {
            const auto & items = schema["items"];
            if (items.is_object()) {
                for (size_t i = 0; i < val.size(); ++i) {
                    validate_value_against_schema(
                        val[i], items, root_schema, tool_name,
                        path + "/" + std::to_string(i), seen_refs);
                }
            } else if (items.is_array()) {
                for (size_t i = 0; i < val.size() && i < items.size(); ++i) {
                    validate_value_against_schema(
                        val[i], items[i], root_schema, tool_name,
                        path + "/" + std::to_string(i), seen_refs);
                }
            }
        }
    }
}

bool parse_strict_integer(std::string_view text, int64_t & out_val) {
    size_t b = 0;
    size_t e = text.size();
    while (b < e && std::isspace(static_cast<unsigned char>(text[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(text[e - 1]))) --e;
    if (b >= e) return false;

    const std::string trimmed(text.substr(b, e - b));
    size_t idx = 0;
    if (trimmed[0] == '+' || trimmed[0] == '-') {
        idx = 1;
    }
    if (idx >= trimmed.size()) return false;
    for (size_t i = idx; i < trimmed.size(); ++i) {
        if (trimmed[i] < '0' || trimmed[i] > '9') {
            return false;
        }
    }
    try {
        size_t consumed = 0;
        const long long v = std::stoll(trimmed, &consumed, 10);
        if (consumed != trimmed.size()) return false;
        out_val = static_cast<int64_t>(v);
        return true;
    } catch (...) {
        return false;
    }
}

ordered_json cast_single_type_by_schema(
    const std::string & text,
    const std::string & t,
    const std::string & path) {
    if (t == "null") {
        if (text == "null") {
            return nullptr;
        }
        throw OmniFcToolDeserializeError("'" + path + "' expected null");
    }
    if (t == "string") {
        return text;
    }
    if (t == "boolean") {
        if (text == "true") return true;
        if (text == "false") return false;
        throw OmniFcToolDeserializeError("'" + path + "' expected boolean ('true'/'false')");
    }
    if (t == "integer") {
        int64_t iv = 0;
        if (!parse_strict_integer(text, iv)) {
            throw OmniFcToolDeserializeError("'" + path + "' expected integer, got '" + text + "'");
        }
        return iv;
    }
    if (t == "number") {
        ordered_json parsed;
        try {
            parsed = ordered_json::parse(text);
        } catch (const std::exception & e) {
            throw OmniFcToolDeserializeError("'" + path + "' expected number: " + e.what());
        }
        if (!parsed.is_number() || (parsed.is_number_float() && !std::isfinite(parsed.get<double>()))) {
            throw OmniFcToolDeserializeError("'" + path + "' expected finite number");
        }
        return parsed;
    }
    if (t == "array") {
        ordered_json parsed;
        try {
            parsed = ordered_json::parse(text);
        } catch (const std::exception & e) {
            throw OmniFcToolDeserializeError("'" + path + "' expected JSON array: " + e.what());
        }
        if (!parsed.is_array()) {
            throw OmniFcToolDeserializeError("'" + path + "' expected array");
        }
        return parsed;
    }
    if (t == "object") {
        ordered_json parsed;
        try {
            parsed = ordered_json::parse(text);
        } catch (const std::exception & e) {
            throw OmniFcToolDeserializeError("'" + path + "' expected JSON object: " + e.what());
        }
        if (!parsed.is_object()) {
            throw OmniFcToolDeserializeError("'" + path + "' expected object");
        }
        return parsed;
    }
    throw OmniFcToolDeserializeError("invalid JSON Schema type '" + t + "' at '" + path + "'");
}

ordered_json cast_by_schema(
    const std::optional<std::string> & text,
    const ordered_json & schema,
    const ordered_json & root_schema,
    const std::string & path,
    std::vector<std::string> & seen_refs) {
    const std::string loc = path.empty() ? "/" : path;
    if (!schema.is_object()) {
        throw OmniFcToolDeserializeError("invalid schema node at '" + loc + "'");
    }

    if (schema.contains("$ref")) {
        const auto & ref_val = schema["$ref"];
        const std::string ref_s = ref_val.is_string() ? ref_val.get<std::string>() : "";
        if (!ref_s.empty() && std::find(seen_refs.begin(), seen_refs.end(), ref_s) != seen_refs.end()) {
            throw OmniFcToolDeserializeError("circular $ref at '" + loc + "': " + ref_s);
        }
        const ordered_json & resolved = resolve_local_schema_ref(root_schema, ref_val, path, true);
        if (!ref_s.empty()) seen_refs.push_back(ref_s);
        ordered_json res = cast_by_schema(text, resolved, root_schema, path, seen_refs);
        if (!ref_s.empty()) seen_refs.pop_back();
        return res;
    }

    if (schema.contains("anyOf") || schema.contains("oneOf")) {
        const ordered_json & subs = schema.contains("anyOf") ? schema["anyOf"] : schema["oneOf"];
        std::string last_err;
        if (subs.is_array()) {
            for (size_t i = 0; i < subs.size(); ++i) {
                try {
                    return cast_by_schema(
                        text, subs[i], root_schema,
                        path + "/anyOf/" + std::to_string(i), seen_refs);
                } catch (const std::exception & e) {
                    last_err = e.what();
                }
            }
        }
        throw OmniFcToolDeserializeError(
            "all anyOf/oneOf branches failed to cast at '" + loc + "': " + last_err);
    }

    if (!schema.contains("type")) {
        throw OmniFcToolDeserializeError("missing 'type' at '" + loc + "', cannot cast");
    }
    const auto types = extract_schema_types(schema["type"], path, true);

    if (!text.has_value()) {
        if (std::find(types.begin(), types.end(), "null") != types.end()) {
            return nullptr;
        }
        if (std::find(types.begin(), types.end(), "string") != types.end()) {
            return std::string("");
        }
        throw OmniFcToolDeserializeError(
            "value at '" + loc + "' is an empty element, but schema allows neither null nor string");
    }

    if (*text == "null" && std::find(types.begin(), types.end(), "null") != types.end()) {
        return nullptr;
    }

    std::string last_err;
    for (const auto & t : types) {
        try {
            return cast_single_type_by_schema(*text, t, loc);
        } catch (const std::exception & e) {
            last_err = e.what();
        }
    }
    throw OmniFcToolDeserializeError(
        "value '" + *text + "' at '" + loc + "' cannot be cast to allowed schema types: " + last_err);
}

ordered_json parse_tool_parameters_schema(const OmniFcToolDefinition & tool, bool validate_schema) {
    ordered_json params = ordered_json::object();
    if (!tool.parameters_json.empty()) {
        try {
            params = ordered_json::parse(tool.parameters_json);
        } catch (const std::exception & e) {
            throw OmniFcToolValidationError(
                "parameters of tool '" + tool.name + "' is not valid JSON: " + e.what());
        }
    }
    if (!params.is_object()) {
        throw OmniFcToolValidationError(
            "parameters of tool '" + tool.name + "' must be a JSON object");
    }
    ensure_json_no_nan(params, "parameters of tool '" + tool.name + "'");
    if (validate_schema && !params.empty()) {
        std::vector<std::string> seen_refs;
        walk_check_schema_completeness(params, params, tool.name, "", seen_refs);
    }
    return params;
}

std::optional<std::string> sniff_tool_call_name(std::string_view wire) {
    // Try XML `<function ... name="..." ...>` or `<function ... name='...' ...>` first
    size_t lt = wire.find("<function");
    if (lt != std::string_view::npos) {
        size_t gt = wire.find('>', lt);
        if (gt != std::string_view::npos) {
            std::string_view head = wire.substr(lt, gt - lt + 1);
            size_t pos = std::strlen("<function");
            try {
                bool self_close = false;
                auto attrs = parse_xml_attributes(head, pos, self_close);
                auto it = attrs.find("name");
                if (it != attrs.end()) {
                    return it->second;
                }
            } catch (...) {
            }
        }
    }
    // Try JSON `"name" : "..."`
    try {
        ordered_json j = ordered_json::parse(wire);
        if (j.is_object() && j.contains("name") && j["name"].is_string()) {
            return j["name"].get<std::string>();
        }
    } catch (...) {
    }
    // Lightweight fallback scan for `"name"\s*:\s*"([^"]+)"` or `name="([^"]+)"`
    const size_t npos_xml = wire.find("name=\"");
    if (npos_xml != std::string_view::npos) {
        const size_t s = npos_xml + 6;
        const size_t e = wire.find('"', s);
        if (e != std::string_view::npos) {
            return std::string(wire.substr(s, e - s));
        }
    }
    const size_t npos_json = wire.find("\"name\"");
    if (npos_json != std::string_view::npos) {
        size_t p = npos_json + 6;
        while (p < wire.size() && is_xml_space(wire[p])) ++p;
        if (p < wire.size() && wire[p] == ':') {
            ++p;
            while (p < wire.size() && is_xml_space(wire[p])) ++p;
            if (p < wire.size() && wire[p] == '"') {
                ++p;
                const size_t e = wire.find('"', p);
                if (e != std::string_view::npos) {
                    return std::string(wire.substr(p, e - p));
                }
            }
        }
    }
    return std::nullopt;
}

} // namespace

// ============================================================================
// Tool Format & Special Token Helpers
// ============================================================================

ToolFormat parse_tool_format(std::string_view name) {
    if (name == "minicpm4_xml") {
        return ToolFormat::MINICPM4_XML;
    }
    if (name == "openai_json") {
        return ToolFormat::OPENAI_JSON;
    }
    throw std::invalid_argument(
        "unregistered tool serializer '" + std::string(name) +
        "'; available: minicpm4_xml, openai_json");
}

const char * tool_format_name(ToolFormat fmt) {
    switch (fmt) {
        case ToolFormat::MINICPM4_XML: return "minicpm4_xml";
        case ToolFormat::OPENAI_JSON:  return "openai_json";
    }
    return "minicpm4_xml";
}

const char * special_token_key_name(SpecialTokenKey key) {
    return spec_for(key).key_name;
}

const char * special_token_display_name(SpecialTokenKey key) {
    return spec_for(key).canonical_display;
}

std::vector<const char *> special_token_candidates(SpecialTokenKey key) {
    const auto & spec = spec_for(key);
    std::vector<const char *> out;
    for (const char * c : spec.candidates) {
        if (c != nullptr) {
            out.push_back(c);
        }
    }
    return out;
}

// ============================================================================
// OmniFcTokenTable
// ============================================================================

OmniFcTokenTable::OmniFcTokenTable()
    : key_to_id_(static_cast<size_t>(SpecialTokenKey::COUNT), -1),
      key_to_display_(static_cast<size_t>(SpecialTokenKey::COUNT)) {
    for (int i = 0; i < static_cast<int>(SpecialTokenKey::COUNT); ++i) {
        key_to_display_[static_cast<size_t>(i)] = kSpecialTokenSpecs[i].canonical_display;
    }
}

void OmniFcTokenTable::set_token(SpecialTokenKey key, int32_t token_id, std::string display) {
    const size_t idx = static_cast<size_t>(spec_for(key).key);
    const int32_t prev = key_to_id_[idx];
    if (prev >= 0) {
        id_to_key_.erase(prev);
        id_to_display_.erase(prev);
    }
    key_to_id_[idx] = token_id;
    std::string disp = display.empty() ? std::string(spec_for(key).canonical_display) : std::move(display);
    key_to_display_[idx] = disp;
    if (token_id >= 0) {
        id_to_key_[token_id] = key;
        id_to_display_[token_id] = disp;
        if (std::find(control_literals_.begin(), control_literals_.end(), disp) == control_literals_.end()) {
            control_literals_.push_back(disp);
        }
        for (const char * cand : spec_for(key).candidates) {
            if (cand != nullptr) {
                std::string cs(cand);
                if (std::find(control_literals_.begin(), control_literals_.end(), cs) == control_literals_.end()) {
                    control_literals_.push_back(std::move(cs));
                }
            }
        }
    }
}

void OmniFcTokenTable::add_extra_control_token(int32_t token_id, std::string literal) {
    if (token_id >= 0) {
        extra_control_ids_.insert(token_id);
        if (!literal.empty()) {
            if (id_to_display_.find(token_id) == id_to_display_.end()) {
                id_to_display_[token_id] = literal;
            }
            if (std::find(control_literals_.begin(), control_literals_.end(), literal) == control_literals_.end()) {
                control_literals_.push_back(std::move(literal));
            }
        }
    }
}

OmniFcTokenTable OmniFcTokenTable::from_lookup(
    const std::function<int32_t(const std::string &)> & lookup_fn,
    bool strict) {
    OmniFcTokenTable table;
    if (!lookup_fn) {
        if (strict) {
            throw OmniFcError("OmniFcTokenTable::from_lookup called with empty lookup_fn");
        }
        return table;
    }

    for (int i = 0; i < static_cast<int>(SpecialTokenKey::COUNT); ++i) {
        const auto & spec = kSpecialTokenSpecs[i];
        int32_t found_id = -1;
        for (const char * cand : spec.candidates) {
            if (cand == nullptr) continue;
            const int32_t tid = lookup_fn(std::string(cand));
            if (tid >= 0) {
                found_id = tid;
                break;
            }
        }
        if (found_id >= 0) {
            table.set_token(spec.key, found_id, spec.canonical_display);
        }
    }

    const int32_t endoftext_id = lookup_fn("<|endoftext|>");
    if (endoftext_id >= 0) {
        table.add_extra_control_token(endoftext_id, "<|endoftext|>");
    }

    if (strict && !table.has_fc_duplex_tokens()) {
        const auto missing = table.missing_fc_duplex_keys();
        std::string msg = "tokenizer is missing required duplex FC special tokens: ";
        for (size_t i = 0; i < missing.size(); ++i) {
            if (i > 0) msg += ", ";
            msg += special_token_key_name(missing[i]);
        }
        throw OmniFcError(msg);
    }
    return table;
}

OmniFcTokenTable OmniFcTokenTable::from_vocab(const struct llama_vocab * vocab, bool strict) {
#if !defined(OMNI_FC_NO_LLAMA)
    if (vocab == nullptr) {
        if (strict) {
            throw OmniFcError("OmniFcTokenTable::from_vocab called with null llama_vocab");
        }
        return OmniFcTokenTable();
    }

    // Build a single O(V) piece->id fallback map for special tokens that llama_tokenize may split.
    std::unordered_map<std::string, int32_t> piece_map;
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    for (int32_t tid = 0; tid < n_vocab; ++tid) {
        char buf[128];
        const int len = llama_token_to_piece(vocab, tid, buf, sizeof(buf), 0, true);
        if (len > 0 && len < static_cast<int>(sizeof(buf))) {
            std::string piece(buf, static_cast<size_t>(len));
            piece_map.emplace(std::move(piece), tid);
        }
    }

    auto lookup = [&](const std::string & s) -> int32_t {
        llama_token toks[4];
        const int n = llama_tokenize(
            vocab, s.c_str(), static_cast<int32_t>(s.size()), toks, 4, false, true);
        if (n == 1 && toks[0] >= 0) {
            return static_cast<int32_t>(toks[0]);
        }
        const auto it = piece_map.find(s);
        if (it != piece_map.end()) {
            return it->second;
        }
        return -1;
    };

    OmniFcTokenTable table = OmniFcTokenTable::from_lookup(lookup, strict);
    for (int32_t tid = 0; tid < n_vocab; ++tid) {
        if (llama_vocab_is_control(vocab, tid) && !table.is_special(tid)) {
            table.add_extra_control_token(tid);
        }
    }
    return table;
#else
    (void) vocab;
    if (strict) {
        throw OmniFcError("OmniFcTokenTable::from_vocab unavailable when built with OMNI_FC_NO_LLAMA");
    }
    return OmniFcTokenTable();
#endif
}

OmniFcTokenTable OmniFcTokenTable::make_o55_default() {
    OmniFcTokenTable table;
    for (const auto & spec : kSpecialTokenSpecs) {
        table.set_token(spec.key, spec.default_o55_id, spec.canonical_display);
    }
    table.add_extra_control_token(248046, "<|endoftext|>");
    return table;
}

int32_t OmniFcTokenTable::id(SpecialTokenKey key) const {
    return key_to_id_[static_cast<size_t>(spec_for(key).key)];
}

int32_t OmniFcTokenTable::require_id(SpecialTokenKey key) const {
    const int32_t tid = id(key);
    if (tid < 0) {
        throw OmniFcError(
            std::string("special token registry is missing required token: ") +
            special_token_key_name(key));
    }
    return tid;
}

bool OmniFcTokenTable::is_special(int32_t token_id) const {
    return id_to_key_.find(token_id) != id_to_key_.end();
}

bool OmniFcTokenTable::is_control(int32_t token_id) const {
    return is_special(token_id) || extra_control_ids_.find(token_id) != extra_control_ids_.end();
}

bool OmniFcTokenTable::is_ordinary(int32_t token_id, int32_t vocab_size) const {
    if (token_id < 0) {
        return false;
    }
    if (vocab_size > 0 && token_id >= vocab_size) {
        return false;
    }
    return !is_control(token_id);
}

std::optional<SpecialTokenKey> OmniFcTokenTable::key_of(int32_t token_id) const {
    const auto it = id_to_key_.find(token_id);
    if (it == id_to_key_.end()) {
        return std::nullopt;
    }
    return it->second;
}

std::string OmniFcTokenTable::display_of(int32_t token_id) const {
    const auto it = id_to_display_.find(token_id);
    if (it != id_to_display_.end()) {
        return it->second;
    }
    return "<id:" + std::to_string(token_id) + ">";
}

std::vector<SpecialTokenKey> OmniFcTokenTable::missing_fc_duplex_keys() const {
    std::vector<SpecialTokenKey> missing;
    for (SpecialTokenKey k : kRequiredFcDuplexKeys) {
        if (id(k) < 0) {
            missing.push_back(k);
        }
    }
    return missing;
}

bool OmniFcTokenTable::has_fc_duplex_tokens() const {
    return missing_fc_duplex_keys().empty();
}

std::vector<int32_t> OmniFcTokenTable::encode_ordinary_checked(
    const std::string & text,
    const OmniFcEncodeFn & raw_encode) const {
    if (text.empty()) {
        return {};
    }
    for (const auto & lit : control_literals_) {
        if (!lit.empty() && text.find(lit) != std::string::npos) {
            throw OmniFcPayloadSpecialTokenError(
                "payload ordinary encode hit a registered special token literal: " + lit);
        }
    }
    if (!raw_encode) {
        throw OmniFcError("encode_ordinary_checked requires a non-empty raw_encode callback");
    }
    std::vector<int32_t> ids = raw_encode(text);
    for (int32_t tid : ids) {
        if (is_control(tid)) {
            throw OmniFcPayloadSpecialTokenError(
                "payload ordinary encode emitted a registered control token id: " + display_of(tid));
        }
    }
    return ids;
}

std::string OmniFcTokenTable::render_token_stream(
    const std::vector<int32_t> & token_ids,
    const OmniFcDecodeFn & decode_ordinary) const {
    std::string out;
    std::vector<int32_t> ordinary_run;

    auto flush_run = [&]() {
        if (ordinary_run.empty()) {
            return;
        }
        if (decode_ordinary) {
            out += decode_ordinary(ordinary_run);
        } else {
            for (int32_t tid : ordinary_run) {
                out += "<id:" + std::to_string(tid) + ">";
            }
        }
        ordinary_run.clear();
    };

    for (int32_t tid : token_ids) {
        if (is_special(tid)) {
            flush_run();
            out += display_of(tid);
        } else {
            ordinary_run.push_back(tid);
        }
    }
    flush_run();
    return out;
}

// ============================================================================
// (1) System Prompt & Tool Serialization (`minicpm4_xml` and `openai_json`)
// ============================================================================

OmniFcSystemSegment OmniFcSystemSegment::make_text(std::string text_in) {
    OmniFcSystemSegment seg;
    seg.kind = SystemSegmentKind::TEXT;
    seg.text = std::move(text_in);
    return seg;
}

OmniFcSystemSegment OmniFcSystemSegment::make_audio(std::string audio_ref_in) {
    OmniFcSystemSegment seg;
    seg.kind = SystemSegmentKind::AUDIO;
    seg.audio_ref = std::move(audio_ref_in);
    return seg;
}

std::vector<OmniFcToolDefinition> parse_and_validate_tools_json(
    const std::string & tools_json,
    bool validate_schema) {
    if (tools_json.empty()) {
        return {};
    }
    ordered_json raw;
    try {
        raw = ordered_json::parse(tools_json);
    } catch (const std::exception & e) {
        throw OmniFcToolValidationError(std::string("tool definitions JSON parse failed: ") + e.what());
    }
    if (!raw.is_array()) {
        throw OmniFcToolValidationError("tool definitions top-level must be a JSON array");
    }

    std::vector<OmniFcToolDefinition> out;
    out.reserve(raw.size());
    for (const auto & item : raw) {
        if (!item.is_object()) {
            throw OmniFcToolValidationError("tool definition element must be a JSON object");
        }
        for (auto it = item.begin(); it != item.end(); ++it) {
            if (it.key() != "type" && it.key() != "function") {
                throw OmniFcToolValidationError("unexpected field '" + it.key() + "' in OpenAIToolDefinition");
            }
        }
        if (item.contains("type")) {
            if (!item["type"].is_string() || item["type"].get<std::string>() != "function") {
                throw OmniFcToolValidationError("OpenAIToolDefinition.type must be 'function'");
            }
        }
        if (!item.contains("function") || !item["function"].is_object()) {
            throw OmniFcToolValidationError("OpenAIToolDefinition is missing 'function' object");
        }
        const auto & fn = item["function"];
        for (auto it = fn.begin(); it != fn.end(); ++it) {
            const std::string & k = it.key();
            if (k != "name" && k != "description" && k != "parameters" && k != "strict") {
                throw OmniFcToolValidationError("unexpected field '" + k + "' in OpenAIFunctionDefinition");
            }
        }
        if (!fn.contains("name") || !fn["name"].is_string() || fn["name"].get<std::string>().empty()) {
            throw OmniFcToolValidationError("OpenAIFunctionDefinition requires a non-empty string 'name'");
        }

        OmniFcToolDefinition def;
        def.name = fn["name"].get<std::string>();
        if (fn.contains("description") && !fn["description"].is_null()) {
            if (!fn["description"].is_string()) {
                throw OmniFcToolValidationError("OpenAIFunctionDefinition.description must be string or null");
            }
            def.description = fn["description"].get<std::string>();
        }
        if (fn.contains("strict") && !fn["strict"].is_null()) {
            if (!fn["strict"].is_boolean()) {
                throw OmniFcToolValidationError("OpenAIFunctionDefinition.strict must be boolean or null");
            }
            def.strict = fn["strict"].get<bool>();
        }
        if (fn.contains("parameters") && !fn["parameters"].is_null()) {
            if (!fn["parameters"].is_object()) {
                throw OmniFcToolValidationError("OpenAIFunctionDefinition.parameters must be an object");
            }
            def.parameters_json = dump_json_python_style(fn["parameters"]);
        } else {
            def.parameters_json = "{}";
        }

        (void) parse_tool_parameters_schema(def, validate_schema);
        out.push_back(std::move(def));
    }
    return out;
}

std::string serialize_tool_definitions(
    const std::vector<OmniFcToolDefinition> & tools,
    bool validate_schema) {
    ordered_json arr = ordered_json::array();
    for (const auto & tool : tools) {
        if (tool.name.empty()) {
            throw OmniFcToolValidationError("tool definition name must not be empty");
        }
        ordered_json params = parse_tool_parameters_schema(tool, validate_schema);
        ordered_json fn = ordered_json::object();
        fn["name"] = tool.name;
        if (tool.description.has_value()) {
            fn["description"] = *tool.description;
        }
        fn["parameters"] = std::move(params);
        if (tool.strict.has_value()) {
            fn["strict"] = *tool.strict;
        }
        ordered_json item = ordered_json::object();
        item["type"] = "function";
        item["function"] = std::move(fn);
        arr.push_back(std::move(item));
    }
    return dump_json_python_style(arr);
}

OmniFcToolSystemBlock render_tool_system_block(
    const std::vector<OmniFcToolDefinition> & tools,
    ToolFormat format,
    bool validate_schema) {
    const std::string defs_json = serialize_tool_definitions(tools, validate_schema);
    OmniFcToolSystemBlock block;
    block.preamble = "You are provided with function signatures within <tools></tools> XML tags:\n";
    block.definitions = "<tools>\n" + defs_json + "\n</tools>\n";
    if (format == ToolFormat::MINICPM4_XML) {
        block.guidelines =
            "\nTool usage guidelines:\n"
            "- You may call zero or more functions. If no function calls are needed, "
            "just answer normally and do not include any <function ... </function>.\n"
            "- When calling a function, return an XML object within <function ... </function> using:\n"
            "<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n"
            "- param-value may be multi-line. If it contains <, & or newline characters, "
            "wrap it in a CDATA block: "
            "<param name=\"param-name\"><![CDATA[...multi-line value...]]></param>";
    } else if (format == ToolFormat::OPENAI_JSON) {
        block.guidelines =
            "\nTool usage guidelines:\n"
            "- You may call zero or more functions. If no function calls are needed, "
            "just answer normally.\n"
            "- When calling a function, respond with a JSON object containing "
            "\"name\" and \"arguments\" fields.";
    } else {
        throw std::invalid_argument("unsupported ToolFormat");
    }
    return block;
}

std::string build_fc_system_prompt(
    const OmniFcSystemContent & system,
    ToolFormat format,
    bool validate_schema) {
    std::string out;
    out += special_token_display_name(SpecialTokenKey::IM_START);
    out += "system\n";
    for (const auto & seg : system.segments) {
        if (seg.kind == SystemSegmentKind::TEXT) {
            out += seg.text;
        } else {
            out += special_token_display_name(SpecialTokenKey::AUDIO_START);
            out += special_token_display_name(SpecialTokenKey::AUDIO_END);
        }
    }
    if (!system.tools.empty()) {
        const OmniFcToolSystemBlock block = render_tool_system_block(system.tools, format, validate_schema);
        out += block.preamble;
        out += block.definitions;
        out += block.guidelines;
    }
    out += special_token_display_name(SpecialTokenKey::IM_END);
    return out;
}

std::string build_fc_system_prompt(
    const std::string & prefix_text,
    bool has_ref_audio,
    const std::string & task_text,
    const std::vector<OmniFcToolDefinition> & tools,
    ToolFormat format,
    bool validate_schema) {
    OmniFcSystemContent content;
    if (!prefix_text.empty()) {
        content.segments.push_back(OmniFcSystemSegment::make_text(prefix_text));
    }
    if (has_ref_audio) {
        content.segments.push_back(OmniFcSystemSegment::make_audio());
    }
    if (!task_text.empty()) {
        content.segments.push_back(OmniFcSystemSegment::make_text(task_text));
    }
    content.tools = tools;
    return build_fc_system_prompt(content, format, validate_schema);
}

std::string build_fc_system_prompt_from_json(
    const std::string & prefix_text,
    const std::string & tools_json,
    ToolFormat format,
    bool has_ref_audio,
    const std::string & task_text,
    bool validate_schema) {
    const auto tools = parse_and_validate_tools_json(tools_json, validate_schema);
    return build_fc_system_prompt(prefix_text, has_ref_audio, task_text, tools, format, validate_schema);
}

OmniFcSystemPrefillPlan build_fc_system_prefill_plan(
    const OmniFcSystemContent & system,
    const OmniFcTokenTable & tokens,
    const OmniFcEncodeFn & encode_ordinary,
    ToolFormat format,
    bool validate_schema) {
    OmniFcSystemPrefillPlan plan;
    plan.rendered_prompt = build_fc_system_prompt(system, format, validate_schema);

    auto append_ids = [&](const std::vector<int32_t> & ids) {
        if (ids.empty()) {
            return;
        }
        plan.audit_token_ids.insert(plan.audit_token_ids.end(), ids.begin(), ids.end());
        if (!plan.parts.empty() && !plan.parts.back().is_audio) {
            auto & dst = plan.parts.back().token_ids;
            dst.insert(dst.end(), ids.begin(), ids.end());
            return;
        }
        OmniFcPrefillPart part;
        part.is_audio = false;
        part.token_ids = ids;
        plan.parts.push_back(std::move(part));
    };

    append_ids({tokens.require_id(SpecialTokenKey::IM_START)});
    append_ids(tokens.encode_ordinary_checked("system\n", encode_ordinary));

    for (const auto & seg : system.segments) {
        if (seg.kind == SystemSegmentKind::TEXT) {
            append_ids(tokens.encode_ordinary_checked(seg.text, encode_ordinary));
        } else {
            append_ids({tokens.require_id(SpecialTokenKey::AUDIO_START)});
            OmniFcPrefillPart audio_part;
            audio_part.is_audio = true;
            audio_part.audio_ref = seg.audio_ref;
            plan.parts.push_back(std::move(audio_part));
            append_ids({tokens.require_id(SpecialTokenKey::AUDIO_END)});
            plan.audio_segment_count += 1;
        }
    }

    if (!system.tools.empty()) {
        const OmniFcToolSystemBlock block = render_tool_system_block(system.tools, format, validate_schema);
        append_ids(tokens.encode_ordinary_checked(block.preamble, encode_ordinary));
        append_ids(tokens.encode_ordinary_checked(block.definitions, encode_ordinary));
        append_ids(tokens.encode_ordinary_checked(block.guidelines, encode_ordinary));
    }

    append_ids({tokens.require_id(SpecialTokenKey::IM_END)});
    return plan;
}

std::string serialize_tool_call(
    const OmniFcToolCall & call,
    ToolFormat format,
    const OmniFcToolDefinition * definition,
    bool validate) {
    if (call.name.empty()) {
        throw OmniFcToolValidationError("tool call function name must not be empty");
    }
    ordered_json args = ordered_json::object();
    if (!call.arguments_json.empty()) {
        try {
            args = ordered_json::parse(call.arguments_json);
        } catch (const std::exception & e) {
            throw OmniFcToolValidationError(
                "arguments of tool '" + call.name + "' is not valid JSON: " + e.what());
        }
    }
    if (!args.is_object()) {
        throw OmniFcToolValidationError("arguments of tool '" + call.name + "' must be a JSON object");
    }
    ensure_json_no_nan(args, "arguments of tool '" + call.name + "'");

    if (validate && definition != nullptr) {
        if (call.name != definition->name) {
            throw OmniFcToolValidationError(
                "tool call name '" + call.name + "' does not match definition '" + definition->name + "'");
        }
        const ordered_json schema = parse_tool_parameters_schema(*definition, true);
        if (!schema.empty()) {
            std::vector<std::string> seen_refs;
            validate_value_against_schema(args, schema, schema, call.name, "", seen_refs);
        }
    }

    if (format == ToolFormat::MINICPM4_XML) {
        if (has_xml_illegal_char(call.name)) {
            throw OmniFcToolValidationError("function name contains illegal XML control characters");
        }
        std::string out = "<function name=" + xml_quote_attr(call.name) + ">";
        for (auto it = args.begin(); it != args.end(); ++it) {
            const std::string & pname = it.key();
            if (has_xml_illegal_char(pname)) {
                throw OmniFcToolValidationError("param name contains illegal XML control characters");
            }
            const std::string val_text = it.value().is_string()
                ? it.value().get<std::string>()
                : dump_json_python_style(it.value());
            if (has_xml_illegal_char(val_text)) {
                throw OmniFcToolValidationError(
                    "value of param '" + pname + "' contains illegal XML control characters");
            }
            out += "<param name=" + xml_quote_attr(pname) + ">";
            out += encode_xml_param_body(val_text);
            out += "</param>";
        }
        out += "</function>";
        return out;
    }

    if (format == ToolFormat::OPENAI_JSON) {
        ordered_json obj = ordered_json::object();
        obj["name"] = call.name;
        obj["arguments"] = std::move(args);
        return obj.dump(-1, ' ', false);
    }

    throw std::invalid_argument("unsupported ToolFormat");
}

OmniFcToolCall deserialize_tool_call(
    const std::string & wire,
    const OmniFcToolDefinition & definition,
    ToolFormat format) {
    const ordered_json schema = parse_tool_parameters_schema(definition, false);

    if (format == ToolFormat::MINICPM4_XML) {
        const ParsedXmlFunction parsed = parse_minicpm4_xml_function(wire);
        if (parsed.name != definition.name) {
            throw OmniFcToolDeserializeError(
                "tool call name '" + parsed.name + "' does not match definition name '" + definition.name + "'");
        }
        const ordered_json empty_props = ordered_json::object();
        const ordered_json & props = (schema.contains("properties") && schema["properties"].is_object())
            ? schema["properties"]
            : empty_props;

        ordered_json arguments = ordered_json::object();
        for (const auto & p : parsed.params) {
            if (!props.contains(p.name)) {
                throw OmniFcToolDeserializeError(
                    "<param name='" + p.name + "'> is not among the properties of definition '" + parsed.name + "'");
            }
            std::vector<std::string> seen_refs;
            arguments[p.name] = cast_by_schema(
                p.text, props[p.name], schema, "/properties/" + p.name, seen_refs);
        }

        if (!schema.empty()) {
            std::vector<std::string> seen_refs;
            validate_value_against_schema(arguments, schema, schema, parsed.name, "", seen_refs);
        }

        OmniFcToolCall call;
        call.name = parsed.name;
        call.arguments_json = dump_json_python_style(arguments);
        return call;
    }

    if (format == ToolFormat::OPENAI_JSON) {
        ordered_json raw;
        try {
            raw = ordered_json::parse(wire);
        } catch (const std::exception & e) {
            throw OmniFcToolDeserializeError(std::string("tool call is not valid JSON: ") + e.what());
        }
        if (!raw.is_object()) {
            throw OmniFcToolDeserializeError("tool call top level must be a JSON object");
        }
        for (auto it = raw.begin(); it != raw.end(); ++it) {
            if (it.key() != "name" && it.key() != "arguments") {
                throw OmniFcToolDeserializeError("tool call contains unexpected field '" + it.key() + "'");
            }
        }
        if (!raw.contains("name") || !raw["name"].is_string()) {
            throw OmniFcToolDeserializeError("tool call JSON is missing string 'name'");
        }
        const std::string fn_name = raw["name"].get<std::string>();
        if (fn_name != definition.name) {
            throw OmniFcToolDeserializeError(
                "tool call name '" + fn_name + "' does not match definition name '" + definition.name + "'");
        }
        ordered_json arguments = ordered_json::object();
        if (raw.contains("arguments")) {
            if (!raw["arguments"].is_object()) {
                throw OmniFcToolDeserializeError("tool call 'arguments' must be a JSON object");
            }
            arguments = raw["arguments"];
        }
        if (!schema.empty()) {
            std::vector<std::string> seen_refs;
            validate_value_against_schema(arguments, schema, schema, fn_name, "", seen_refs);
        }
        OmniFcToolCall call;
        call.name = fn_name;
        call.arguments_json = dump_json_python_style(arguments);
        return call;
    }

    throw std::invalid_argument("unsupported ToolFormat");
}

OmniFcToolCallParseResult safe_deserialize_tool_call(
    const std::string & wire,
    const std::vector<OmniFcToolDefinition> & definitions,
    ToolFormat format) {
    OmniFcToolCallParseResult res;
    res.wire = wire;
    if (definitions.empty()) {
        res.error = "no tool definition available to deserialize";
        return res;
    }

    const OmniFcToolDefinition * target_def = nullptr;
    const auto sniffed = sniff_tool_call_name(wire);
    if (sniffed.has_value()) {
        for (const auto & def : definitions) {
            if (def.name == *sniffed) {
                target_def = &def;
                break;
            }
        }
        if (target_def == nullptr) {
            res.name = *sniffed;
            res.error = "tool '" + *sniffed + "' is not in the provided tool definitions";
            return res;
        }
    } else {
        if (definitions.size() > 1) {
            res.error =
                "tool call wire has no parsable name and multiple tool definitions are available; cannot disambiguate";
            return res;
        }
        target_def = &definitions[0];
    }

    try {
        OmniFcToolCall parsed = deserialize_tool_call(wire, *target_def, format);
        res.name = std::move(parsed.name);
        res.arguments_json = std::move(parsed.arguments_json);
    } catch (const std::exception & e) {
        res.error = e.what();
    }
    return res;
}

// ============================================================================
// (2) `<input_event_slot>` Builder
// ============================================================================

OmniFcInputEvent OmniFcInputEvent::make_tool_started(std::string call_id) {
    OmniFcInputEvent ev;
    ev.kind = InputEventKind::TOOL_STARTED;
    ev.tool_call_id = std::move(call_id);
    return ev;
}

OmniFcInputEvent OmniFcInputEvent::make_tool_response(std::string call_id, std::string text_content) {
    OmniFcInputEvent ev;
    ev.kind = InputEventKind::TOOL_RESPONSE;
    ev.tool_call_id = std::move(call_id);
    ev.content = std::move(text_content);
    ev.content_is_null = false;
    return ev;
}

OmniFcInputEvent OmniFcInputEvent::make_tool_response_null(std::string call_id) {
    OmniFcInputEvent ev;
    ev.kind = InputEventKind::TOOL_RESPONSE;
    ev.tool_call_id = std::move(call_id);
    ev.content = "null";
    ev.content_is_null = true;
    return ev;
}

OmniFcInputEvent OmniFcInputEvent::make_tool_response_json(std::string call_id, const std::string & json_payload) {
    OmniFcInputEvent ev;
    ev.kind = InputEventKind::TOOL_RESPONSE;
    ev.tool_call_id = std::move(call_id);
    ev.content = normalize_tool_response_json(json_payload);
    ev.content_is_null = (ev.content == "null");
    return ev;
}

OmniFcInputEvent OmniFcInputEvent::make_standalone_event(std::string event_content) {
    OmniFcInputEvent ev;
    ev.kind = InputEventKind::STANDALONE_EVENT;
    ev.content = std::move(event_content);
    return ev;
}

std::string normalize_tool_response_json(const std::string & raw_json) {
    ordered_json j;
    try {
        j = ordered_json::parse(raw_json);
    } catch (const std::exception & e) {
        throw OmniFcToolValidationError(std::string("tool response JSON parse failed: ") + e.what());
    }
    ensure_json_no_nan(j, "tool response content");
    if (j.is_null()) {
        return "null";
    }
    if (j.is_string()) {
        return j.get<std::string>();
    }
    if (j.is_object() || j.is_array()) {
        return dump_json_python_style(j);
    }
    throw OmniFcToolValidationError(
        "tool response content supports only str/dict/list/null");
}

namespace {

std::string normalized_event_response_payload(const OmniFcInputEvent & ev) {
    if (ev.content_is_null) {
        return "null";
    }
    return ev.content;
}

std::vector<OmniFcInputEvent> parse_input_events_json_array(const std::string & events_json) {
    if (events_json.empty()) {
        return {};
    }
    ordered_json arr;
    try {
        arr = ordered_json::parse(events_json);
    } catch (const std::exception & e) {
        throw OmniFcToolValidationError(std::string("input events JSON parse failed: ") + e.what());
    }
    if (!arr.is_array()) {
        throw OmniFcToolValidationError("input events JSON must be an array");
    }

    std::vector<OmniFcInputEvent> out;
    out.reserve(arr.size());
    for (const auto & item : arr) {
        if (!item.is_object()) {
            throw OmniFcToolValidationError("input event item must be a JSON object");
        }
        std::string ev_type = "tool_response";
        if (item.contains("type") && item["type"].is_string()) {
            ev_type = item["type"].get<std::string>();
        } else if (item.contains("event") && item["event"].is_string()) {
            ev_type = item["event"].get<std::string>();
        }

        if (ev_type == "standalone_event") {
            if (!item.contains("content")) {
                throw OmniFcToolValidationError("standalone_event requires 'content'");
            }
            const auto & c = item["content"];
            const std::string content_str = c.is_string() ? c.get<std::string>() : dump_json_python_style(c);
            out.push_back(OmniFcInputEvent::make_standalone_event(content_str));
            continue;
        }

        std::string call_id;
        for (const char * id_key : {"call_id", "id", "tool_call_id"}) {
            if (item.contains(id_key) && item[id_key].is_string() && !item[id_key].get<std::string>().empty()) {
                call_id = item[id_key].get<std::string>();
                break;
            }
        }
        if (call_id.empty()) {
            throw OmniFcToolValidationError("tool event missing call_id/tool_call_id");
        }

        if (ev_type == "tool_started" || ev_type == "started") {
            out.push_back(OmniFcInputEvent::make_tool_started(std::move(call_id)));
            continue;
        }
        if (ev_type != "tool_response") {
            throw OmniFcToolValidationError("unsupported input event type '" + ev_type + "'");
        }

        const ordered_json * raw_ptr = nullptr;
        if (item.contains("content")) {
            raw_ptr = &item["content"];
        } else if (item.contains("response")) {
            raw_ptr = &item["response"];
        }

        if (raw_ptr == nullptr || raw_ptr->is_null()) {
            out.push_back(OmniFcInputEvent::make_tool_response_null(std::move(call_id)));
        } else if (raw_ptr->is_string()) {
            out.push_back(OmniFcInputEvent::make_tool_response(std::move(call_id), raw_ptr->get<std::string>()));
        } else if (raw_ptr->is_object() || raw_ptr->is_array()) {
            ensure_json_no_nan(*raw_ptr, "tool response content");
            out.push_back(OmniFcInputEvent::make_tool_response(std::move(call_id), dump_json_python_style(*raw_ptr)));
        } else {
            throw OmniFcToolValidationError("tool response content supports only str/dict/list/null");
        }
    }
    return out;
}

} // namespace

std::string build_input_event_slot(const std::vector<OmniFcInputEvent> & events) {
    if (events.empty()) {
        return "";
    }
    std::string out;
    out += special_token_display_name(SpecialTokenKey::INPUT_EVENT_SLOT_START);
    for (const auto & ev : events) {
        if (ev.kind == InputEventKind::STANDALONE_EVENT) {
            out += special_token_display_name(SpecialTokenKey::STANDALONE_EVENT_START);
            out += ev.content;
            out += special_token_display_name(SpecialTokenKey::STANDALONE_EVENT_END);
            continue;
        }
        if (ev.tool_call_id.empty()) {
            throw OmniFcToolValidationError("tool event missing call_id/tool_call_id");
        }
        out += special_token_display_name(SpecialTokenKey::TOOL_RESPONSE_EVENT_START);
        out += special_token_display_name(SpecialTokenKey::TOOL_CALL_ID_START);
        out += ev.tool_call_id;
        out += special_token_display_name(SpecialTokenKey::TOOL_CALL_ID_END);
        if (ev.kind == InputEventKind::TOOL_STARTED) {
            out += special_token_display_name(SpecialTokenKey::TOOL_STARTED);
        } else {
            out += special_token_display_name(SpecialTokenKey::TOOL_RESPONSE_START);
            out += normalized_event_response_payload(ev);
            out += special_token_display_name(SpecialTokenKey::TOOL_RESPONSE_END);
        }
        out += special_token_display_name(SpecialTokenKey::TOOL_RESPONSE_EVENT_END);
    }
    out += special_token_display_name(SpecialTokenKey::INPUT_EVENT_SLOT_END);
    return out;
}

std::string build_input_event_slot_from_json(const std::string & events_json) {
    const auto events = parse_input_events_json_array(events_json);
    return build_input_event_slot(events);
}

std::vector<int32_t> build_input_event_slot_tokens(
    const std::vector<OmniFcInputEvent> & events,
    const OmniFcTokenTable & tokens,
    const OmniFcEncodeFn & encode_ordinary) {
    if (events.empty()) {
        return {};
    }
    std::vector<int32_t> ids;
    auto push_sp = [&](SpecialTokenKey k) {
        ids.push_back(tokens.require_id(k));
    };
    auto push_text = [&](const std::string & text) {
        const auto sub = tokens.encode_ordinary_checked(text, encode_ordinary);
        ids.insert(ids.end(), sub.begin(), sub.end());
    };

    push_sp(SpecialTokenKey::INPUT_EVENT_SLOT_START);
    for (const auto & ev : events) {
        if (ev.kind == InputEventKind::STANDALONE_EVENT) {
            push_sp(SpecialTokenKey::STANDALONE_EVENT_START);
            push_text(ev.content);
            push_sp(SpecialTokenKey::STANDALONE_EVENT_END);
            continue;
        }
        if (ev.tool_call_id.empty()) {
            throw OmniFcToolValidationError("tool event missing call_id/tool_call_id");
        }
        push_sp(SpecialTokenKey::TOOL_RESPONSE_EVENT_START);
        push_sp(SpecialTokenKey::TOOL_CALL_ID_START);
        push_text(ev.tool_call_id);
        push_sp(SpecialTokenKey::TOOL_CALL_ID_END);
        if (ev.kind == InputEventKind::TOOL_STARTED) {
            push_sp(SpecialTokenKey::TOOL_STARTED);
        } else {
            push_sp(SpecialTokenKey::TOOL_RESPONSE_START);
            push_text(normalized_event_response_payload(ev));
            push_sp(SpecialTokenKey::TOOL_RESPONSE_END);
        }
        push_sp(SpecialTokenKey::TOOL_RESPONSE_EVENT_END);
    }
    push_sp(SpecialTokenKey::INPUT_EVENT_SLOT_END);
    return ids;
}

// ============================================================================
// (3) FDB v3 Protocol FSM & Cross-Unit `<ai_non_spoken_slot>` Budget Controller
// ============================================================================

const char * non_spoken_close_reason_name(NonSpokenCloseReason reason) {
    switch (reason) {
        case NonSpokenCloseReason::NONE:           return "none";
        case NonSpokenCloseReason::NO_ACTION:      return "no_action";
        case NonSpokenCloseReason::EOS:            return "eos";
        case NonSpokenCloseReason::BUDGET_REACHED: return "budget_reached";
        case NonSpokenCloseReason::HOLD:           return "hold";
        case NonSpokenCloseReason::ABORT:          return "abort";
    }
    return "none";
}

const char * non_spoken_wrapper_name(NonSpokenWrapper wrapper) {
    switch (wrapper) {
        case NonSpokenWrapper::NONE:      return "none";
        case NonSpokenWrapper::THINK:     return "think";
        case NonSpokenWrapper::TOOL_CALL: return "tool_call";
    }
    return "none";
}

OmniFcProtocolFsm::OmniFcProtocolFsm(OmniFcFsmConfig config)
    : config_(config) {}

void OmniFcProtocolFsm::reset() {
    phase_                   = FsmPhase::BEFORE_SYSTEM;
    unit_index_              = -1;
    turn_open_               = false;
    persistent_wrapper_      = NonSpokenWrapper::NONE;
    wrapper_payload_         = 0;
    eos_owed_                = false;
    spoken_step_             = SpokenStep::FIRST;
    turn_open_at_slot_start_ = false;
    ns_first_                = true;
    ns_cur_                  = NonSpokenWrapper::NONE;
    ns_closed_               = 0;
    ns_n_decode_             = 0;
}

NonSpokenWrapper OmniFcProtocolFsm::active_wrapper() const {
    return (phase_ == FsmPhase::NON_SPOKEN) ? ns_cur_ : persistent_wrapper_;
}

std::vector<SpecialTokenKey> OmniFcProtocolFsm::spoken_model_keys(bool & out_allow_ordinary) const {
    out_allow_ordinary = false;
    const bool legacy = (config_.tts_pad_protocol == TtsPadProtocol::LEGACY);
    if (spoken_step_ == SpokenStep::FIRST) {
        if (legacy) {
            if (turn_open_) {
                return {SpecialTokenKey::SPEAK, SpecialTokenKey::TTS_PAD};
            }
            return {SpecialTokenKey::LISTEN, SpecialTokenKey::SPEAK};
        }
        if (turn_open_) {
            return {SpecialTokenKey::SPEAK};
        }
        return {SpecialTokenKey::LISTEN, SpecialTokenKey::SPEAK};
    }
    if (spoken_step_ == SpokenStep::SPEAK_NO_TEXT) {
        out_allow_ordinary = true;
        if (!legacy && turn_open_at_slot_start_) {
            return {SpecialTokenKey::SPOKEN_TURN_EOS, SpecialTokenKey::TTS_PAD};
        }
        return {SpecialTokenKey::SPOKEN_TURN_EOS};
    }
    if (spoken_step_ == SpokenStep::SPEAK_TEXT) {
        out_allow_ordinary = true;
        return {SpecialTokenKey::SPOKEN_TURN_EOS, SpecialTokenKey::SPOKEN_SLOT_EOS};
    }
    return {SpecialTokenKey::SPOKEN_SLOT_EOS};
}

std::vector<SpecialTokenKey> OmniFcProtocolFsm::non_spoken_model_keys(bool & out_allow_ordinary) const {
    out_allow_ordinary = false;
    std::vector<SpecialTokenKey> openers;
    if (config_.allow_thinking) {
        openers.push_back(SpecialTokenKey::THINK_START);
    }
    openers.push_back(SpecialTokenKey::TOOL_CALL_START);

    if (ns_cur_ != NonSpokenWrapper::NONE) {
        out_allow_ordinary = true;
        if (ns_cur_ == NonSpokenWrapper::TOOL_CALL && wrapper_payload_ == 0) {
            return {};
        }
        return {ns_cur_ == NonSpokenWrapper::THINK ? SpecialTokenKey::THINK_END : SpecialTokenKey::TOOL_CALL_END};
    }

    if (ns_first_) {
        if (eos_owed_) {
            std::vector<SpecialTokenKey> keys = {SpecialTokenKey::NON_SPOKEN_EOS};
            if (config_.allow_multi_wrapper_per_slot) {
                keys.insert(keys.end(), openers.begin(), openers.end());
            }
            return keys;
        }
        std::vector<SpecialTokenKey> keys = {SpecialTokenKey::NO_ACTION};
        keys.insert(keys.end(), openers.begin(), openers.end());
        return keys;
    }

    std::vector<SpecialTokenKey> keys = {SpecialTokenKey::NON_SPOKEN_EOS};
    if (config_.allow_multi_wrapper_per_slot) {
        keys.insert(keys.end(), openers.begin(), openers.end());
    }
    return keys;
}

OmniFcStepOptions OmniFcProtocolFsm::options() const {
    OmniFcStepOptions opts;
    switch (phase_) {
        case FsmPhase::BEFORE_SYSTEM:
            opts.is_frame_track = true;
            opts.allow_system_prefill = true;
            return opts;
        case FsmPhase::BETWEEN_UNITS:
            opts.is_frame_track = true;
            opts.framework_special_keys = {SpecialTokenKey::UNIT_START};
            return opts;
        case FsmPhase::UNIT_OPEN:
            opts.is_frame_track = true;
            opts.allow_unit_prefill = true;
            return opts;
        case FsmPhase::PREFILLED:
            opts.is_frame_track = true;
            opts.framework_special_keys = {SpecialTokenKey::AI_SPOKEN_SLOT_START};
            return opts;
        case FsmPhase::SPOKEN:
            opts.is_spoken_track = true;
            opts.model_special_keys = spoken_model_keys(opts.allow_ordinary);
            return opts;
        case FsmPhase::SPOKEN_DONE:
            opts.is_frame_track = true;
            opts.framework_special_keys = {SpecialTokenKey::AI_SPOKEN_SLOT_END};
            return opts;
        case FsmPhase::SPOKEN_CLOSED:
            opts.is_frame_track = true;
            opts.framework_special_keys = {SpecialTokenKey::AI_NON_SPOKEN_SLOT_START};
            return opts;
        case FsmPhase::NON_SPOKEN:
            opts.is_non_spoken_track = true;
            opts.model_special_keys = non_spoken_model_keys(opts.allow_ordinary);
            if (ns_n_decode_ >= 1) {
                opts.framework_special_keys = {SpecialTokenKey::NON_SPOKEN_BUDGET_REACHED};
            }
            return opts;
        case FsmPhase::NON_SPOKEN_DONE:
            opts.is_frame_track = true;
            opts.framework_special_keys = {SpecialTokenKey::AI_NON_SPOKEN_SLOT_END};
            return opts;
        case FsmPhase::NON_SPOKEN_CLOSED:
            opts.is_frame_track = true;
            opts.framework_special_keys = {SpecialTokenKey::UNIT_END};
            return opts;
        case FsmPhase::ENDED:
            opts.is_frame_track = true;
            return opts;
    }
    return opts;
}

bool OmniFcProtocolFsm::can_end_session() const {
    return phase_ == FsmPhase::BETWEEN_UNITS &&
           persistent_wrapper_ == NonSpokenWrapper::NONE &&
           unit_index_ >= 0;
}

std::string OmniFcProtocolFsm::state_label() const {
    switch (phase_) {
        case FsmPhase::BEFORE_SYSTEM:     return "before_system";
        case FsmPhase::BETWEEN_UNITS:     return "between_units";
        case FsmPhase::UNIT_OPEN:         return "unit_open";
        case FsmPhase::PREFILLED:         return "prefilled";
        case FsmPhase::SPOKEN:            return "spoken";
        case FsmPhase::SPOKEN_DONE:       return "spoken_done";
        case FsmPhase::SPOKEN_CLOSED:     return "spoken_closed";
        case FsmPhase::NON_SPOKEN:        return std::string("non_spoken(") + non_spoken_wrapper_name(ns_cur_) + ")";
        case FsmPhase::NON_SPOKEN_DONE:   return "non_spoken_done";
        case FsmPhase::NON_SPOKEN_CLOSED: return "non_spoken_closed";
        case FsmPhase::ENDED:             return "ended";
    }
    return "unknown";
}

void OmniFcProtocolFsm::advance_system_prefill() {
    if (phase_ != FsmPhase::BEFORE_SYSTEM) {
        throw OmniFcProtocolViolation("not_allowed", "SYSTEM_PREFILL is only allowed in BEFORE_SYSTEM");
    }
    phase_ = FsmPhase::BETWEEN_UNITS;
}

void OmniFcProtocolFsm::advance_unit_prefill() {
    if (phase_ != FsmPhase::UNIT_OPEN) {
        throw OmniFcProtocolViolation("not_allowed", "UNIT_PREFILL is only allowed in UNIT_OPEN");
    }
    phase_ = FsmPhase::PREFILLED;
}

void OmniFcProtocolFsm::advance_session_end() {
    if (!can_end_session()) {
        throw OmniFcProtocolViolation(
            "session_end_not_allowed",
            "cannot end session (not between units, or a non-spoken wrapper is still open)");
    }
    phase_ = FsmPhase::ENDED;
}

void OmniFcProtocolFsm::advance_ordinary(bool check_actor, bool is_model_actor) {
    const OmniFcStepOptions opts = options();
    if (check_actor && !is_model_actor && opts.allow_ordinary) {
        throw OmniFcProtocolViolation("model_token_by_framework", "ordinary token emitted by framework");
    }
    if (!opts.allow_ordinary) {
        if (phase_ == FsmPhase::NON_SPOKEN && ns_cur_ == NonSpokenWrapper::NONE) {
            throw OmniFcProtocolViolation(
                "ordinary_before_opener",
                "plain ordinary text is not allowed directly inside <ai_non_spoken_slot> before <think>/<tool_call>");
        }
        throw OmniFcProtocolViolation("not_allowed", "ordinary token is not allowed in state " + state_label());
    }

    if (phase_ == FsmPhase::SPOKEN) {
        spoken_step_ = SpokenStep::SPEAK_TEXT;
    } else if (phase_ == FsmPhase::NON_SPOKEN) {
        ns_first_ = false;
        ns_n_decode_ += 1;
        wrapper_payload_ += 1;
    }
}

std::string OmniFcProtocolFsm::classify_special_violation(
    SpecialTokenKey key,
    const OmniFcStepOptions & opts,
    bool check_actor,
    bool is_model_actor) const {
    const bool in_model = std::find(opts.model_special_keys.begin(), opts.model_special_keys.end(), key) !=
                          opts.model_special_keys.end();
    const bool in_fw = std::find(opts.framework_special_keys.begin(), opts.framework_special_keys.end(), key) !=
                       opts.framework_special_keys.end();

    if (check_actor) {
        if (is_model_actor && in_fw) return "framework_token_by_model";
        if (!is_model_actor && in_model) return "model_token_by_framework";
    }
    if (phase_ == FsmPhase::SPOKEN) {
        if (key == SpecialTokenKey::LISTEN && turn_open_) {
            return "listen_during_open_turn";
        }
        if (key == SpecialTokenKey::TTS_PAD) {
            if (config_.tts_pad_protocol == TtsPadProtocol::LEGACY) {
                if (!turn_open_) return "tts_pad_without_open_turn";
            } else {
                if (spoken_step_ == SpokenStep::FIRST) return "tts_pad_without_speak";
                if (!turn_open_at_slot_start_) return "tts_pad_at_turn_start";
            }
        }
    }
    if (phase_ == FsmPhase::NON_SPOKEN) {
        const bool is_opener = (key == SpecialTokenKey::THINK_START || key == SpecialTokenKey::TOOL_CALL_START);
        if (is_opener && ns_cur_ != NonSpokenWrapper::NONE) {
            return "stream_opened_before_close";
        }
        if (is_opener && ns_closed_ > 0 && !config_.allow_multi_wrapper_per_slot) {
            return "aggregate_kind_changed";
        }
        if (key == SpecialTokenKey::THINK_END && ns_cur_ != NonSpokenWrapper::THINK) {
            return "end_without_stream";
        }
        if (key == SpecialTokenKey::TOOL_CALL_END) {
            if (ns_cur_ != NonSpokenWrapper::TOOL_CALL) {
                return "end_without_stream";
            }
            if (wrapper_payload_ == 0) {
                return "empty_tool_call";
            }
        }
    }
    return "not_allowed";
}

void OmniFcProtocolFsm::advance_special(SpecialTokenKey key, bool check_actor, bool is_model_actor) {
    const OmniFcStepOptions opts = options();
    const bool in_model = std::find(opts.model_special_keys.begin(), opts.model_special_keys.end(), key) !=
                          opts.model_special_keys.end();
    const bool in_fw = std::find(opts.framework_special_keys.begin(), opts.framework_special_keys.end(), key) !=
                       opts.framework_special_keys.end();

    const bool legal = check_actor
        ? (is_model_actor ? in_model : in_fw)
        : (in_model || in_fw);

    if (!legal) {
        const std::string code = classify_special_violation(key, opts, check_actor, is_model_actor);
        throw OmniFcProtocolViolation(
            code,
            code + " in state " + state_label() + ": got " + special_token_display_name(key));
    }

    if (opts.is_frame_track) {
        switch (key) {
            case SpecialTokenKey::UNIT_START:
                unit_index_ += 1;
                phase_ = FsmPhase::UNIT_OPEN;
                return;
            case SpecialTokenKey::AI_SPOKEN_SLOT_START:
                spoken_step_ = SpokenStep::FIRST;
                turn_open_at_slot_start_ = turn_open_;
                phase_ = FsmPhase::SPOKEN;
                return;
            case SpecialTokenKey::AI_SPOKEN_SLOT_END:
                phase_ = FsmPhase::SPOKEN_CLOSED;
                return;
            case SpecialTokenKey::AI_NON_SPOKEN_SLOT_START:
                ns_first_ = true;
                ns_cur_ = persistent_wrapper_;
                ns_closed_ = 0;
                ns_n_decode_ = 0;
                phase_ = FsmPhase::NON_SPOKEN;
                return;
            case SpecialTokenKey::AI_NON_SPOKEN_SLOT_END:
                phase_ = FsmPhase::NON_SPOKEN_CLOSED;
                return;
            case SpecialTokenKey::UNIT_END:
                phase_ = FsmPhase::BETWEEN_UNITS;
                return;
            default:
                break;
        }
    }

    if (phase_ == FsmPhase::SPOKEN) {
        if (key == SpecialTokenKey::TTS_PAD && config_.tts_pad_protocol != TtsPadProtocol::LEGACY) {
            spoken_step_ = SpokenStep::AFTER_PAD;
        } else if (key == SpecialTokenKey::LISTEN ||
                   key == SpecialTokenKey::TTS_PAD ||
                   key == SpecialTokenKey::SPOKEN_SLOT_EOS) {
            phase_ = FsmPhase::SPOKEN_DONE;
        } else if (key == SpecialTokenKey::SPEAK) {
            turn_open_ = true;
            spoken_step_ = SpokenStep::SPEAK_NO_TEXT;
        } else if (key == SpecialTokenKey::SPOKEN_TURN_EOS) {
            turn_open_ = false;
            spoken_step_ = SpokenStep::AFTER_TURN_EOS;
        }
        return;
    }

    if (phase_ == FsmPhase::NON_SPOKEN) {
        if (key == SpecialTokenKey::NON_SPOKEN_BUDGET_REACHED) {
            persistent_wrapper_ = ns_cur_;
            eos_owed_ = (ns_cur_ == NonSpokenWrapper::NONE);
            if (ns_cur_ == NonSpokenWrapper::NONE) {
                wrapper_payload_ = 0;
            }
            phase_ = FsmPhase::NON_SPOKEN_DONE;
            return;
        }
        ns_first_ = false;
        ns_n_decode_ += 1;
        if (key == SpecialTokenKey::NO_ACTION || key == SpecialTokenKey::NON_SPOKEN_EOS) {
            persistent_wrapper_ = NonSpokenWrapper::NONE;
            wrapper_payload_ = 0;
            eos_owed_ = false;
            phase_ = FsmPhase::NON_SPOKEN_DONE;
        } else if (key == SpecialTokenKey::THINK_START) {
            ns_cur_ = NonSpokenWrapper::THINK;
            wrapper_payload_ = 0;
            eos_owed_ = false;
        } else if (key == SpecialTokenKey::TOOL_CALL_START) {
            ns_cur_ = NonSpokenWrapper::TOOL_CALL;
            wrapper_payload_ = 0;
            eos_owed_ = false;
        } else if (key == SpecialTokenKey::THINK_END || key == SpecialTokenKey::TOOL_CALL_END) {
            ns_cur_ = NonSpokenWrapper::NONE;
            ns_closed_ += 1;
            persistent_wrapper_ = NonSpokenWrapper::NONE;
            wrapper_payload_ = 0;
            eos_owed_ = false;
        }
    }
}

void OmniFcProtocolFsm::advance_token(int32_t token_id, const OmniFcTokenTable & tokens, int32_t vocab_size) {
    const auto k = tokens.key_of(token_id);
    if (k.has_value()) {
        advance_special(*k);
        return;
    }
    if (tokens.is_ordinary(token_id, vocab_size)) {
        advance_ordinary();
        return;
    }
    throw OmniFcProtocolViolation(
        "unknown_control_token",
        "control token outside duplex FC protocol encountered: " + std::to_string(token_id));
}

void OmniFcProtocolFsm::force_close_non_spoken(NonSpokenCloseReason reason) {
    if (phase_ != FsmPhase::NON_SPOKEN) {
        throw OmniFcProtocolViolation("not_allowed", "force_close_non_spoken requires NON_SPOKEN phase");
    }
    if (reason == NonSpokenCloseReason::ABORT) {
        ns_cur_ = NonSpokenWrapper::NONE;
        persistent_wrapper_ = NonSpokenWrapper::NONE;
        wrapper_payload_ = 0;
        eos_owed_ = false;
        phase_ = FsmPhase::NON_SPOKEN_DONE;
        return;
    }
    if (reason == NonSpokenCloseReason::NO_ACTION || reason == NonSpokenCloseReason::EOS) {
        ns_cur_ = NonSpokenWrapper::NONE;
        persistent_wrapper_ = NonSpokenWrapper::NONE;
        wrapper_payload_ = 0;
        eos_owed_ = false;
        phase_ = FsmPhase::NON_SPOKEN_DONE;
        return;
    }
    // BUDGET_REACHED or HOLD
    persistent_wrapper_ = ns_cur_;
    if (ns_cur_ == NonSpokenWrapper::NONE) {
        eos_owed_ = (!ns_first_ || eos_owed_);
        wrapper_payload_ = 0;
    }
    phase_ = FsmPhase::NON_SPOKEN_DONE;
}

std::optional<int32_t> OmniFcProtocolFsm::apply_logit_mask(
    float * logits,
    int32_t n_vocab,
    const OmniFcTokenTable & tokens) const {
    if (logits == nullptr || n_vocab <= 0) {
        return std::nullopt;
    }
    const OmniFcStepOptions opts = options();
    if (!opts.allow_ordinary && opts.model_special_keys.size() == 1 && opts.framework_special_keys.empty()) {
        const int32_t forced_id = tokens.id(opts.model_special_keys[0]);
        if (forced_id >= 0 && forced_id < n_vocab) {
            for (int32_t i = 0; i < n_vocab; ++i) {
                if (i != forced_id) {
                    logits[i] = -std::numeric_limits<float>::infinity();
                }
            }
            return forced_id;
        }
    }

    std::unordered_set<int32_t> allowed_special;
    for (SpecialTokenKey k : opts.model_special_keys) {
        const int32_t tid = tokens.id(k);
        if (tid >= 0 && tid < n_vocab) {
            allowed_special.insert(tid);
        }
    }

    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (int32_t tid = 0; tid < n_vocab; ++tid) {
        if (allowed_special.find(tid) != allowed_special.end()) {
            continue;
        }
        if (opts.allow_ordinary && tokens.is_ordinary(tid, n_vocab)) {
            continue;
        }
        logits[tid] = neg_inf;
    }
    return std::nullopt;
}

// ============================================================================
// OmniFcNonSpokenController
// ============================================================================

OmniFcNonSpokenController::OmniFcNonSpokenController(
    OmniFcTokenTable tokens,
    OmniFcControllerConfig config,
    std::vector<OmniFcToolDefinition> tools,
    OmniFcDecodeFn decode_ordinary)
    : tokens_(std::move(tokens)),
      config_(std::move(config)),
      tools_(std::move(tools)),
      decode_ordinary_(std::move(decode_ordinary)),
      fsm_(config_.fsm) {
    if (config_.budget.listen_budget <= 0 || config_.budget.speak_budget <= 0) {
        throw std::invalid_argument("OmniFcBudgetConfig budgets must be > 0");
    }
}

void OmniFcNonSpokenController::reset() {
    fsm_.reset();
    system_initialized_   = false;
    next_unit_index_      = 0;
    current_unit_index_   = 0;
    current_is_listen_    = true;
    current_budget_       = 0;
    unit_decoded_count_   = 0;
    slot_open_            = false;
    slot_terminated_      = false;
    slot_end_already_fed_ = false;
    current_close_reason_ = NonSpokenCloseReason::NONE;
    wrapper_start_unit_   = 0;
    think_token_buf_.clear();
    think_piece_buf_.clear();
    tool_call_token_buf_.clear();
    tool_call_piece_buf_.clear();
    unit_slot_token_ids_.clear();
    unit_ordinary_ids_.clear();
    unit_ordinary_pieces_.clear();
    unit_closed_spans_.clear();
    all_closed_spans_.clear();
    next_call_seq_ = 1;
}

void OmniFcNonSpokenController::set_tools(
    std::vector<OmniFcToolDefinition> tools,
    ToolFormat format) {
    tools_ = std::move(tools);
    config_.tool_format = format;
}

void OmniFcNonSpokenController::set_decode_fn(OmniFcDecodeFn decode_ordinary) {
    decode_ordinary_ = std::move(decode_ordinary);
}

void OmniFcNonSpokenController::advance_fsm_to_non_spoken_start() {
    if (!system_initialized_) {
        fsm_.advance_system_prefill();
        system_initialized_ = true;
    }
    // Walk synthetic frame + spoken slot transitions so OmniFcProtocolFsm mirrors unit boundaries cleanly.
    fsm_.advance_special(SpecialTokenKey::UNIT_START, true, false);
    fsm_.advance_unit_prefill();
    fsm_.advance_special(SpecialTokenKey::AI_SPOKEN_SLOT_START, true, false);
    if (current_is_listen_ && !fsm_.turn_open()) {
        fsm_.advance_special(SpecialTokenKey::LISTEN, true, true);
    } else {
        fsm_.advance_special(SpecialTokenKey::SPEAK, true, true);
        fsm_.advance_special(SpecialTokenKey::SPOKEN_TURN_EOS, true, true);
        fsm_.advance_special(SpecialTokenKey::SPOKEN_SLOT_EOS, true, true);
    }
    fsm_.advance_special(SpecialTokenKey::AI_SPOKEN_SLOT_END, true, false);
    fsm_.advance_special(SpecialTokenKey::AI_NON_SPOKEN_SLOT_START, true, false);
}

int32_t OmniFcNonSpokenController::begin_unit(bool is_listen, int override_budget) {
    if (slot_open_) {
        (void) finalize_unit();
    }
    current_unit_index_   = next_unit_index_;
    current_is_listen_    = is_listen;
    current_budget_       = (override_budget > 0)
        ? override_budget
        : config_.budget.budget_for_unit(is_listen);
    unit_decoded_count_   = 0;
    slot_open_            = true;
    slot_terminated_      = false;
    slot_end_already_fed_ = false;
    current_close_reason_ = NonSpokenCloseReason::NONE;
    unit_slot_token_ids_.clear();
    unit_ordinary_ids_.clear();
    unit_ordinary_pieces_.clear();
    unit_closed_spans_.clear();

    advance_fsm_to_non_spoken_start();
    return tokens_.require_id(SpecialTokenKey::AI_NON_SPOKEN_SLOT_START);
}

int OmniFcNonSpokenController::remaining_budget() const {
    if (!slot_open_ || slot_terminated_) {
        return 0;
    }
    return std::max(0, current_budget_ - unit_decoded_count_);
}

bool OmniFcNonSpokenController::can_decode_more() const {
    return slot_open_ && !slot_terminated_ && (unit_decoded_count_ < current_budget_);
}

bool OmniFcNonSpokenController::needs_budget_cutoff() const {
    return slot_open_ && !slot_terminated_ && (unit_decoded_count_ >= current_budget_);
}

OmniFcStepOptions OmniFcNonSpokenController::allowed_options() const {
    return fsm_.options();
}

std::optional<int32_t> OmniFcNonSpokenController::mask_logits(float * logits, int32_t n_vocab) const {
    if (!can_decode_more()) {
        return std::nullopt;
    }
    return fsm_.apply_logit_mask(logits, n_vocab, tokens_);
}

std::string OmniFcNonSpokenController::flush_buffer(
    const std::vector<int32_t> & ids,
    const std::string & raw_pieces) const {
    if (decode_ordinary_ && !ids.empty()) {
        return decode_ordinary_(ids);
    }
    return raw_pieces;
}

bool OmniFcNonSpokenController::step_token(int32_t token_id, std::string_view piece) {
    if (!slot_open_) {
        throw OmniFcError("step_token called when <ai_non_spoken_slot> is not open; call begin_unit() first");
    }
    if (slot_terminated_) {
        throw OmniFcError("step_token called after <ai_non_spoken_slot> already terminated");
    }
    if (unit_decoded_count_ >= current_budget_) {
        throw OmniFcError(
            "step_token called after non-spoken unit budget (" + std::to_string(current_budget_) +
            ") was already reached; call finalize_unit()");
    }

    const auto key_opt = tokens_.key_of(token_id);

    // Handle unconstrained direct `</ai_non_spoken_slot>` emission in permissive mode.
    if (!config_.strict_protocol && key_opt == SpecialTokenKey::AI_NON_SPOKEN_SLOT_END) {
        fsm_.force_close_non_spoken(NonSpokenCloseReason::EOS);
        fsm_.advance_special(SpecialTokenKey::AI_NON_SPOKEN_SLOT_END, true, false);
        slot_terminated_      = true;
        slot_end_already_fed_ = true;
        current_close_reason_ = NonSpokenCloseReason::EOS;
        return false;
    }

    // Handle `<|non_spoken_abort|>`
    if (key_opt == SpecialTokenKey::NON_SPOKEN_ABORT) {
        if (config_.strict_protocol) {
            throw OmniFcProtocolViolation(
                "framework_token_by_model",
                "<|non_spoken_abort|> is a framework control token; pass NonSpokenCloseReason::ABORT to finalize_unit()");
        }
        unit_slot_token_ids_.push_back(token_id);
        unit_decoded_count_ += 1;
        think_token_buf_.clear();
        think_piece_buf_.clear();
        tool_call_token_buf_.clear();
        tool_call_piece_buf_.clear();
        fsm_.force_close_non_spoken(NonSpokenCloseReason::ABORT);
        slot_terminated_      = true;
        current_close_reason_ = NonSpokenCloseReason::ABORT;
        return false;
    }

    const NonSpokenWrapper prev_wrapper = fsm_.active_wrapper();

    if (config_.strict_protocol) {
        if (key_opt.has_value()) {
            fsm_.advance_special(*key_opt, true, true);
        } else if (tokens_.is_ordinary(token_id)) {
            fsm_.advance_ordinary(true, true);
        } else {
            throw OmniFcProtocolViolation(
                "unknown_control_token",
                "control token outside duplex FC protocol encountered: " + std::to_string(token_id));
        }
    } else {
        // Permissive mode: advance FSM if legal, otherwise track buffers without throwing.
        try {
            if (key_opt.has_value()) {
                fsm_.advance_special(*key_opt, true, true);
            } else if (tokens_.is_ordinary(token_id)) {
                fsm_.advance_ordinary(true, true);
            }
        } catch (const OmniFcProtocolViolation &) {
        }
    }

    unit_slot_token_ids_.push_back(token_id);
    unit_decoded_count_ += 1;

    if (key_opt.has_value()) {
        const SpecialTokenKey k = *key_opt;
        if (k == SpecialTokenKey::THINK_START) {
            wrapper_start_unit_ = current_unit_index_;
            think_token_buf_.clear();
            think_piece_buf_.clear();
        } else if (k == SpecialTokenKey::TOOL_CALL_START) {
            wrapper_start_unit_ = current_unit_index_;
            tool_call_token_buf_.clear();
            tool_call_piece_buf_.clear();
        } else if (k == SpecialTokenKey::THINK_END && prev_wrapper == NonSpokenWrapper::THINK) {
            OmniFcClosedSpan span;
            span.kind = ClosedSpanKind::THINK;
            span.start_unit_index = wrapper_start_unit_;
            span.end_unit_index = current_unit_index_;
            span.text = flush_buffer(think_token_buf_, think_piece_buf_);
            think_token_buf_.clear();
            think_piece_buf_.clear();
            unit_closed_spans_.push_back(span);
            all_closed_spans_.push_back(std::move(span));
        } else if (k == SpecialTokenKey::TOOL_CALL_END && prev_wrapper == NonSpokenWrapper::TOOL_CALL) {
            const std::string wire = flush_buffer(tool_call_token_buf_, tool_call_piece_buf_);
            tool_call_token_buf_.clear();
            tool_call_piece_buf_.clear();

            OmniFcClosedSpan span;
            span.kind = ClosedSpanKind::TOOL_CALL;
            span.start_unit_index = wrapper_start_unit_;
            span.end_unit_index = current_unit_index_;
            span.text = wire;
            span.tool_call = safe_deserialize_tool_call(wire, tools_, config_.tool_format);
            span.tool_call.id = config_.call_id_prefix + std::to_string(next_call_seq_++);
            unit_closed_spans_.push_back(span);
            all_closed_spans_.push_back(std::move(span));
        } else if (k == SpecialTokenKey::NO_ACTION) {
            slot_terminated_ = true;
            current_close_reason_ = NonSpokenCloseReason::NO_ACTION;
        } else if (k == SpecialTokenKey::NON_SPOKEN_EOS) {
            slot_terminated_ = true;
            current_close_reason_ = NonSpokenCloseReason::EOS;
        }
    } else if (tokens_.is_ordinary(token_id)) {
        unit_ordinary_ids_.push_back(token_id);
        unit_ordinary_pieces_.append(piece.data(), piece.size());

        const NonSpokenWrapper cur = fsm_.active_wrapper();
        if (cur == NonSpokenWrapper::THINK) {
            think_token_buf_.push_back(token_id);
            think_piece_buf_.append(piece.data(), piece.size());
        } else if (cur == NonSpokenWrapper::TOOL_CALL) {
            tool_call_token_buf_.push_back(token_id);
            tool_call_piece_buf_.append(piece.data(), piece.size());
        }
    }

    return can_decode_more();
}

OmniFcUnitNonSpokenResult OmniFcNonSpokenController::finalize_unit(
    std::optional<NonSpokenCloseReason> forced_reason) {
    if (!slot_open_) {
        throw OmniFcError("finalize_unit called when <ai_non_spoken_slot> is not open");
    }

    bool hit_budget = false;
    if (!slot_terminated_) {
        const NonSpokenCloseReason reason = forced_reason.value_or(NonSpokenCloseReason::BUDGET_REACHED);
        SpecialTokenKey close_key = SpecialTokenKey::NON_SPOKEN_BUDGET_REACHED;
        switch (reason) {
            case NonSpokenCloseReason::BUDGET_REACHED:
                close_key = SpecialTokenKey::NON_SPOKEN_BUDGET_REACHED;
                hit_budget = true;
                break;
            case NonSpokenCloseReason::HOLD:
                close_key = SpecialTokenKey::NON_SPOKEN_HOLD;
                break;
            case NonSpokenCloseReason::ABORT:
                close_key = SpecialTokenKey::NON_SPOKEN_ABORT;
                think_token_buf_.clear();
                think_piece_buf_.clear();
                tool_call_token_buf_.clear();
                tool_call_piece_buf_.clear();
                break;
            case NonSpokenCloseReason::NO_ACTION:
                close_key = SpecialTokenKey::NO_ACTION;
                break;
            case NonSpokenCloseReason::EOS:
                close_key = SpecialTokenKey::NON_SPOKEN_EOS;
                break;
            case NonSpokenCloseReason::NONE:
                throw std::invalid_argument("forced_reason cannot be NonSpokenCloseReason::NONE");
        }

        unit_slot_token_ids_.push_back(tokens_.require_id(close_key));
        if (reason == NonSpokenCloseReason::BUDGET_REACHED && unit_decoded_count_ >= 1) {
            fsm_.advance_special(SpecialTokenKey::NON_SPOKEN_BUDGET_REACHED, true, false);
        } else {
            fsm_.force_close_non_spoken(reason);
        }
        slot_terminated_      = true;
        current_close_reason_ = reason;
    }

    if (!slot_end_already_fed_) {
        fsm_.advance_special(SpecialTokenKey::AI_NON_SPOKEN_SLOT_END, true, false);
    }
    fsm_.advance_special(SpecialTokenKey::UNIT_END, true, false);

    OmniFcUnitNonSpokenResult res;
    res.unit_index         = current_unit_index_;
    res.is_listen          = current_is_listen_;
    res.budget_limit       = current_budget_;
    res.decoded_tokens     = unit_decoded_count_;
    res.terminated         = true;
    res.budget_reached     = hit_budget || (current_close_reason_ == NonSpokenCloseReason::BUDGET_REACHED);
    res.close_reason       = current_close_reason_;
    res.carry_over_wrapper = fsm_.active_wrapper();
    res.eos_owed           = fsm_.eos_owed();
    res.slot_token_ids     = unit_slot_token_ids_;

    res.full_framed_token_ids.reserve(unit_slot_token_ids_.size() + 2);
    res.full_framed_token_ids.push_back(tokens_.require_id(SpecialTokenKey::AI_NON_SPOKEN_SLOT_START));
    res.full_framed_token_ids.insert(
        res.full_framed_token_ids.end(),
        unit_slot_token_ids_.begin(),
        unit_slot_token_ids_.end());
    res.full_framed_token_ids.push_back(tokens_.require_id(SpecialTokenKey::AI_NON_SPOKEN_SLOT_END));

    res.ordinary_text = flush_buffer(unit_ordinary_ids_, unit_ordinary_pieces_);
    res.closed_spans  = unit_closed_spans_;

    slot_open_ = false;
    next_unit_index_ += 1;
    return res;
}

NonSpokenWrapper OmniFcNonSpokenController::active_wrapper() const {
    return fsm_.active_wrapper();
}

bool OmniFcNonSpokenController::can_end_session() const {
    return !slot_open_ && fsm_.can_end_session();
}

std::vector<OmniFcToolCallParseResult> OmniFcNonSpokenController::all_tool_calls() const {
    std::vector<OmniFcToolCallParseResult> out;
    for (const auto & s : all_closed_spans_) {
        if (s.kind == ClosedSpanKind::TOOL_CALL) {
            out.push_back(s.tool_call);
        }
    }
    return out;
}

std::string OmniFcNonSpokenController::accumulated_think_text() const {
    std::string out;
    for (const auto & s : all_closed_spans_) {
        if (s.kind == ClosedSpanKind::THINK) {
            out += s.text;
        }
    }
    return out;
}

// ============================================================================
// Offline / Trace Stream Decoder (`decode_fc_output_tokens`)
// ============================================================================

OmniFcDecodedSession decode_fc_output_tokens(
    const std::vector<int32_t> & output_ids,
    const OmniFcTokenTable & tokens,
    const OmniFcDecodeFn & decode_ordinary,
    const std::vector<OmniFcToolDefinition> & tools,
    ToolFormat format,
    TtsPadProtocol tts_pad_protocol) {
    (void) tts_pad_protocol;
    OmniFcDecodedSession session;
    session.output_render = tokens.render_token_stream(output_ids, decode_ordinary);

    auto flush_ids = [&](const std::vector<int32_t> & ids) -> std::string {
        if (ids.empty()) return "";
        if (decode_ordinary) return decode_ordinary(ids);
        std::string s;
        for (int32_t t : ids) s += "<id:" + std::to_string(t) + ">";
        return s;
    };

    const int32_t unit_start       = tokens.id(SpecialTokenKey::UNIT_START);
    const int32_t unit_end         = tokens.id(SpecialTokenKey::UNIT_END);
    const int32_t spoken_start     = tokens.id(SpecialTokenKey::AI_SPOKEN_SLOT_START);
    const int32_t spoken_end       = tokens.id(SpecialTokenKey::AI_SPOKEN_SLOT_END);
    const int32_t non_spoken_start = tokens.id(SpecialTokenKey::AI_NON_SPOKEN_SLOT_START);
    const int32_t non_spoken_end   = tokens.id(SpecialTokenKey::AI_NON_SPOKEN_SLOT_END);
    const int32_t listen_id        = tokens.id(SpecialTokenKey::LISTEN);
    const int32_t speak_id         = tokens.id(SpecialTokenKey::SPEAK);
    const int32_t think_start      = tokens.id(SpecialTokenKey::THINK_START);
    const int32_t think_end        = tokens.id(SpecialTokenKey::THINK_END);
    const int32_t tool_call_start  = tokens.id(SpecialTokenKey::TOOL_CALL_START);
    const int32_t tool_call_end    = tokens.id(SpecialTokenKey::TOOL_CALL_END);
    const int32_t no_action_id     = tokens.id(SpecialTokenKey::NO_ACTION);
    const int32_t ns_eos_id        = tokens.id(SpecialTokenKey::NON_SPOKEN_EOS);
    const int32_t ns_budget_id     = tokens.id(SpecialTokenKey::NON_SPOKEN_BUDGET_REACHED);
    const int32_t ns_hold_id       = tokens.id(SpecialTokenKey::NON_SPOKEN_HOLD);
    const int32_t ns_abort_id      = tokens.id(SpecialTokenKey::NON_SPOKEN_ABORT);

    enum class ActiveSlot { NONE, SPOKEN, NON_SPOKEN };
    bool                   in_unit         = false;
    OmniFcDecodedUnit      current_unit;
    ActiveSlot             slot            = ActiveSlot::NONE;
    NonSpokenWrapper       ns_mode         = NonSpokenWrapper::NONE;
    std::vector<int32_t>   spoken_buf;
    std::vector<int32_t>   ns_raw_ordinary_buf;
    std::vector<int32_t>   think_buf;
    std::vector<int32_t>   tool_call_buf;
    int                    call_seq        = 1;

    auto flush_ns_raw = [&]() {
        if (!ns_raw_ordinary_buf.empty()) {
            current_unit.raw_non_spoken += flush_ids(ns_raw_ordinary_buf);
            ns_raw_ordinary_buf.clear();
        }
    };

    auto match_ns_terminator = [&](int32_t tid) -> NonSpokenCloseReason {
        if (tid == ns_eos_id)    return NonSpokenCloseReason::EOS;
        if (tid == ns_budget_id) return NonSpokenCloseReason::BUDGET_REACHED;
        if (tid == ns_hold_id)   return NonSpokenCloseReason::HOLD;
        if (tid == ns_abort_id)  return NonSpokenCloseReason::ABORT;
        return NonSpokenCloseReason::NONE;
    };

    for (int32_t tid : output_ids) {
        if (tid == unit_start) {
            in_unit = true;
            current_unit = OmniFcDecodedUnit{};
            slot = ActiveSlot::NONE;
            spoken_buf.clear();
            ns_raw_ordinary_buf.clear();
            continue;
        }
        if (tid == unit_end) {
            if (in_unit) {
                if (!spoken_buf.empty()) {
                    current_unit.spoken_text += flush_ids(spoken_buf);
                    spoken_buf.clear();
                }
                flush_ns_raw();
                session.spoken_text += current_unit.spoken_text;
                session.units.push_back(std::move(current_unit));
            }
            in_unit = false;
            slot = ActiveSlot::NONE;
            continue;
        }
        if (!in_unit) {
            continue;
        }
        if (tid == spoken_start) {
            slot = ActiveSlot::SPOKEN;
            spoken_buf.clear();
            continue;
        }
        if (tid == spoken_end) {
            if (!spoken_buf.empty()) {
                current_unit.spoken_text += flush_ids(spoken_buf);
                spoken_buf.clear();
            }
            slot = ActiveSlot::NONE;
            continue;
        }
        if (tid == non_spoken_start) {
            slot = ActiveSlot::NON_SPOKEN;
            ns_raw_ordinary_buf.clear();
            continue;
        }
        if (tid == non_spoken_end) {
            flush_ns_raw();
            slot = ActiveSlot::NONE;
            continue;
        }

        if (slot == ActiveSlot::SPOKEN) {
            if (tid == listen_id) {
                current_unit.is_listen = true;
            } else if (tid == speak_id) {
                current_unit.is_listen = false;
            } else if (!tokens.is_special(tid)) {
                spoken_buf.push_back(tid);
            }
            continue;
        }

        if (slot == ActiveSlot::NON_SPOKEN) {
            if (tokens.is_special(tid)) {
                flush_ns_raw();
                current_unit.raw_non_spoken += tokens.display_of(tid);
            } else {
                ns_raw_ordinary_buf.push_back(tid);
            }

            const NonSpokenCloseReason term = match_ns_terminator(tid);
            if (ns_mode == NonSpokenWrapper::NONE) {
                if (tid == think_start) {
                    ns_mode = NonSpokenWrapper::THINK;
                    think_buf.clear();
                } else if (tid == tool_call_start) {
                    ns_mode = NonSpokenWrapper::TOOL_CALL;
                    tool_call_buf.clear();
                } else if (tid == no_action_id) {
                    current_unit.non_spoken_terminator = NonSpokenCloseReason::NO_ACTION;
                } else if (term != NonSpokenCloseReason::NONE) {
                    current_unit.non_spoken_terminator = term;
                }
            } else if (ns_mode == NonSpokenWrapper::THINK) {
                if (tid == think_end) {
                    session.think_text += flush_ids(think_buf);
                    think_buf.clear();
                    ns_mode = NonSpokenWrapper::NONE;
                } else if (term != NonSpokenCloseReason::NONE) {
                    current_unit.non_spoken_terminator = term;
                } else if (!tokens.is_special(tid)) {
                    think_buf.push_back(tid);
                }
            } else if (ns_mode == NonSpokenWrapper::TOOL_CALL) {
                if (tid == tool_call_end) {
                    const std::string wire = flush_ids(tool_call_buf);
                    tool_call_buf.clear();
                    auto parsed = safe_deserialize_tool_call(wire, tools, format);
                    parsed.id = "call_" + std::to_string(call_seq++);
                    session.tool_calls.push_back(std::move(parsed));
                    ns_mode = NonSpokenWrapper::NONE;
                } else if (term != NonSpokenCloseReason::NONE) {
                    current_unit.non_spoken_terminator = term;
                } else if (!tokens.is_special(tid)) {
                    tool_call_buf.push_back(tid);
                }
            }
        }
    }

    if (ns_mode == NonSpokenWrapper::THINK && !think_buf.empty()) {
        session.think_text += flush_ids(think_buf);
    } else if (ns_mode == NonSpokenWrapper::TOOL_CALL && !tool_call_buf.empty()) {
        auto parsed = safe_deserialize_tool_call(flush_ids(tool_call_buf), tools, format);
        parsed.id = "call_" + std::to_string(call_seq++);
        session.tool_calls.push_back(std::move(parsed));
    }

    return session;
}

} // namespace omni_fc
