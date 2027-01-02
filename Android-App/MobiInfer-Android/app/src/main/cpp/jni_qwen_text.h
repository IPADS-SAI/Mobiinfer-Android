#pragma once

#include "chat.h"

#include <stdexcept>
#include <string>
#include <string_view>

namespace mobiinfer {

// A generated EOG is already in KV. A template-rendered replay also includes
// the newline after it. Cancellation and token limits leave the reply open.
enum class QwenTextTail { fresh, open, eog, replayed };

inline bool qwen_text_arch(std::string_view arch) {
    // Standard MiniCPM5 GGUFs use the same text-only ChatML boundaries and
    // thinking suffix as Qwen3.5, including full-template history replay.
    return arch == "qwen4exp" || arch == "qwen35moe" || arch == "qwen35" || arch == "minicpm5_moe";
}

inline bool qwen_text_replay_drops_images(std::string_view arch) {
    // MiniCPM5 previously used generic replay, which ignores saved images
    // without a vision context. Keep Qwen's strict text-only replay policy.
    return arch == "minicpm5_moe";
}

inline size_t qwen_user_boundary(const std::string & prompt) {
    const auto user = prompt.find("<|im_start|>user\n");
    if (user == std::string::npos) {
        throw std::runtime_error("Missing user boundary in Qwen chat template");
    }
    return user;
}

// The special role token is an independent token boundary. Tokenize each
// byte once and protect the effort header and any system messages on shifts.
template<typename Tokenize>
inline llama_tokens tokenize_qwen_start(const std::string & prompt, llama_pos & system, Tokenize tokenize) {
    const auto user = qwen_user_boundary(prompt);
    if (!user) {
        system = 0;
        return tokenize(prompt, true);
    }
    auto tokens = tokenize(prompt.substr(0, user), true);
    system = static_cast<llama_pos>(tokens.size());
    const auto rest = tokenize(prompt.substr(user), false);
    tokens.insert(tokens.end(), rest.begin(), rest.end());
    return tokens;
}

// Leave room for at least one generated token without shifting this turn.
inline bool qwen_prompt_fits(size_t tokens, int capacity, llama_pos protected_tokens = 0) {
    return capacity > protected_tokens && tokens < size_t(capacity - protected_tokens);
}

// Strip `<think>...</think>` reasoning blocks for generic (non-Qwen) chat history.
// Preserves answer prose preceding an unclosed `<think>` tag.
inline std::string strip_think_for_generic_history(const std::string & raw) {
    constexpr std::string_view open = "<think>";
    constexpr std::string_view close = "</think>";
    const auto start = raw.find(open);
    const auto end = raw.find(close, start == std::string::npos ? 0 : start + open.size());
    if (end == std::string::npos) {
        if (start == std::string::npos) {
            return raw;
        }
        const auto prefix_end = start == 0 ? std::string::npos : raw.find_last_not_of(" \t\r\n", start - 1);
        return prefix_end == std::string::npos ? std::string{} : raw.substr(0, prefix_end + 1);
    }
    const auto answer_start = raw.find_first_not_of("\r\n", end + close.size());
    const std::string suffix = answer_start == std::string::npos ? std::string{} : raw.substr(answer_start);
    if (start == std::string::npos) {
        return suffix;
    }
    const auto prefix_end = start == 0 ? std::string::npos : raw.find_last_not_of(" \t\r\n", start - 1);
    const std::string prefix = prefix_end == std::string::npos ? std::string{} : raw.substr(0, prefix_end + 1);
    if (prefix.empty()) {
        return suffix;
    }
    if (suffix.empty()) {
        return prefix;
    }
    return prefix + "\n\n" + suffix;
}

// Build a chat message for Qwen text replay, splitting `<think>...</think>`
// (and unclosed `<think>...`) on assistant turns into `reasoning_content` + `content`
// so templates do not emit duplicate `<think>` blocks or leak unclosed tags.
inline common_chat_msg make_qwen_replay_message(const std::string & role, const std::string & text) {
    common_chat_msg msg;
    msg.role = role;
    if (role != "assistant") {
        msg.content = text;
        return msg;
    }
    constexpr std::string_view open = "<think>";
    constexpr std::string_view close = "</think>";
    const auto start = text.find(open);
    if (start == std::string::npos) {
        msg.content = text;
        return msg;
    }
    const auto prefix_end = start == 0 ? std::string::npos : text.find_last_not_of(" \t\r\n", start - 1);
    const std::string prefix = prefix_end == std::string::npos ? std::string{} : text.substr(0, prefix_end + 1);
    const auto body_start = start + open.size();
    const auto end = text.find(close, body_start);
    if (end == std::string::npos) {
        msg.reasoning_content = text.substr(body_start);
        msg.content = prefix;
        return msg;
    }
    msg.reasoning_content = text.substr(body_start, end - body_start);
    const auto answer_start = text.find_first_not_of("\r\n", end + close.size());
    const std::string suffix = answer_start == std::string::npos ? std::string{} : text.substr(answer_start);
    if (prefix.empty()) {
        msg.content = suffix;
    } else if (suffix.empty()) {
        msg.content = prefix;
    } else {
        msg.content = prefix + "\n\n" + suffix;
    }
    return msg;
}

inline std::string render_qwen_text(
        const common_chat_templates * templates, std::vector<common_chat_msg> messages,
        bool thinking, bool generate, QwenTextTail tail = QwenTextTail::fresh) {
    common_chat_templates_inputs inputs;
    inputs.messages = std::move(messages);
    inputs.enable_thinking = thinking;
    inputs.add_generation_prompt = generate;
    inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    std::string prompt = common_chat_templates_apply(templates, inputs).prompt;
    if (tail == QwenTextTail::fresh) {
        return prompt;
    }

    // Render just the new user turn on continuation. The Qwen4 template
    // prepends its own effort header even when no system message was supplied.
    prompt.erase(0, qwen_user_boundary(prompt));
    if (tail == QwenTextTail::open) {
        prompt.insert(0, "<|im_end|>\n");
    } else if (tail == QwenTextTail::eog) {
        prompt.insert(0, "\n");
    }
    return prompt;
}

} // namespace mobiinfer
