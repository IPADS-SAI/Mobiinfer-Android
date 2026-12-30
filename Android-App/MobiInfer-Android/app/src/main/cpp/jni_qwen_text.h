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
    return arch == "qwen4exp" || arch == "qwen35moe" || arch == "qwen35";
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
