#ifdef NDEBUG
#undef NDEBUG
#endif

#include "../jni_qwen_text.h"

#include <cassert>
#include <fstream>
#include <iterator>

using namespace mobiinfer;

static common_chat_msg message(const char * role, const char * content) {
    common_chat_msg msg;
    msg.role = role;
    msg.content = content;
    return msg;
}

static void check_prefix(const std::string & prompt, const std::string & prefix) {
    // Byte IDs plus a dummy BOS make the token boundary observable without a vocab.
    llama_pos system = -1;
    std::string seen;
    const auto tokens = tokenize_qwen_start(prompt, system, [&](const std::string & text, bool first) {
        assert(first == seen.empty());
        seen += text;
        llama_tokens result;
        if (first) {
            result.push_back(-1);
        }
        result.insert(result.end(), text.begin(), text.end());
        return result;
    });
    assert(seen == prompt && tokens.size() == prompt.size() + 1);
    assert(prompt.compare(0, prefix.size(), prefix) == 0);
    assert(system == (prefix.empty() ? 0 : static_cast<llama_pos>(prefix.size() + 1)));
}

static void check_template(const char * path, bool qwen4) {
    std::ifstream file(path);
    assert(file.good());
    const std::string source((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    auto tmpl = common_chat_templates_init(nullptr, source, "", "<|im_end|>");
    const auto system = message("system", "Short answers.");
    const auto question = message("user", "Keep 9833.");
    const auto answer = message("assistant", "OK");
    const auto follow = message("user", "Which number?");
    const std::string start = "<|im_start|>user\nKeep 9833.<|im_end|>\n<|im_start|>assistant\n";
    const std::string next = "<|im_start|>user\nWhich number?<|im_end|>\n<|im_start|>assistant\n";
    for (bool thinking : {false, true}) {
        const std::string header = !qwen4 ? "" : thinking
            ? "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
            : "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n";
        const std::string prefix = qwen4 ? (thinking ? "<think>" : "<think></think>")
                                         : (thinking ? "<think>\n" : "<think>\n\n</think>\n\n");
        const auto first = render_qwen_text(tmpl.get(), {question}, thinking, true);
        assert(first == header + start + prefix);
        check_prefix(first, header);
        const auto both = render_qwen_text(tmpl.get(), {system, question}, thinking, true);
        const auto system_block = header + "<|im_start|>system\nShort answers.<|im_end|>\n";
        assert(both == system_block + start + prefix);
        check_prefix(both, system_block);
        assert(render_qwen_text(tmpl.get(), {follow}, thinking, true, QwenTextTail::eog) ==
               "\n" + next + prefix);
        assert(render_qwen_text(tmpl.get(), {follow}, thinking, true, QwenTextTail::open) ==
               "<|im_end|>\n" + next + prefix);
        const auto replay = render_qwen_text(tmpl.get(), {question, answer}, thinking, false);
        assert(replay == header + start + (qwen4 ? "<think></think>" : "<think>\n\n</think>\n\n") +
                         "OK<|im_end|>\n");
        check_prefix(replay, header);
        check_prefix(render_qwen_text(tmpl.get(), {system, question, answer}, thinking, false), system_block);
        assert(render_qwen_text(tmpl.get(), {follow}, thinking, true, QwenTextTail::replayed) ==
               next + prefix);
    }
}

int main(int argc, char ** argv) {
    assert(qwen_text_arch("qwen4exp") && qwen_text_arch("qwen35moe") && qwen_text_arch("qwen35"));
    assert(!qwen_text_arch("minicpm5") && !qwen_text_arch("qwen3vl"));
    assert(qwen_prompt_fits(99, 100));
    assert(!qwen_prompt_fits(100, 100));
    assert(!qwen_prompt_fits(101, 100));
    assert(qwen_prompt_fits(86, 100, 13));
    assert(!qwen_prompt_fits(87, 100, 13));
    assert(!qwen_prompt_fits(1, 100, 101));
    check_template(argc > 1 ? argv[1] : "models/templates/Qwen4-35B-A3B.jinja", true);
    check_template(argc > 2 ? argv[2] : "models/templates/Qwen3.5-4B.jinja", false);
    return 0;
}
