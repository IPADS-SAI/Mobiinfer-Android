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

        // Assistant turns with embedded <think> reasoning must split into reasoning_content + content
        // so Qwen4 never emits double <think> tags and Qwen3.5 never leaks unclosed <think>.
        const auto reasoned = make_qwen_replay_message("assistant", "<think>Step 1</think>\nOK");
        const auto thinking_only = make_qwen_replay_message("assistant", "<think>Only thought</think>");
        const auto unclosed = make_qwen_replay_message("assistant", "<think>Interrupted thought");
        const auto final_answer = make_qwen_replay_message("assistant", "9833");

        const auto replay_reasoned = render_qwen_text(tmpl.get(), {question, reasoned}, thinking, false);
        assert(replay_reasoned == header + start +
               (qwen4 ? "<think>Step 1</think>OK<|im_end|>\n"
                      : "<think>\nStep 1\n</think>\n\nOK<|im_end|>\n"));

        const auto replay_thinking_only = render_qwen_text(tmpl.get(), {question, thinking_only}, thinking, false);
        assert(replay_thinking_only == header + start +
               (qwen4 ? "<think>Only thought</think><|im_end|>\n"
                      : "<think>\nOnly thought\n</think>\n\n<|im_end|>\n"));

        const auto replay_unclosed = render_qwen_text(tmpl.get(), {question, unclosed}, thinking, false);
        assert(replay_unclosed == header + start +
               (qwen4 ? "<think>Interrupted thought</think><|im_end|>\n"
                      : "<think>\nInterrupted thought\n</think>\n\n<|im_end|>\n"));

        // Multi-turn replay: verify earlier turns with thinking-only or unclosed <think>
        // stay well-formed on Qwen4 and do not leak raw <think> tags on Qwen3.5.
        const auto multi_reasoned = render_qwen_text(
            tmpl.get(), {question, reasoned, follow, final_answer}, thinking, false);
        assert(multi_reasoned == header + start +
               (qwen4 ? "<think>Step 1</think>OK<|im_end|>\n" + next + "<think></think>9833<|im_end|>\n"
                      : "OK<|im_end|>\n" + next + "<think>\n\n</think>\n\n9833<|im_end|>\n"));

        const auto multi_thinking_only = render_qwen_text(
            tmpl.get(), {question, thinking_only, follow, final_answer}, thinking, false);
        assert(multi_thinking_only == header + start +
               (qwen4 ? "<think>Only thought</think><|im_end|>\n" + next + "<think></think>9833<|im_end|>\n"
                      : "<|im_end|>\n" + next + "<think>\n\n</think>\n\n9833<|im_end|>\n"));

        const auto multi_unclosed = render_qwen_text(
            tmpl.get(), {question, unclosed, follow, final_answer}, thinking, false);
        assert(multi_unclosed == header + start +
               (qwen4 ? "<think>Interrupted thought</think><|im_end|>\n" + next + "<think></think>9833<|im_end|>\n"
                      : "<|im_end|>\n" + next + "<think>\n\n</think>\n\n9833<|im_end|>\n"));
    }
}

static void check_think_helpers() {
    // make_qwen_replay_message
    {
        const auto m = make_qwen_replay_message("assistant", "<think>plan</think>\nDone");
        assert(m.role == "assistant" && m.reasoning_content == "plan" && m.content == "Done");
    }
    {
        const auto m = make_qwen_replay_message("assistant", "<think>only</think>");
        assert(m.role == "assistant" && m.reasoning_content == "only" && m.content.empty());
    }
    {
        const auto m = make_qwen_replay_message("assistant", "<think>partial");
        assert(m.role == "assistant" && m.reasoning_content == "partial" && m.content.empty());
    }
    {
        const auto m = make_qwen_replay_message("assistant", "Prose before\n<think>partial");
        assert(m.role == "assistant" && m.reasoning_content == "partial" && m.content == "Prose before");
    }
    {
        const auto m = make_qwen_replay_message("user", "<think>literal</think>");
        assert(m.role == "user" && m.reasoning_content.empty() && m.content == "<think>literal</think>");
    }

    // strip_think_for_generic_history
    assert(strip_think_for_generic_history("Plain answer") == "Plain answer");
    assert(strip_think_for_generic_history("<think>step</think>\nAnswer") == "Answer");
    assert(strip_think_for_generic_history("<think>step</think>").empty());
    assert(strip_think_for_generic_history("<think>unclosed").empty());
    assert(strip_think_for_generic_history("  \n<think>unclosed").empty());
    assert(strip_think_for_generic_history("Prose before\n<think>unclosed") == "Prose before");
    assert(strip_think_for_generic_history("Prose before <think>unclosed") == "Prose before");
    assert(strip_think_for_generic_history("Prose before\n<think>step</think>\nProse after") ==
           "Prose before\n\nProse after");
    assert(strip_think_for_generic_history("step</think>\nAnswer") == "Answer");
    assert(strip_think_for_generic_history("step</think>").empty());
}

int main(int argc, char ** argv) {
    assert(qwen_text_arch("qwen4exp") && qwen_text_arch("qwen35moe") && qwen_text_arch("qwen35"));
    assert(qwen_text_arch("minicpm5_moe"));
    assert(qwen_text_replay_drops_images("minicpm5_moe"));
    assert(!qwen_text_replay_drops_images("qwen4exp"));
    assert(!qwen_text_replay_drops_images("qwen35moe"));
    assert(!qwen_text_replay_drops_images("qwen35"));
    assert(!qwen_text_replay_drops_images("qwen3vl"));
    assert(!qwen_text_arch("minicpm5") && !qwen_text_arch("qwen3vl"));
    assert(qwen_prompt_fits(99, 100));
    assert(!qwen_prompt_fits(100, 100));
    assert(!qwen_prompt_fits(101, 100));
    assert(qwen_prompt_fits(86, 100, 13));
    assert(!qwen_prompt_fits(87, 100, 13));
    assert(!qwen_prompt_fits(1, 100, 101));
    check_think_helpers();
    check_template(argc > 1 ? argv[1] : "models/templates/Qwen4-35B-A3B.jinja", true);
    check_template(argc > 2 ? argv[2] : "models/templates/Qwen3.5-4B.jinja", false);
    return 0;
}
