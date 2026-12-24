// Focused host unit tests for Anthropic Messages API conversion & SSE streaming:
//   1. server_chat_convert_anthropic_to_oai(): thinking.type == "disabled" / "enabled" / "adaptive"
//      and chat_template_kwargs preservation without clobbering explicit user overrides.
//   2. Anthropic SSE content_block monotonic index state machine across partial & final chunks,
//      including late reasoning after text (issue #443 regression), block close-before-switch,
//      signature_delta before thinking stop, multi-tool calls, final-chunk flush deduplication,
//      is_progress chunks, speculative multi-token first chunk, and 0-partial direct final.
//   3. End-to-end streaming through task_result_state + MiniCPM5 PEG parser (XML tool calls).

#include "chat.h"
#include "server-chat.h"
#include "server-common.h"
#include "server-task.h"

#include <algorithm>
#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

static std::string read_file_str(const std::string & path) {
    std::ifstream ifs(path);
    assert(ifs.is_open() && "failed to open template file");
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

struct reconstructed_block {
    size_t      index = 0;
    std::string type;
    std::string text;
    std::string tool_id;
    std::string tool_name;
    bool        saw_signature = false;
    bool        closed        = false;
};

// Strict Anthropic Messages SSE protocol validator.
// Verifies every event follows monotonic 0..N-1 indexing, single active block at a time,
// content_block_stop before opening the next block, signature_delta before closing thinking,
// and exact message_start / message_delta / message_stop framing.
static std::vector<reconstructed_block> validate_anthropic_sse_stream(
        const std::vector<json> & events,
        const std::string & expected_stop_reason) {
    assert(!events.empty());

    bool saw_message_start = false;
    bool saw_message_delta = false;
    bool saw_message_stop  = false;

    bool   has_open_block   = false;
    size_t next_block_index = 0;

    std::vector<reconstructed_block> blocks;

    for (size_t i = 0; i < events.size(); ++i) {
        const json & ev = events[i];
        const std::string event_name = ev.at("event").get<std::string>();
        const json & data            = ev.at("data");
        assert(data.at("type").get<std::string>() == event_name);

        if (event_name == "message_start") {
            assert(i == 0);
            assert(!saw_message_start);
            saw_message_start = true;
        } else if (event_name == "content_block_start") {
            assert(saw_message_start && !saw_message_delta && !saw_message_stop);
            assert(!has_open_block && "previous content block must be stopped before starting a new one");
            const size_t idx = data.at("index").get<size_t>();
            assert(idx == next_block_index && "content_block_start index must be strictly monotonic");
            next_block_index++;

            const json & cb = data.at("content_block");
            reconstructed_block blk;
            blk.index = idx;
            blk.type  = cb.at("type").get<std::string>();
            if (blk.type == "tool_use") {
                blk.tool_id   = cb.at("id").get<std::string>();
                blk.tool_name = cb.at("name").get<std::string>();
                assert(!blk.tool_name.empty());
            }
            blocks.push_back(std::move(blk));
            has_open_block = true;
        } else if (event_name == "content_block_delta") {
            assert(has_open_block && "content_block_delta requires an open content block");
            const size_t idx = data.at("index").get<size_t>();
            assert(idx == blocks.back().index && "content_block_delta index must match active open block");

            const json & delta = data.at("delta");
            const std::string dtype = delta.at("type").get<std::string>();
            if (blocks.back().type == "thinking") {
                if (dtype == "thinking_delta") {
                    assert(!blocks.back().saw_signature && "thinking_delta after signature_delta");
                    blocks.back().text += delta.at("thinking").get<std::string>();
                } else if (dtype == "signature_delta") {
                    assert(!blocks.back().saw_signature && "duplicate signature_delta");
                    blocks.back().saw_signature = true;
                } else {
                    assert(false && "unexpected delta type inside thinking block");
                }
            } else if (blocks.back().type == "text") {
                assert(dtype == "text_delta");
                blocks.back().text += delta.at("text").get<std::string>();
            } else if (blocks.back().type == "tool_use") {
                assert(dtype == "input_json_delta");
                blocks.back().text += delta.at("partial_json").get<std::string>();
            } else {
                assert(false && "unknown block type");
            }
        } else if (event_name == "content_block_stop") {
            assert(has_open_block && "content_block_stop without an open content block");
            const size_t idx = data.at("index").get<size_t>();
            assert(idx == blocks.back().index && "content_block_stop index must match active open block");
            if (blocks.back().type == "thinking") {
                assert(blocks.back().saw_signature && "thinking block must emit signature_delta before stop");
            }
            blocks.back().closed = true;
            has_open_block       = false;
        } else if (event_name == "message_delta") {
            assert(saw_message_start && !saw_message_delta && !saw_message_stop);
            assert(!has_open_block && "all content blocks must be closed before message_delta");
            assert(data.at("delta").at("stop_reason").get<std::string>() == expected_stop_reason);
            saw_message_delta = true;
        } else if (event_name == "message_stop") {
            assert(saw_message_delta && !saw_message_stop);
            assert(i + 1 == events.size());
            saw_message_stop = true;
        } else {
            assert(false && "unexpected Anthropic SSE event type");
        }
    }

    assert(saw_message_start && saw_message_delta && saw_message_stop);
    assert(!has_open_block);
    for (const auto & blk : blocks) {
        assert(blk.closed);
    }
    return blocks;
}

static void append_events(std::vector<json> & out, const json & arr) {
    assert(arr.is_array());
    for (const auto & ev : arr) {
        out.push_back(ev);
    }
}

static void test_anthropic_thinking_conversion() {
    const json base_msgs = json::array({
        {{"role", "user"}, {"content", "Hello"}},
    });

    // 1. thinking.type == "disabled" -> sets chat_template_kwargs.enable_thinking = false
    {
        json req = {
            {"model", "test"},
            {"max_tokens", 128},
            {"thinking", {{"type", "disabled"}}},
            {"messages", base_msgs},
        };
        json oai = server_chat_convert_anthropic_to_oai(req);
        assert(!oai.contains("thinking_budget_tokens"));
        assert(oai.contains("chat_template_kwargs"));
        assert(oai["chat_template_kwargs"].is_object());
        assert(oai["chat_template_kwargs"].at("enable_thinking").get<bool>() == false);
    }

    // 2. thinking.type == "disabled" preserves sibling chat_template_kwargs keys
    {
        json req = {
            {"model", "test"},
            {"max_tokens", 128},
            {"chat_template_kwargs", {{"custom_flag", "keep_me"}}},
            {"thinking", {{"type", "disabled"}}},
            {"messages", base_msgs},
        };
        json oai = server_chat_convert_anthropic_to_oai(req);
        assert(oai["chat_template_kwargs"].at("custom_flag").get<std::string>() == "keep_me");
        assert(oai["chat_template_kwargs"].at("enable_thinking").get<bool>() == false);
    }

    // 3. thinking.type == "disabled" does NOT clobber explicit chat_template_kwargs.enable_thinking
    {
        json req = {
            {"model", "test"},
            {"max_tokens", 128},
            {"chat_template_kwargs", {{"enable_thinking", true}}},
            {"thinking", {{"type", "disabled"}}},
            {"messages", base_msgs},
        };
        json oai = server_chat_convert_anthropic_to_oai(req);
        assert(oai["chat_template_kwargs"].at("enable_thinking").get<bool>() == true);
    }

    // 4. thinking.type == "disabled" with null chat_template_kwargs replaces null with object
    {
        json req = {
            {"model", "test"},
            {"max_tokens", 128},
            {"chat_template_kwargs", nullptr},
            {"thinking", {{"type", "disabled"}}},
            {"messages", base_msgs},
        };
        json oai = server_chat_convert_anthropic_to_oai(req);
        assert(oai["chat_template_kwargs"].is_object());
        assert(oai["chat_template_kwargs"].at("enable_thinking").get<bool>() == false);
    }

    // 5. thinking.type == "enabled" sets thinking_budget_tokens + enable_thinking = true
    {
        json req = {
            {"model", "test"},
            {"max_tokens", 128},
            {"thinking", {{"type", "enabled"}, {"budget_tokens", 2048}}},
            {"messages", base_msgs},
        };
        json oai = server_chat_convert_anthropic_to_oai(req);
        assert(oai.at("thinking_budget_tokens").get<int>() == 2048);
        assert(oai["chat_template_kwargs"].at("enable_thinking").get<bool>() == true);
    }

    // 6. thinking.type == "enabled" default budget_tokens == 10000
    {
        json req = {
            {"model", "test"},
            {"max_tokens", 128},
            {"thinking", {{"type", "enabled"}}},
            {"messages", base_msgs},
        };
        json oai = server_chat_convert_anthropic_to_oai(req);
        assert(oai.at("thinking_budget_tokens").get<int>() == 10000);
        assert(oai["chat_template_kwargs"].at("enable_thinking").get<bool>() == true);
    }

    // 7. thinking.type == "adaptive" sets enable_thinking = true without forcing budget_tokens
    {
        json req = {
            {"model", "test"},
            {"max_tokens", 128},
            {"thinking", {{"type", "adaptive"}}},
            {"messages", base_msgs},
        };
        json oai = server_chat_convert_anthropic_to_oai(req);
        assert(!oai.contains("thinking_budget_tokens"));
        assert(oai["chat_template_kwargs"].at("enable_thinking").get<bool>() == true);
    }

    // 8. Omitting thinking does not synthesize chat_template_kwargs or thinking_budget_tokens
    {
        json req = {
            {"model", "test"},
            {"max_tokens", 128},
            {"messages", base_msgs},
        };
        json oai = server_chat_convert_anthropic_to_oai(req);
        assert(!oai.contains("thinking_budget_tokens"));
        assert(!oai.contains("chat_template_kwargs"));
    }

    // 9. End-to-end check with MiniCPM5 template via oaicompat_chat_params_parse:
    //    thinking.type == "disabled" disables thinking even when server default opt.enable_thinking == true.
    {
        const std::string tmpl_src = read_file_str("models/templates/MiniCPM5-15B-A2.5B.jinja");
        server_chat_params opt;
        opt.use_jinja         = true;
        opt.prefill_assistant = false;
        opt.allow_image       = false;
        opt.allow_audio       = false;
        opt.enable_thinking   = true;
        opt.reasoning_format  = COMMON_REASONING_FORMAT_DEEPSEEK;
        opt.tmpls             = common_chat_templates_init(nullptr, tmpl_src);

        json req_disabled = {
            {"model", "minicpm5"},
            {"max_tokens", 128},
            {"thinking", {{"type", "disabled"}}},
            {"messages", base_msgs},
        };
        std::vector<raw_buffer> files;
        json oai_disabled = server_chat_convert_anthropic_to_oai(req_disabled);
        json llama_disabled = oaicompat_chat_params_parse(oai_disabled, opt, files);
        const std::string gen_disabled = llama_disabled.at("generation_prompt").get<std::string>();
        assert(gen_disabled.find("<think>\n\n</think>\n\n") != std::string::npos);

        json req_enabled = {
            {"model", "minicpm5"},
            {"max_tokens", 128},
            {"thinking", {{"type", "enabled"}, {"budget_tokens", 512}}},
            {"messages", base_msgs},
        };
        json oai_enabled = server_chat_convert_anthropic_to_oai(req_enabled);
        json llama_enabled = oaicompat_chat_params_parse(oai_enabled, opt, files);
        const std::string gen_enabled = llama_enabled.at("generation_prompt").get<std::string>();
        assert(gen_enabled.find("<think>\n\n</think>") == std::string::npos);
        assert(gen_enabled.find("<think>\n") != std::string::npos);
        assert(llama_enabled.at("reasoning_budget_tokens").get<int>() == 512);
    }

    std::printf("[PASS] test_anthropic_thinking_conversion\n");
}

static server_task_result_cmpl_partial make_partial(
        int32_t n_decoded,
        std::vector<common_chat_msg_diff> diffs,
        bool is_progress = false) {
    server_task_result_cmpl_partial res;
    res.res_type              = TASK_RESPONSE_TYPE_ANTHROPIC;
    res.oaicompat_cmpl_id     = "msg_test";
    res.oaicompat_model       = "test-model";
    res.n_decoded             = n_decoded;
    res.n_prompt_tokens       = 16;
    res.n_prompt_tokens_cache = 4;
    res.is_progress           = is_progress;
    res.oaicompat_msg_diffs   = std::move(diffs);
    return res;
}

static server_task_result_cmpl_final make_final(
        int32_t n_decoded,
        stop_type stop,
        std::vector<common_chat_msg_diff> diffs = {},
        std::vector<common_chat_tool_call> tool_calls = {}) {
    server_task_result_cmpl_final res;
    res.res_type              = TASK_RESPONSE_TYPE_ANTHROPIC;
    res.stream                = true;
    res.oaicompat_cmpl_id     = "msg_test";
    res.oaicompat_model       = "test-model";
    res.n_decoded             = n_decoded;
    res.n_prompt_tokens       = 16;
    res.n_prompt_tokens_cache = 4;
    res.stop                  = stop;
    res.oaicompat_msg_diffs   = std::move(diffs);
    res.oaicompat_msg.tool_calls = std::move(tool_calls);
    return res;
}

static void test_anthropic_sse_normal_thinking_text_tools() {
    task_result_state state(common_chat_parser_params{});
    std::vector<json> events;

    auto emit_partial = [&](int32_t n_dec, std::vector<common_chat_msg_diff> diffs) {
        auto p = make_partial(n_dec, std::move(diffs));
        p.update(state);
        append_events(events, p.to_json());
    };

    // Thinking chunk 1 & 2 -> block 0
    {
        common_chat_msg_diff d;
        d.reasoning_content_delta = "Step 1. ";
        emit_partial(1, { d });
    }
    {
        common_chat_msg_diff d;
        d.reasoning_content_delta = "Step 2.";
        emit_partial(2, { d });
    }
    // Text chunk 1 & 2 -> closes thinking(0) with signature_delta, opens text(1)
    {
        common_chat_msg_diff d;
        d.content_delta = "Calling ";
        emit_partial(3, { d });
    }
    {
        common_chat_msg_diff d;
        d.content_delta = "tools.";
        emit_partial(4, { d });
    }
    // Tool 0 start + incremental args -> closes text(1), opens tool_use(2)
    {
        common_chat_msg_diff d;
        d.tool_call_index      = 0;
        d.tool_call_delta.id   = "call_0";
        d.tool_call_delta.name = "get_time";
        emit_partial(5, { d });
    }
    {
        // Incremental name growth on same tool_call_index must NOT open a duplicate block
        common_chat_msg_diff d;
        d.tool_call_index           = 0;
        d.tool_call_delta.id        = "call_0";
        d.tool_call_delta.name      = "get_time";
        d.tool_call_delta.arguments = R"({"city":)";
        emit_partial(6, { d });
    }
    {
        common_chat_msg_diff d;
        d.tool_call_index           = 0;
        d.tool_call_delta.arguments = R"("Tokyo"})";
        emit_partial(7, { d });
    }
    // Tool 1 -> closes tool_use(2), opens tool_use(3)
    {
        common_chat_msg_diff d;
        d.tool_call_index           = 1;
        d.tool_call_delta.id        = "call_1";
        d.tool_call_delta.name      = "get_weather";
        d.tool_call_delta.arguments = R"({"city":"Paris"})";
        emit_partial(8, { d });
    }

    auto fin = make_final(8, STOP_TYPE_EOS);
    fin.update(state);
    fin.oaicompat_msg.tool_calls = {
        { "get_time", R"({"city":"Tokyo"})", "call_0" },
        { "get_weather", R"({"city":"Paris"})", "call_1" },
    };
    append_events(events, fin.to_json());

    auto blocks = validate_anthropic_sse_stream(events, "tool_use");
    assert(blocks.size() == 4);
    assert(blocks[0].index == 0 && blocks[0].type == "thinking" && blocks[0].text == "Step 1. Step 2.");
    assert(blocks[1].index == 1 && blocks[1].type == "text"     && blocks[1].text == "Calling tools.");
    assert(blocks[2].index == 2 && blocks[2].type == "tool_use" && blocks[2].tool_name == "get_time" && blocks[2].text == R"({"city":"Tokyo"})");
    assert(blocks[3].index == 3 && blocks[3].type == "tool_use" && blocks[3].tool_name == "get_weather" && blocks[3].text == R"({"city":"Paris"})");

    std::printf("[PASS] test_anthropic_sse_normal_thinking_text_tools\n");
}

static void test_anthropic_sse_text_before_late_reasoning() {
    // Regression test for Issue #443:
    // Previously, emitting text first (index 0) and then late reasoning caused
    // anthropic_has_reasoning to flip from false to true, colliding thinking onto index 0
    // and silently shifting text_block_index from 0 to 1 without a content_block_start,
    // causing Anthropic clients to drop subsequent text deltas.
    task_result_state state(common_chat_parser_params{});
    std::vector<json> events;

    auto emit_partial = [&](int32_t n_dec, std::vector<common_chat_msg_diff> diffs) {
        auto p = make_partial(n_dec, std::move(diffs));
        p.update(state);
        append_events(events, p.to_json());
    };

    // Chunk 1: text arrives first -> block 0
    {
        common_chat_msg_diff d;
        d.content_delta = "Hello";
        emit_partial(1, { d });
    }
    // Chunk 2: late reasoning arrives -> closes text(0), opens thinking(1)
    {
        common_chat_msg_diff d;
        d.reasoning_content_delta = "Let me double-check";
        emit_partial(2, { d });
    }
    // Chunk 3: more text arrives -> closes thinking(1) with signature_delta, opens text(2)
    {
        common_chat_msg_diff d;
        d.content_delta = " world";
        emit_partial(3, { d });
    }
    // Chunk 4: even more text stays on active text(2)
    {
        common_chat_msg_diff d;
        d.content_delta = "!";
        emit_partial(4, { d });
    }

    auto fin = make_final(4, STOP_TYPE_EOS);
    fin.update(state);
    append_events(events, fin.to_json());

    auto blocks = validate_anthropic_sse_stream(events, "end_turn");
    assert(blocks.size() == 3);
    assert(blocks[0].index == 0 && blocks[0].type == "text"     && blocks[0].text == "Hello");
    assert(blocks[1].index == 1 && blocks[1].type == "thinking" && blocks[1].text == "Let me double-check");
    assert(blocks[2].index == 2 && blocks[2].type == "text"     && blocks[2].text == " world!");

    std::printf("[PASS] test_anthropic_sse_text_before_late_reasoning\n");
}

static void test_anthropic_sse_edge_cases() {
    // Edge Case A: is_progress chunk + speculative first chunk (n_decoded == 3) + final trailing delta flush
    // Must emit message_start exactly once, and final flush must reuse active text block 0 (no duplicate start).
    {
        task_result_state state(common_chat_parser_params{});
        std::vector<json> events;

        auto prog = make_partial(0, {}, /*is_progress=*/true);
        prog.update(state);
        json prog_ev = prog.to_json();
        assert(prog_ev.is_array() && prog_ev.empty());

        common_chat_msg_diff d1;
        d1.content_delta = "Speculative ";
        auto p1 = make_partial(3, { d1 });
        p1.update(state);
        append_events(events, p1.to_json());

        common_chat_msg_diff d_fin;
        d_fin.content_delta = "tail.";
        auto fin = make_final(4, STOP_TYPE_EOS, { d_fin });
        fin.update(state);
        append_events(events, fin.to_json());

        auto blocks = validate_anthropic_sse_stream(events, "end_turn");
        assert(blocks.size() == 1);
        assert(blocks[0].index == 0 && blocks[0].type == "text" && blocks[0].text == "Speculative tail.");
    }

    // Edge Case B: 0-partial direct final stream (immediate EOS, empty response)
    {
        task_result_state state(common_chat_parser_params{});
        std::vector<json> events;

        auto fin = make_final(0, STOP_TYPE_EOS);
        fin.update(state);
        append_events(events, fin.to_json());

        auto blocks = validate_anthropic_sse_stream(events, "end_turn");
        assert(blocks.empty());
    }

    // Edge Case C: single-chunk final stream carrying text + tool_use (no prior partials)
    {
        task_result_state state(common_chat_parser_params{});
        std::vector<json> events;

        common_chat_msg_diff d_txt;
        d_txt.content_delta = "Checking";
        common_chat_msg_diff d_tc;
        d_tc.tool_call_index           = 0;
        d_tc.tool_call_delta.id        = "call_only";
        d_tc.tool_call_delta.name      = "ping";
        d_tc.tool_call_delta.arguments = R"({"host":"localhost"})";

        auto fin = make_final(2, STOP_TYPE_EOS, { d_txt, d_tc });
        fin.update(state);
        fin.oaicompat_msg.tool_calls = { { "ping", R"({"host":"localhost"})", "call_only" } };
        append_events(events, fin.to_json());

        auto blocks = validate_anthropic_sse_stream(events, "tool_use");
        assert(blocks.size() == 2);
        assert(blocks[0].index == 0 && blocks[0].type == "text" && blocks[0].text == "Checking");
        assert(blocks[1].index == 1 && blocks[1].type == "tool_use" && blocks[1].tool_name == "ping" && blocks[1].text == R"({"host":"localhost"})");
    }

    std::printf("[PASS] test_anthropic_sse_edge_cases\n");
}

static void test_anthropic_sse_e2e_minicpm5_peg() {
    const std::string tmpl_src = read_file_str("models/templates/MiniCPM5-15B-A2.5B.jinja");
    common_chat_templates_ptr tmpls = common_chat_templates_init(nullptr, tmpl_src);

    common_chat_tool get_time_tool;
    get_time_tool.name        = "get_time";
    get_time_tool.description = "Get current time";
    get_time_tool.parameters  = R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})";

    common_chat_msg user_msg;
    user_msg.role    = "user";
    user_msg.content = "What time is it in Tokyo?";

    common_chat_templates_inputs inputs;
    inputs.use_jinja        = true;
    inputs.enable_thinking  = true;
    inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    inputs.messages         = { user_msg };
    inputs.tools            = { get_time_tool };

    const auto chat_params = common_chat_templates_apply(tmpls.get(), inputs);

    // Verify MiniCPM5 preserved_tokens include XML tool tags
    for (const char * tok : { "<think>", "</think>", "<function", "</function>", "<param", "</param>", "<![CDATA[", "]]>" }) {
        assert(std::find(chat_params.preserved_tokens.begin(), chat_params.preserved_tokens.end(), std::string(tok)) != chat_params.preserved_tokens.end());
    }

    common_chat_parser_params parser_params;
    parser_params.format            = chat_params.format;
    parser_params.reasoning_format  = COMMON_REASONING_FORMAT_DEEPSEEK;
    parser_params.parse_tool_calls  = true;
    parser_params.generation_prompt = chat_params.generation_prompt;
    parser_params.parser.load(chat_params.parser);

    task_result_state state(parser_params);
    std::vector<json> events;

    const std::string full_output =
        "Let me check Tokyo time\n</think>\n\n"
        "Sure, checking now.\n"
        "<function name=\"get_time\"><param name=\"city\">Tokyo</param></function>";

    // Stream in small chunks through real task_result_state::update_chat_msg
    int32_t n_dec = 0;
    const size_t chunk_size = 5;
    for (size_t pos = 0; pos < full_output.size(); pos += chunk_size) {
        n_dec++;
        server_task_result_cmpl_partial p;
        p.res_type              = TASK_RESPONSE_TYPE_ANTHROPIC;
        p.oaicompat_cmpl_id     = "msg_minicpm5";
        p.oaicompat_model       = "MiniCPM5-15B-A2.5B";
        p.n_decoded             = n_dec;
        p.n_prompt_tokens       = 64;
        p.n_prompt_tokens_cache = 0;
        p.content               = full_output.substr(pos, chunk_size);
        p.update(state);
        append_events(events, p.to_json());
    }

    server_task_result_cmpl_final fin;
    fin.res_type              = TASK_RESPONSE_TYPE_ANTHROPIC;
    fin.stream                = true;
    fin.oaicompat_cmpl_id     = "msg_minicpm5";
    fin.oaicompat_model       = "MiniCPM5-15B-A2.5B";
    fin.n_decoded             = n_dec;
    fin.n_prompt_tokens       = 64;
    fin.n_prompt_tokens_cache = 0;
    fin.stop                  = STOP_TYPE_EOS;
    fin.content               = "";
    fin.update(state);
    append_events(events, fin.to_json());

    auto blocks = validate_anthropic_sse_stream(events, "tool_use");
    assert(blocks.size() == 3);
    assert(blocks[0].index == 0 && blocks[0].type == "thinking");
    assert(string_strip(blocks[0].text) == "Let me check Tokyo time");
    assert(blocks[1].index == 1 && blocks[1].type == "text");
    assert(string_strip(blocks[1].text) == "Sure, checking now.");
    assert(blocks[2].index == 2 && blocks[2].type == "tool_use" && blocks[2].tool_name == "get_time");
    json parsed_args = json::parse(blocks[2].text);
    assert(parsed_args.at("city").get<std::string>() == "Tokyo");

    std::printf("[PASS] test_anthropic_sse_e2e_minicpm5_peg\n");
}

int main() {
    test_anthropic_thinking_conversion();
    test_anthropic_sse_normal_thinking_text_tools();
    test_anthropic_sse_text_before_late_reasoning();
    test_anthropic_sse_edge_cases();
    test_anthropic_sse_e2e_minicpm5_peg();
    std::printf("ALL test-server-anthropic TESTS PASSED\n");
    return 0;
}
