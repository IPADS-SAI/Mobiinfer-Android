#!/usr/bin/env python3
"""Verification tests for models/templates/MiniCPM-o-5_5.jinja.

Compares every branch of the llama.cpp / minja-compatible MiniCPM-o 5.5 Jinja
chat template against the upstream MiniCPM-o 5.5 chat_template.jinja (+
MiniCPMOProcessor._convert '<|listen|>' token stripping) using python3 jinja2.

Run from the repository root:

    python3 tests/test-minicpmo55-chat-template.py
    python3 -m unittest tests/test-minicpmo55-chat-template.py -v
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import unittest
from pathlib import Path
from typing import Any

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment

REPO_ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_PATH = REPO_ROOT / "models" / "templates" / "MiniCPM-o-5_5.jinja"

# Upstream HuggingFace MiniCPM-o 5.5 chat_template.jinja reference.
# Can also be overridden via --official-template or MINICPMO55_OFFICIAL_TEMPLATE.
OFFICIAL_CHAT_TEMPLATE = """{%- macro render_content(content, is_system_content=false) -%}
    {%- if content is string -%}
        {{- content -}}
    {%- elif content is iterable and content is not mapping -%}
        {%- set ns = namespace(parts=[]) -%}
        {%- for item in content -%}
            {%- if 'image' in item or 'image_url' in item or item.type == 'image' -%}
                {%- if is_system_content -%}
                    {{- raise_exception('System message cannot contain images.') -}}
                {%- endif -%}
                {%- set ns.parts = ns.parts + ['(<image>./</image>)'] -%}
            {%- elif 'video' in item or 'video_url' in item or item.type == 'video' -%}
                {{- raise_exception('Videos are expanded into frames, so a video part cannot be rendered. Write one (<image>./</image>) per frame into the prompt and pass the decoded frames as `images=`, or pass the video path/URL as `videos=`, or POST the video to /v1/chat/video.') -}}
            {%- elif 'audio' in item or 'audio_url' in item or item.type == 'audio' or 'input_audio' in item -%}
                {%- set ns.parts = ns.parts + ['<audio>./</audio>'] -%}
            {%- elif 'text' in item -%}
                {%- set ns.parts = ns.parts + [item.text] -%}
            {%- else -%}
                {{- raise_exception('Unexpected item type in content.') -}}
            {%- endif -%}
        {%- endfor -%}
        {{- ns.parts | join('\\n') -}}
    {%- elif content is none or content is undefined -%}
        {{- '' -}}
    {%- else -%}
        {{- raise_exception('Unexpected content type.') -}}
    {%- endif -%}
{%- endmacro -%}
{%- if not messages %}
    {{- raise_exception('No messages provided.') }}
{%- endif %}
{%- if tools and tools is iterable and tools is not mapping %}
    {{- '<|im_start|>system\\n' }}
    {{- "# Tools\\n\\nYou have access to the following functions:\\n\\n<tools>" }}
    {%- for tool in tools %}
        {{- "\\n" }}
        {{- tool | tojson }}
    {%- endfor %}
    {{- "\\n</tools>" }}
    {{- '\\n\\nIf you choose to call a function ONLY reply in the following format with NO suffix:\\n\\n<tool_call>\\n<function=example_function_name>\\n<parameter=example_parameter_1>\\nvalue_1\\n</parameter>\\n<parameter=example_parameter_2>\\nThis is the value for the second parameter\\nthat can span\\nmultiple lines\\n</parameter>\\n</function>\\n</tool_call>\\n\\n<IMPORTANT>\\nReminder:\\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\\n- Required parameters MUST be specified\\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\\n</IMPORTANT>' }}
    {%- if messages[0].role == 'system' %}
        {%- set content = render_content(messages[0].content, true)|trim %}
        {%- if content %}
            {{- '\\n\\n' + content }}
        {%- endif %}
    {%- endif %}
    {{- '<|im_end|>\\n' }}
{%- else %}
    {%- if messages[0].role == 'system' %}
        {%- set content = render_content(messages[0].content, true)|trim %}
        {{- '<|im_start|>system\\n' + content + '<|im_end|>\\n' }}
    {%- endif %}
{%- endif %}
{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}
{%- for message in messages[::-1] %}
    {%- set index = (messages|length - 1) - loop.index0 %}
    {%- if ns.multi_step_tool and message.role == "user" %}
        {%- set content = render_content(message.content)|trim %}
        {%- if not(content.startswith('<tool_response>') and content.endswith('</tool_response>')) %}
            {%- set ns.multi_step_tool = false %}
            {%- set ns.last_query_index = index %}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if ns.multi_step_tool %}
    {{- raise_exception('No user query found in messages.') }}
{%- endif %}
{%- for message in messages %}
    {%- set content = render_content(message.content)|trim %}
    {%- if message.role == "system" %}
        {%- if not loop.first %}
            {{- raise_exception('System message must be at the beginning.') }}
        {%- endif %}
    {%- elif message.role == "user" %}
        {{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>' + '\\n' }}
    {%- elif message.role == "assistant" %}
        {%- set reasoning_content = '' %}
        {%- if message.reasoning_content is string %}
            {%- set reasoning_content = message.reasoning_content %}
        {%- else %}
            {%- if '</think>' in content %}
                {%- set reasoning_content = content.split('</think>')[0].rstrip('\\n').split('<think>')[-1].lstrip('\\n') %}
                {%- set content = content.split('</think>')[-1].lstrip('\\n') %}
            {%- endif %}
        {%- endif %}
        {%- set reasoning_content = reasoning_content|trim %}
        {%- if loop.index0 > ns.last_query_index and reasoning_content %}
            {{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content + '\\n</think>\\n\\n' + content }}
        {%- else %}
            {{- '<|im_start|>' + message.role + '\\n<think>\\n\\n</think>\\n\\n' + content }}
        {%- endif %}
        {%- if message.tool_calls and message.tool_calls is iterable and message.tool_calls is not mapping %}
            {%- for tool_call in message.tool_calls %}
                {%- if tool_call.function is defined %}
                    {%- set tool_call = tool_call.function %}
                {%- endif %}
                {%- if loop.first %}
                    {%- if content|trim %}
                        {{- '\\n\\n<tool_call>\\n<function=' + tool_call.name + '>\\n' }}
                    {%- else %}
                        {{- '<tool_call>\\n<function=' + tool_call.name + '>\\n' }}
                    {%- endif %}
                {%- else %}
                    {{- '\\n<tool_call>\\n<function=' + tool_call.name + '>\\n' }}
                {%- endif %}
                {%- if tool_call.arguments is defined %}
                    {%- for args_name, args_value in tool_call.arguments|items %}
                        {{- '<parameter=' + args_name + '>\\n' }}
                        {%- set args_value = args_value | tojson | safe if args_value is mapping or (args_value is sequence and args_value is not string) else args_value | string %}
                        {{- args_value }}
                        {{- '\\n</parameter>\\n' }}
                    {%- endfor %}
                {%- endif %}
                {{- '</function>\\n</tool_call>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|im_end|>\\n' }}
    {%- elif message.role == "tool" %}
        {%- if loop.previtem and loop.previtem.role != "tool" %}
            {{- '<|im_start|>user' }}
        {%- endif %}
        {{- '\\n<tool_response>\\n' }}
        {{- content }}
        {{- '\\n</tool_response>' }}
        {%- if not loop.last and loop.nextitem.role != "tool" %}
            {{- '<|im_end|>\\n' }}
        {%- elif loop.last %}
            {{- '<|im_end|>\\n' }}
        {%- endif %}
    {%- else %}
        {{- raise_exception('Unexpected message role.') }}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\\n' }}
    {%- if enable_thinking is defined and enable_thinking is true %}
        {{- '<think>\\n' }}
    {%- else %}
        {{- '<think>\\n\\n</think>\\n\\n' }}
        {%- if use_tts_template is defined and use_tts_template %}
            {{- '<|tts_bos|>' }}
        {%- endif %}
    {%- endif %}
{%- endif %}"""


def _raise_exception(message: str) -> str:
    raise jinja2.exceptions.TemplateError(message)


def _make_env() -> ImmutableSandboxedEnvironment:
    # Matches HuggingFace transformers & llama.cpp minja parser options
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=False,
    )
    env.globals["raise_exception"] = _raise_exception
    return env


def _load_official_source() -> str:
    override = os.environ.get("MINICPMO55_OFFICIAL_TEMPLATE", "").strip()
    if override:
        return Path(override).read_text(encoding="utf-8")
    return OFFICIAL_CHAT_TEMPLATE


SAMPLE_WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "days": {"type": "integer", "description": "Forecast horizon"},
            },
            "required": ["city"],
        },
    },
}

SAMPLE_ALARM_TOOL = {
    "type": "function",
    "function": {
        "name": "set_alarm",
        "description": "Set an alarm.",
        "parameters": {
            "type": "object",
            "properties": {
                "time": {"type": "string"},
                "items": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["time"],
        },
    },
}


class MiniCPMo55ChatTemplateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not TEMPLATE_PATH.is_file():
            raise AssertionError(f"Missing chat template file: {TEMPLATE_PATH}")
        cls.env = _make_env()
        cls.candidate_src = TEMPLATE_PATH.read_text(encoding="utf-8")
        cls.official_src = _load_official_source()
        cls.candidate = cls.env.from_string(cls.candidate_src)
        cls.official = cls.env.from_string(cls.official_src)

    def render_candidate(self, **kwargs: Any) -> str:
        return self.candidate.render(**kwargs)

    def render_official(self, *, strip_listen: bool = True, **kwargs: Any) -> str:
        out = self.official.render(**kwargs)
        # Upstream MiniCPMOProcessor._convert removes <|listen|> tokens post-template.
        if strip_listen:
            out = out.replace("<|listen|>", "")
        return out

    def assert_parity(self, **kwargs: Any) -> str:
        got = self.render_candidate(**kwargs)
        expected = self.render_official(**kwargs)
        self.assertEqual(got, expected)
        return got

    # ------------------------------------------------------------------
    # 1. enable_thinking & add_generation_prompt branches
    # ------------------------------------------------------------------

    def test_enable_thinking_false_true_and_default(self) -> None:
        msgs = [{"role": "user", "content": "Hello MiniCPM-o 5.5!"}]

        out_default = self.assert_parity(messages=msgs, add_generation_prompt=True)
        self.assertTrue(
            out_default.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        )

        out_false = self.assert_parity(
            messages=msgs, add_generation_prompt=True, enable_thinking=False
        )
        self.assertEqual(out_false, out_default)

        out_true = self.assert_parity(
            messages=msgs, add_generation_prompt=True, enable_thinking=True
        )
        self.assertTrue(out_true.endswith("<|im_start|>assistant\n<think>\n"))

        out_no_gen = self.assert_parity(
            messages=msgs, add_generation_prompt=False, enable_thinking=True
        )
        self.assertEqual(out_no_gen, "<|im_start|>user\nHello MiniCPM-o 5.5!<|im_end|>\n")

    # ------------------------------------------------------------------
    # 2. use_tts_template (<|tts_bos|>) branches
    # ------------------------------------------------------------------

    def test_use_tts_template_branches(self) -> None:
        msgs = [{"role": "user", "content": "Read this aloud."}]

        out_tts_on = self.assert_parity(
            messages=msgs,
            add_generation_prompt=True,
            enable_thinking=False,
            use_tts_template=True,
        )
        self.assertTrue(
            out_tts_on.endswith(
                "<|im_start|>assistant\n<think>\n\n</think>\n\n<|tts_bos|>"
            )
        )

        out_tts_default_think = self.assert_parity(
            messages=msgs,
            add_generation_prompt=True,
            use_tts_template=True,
        )
        self.assertEqual(out_tts_default_think, out_tts_on)

        out_tts_off = self.assert_parity(
            messages=msgs,
            add_generation_prompt=True,
            enable_thinking=False,
            use_tts_template=False,
        )
        self.assertFalse(out_tts_off.endswith("<|tts_bos|>"))

        # When thinking is enabled, generation starts inside <think>\n (no premature <|tts_bos|>)
        out_think_with_tts = self.assert_parity(
            messages=msgs,
            add_generation_prompt=True,
            enable_thinking=True,
            use_tts_template=True,
        )
        self.assertTrue(out_think_with_tts.endswith("<|im_start|>assistant\n<think>\n"))
        self.assertNotIn("<|tts_bos|>", out_think_with_tts)

    # ------------------------------------------------------------------
    # 3. System prompt & multi-turn reasoning history branches
    # ------------------------------------------------------------------

    def test_system_prompt_and_voice_clone_audio_system(self) -> None:
        msgs = [
            {"role": "system", "content": "  You are an omni assistant.  "},
            {"role": "user", "content": "Hi"},
        ]
        out = self.assert_parity(messages=msgs, add_generation_prompt=True)
        self.assertTrue(
            out.startswith("<|im_start|>system\nYou are an omni assistant.<|im_end|>\n")
        )

        # Voice cloning puts reference audio inside the system message
        vc_msgs = [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "Clone this voice:"},
                    {"type": "audio", "audio": "ref.wav"},
                ],
            },
            {"role": "user", "content": "Good morning"},
        ]
        out_vc = self.assert_parity(
            messages=vc_msgs, add_generation_prompt=True, use_tts_template=True
        )
        self.assertIn(
            "<|im_start|>system\nClone this voice:\n<audio>./</audio><|im_end|>\n",
            out_vc,
        )

    def test_reasoning_history_retention_and_inline_think_parsing(self) -> None:
        # Prior turn reasoning (before last_query_index) is collapsed, while
        # reasoning after last_query_index (inside active tool loop) is kept.
        msgs = [
            {"role": "user", "content": "First question"},
            {
                "role": "assistant",
                "reasoning_content": "Old reasoning that should be collapsed",
                "content": "First answer",
            },
            {"role": "user", "content": "Check weather in Beijing"},
            {
                "role": "assistant",
                "content": "<think>\nNeed to call get_weather\n</think>\n\nChecking now.",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": {"city": "Beijing"},
                        },
                    }
                ],
            },
            {"role": "tool", "content": '{"temp_c": 24}'},
        ]
        out = self.assert_parity(
            messages=msgs,
            tools=[SAMPLE_WEATHER_TOOL],
            add_generation_prompt=True,
            enable_thinking=True,
        )
        self.assertNotIn("Old reasoning that should be collapsed", out)
        self.assertIn(
            "<|im_start|>assistant\n<think>\n\n</think>\n\nFirst answer<|im_end|>\n",
            out,
        )
        self.assertIn(
            "<|im_start|>assistant\n<think>\nNeed to call get_weather\n</think>\n\nChecking now.\n\n<tool_call>",
            out,
        )

    # ------------------------------------------------------------------
    # 4. Tools, tool_calls, and role == "tool" (<tool_response>) branches
    # ------------------------------------------------------------------

    def test_tools_with_and_without_system_message(self) -> None:
        user_only = [{"role": "user", "content": "What is the weather?"}]
        out_no_sys = self.assert_parity(
            messages=user_only,
            tools=[SAMPLE_WEATHER_TOOL, SAMPLE_ALARM_TOOL],
            add_generation_prompt=True,
        )
        self.assertIn("<tools>\n", out_no_sys)
        self.assertIn('"name": "get_weather"', out_no_sys)
        self.assertIn('"name": "set_alarm"', out_no_sys)
        self.assertIn("</IMPORTANT><|im_end|>\n", out_no_sys)

        with_sys = [
            {"role": "system", "content": "Always answer concisely."},
            {"role": "user", "content": "What is the weather?"},
        ]
        out_sys = self.assert_parity(
            messages=with_sys,
            tools=[SAMPLE_WEATHER_TOOL],
            add_generation_prompt=True,
        )
        self.assertIn("</IMPORTANT>\n\nAlways answer concisely.<|im_end|>\n", out_sys)

        with_blank_sys = [
            {"role": "system", "content": "   "},
            {"role": "user", "content": "What is the weather?"},
        ]
        out_blank_sys = self.assert_parity(
            messages=with_blank_sys,
            tools=[SAMPLE_WEATHER_TOOL],
            add_generation_prompt=True,
        )
        self.assertIn("</IMPORTANT><|im_end|>\n", out_blank_sys)

        # Empty tools list behaves identically to no tools
        out_empty_tools = self.assert_parity(
            messages=user_only, tools=[], add_generation_prompt=True
        )
        self.assertNotIn("<tools>", out_empty_tools)

    def test_parallel_tool_calls_argument_types_and_grouped_tool_responses(self) -> None:
        msgs = [
            {"role": "user", "content": "Check weather and set an alarm."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": {
                                "city": "Shanghai",
                                "days": 3,
                                "meta": {"unit": "celsius", "hourly": True},
                                "note": "line 1\nline 2",
                            },
                        },
                    },
                    {
                        # Flat tool_call dict without outer "function" wrapper,
                        # plus a parameter named "items" (tests |items filter safety).
                        "name": "set_alarm",
                        "arguments": {
                            "time": "07:30",
                            "items": ["wake", "stretch"],
                        },
                    },
                ],
            },
            {"role": "tool", "content": '{"city": "Shanghai", "temp": 26}'},
            {"role": "tool", "content": '{"alarm_id": "alm_42", "ok": true}'},
        ]
        out = self.assert_parity(
            messages=msgs,
            tools=[SAMPLE_WEATHER_TOOL, SAMPLE_ALARM_TOOL],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        # Empty assistant content -> first <tool_call> immediately follows </think>\n\n
        self.assertIn(
            "<think>\n\n</think>\n\n<tool_call>\n<function=get_weather>\n", out
        )
        # Complex dict & list values serialized as JSON, strings/ints rendered cleanly
        self.assertIn("<parameter=city>\nShanghai\n</parameter>\n", out)
        self.assertIn("<parameter=days>\n3\n</parameter>\n", out)
        self.assertIn(
            '<parameter=meta>\n{"hourly": true, "unit": "celsius"}\n</parameter>\n',
            out,
        )
        self.assertIn("<parameter=note>\nline 1\nline 2\n</parameter>\n", out)
        self.assertIn(
            '</function>\n</tool_call>\n<tool_call>\n<function=set_alarm>\n', out
        )
        self.assertIn('<parameter=items>\n["wake", "stretch"]\n</parameter>\n', out)
        # Consecutive role == "tool" messages grouped inside a single <|im_start|>user turn
        self.assertIn(
            "<|im_start|>user\n"
            '<tool_response>\n{"city": "Shanghai", "temp": 26}\n</tool_response>\n'
            '<tool_response>\n{"alarm_id": "alm_42", "ok": true}\n</tool_response>'
            "<|im_end|>\n",
            out,
        )

    def test_prewrapped_user_tool_response_preserves_last_query_index(self) -> None:
        msgs = [
            {"role": "user", "content": "Solve using tool"},
            {
                "role": "assistant",
                "reasoning_content": "Step 1 thought",
                "content": "",
                "tool_calls": [{"name": "ping", "arguments": {}}],
            },
            {"role": "user", "content": "<tool_response>\npong\n</tool_response>"},
            {
                "role": "assistant",
                "reasoning_content": "Step 2 thought",
                "content": "Done",
            },
        ]
        out = self.assert_parity(messages=msgs, add_generation_prompt=False)
        self.assertIn("<think>\nStep 1 thought\n</think>", out)
        self.assertIn("<think>\nStep 2 thought\n</think>", out)

    def test_null_tool_call_arguments_handled_safely(self) -> None:
        msgs = [
            {"role": "user", "content": "Ping"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"type": "function", "function": {"name": "ping", "arguments": None}}
                ],
            },
        ]
        out = self.render_candidate(messages=msgs, add_generation_prompt=False)
        self.assertIn(
            "<tool_call>\n<function=ping>\n</function>\n</tool_call><|im_end|>\n",
            out,
        )

    # ------------------------------------------------------------------
    # 5. Image, Audio, and llama.cpp media_marker multimodal turns
    # ------------------------------------------------------------------

    def test_image_and_audio_content_variants(self) -> None:
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"image": "frame2.png"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                    {"type": "audio"},
                    {"audio_url": "clip.wav"},
                    {"type": "input_audio", "input_audio": {"data": "AA==", "format": "wav"}},
                    {"type": "text", "text": "Compare the frames and audio."},
                ],
            }
        ]
        out = self.assert_parity(
            messages=msgs,
            add_generation_prompt=True,
            enable_thinking=False,
            use_tts_template=True,
        )
        expected_body = (
            "(<image>./</image>)\n"
            "(<image>./</image>)\n"
            "(<image>./</image>)\n"
            "<audio>./</audio>\n"
            "<audio>./</audio>\n"
            "<audio>./</audio>\n"
            "Compare the frames and audio."
        )
        self.assertIn(f"<|im_start|>user\n{expected_body}<|im_end|>\n", out)

    def test_llamacpp_mtmd_media_marker_passthrough(self) -> None:
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "media_marker", "text": "<__media__>"},
                    {"type": "text", "text": "Describe this image."},
                ],
            }
        ]
        out = self.assert_parity(messages=msgs, add_generation_prompt=True)
        self.assertIn("<|im_start|>user\n<__media__>\nDescribe this image.<|im_end|>\n", out)

    # ------------------------------------------------------------------
    # 6. <|listen|> stripping branches
    # ------------------------------------------------------------------

    def test_listen_token_stripping_across_all_roles(self) -> None:
        msgs = [
            {"role": "system", "content": "Be helpful.<|listen|>"},
            {
                "role": "user",
                "content": [
                    {"type": "audio"},
                    {"type": "text", "text": "<|listen|>Hello<|listen|><|listen|> there!"},
                ],
            },
            {
                "role": "assistant",
                "reasoning_content": "<|listen|>Thinking silently<|listen|>",
                "content": "<|listen|> calling tool<|listen|>",
                "tool_calls": [
                    {"name": "get_weather", "arguments": {"city": "Beijing"}}
                ],
            },
            {"role": "tool", "content": '{"ok": true}<|listen|>'},
            {
                "role": "assistant",
                "content": "<think>\n<|listen|>Second thought\n</think>\n\n<|listen|>All set!",
            },
        ]
        out = self.render_candidate(
            messages=msgs,
            tools=[SAMPLE_WEATHER_TOOL],
            add_generation_prompt=True,
            enable_thinking=False,
            use_tts_template=True,
        )
        self.assertNotIn("<|listen|>", out)
        # Verify exact match against official template + processor <|listen|> removal
        clean_msgs = [
            {"role": "system", "content": "Be helpful."},
            {
                "role": "user",
                "content": [
                    {"type": "audio"},
                    {"type": "text", "text": "Hello there!"},
                ],
            },
            {
                "role": "assistant",
                "reasoning_content": "Thinking silently",
                "content": "calling tool",
                "tool_calls": [
                    {"name": "get_weather", "arguments": {"city": "Beijing"}}
                ],
            },
            {"role": "tool", "content": '{"ok": true}'},
            {
                "role": "assistant",
                "content": "<think>\nSecond thought\n</think>\n\nAll set!",
            },
        ]
        expected = self.render_official(
            messages=clean_msgs,
            tools=[SAMPLE_WEATHER_TOOL],
            add_generation_prompt=True,
            enable_thinking=False,
            use_tts_template=True,
        )
        self.assertEqual(out, expected)

    def test_pure_listen_assistant_turn_leaves_no_spurious_blank_lines(self) -> None:
        msgs = [
            {"role": "user", "content": "Are you listening?"},
            {
                "role": "assistant",
                "content": "<|listen|>",
                "tool_calls": [{"name": "get_weather", "arguments": {"city": "Rome"}}],
            },
        ]
        out = self.render_candidate(messages=msgs, add_generation_prompt=False)
        self.assertNotIn("<|listen|>", out)
        self.assertIn(
            "<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n<function=get_weather>\n",
            out,
        )

    # ------------------------------------------------------------------
    # 7. Validation errors & llama.cpp single-message formatting support
    # ------------------------------------------------------------------

    def test_error_branches_match_official(self) -> None:
        error_cases = [
            ({"messages": []}, "No messages provided."),
            (
                {
                    "messages": [
                        {"role": "system", "content": [{"type": "image"}]},
                        {"role": "user", "content": "Hi"},
                    ]
                },
                "System message cannot contain images.",
            ),
            (
                {
                    "messages": [
                        {"role": "user", "content": [{"type": "video", "video": "a.mp4"}]}
                    ]
                },
                "Videos are expanded into frames",
            ),
            (
                {
                    "messages": [
                        {"role": "user", "content": "Hi"},
                        {"role": "system", "content": "Late system"},
                    ]
                },
                "System message must be at the beginning.",
            ),
            (
                {"messages": [{"role": "user", "content": "Hi"}, {"role": "unknown", "content": "x"}]},
                "Unexpected message role.",
            ),
            (
                {"messages": [{"role": "user", "content": [{"unexpected_key": 1}]}]},
                "Unexpected item type in content.",
            ),
            (
                {"messages": [{"role": "user", "content": 12345}]},
                "Unexpected content type.",
            ),
        ]
        for kwargs, expected_substr in error_cases:
            with self.subTest(expected_substr=expected_substr):
                with self.assertRaises(jinja2.exceptions.TemplateError) as ctx_cand:
                    self.render_candidate(**kwargs)
                with self.assertRaises(jinja2.exceptions.TemplateError) as ctx_off:
                    self.render_official(**kwargs)
                self.assertIn(expected_substr, str(ctx_cand.exception))
                self.assertIn(expected_substr, str(ctx_off.exception))

    def test_system_only_prefix_for_llamacpp_format_single(self) -> None:
        # llama-mtmd-cli evaluates system prompt first via common_chat_format_single
        # with add_generation_prompt=False before any user message is pushed.
        out = self.render_candidate(
            messages=[{"role": "system", "content": "System prefix"}],
            add_generation_prompt=False,
        )
        self.assertEqual(out, "<|im_start|>system\nSystem prefix<|im_end|>\n")

    # ------------------------------------------------------------------
    # 8. Static minja / common-jinja compatibility invariants
    # ------------------------------------------------------------------

    def test_minja_and_common_jinja_compatibility_invariants(self) -> None:
        src = self.candidate_src
        # vendor/minja throws on `is undefined` (must use `is not defined`)
        self.assertIsNone(
            re.search(r"\bis\s+(?:not\s+)?undefined\b", src),
            "minja does not implement `is undefined`; use `is not defined`",
        )
        # vendor/minja implements `.replace(...)` method on strings, not `| replace(...)` filter
        self.assertIsNone(
            re.search(r"\|\s*replace\s*\(", src),
            "minja does not implement `| replace()` filter; use `.replace()` method",
        )
        # vendor/minja `tojson` only takes `(value, indent)`, no `ensure_ascii` kwarg
        self.assertNotIn("ensure_ascii", src)
        # vendor/minja MacroNode runs in shared macro_context; macro must not shadow outer `ns` or `content`
        macro_match = re.search(
            r"\{%-?\s*macro\s+render_content\b.*?\{%-?\s*endmacro\s*-?%\}",
            src,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(macro_match)
        macro_body = macro_match.group(0)
        self.assertIsNone(re.search(r"\bset\s+ns\b", macro_body))
        self.assertIsNone(re.search(r"\bset\s+content\b", macro_body))


def main() -> int:
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument(
        "--official-template",
        default="",
        help="Optional path to upstream chat_template.jinja for cross-checking.",
    )
    args, remaining = parser.parse_known_args()
    if args.official_template:
        os.environ["MINICPMO55_OFFICIAL_TEMPLATE"] = args.official_template
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(MiniCPMo55ChatTemplateTest)
    runner = unittest.TextTestRunner(verbosity=2 if "-v" in remaining else 1)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
