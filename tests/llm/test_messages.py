"""``normalize_chat_messages`` and its use by ``LiteLLM``: strict chat templates (Mistral on
LM Studio) refuse consecutive same-role messages."""

from __future__ import annotations

import jaz
from jaz.hooks import ReturnType
from jaz.llm import LiteLLM, MockLLM
from jaz.llm._messages import normalize_chat_messages


def roles(messages):
    return [m["role"] for m in messages]


def test_multiple_system_messages_merge_into_one_leading_message():
    out = normalize_chat_messages(
        [
            {"role": "system", "content": "a"},
            {"role": "system", "content": "b"},
            {"role": "user", "content": "u"},
            {"role": "system", "content": "late"},
        ]
    )
    assert roles(out) == ["system", "user"]
    assert out[0]["content"] == "a\n\nb\n\nlate"


def test_consecutive_user_messages_merge():
    out = normalize_chat_messages(
        [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "task"},
            {"role": "user", "content": "<return_type>str</return_type>"},
        ]
    )
    assert roles(out) == ["system", "user"]
    assert out[1]["content"] == "task\n\n<return_type>str</return_type>"


def test_consecutive_plain_assistant_messages_merge():
    out = normalize_chat_messages(
        [
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "one"},
            {"role": "assistant", "content": "two"},
            {"role": "user", "content": "v"},
        ]
    )
    assert roles(out) == ["user", "assistant", "user"]
    assert out[1]["content"] == "one\n\ntwo"


def test_alternating_conversation_is_unchanged():
    msgs = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "a"},
        {"role": "user", "content": "v"},
    ]
    assert normalize_chat_messages(msgs) == msgs


def test_list_of_parts_content_is_merged_and_strings_mix_with_parts():
    img = {"type": "image_url", "image_url": {"url": "data:..."}}
    out = normalize_chat_messages(
        [
            {"role": "user", "content": [{"type": "text", "text": "look"}, img]},
            {"role": "user", "content": "and answer"},
            {"role": "user", "content": [{"type": "text", "text": "please"}]},
        ]
    )
    assert roles(out) == ["user"]
    assert out[0]["content"] == [
        {"type": "text", "text": "look"},
        img,
        {"type": "text", "text": "\n\n"},
        {"type": "text", "text": "and answer"},
        {"type": "text", "text": "\n\n"},
        {"type": "text", "text": "please"},
    ]


def test_tool_calls_and_tool_results_are_preserved_and_break_runs():
    call = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "f", "arguments": "{}"},
            }
        ],
    }
    result = {"role": "tool", "tool_call_id": "c1", "content": "42"}
    msgs = [
        {"role": "user", "content": "u"},
        call,
        result,
        {"role": "assistant", "content": "done"},
        {"role": "assistant", "content": "really done"},
        {"role": "user", "content": "next"},
        {"role": "user", "content": "next again"},
    ]
    out = normalize_chat_messages(msgs)
    assert roles(out) == ["user", "assistant", "tool", "assistant", "user"]
    assert out[1] is call and out[2] is result
    assert out[3]["content"] == "done\n\nreally done"
    assert out[4]["content"] == "next\n\nnext again"


def test_assistant_with_tool_calls_is_not_merged_with_a_plain_assistant_before_it():
    call = {"role": "assistant", "content": "calling", "tool_calls": [{"id": "x"}]}
    out = normalize_chat_messages([{"role": "assistant", "content": "plain"}, call])
    assert len(out) == 2 and out[1] is call


def test_input_is_not_mutated():
    msgs = [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]
    snapshot = [dict(m) for m in msgs]
    normalize_chat_messages(msgs)
    assert msgs == snapshot


def test_empty_and_non_mapping_entries_survive():
    assert normalize_chat_messages([]) == []
    out = normalize_chat_messages(["odd", {"role": "user", "content": "u"}])
    assert out[0] == "odd"


def _agent_first_turn_messages() -> list:
    seen = []

    def fn(messages):
        seen.append(messages)
        return "return 'ok'"

    with jaz.ConfigOverride(llm=MockLLM(fn)):
        jaz.invoke(ReturnType(str), task="write a script", spec="x")
    return [dict(m) for m in seen[0]]


def test_agent_first_turn_really_has_two_consecutive_user_messages():
    # The three messages LM Studio logged for the failing agent-mode run.
    msgs = _agent_first_turn_messages()
    assert roles(msgs) == ["system", "user", "user"]
    assert "<return_type>" in msgs[2]["content"]


def test_litellm_sends_the_normalized_agent_sequence(monkeypatch):
    msgs = _agent_first_turn_messages()
    llm = LiteLLM(model="openai/some-model", api_base="http://localhost:1234/v1")
    sent = llm._build_params(msgs)["messages"]
    assert roles(sent) == ["system", "user"]
    assert msgs[1]["content"] in sent[1]["content"]
    assert "<return_type>" in sent[1]["content"]
    # ...and the caller's list is untouched.
    assert roles(msgs) == ["system", "user", "user"]


def test_litellm_normalization_can_be_turned_off():
    msgs = _agent_first_turn_messages()
    llm = LiteLLM(model="openai/some-model", normalize_messages=False)
    assert roles(llm._build_params(msgs)["messages"]) == ["system", "user", "user"]


def test_anthropic_cache_breakpoint_still_applies_after_normalization():
    llm = LiteLLM(model="anthropic/claude-sonnet-4-5")
    msgs = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a"},
        {"role": "user", "content": "obs"},
    ]
    sent = llm._build_params(msgs)["messages"]
    assert roles(sent) == ["system", "user", "assistant", "user"]
