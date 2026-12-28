"""`cache: "auto"`: the usage is counted from the prompt, each protocol in its vendor's way."""

from __future__ import annotations

import json
from typing import Any

import httpx

from stuntllm.core import jsonio
from stuntllm.core.plan import CacheStyle, PromptPart
from stuntllm.protocols.base import IncomingRequest
from stuntllm.protocols.bedrock_converse.codec import BedrockConverseCodec
from stuntllm.protocols.openai_chat.codec import OpenAIChatCodec
from stuntllm.protocols.openai_responses.codec import OpenAIResponsesCodec

LONG = "x" * 8000
MARK = '[[stuntllm:{"cache": "auto", "output": 20}]]'
BREAKPOINT = {"cache_control": {"type": "ephemeral"}}


def incoming(codec: Any, body: dict[str, Any], path: str) -> Any:

    route = next(r for r in codec.routes() if r.path == path)
    headers = (
        (
            "authorization",
            "AWS4-HMAC-SHA256 Credential=AKIATEST/20261210/us-east-1/bedrock/aws4_request, "
            "SignedHeaders=host, Signature=" + "a1" * 32,
        ),
    )
    return IncomingRequest(
        "POST",
        route.path,
        route.operation,
        {"modelId": "m"},
        (),
        headers,
        json.dumps(body).encode(),
    )


def parts_of(codec: Any, body: dict[str, Any], path: str) -> Any:
    return codec.parse(incoming(codec, body, path))


# --- how each protocol reads its prompt ---


def test_anthropic_reads_the_prompt_in_breakpoint_blocks() -> None:
    body = {
        "model": "m",
        "tools": [{"name": "f", "input_schema": {}, **BREAKPOINT}],
        "system": [{"type": "text", "text": LONG, **BREAKPOINT}],
        "messages": [
            {"role": "user", "content": "a string"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "b"},
                    {"type": "text", "text": "c", **BREAKPOINT},
                ],
            },
        ],
    }
    description = parts_of(anthropic_codec(), body, "/v1/messages")
    assert description.cache_style is CacheStyle.BREAKPOINTS
    assert [part.breakpoint for part in description.prompt] == [True, True, False, False, True]
    assert "cache_control" not in description.prompt[0].text
    assert description.prompt[1].text == jsonio.canonical({"type": "text", "text": LONG})


def anthropic_codec() -> Any:
    from stuntllm.protocols.anthropic_messages.codec import AnthropicMessagesCodec

    return AnthropicMessagesCodec()


def test_chat_reads_the_prompt_as_one_prefix() -> None:
    body = {
        "model": "m",
        "tools": [{"type": "function"}],
        "messages": [{"role": "user", "content": "hi"}],
    }
    description = parts_of(OpenAIChatCodec(), body, "/v1/chat/completions")
    assert description.cache_style is CacheStyle.PREFIX
    assert description.prompt == (
        PromptPart(text=jsonio.canonical([body["tools"], body["messages"]])),
    )


def test_responses_reads_the_prompt_as_one_prefix() -> None:
    body = {"model": "m", "instructions": "Be terse.", "input": "hi"}
    description = parts_of(OpenAIResponsesCodec(), body, "/v1/responses")
    assert description.cache_style is CacheStyle.PREFIX
    expected = jsonio.canonical([[], "Be terse.", [{"role": "user", "content": "hi"}]])
    assert description.prompt == (PromptPart(text=expected),)


def test_converse_reads_cache_points_as_breakpoints() -> None:
    body = {
        "toolConfig": {"tools": [{"toolSpec": {"name": "f"}, "cachePoint": {"type": "default"}}]},
        "system": [{"text": LONG}, {"text": "s2", "cachePoint": {"type": "default"}}],
        "messages": [
            {
                "role": "user",
                "content": [{"text": "a"}, {"text": "b"}, {"cachePoint": {"type": "default"}}],
            }
        ],
    }
    description = parts_of(BedrockConverseCodec(), body, "/model/{modelId}/converse")
    assert description.cache_style is CacheStyle.BREAKPOINTS
    assert [part.breakpoint for part in description.prompt] == [True, False, True, False, True]
    assert len(description.prompt) == 5


# --- over the server ---


def anthropic_body(turns: list[str]) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [{"role": "user", "content": [{"type": "text", "text": LONG}]}]
    messages += [
        {"role": "user", "content": [{"type": "text", "text": f"{turn} {MARK}", **BREAKPOINT}]}
        for turn in turns
    ]
    return {
        "model": "m",
        "max_tokens": 16,
        "system": [{"type": "text", "text": "You are terse."}],
        "messages": messages,
    }


def test_an_anthropic_breakpoint_is_written_then_read(http: httpx.Client) -> None:
    first = http.post("/v1/messages", json=anthropic_body(["first"])).json()["usage"]
    assert first["cache_creation_input_tokens"] > 1000
    assert first["cache_read_input_tokens"] == 0
    assert first["output_tokens"] == 20

    second = http.post("/dep-1/v1/messages", json=anthropic_body(["first"])).json()["usage"]
    assert second["cache_read_input_tokens"] == 0, "another label has its own cache"

    third = http.post("/v1/messages", json=anthropic_body(["first", "second"])).json()["usage"]
    assert third["cache_read_input_tokens"] == first["cache_creation_input_tokens"]
    assert third["cache_creation_input_tokens"] > 0
    assert third["output_tokens"] == 20


def tool_loop_body(user: Any, result: Any, *later: dict[str, Any]) -> dict[str, Any]:
    """A tool loop: the user's text and one tool result, each in the shape the test gives it."""
    call = {"type": "tool_use", "id": "toolu_1", "name": "ls", "input": {}}
    answer = {"type": "tool_result", "tool_use_id": "toolu_1", "content": result}
    return {
        "model": "m",
        "max_tokens": 16,
        "tools": [{"name": "ls", "input_schema": {"type": "object"}}],
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": [call]},
            {"role": "user", "content": [answer if later else {**answer, **BREAKPOINT}]},
            *later,
        ],
    }


def test_a_tool_result_that_changes_shape_is_not_read_back(http: httpx.Client) -> None:
    """A string and a list of one text block are one content in a message, two in a tool result.

    A client or a gateway that sends a result as a list while it is marked, and as a string on
    the next turn, breaks its own prefix there.
    """
    as_list = [{"type": "text", "text": "file1"}]
    user_list = [{"type": "text", "text": LONG}]
    later = (
        {"role": "assistant", "content": "One file."},
        {"role": "user", "content": [{"type": "text", "text": "Thanks.", **BREAKPOINT}]},
    )

    headers = {"x-stuntllm": "cache=auto"}

    def read_by_next_turn(first: dict[str, Any], second: dict[str, Any]) -> tuple[int, int]:
        http.post("/stuntllm/reset")
        wrote = http.post("/v1/messages", json=first, headers=headers).json()["usage"]
        read = http.post("/v1/messages", json=second, headers=headers).json()["usage"]
        return wrote["cache_creation_input_tokens"], read["cache_read_input_tokens"]

    for shape in ("file1", as_list):
        wrote, read = read_by_next_turn(
            tool_loop_body(LONG, shape), tool_loop_body(user_list, shape, *later)
        )
        assert read == wrote > 2000, "the user's text has changed shape, the result has not"

    for before, after in ((as_list, "file1"), ("file1", as_list)):
        wrote, read = read_by_next_turn(
            tool_loop_body(LONG, before), tool_loop_body(LONG, after, *later)
        )
        assert wrote > 2000
        assert read == 0


def test_an_openai_prefix_is_read_by_the_next_request(http: httpx.Client) -> None:
    def body(turn: str) -> dict[str, Any]:
        return {
            "model": "m",
            "messages": [
                {"role": "system", "content": LONG},
                {"role": "user", "content": f"{turn} {MARK}"},
            ],
        }

    first = http.post("/v1/chat/completions", json=body("first")).json()["usage"]
    assert first["prompt_tokens_details"]["cached_tokens"] == 0
    assert first["prompt_tokens"] > 2000
    second = http.post("/v1/chat/completions", json=body("second")).json()["usage"]
    cached = second["prompt_tokens_details"]["cached_tokens"]
    assert cached % 128 == 0
    assert 1024 <= cached <= second["prompt_tokens"]

    responses = http.post("/v1/responses", json={"model": "m", "input": f"first {MARK}"}).json()
    assert responses["usage"]["input_tokens_details"]["cached_tokens"] == 0


def test_a_prompt_is_cached_only_by_an_answered_request(http: httpx.Client) -> None:
    faulted = MARK.replace('{"cache": "auto", "output": 20}', '{"cache": "auto", "fault": "500"}')
    body = anthropic_body(["first"])
    body["messages"][-1]["content"][0]["text"] = f"first {faulted}"
    assert http.post("/v1/messages", json=body).status_code == 500

    answered = http.post("/v1/messages", json=anthic_body_with(["first"])).json()["usage"]
    assert answered["cache_read_input_tokens"] == 0, "the error did not write the cache"
    assert answered["cache_creation_input_tokens"] > 1000


def anthic_body_with(turns: list[str]) -> dict[str, Any]:
    return anthropic_body(turns)


def test_count_tokens_counts_the_whole_prompt_with_cache_auto(http: httpx.Client) -> None:
    body = anthropic_body(["first"])
    # the count request is a Messages request without an answer's shape: no `max_tokens`
    count_of = {key: value for key, value in body.items() if key != "max_tokens"}
    counted = http.post("/v1/messages/count_tokens", json=count_of).json()["input_tokens"]
    message = http.post("/v1/messages/count_tokens", json=count_of).json()["input_tokens"]
    assert counted == message
    assert counted > 2000


def test_reset_forgets_the_cache(http: httpx.Client) -> None:
    http.post("/v1/messages", json=anthropic_body(["first"]))
    read = http.post("/v1/messages", json=anthropic_body(["first", "second"])).json()["usage"]
    assert read["cache_read_input_tokens"] > 0
    http.post("/stuntllm/reset")
    again = http.post("/v1/messages", json=anthropic_body(["first", "second"])).json()["usage"]
    assert again["cache_read_input_tokens"] == 0
