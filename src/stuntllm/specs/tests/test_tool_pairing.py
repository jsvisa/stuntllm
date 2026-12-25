"""Tool calls and their results must pair up, as the real APIs hold them to."""

from __future__ import annotations

from typing import Any

import pytest

from stuntllm.specs import anthropic_messages, bedrock_converse, tool_pairing

USE_ERROR = (
    "messages.1: `tool_use` ids were found without `tool_result` blocks immediately after: "
    "{ids}. Each `tool_use` block must have a corresponding `tool_result` block in the next "
    "message."
)
UNEXPECTED = (
    "messages.{at}.content.{block}: unexpected `tool_use_id` found in `tool_result` blocks: "
    "{id}. Each `tool_result` block must have a corresponding `tool_use` block in the previous "
    "message."
)
DUPLICATE = (
    "messages.2.content.1: each tool_use must have a single result. Found multiple "
    "`tool_result` blocks with id: a"
)

ASK = {"role": "user", "content": "go"}
TEXT = {"type": "text", "text": "and"}


def use(*ids: str) -> dict[str, Any]:
    blocks = [{"type": "tool_use", "id": i, "name": "f", "input": {}} for i in ids]
    return {"role": "assistant", "content": blocks}


def result(identifier: str, **extra: Any) -> dict[str, Any]:
    return {"type": "tool_result", "tool_use_id": identifier, **extra}


def user(*blocks: dict[str, Any]) -> dict[str, Any]:
    return {"role": "user", "content": list(blocks)}


SERVER_CALL = {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {}}
SERVER_RESULT = {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []}
MCP_CALL = {"type": "mcp_tool_use", "id": "mcp_1", "name": "f", "server_name": "s", "input": {}}
MCP_RESULT = {"type": "mcp_tool_result", "tool_use_id": "mcp_1", "content": []}

TAKEN = {
    "one call": [ASK, use("a"), user(result("a"))],
    "parallel calls in any order": [ASK, use("a", "b"), user(result("b"), result("a"), TEXT)],
    "results across consecutive user messages": [
        ASK,
        use("a", "b"),
        user(result("a")),
        user(result("b")),
    ],
    "calls across consecutive assistant messages": [
        ASK,
        use("a"),
        use("b"),
        user(result("a"), result("b")),
    ],
    "a system message after the results": [
        ASK,
        use("a"),
        user(result("a")),
        {"role": "system", "content": "be brief"},
    ],
    "a trailing tool_use": [ASK, use("a")],
    "server tool blocks": [
        ASK,
        {"role": "assistant", "content": [SERVER_CALL, SERVER_RESULT, MCP_CALL, MCP_RESULT]},
        ASK,
    ],
    "a server call pending beside a client call": [
        ASK,
        {"role": "assistant", "content": [*use("a")["content"], SERVER_CALL]},
        user(result("a")),
        {"role": "assistant", "content": [SERVER_RESULT]},
    ],
    "a running result and its late result": [
        ASK,
        use("a"),
        user(result("a", status="running")),
        use("w"),
        user(result("w"), result("a", content="done")),
    ],
    "a late result after the turn ended": [
        ASK,
        use("a"),
        user(result("a", status="running")),
        {"role": "assistant", "content": "still running"},
        user(result("a")),
    ],
}

REFUSED = {
    "no result": ([ASK, use("a"), ASK], USE_ERROR.format(ids="a")),
    "one of two answered": ([ASK, use("a", "b"), user(result("a"))], USE_ERROR.format(ids="b")),
    "text before the result": (
        [ASK, use("a"), user(TEXT, result("a"))],
        USE_ERROR.format(ids="a"),
    ),
    "an assistant turn between": (
        [ASK, use("a"), {"role": "assistant", "content": "x"}, user(result("a")), use("b"), ASK],
        "messages.4: `tool_use` ids were found without",
    ),
    "a result for no call": (
        [ASK, use("a"), user(result("a"), result("z"))],
        UNEXPECTED.format(at=2, block=1, id="z"),
    ),
    "a result with no assistant turn": (
        [user(result("z"))],
        UNEXPECTED.format(at=0, block=0, id="z"),
    ),
    "a result two turns late": (
        [
            ASK,
            use("a"),
            user(result("a")),
            {"role": "assistant", "content": "x"},
            user(result("a")),
        ],
        UNEXPECTED.format(at=4, block=0, id="a"),
    ),
    "two results for a call": ([ASK, use("a"), user(result("a"), result("a"))], DUPLICATE),
}


def body(messages: list[Any]) -> dict[str, Any]:
    return {"model": "m", "max_tokens": 8, "messages": messages}


@pytest.mark.parametrize("messages", TAKEN.values(), ids=TAKEN.keys())
def test_what_the_api_takes_is_taken(messages: list[Any]) -> None:
    assert anthropic_messages.validate(body(messages)) == []


@pytest.mark.parametrize(("messages", "problem"), REFUSED.values(), ids=REFUSED.keys())
def test_an_unpaired_call_or_result_is_refused(messages: list[Any], problem: str) -> None:
    found = anthropic_messages.validate(body(messages))
    assert len(found) == 1
    assert found[0].startswith(problem)


def test_every_messages_body_is_held_to_it() -> None:
    messages = [ASK, use("a"), ASK]
    count = {"model": "m", "messages": messages}
    invoke = {"anthropic_version": "bedrock-2023-05-31", "max_tokens": 8, "messages": messages}
    vertex = {"anthropic_version": "vertex-2023-10-16", "max_tokens": 8, "messages": messages}
    for found in (
        anthropic_messages.validate_count(count),
        anthropic_messages.validate_invoke(invoke),
        anthropic_messages.validate_vertex(vertex),
    ):
        assert found == [USE_ERROR.format(ids="a")]


def test_a_thread_continues_calls_the_request_does_not_hold() -> None:
    request = {**body([user(result("a"))]), "thread": {"id": "t"}}
    assert tool_pairing.problems(request) == []


def cuse(*ids: str) -> dict[str, Any]:
    blocks = [{"toolUse": {"toolUseId": i, "name": "f", "input": {}}} for i in ids]
    return {"role": "assistant", "content": blocks}


def cresult(*ids: str) -> dict[str, Any]:
    blocks = [{"toolResult": {"toolUseId": i, "content": [{"text": "1"}]}} for i in ids]
    return {"role": "user", "content": blocks}


CASK = {"role": "user", "content": [{"text": "go"}]}

CONVERSE_TAKEN = {
    "parallel": [CASK, cuse("a", "b"), cresult("b", "a")],
    "split across user messages": [CASK, cuse("a", "b"), cresult("a"), cresult("b")],
    "a trailing toolUse": [CASK, cuse("a")],
    "a server tool call": [
        CASK,
        {
            "role": "assistant",
            "content": [
                {
                    "toolUse": {
                        "toolUseId": "s",
                        "name": "nova_grounding",
                        "input": {},
                        "type": "server_tool_use",
                    }
                }
            ],
        },
        CASK,
    ],
}

CONVERSE_REFUSED = {
    "no result": (
        [CASK, cuse("a"), CASK],
        "Expected toolResult blocks at messages.2.content for the following Ids: a",
    ),
    "another id": (
        [CASK, cuse("a"), cresult("z")],
        "Expected toolResult blocks at messages.2.content for the following Ids: a, but found: z",
    ),
    "more results than calls": (
        [CASK, cuse("a"), cresult("a", "z")],
        (
            "The number of toolResult blocks at messages.2.content exceeds the number of "
            "toolUse blocks of previous turn."
        ),
    ),
}


@pytest.mark.parametrize("messages", CONVERSE_TAKEN.values(), ids=CONVERSE_TAKEN.keys())
def test_converse_takes(messages: list[Any]) -> None:
    assert bedrock_converse.validate({"messages": messages}) == []
    assert bedrock_converse.validate_stream({"messages": messages}) == []


@pytest.mark.parametrize(
    ("messages", "problem"), CONVERSE_REFUSED.values(), ids=CONVERSE_REFUSED.keys()
)
def test_converse_refuses(messages: list[Any], problem: str) -> None:
    assert bedrock_converse.validate({"messages": messages}) == [problem]
    assert bedrock_converse.validate_stream({"messages": messages}) == [problem]
