"""A replayed thinking block: genuine, bound to another prefix, or forged.

The mock signs the thinking blocks it answers with, and a later request that replays one is
checked as Anthropic checks it. Each surface is driven as a gateway drives it, with its SDK,
over a non-streaming and a streaming call:

- a signature the mock issued, replayed under the same prefix, is taken;
- a genuine one under another prefix (`tools`, `system` or the earlier `messages`) is class A,
  "bound to a different conversation", unless the request asks for `drop_block`;
- a forged one (changed bytes, garbage, a wrong format, an edited text) is class B, which
  never says "bound", and `drop_block` does not turn it into a success.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import anthropic
import botocore.exceptions
import httpx
import pytest

from stuntllm.conftest import boto
from stuntllm.core.signatures import SIGNATURE_PREFIX
from stuntllm.testing import Running, running

BETA = "thinking-binding-controls-2026-08-01"
MODEL = "anthropic.claude-opus-5-5"
WRAP = "The model returned the following errors: "
FORGED = "messages.1.content.0: Invalid `signature` in `thinking` block"
BOUND = (
    f"{FORGED}. The block is bound to a different conversation. Remove the block, or set "
    '`thinking.block_binding.prefix_mismatch_behavior` to "drop_block". That setting requires '
    "the `thinking-binding-controls-2026-08-01` value in the `anthropic-beta` header. "
)
TOOLS_DIFFER = BOUND + "The `tools` list differs from the one this block was created with."
SYSTEM_DIFFER = BOUND + "The `system` prompt differs from the one this block was created with."
MESSAGES_DIFFER = BOUND + "The earlier `messages` differ from the ones this block was created with."
MARK = '[[stuntllm:{"thinking": "pondering", "text": "done"}]]'
TOOL = {"name": "get_weather", "description": "weather", "input_schema": {"type": "object"}}
OTHER_TOOL = {**TOOL, "name": "get_time"}

PROVIDERS = {
    "anthropic": {
        "prefix": "anthropic",
        "protocols": ["anthropic_messages"],
        "models": {"claude-opus-5-5": {"rules": ["anthropic-thinking-adaptive"]}},
    },
    "bedrock": {
        "prefix": "bedrock",
        "protocols": ["bedrock_converse", "bedrock_invoke"],
        "models": {MODEL: {"rules": ["anthropic-thinking-adaptive"]}},
    },
}


@pytest.fixture(scope="module")
def standing() -> Iterator[Running]:
    mock = running(providers=PROVIDERS)
    try:
        yield mock
    finally:
        mock.stop()


@dataclass(frozen=True)
class Block:
    """A thinking block the mock answered."""

    text: str
    signature: str


@dataclass(frozen=True)
class Refusal:
    status: int
    message: str
    code: str


@dataclass(frozen=True)
class Turn:
    """What one request carries beyond the replayed block."""

    tools: bool = False
    system: str = "be brief"
    first: str = "hi"
    drop: bool = False


class Surface:
    """One protocol, driven through its SDK."""

    name = ""
    wrap = ""
    code = ""

    def ask(self, block: Block | None, turn: Turn, stream: bool) -> Block | Refusal:
        raise NotImplementedError

    def close(self) -> None:
        pass


def _binding(drop: bool) -> dict[str, Any]:
    thinking: dict[str, Any] = {"type": "adaptive"}
    if drop:
        thinking["block_binding"] = {"prefix_mismatch_behavior": "drop_block"}
    return thinking


class Messages(Surface):
    name = "anthropic_messages"
    code = "invalid_request_error"

    def __init__(self, standing: Running) -> None:
        self.client = anthropic.Anthropic(
            base_url=f"{standing.url}/anthropic", api_key="x", max_retries=0, timeout=15.0
        )

    def close(self) -> None:
        self.client.close()

    def ask(self, block: Block | None, turn: Turn, stream: bool) -> Block | Refusal:
        history: list[dict[str, Any]] = [{"role": "user", "content": f"{turn.first} {MARK}"}]
        if block is not None:
            history += [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": block.text, "signature": block.signature},
                        {"type": "text", "text": "done"},
                    ],
                },
                {"role": "user", "content": "go on"},
            ]
        args: dict[str, Any] = {
            "model": "claude-opus-5-5",
            "max_tokens": 64,
            "messages": history,
            "system": turn.system,
            "extra_body": {"thinking": _binding(turn.drop)},
            "extra_headers": {"anthropic-beta": BETA},
        }
        if turn.tools:
            args["tools"] = [TOOL]
        try:
            if stream:
                with self.client.messages.stream(**args) as events:
                    message = events.get_final_message()
            else:
                message = self.client.messages.create(**args)
        except anthropic.BadRequestError as error:
            body = error.body if isinstance(error.body, dict) else {}
            assert body["type"] == "error"
            return Refusal(error.status_code, body["error"]["message"], body["error"]["type"])
        thinking = next(part for part in message.content if part.type == "thinking")
        return Block(thinking.thinking, thinking.signature)


class Converse(Surface):
    name = "bedrock_converse"
    wrap = WRAP
    code = "ValidationException"

    def __init__(self, standing: Running) -> None:
        self.client = boto("bedrock-runtime", f"{standing.url}/bedrock")

    def close(self) -> None:
        self.client.close()

    def ask(self, block: Block | None, turn: Turn, stream: bool) -> Block | Refusal:
        history: list[dict[str, Any]] = [
            {"role": "user", "content": [{"text": f"{turn.first} {MARK}"}]}
        ]
        if block is not None:
            reasoning = {"reasoningText": {"text": block.text, "signature": block.signature}}
            history += [
                {
                    "role": "assistant",
                    "content": [{"reasoningContent": reasoning}, {"text": "done"}],
                },
                {"role": "user", "content": [{"text": "go on"}]},
            ]
        args: dict[str, Any] = {
            "modelId": MODEL,
            "messages": history,
            "system": [{"text": turn.system}],
            "additionalModelRequestFields": {
                "thinking": _binding(turn.drop),
                "anthropic_beta": [BETA],
            },
        }
        if turn.tools:
            tool = {"toolSpec": {"name": "get_weather", "inputSchema": {"json": {}}}}
            args["toolConfig"] = {"tools": [tool]}
        try:
            if stream:
                return self._streamed(self.client.converse_stream(**args))
            reply = self.client.converse(**args)
        except botocore.exceptions.ClientError as error:
            return _refusal(error)
        for part in reply["output"]["message"]["content"]:
            if "reasoningContent" in part:
                found = part["reasoningContent"]["reasoningText"]
                return Block(found["text"], found["signature"])
        raise AssertionError("no thinking block")

    @staticmethod
    def _streamed(reply: Any) -> Block:
        text = signature = ""
        for event in reply["stream"]:
            delta = event.get("contentBlockDelta", {}).get("delta", {}).get("reasoningContent", {})
            text += delta.get("text", "")
            signature += delta.get("signature", "")
        return Block(text, signature)


class Invoke(Surface):
    name = "bedrock_invoke"
    wrap = WRAP
    code = "ValidationException"

    def __init__(self, standing: Running) -> None:
        self.client = boto("bedrock-runtime", f"{standing.url}/bedrock")

    def close(self) -> None:
        self.client.close()

    def ask(self, block: Block | None, turn: Turn, stream: bool) -> Block | Refusal:
        history: list[dict[str, Any]] = [{"role": "user", "content": f"{turn.first} {MARK}"}]
        if block is not None:
            history += [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": block.text, "signature": block.signature},
                        {"type": "text", "text": "done"},
                    ],
                },
                {"role": "user", "content": "go on"},
            ]
        body: dict[str, Any] = {
            "anthropic_version": "bedrock-2023-05-31",
            "anthropic_beta": [BETA],
            "max_tokens": 64,
            "messages": history,
            "system": turn.system,
            "thinking": _binding(turn.drop),
        }
        if turn.tools:
            body["tools"] = [TOOL]
        try:
            if stream:
                reply = self.client.invoke_model_with_response_stream(
                    modelId=MODEL, body=json.dumps(body)
                )
                events = [json.loads(event["chunk"]["bytes"]) for event in reply["body"]]
                return self._streamed(events)
            reply = self.client.invoke_model(modelId=MODEL, body=json.dumps(body))
        except botocore.exceptions.ClientError as error:
            return _refusal(error)
        content = json.loads(reply["body"].read())["content"]
        found = next(part for part in content if part["type"] == "thinking")
        return Block(found["thinking"], found["signature"])

    @staticmethod
    def _streamed(events: list[dict[str, Any]]) -> Block:
        text = signature = ""
        for event in events:
            delta = event.get("delta", {}) if event.get("type") == "content_block_delta" else {}
            text += delta.get("thinking", "")
            signature += delta.get("signature", "")
        return Block(text, signature)


def _refusal(error: botocore.exceptions.ClientError) -> Refusal:
    response = error.response
    return Refusal(
        response["ResponseMetadata"]["HTTPStatusCode"],
        response["Error"]["Message"],
        response["Error"]["Code"],
    )


SURFACES: dict[str, Callable[[Running], Surface]] = {
    "messages": Messages,
    "converse": Converse,
    "invoke": Invoke,
}


@pytest.fixture(params=list(SURFACES))
def surface(request: pytest.FixtureRequest, standing: Running) -> Iterator[Surface]:
    built = SURFACES[request.param](standing)
    try:
        yield built
    finally:
        built.close()


@pytest.fixture(params=[False, True], ids=["body", "stream"])
def stream(request: pytest.FixtureRequest) -> bool:
    return bool(request.param)


def issued(surface: Surface, turn: Turn, stream: bool) -> Block:
    block = surface.ask(None, turn, stream)
    assert isinstance(block, Block)
    assert block.text == "pondering"
    assert block.signature.startswith(SIGNATURE_PREFIX)
    return block


def refused(found: Block | Refusal, surface: Surface) -> str:
    """The message of a 400, checked against the surface's own envelope."""
    assert isinstance(found, Refusal), found
    assert found.status == 400
    assert found.code == surface.code
    assert found.message.startswith(surface.wrap)
    return found.message.removeprefix(surface.wrap)


# --- a genuine signature ------------------------------------------------------------------


def test_a_signature_it_issued_is_taken(surface: Surface, stream: bool) -> None:
    turn = Turn(tools=True)
    block = issued(surface, turn, stream)
    assert isinstance(surface.ask(block, turn, stream), Block)
    # Asking for `drop_block` changes nothing about a block that is not bound to another prefix.
    assert isinstance(surface.ask(block, Turn(tools=True, drop=True), stream), Block)


# --- class A: genuine, bound to another prefix --------------------------------------------


CHANGES = {
    "tools": (Turn(tools=False), TOOLS_DIFFER),
    "system": (Turn(tools=True, system="be verbose"), SYSTEM_DIFFER),
    "messages": (Turn(tools=True, first="hello"), MESSAGES_DIFFER),
}


@pytest.mark.parametrize("changed", CHANGES)
def test_a_genuine_signature_under_another_prefix_is_bound(
    surface: Surface, stream: bool, changed: str
) -> None:
    block = issued(surface, Turn(tools=True), stream)
    turn, expected = CHANGES[changed]
    assert refused(surface.ask(block, turn, stream), surface) == expected


def test_a_bound_block_is_dropped_when_the_request_says_so(surface: Surface, stream: bool) -> None:
    block = issued(surface, Turn(tools=True), stream)
    for turn, _ in CHANGES.values():
        dropping = Turn(turn.tools, turn.system, turn.first, drop=True)
        assert isinstance(surface.ask(block, dropping, stream), Block)


def test_a_changed_tools_list_is_the_one_the_prefix_is_bound_to(
    surface: Surface, stream: bool
) -> None:
    """Both directions: tools added after the block was made, and tools taken away."""
    plain = issued(surface, Turn(tools=False), stream)
    assert refused(surface.ask(plain, Turn(tools=True), stream), surface) == TOOLS_DIFFER


# --- class B: forged ----------------------------------------------------------------------


def tampered(block: Block) -> str:
    """The signature with one character of its payload changed."""
    head, payload, tag = block.signature.split(".")
    flipped = ("A" if payload[10] != "A" else "B").join([payload[:10], payload[11:]])
    return f"{head}.{flipped}.{tag}"


def retagged(block: Block) -> str:
    """The signature with a payload that parses, under the tag of another."""
    head, _, tag = block.signature.split(".")
    other = base64.urlsafe_b64encode(b'{"text": "x"}').decode().rstrip("=")
    return f"{head}.{other}.{tag}"


FORGERIES: dict[str, Callable[[Block], Block]] = {
    "tampered": lambda block: Block(block.text, tampered(block)),
    "retagged": lambda block: Block(block.text, retagged(block)),
    "garbage": lambda block: Block(block.text, "not-a-signature"),
    "wrong format": lambda block: Block(block.text, SIGNATURE_PREFIX + "###"),
    "another provider's": lambda block: Block(block.text, "EqQBCkgIBRABGAIqQC1k" * 6),
    "empty": lambda block: Block(block.text, ""),
    "edited text": lambda block: Block("something else", block.signature),
}


@pytest.mark.parametrize("forgery", FORGERIES)
@pytest.mark.parametrize("drop", [False, True], ids=["plain", "drop_block"])
def test_a_forged_signature_is_refused_and_never_bound(
    surface: Surface, stream: bool, forgery: str, drop: bool
) -> None:
    block = issued(surface, Turn(tools=True), stream)
    found = surface.ask(FORGERIES[forgery](block), Turn(tools=True, drop=drop), stream)
    assert refused(found, surface) == FORGED
    assert "bound" not in refused(found, surface)


def test_a_forgery_under_another_prefix_is_still_forged(surface: Surface, stream: bool) -> None:
    block = issued(surface, Turn(tools=True), stream)
    forged = FORGERIES["tampered"](block)
    for drop in (False, True):
        found = surface.ask(forged, Turn(tools=False, drop=drop), stream)
        assert refused(found, surface) == FORGED


def test_the_envelope_of_each_surface(standing: Running) -> None:
    """The same refusal, in the body each API sends: Messages' `error` object, Bedrock's
    `message` field."""
    forged = {"type": "thinking", "thinking": "x", "signature": "nope"}
    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [forged]},
        {"role": "user", "content": "go on"},
    ]
    body = {"max_tokens": 64, "messages": history, "thinking": {"type": "adaptive"}}
    signed = {
        "Authorization": "AWS4-HMAC-SHA256 Credential=AKIATEST/20261210/us-east-1/bedrock/"
        "aws4_request, SignedHeaders=host, Signature=" + "a1" * 32
    }
    with httpx.Client(base_url=standing.url, timeout=15.0) as http:
        sent = http.post("/anthropic/v1/messages", json={"model": "claude-opus-5-5", **body})
        assert sent.status_code == 400
        assert sent.json() == {
            "type": "error",
            "error": {"type": "invalid_request_error", "message": FORGED},
        }
        versioned = {"anthropic_version": "bedrock-2023-05-31", **body}
        sent = http.post(f"/bedrock/model/{MODEL}/invoke", json=versioned, headers=signed)
        assert sent.status_code == 400
        assert sent.json() == {"message": WRAP + FORGED}
