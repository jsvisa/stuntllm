"""The Gemini shape, read and written through the Gemini API's codec, without a server.

Vertex AI serves the same shape (`gemini_compat`), so what is tested here is the shape itself;
`vertex_ai`'s tests cover its own paths, `predict` and what its answers leave out.
"""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

import pytest

from stuntllm.core import jsonio
from stuntllm.core.directives import Channel, Resolved, parse_directive, resolve_directive
from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import CacheStyle, PromptPart, ResponsePlan, build_plan
from stuntllm.protocols.base import IncomingRequest, RefusedError, Route
from stuntllm.protocols.gemini.codec import GeminiCodec
from stuntllm.protocols.gemini_compat import embeddings, http, request, response
from stuntllm.tests.helpers import collect, counter, parse_sse
from stuntllm.transports import samples

CODEC = GeminiCodec()
MODEL = "gemini-2.5-flash"
PATH = "/v1beta/models/{resource}"
CALL = {"type": "tool_call", "name": "get_weather", "input": {"city": "Paris"}}
THINKING_ON = {"contents": "hi", "generationConfig": {"thinkingConfig": {"includeThoughts": True}}}


def text(**directive: Any) -> dict[str, Any]:
    """A directive for an answer with the text `an answer`."""
    return {"text": "an answer", **directive}


def incoming(
    body: object,
    method: str = "generateContent",
    query: tuple[tuple[str, str], ...] = (),
    model: str = MODEL,
) -> IncomingRequest:
    return IncomingRequest(
        "POST",
        PATH,
        "models",
        {"resource": f"{model}:{method}"},
        query,
        (),
        json.dumps(body).encode(),
    )


def plan_for(
    body: object,
    directive: dict[str, Any] | None = None,
    *,
    method: str = "generateContent",
    query: tuple[tuple[str, str], ...] = (),
    model: str = MODEL,
) -> ResponsePlan:
    """Parse `body` and build the plan for `directive`, as the server would.

    Without `directive` the body's own marker is read, so a test can check where one may sit.
    """
    description = CODEC.parse(incoming(body, method, query, model))
    resolved = (
        Resolved(parse_directive(directive), Channel.BODY)
        if directive is not None
        else resolve_directive(body=description.body_markers)
    )
    return build_plan(
        resolved.directive,
        description,
        channel=resolved.channel,
        token=counter(),
        now=1_700_000_000,
    )


def answer_of(plan: ResponsePlan) -> dict[str, Any]:
    return json.loads(CODEC.encode(plan).body)


def body_of(directive: dict[str, Any] | None = None, body: object = None) -> dict[str, Any]:
    return answer_of(plan_for(body or {"contents": "hi"}, directive))


def parts_of(directive: dict[str, Any] | None = None, body: object = None) -> list[dict[str, Any]]:
    return body_of(directive, body)["candidates"][0]["content"]["parts"]


def frames_of(plan: ResponsePlan) -> list[bytes]:
    """The frames of the plan's stream, in order."""
    return asyncio.run(collect(CODEC.stream(plan)))


def chunks_of(directive: dict[str, Any] | None = None, body: object = None) -> list[dict[str, Any]]:
    """The answers of a stream, each as it is sent: `data:` lines carrying JSON."""
    events = parse_sse(frames_of(plan_for(body or {"contents": "hi"}, directive)))
    assert all(event is None for event, _ in events), "a stream names no events"
    return [data for _, data in events]


def stream_parts(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The one part each answer but the last carries."""
    assert all(len(chunk["candidates"]) == 1 for chunk in chunks)
    parts = [chunk["candidates"][0]["content"]["parts"] for chunk in chunks[:-1]]
    assert all(len(part) == 1 for part in parts), "an answer of a stream carries one part"
    return [part[0] for part in parts]


def kinds_of(parts: list[dict[str, Any]]) -> list[str]:
    return [
        next(key for key in ("text", "functionCall", "inlineData") if key in part) for part in parts
    ]


# --- routes and what a path names ---


def test_routes() -> None:
    assert CODEC.routes() == tuple(
        Route("POST", f"/{version}/{collection}/{{resource}}", collection)
        for version in ("v1beta", "v1")
        for collection in ("models", "tunedModels")
    )
    assert (CODEC.name, CODEC.rate_limit_headers) == ("gemini", ())
    assert CODEC.methods == (
        "generateContent",
        "streamGenerateContent",
        "countTokens",
        "embedContent",
        "batchEmbedContents",
    )


@pytest.mark.parametrize(
    ("segment", "expected"),
    [
        (f"{MODEL}:generateContent", request.Target(MODEL, "generateContent")),
        ("my-tuner:streamGenerateContent", request.Target("my-tuner", "streamGenerateContent")),
        (
            "gemini-embedding-001:embedContent",
            request.Target("gemini-embedding-001", "embedContent"),
        ),
        (MODEL, None),
        (f"{MODEL}:predictLongRunning", None),
        (":generateContent", None),
        ("generateContent", None),
    ],
)
def test_what_the_last_segment_of_a_path_names(
    segment: str, expected: request.Target | None
) -> None:
    """A model's name and the method called on it, separated by the last colon."""
    assert request.target_of(segment) == expected


def test_a_request_is_read() -> None:
    body = {
        "systemInstruction": {"parts": [{"text": "Be terse."}]},
        "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
        "tools": [{"functionDeclarations": [{"name": "f"}]}],
    }
    description = plan_for(body).request
    assert isinstance(description, request.GenerateContentRequest)
    assert (description.protocol, description.operation, description.model) == (
        "gemini",
        "generate",
        MODEL,
    )
    assert (description.stream, description.as_array) == (False, False)
    assert description.cache_style is CacheStyle.PREFIX
    # The implicit cache reads the system instruction, the tools and the conversation.
    assert description.prompt == (
        PromptPart(
            text=jsonio.canonical([body["systemInstruction"], body["tools"], body["contents"]])
        ),
    )


def test_a_stream_is_known_by_its_method_and_its_framing_by_alt() -> None:
    events = plan_for({"contents": "hi"}, method="streamGenerateContent", query=(("alt", "sse"),))
    array = plan_for({"contents": "hi"}, method="streamGenerateContent")
    plain = plan_for({"contents": "hi"})
    assert (events.request.stream, events.request.as_array, events.request.operation) == (
        True,
        False,
        "stream",
    )
    assert (array.request.stream, array.request.as_array) == (True, True)
    assert (plain.request.stream, plain.request.operation) == (False, "generate")


# --- where a body marker may sit ---


def test_a_marker_is_read_from_the_last_turn_on_the_users_side() -> None:
    marker = '[[stuntllm:{"tag": "found"}]]'
    last_user = {"role": "user", "parts": [{"text": f"the last {marker}"}]}
    model_turn = {"role": "model", "parts": [{"text": f"a reply {marker}"}]}
    no_role = {"parts": [{"text": f"no role is the user's {marker}"}]}
    tool_result = {
        "role": "function",
        "parts": [{"functionResponse": {"name": "f", "response": {}}}],
    }
    for contents, expected in [
        ([last_user, model_turn], "found"),
        ([model_turn, last_user], "found"),
        ([no_role], "found"),
        ([tool_result, {"role": "user", "parts": [{"text": "plain"}]}], ""),
        ([{"role": "user", "parts": [{"text": "a part"}, {"text": marker}]}], "found"),
        ("a bare string with no marker", ""),
    ]:
        assert plan_for({"contents": contents}).directive.tag == expected, contents


def test_a_tool_result_is_the_users_side() -> None:
    marker = '[[stuntllm:{"tag": "tool"}]]'
    for role in ("tool", "function"):
        turn = {"role": role, "parts": [{"text": marker}]}
        assert plan_for({"contents": [turn]}).directive.tag == "tool"


def test_a_marker_may_sit_in_the_labels() -> None:
    body = {"contents": "hi", "labels": {"test": '[[stuntllm:{"tag": "labelled"}]]'}}
    assert plan_for(body).directive.tag == "labelled"


def test_the_last_marker_of_the_turn_wins() -> None:
    two = '[[stuntllm:{"tag": "one"}]] [[stuntllm:{"tag": "two"}]]'
    assert plan_for({"contents": two}).directive.tag == "two"


# --- a complete answer ---


def test_the_default_answer() -> None:
    plan = plan_for({"contents": "hi"})
    body = answer_of(plan)
    assert list(body) == ["candidates", "usageMetadata", "modelVersion", "responseId"]
    assert body["candidates"] == [
        {"content": {"parts": [{"text": "ok"}], "role": "model"}, "finishReason": "STOP"}
    ]
    assert body["usageMetadata"] == {
        "promptTokenCount": 10,
        "candidatesTokenCount": 5,
        "totalTokenCount": 15,
    }
    assert (body["modelVersion"], body["responseId"]) == (MODEL, plan.id)


def test_every_usage_field() -> None:
    usage = body_of(text(input=1000, output=200, cache_read=300, reasoning=40))["usageMetadata"]
    assert usage == {
        "promptTokenCount": 1000,
        "cachedContentTokenCount": 300,
        "candidatesTokenCount": 160,
        "thoughtsTokenCount": 40,
        "totalTokenCount": 1200,
    }
    unset = body_of(text(output=0, cache_read=0, reasoning=0))["usageMetadata"]
    assert unset == {"promptTokenCount": 10, "candidatesTokenCount": 0, "totalTokenCount": 10}


def test_more_reasoning_than_output_is_reported_as_all_of_the_output() -> None:
    """A count cannot be negative: what the directive asks beyond the output is not reported."""
    usage = body_of(text(output=5, reasoning=9))["usageMetadata"]
    assert usage == {
        "promptTokenCount": 10,
        "candidatesTokenCount": 0,
        "thoughtsTokenCount": 5,
        "totalTokenCount": 15,
    }


def test_nothing_in_the_answer_reports_a_cache_write() -> None:
    """Gemini reports no cache write, so the directive's count has no field to go in."""
    assert body_of(text(cache_write=500)) == body_of(text())


def test_the_image_tokens_of_the_prompt_are_reported_apart() -> None:
    usage = body_of(text(image_tokens=4))["usageMetadata"]
    assert usage["promptTokensDetails"] == [
        {"modality": "TEXT", "tokenCount": 6},
        {"modality": "IMAGE", "tokenCount": 4},
    ]
    assert "promptTokensDetails" not in body_of()["usageMetadata"]


def test_blocks_in_the_order_the_test_lists_them() -> None:
    directive: dict[str, Any] = {
        "blocks": [
            {"type": "text", "text": "first"},
            CALL,
            {"type": "text", "text": "then"},
            {"type": "image"},
        ]
    }
    parts = parts_of(directive)
    assert kinds_of(parts) == ["text", "functionCall", "text", "inlineData"]
    assert (parts[0]["text"], parts[2]["text"]) == ("first", "then")
    assert parts[1]["functionCall"] == {"name": "get_weather", "args": {"city": "Paris"}}
    picture = samples.image("png")
    inline = parts[3]["inlineData"]
    assert list(inline) == ["mimeType", "data"]
    assert inline["mimeType"] == picture.content_type
    assert base64.b64decode(inline["data"]) == picture.data


def test_the_shorthand_puts_the_text_before_the_calls() -> None:
    parts = parts_of(text(text="sure", tool_calls=[{"name": "f", "input": {"a": 1}}]))
    assert kinds_of(parts) == ["text", "functionCall"]
    assert parts[1]["functionCall"] == {"name": "f", "args": {"a": 1}}


def test_an_empty_text_leaves_no_part() -> None:
    assert parts_of(text(text="")) == []


@pytest.mark.parametrize(
    ("directive", "reason"),
    [
        ({}, "STOP"),
        ({"tool_calls": [{"name": "f", "input": {}}]}, "STOP"),
        ({"fault": "content_filter"}, "SAFETY"),
    ],
)
def test_finish_reasons(directive: dict[str, Any], reason: str) -> None:
    assert body_of(directive)["candidates"][0]["finishReason"] == reason


def test_an_answer_that_is_only_pictures_reports_its_output_as_image_tokens() -> None:
    only = body_of({"blocks": [{"type": "image"}], "output": 30})["usageMetadata"]
    assert only["candidatesTokensDetails"] == [{"modality": "IMAGE", "tokenCount": 30}]
    with_text = body_of(
        {"blocks": [{"type": "image"}, {"type": "text", "text": "and text"}], "output": 30}
    )["usageMetadata"]
    # How tokens split between a picture and text is nothing the directive says.
    assert "candidatesTokensDetails" not in with_text


def test_a_filtered_answer_ends_with_safety() -> None:
    body = body_of({"fault": "content_filter", "text": "never sent"})
    candidate = body["candidates"]
    assert len(candidate) == 1
    assert (candidate[0]["finishReason"], candidate[0]["content"]["parts"]) == ("SAFETY", [])
    assert "promptFeedback" not in body
    blocked = [
        rating["category"] for rating in candidate[0]["safetyRatings"] if rating.get("blocked")
    ]
    assert blocked == ["HARM_CATEGORY_HARASSMENT"]
    assert "safetyRatings" not in body_of()["candidates"][0]


def test_a_blocked_prompt_has_no_candidate() -> None:
    body = body_of({"fault": "content_filter", "output": 0, "input": 12, "cache_read": 2})
    assert list(body) == ["promptFeedback", "usageMetadata"]
    assert list(body["promptFeedback"]) == ["blockReason", "safetyRatings"]
    assert body["promptFeedback"]["blockReason"] == "SAFETY"
    assert any(rating.get("blocked") for rating in body["promptFeedback"]["safetyRatings"])
    assert body["usageMetadata"] == {
        "promptTokenCount": 12,
        "cachedContentTokenCount": 2,
        "totalTokenCount": 12,
    }


@pytest.mark.parametrize("spelling", ["includeThoughts", "include_thoughts"])
def test_a_thought_part_is_answered_only_when_the_request_asked_for_thoughts(spelling: str) -> None:
    directive: dict[str, Any] = {"thinking": "hm", "text": "ok"}
    body = {"contents": "hi", "generationConfig": {"thinkingConfig": {spelling: True}}}
    parts = parts_of(directive, body)
    assert [(part["text"], part.get("thought")) for part in parts] == [("hm", True), ("ok", None)]
    off = {"contents": "hi", "generationConfig": {"thinkingConfig": {spelling: False}}}
    assert [part["text"] for part in parts_of(directive, off)] == ["ok"]
    assert [part["text"] for part in parts_of(directive)] == ["ok"]


def test_a_thought_part_is_signed_with_the_mocks_own_signature() -> None:
    plan = plan_for(THINKING_ON, {"thinking": "hm", "text": "ok"})
    parts = answer_of(plan)["candidates"][0]["content"]["parts"]
    assert list(parts[0]) == ["text", "thought", "thoughtSignature"]
    assert parts[0]["thought"] is True
    # The signature is the mock's own, and says which block it signs.
    assert json.loads(base64.b64decode(parts[0]["thoughtSignature"])) == {
        "stuntllm": f"gemini:{plan.blocks[0].id}"
    }
    assert "thoughtSignature" not in parts[1], "a part of the answer's text carries none"


def test_the_headers() -> None:
    sent = CODEC.encode(plan_for({"contents": "hi"}))
    assert sent.status == 200
    assert sent.headers == (("content-type", "application/json; charset=UTF-8"),)


def test_count_tokens_answers_the_whole_prompt() -> None:
    plan = plan_for({"contents": "hi"}, {"input": 21, "cache_read": 5}, method="countTokens")
    assert answer_of(plan) == {"totalTokens": 21, "cachedContentTokenCount": 5}
    assert answer_of(plan_for({"contents": "hi"}, method="countTokens")) == {"totalTokens": 10}
    assert plan.request.operation == "count_tokens"


# --- a stream ---


def test_a_stream_sends_one_part_at_a_time_and_then_the_end() -> None:
    plan = plan_for({"contents": "hi"}, text(text="abcdefghijkl", input=7, output=6))
    assert chunks_of(text(text="abcdefghijkl", input=7, output=6)) == [
        {"candidates": [{"content": {"parts": [{"text": "abcd"}], "role": "model"}, "index": 0}]},
        {"candidates": [{"content": {"parts": [{"text": "efgh"}], "role": "model"}, "index": 0}]},
        {"candidates": [{"content": {"parts": [{"text": "ijkl"}], "role": "model"}, "index": 0}]},
        {
            "candidates": [
                {"content": {"parts": [], "role": "model"}, "finishReason": "STOP", "index": 0}
            ],
            "usageMetadata": {
                "promptTokenCount": 7,
                "candidatesTokenCount": 6,
                "totalTokenCount": 13,
            },
            "modelVersion": MODEL,
            "responseId": plan.id,
        },
    ]


def test_the_frames_are_data_lines_carrying_json() -> None:
    frames = frames_of(plan_for({"contents": "hi"}, text(text="ok")))
    first = {"candidates": [{"content": {"parts": [{"text": "ok"}], "role": "model"}, "index": 0}]}
    assert frames[0] == f"data: {jsonio.dumps(first)}\n\n".encode()
    assert all(frame.startswith(b"data: ") and frame.endswith(b"\n\n") for frame in frames)
    assert b"[DONE]" not in b"".join(frames), (
        "Gemini ends a stream with its last answer, not a marker"
    )


def test_the_usage_and_the_finish_reason_come_in_the_last_answer() -> None:
    chunks = chunks_of(text(text="ok", input=3, output=4))
    assert len(chunks) == 2
    assert chunks[0] == {
        "candidates": [{"content": {"parts": [{"text": "ok"}], "role": "model"}, "index": 0}]
    }
    assert chunks[1] == {
        "candidates": [
            {"content": {"parts": [], "role": "model"}, "finishReason": "STOP", "index": 0}
        ],
        "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 4, "totalTokenCount": 7},
        "modelVersion": MODEL,
        "responseId": chunks[1]["responseId"],
    }
    assert len(chunks[1]["responseId"]) == 32


def test_a_call_and_a_picture_arrive_whole_and_a_thought_in_parts() -> None:
    plan = plan_for(
        THINKING_ON, {"blocks": [{"type": "thinking", "text": "abcd"}, CALL, {"type": "image"}]}
    )
    chunks = [data for _, data in parse_sse(frames_of(plan))]
    parts = stream_parts(chunks)
    assert kinds_of(parts) == ["text", "functionCall", "inlineData"]
    assert parts[0] == {
        "text": "abcd",
        "thought": True,
        "thoughtSignature": response.sign(f"gemini:{plan.blocks[0].id}"),
    }
    assert parts[1]["functionCall"]["name"] == "get_weather"
    assert base64.b64decode(parts[2]["inlineData"]["data"]) == samples.image("png").data
    assert chunks[-1]["candidates"][0]["finishReason"] == "STOP"
    # A thought, a call and a picture: nothing says how the tokens split, so none is reported.
    assert "candidatesTokensDetails" not in chunks[-1]["usageMetadata"]


def test_a_long_thought_arrives_in_parts_and_only_its_first_carries_the_signature() -> None:
    chunks = chunks_of({"thinking": "abcdefgh", "text": "x"}, THINKING_ON)
    parts = stream_parts(chunks)
    assert [part["text"] for part in parts] == ["abcd", "efgh", "x"]
    assert ["thought" in part for part in parts] == [True, True, False]
    assert ["thoughtSignature" in part for part in parts] == [True, False, False]


def test_a_filtered_answer_streams_as_its_end_alone() -> None:
    chunks = chunks_of({"fault": "content_filter", "text": "never sent"})
    assert len(chunks) == 1
    candidate = chunks[0]["candidates"][0]
    assert (candidate["finishReason"], candidate["content"]["parts"]) == ("SAFETY", [])
    blocked = [rating["category"] for rating in candidate["safetyRatings"] if rating.get("blocked")]
    assert blocked == ["HARM_CATEGORY_HARASSMENT"]
    assert chunks[0]["usageMetadata"]["totalTokenCount"] == 15


def test_a_blocked_prompt_streams_as_one_answer() -> None:
    assert chunks_of({"fault": "content_filter", "output": 0}) == [
        body_of({"fault": "content_filter", "output": 0})
    ]


def test_the_headers_of_each_framing() -> None:
    events = plan_for({"contents": "hi"}, method="streamGenerateContent", query=(("alt", "sse"),))
    array = plan_for({"contents": "hi"}, method="streamGenerateContent")
    headers = tuple(CODEC.stream_headers(events))
    assert headers[0] == ("content-type", "text/event-stream; charset=utf-8")
    assert headers[1:] == (
        ("cache-control", "no-cache"),
        ("connection", "keep-alive"),
        ("x-accel-buffering", "no"),
    )
    assert tuple(CODEC.stream_headers(array)) == (
        ("content-type", "application/json; charset=UTF-8"),
    )


def test_without_alt_sse_the_stream_is_one_json_array() -> None:
    directive = text(text="ok", input=3)
    array = plan_for({"contents": "hi"}, directive, method="streamGenerateContent")
    frames = frames_of(array)
    assert (frames[0], frames[-1]) == (b"[", b"]")
    assert frames[1].startswith(b"{")
    assert frames[2].startswith(b",{")
    assert json.loads(b"".join(frames)) == chunks_of(directive)


def test_an_error_inside_a_stream() -> None:
    events = plan_for({"contents": "hi"}, method="streamGenerateContent", query=(("alt", "sse"),))
    array = plan_for({"contents": "hi"}, method="streamGenerateContent")
    (name, error), *_ = parse_sse([CODEC.stream_error(events, ErrorKind.OVERLOADED, 2)])
    assert name is None
    assert error == {
        "error": {
            "code": 503,
            "message": http.ERROR_MESSAGES[ErrorKind.OVERLOADED],
            "status": "UNAVAILABLE",
        }
    }
    closing = CODEC.stream_error(array, ErrorKind.OVERLOADED, 2)
    # The error is the array's last item, so what was sent still reads as one JSON value.
    assert closing == b"," + jsonio.dumps(error).encode() + b"]"
    assert json.loads(b"".join([b"[", b'{"candidates": []}', closing]))[-1] == error


# --- embeddings ---


def embed_plan(
    body: object, directive: dict[str, Any] | None = None, model: str = MODEL
) -> ResponsePlan:
    return plan_for(body, directive, method="embedContent", model=model)


def test_an_embed_request_and_answer() -> None:
    body = {"content": {"parts": [{"text": "hi"}]}, "outputDimensionality": 3}
    plan = embed_plan(body, {"input": 8})
    request = plan.request
    assert isinstance(request, embeddings.EmbedRequest)
    assert (request.operation, request.lengths) == ("embed", (3,))
    assert answer_of(plan) == {
        "embedding": {"values": embeddings.vector(0, 3)},
        "usageMetadata": {"promptTokenCount": 8, "totalTokenCount": 8},
    }


def test_a_marker_is_read_from_the_text_to_embed() -> None:
    marker = '[[stuntllm:{"tag": "embedded"}]]'
    body = {"content": {"parts": [{"text": f"hi {marker}"}]}}
    assert embed_plan(body).directive.tag == "embedded"


@pytest.mark.parametrize(
    ("model", "asked", "expected"),
    [
        (MODEL, None, 768),
        (MODEL, 256, 256),
        ("gemini-embedding-001", None, 3072),
        ("gemini-embedding-001", 128, 128),
        (MODEL, 4000, 768),
        (MODEL, 0, 768),
    ],
)
def test_how_long_a_vector_is(model: str, asked: int | None, expected: int) -> None:
    body: dict[str, Any] = {"content": {"parts": [{"text": "hi"}]}}
    if asked is not None:
        body["outputDimensionality"] = asked
    plan = embed_plan(body, model=model)
    assert plan.request.lengths == (expected,)
    assert len(answer_of(plan)["embedding"]["values"]) == expected


def test_a_batch_request_and_answer() -> None:
    body = {
        "requests": [
            {
                "model": f"models/{MODEL}",
                "content": {"parts": [{"text": "one"}]},
                "outputDimensionality": 2,
            },
            {"model": f"models/{MODEL}", "content": {"parts": [{"text": "two"}]}},
        ]
    }
    plan = plan_for(body, {"input": 4}, method="batchEmbedContents")
    answer = answer_of(plan)
    assert list(answer) == ["embeddings", "usageMetadata"]
    assert answer["embeddings"] == [
        {"values": embeddings.vector(0, 2)},
        {"values": embeddings.vector(1, 768)},
    ]
    assert answer["usageMetadata"] == {"promptTokenCount": 4, "totalTokenCount": 4}
    assert plan.request.lengths == (2, 768)


def test_a_batch_with_no_requests_still_answers_one_vector() -> None:
    plan = plan_for({"requests": []}, method="batchEmbedContents")
    assert plan.request.lengths == (768,)
    assert len(answer_of(plan)["embeddings"]) == 1


def test_a_marker_is_read_from_the_last_of_the_texts() -> None:
    marker = '[[stuntllm:{"tag": "last"}]]'
    first = {"content": {"parts": [{"text": marker}]}}
    second = {"content": {"parts": [{"text": "no marker"}]}}
    assert plan_for({"requests": [first, second]}, method="batchEmbedContents").directive.tag == ""
    second["content"]["parts"].append({"text": marker})
    assert (
        plan_for({"requests": [first, second]}, method="batchEmbedContents").directive.tag == "last"
    )


def test_embeddings_are_never_a_stream() -> None:
    for method in ("embedContent", "batchEmbedContents", "countTokens"):
        assert plan_for({"content": {}}, method=method).request.stream is False


# --- errors and refusals ---


@pytest.mark.parametrize(
    ("kind", "status", "name"),
    [
        (ErrorKind.INVALID_REQUEST, 400, "INVALID_ARGUMENT"),
        (ErrorKind.UNAUTHORIZED, 401, "UNAUTHENTICATED"),
        (ErrorKind.CONTEXT_TOO_LONG, 400, "INVALID_ARGUMENT"),
        (ErrorKind.RATE_LIMIT, 429, "RESOURCE_EXHAUSTED"),
        (ErrorKind.SERVER_ERROR, 500, "INTERNAL"),
        (ErrorKind.OVERLOADED, 503, "UNAVAILABLE"),
    ],
)
def test_every_error_kind(kind: ErrorKind, status: int, name: str) -> None:
    sent = CODEC.error(kind)
    assert sent.status == status
    assert sent.headers == (("content-type", http.JSON_TYPE),) + (
        (("retry-after", "1"),) if kind is ErrorKind.RATE_LIMIT else ()
    )
    error = json.loads(sent.body)["error"]
    assert (error["code"], error["status"]) == (status, name)
    assert error["message"] == http.ERROR_MESSAGES[kind]


def test_a_rate_limit_says_what_was_exhausted_and_how_long_to_wait() -> None:
    sent = CODEC.error(ErrorKind.RATE_LIMIT, retry_after=7)
    assert dict(sent.headers)["retry-after"] == "7"
    details = json.loads(sent.body)["error"]["details"]
    assert details[-1] == {"@type": http.RETRY_INFO, "retryDelay": "7s"}
    assert details[0]["@type"] == http.QUOTA_FAILURE
    assert details[0]["violations"] == [
        {"quotaMetric": http.QUOTA_METRIC, "quotaId": "GenerateRequestsPerDay", "quotaValue": "0"}
    ]


def test_a_test_may_name_another_providers_status() -> None:
    assert CODEC.error(ErrorKind.OVERLOADED, status=529).status == 503
    assert CODEC.error(ErrorKind.SERVER_ERROR, status=507).status == 507
    sent = CODEC.error(ErrorKind.INVALID_REQUEST, "what is wrong with it")
    assert json.loads(sent.body)["error"]["message"] == "what is wrong with it"


def test_a_filter_is_not_an_error_on_this_protocol() -> None:
    assert ErrorKind.CONTENT_FILTER not in http.ERRORS


def test_a_method_this_api_does_not_serve_is_refused() -> None:
    with pytest.raises(RefusedError) as caught:
        CODEC.parse(incoming({"instances": [{"content": "hi"}]}, "predict"))
    assert caught.value.kind is ErrorKind.INVALID_REQUEST
    assert caught.value.message == "predict is a method of Vertex AI, not of the Gemini API"


@pytest.mark.parametrize(
    "segment", [MODEL, f"{MODEL}:predictLongRunning", ":generateContent", "models"]
)
def test_a_path_that_names_no_method_is_refused(segment: str) -> None:
    odd = IncomingRequest("POST", PATH, "models", {"resource": segment}, (), (), b"{}")
    with pytest.raises(RefusedError) as caught:
        CODEC.parse(odd)
    assert caught.value.kind is ErrorKind.INVALID_REQUEST
    assert caught.value.message == (
        f"{segment} does not name a method this mock serves: generateContent, "
        "streamGenerateContent, countTokens, embedContent, batchEmbedContents, "
        "each after a model's name and a colon"
    )


def test_a_body_that_is_no_json_object_is_refused() -> None:
    for raw in (b"", b"[]", b"not json"):
        empty = IncomingRequest(
            "POST", PATH, "models", {"resource": f"{MODEL}:generateContent"}, (), (), raw
        )
        with pytest.raises(RefusedError) as caught:
            CODEC.parse(empty)
        assert (caught.value.kind, caught.value.message) == (
            ErrorKind.INVALID_REQUEST,
            "the request body must be a JSON object",
        )
