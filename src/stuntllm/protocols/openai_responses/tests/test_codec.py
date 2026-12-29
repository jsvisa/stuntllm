"""openai_responses.codec: the Responses API, read and written, without a server."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription
from stuntllm.protocols.base import IncomingRequest, RefusedError, Route
from stuntllm.protocols.openai_responses.codec import OpenAIResponsesCodec
from stuntllm.tests.helpers import collect, parse_sse, plan_from

CODEC = OpenAIResponsesCodec()
PATH = "/v1/responses"
REQUEST = {"model": "gpt-test", "input": "hello"}


def incoming(body: object) -> IncomingRequest:
    return IncomingRequest("POST", PATH, "responses", {}, (), (), json.dumps(body).encode())


def body_of(directive: dict[str, Any], **request: Any) -> dict[str, Any]:
    plan = plan_from(CODEC, {**REQUEST, **request}, directive)
    return json.loads(CODEC.encode(plan).body)


def events_of(directive: dict[str, Any], **request: Any) -> list[tuple[str | None, dict[str, Any]]]:
    plan = plan_from(CODEC, {**REQUEST, **request, "stream": True}, directive)
    return parse_sse(asyncio.run(collect(CODEC.stream(plan))))


WEATHER = {"name": "get_weather", "input": {"city": "Paris"}}


# --- routes and parsing ---


def test_routes() -> None:
    assert CODEC.routes() == (
        Route("POST", "/v1/responses", "responses"),
        Route("GET", "/v1/responses/{response_id}", "retrieve", param_prefix="resp_"),
        Route("DELETE", "/v1/responses/{response_id}", "delete", param_prefix="resp_"),
        Route("POST", "/responses", "responses"),
        Route("GET", "/responses/{response_id}", "retrieve", param_prefix="resp_"),
        Route("DELETE", "/responses/{response_id}", "delete", param_prefix="resp_"),
    )


def test_parse_reads_the_request_and_what_the_answer_repeats() -> None:
    body = {
        **REQUEST,
        "stream": True,
        "instructions": "Be terse.",
        "max_output_tokens": 64,
        "reasoning": {"effort": "low", "summary": "auto"},
        "temperature": 0.2,
        "metadata": {"case": "x"},
        "nonsense": "not repeated",
    }
    description = CODEC.parse(incoming(body))
    assert isinstance(description, RequestDescription)
    assert (description.protocol, description.operation, description.model) == (
        "openai_responses",
        "responses",
        "gpt-test",
    )
    assert description.stream is True
    assert (description.reasoning.enabled, description.reasoning.summary) == (True, True)
    assert description.body_markers == ("hello", {"case": "x"})
    assert description.echo == {
        "instructions": "Be terse.",
        "max_output_tokens": 64,
        "reasoning": {"effort": "low", "summary": "auto"},
        "temperature": 0.2,
        "metadata": {"case": "x"},
    }


def test_the_summary_is_optional_but_reasoning_is_always_reported() -> None:
    description = CODEC.parse(incoming(REQUEST))
    assert (description.reasoning.enabled, description.reasoning.summary) == (True, False)


def test_a_marker_is_looked_for_in_the_last_user_item_or_function_output_then_metadata() -> None:
    body = {
        "model": "gpt-test",
        "input": [
            {"role": "user", "content": "earlier"},
            {"type": "function_call", "call_id": "call_1", "name": "f", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "23C"},
        ],
        "metadata": {"case": "y"},
    }
    turn, metadata = CODEC.parse(incoming(body)).body_markers
    assert turn == {"type": "function_call_output", "call_id": "call_1", "output": "23C"}
    assert metadata == {"case": "y"}


def test_a_body_that_is_not_a_json_object_is_refused() -> None:
    with pytest.raises(RefusedError) as caught:
        CODEC.parse(incoming("text"))
    assert caught.value.kind is ErrorKind.INVALID_REQUEST


# --- the response ---


def test_response_body() -> None:
    plan = plan_from(CODEC, REQUEST, {"text": "Hello!", "input": 11, "output": 3})
    text_block = plan.blocks[0]
    assert json.loads(CODEC.encode(plan).body) == {
        "id": f"resp_{plan.id}",
        "object": "response",
        "created_at": 1700000000,
        "status": "completed",
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "model": "gpt-test",
        "output": [
            {
                "type": "message",
                "id": f"msg_{text_block.id}",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Hello!", "annotations": []}],
            }
        ],
        "usage": {
            "input_tokens": 11,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": 3,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 14,
        },
        "tools": [],
        "tool_choice": "auto",
        "parallel_tool_calls": True,
        "previous_response_id": None,
        "store": True,
        "background": False,
    }


def test_the_answer_repeats_the_requests_own_parameters() -> None:
    body = body_of({"input": 1}, instructions="Be terse.", max_output_tokens=64, temperature=0.2)
    assert (body["instructions"], body["max_output_tokens"], body["temperature"]) == (
        "Be terse.",
        64,
        0.2,
    )
    assert body_of({"input": 1}, nonsense="x")["instructions"] is None
    assert "nonsense" not in body_of({"input": 1}, nonsense="x")


def test_usage_names_the_details() -> None:
    directive = {
        "input": 1000,
        "output": 200,
        "cache_read": 300,
        "cache_write": 400,
        "reasoning": 50,
    }
    assert body_of(directive)["usage"] == {
        "input_tokens": 1000,
        "input_tokens_details": {"cached_tokens": 300, "cache_write_tokens": 400},
        "output_tokens": 200,
        "output_tokens_details": {"reasoning_tokens": 50},
        "total_tokens": 1200,
    }


def test_a_function_call_item() -> None:
    plan = plan_from(CODEC, REQUEST, {"text": "", "tool_calls": [WEATHER]})
    call = plan.blocks[0]
    assert json.loads(CODEC.encode(plan).body)["output"] == [
        {
            "type": "function_call",
            "id": f"fc_{call.id}",
            "call_id": f"call_{call.id}",
            "name": "get_weather",
            "arguments": '{"city":"Paris"}',
            "status": "completed",
        }
    ]


def test_a_reasoning_item_carries_the_text_only_as_a_summary_when_asked() -> None:
    directive = {"thinking": "hm", "text": "ok"}
    asked = body_of(directive, reasoning={"summary": "auto"})["output"][0]
    assert (asked["type"], asked["summary"]) == (
        "reasoning",
        [{"type": "summary_text", "text": "hm"}],
    )
    silent = body_of(directive, reasoning={"effort": "low"})["output"][0]
    assert (silent["type"], silent["summary"]) == ("reasoning", [])


def test_output_items_keep_the_plans_order() -> None:
    directive = {"thinking": "hm", "text": "ok", "tool_calls": [WEATHER]}
    output = body_of(directive)["output"]
    assert [item["type"] for item in output] == ["reasoning", "message", "function_call"]


def test_a_content_filter_is_an_incomplete_response() -> None:
    body = body_of({"text": "No", "fault": "content_filter"})
    assert (body["status"], body["incomplete_details"], body["output"]) == (
        "incomplete",
        {"reason": "content_filter"},
        [],
    )


# --- the stream ---


def test_events_in_order_with_their_sequence_numbers() -> None:
    events = events_of({"text": "Hi there"})
    assert [name for name, _ in events] == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.content_part.added",
        "response.output_text.delta",
        "response.output_text.delta",
        "response.output_text.done",
        "response.content_part.done",
        "response.output_item.done",
        "response.completed",
    ]
    assert [data["sequence_number"] for _, data in events] == list(range(10))
    assert all(data["type"] == name for name, data in events)


def test_the_events_of_an_item() -> None:
    events = events_of({"text": "Hi there"})
    at = {"item_id": events[2][1]["item"]["id"], "output_index": 0, "content_index": 0}
    assert events[2][1]["item"] == {
        "id": at["item_id"],
        "type": "message",
        "status": "in_progress",
        "role": "assistant",
        "content": [],
    }
    assert events[3][1]["part"] == {"type": "output_text", "text": "", "annotations": []}
    assert [
        (
            data["delta"],
            {k: v for k, v in data.items() if k not in ("delta", "sequence_number", "type")},
        )
        for _, data in events[4:6]
    ] == [
        ("Hi t", {**at, "logprobs": []}),
        ("here", {**at, "logprobs": []}),
    ]
    assert events[6][1]["text"] == "Hi there"
    assert events[7][1]["part"] == {"type": "output_text", "text": "Hi there", "annotations": []}
    assert events[8][1]["item"]["content"][0]["text"] == "Hi there"


def test_the_stream_opens_and_closes_with_the_whole_response() -> None:
    events = events_of({"text": "Hi", "input": 7, "output": 2})
    created, completed = events[0][1]["response"], events[-1][1]["response"]
    assert created["id"] == completed["id"]
    assert (created["status"], created["output"], created["usage"]) == ("in_progress", [], None)
    assert (completed["status"], completed["output"][0]["content"][0]["text"]) == (
        "completed",
        "Hi",
    )
    assert completed["usage"]["input_tokens"] == 7


def test_function_call_events_split_the_arguments() -> None:
    events = events_of({"text": "", "tool_calls": [WEATHER]})
    names = [name for name, _ in events]
    assert names[2:-1] == [
        "response.output_item.added",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
        "response.output_item.done",
    ]
    added = events[2][1]["item"]
    assert (added["type"], added["arguments"], added["status"]) == (
        "function_call",
        "",
        "in_progress",
    )
    fragments = [data["delta"] for name, data in events if name.endswith("arguments.delta")]
    assert "".join(fragments) == '{"city":"Paris"}'
    assert all(len(fragment) <= 4 for fragment in fragments)
    done = [data for name, data in events if name == "response.function_call_arguments.done"]
    assert [item["arguments"] for item in done] == ['{"city":"Paris"}']


def test_reasoning_summary_events() -> None:
    events = events_of({"thinking": "hm"}, reasoning={"summary": "auto"})
    names = [name for name, _ in events]
    assert names[2:8] == [
        "response.output_item.added",
        "response.reasoning_summary_part.added",
        "response.reasoning_summary_text.delta",
        "response.reasoning_summary_text.done",
        "response.reasoning_summary_part.done",
        "response.output_item.done",
    ]
    assert events[2][1]["item"]["summary"] == []
    assert events[6][1]["part"] == {"type": "summary_text", "text": "hm"}


def test_a_filtered_answer_ends_in_response_incomplete() -> None:
    events = events_of({"text": "No", "fault": "content_filter"})
    assert events[-1][0] == "response.incomplete"
    assert events[-1][1]["response"]["incomplete_details"] == {"reason": "content_filter"}


def test_each_frame_is_a_named_event() -> None:
    plan = plan_from(CODEC, {**REQUEST, "stream": True}, {"text": "ok"})
    frames = asyncio.run(collect(CODEC.stream(plan)))
    opening = b'event: response.created\ndata: {"type":"response.created","sequence_number":0,'
    assert frames[0].startswith(opening)
    assert all(frame.startswith(b"event: response.") for frame in frames)
    assert dict(CODEC.stream_headers(plan))["x-request-id"] == plan.id


def test_the_in_stream_error_is_a_failed_response_that_keeps_the_id() -> None:
    plan = plan_from(CODEC, REQUEST, {"text": "ok"})
    event = parse_sse([CODEC.stream_error(plan, ErrorKind.OVERLOADED, 7)])[0][1]
    assert (event["type"], event["sequence_number"]) == ("response.failed", 7)
    failed = event["response"]
    assert failed["id"] == f"resp_{plan.id}"
    assert failed["status"] == "failed"
    assert failed["error"] == {
        "code": "server_error",
        "message": "The engine is currently overloaded, please try again later.",
    }
    assert failed["output"] == []
    assert failed["usage"] is None


# --- errors ---


@pytest.mark.parametrize(
    ("kind", "status", "type_", "code"),
    [
        (ErrorKind.INVALID_REQUEST, 400, "invalid_request_error", None),
        (ErrorKind.UNAUTHORIZED, 401, "invalid_request_error", "invalid_api_key"),
        (ErrorKind.CONTEXT_TOO_LONG, 400, "invalid_request_error", "context_length_exceeded"),
        (ErrorKind.RATE_LIMIT, 429, "requests", "rate_limit_exceeded"),
        (ErrorKind.SERVER_ERROR, 500, "server_error", "server_error"),
        (ErrorKind.OVERLOADED, 503, "server_error", "server_error"),
    ],
)
def test_errors_in_the_responses_format(
    kind: ErrorKind, status: int, type_: str, code: str | None
) -> None:
    response = CODEC.error(kind)
    assert response.status == status
    error = json.loads(response.body)["error"]
    assert list(error) == ["code", "message", "param", "type"]
    assert (error["type"], error["code"], error["param"]) == (type_, code, None)
    assert error["message"]
    assert dict(response.headers)["x-request-id"]


def test_a_rate_limit_says_how_long_to_wait() -> None:
    headers = dict(CODEC.error(ErrorKind.RATE_LIMIT, retry_after=7).headers)
    assert headers["retry-after"] == "7"
    assert headers["x-ratelimit-remaining-requests"] == "0"


def test_an_overload_is_a_503_even_when_the_test_names_anthropics_529() -> None:
    assert CODEC.error(ErrorKind.OVERLOADED, status=529).status == 503
