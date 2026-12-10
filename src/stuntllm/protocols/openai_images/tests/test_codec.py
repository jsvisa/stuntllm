"""openai_images.codec: Images, read and written, without a server."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any

import pytest

from stuntllm.core.directives import Channel, Resolved, parse_directive
from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan, build_plan
from stuntllm.core.response import Response
from stuntllm.protocols.base import IncomingRequest, RefusedError, Route
from stuntllm.protocols.openai_compat import images
from stuntllm.protocols.openai_images.codec import OpenAIImagesCodec
from stuntllm.tests.helpers import collect, counter, parse_sse
from stuntllm.transports import samples

CODEC = OpenAIImagesCodec()
GENERATIONS = "/v1/images/generations"
EDITS = "/v1/images/edits"
FILE = "/v1/images/file/{file}"
HOST = ("host", "127.0.0.1:8000")
PNG = samples.image()
GPT = {"model": "gpt-image-1-mini", "prompt": "a shy robot"}
DALL_E = {"model": "dall-e-3", "prompt": "a shy robot"}
FILTERED = (
    "Your request was rejected as a result of our safety system. Your prompt may contain text "
    "that is not allowed by our safety system."
)


def incoming(
    body: object = None,
    path: str = GENERATIONS,
    operation: str = "generations",
    *,
    content: bytes | None = None,
    headers: tuple[tuple[str, str], ...] = (),
    params: dict[str, str] | None = None,
) -> IncomingRequest:
    if content is None:
        content = json.dumps(body).encode()
    return IncomingRequest(
        "GET" if operation == "file" else "POST",
        path,
        operation,
        params or {},
        (),
        (HOST, *headers),
        content,
    )


def plan_for(
    body: object = None, directive: dict[str, Any] | None = None, **kw: Any
) -> ResponsePlan:
    """Parse `body` with the codec and build the plan for `directive`, as the server would."""
    description = CODEC.parse(incoming(body, **kw))
    resolved = Resolved(parse_directive(directive or {}), Channel.BODY)
    return build_plan(
        resolved.directive,
        description,
        channel=resolved.channel,
        token=counter(),
        now=1_700_000_000,
    )


def body_of(directive: dict[str, Any], **request: Any) -> dict[str, Any]:
    return json.loads(CODEC.encode(plan_for({**GPT, **request}, directive)).body)


def form(*parts: tuple[str, str, str, bytes]) -> IncomingRequest:
    """An `edits` request as a multipart form: `(field, filename, content type, content)`."""
    body = b""
    for name, filename, content_type, content in parts:
        head = f'Content-Disposition: form-data; name="{name}"'
        head += f'; filename="{filename}"' if filename else ""
        if content_type:
            head += f"\r\nContent-Type: {content_type}"
        body += b"--b\r\n" + head.encode() + b"\r\n\r\n" + content + b"\r\n"
    body += b"--b--\r\n"
    return incoming(
        path=EDITS,
        operation="edits",
        content=body,
        headers=(("content-type", "multipart/form-data; boundary=b"),),
    )


# --- routes and parsing ---


def test_routes() -> None:
    assert CODEC.routes() == (
        Route("POST", GENERATIONS, "generations"),
        Route("POST", EDITS, "edits"),
        Route("GET", FILE, "file"),
    )
    assert CODEC.name == "openai_images"
    named = {name for name, _, _ in CODEC.rate_limit_headers}
    assert {"x-ratelimit-remaining-requests", "x-ratelimit-remaining-images"} <= named


def test_a_generation_request_is_read() -> None:
    body = {
        **GPT,
        "n": 2,
        "size": "1536x1024",
        "quality": "high",
        "output_format": "webp",
        "stream": True,
    }
    description = CODEC.parse(incoming(body))
    assert isinstance(description, RequestDescription)
    assert (description.model, description.stream, description.count) == (
        "gpt-image-1-mini",
        True,
        2,
    )
    assert (description.image_format, description.echoes) == (
        "webp",
        {"size": "1536x1024", "quality": "high"},
    )
    assert description.body_markers == ("a shy robot",)
    assert description.cache_style is None


def test_an_older_model_is_answered_by_url_unless_it_asks_to_carry_the_image() -> None:
    assert CODEC.parse(incoming(DALL_E)).as_url is True
    assert CODEC.parse(incoming({**DALL_E, "response_format": "b64_json"})).as_url is False
    # A GPT image model carries its images whatever was asked for.
    gpt = CODEC.parse(incoming({**GPT, "response_format": "url"}))
    assert (gpt.as_url, gpt.stream) == (False, False)
    older = CODEC.parse(incoming({**DALL_E, "stream": True}))
    assert older.stream is False, "only the GPT image models stream"


def test_a_request_that_names_no_model_is_dall_e_2() -> None:
    description = CODEC.parse(incoming({"prompt": "a shy robot"}))
    assert (description.model, description.as_url) == ("dall-e-2", True)


def test_an_edit_request_is_read_from_its_form() -> None:
    request = form(
        ("model", "", "", b"gpt-image-1-mini"),
        ("prompt", "", "", b"a shy robot"),
        ("image[]", "a.png", "image/png", PNG.data),
        ("image[]", "b.png", "image/png", PNG.data),
        ("mask", "m.png", "image/png", PNG.data),
        ("n", "", "", b"3"),
    )
    description = CODEC.parse(request)
    assert (description.model, description.count) == ("gpt-image-1-mini", 3)
    assert description.body_markers == (
        {"model": "gpt-image-1-mini", "prompt": "a shy robot", "n": "3"},
    )


def test_a_body_that_cannot_be_read_is_refused() -> None:
    with pytest.raises(RefusedError) as caught:
        CODEC.parse(incoming("text"))
    assert caught.value.kind is ErrorKind.INVALID_REQUEST
    with pytest.raises(RefusedError):
        CODEC.parse(
            incoming(path=EDITS, operation="edits", headers=(("content-type", "application/json"),))
        )


# --- the answer ---


def test_a_gpt_image_answer_carries_its_images_and_its_usage() -> None:
    directive = {"input": 809, "output": 114, "image_tokens": 640, "reasoning": 14}
    body = body_of(directive, n=2, size="1024x1024", quality="low")
    assert list(body) == [
        "created",
        "data",
        "usage",
        "size",
        "quality",
        "background",
        "output_format",
    ]
    assert [list(item) for item in body["data"]] == [["b64_json"]] * 2
    assert base64.b64decode(body["data"][0]["b64_json"]) == PNG.data
    assert body["usage"] == {
        "total_tokens": 923,
        "input_tokens": 809,
        "output_tokens": 114,
        "input_tokens_details": {"text_tokens": 169, "image_tokens": 640},
        "output_tokens_details": {"image_tokens": 100, "text_tokens": 14},
    }
    assert (body["size"], body["quality"], body["output_format"]) == ("1024x1024", "low", "png")


def test_the_usage_without_image_tokens_counts_the_input_as_text() -> None:
    assert body_of({"input": 12, "output": 30})["usage"] == {
        "total_tokens": 42,
        "input_tokens": 12,
        "output_tokens": 30,
        "input_tokens_details": {"text_tokens": 12, "image_tokens": 0},
        "output_tokens_details": {"image_tokens": 30, "text_tokens": 0},
    }


def test_more_reasoning_than_output_reports_no_negative_count() -> None:
    """What the directive asks beyond the output is not reported: a count cannot be negative."""
    usage = body_of({"input": 12, "output": 5, "reasoning": 9})["usage"]
    assert usage["output_tokens_details"] == {"image_tokens": 0, "text_tokens": 5}
    assert usage["total_tokens"] == 17


def test_the_output_format_names_the_file_answered() -> None:
    for asked, name in (("jpeg", "image.jpg"), ("webp", "image.webp"), ("png", "image.png")):
        body = body_of({}, output_format=asked)
        assert base64.b64decode(body["data"][0]["b64_json"]) == samples._file(name)
        assert body["output_format"] == asked


def test_how_many_images_an_answer_carries() -> None:
    assert len(body_of({})["data"]) == 1
    assert len(body_of({"images": 3})["data"]) == 3
    assert len(body_of({"images": 3}, n=2)["data"]) == 2, "the request's own count wins"
    assert plan_for(GPT, {"images": 2}).usage.images == 2


def test_an_older_model_answers_by_url_or_by_base64() -> None:
    body = json.loads(CODEC.encode(plan_for(DALL_E, {})).body)
    assert body == {
        "created": 1_700_000_000,
        "data": [
            {
                "url": "http://127.0.0.1:8000/v1/images/file/image.png",
                "revised_prompt": "a shy robot",
            }
        ],
    }
    carried = json.loads(CODEC.encode(plan_for({**DALL_E, "response_format": "b64_json"}, {})).body)
    assert list(carried["data"][0]) == ["b64_json"]
    assert carried["data"][0]["b64_json"] == base64.b64encode(PNG.data).decode()


def test_the_headers_name_the_image_limit() -> None:
    plan = plan_for(GPT, {})
    headers = dict(CODEC.encode(plan).headers)
    assert headers["x-request-id"] == plan.id
    assert headers["x-ratelimit-limit-images"] == "5"
    assert headers["x-ratelimit-remaining-requests"] == "4999"


def test_a_gpt_image_answer_streams_its_images() -> None:
    plan = plan_for({**GPT, "stream": True, "partial_images": 2, "quality": "medium"}, {})
    frames = asyncio.run(collect(CODEC.stream(plan)))
    events = [data for _, data in parse_sse(frames)]
    assert [event["type"] for event in events] == [
        "image_generation.partial_image",
        "image_generation.partial_image",
        "image_generation.completed",
    ]
    assert [event["partial_image_index"] for event in events[:2]] == [0, 1]
    assert events[-1]["usage"]["output_tokens"] == 5
    assert not any("usage" in event for event in events[:2])
    assert {key: events[-1][key] for key in ("quality", "background", "size", "output_format")} == {
        "quality": "medium",
        "background": "auto",
        "size": "1024x1024",
        "output_format": "png",
    }
    assert base64.b64decode(events[-1]["b64_json"]) == PNG.data
    headers = dict(CODEC.stream_headers(plan))
    assert headers["content-type"] == "text/event-stream; charset=utf-8"
    assert headers["x-ratelimit-remaining-images"] == "4"


def test_a_stream_without_partials_sends_the_whole_image_once() -> None:
    plan = plan_for({**GPT, "stream": True}, {})
    events = [data for _, data in parse_sse(asyncio.run(collect(CODEC.stream(plan))))]
    assert [event["type"] for event in events] == ["image_generation.completed"]


def test_the_file_a_url_names_is_served_and_another_is_refused() -> None:
    served: Response = CODEC.encode(
        plan_for(operation="file", path=FILE, params={"file": "image.png"})
    )
    assert (served.status, dict(served.headers)["content-type"]) == (200, "image/png")
    assert served.body == PNG.data
    refused = CODEC.encode(plan_for(operation="file", path=FILE, params={"file": "nope.png"}))
    assert refused.status == 400
    assert json.loads(refused.body)["error"]["type"] == "invalid_request_error"


def test_the_in_stream_error_is_openais() -> None:
    frame = CODEC.stream_error(plan_for(GPT, {}), ErrorKind.OVERLOADED, 2)
    assert parse_sse([frame])[0][1]["error"]["type"] == "server_error"


# --- errors ---


def test_a_content_filter_is_an_error_because_an_image_has_no_stop_reason() -> None:
    response = CODEC.encode(plan_for(GPT, {"fault": "content_filter"}))
    assert response.status == 400
    assert json.loads(response.body)["error"] == {
        "message": FILTERED,
        "type": "image_generation_user_error",
        "param": None,
        "code": "content_filter",
    }


def test_an_error_carries_the_image_limit_and_a_rate_limit_zeroes_what_is_left() -> None:
    response = CODEC.error(ErrorKind.CONTENT_FILTER)
    assert response.status == 400
    limited = CODEC.error(ErrorKind.RATE_LIMIT, retry_after=3)
    headers = dict(limited.headers)
    assert (limited.status, headers["retry-after"]) == (429, "3")
    assert headers["x-ratelimit-remaining-images"] == "0"
    assert headers["x-ratelimit-remaining-requests"] == "0"
    assert headers["x-ratelimit-limit-images"] == "5"
    assert json.loads(limited.body)["error"]["code"] == "rate_limit_exceeded"


@pytest.mark.parametrize(
    ("kind", "status"),
    [
        (ErrorKind.INVALID_REQUEST, 400),
        (ErrorKind.UNAUTHORIZED, 401),
        (ErrorKind.CONTEXT_TOO_LONG, 400),
        (ErrorKind.RATE_LIMIT, 429),
        (ErrorKind.SERVER_ERROR, 500),
        (ErrorKind.OVERLOADED, 503),
    ],
)
def test_every_error_kind_in_openais_format(kind: ErrorKind, status: int) -> None:
    response = CODEC.error(kind)
    assert response.status == status
    error = json.loads(response.body)["error"]
    assert error["message"]
    assert images.ERRORS[kind][1] == error["type"]


def test_an_overload_is_a_503_even_when_the_test_names_anthropics_529() -> None:
    assert CODEC.error(ErrorKind.OVERLOADED, status=529).status == 503
