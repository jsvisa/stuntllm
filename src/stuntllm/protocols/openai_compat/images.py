"""OpenAI's Images API: reading a request and building an answer from a response plan.

An image answer is one or more fixed files (`transports.samples`): what is scripted is the
usage, not the picture. Two families of model answer differently, and the model's name says
which:

- the GPT image models (`gpt-image-…`) always answer base64, report their usage in tokens
  with the image tokens apart, repeat a few parameters of the request, and may stream;
- the older DALL·E models answer a URL or base64 as the request's `response_format` asks.

Azure OpenAI serves the same bodies, so its codec reads them from here.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Final

from pydantic import Field

from stuntllm.core.bodies import Form
from stuntllm.core.directives import strings_of
from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan, token_hex
from stuntllm.core.rate_limits import RateLimitHeader
from stuntllm.core.response import Response
from stuntllm.protocols.base import json_response
from stuntllm.protocols.openai_compat import errors, http
from stuntllm.transports import samples
from stuntllm.transports.samples import Sample

GPT_IMAGE = "gpt-image-"
"""How the GPT image models' names start."""

DEFAULT_MODEL = "dall-e-2"
"""The model an image request names when it names none."""

FILE_ROUTE = "/v1/images/file/{file}"
"""Where the mock serves the file a `url` answer points to."""

IMAGES_NAMES: tuple[RateLimitHeader, ...] = (
    ("x-ratelimit-limit-images", "images", "limit"),
    ("x-ratelimit-remaining-images", "images", "remaining"),
    ("x-ratelimit-reset-images", "images", "reset"),
)
"""The images a minute an image deployment may make, as OpenAI reports that limit."""

CONTENT_FILTER: tuple[int, str, str | None, str | None] = (
    400,
    "image_generation_user_error",
    "content_filter",
    None,
)
"""An image answer has no stop reason: a filtered image is an error, as OpenAI answers it."""

FILTERED_MESSAGE = (
    "Your request was rejected as a result of our safety system. Your prompt may contain text "
    "that is not allowed by our safety system."
)


class ImagesRequest(RequestDescription):
    """An image request: how many images are asked for, in what form, and what is echoed."""

    count: Annotated[int, Field(ge=0)] = 0
    """`n` from the request; 0 when the request gave none."""
    image_format: str = "png"
    """The format of the files answered: a GPT image model's `output_format`."""
    as_url: bool = False
    """Whether the answer names the images by URL instead of carrying them."""
    partials: Annotated[int, Field(ge=0)] = 0
    """How many partial images a streamed image arrives as, before the whole of it."""
    echoes: dict[str, Any] = Field(default_factory=dict)
    """What a GPT image answer repeats of the request: its size, quality and background."""
    host: str = ""
    """Where the mock was asked from; a `url` answer points back to it."""
    asked: str = ""
    """The prompt as the request wrote it; a DALL·E answer repeats it as its revision of it."""


GPT_DEFAULTS: Final[dict[str, str]] = {
    "size": "1024x1024",
    "quality": "auto",
    "background": "auto",
}
"""What a streamed answer repeats when the request gave none of it."""


def is_gpt_image(model: str) -> bool:
    return model.startswith(GPT_IMAGE)


def generations_description(
    protocol: str, operation: str, body: Mapping[str, Any], host: str = ""
) -> ImagesRequest:
    """A `generations` request, whose body is JSON. A marker may sit in its `prompt`."""
    model = body.get("model")
    return _describe(
        protocol,
        operation,
        model if isinstance(model, str) and model else DEFAULT_MODEL,
        body,
        host,
        (body.get("prompt"), body.get("metadata")),
    )


def edits_description(protocol: str, operation: str, form: Form, host: str = "") -> ImagesRequest:
    """An `edits` request: a multipart form carrying the picture(s). A marker sits in `prompt`."""
    return _describe(
        protocol,
        operation,
        form.value("model") or DEFAULT_MODEL,
        dict(form.fields),
        host,
        (dict(form.fields),),
    )


def file_description(protocol: str, operation: str, name: str) -> ImagesRequest:
    """A GET for the file a `url` answer named."""
    return ImagesRequest(protocol=protocol, operation=operation, asked=name)


def _describe(
    protocol: str,
    operation: str,
    model: str,
    fields: Mapping[str, Any],
    host: str,
    markers: Sequence[object],
) -> ImagesRequest:
    gpt = is_gpt_image(model)
    count = fields.get("n")
    partials = fields.get("partial_images")
    asked = fields.get("response_format")
    prompt = fields.get("prompt")
    return ImagesRequest(
        protocol=protocol,
        operation=operation,
        model=model,
        stream=gpt and bool(fields.get("stream")),
        count=_positive(count),
        image_format=str(fields.get("output_format") or "png") if gpt else "png",
        # A GPT image model carries its images whatever was asked. The others answer a URL
        # unless the request asks for the images to be carried.
        as_url=not gpt and asked != "b64_json",
        partials=_positive(partials),
        echoes={key: fields[key] for key in GPT_DEFAULTS if key in fields},
        host=host,
        asked=prompt if isinstance(prompt, str) else "",
        body_markers=tuple(place for place in markers if any(strings_of(place))),
    )


def _positive(value: object) -> int:
    """A count from the request: a whole number above zero, or 0 when it is anything else.

    A form's fields arrive as text, so a number written as text is read as one.
    """
    if isinstance(value, str) and value.strip().isdigit():
        value = int(value)
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def number_of_images(plan: ResponsePlan) -> int:
    """How many images the answer carries: what the request asked for, else what the test set."""
    request = plan.request
    count = request.count if isinstance(request, ImagesRequest) else 0
    return count or plan.usage.images or 1


def sample_of(plan: ResponsePlan) -> Sample:
    request = plan.request
    return samples.image(request.image_format if isinstance(request, ImagesRequest) else "png")


def usage_of(plan: ResponsePlan) -> dict[str, Any]:
    """A GPT image model's usage: the tokens, with the image ones apart on each side.

    What the test set as image tokens is the image part of the input; the rest of the input
    is text. The output of an image answer is image tokens, except its reasoning, which cannot
    be more than the output it is part of.
    """
    counted = plan.usage
    reasoning = min(counted.reasoning_tokens, counted.output_tokens)
    return {
        "total_tokens": counted.input_tokens + counted.output_tokens,
        "input_tokens": counted.input_tokens,
        "output_tokens": counted.output_tokens,
        "input_tokens_details": {
            "text_tokens": max(0, counted.input_tokens - counted.image_tokens),
            "image_tokens": counted.image_tokens,
        },
        "output_tokens_details": {
            "image_tokens": counted.output_tokens - reasoning,
            "text_tokens": reasoning,
        },
    }


def _output_format(plan: ResponsePlan) -> str:
    return sample_of(plan).name.rsplit(".", 1)[-1].replace("jpg", "jpeg")


def body_of(plan: ResponsePlan) -> dict[str, Any]:
    """A complete answer: its images carried as base64, or named by a URL to the mock."""
    request = plan.request
    assert isinstance(request, ImagesRequest)
    sample = sample_of(plan)
    if is_gpt_image(request.model) or not request.as_url:
        data: list[dict[str, Any]] = [{"b64_json": _carried(sample)}] * number_of_images(plan)
    else:
        url = f"http://{request.host}{FILE_ROUTE.format(file=sample.name)}"
        data = [{"url": url, "revised_prompt": request.asked}] * number_of_images(plan)
    body: dict[str, Any] = {"created": plan.created_at, "data": data}
    if is_gpt_image(request.model):
        body["usage"] = usage_of(plan)
        body.update({**GPT_DEFAULTS, **request.echoes, "output_format": _output_format(plan)})
    return body


def events_of(plan: ResponsePlan) -> list[dict[str, Any]]:
    """The events of a streamed answer, in the API's order.

    Each image arrives as the partial images asked for and then whole; the last event of all
    carries the usage.
    """
    request = plan.request
    assert isinstance(request, ImagesRequest)
    carried = _carried(sample_of(plan))
    about: dict[str, Any] = {
        "created_at": plan.created_at,
        **GPT_DEFAULTS,
        **request.echoes,
        "output_format": _output_format(plan),
    }
    stream: list[dict[str, Any]] = []
    for _ in range(number_of_images(plan)):
        stream.extend(
            {
                "type": "image_generation.partial_image",
                "partial_image_index": index,
                "b64_json": carried,
                **about,
            }
            for index in range(request.partials)
        )
        stream.append({"type": "image_generation.completed", "b64_json": carried, **about})
    if stream:
        stream[-1]["usage"] = usage_of(plan)
    return stream


def _carried(sample: Sample) -> str:
    return base64.b64encode(sample.data).decode()


def file_of(name: str) -> Sample | None:
    """The fixed file `name` names, when it is one of the mock's pictures."""
    return next((found for found in _PICTURES if found.name == name), None)


_PICTURES = (samples.image("png"), samples.image("jpeg"), samples.image("webp"))


ERRORS: dict[ErrorKind, tuple[int, str, str | None, str | None]] = {
    **errors.ERRORS,
    ErrorKind.CONTENT_FILTER: CONTENT_FILTER,
}
"""`(status, type, code, param)` of each error kind as the Images API reports it."""

IMAGE_LIMITS: tuple[tuple[str, str], ...] = (
    ("x-ratelimit-limit-images", "5"),
    ("x-ratelimit-remaining-images", "4"),
    ("x-ratelimit-reset-images", "1ms"),
)
"""Their placeholder values until a test sets others."""


def response_headers(request_id: str) -> list[tuple[str, str]]:
    """The headers of an image answer: OpenAI's own, and its limit on images."""
    return [*http.response_headers(request_id), *IMAGE_LIMITS]


def stream_headers(request_id: str) -> tuple[tuple[str, str], ...]:
    """The headers of a streamed image answer."""
    return (*http.stream_headers(request_id), *IMAGE_LIMITS)


def error_response(
    kind: ErrorKind,
    message: str | None = None,
    status: int | None = None,
    retry_after: int | None = None,
) -> Response:
    """An error of the Images API: OpenAI's format, the image limit among the headers."""
    sent = response_headers(token_hex())
    if kind is ErrorKind.RATE_LIMIT:
        sent = http.rate_limited(sent, retry_after if retry_after is not None else 1)
    if kind is ErrorKind.OVERLOADED:
        status = None
    _, type_, code, param = ERRORS[kind]
    return json_response(
        {
            "error": {
                "message": message or errors.ERROR_MESSAGES.get(kind) or FILTERED_MESSAGE,
                "type": type_,
                "param": param,
                "code": code,
            }
        },
        sent,
        status if status is not None else ERRORS[kind][0],
    )
