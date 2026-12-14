"""What Azure OpenAI adds to OpenAI's bodies: content filter results, its errors, its headers.

Azure OpenAI serves OpenAI's bodies on its own paths. Three things are its own:

- every answer about a chat completion says what its content filters decided, in a
  `prompt_filter_results` list beside the choices and a `content_filter_results` object in each;
- an error's `code` is a text of Azure's own, and its header `x-ms-error-code` repeats it;
- the headers carry a second request id, `apim-request-id`, and the region, `x-ms-region`.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from typing import Any, Final

from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import ResponsePlan, StopReason
from stuntllm.core.response import Response
from stuntllm.protocols.base import json_response

REGION: Final = "East US"
"""A placeholder: where the resource is."""

SAFE: Final[dict[str, Any]] = {
    "hate": {"filtered": False, "severity": "low"},
    "protected_material_code": {"filtered": False, "detected": False},
    "protected_material_text": {"filtered": False, "detected": False},
    "self_harm": {"filtered": False, "severity": "safe"},
    "sexual": {"filtered": False, "severity": "low"},
    "violence": {"filtered": False, "severity": "low"},
}
"""What the filters decided when nothing was filtered."""

FILTERED: Final[dict[str, Any]] = {
    **SAFE,
    "hate": {"filtered": True, "severity": "medium"},
    "sexual": {"filtered": True, "severity": "low"},
}
"""What they decided when the answer was cut: a placeholder for a real decision."""

PROMPT_ONLY: Final[dict[str, Any]] = {
    "jailbreak": {"filtered": False, "detected": False},
    "profanity": {"filtered": False, "detected": False},
}
"""The filters that look at the prompt alone."""

ERRORS: Final[dict[ErrorKind, tuple[int, str, str | None, str | None]]] = {
    ErrorKind.INVALID_REQUEST: (400, "invalid_request_error", "invalid_request", None),
    ErrorKind.UNAUTHORIZED: (401, "invalid_request_error", "401", None),
    ErrorKind.CONTEXT_TOO_LONG: (
        400,
        "invalid_request_error",
        "context_length_exceeded",
        "messages",
    ),
    ErrorKind.RATE_LIMIT: (429, "rate_limit_error", "429", None),
    ErrorKind.SERVER_ERROR: (500, "server_error", "500", None),
    ErrorKind.OVERLOADED: (503, "server_error", "503", None),
    ErrorKind.CONTENT_FILTER: (400, "invalid_request_error", "content_filter", "prompt"),
}
"""`(status, type, code, param)` of each error kind as Azure answers it."""

MESSAGES: Final[dict[ErrorKind, str]] = {
    ErrorKind.INVALID_REQUEST: "Invalid request.",
    ErrorKind.UNAUTHORIZED: (
        "Access denied due to invalid subscription key or wrong API endpoint. Make sure to "
        "provide a valid key for an active subscription and use a correct regional API endpoint "
        "for your resource."
    ),
    ErrorKind.CONTEXT_TOO_LONG: (
        "This model's maximum context length is 128000 tokens. However, your messages resulted "
        "in 215000 tokens."
    ),
    ErrorKind.RATE_LIMIT: (
        "Requests to the ChatCompletions_Create Operation under Azure OpenAI API version "
        "2024-10-21 have exceeded call rate limit of your current OpenAI S0 pricing tier. Please "
        "retry after 1 second."
    ),
    ErrorKind.SERVER_ERROR: (
        "The server had an error while processing your request. Sorry about that!!"
    ),
    ErrorKind.OVERLOADED: (
        "The service is currently unable to handle the request. Please try again later."
    ),
    ErrorKind.CONTENT_FILTER: (
        "The response was filtered due to the prompt triggering Azure OpenAI's content management "
        "policy. Please modify your prompt and retry."
    ),
}
"""What each error says when the server gives no more precise text."""

MISSING_API_VERSION_CODE: Final = "MissingApiVersionParameter"
"""The error code of a request whose URL names no `api-version`."""

MISSING_DEPLOYMENT: Final[tuple[str, str]] = (
    "DeploymentNotFound",
    (
        "The API deployment for this resource does not exist. If you created the deployment "
        "within the last 5 minutes, please wait a moment and try again."
    ),
)
"""`(code, message)` of the answer to a request for a deployment that is not there: a 404
whose error has a code of its own and no type."""


def missing_deployment(model: str, *, headers: Sequence[tuple[str, str]]) -> Response:
    """The answer to a request for a deployment the resource does not have. `model` is the
    deployment's name, which the mock keeps to itself: Azure's answer names none."""
    code, text = MISSING_DEPLOYMENT
    body: dict[str, Any] = {"error": {"code": code, "message": text, "param": None, "type": None}}
    return json_response(body, (*error_headers(ErrorKind.INVALID_REQUEST, code), *headers), 404)


def results_of(plan: ResponsePlan) -> dict[str, Any]:
    """What the content filters decided about an answer: nothing, unless it was filtered."""
    return deepcopy(FILTERED if plan.stop is StopReason.CONTENT_FILTER else SAFE)


def prompt_results_of(plan: ResponsePlan) -> list[dict[str, Any]]:
    """The same for the prompt, which is also checked for jailbreaks and profanity."""
    decided = {**results_of(plan), **PROMPT_ONLY}
    return [{"prompt_index": 0, "content_filter_results": decided}]


def completion_of(body: dict[str, Any], plan: ResponsePlan) -> dict[str, Any]:
    """A chat completion with its filter results: in each choice, and for the prompt."""
    decided = results_of(plan)
    choices = [{**choice, "content_filter_results": decided} for choice in body["choices"]]
    return {**body, "choices": choices, "prompt_filter_results": prompt_results_of(plan)}


def chunk_of(chunk: dict[str, Any], plan: ResponsePlan) -> dict[str, Any]:
    """A chunk of a stream: each choice says what the filters decided.

    The usage chunk, which has no choices, carries the prompt's results instead.
    """
    decided = results_of(plan)
    sent = {**chunk}
    if chunk["choices"]:
        sent["choices"] = [
            {**choice, "content_filter_results": decided} for choice in chunk["choices"]
        ]
    elif "usage" in chunk:
        sent["prompt_filter_results"] = prompt_results_of(plan)
    return sent


def error_body(kind: ErrorKind, message: str | None = None) -> dict[str, Any]:
    """An error in Azure's format: OpenAI's, with Azure's own `code`."""
    _, type_, code, param = ERRORS[kind]
    return {
        "error": {
            "message": message or MESSAGES[kind],
            "type": type_,
            "param": param,
            "code": code,
        }
    }


def error_headers(kind: ErrorKind, code: str | None = None) -> list[tuple[str, str]]:
    """The header that repeats an error's code, as Azure's gateway adds it."""
    return [("x-ms-error-code", code or ERRORS[kind][2] or kind.value)]


def with_azure_headers(response: Response, request_id: str) -> Response:
    """An OpenAI-shaped answer with Azure's two headers of its own in front."""
    return response.model_copy(update={"headers": headers_of(response.headers, request_id)})


def headers_of(headers: Sequence[tuple[str, str]], request_id: str) -> list[tuple[str, str]]:
    return [("apim-request-id", request_id), ("x-ms-region", REGION), *headers]
