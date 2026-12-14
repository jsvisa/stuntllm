"""OpenAI's error format."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from stuntllm.core.faults import ErrorKind
from stuntllm.core.response import Response
from stuntllm.protocols.base import json_response
from stuntllm.protocols.openai_compat.http import rate_limited, response_headers

ERRORS: dict[ErrorKind, tuple[int, str, str | None, str | None]] = {
    ErrorKind.INVALID_REQUEST: (400, "invalid_request_error", None, None),
    ErrorKind.UNAUTHORIZED: (401, "invalid_request_error", "invalid_api_key", None),
    ErrorKind.CONTEXT_TOO_LONG: (
        400,
        "invalid_request_error",
        "context_length_exceeded",
        "messages",
    ),
    ErrorKind.RATE_LIMIT: (429, "requests", "rate_limit_exceeded", None),
    ErrorKind.SERVER_ERROR: (500, "server_error", None, None),
    ErrorKind.OVERLOADED: (503, "server_error", None, None),
}
"""`(status, type, code, param)` of each error kind as Chat Completions reports it."""

RESPONSES_ERRORS: dict[ErrorKind, tuple[int, str, str | None, str | None]] = {
    **ERRORS,
    ErrorKind.CONTEXT_TOO_LONG: (400, "invalid_request_error", "context_length_exceeded", None),
    ErrorKind.SERVER_ERROR: (500, "server_error", "server_error", None),
    ErrorKind.OVERLOADED: (503, "server_error", "server_error", None),
}
"""The same for the Responses API, which always names a server error's code."""

ERROR_MESSAGES: dict[ErrorKind, str] = {
    ErrorKind.INVALID_REQUEST: "Invalid request.",
    ErrorKind.UNAUTHORIZED: (
        "Incorrect API key provided. You can find your API key at "
        "https://platform.openai.com/account/api-keys."
    ),
    ErrorKind.CONTEXT_TOO_LONG: (
        "This model's maximum context length is 128000 tokens. However, your messages resulted "
        "in 215000 tokens."
    ),
    ErrorKind.RATE_LIMIT: (
        "Rate limit reached for this model in organization on requests per min (RPM): Limit "
        "5000, Used 5000, Requested 1."
    ),
    ErrorKind.SERVER_ERROR: "The server had an error while processing your request.",
    ErrorKind.OVERLOADED: "The engine is currently overloaded, please try again later.",
}
"""What each error says when the server gives no more precise text."""

Table = dict[ErrorKind, tuple[int, str, str | None, str | None]]

MISSING_MODEL = "The model `{model}` does not exist or you do not have access to it."
"""What OpenAI says of a model it does not serve, naming it between backticks."""

MODEL_NOT_FOUND: Table = {
    ErrorKind.INVALID_REQUEST: (404, "invalid_request_error", "model_not_found", None)
}
"""The answer to a request for such a model: a 404 whose code is `model_not_found`."""


def error_body(
    kind: ErrorKind, message: str | None = None, *, table: Table = ERRORS
) -> dict[str, Any]:
    """An error in OpenAI's format: what went wrong, its type, and where when it is the
    request's."""
    _, type_, code, param = table[kind]
    return {
        "error": {
            "message": message or ERROR_MESSAGES[kind],
            "type": type_,
            "param": param,
            "code": code,
        }
    }


def responses_error_body(
    kind: ErrorKind, message: str | None = None, *, table: Table = RESPONSES_ERRORS
) -> dict[str, Any]:
    """An error of the Responses API, whose fields come in its own order."""
    error = error_body(kind, message, table=table)["error"]
    return {
        "error": {
            "code": error["code"],
            "message": error["message"],
            "param": None,
            "type": error["type"],
        }
    }


def error_response(
    kind: ErrorKind,
    message: str | None = None,
    status: int | None = None,
    retry_after: int | None = None,
    *,
    request_id: str,
    table: Table = ERRORS,
    body_of: Callable[[ErrorKind, str | None], dict[str, Any]] = error_body,
) -> Response:
    """A complete error answer for any OpenAI-shaped protocol."""
    sent = response_headers(request_id)
    if kind is ErrorKind.RATE_LIMIT:
        sent = rate_limited(sent, retry_after if retry_after is not None else 1)
    if kind is ErrorKind.OVERLOADED:
        # A test may name Anthropic's 529; OpenAI's formats answer an overload with 503.
        status = None
    return json_response(
        body_of(kind, message), sent, status if status is not None else table[kind][0]
    )


def missing_model(model: str, *, request_id: str, responses: bool = False) -> Response:
    """The answer to a request for a model the provider does not serve: a 404 whose code is
    `model_not_found`, in Chat Completions' format or, with `responses`, in the Responses
    API's, whose fields come in another order."""
    text = MISSING_MODEL.format(model=model)
    error = (
        responses_error_body(ErrorKind.INVALID_REQUEST, text, table=MODEL_NOT_FOUND)
        if responses
        else error_body(ErrorKind.INVALID_REQUEST, text, table=MODEL_NOT_FOUND)
    )
    return json_response(error, response_headers(request_id), 404)
