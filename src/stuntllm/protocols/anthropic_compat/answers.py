"""What every answer of an Anthropic-shaped codec carries: its headers, and its errors.

The Messages codec builds these in its own methods. The Files and the Message Batches codecs
take them from here, so the same error reads the same on each of the three.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from stuntllm.core.faults import ErrorKind
from stuntllm.core.response import Response
from stuntllm.protocols.anthropic_compat import message
from stuntllm.protocols.base import json_response

NOT_FOUND = "not_found_error"


def response_headers(request_id: str) -> list[tuple[str, str]]:
    """The headers an answer carries: its request id and the rate limits."""
    return [("request-id", f"req_{request_id}"), *message.RATE_LIMIT_HEADERS]


def error_response(
    kind: ErrorKind,
    text: str | None = None,
    status: int | None = None,
    retry_after: int | None = None,
    *,
    request_id: str,
) -> Response:
    """An error in Anthropic's format: the kind's own status, type and text."""
    default_status, _ = message.ERRORS[kind]
    headers = response_headers(request_id)
    if kind is ErrorKind.RATE_LIMIT:
        headers = [(name, "0" if name.endswith("remaining") else value) for name, value in headers]
        headers.append(("retry-after", str(retry_after if retry_after is not None else 1)))
    return json_response(
        message.error_body(kind, text), headers, status if status is not None else default_status
    )


def error_of(
    type_: str,
    text: str,
    *,
    request_id: str,
    status: int = 400,
    details: dict[str, Any] | None = None,
) -> Response:
    """An error Anthropic has a type of its own for, such as a file that is not there."""
    error: dict[str, Any] = {"type": type_, "message": text}
    if details is not None:
        error["details"] = details
    return json_response({"type": "error", "error": error}, response_headers(request_id), status)


def not_found(what: str, request_id: str, *, type_: str = NOT_FOUND, status: int = 404) -> Response:
    """The answer to a request for something the mock does not have."""
    text = (
        f"The {what} you specified could not be found. Please check the identifier and try again."
    )
    return error_of(type_, text, request_id=request_id, status=status)


def missing(message: str, *, request_id: str) -> Response:
    """The answer to a request for something a provider does not have, said in `message`: a
    path or a protocol it does not serve, or a model it does not know. Anthropic's 404."""
    return error_of(NOT_FOUND, message, request_id=request_id, status=404)


def rfc3339(seconds: int) -> str:
    """A time in the format Anthropic writes: RFC 3339, to the millisecond, in UTC."""
    moment = datetime.fromtimestamp(seconds, UTC)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z"


def stream_headers(request_id: str, content_type: str) -> Sequence[tuple[str, str]]:
    """The headers of a streamed answer."""
    return (("content-type", content_type), *response_headers(request_id))
