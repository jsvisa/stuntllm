"""What every Bedrock Runtime answer carries: headers, errors, and the framing of a stream."""

from __future__ import annotations

import re
import uuid
from typing import Any

from stuntllm.core import jsonio
from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import token_hex
from stuntllm.core.response import Response
from stuntllm.protocols.base import IncomingRequest, RefusedError
from stuntllm.transports import aws_eventstream as aws

EVENT_STREAM_TYPE = "application/vnd.amazon.eventstream"
LATENCY_MS = "5"

SIGV4 = re.compile(
    r"^AWS4-HMAC-SHA256 "
    r"Credential=[^,\s]+/bedrock/aws4_request,\s*"
    r"SignedHeaders=[^,\s]+,\s*"
    r"Signature=[0-9a-f]{64}$"
)
"""The form of a SigV4 `Authorization` header. Only the form is checked, never the signature."""

ERRORS: dict[ErrorKind, tuple[int, str]] = {
    ErrorKind.INVALID_REQUEST: (400, "ValidationException"),
    ErrorKind.UNAUTHORIZED: (403, "AccessDeniedException"),
    ErrorKind.CONTEXT_TOO_LONG: (400, "ValidationException"),
    ErrorKind.RATE_LIMIT: (429, "ThrottlingException"),
    ErrorKind.SERVER_ERROR: (500, "InternalServerException"),
    ErrorKind.OVERLOADED: (503, "ServiceUnavailableException"),
    ErrorKind.CONTENT_FILTER: (400, "ValidationException"),
}
"""`(status, exception type)` of each error kind, as the service model lists them.

A content filter is an error only for a model whose answer has no stop reason to say it with,
such as an image model; a text model ends its message with a stop reason instead.
"""

ERROR_MESSAGES: dict[ErrorKind, str] = {
    ErrorKind.INVALID_REQUEST: (
        "The input fails to satisfy the constraints specified by the AWS service."
    ),
    ErrorKind.UNAUTHORIZED: (
        "You don't have access to the model with the modelId that you submitted. Make sure that "
        "you have the required permissions to perform the request and try again."
    ),
    ErrorKind.CONTEXT_TOO_LONG: "Input is too long for requested model.",
    ErrorKind.RATE_LIMIT: "Too many requests, please wait before trying again.",
    ErrorKind.SERVER_ERROR: "The model produced an error while processing the request.",
    ErrorKind.OVERLOADED: "The service is temporarily unavailable. Please try again later.",
    ErrorKind.CONTENT_FILTER: (
        "The model generated content which violates the content moderation policy. Please try "
        "again with a different prompt."
    ),
}

STREAM_EXCEPTIONS: dict[ErrorKind, str] = {
    ErrorKind.INVALID_REQUEST: "validationException",
    ErrorKind.UNAUTHORIZED: "validationException",
    ErrorKind.CONTEXT_TOO_LONG: "validationException",
    ErrorKind.RATE_LIMIT: "throttlingException",
    ErrorKind.SERVER_ERROR: "internalServerException",
    ErrorKind.OVERLOADED: "serviceUnavailableException",
    ErrorKind.CONTENT_FILTER: "validationException",
}
"""How each error kind is raised inside a stream. An event stream names an exception by the
member it is in the operation's output, and the SDK can read only those names."""

UNSIGNED = (
    "The request is not signed the way Bedrock expects: no Authorization header in SigV4's "
    "form (AWS4-HMAC-SHA256 Credential=..., SignedHeaders=..., Signature=...)."
)

INVALID_MODEL = "The provided model identifier is invalid."
"""What Converse and InvokeModel answer a model they do not serve: a 400 `ValidationException`
that names no model and has no type of its own, so only its message tells it apart."""


def request_id_of(plan_id: str) -> str:
    """The `x-amzn-requestid` of an answer: a UUID made from the plan's id."""
    return str(uuid.UUID(hex=plan_id.rjust(32, "0")[:32]))


def response_headers(request_id: str, *, invoked: bool = True) -> list[tuple[str, str]]:
    """The headers of an answer: the service's request id, and how long the invocation took.
    An answer that ran no model, a job's status say, leaves the latency out."""
    headers = [("x-amzn-requestid", request_id)]
    if invoked:
        headers.append(("x-amzn-bedrock-invocation-latency", LATENCY_MS))
    return headers


def stream_headers(request_id: str) -> list[tuple[str, str]]:
    """The headers of a stream.

    Besides the usual `Content-Type`, the service model reads the stream's type from
    `X-Amzn-Bedrock-Content-Type`, so a stream carries both.
    """
    return [
        ("content-type", EVENT_STREAM_TYPE),
        ("x-amzn-bedrock-content-type", EVENT_STREAM_TYPE),
        *response_headers(request_id),
    ]


def require_sigv4(request: IncomingRequest) -> None:
    """Refuse a request whose `Authorization` is not a SigV4 header, in form only."""
    authorization = request.header("authorization")
    if authorization is None or not SIGV4.match(authorization):
        raise RefusedError(ErrorKind.UNAUTHORIZED, UNSIGNED)


def error_response(
    kind: ErrorKind,
    message: str | None = None,
    status: int | None = None,
    retry_after: int | None = None,
) -> Response:
    """An error in the service's rest-json format: the type in a header, the text in the body."""
    default_status, exception_type = ERRORS[kind]
    headers = [
        ("x-amzn-errortype", exception_type),
        *response_headers(str(uuid.UUID(hex=token_hex()))),
    ]
    if kind is ErrorKind.RATE_LIMIT:
        headers.append(("retry-after", str(retry_after if retry_after is not None else 1)))
    if kind is ErrorKind.OVERLOADED:
        # A test may name Anthropic's 529; Bedrock answers an overload with 503.
        status = None
    body: dict[str, Any] = {"message": message or ERROR_MESSAGES[kind]}
    return Response(
        status=default_status if status is None else status,
        headers=tuple(headers),
        body=jsonio.dumps(body).encode(),
    )


def event(event_type: str, payload: dict[str, Any]) -> bytes:
    """One event of a stream, in the AWS event stream framing."""
    return aws.event(event_type, jsonio.dumps(payload).encode())


def missing_model_response() -> Response:
    """The answer to a request for a model the provider does not serve."""
    return error_response(ErrorKind.INVALID_REQUEST, INVALID_MODEL)


def not_found_response(message: str) -> Response:
    """The answer to a request for something else the provider does not have, such as an
    operation it does not serve: a `ResourceNotFoundException` at 404."""
    return Response(
        status=404,
        headers=(
            ("x-amzn-errortype", "ResourceNotFoundException"),
            *response_headers(str(uuid.UUID(hex=token_hex()))),
        ),
        body=jsonio.dumps({"message": message}).encode(),
    )


def stream_exception(kind: ErrorKind, message: str | None = None) -> bytes:
    """An exception raised in the middle of a stream, as the SDK reads it."""
    text = message or ERROR_MESSAGES[kind]
    return aws.exception(STREAM_EXCEPTIONS[kind], jsonio.dumps({"message": text}).encode())


def not_found(
    kind: str,
    identifier: str,
    *,
    exception: str = "ResourceNotFoundException",
    status: int = 404,
) -> Response:
    """The service's answer to a request for something the mock does not have.

    Most of its operations name that a `ResourceNotFoundException`; the asynchronous
    invocation's one answers a `ValidationException` at 400.
    """
    message = f"The specified {kind} '{identifier}' does not exist."
    return Response(
        status=status,
        headers=(
            ("x-amzn-errortype", exception),
            *response_headers(request_id_of(token_hex())),
        ),
        body=jsonio.dumps({"message": message}).encode(),
    )
