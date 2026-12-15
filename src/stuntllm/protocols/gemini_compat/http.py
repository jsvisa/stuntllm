"""What an answer of the Gemini API and of Vertex AI carries around its body: the content
type, and the error format.

An error is one JSON object, `error`, with the HTTP status as a number (`code`), the text
(`message`) and a status name of Google's own (`status`), such as `RESOURCE_EXHAUSTED`. A rate
limit adds what was exhausted and how long to wait, in `details`.

Neither API reports its limits in response headers, so a codec of this family lists no
rate-limit headers: there is no place for what a test sets in `rate_limits`.
"""

from __future__ import annotations

from typing import Any, Final

from stuntllm.core import jsonio
from stuntllm.core.faults import ErrorKind
from stuntllm.core.response import Response
from stuntllm.transports import sse

JSON_TYPE = "application/json; charset=UTF-8"

ERRORS: Final[dict[ErrorKind, tuple[int, str]]] = {
    ErrorKind.INVALID_REQUEST: (400, "INVALID_ARGUMENT"),
    ErrorKind.UNAUTHORIZED: (401, "UNAUTHENTICATED"),
    ErrorKind.CONTEXT_TOO_LONG: (400, "INVALID_ARGUMENT"),
    ErrorKind.RATE_LIMIT: (429, "RESOURCE_EXHAUSTED"),
    ErrorKind.SERVER_ERROR: (500, "INTERNAL"),
    ErrorKind.OVERLOADED: (503, "UNAVAILABLE"),
}
"""`(status, Google's name for it)` of each error kind. A content filter is not an error here:
the answer says it was filtered."""

ERROR_MESSAGES: Final[dict[ErrorKind, str]] = {
    ErrorKind.INVALID_REQUEST: "The request is not valid.",
    ErrorKind.UNAUTHORIZED: (
        "Request is not authenticated. Please pass a valid API key or credentials."
    ),
    ErrorKind.CONTEXT_TOO_LONG: (
        "The input token count (215000) exceeds the maximum number of tokens allowed (1000000)."
    ),
    ErrorKind.RATE_LIMIT: "Resource has been exhausted (e.g. check quota).",
    ErrorKind.SERVER_ERROR: "An internal error has occurred.",
    ErrorKind.OVERLOADED: "The service is currently unavailable.",
}
"""What each error says when the server gives no more precise text."""

QUOTA_METRIC = "generate_content_free_tier_requests"
"""What a rate limit says was exhausted: a placeholder for the quota's own name."""

RETRY_INFO = "type.googleapis.com/google.rpc.RetryInfo"
QUOTA_FAILURE = "type.googleapis.com/google.rpc.QuotaFailure"


def response_headers() -> list[tuple[str, str]]:
    """The headers of an answer."""
    return [("content-type", JSON_TYPE)]


def stream_headers(as_array: bool) -> list[tuple[str, str]]:
    """The headers of a stream: a JSON array, or server-sent events."""
    if as_array:
        return response_headers()
    return [("content-type", sse.CONTENT_TYPE), *sse.STREAM_HEADERS]


def error_body(kind: ErrorKind, message: str | None = None, retry_after: int = 1) -> dict[str, Any]:
    """An error in Google's format: the status, the text, and the status name."""
    error: dict[str, Any] = {
        "code": ERRORS[kind][0],
        "message": message or ERROR_MESSAGES[kind],
        "status": ERRORS[kind][1],
    }
    if kind is ErrorKind.RATE_LIMIT:
        error["details"] = [
            {
                "@type": QUOTA_FAILURE,
                "violations": [
                    {
                        "quotaMetric": QUOTA_METRIC,
                        "quotaId": "GenerateRequestsPerDay",
                        "quotaValue": "0",
                    }
                ],
            },
            {"@type": RETRY_INFO, "retryDelay": f"{retry_after}s"},
        ]
    return {"error": error}


def error_response(
    kind: ErrorKind,
    message: str | None = None,
    status: int | None = None,
    retry_after: int | None = None,
) -> Response:
    """A complete error answer. A test may name another provider's status; these APIs answer
    an overload with 503."""
    seconds = retry_after if retry_after is not None else 1
    headers = response_headers()
    if kind is ErrorKind.RATE_LIMIT:
        headers.append(("retry-after", str(seconds)))
    sent_status = None if kind is ErrorKind.OVERLOADED else status
    return Response(
        status=ERRORS[kind][0] if sent_status is None else sent_status,
        headers=tuple(headers),
        body=jsonio.dumps(error_body(kind, message, seconds)).encode(),
    )


def not_found_response(message: str) -> Response:
    """The answer to a request for something that is not there: a 404 whose status name is
    Google's own, `NOT_FOUND`."""
    return Response(
        status=404,
        headers=tuple(response_headers()),
        body=jsonio.dumps(
            {"error": {"code": 404, "message": message, "status": "NOT_FOUND"}}
        ).encode(),
    )
