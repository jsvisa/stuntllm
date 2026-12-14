"""Google's OAuth token endpoint: `POST /token`, as google-auth refreshes a credential.

A client of Vertex AI carries a bearer token, and the client libraries refresh it against the
`token_uri` of their credential before the first request. A deployment's service-account or
authorized-user JSON names that URI, so pointing it at the mock keeps a gateway's code and
configuration as they are for the real vendor. The tests that came before this replaced the
refresh inside the process, which a deployed gateway cannot do.

Any grant is answered: the mock looks at no credential, here as everywhere. The answer is a
static bearer token and an `expires_in`, in the shape Google's endpoint answers
(https://developers.google.com/identity/protocols/oauth2/web-server#exchange-credentials-for-access-token):
`access_token`, `token_type` and `expires_in`, with the cache headers that say not to keep it.

A request's body carries the credential itself, a refresh token and a client secret. None of
it reaches the request log: the codec hides its body, and the log keeps the size and the type
and not one byte. Nor is the token it handed out kept as an answer.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any, ClassVar

from stuntllm.core.faults import ErrorKind
from stuntllm.core.jsonio import dumps
from stuntllm.core.plan import RequestDescription, ResponsePlan, TextBlock
from stuntllm.core.response import Response
from stuntllm.protocols.base import Codec, IncomingRequest, Route

ACCESS_TOKEN = "stuntllm-access-token"
"""The bearer token every grant is answered with. The directive's `text` replaces it."""

EXPIRES_IN = 3600
"""How long the token is good for, in seconds. The directive's `output` replaces it."""

ERRORS: dict[ErrorKind, tuple[int, str]] = {
    ErrorKind.INVALID_REQUEST: (400, "invalid_request"),
    ErrorKind.UNAUTHORIZED: (401, "invalid_client"),
    ErrorKind.CONTEXT_TOO_LONG: (400, "invalid_request"),
    ErrorKind.RATE_LIMIT: (429, "rate_limit_exceeded"),
    ErrorKind.SERVER_ERROR: (500, "internal_error"),
    ErrorKind.OVERLOADED: (503, "temporarily_unavailable"),
    ErrorKind.CONTENT_FILTER: (400, "invalid_request"),
}
"""`(status, error)` of each error kind, by Google's OAuth error codes
(https://developers.google.com/identity/protocols/oauth2/web-server#error-codes)."""

TOKEN = "/token"


class OAuthTokenCodec(Codec):
    """Google's OAuth token endpoint: any grant, a static bearer token."""

    name: ClassVar[str] = "oauth_token"
    credential: ClassVar[bool] = True
    hides_body: ClassVar[bool] = True

    def routes(self) -> tuple[Route, ...]:
        return (Route("POST", TOKEN, "token"),)

    def parse(self, request: IncomingRequest) -> RequestDescription:
        # Any body is a grant: a form, a JSON object, or nothing. None of it is a model's.
        return RequestDescription(protocol=self.name, operation="token", carries_tokens=False)

    def encode(self, plan: ResponsePlan) -> Response:
        return Response(
            status=200,
            headers=(
                ("content-type", "application/json; charset=utf-8"),
                ("cache-control", "no-store"),
                ("pragma", "no-store"),
            ),
            body=dumps(
                {
                    "access_token": _token_of(plan),
                    "token_type": "Bearer",
                    "expires_in": (
                        plan.directive.output
                        if "output" in plan.directive.model_fields_set
                        else EXPIRES_IN
                    ),
                }
            ).encode(),
        )

    def stream(self, plan: ResponsePlan) -> AsyncIterator[bytes]:
        # A token is never streamed; the codec interface asks every codec for an iterator.
        return _no_frames()

    def stream_headers(self, plan: ResponsePlan) -> Sequence[tuple[str, str]]:
        return ()

    def stream_error(self, plan: ResponsePlan, kind: ErrorKind, after: int) -> bytes:
        return self.error(kind).body

    def error(
        self,
        kind: ErrorKind,
        message: str | None = None,
        status: int | None = None,
        retry_after: int | None = None,
    ) -> Response:
        default_status, code = ERRORS[kind]
        headers: list[tuple[str, str]] = [
            ("content-type", "application/json; charset=utf-8"),
            ("cache-control", "no-store"),
        ]
        if kind is ErrorKind.RATE_LIMIT:
            headers.append(("retry-after", str(retry_after if retry_after is not None else 1)))
        body: dict[str, Any] = {"error": code}
        if message is not None:
            body["error_description"] = message
        return Response(
            status=default_status if status is None else status,
            headers=tuple(headers),
            body=dumps(body).encode(),
        )


def _token_of(plan: ResponsePlan) -> str:
    """The token: the text a directive asks for, when it asks for one, and the static token
    when it does not. A directive's own defaults are no more a token than `ok` is."""
    if "text" in plan.directive.model_fields_set:
        return "".join(block.text for block in plan.blocks if isinstance(block, TextBlock))
    return ACCESS_TOKEN


async def _no_frames() -> AsyncIterator[bytes]:
    """Nothing, as an async iterator: there is no frame to send."""
    frames: tuple[bytes, ...] = ()
    for frame in frames:
        yield frame
