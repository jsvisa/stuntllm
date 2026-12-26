"""What a codec produces: an encoded response, and the half of a codec that makes one."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from pydantic import BaseModel

from stuntllm.core import models
from stuntllm.core.faults import ErrorKind

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

    from stuntllm.core.plan import ResponsePlan


class Response(BaseModel):
    """A complete HTTP response as a codec encodes it."""

    model_config = models.STRICT

    status: int = 200
    headers: tuple[tuple[str, str], ...] = ()
    body: bytes = b""


class Encoder(Protocol):
    """The encoding half of a codec: a plan in, the protocol's wire format out."""

    def encode(self, plan: ResponsePlan) -> Response:
        """The non-streaming response."""
        ...

    def stream(self, plan: ResponsePlan) -> AsyncIterator[bytes]:
        """The frames of the streaming response, in order."""
        ...

    def stream_headers(self, plan: ResponsePlan) -> Sequence[tuple[str, str]]:
        """The headers of the streaming response."""
        ...

    def stream_error(self, plan: ResponsePlan, kind: ErrorKind, after: int) -> bytes:
        """The provider's own error event inside a stream that already started.

        `after` is how many events the stream sent before the error.
        """
        ...

    def error(
        self,
        kind: ErrorKind,
        message: str | None = None,
        status: int | None = None,
        retry_after: int | None = None,
    ) -> Response:
        """The provider's status, headers and body for an error kind.

        `message` replaces the provider's default text (the server uses it to say what was
        wrong with a request); `status` replaces the kind's default status; `retry_after` is
        the number of seconds a rate-limit answer sends in `retry-after`.
        """
        ...

    def limit_error(self, plan: ResponsePlan) -> Response:
        """The protocol's own answer to a plan whose error is a subscription's limit, which
        names the window that is used up and the plan. Sent without `retry-after`.

        Only an encoder that answers the kind (`Codec.answers`) is asked.
        """
        ...
