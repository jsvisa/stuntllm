"""OpenAI's Models API: `GET /v1/models`, the list a discovery client may ask for."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan, token_hex
from stuntllm.core.response import Response
from stuntllm.protocols.base import Codec, IncomingRequest, Route, json_response
from stuntllm.protocols.openai_compat import errors
from stuntllm.protocols.openai_compat.http import response_headers

MODELS: tuple[str, ...] = ("gpt-4o", "gpt-4o-mini")
"""The ids `list` names and `retrieve` answers. Completions answer any model, so the list is
for discovery, not a limit; a retrieve of any other id is a 404, which a test may use as its
own kind of answer."""


class OpenAIModelsCodec(Codec):
    """The Models API in OpenAI's shape.

    A route claims the request when no `anthropic-*` header is on it, as the Files API does:
    Anthropic's SDK always sends one, and its Models API has a shape of its own.
    """

    name: ClassVar[str] = "openai_models"

    def routes(self) -> tuple[Route, ...]:
        """Only the versioned paths: a bare `GET /models` would shadow the Gemini routes'
        `POST /models/{model}:generateContent` for a client that names no version, and turn
        that request's plain "no route" into a method mismatch."""
        return (
            Route("GET", "/v1/models", "list"),
            Route("GET", "/v1/models/{model_id}", "retrieve"),
        )

    def claims(self, headers: Sequence[tuple[str, str]]) -> bool:
        return not any(name.startswith("anthropic-") for name, _ in headers)

    def names_model(self, request: IncomingRequest) -> bool:
        return request.operation != "list"

    def parse(self, request: IncomingRequest) -> RequestDescription:
        return RequestDescription(
            protocol=self.name,
            operation=request.operation,
            model=request.params.get("model_id", ""),
            carries_tokens=False,
        )

    def encode(self, plan: ResponsePlan) -> Response:
        headers = response_headers(plan.id)
        if plan.request.operation == "retrieve":
            model = plan.request.model
            if model not in MODELS:
                return self._missing(plan.id, model)
            return json_response(model_object(model, plan.created_at), headers)
        models: list[dict[str, Any]] = [model_object(model, plan.created_at) for model in MODELS]
        return json_response({"object": "list", "data": models}, headers)

    def error(
        self,
        kind: ErrorKind,
        message: str | None = None,
        status: int | None = None,
        retry_after: int | None = None,
    ) -> Response:
        return errors.error_response(kind, message, status, retry_after, request_id=token_hex())

    def _missing(self, request_id: str, model: str) -> Response:
        """The answer for a model the list does not name, OpenAI's own fields."""
        body = {
            "error": {
                "message": f"The model '{model}' does not exist",
                "type": "invalid_request_error",
                "param": None,
                "code": "model_not_found",
            }
        }
        return json_response(body, response_headers(request_id), 404)


def model_object(model: str, created: int) -> dict[str, Any]:
    """One Model object, OpenAI's fields, `created` the answer's moment as the wall gives it."""
    return {"id": model, "object": "model", "created": created, "owned_by": "stuntllm"}
