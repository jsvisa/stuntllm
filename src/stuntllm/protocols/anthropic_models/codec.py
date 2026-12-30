"""Anthropic's Models API: `GET /v1/models`, the list a discovery client may ask for."""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan, token_hex
from stuntllm.core.response import Response
from stuntllm.protocols.anthropic_compat import answers
from stuntllm.protocols.base import Codec, IncomingRequest, Route, json_response

MODELS: tuple[str, ...] = ("claude-sonnet-4-5", "claude-haiku-4-5")
"""The ids `list` names and `retrieve` answers. Messages answer any model, so the list is for
discovery, not a limit; a retrieve of any other id is a 404, which a test may use as its own
kind of answer."""


class AnthropicModelsCodec(Codec):
    """The Models API in Anthropic's shape.

    A route claims the request when an `anthropic-*` header is on it, as the Files API does:
    Anthropic's SDK always sends one, and its Models API has a shape of its own.
    """

    name: ClassVar[str] = "anthropic_models"

    def routes(self) -> tuple[Route, ...]:
        return (
            Route("GET", "/v1/models", "list"),
            Route("GET", "/v1/models/{model_id}", "retrieve"),
        )

    def claims(self, headers: Sequence[tuple[str, str]]) -> bool:
        return any(name.startswith("anthropic-") for name, _ in headers)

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
        headers = answers.response_headers(plan.id)
        if plan.request.operation == "retrieve":
            model = plan.request.model
            if model not in MODELS:
                return answers.not_found("model", plan.id)
            return json_response(model_object(model, plan.created_at), headers)
        models = [model_object(model, plan.created_at) for model in MODELS]
        return json_response(
            {
                "data": models,
                "first_id": models[0]["id"],
                "has_more": False,
                "last_id": models[-1]["id"],
            },
            headers,
        )

    def error(
        self,
        kind: ErrorKind,
        message: str | None = None,
        status: int | None = None,
        retry_after: int | None = None,
    ) -> Response:
        return answers.error_response(kind, message, status, retry_after, request_id=token_hex())

    def not_found(self, message: str) -> Response:
        return answers.missing(message, request_id=token_hex())


def model_object(model: str, created_at: int) -> dict[str, str]:
    """One Model object, Anthropic's fields, `created_at` the answer's moment as the wall
    gives it, in the format Anthropic writes."""
    return {
        "id": model,
        "type": "model",
        "display_name": model,
        "created_at": answers.rfc3339(created_at),
        "lifecycle": "active",
    }
