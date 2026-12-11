"""Anthropic's Models API: `GET /v1/models`, the list a discovery client may ask for."""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

from stuntllm.core.plan import RequestDescription, ResponsePlan
from stuntllm.core.response import Response
from stuntllm.protocols.anthropic_compat import answers
from stuntllm.protocols.base import Codec, IncomingRequest, Route, json_response

CREATED_AT = "2026-01-01T00:00:00Z"
"""The models' `created_at`, a fixed instant, as every value this mock answers is."""

MODELS: tuple[str, ...] = ("claude-sonnet-4-5", "claude-haiku-4-5")
"""The ids the list names. The mock answers every id, so the list is for discovery, not a
limit: a client may ask for any model it likes."""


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
            return json_response(model_object(model), headers)
        models = [model_object(model) for model in MODELS]
        return json_response(
            {
                "data": models,
                "first_id": models[0]["id"],
                "has_more": False,
                "last_id": models[-1]["id"],
            },
            headers,
        )


def model_object(model: str) -> dict[str, str]:
    """One Model object, Anthropic's fields."""
    return {"id": model, "type": "model", "display_name": model, "created_at": CREATED_AT}
