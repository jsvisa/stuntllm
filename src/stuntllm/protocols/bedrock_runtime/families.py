"""Which family of models an InvokeModel body belongs to, by the model's id.

`bedrock_invoke` serves one route for every model a `modelId` can name. The id says which body
the request carries, and so which module reads it. A model that is of none of these families is
served as Anthropic's Messages, which is what InvokeModel was built for.

The families are library modules: a codec imports them, and never another codec.
"""

from __future__ import annotations

from typing import Final, Protocol

from stuntllm.core.plan import RequestDescription, ResponsePlan
from stuntllm.protocols.bedrock_embeddings import cohere, titan
from stuntllm.protocols.bedrock_images import nova_canvas, titan_image


class Family(Protocol):
    """A family of InvokeModel models: how its requests are read and its answers written."""

    def describe(
        self, protocol: str, operation: str, model: str, body: dict[str, object]
    ) -> RequestDescription: ...

    def body_of(self, plan: ResponsePlan) -> dict[str, object]: ...


FAMILIES: Final[tuple[tuple[str, Family], ...]] = (
    ("amazon.titan-embed", titan),
    ("cohere.embed", cohere),
    ("amazon.titan-image-generator", titan_image),
    ("amazon.nova-canvas", nova_canvas),
)
"""How the ids of each family start, and the module that serves it."""


def family_of(model: str) -> Family | None:
    """The family `model` belongs to; None for a model of no family here."""
    return next((family for prefix, family in FAMILIES if model.startswith(prefix)), None)


def answers_images(model: str) -> bool:
    """Whether `model` answers images, which report no usage and have no stop reason."""
    return model.startswith(("amazon.titan-image-generator", "amazon.nova-canvas"))
