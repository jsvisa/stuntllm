"""Cohere embeddings through InvokeModel: the v3 models and the v4 one.

A request carries the texts to embed and what they are for (`input_type`); the answer carries
one vector per text and no token count.

- `cohere.embed-english-v3`, `cohere.embed-multilingual-v3`: 1024 floats, as a list of lists.
- `cohere.embed-v4:0`: 1536 floats, in the forms the request's `embedding_types` names, floats
  unless it names none, under a key per form.
"""

from __future__ import annotations

import base64
import uuid
from typing import Annotated, Any, Final

from pydantic import Field

from stuntllm.core.directives import strings_of
from stuntllm.core.plan import RequestDescription, ResponsePlan
from stuntllm.transports.samples import vector

V4: Final = "cohere.embed-v4"
V3_LENGTH: Final = 1024
V4_LENGTH: Final = 1536
FORMS: Final[tuple[str, ...]] = ("float", "int8", "uint8", "bit", "binary")


class CohereEmbeddingsRequest(RequestDescription):
    """A Cohere embeddings request: how many texts there are, and the vectors asked for."""

    texts: Annotated[int, Field(ge=1)] = 1
    dimensions: int = V3_LENGTH
    forms: tuple[str, ...] = ("float",)
    """The `embedding_types` asked for; floats alone unless the request says more."""
    fourth: bool = False
    """Whether the model is the v4 one, which answers under a key per form."""


def describe(
    protocol: str, operation: str, model: str, body: dict[str, Any]
) -> CohereEmbeddingsRequest:
    """A Cohere embeddings request. A marker may sit in the last of the texts, or in `metadata`."""
    texts = body.get("texts")
    last = texts[-1] if isinstance(texts, list) and texts else None
    fourth = model.startswith(V4)
    asked = body.get("embedding_types")
    forms = (
        tuple(form for form in asked if isinstance(form, str)) if isinstance(asked, list) else ()
    )
    return CohereEmbeddingsRequest(
        protocol=protocol,
        operation=operation,
        model=model,
        texts=len(texts) if isinstance(texts, list) and texts else 1,
        dimensions=V4_LENGTH if fourth else V3_LENGTH,
        forms=forms or ("float",),
        fourth=fourth,
        body_markers=_markers_of(last, body.get("metadata")),
    )


def _markers_of(*places: object) -> tuple[Any, ...]:
    return tuple(place for place in places if any(strings_of(place)))


def body_of(plan: ResponsePlan) -> dict[str, Any]:
    """A Cohere embeddings answer: a vector per text, and nothing about tokens."""
    request = plan.request
    assert isinstance(request, CohereEmbeddingsRequest)
    vectors = [vector(index, request.dimensions) for index in range(request.texts)]
    answer: dict[str, Any] = {}
    if request.fourth:
        answer["embeddings"] = {
            form: [in_form(values, form) for values in vectors] for form in request.forms
        }
        answer["response_type"] = (
            "embeddings_by_type" if len(request.forms) > 1 else "embeddings_float"
        )
    else:
        answer["embeddings"] = vectors
    answer["id"] = str(uuid.uuid5(uuid.NAMESPACE_URL, plan.id))
    return answer


def in_form(values: list[float], form: str) -> Any:
    """A vector in one of the forms v4 answers: floats, whole bytes, or packed bits."""
    if form == "int8":
        return [round(value * 127) for value in values]
    if form == "uint8":
        return [round(value * 127) + 128 for value in values]
    if form in ("bit", "binary"):
        bits = "".join("1" if value >= 0 else "0" for value in values)
        bits += "0" * (-len(bits) % 8)
        packed = int(bits, 2).to_bytes(len(bits) // 8, "big") if bits else b""
        return base64.b64encode(packed).decode()
    return values
