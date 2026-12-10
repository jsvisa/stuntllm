"""Amazon Titan embeddings through InvokeModel: G1, V1 and V2.

A request carries the text to embed; the answer carries its vector and how many tokens the text
was. V2 may be asked for a length, and for its vectors in more forms than floats.

- `amazon.titan-embed-g1-text-v1`, `amazon.titan-embed-text-v1`: 1536 floats.
- `amazon.titan-embed-text-v2:0`: 256, 512 or 1024 floats, 1024 unless asked otherwise.
"""

from __future__ import annotations

import base64
from typing import Any, Final

from stuntllm.core.directives import strings_of
from stuntllm.core.plan import RequestDescription, ResponsePlan
from stuntllm.transports.samples import vector

V2: Final = "amazon.titan-embed-text-v2"
DEFAULT_LENGTH: Final = 1536
V2_LENGTHS: Final[tuple[int, ...]] = (256, 512, 1024)
V2_DEFAULT_LENGTH: Final = 1024


class TitanEmbeddingsRequest(RequestDescription):
    """A Titan embeddings request: how long a vector is asked for, and in what forms."""

    dimensions: int = DEFAULT_LENGTH
    forms: tuple[str, ...] = ()
    """The `embeddingTypes` asked for; empty for floats alone."""


def describe(
    protocol: str, operation: str, model: str, body: dict[str, Any]
) -> TitanEmbeddingsRequest:
    """A Titan embeddings request. A marker may sit in the text to embed, or in `metadata`."""
    second = model.startswith(V2)
    asked = body.get("dimensions")
    config = body.get("embeddingConfig")
    settings = config if isinstance(config, dict) else {}
    length = settings.get("outputEmbeddingLength", asked)
    valid = (
        length
        if second and length in V2_LENGTHS
        else V2_DEFAULT_LENGTH
        if second
        else DEFAULT_LENGTH
    )
    forms = settings.get("embeddingTypes")
    return TitanEmbeddingsRequest(
        protocol=protocol,
        operation=operation,
        model=model,
        dimensions=valid,
        forms=tuple(form for form in forms if isinstance(form, str))
        if isinstance(forms, list)
        else (),
        body_markers=_markers_of(body.get("inputText"), body.get("metadata")),
    )


def _markers_of(*places: object) -> tuple[Any, ...]:
    return tuple(place for place in places if any(strings_of(place)))


def body_of(plan: ResponsePlan) -> dict[str, Any]:
    """A Titan embeddings answer: the vector, and the count of the input's tokens."""
    request = plan.request
    assert isinstance(request, TitanEmbeddingsRequest)
    values = vector(0, request.dimensions)
    answer: dict[str, Any] = {
        "embedding": values,
        "inputTextTokenCount": plan.usage.input_tokens,
    }
    if request.forms:
        answer["embeddingByType"] = {form: in_form(values, form) for form in request.forms}
    return answer


def in_form(values: list[float], form: str) -> Any:
    """A vector in one of the forms V2 answers: floats, or its sign bits packed and base64."""
    if form != "binary":
        return values
    bits = "".join("1" if value >= 0 else "0" for value in values)
    bits += "0" * (-len(bits) % 8)
    packed = int(bits, 2).to_bytes(len(bits) // 8, "big") if bits else b""
    return base64.b64encode(packed).decode()
