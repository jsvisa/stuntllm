"""The embeddings answers, built from a response plan, and how their requests are read.

Three methods answer a vector for each text:

- `embedContent`: one text, answered as `{"embedding": {"values": [...]}}`;
- `batchEmbedContents`: a list of requests, each with its text and its settings, answered as
  `{"embeddings": [...]}`.

The Gemini API puts a request's settings beside its text; Vertex AI puts them under
`embedContentConfig`, in both methods.
- `predict`, which only Vertex AI serves for its text embeddings models: a list of instances,
  each a plain string, answered as `{"predictions": [...]}`. What is scripted for it is what
  it is billed by, the count of its billable characters, which a test sets or the mock counts.

The vectors are the mock's fixed ones, reproducible and not a model's.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, Final

from pydantic import Field

from stuntllm.core.directives import strings_of
from stuntllm.core.plan import RequestDescription, ResponsePlan
from stuntllm.protocols.gemini_compat.request import markers
from stuntllm.transports.samples import vector

DEFAULT_DIMENSIONS = 768
"""How long a vector is, for every embedding model but one family, unless a request asks for
less. It is also the longest such a model answers."""

GEMINI_EMBEDDING_DIMENSIONS = 3072
"""How long the vectors of the `gemini-embedding` models are, and the longest they answer."""

GEMINI_EMBEDDING: Final = "gemini-embedding"
"""How the ids of the one family that answers longer vectors start."""


class EmbedRequest(RequestDescription):
    """An embeddings request: how many texts there are, and how long each vector is."""

    lengths: Annotated[tuple[int, ...], Field(min_length=1)] = (DEFAULT_DIMENSIONS,)
    """The length asked for each vector, one per text; a text that asked for none gets the
    model's own default."""
    characters: int = 0
    """How many characters the texts hold, when they are plain strings: what `predict` bills."""


def limit_of(model: str) -> int:
    """How long the model's vectors are when the request does not say, which is also the longest
    it answers."""
    return GEMINI_EMBEDDING_DIMENSIONS if GEMINI_EMBEDDING in model else DEFAULT_DIMENSIONS


def embed_description(
    protocol: str, operation: str, model: str, body: Mapping[str, Any]
) -> EmbedRequest:
    """An `embedContent` request. A marker may sit in its content, which is one text.

    The Gemini API puts the settings beside the content, Vertex AI under `embedContentConfig`.
    """
    return EmbedRequest(
        protocol=protocol,
        operation=operation,
        model=model,
        lengths=(_length(settings_of(body).get("outputDimensionality"), model),),
        body_markers=markers(body.get("content")),
    )


def batch_description(
    protocol: str, operation: str, model: str, body: Mapping[str, Any]
) -> EmbedRequest:
    """A `batchEmbedContents` request. A marker may sit in the last of its requests."""
    requests = objects(body.get("requests"))
    return EmbedRequest(
        protocol=protocol,
        operation=operation,
        model=model,
        lengths=tuple(
            _length(settings_of(item).get("outputDimensionality"), model) for item in requests
        )
        or (limit_of(model),),
        body_markers=markers(last_content(requests)),
    )


def predict_description(
    protocol: str, operation: str, model: str, body: Mapping[str, Any]
) -> EmbedRequest:
    """A `predict` request. A marker may sit in the last of its instances.

    One setting says how long every vector is, as `predict` takes one setting for all of them.
    """
    instances = objects(body.get("instances"))
    parameters = body.get("parameters")
    settings = parameters if isinstance(parameters, Mapping) else {}
    return EmbedRequest(
        protocol=protocol,
        operation=operation,
        model=model,
        lengths=(_length(settings.get("outputDimensionality"), model),) * max(1, len(instances)),
        characters=sum(
            len(text)
            for text in (item.get("content") for item in instances)
            if isinstance(text, str)
        ),
        body_markers=markers(last_content(instances)),
    )


def settings_of(request: Mapping[str, Any]) -> Mapping[str, Any]:
    """Where a request keeps its settings: beside the text, or under `embedContentConfig`."""
    config = request.get("embedContentConfig")
    return config if isinstance(config, Mapping) else request


def objects(value: object) -> list[dict[str, Any]]:
    """The objects in a list; anything else in it is skipped."""
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def last_content(items: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The last item that holds a text: where a body marker may sit."""
    return next((item for item in reversed(items) if any(strings_of(item.get("content")))), None)


def _length(asked: object, model: str) -> int:
    """A length from a request, or the model's own when the request gives none it can answer."""
    longest = limit_of(model)
    if isinstance(asked, int) and not isinstance(asked, bool) and 0 < asked <= longest:
        return asked
    return longest


def embedding_body(plan: ResponsePlan) -> dict[str, Any]:
    """An `embedContent` answer: the one vector, and the tokens of the text."""
    return {"embedding": {"values": _values(plan, 0)}, **usage_of(plan)}


def batch_body(plan: ResponsePlan) -> dict[str, Any]:
    """A `batchEmbedContents` answer: a vector for each request."""
    return {
        "embeddings": [{"values": _values(plan, index)} for index in range(_texts(plan))],
        **usage_of(plan),
    }


def predict_body(plan: ResponsePlan) -> dict[str, Any]:
    """A `predict` answer: a prediction for each instance, and what the request is billed by."""
    return {
        "predictions": [
            {
                "embeddings": {"values": _values(plan, index)},
                "safetyAttributes": {"blocked": False, "categories": [], "scores": []},
            }
            for index in range(_texts(plan))
        ],
        "metadata": {"billableCharacterCount": characters_of(plan)},
    }


def usage_of(plan: ResponsePlan) -> dict[str, Any]:
    """The usage of an embeddings answer: only the text was counted, nothing was generated."""
    return {
        "usageMetadata": {
            "promptTokenCount": plan.usage.input_tokens,
            "totalTokenCount": plan.usage.input_tokens,
        }
    }


def characters_of(plan: ResponsePlan) -> int:
    """The billable characters: what the test set, else as many as the texts hold."""
    if plan.usage.characters:
        return plan.usage.characters
    request = plan.request
    return request.characters if isinstance(request, EmbedRequest) else 0


def _texts(plan: ResponsePlan) -> int:
    request = plan.request
    return len(request.lengths) if isinstance(request, EmbedRequest) else 1


def _values(plan: ResponsePlan, index: int) -> list[float]:
    request = plan.request
    lengths = request.lengths if isinstance(request, EmbedRequest) else (DEFAULT_DIMENSIONS,)
    return vector(index, lengths[min(index, len(lengths) - 1)])
