"""Vertex AI: `generateContent` and its sibling methods on a project's publishers' models.

Vertex AI serves Google's models under `/v1/projects/{project}/locations/{location}/publishers/
{publisher}/models/{model}:generateContent`: the same body and the same answer as the Gemini
API, which `gemini_compat` holds. What is its own is the path, and `predict`, which its text
embeddings models answer instead of `embedContent`.
"""

from __future__ import annotations

from typing import ClassVar

from stuntllm.protocols.base import Route
from stuntllm.protocols.gemini_compat.codec import GoogleCodec
from stuntllm.protocols.gemini_compat.request import METHODS

VERSIONS = ("v1", "v1beta1", "v1beta")
"""The API versions the routes of this codec sit under; the SDKs ask for `v1beta1` by default."""

PUBLISHERS = "/projects/{project}/locations/{location}/publishers/{publisher}/models/{resource}"
"""A model of a publisher, in a project and a location: the global endpoint's path."""

ENDPOINT_PUBLISHERS = "/publishers/{publisher}/models/{resource}"
"""The same on a location's own endpoint, where the path needs no project or location."""


class VertexAICodec(GoogleCodec):
    """Vertex AI: `generateContent`, `streamGenerateContent`, `countTokens`, embeddings and
    `predict`."""

    name: ClassVar[str] = "vertex_ai"
    methods: ClassVar[tuple[str, ...]] = METHODS

    def routes(self) -> tuple[Route, ...]:
        return tuple(
            Route("POST", f"/{version}{path}", "vertex")
            for version in VERSIONS
            for path in (PUBLISHERS, ENDPOINT_PUBLISHERS)
        )
