"""The Gemini API: `generateContent` and its sibling methods on `/v1beta/models/…`.

The developer API of Google's Gemini models serves each method on a model's own resource:
`/v1beta/models/gemini-2.5-flash:generateContent`. The body, the answer and the errors are the
Gemini shape, which `gemini_compat` holds; Vertex AI serves the same shape on other paths, and
`vertex_ai` is its codec.
"""

from __future__ import annotations

from typing import ClassVar

from stuntllm.protocols.base import Route
from stuntllm.protocols.gemini_compat import response
from stuntllm.protocols.gemini_compat.codec import GoogleCodec
from stuntllm.protocols.gemini_compat.request import METHODS, PREDICT

VERSIONS = ("v1beta", "v1")
"""The API versions the routes of this codec sit under."""

COLLECTIONS = ("models", "tunedModels")
"""What a model's resource starts with: a model of Google's, or one tuned by the test."""


class GeminiCodec(GoogleCodec):
    """The Gemini API: `generateContent`, `streamGenerateContent`, `countTokens` and embeddings."""

    name: ClassVar[str] = "gemini"
    style: ClassVar[response.Style] = response.Style(response_id=True)
    methods: ClassVar[tuple[str, ...]] = tuple(method for method in METHODS if method != PREDICT)

    def routes(self) -> tuple[Route, ...]:
        return tuple(
            Route("POST", f"/{version}/{collection}/{{{self.parameter}}}", collection)
            for version in VERSIONS
            for collection in COLLECTIONS
        )
