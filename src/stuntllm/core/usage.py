"""Token usage, and what else a provider bills.

A test sets the counts through the directive. Each protocol reports them in its own shape
(the codecs do that); these are the fields every text protocol can carry, named by what they
count rather than by one vendor's word for it.

Besides tokens, some answers are billed by what they contain: an image, a second of audio, a
character of text, a rerank's search unit. A test sets those the same way. They are not part
of `model_dump()`, which stays the token counts every text protocol reports; `to_json()` adds
each one that is set, and that is what the request log keeps.
"""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, Field

from stuntllm.core import models

DEFAULT_INPUT_TOKENS = 10
DEFAULT_OUTPUT_TOKENS = 5

MEASURES: tuple[tuple[str, type], ...] = (
    ("images", int),
    ("image_tokens", int),
    ("seconds", float),
    ("characters", int),
    ("search_units", int),
)
"""What is billed without counting tokens, and the type each is kept as."""

Count = Annotated[int, Field(strict=True, ge=0)]
Seconds = Annotated[float, Field(strict=True, ge=0)]


class Usage(BaseModel):
    """One answer's usage, with the meaning every vendor gives them.

    `input_tokens` and the two cache counts are three parts of one prompt: `input_tokens` is
    what was read from the prompt and served from no cache, `cache_read_tokens` what the
    provider's prompt cache answered, `cache_write_tokens` what this request wrote to it.
    `output_tokens` is everything generated, reasoning included; `reasoning_tokens` is the
    part of it that was reasoning.

    `images`, `seconds`, `characters` and `search_units` are what the answer is billed by
    where the provider bills by something other than tokens, and `image_tokens` is the part
    of the input that was an image where a provider reports it apart.
    """

    model_config = models.STRICT

    input_tokens: int = Field(default=DEFAULT_INPUT_TOKENS, ge=0)
    output_tokens: int = Field(default=DEFAULT_OUTPUT_TOKENS, ge=0)
    cache_read_tokens: int = Field(default=0, ge=0)
    cache_write_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)

    images: Count = Field(default=0, exclude=True)
    image_tokens: Count = Field(default=0, exclude=True)
    seconds: Seconds = Field(default=0, exclude=True)
    characters: Count = Field(default=0, exclude=True)
    search_units: Count = Field(default=0, exclude=True)

    @property
    def total_tokens(self) -> int:
        """The prompt, cached or not, plus the output."""
        return (
            self.input_tokens
            + self.cache_read_tokens
            + self.cache_write_tokens
            + self.output_tokens
        )

    def to_json(self) -> dict[str, Any]:
        """The usage as the request log keeps it: the token counts, and each other measure
        that is not zero."""
        counted: dict[str, Any] = self.model_dump()
        counted.update({name: getattr(self, name) for name, _ in MEASURES if getattr(self, name)})
        return counted


class MediaUsage(Usage):
    """The usage of an answer that is metered in seconds rather than in tokens: a generated
    video. It counts no tokens by default, and `seconds` is how long the video is."""

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    seconds: int = Field(default=0, ge=0)
