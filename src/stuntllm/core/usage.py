"""Token usage.

A test sets the counts through the directive. Each protocol reports them in its own shape
(the codecs do that); these are the fields every text protocol can carry, named by what they
count rather than by one vendor's word for it.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from stuntllm.core import models

DEFAULT_INPUT_TOKENS = 10
DEFAULT_OUTPUT_TOKENS = 5


class Usage(BaseModel):
    """One answer's token counts, with the meaning every vendor gives them.

    `input_tokens` and the two cache counts are three parts of one prompt: `input_tokens` is
    what was read from the prompt and served from no cache, `cache_read_tokens` what the
    provider's prompt cache answered, `cache_write_tokens` what this request wrote to it.
    `output_tokens` is everything generated, reasoning included; `reasoning_tokens` is the
    part of it that was reasoning.
    """

    model_config = models.STRICT

    input_tokens: int = Field(default=DEFAULT_INPUT_TOKENS, ge=0)
    output_tokens: int = Field(default=DEFAULT_OUTPUT_TOKENS, ge=0)
    cache_read_tokens: int = Field(default=0, ge=0)
    cache_write_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)

    @property
    def total_tokens(self) -> int:
        """The prompt, cached or not, plus the output."""
        return (
            self.input_tokens
            + self.cache_read_tokens
            + self.cache_write_tokens
            + self.output_tokens
        )


class MediaUsage(Usage):
    """The usage of an answer that is metered in seconds rather than in tokens: a generated
    video. It counts no tokens by default, and `seconds` is how long the video is."""

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    seconds: int = Field(default=0, ge=0)
