"""core.usage: the token counts and their defaults."""

from stuntllm.core.usage import Usage


def test_usage_defaults_to_the_fixed_default_answer() -> None:
    usage = Usage()
    assert (usage.input_tokens, usage.output_tokens) == (10, 5)
    assert (usage.cache_read_tokens, usage.cache_write_tokens, usage.reasoning_tokens) == (
        0,
        0,
        0,
    )


def test_usage_total_counts_the_whole_prompt() -> None:
    usage = Usage(
        input_tokens=1000, output_tokens=200, cache_read_tokens=300, cache_write_tokens=400
    )
    assert usage.total_tokens == 1900


def test_usage_rejects_negative_counts() -> None:
    import pydantic
    import pytest

    with pytest.raises(pydantic.ValidationError):
        Usage(input_tokens=-1)
