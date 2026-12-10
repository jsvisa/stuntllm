"""core.prompt_cache: what `cache: "auto"` counts, in each vendor's way of caching."""

from __future__ import annotations

from stuntllm.core import jsonio
from stuntllm.core.plan import CacheStyle, PromptPart
from stuntllm.core.prompt_cache import (
    BREAKPOINT_LOOKBACK,
    MIN_CACHED_TOKENS,
    PREFIX_STEP_TOKENS,
    PromptCache,
    tokens_of,
)

LONG = "x" * 8000
"""8000 bytes: 2000 tokens, enough for a cache to hold it."""


def one(value: object) -> tuple[PromptPart, ...]:
    return (PromptPart(text=jsonio.canonical(value)),)


def chat(*messages: dict[str, object]) -> tuple[PromptPart, ...]:
    return one([[], list(messages)])


def test_tokens_are_one_per_four_bytes() -> None:
    assert [tokens_of(text) for text in ("", "a", "aaaa", "aaaaa")] == [0, 1, 1, 2]


# --- OpenAI: the longest shared prefix, in steps ---


def test_a_prefix_cache_counts_what_a_prompt_shares_with_one_served_before() -> None:
    cache = PromptCache()
    first = chat({"role": "system", "content": LONG}, {"role": "user", "content": "a"})
    cached = cache.serve("dep", first, CacheStyle.PREFIX)
    assert cached.cache_read_tokens == 0
    assert cached.cache_write_tokens == 0
    assert cached.input_tokens > 2000

    second = chat({"role": "system", "content": LONG}, {"role": "user", "content": "b"})
    cached2 = cache.serve("dep", second, CacheStyle.PREFIX)
    assert cached2.cache_read_tokens % PREFIX_STEP_TOKENS == 0
    assert (
        cached2.input_tokens - PREFIX_STEP_TOKENS
        <= cached2.cache_read_tokens
        <= cached2.input_tokens
    )


def test_a_prefix_cache_reads_nothing_from_a_different_prompt_or_a_short_one() -> None:
    cache = PromptCache()
    cache.serve("dep", chat({"role": "system", "content": LONG}), CacheStyle.PREFIX)
    other = chat({"role": "system", "content": "y" + LONG})
    assert cache.serve("dep", other, CacheStyle.PREFIX).cache_read_tokens == 0
    cache.serve("short", one("z" * 100), CacheStyle.PREFIX)
    assert cache.serve("short", one("z" * 100), CacheStyle.PREFIX).cache_read_tokens == 0


def test_a_prefix_cache_is_kept_per_label() -> None:
    cache = PromptCache()
    prompt = chat({"role": "system", "content": LONG})
    cache.serve("dep-1", prompt, CacheStyle.PREFIX)
    assert cache.serve("dep-2", prompt, CacheStyle.PREFIX).cache_read_tokens == 0
    assert cache.serve("dep-1", prompt, CacheStyle.PREFIX).cache_read_tokens > 0


def test_a_prefix_cache_is_written_by_nothing() -> None:
    cache = PromptCache()
    cache.serve("dep", chat({"role": "system", "content": LONG}), CacheStyle.PREFIX)
    again = cache.serve("dep", chat({"role": "system", "content": LONG}), CacheStyle.PREFIX)
    assert again.cache_write_tokens == 0
    assert (
        again.input_tokens
        == again.prompt_tokens - again.cache_read_tokens + again.cache_write_tokens
    )


# --- Anthropic: the request's own breakpoints ---


def marked(text: str) -> PromptPart:
    return PromptPart(text=text, breakpoint=True)


def test_a_breakpoint_cache_writes_nothing_without_a_breakpoint() -> None:
    cache = PromptCache()
    plain = (PromptPart(text=LONG), PromptPart(text="a"))
    assert cache.serve("dep", plain, CacheStyle.BREAKPOINTS) == cache.serve(
        "dep", plain, CacheStyle.BREAKPOINTS
    )
    twice = cache.serve("dep", plain, CacheStyle.BREAKPOINTS)
    assert (twice.cache_read_tokens, twice.cache_write_tokens) == (0, 0)
    assert twice.input_tokens == 2001


def test_a_breakpoint_is_written_then_read_by_the_next_turn() -> None:
    cache = PromptCache()
    first = (marked(LONG), PromptPart(text="a"))
    written = cache.serve("dep", first, CacheStyle.BREAKPOINTS)
    assert written.cache_read_tokens == 0
    assert written.cache_write_tokens == 2000
    assert written.input_tokens == 1

    # The next turn carries the same prefix and marks its own last block.
    second = (PromptPart(text=LONG), PromptPart(text="a"), PromptPart(text="b"), marked("c"))
    read = cache.serve("dep", second, CacheStyle.BREAKPOINTS)
    assert read.cache_read_tokens == written.cache_write_tokens
    assert read.cache_write_tokens > 0
    assert (
        read.input_tokens + read.cache_read_tokens + read.cache_write_tokens == read.prompt_tokens
    )


def test_a_breakpoint_reads_back_to_a_block_boundary_before_it() -> None:
    """A request needs no breakpoint where the cached prefix ends: 20 blocks of look-back."""
    cache = PromptCache()
    first = (marked(LONG),)
    cache.serve("dep", first, CacheStyle.BREAKPOINTS)
    # The window reaches the breakpoint itself and the 19 blocks before it.
    before = [PromptPart(text=f"block {n}") for n in range(BREAKPOINT_LOOKBACK - 2)]
    read = cache.serve(
        "dep", (PromptPart(text=LONG), *before, marked("last")), CacheStyle.BREAKPOINTS
    )
    assert read.cache_read_tokens == 2000

    too_far = [PromptPart(text=f"block {n}") for n in range(BREAKPOINT_LOOKBACK - 1)]
    missed = cache.serve(
        "dep", (PromptPart(text=LONG), *too_far, marked("last")), CacheStyle.BREAKPOINTS
    )
    assert missed.cache_read_tokens == 0


def test_a_breakpoint_under_the_minimum_is_not_written() -> None:
    cache = PromptCache()
    short = "x" * (MIN_CACHED_TOKENS * 4 - 4)
    written = cache.serve("dep", (marked(short),), CacheStyle.BREAKPOINTS)
    assert (written.cache_read_tokens, written.cache_write_tokens) == (0, 0)
    assert cache.serve("dep", (marked(short),), CacheStyle.BREAKPOINTS).cache_read_tokens == 0


def test_a_breakpoint_cache_is_kept_per_label() -> None:
    cache = PromptCache()
    cache.serve("dep-1", (marked(LONG),), CacheStyle.BREAKPOINTS)
    assert cache.serve("dep-2", (marked(LONG),), CacheStyle.BREAKPOINTS).cache_read_tokens == 0


def test_reset_forgets_every_prompt() -> None:
    cache = PromptCache()
    cache.serve("dep", (marked(LONG),), CacheStyle.BREAKPOINTS)
    cache.serve("dep", chat({"role": "system", "content": LONG}), CacheStyle.PREFIX)
    cache.reset()
    assert cache.serve("dep", (marked(LONG),), CacheStyle.BREAKPOINTS).cache_read_tokens == 0
    prefix = chat({"role": "system", "content": LONG})
    assert cache.serve("dep", prefix, CacheStyle.PREFIX).cache_read_tokens == 0
