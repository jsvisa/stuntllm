"""A mid-conversation system message in the prompt cache and the thinking signature."""

from __future__ import annotations

from typing import Any

from stuntllm.core import signatures
from stuntllm.core.plan import CacheStyle
from stuntllm.core.prompt_cache import PromptCache
from stuntllm.protocols.anthropic_compat.request import prompt_parts

MARK = {"type": "ephemeral"}
USER: dict[str, Any] = {
    "role": "user",
    "content": [{"type": "text", "text": "word " * 2000, "cache_control": MARK}],
}
SAID = {"role": "assistant", "content": "ok"}
NEXT = {"role": "user", "content": "and then?"}
NOTE = {"role": "system", "content": "be brief"}
SCOPED = {**NOTE, "clear_at": "next_user_message"}


def texts(*turns: dict[str, Any]) -> str:
    return "".join(part.text for part in prompt_parts({"messages": list(turns)}))


def test_a_system_turn_is_part_of_the_prompt() -> None:
    assert "be brief" in texts(USER, NOTE)
    assert "be brief" in texts(USER, NOTE, SAID, NEXT)


def test_a_turn_scoped_message_renders_until_the_next_user_message() -> None:
    assert "be brief" in texts(USER, SCOPED)
    assert "be brief" in texts(USER, SCOPED, SAID)
    assert "be brief" not in texts(USER, SCOPED, SAID, NEXT)


def test_an_effort_only_message_renders_nothing() -> None:
    effort = {"role": "system", "content": "", "output_config": {"effort": "low"}}
    assert len(prompt_parts({"messages": [USER, effort]})) == 1


def test_the_cached_prefix_is_read_across_a_cleared_message() -> None:
    cache = PromptCache()
    first = cache.serve("d", prompt_parts({"messages": [USER, SCOPED]}), CacheStyle.BREAKPOINTS)
    again = cache.serve(
        "d", prompt_parts({"messages": [USER, SCOPED, SAID, NEXT]}), CacheStyle.BREAKPOINTS
    )
    assert first.cache_write_tokens > 0
    assert again.cache_read_tokens == first.cache_write_tokens


def test_a_thinking_block_is_bound_to_the_system_turns_before_it() -> None:
    bound = signatures.prefix_of("anthropic_messages", {"messages": [USER, SCOPED]})
    signature = signatures.sign("hm", bound)

    def differs(*earlier: dict[str, Any]) -> str | None:
        prefix = signatures.prefix_of("anthropic_messages", {"messages": list(earlier)})
        return signatures.check(signature, "hm", prefix).differs

    assert differs(USER, SCOPED) is None
    assert differs(USER, NOTE) == "messages"
    assert differs(USER) == "messages"
