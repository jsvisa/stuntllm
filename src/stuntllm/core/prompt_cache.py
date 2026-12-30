"""The prompt cache: what `cache: "auto"` counts.

With `cache: "auto"` a test does not give the input side of the usage. The server counts it
from the prompt the request carries, the way the provider's own prompt cache would, so the
same conversation reports a cache write on its first turn and cache reads on the next ones.

Two providers cache in two ways, and a codec says which one its request gets (`CacheStyle`):

- `PREFIX` (OpenAI): the longest prefix this prompt shares with one served before to the same
  label is a hit, once it is 1024 tokens long, counted in steps of 128.
- `BREAKPOINTS` (Anthropic): only the request's own breakpoints are written to the cache, at
  least 1024 tokens each, and a later request reads up to the breakpoint, or the block boundary
  up to 20 blocks before it, that ends the same prefix.

Tokens are counted as one per 4 bytes of a part's canonical JSON: a stand-in for the vendor's
tokenizer that keeps every count reproducible. The cache lives in process memory, per label,
and per account within a label when the server is given one (`partition_by_credential`).
"""

from __future__ import annotations

import hashlib
import threading
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

from stuntllm.core.plan import CacheStyle, PromptPart

BYTES_PER_TOKEN = 4
MIN_CACHED_TOKENS = 1024
PREFIX_STEP_TOKENS = 128
BREAKPOINT_LOOKBACK = 20
PROMPTS_PER_LABEL = 64


def tokens_of(text: str) -> int:
    """The stand-in tokenizer: one token per 4 bytes, rounded up."""
    return -(-len(text.encode(errors="surrogatepass")) // BYTES_PER_TOKEN)


@dataclass(frozen=True)
class Count:
    """The input side of a usage as the cache counts it."""

    input_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int

    @property
    def prompt_tokens(self) -> int:
        """The whole prompt: what was read, and what the cache wrote or served."""
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens


class PromptCache:
    """What each label's prompts have cached so far, per account."""

    def __init__(self) -> None:
        self._prompts: dict[tuple[str, str], deque[str]] = {}
        self._written: dict[tuple[str, str], set[str]] = {}
        self._lock = threading.Lock()

    def serve(
        self,
        label: str,
        prompt: Sequence[PromptPart],
        style: CacheStyle,
        *,
        remember: bool = True,
        account: str = "",
    ) -> Count:
        """The input side a prompt gets, and the prompt is remembered as served.

        A request that is answered is served; one that gets an error is not, and never calls
        this. A request that only counts tokens is measured and not remembered: a vendor
        writes nothing to its cache for a count, so the request that follows still writes.
        """
        owner = (label, account)
        with self._lock:
            if style is CacheStyle.PREFIX:
                count = self._measure_prefix(owner, prompt)
                if remember:
                    served = self._prompts.setdefault(owner, deque(maxlen=PROMPTS_PER_LABEL))
                    served.append(_joined(prompt))
                return count
            return self._serve_breakpoints(owner, prompt, remember=remember)

    def reset(self) -> None:
        with self._lock:
            self._prompts.clear()
            self._written.clear()

    def _measure_prefix(self, owner: tuple[str, str], prompt: Sequence[PromptPart]) -> Count:
        """OpenAI's automatic prefix caching: a hit is the shared prefix, in whole steps."""
        text = _joined(prompt)
        served = self._prompts.get(owner, ())
        shared = max((_common_prefix(text, before) for before in served), default=0)
        hit = tokens_of(text[:shared]) if shared else 0
        cached = 0 if hit < MIN_CACHED_TOKENS else hit // PREFIX_STEP_TOKENS * PREFIX_STEP_TOKENS
        total = tokens_of(text)
        # A prompt count includes what the cache served; the cached part is a detail of it.
        return Count(input_tokens=total, cache_read_tokens=min(cached, total), cache_write_tokens=0)

    def _serve_breakpoints(
        self, owner: tuple[str, str], prompt: Sequence[PromptPart], *, remember: bool = True
    ) -> Count:
        """Anthropic's breakpoints: read what an earlier breakpoint wrote, write the rest."""
        sizes = [tokens_of(part.text) for part in prompt]
        keys = _keys(prompt)
        marks = [index for index, part in enumerate(prompt) if part.breakpoint]
        written = self._written.setdefault(owner, set())
        read_end = _read_end(keys, marks, written)
        write_end = read_end
        for mark in marks:
            if remember and mark + 1 > read_end and sum(sizes[: mark + 1]) >= MIN_CACHED_TOKENS:
                written.add(keys[mark])
                write_end = max(write_end, mark + 1)
        read = sum(sizes[:read_end])
        wrote = sum(sizes[read_end:write_end])
        return Count(
            input_tokens=sum(sizes) - read - wrote,
            cache_read_tokens=read,
            cache_write_tokens=wrote,
        )


def _joined(prompt: Sequence[PromptPart]) -> str:
    return "".join(part.text for part in prompt)


def _keys(prompt: Sequence[PromptPart]) -> list[str]:
    """The key of each prefix of the prompt: the digest of every part up to it."""
    keys: list[str] = []
    digest = hashlib.sha256()
    for part in prompt:
        digest.update(part.text.encode(errors="surrogatepass"))
        digest.update(b"\x00")
        keys.append(digest.hexdigest())
    return keys


def _read_end(keys: Sequence[str], marks: Sequence[int], written: set[str]) -> int:
    """How many parts a breakpoint reads from the cache, looking back before each breakpoint."""
    for mark in reversed(marks):
        for end in range(mark, max(-1, mark - BREAKPOINT_LOOKBACK), -1):
            if keys[end] in written:
                return end + 1
    return 0


def _common_prefix(a: str, b: str) -> int:
    size = min(len(a), len(b))
    at = 0
    while at < size and a[at] == b[at]:
        at += 1
    return at
