"""What a request with no directive is answered with, once providers are declared.

Traffic from real clients carries no directive, and the fixed default of 10 input tokens and 5
output tokens would make every request cost the same: that would hide a wrong rate or a wrong
cache field. So a request with no directive is answered as a vendor would, from what it says:

- its input is counted as `cache: "auto"` counts it, from the prompt, the way the vendor's
  prompt cache reads it (`core.prompt_cache`), and a count of tokens answers that same count;
- its output is the least of the limit the request names and the `[usage]` table's `output`,
  and with no limit in the request the table's own; with thinking or reasoning on, the table's
  `reasoning_share` of that output is reasoning;
- a limit under the table's `output` cuts the answer: its text and thinking stop at the limit,
  mid-sentence, and it says it stopped there (`stop: "max_tokens"`);
- its text is about as long as its output, four bytes a token as the input is counted, made
  from the request so the same request always gets the same text, and a thinking block as long
  as the reasoning.

Every rule is deterministic, so the same request always reports the same usage. A key a
directive or the `[defaults]` table sets still wins: the stand-in lies under the defaults, key
by key, and a request that carries a directive of its own is scripted as it always was. An
answer whose output or content the `[defaults]` table scripts is not cut.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Collection, Mapping
from typing import Any

from stuntllm.core import jsonio
from stuntllm.core.plan import RequestDescription
from stuntllm.core.prompt_cache import BYTES_PER_TOKEN
from stuntllm.vendors.models import Model, Usage

OPENAI_SHAPED = ("openai_chat", "openai_responses", "azure_openai")
"""The protocols whose effort says whether a reasoning model reasons."""

GEMINI_SHAPED = ("gemini", "vertex_ai")
"""The protocols whose budget says whether a thinking model thinks."""

LIMITS = ("max_tokens", "max_completion_tokens", "max_output_tokens")
"""The answer's limit at the top of a body, by each protocol's name for it."""

VOCABULARY = (
    "the a and of to in is that it for as with was on are by this be from or an which one "
    "had not but what all were when we there can been more if will would about their other "
    "new some could time these two may then do first any my now such like our over me even "
    "most made after also did many before must through where much your way well down should "
    "because each just those how too little good very make still own see work long get here "
    "between both being under never day same another know while last might"
)
"""The plain words a reply's text is made of, as a sentence, the same on every run."""

SCRIPTING = frozenset({"output", "iterations", "text", "thinking", "tool_calls", "blocks"})
"""The keys that script what is answered: a `[defaults]` table that sets one of them keeps the
stand-in from cutting the answer at the request's limit."""

WORDS = VOCABULARY.split()
"""What the reply's text is made of: plain words, the same on every run."""


def limit_of(body: Mapping[str, Any]) -> int | None:
    """The most tokens the request lets the answer have, by whichever name its protocol gives
    the limit; None when the request names none."""
    for name in LIMITS:
        if (found := _whole(body.get(name))) is not None:
            return found
    for place, names in (
        ("generationConfig", ("maxOutputTokens", "max_output_tokens")),
        ("inferenceConfig", ("maxTokens",)),
    ):
        config = body.get(place)
        if isinstance(config, Mapping):
            for name in names:
                if (found := _whole(config.get(name))) is not None:
                    return found
    return None


def reasoning_on(
    protocol: str,
    body: Mapping[str, Any],
    model: Model | None,
    description: RequestDescription,
) -> bool:
    """Whether the request has the model think, by the protocol's own switch.

    A reasoning model of OpenAI's reasons unless its effort says `none`; a thinking model of
    Google's unless its budget turns thinking off; every other protocol says so in the request
    description, from the request's own thinking switch.

    The protocols of Google's shapes carry two vendors' requests: a Gemini's, which has
    `contents`, and Claude's on Vertex AI, which has `messages` and its own switch.
    """
    if model is None:
        return description.reasoning.enabled
    if protocol in OPENAI_SHAPED:
        effort = body.get("reasoning_effort")
        config = body.get("reasoning")
        if protocol == "openai_responses" and isinstance(config, Mapping):
            effort = config.get("effort")
        return model.supports("reasoning") and effort != "none"
    if protocol in GEMINI_SHAPED and "contents" in body:
        config = body.get("generationConfig")
        thinking = config.get("thinkingConfig") if isinstance(config, Mapping) else None
        if isinstance(thinking, Mapping):
            for name in ("thinkingBudget", "thinking_budget"):
                if name in thinking:
                    return model.supports("reasoning") and thinking[name] != 0
        return model.supports("reasoning")
    return description.reasoning.enabled


def stand_in(
    protocol: str,
    body: Mapping[str, Any],
    model: Model | None,
    usage: Usage,
    description: RequestDescription,
    scripted: Collection[str] = (),
) -> dict[str, Any]:
    """The directive a request with none is answered by, as the keys a test would write: the
    input counted from the prompt, and the output, the reasoning and the text the `[usage]`
    table and the request's own limit decide. `scripted` is the keys the `[defaults]` table
    lays over these."""
    limit = limit_of(body)
    output = usage.output if limit is None else min(limit, usage.output)
    if reasoning_on(protocol, body, model, description):
        reasoning = round(output * usage.reasoning_share)
    else:
        reasoning = 0
    text = output - reasoning
    cut = limit is not None and limit < usage.output and SCRIPTING.isdisjoint(scripted)

    def reply(part: str, tokens: int) -> str:
        whole = reply_text(seed(part, body), tokens)
        # The words are ASCII, so a character is a byte.
        return whole[: tokens * BYTES_PER_TOKEN] if cut else whole

    keys: dict[str, Any] = {
        "cache": "auto",
        "output": output,
        "reasoning": reasoning,
        "text": reply("text", text),
        "thinking": reply("thinking", reasoning),
    }
    if cut:
        keys["stop"] = "max_tokens"
    return keys


TRANSPORT = ("stream", "stream_options")
"""The keys that say how an answer is delivered and not what is asked. A request answered in
a stream gets the text the same request gets whole."""


def seed(part: str, body: Mapping[str, Any]) -> bytes:
    """What the reply is made from: the request's body, read the same whatever the order of
    its keys and whether it asked for a stream, and the part of the reply being made."""
    asked = {key: value for key, value in body.items() if key not in TRANSPORT}
    return hashlib.sha256(part.encode() + b"\x00" + jsonio.canonical(asked).encode()).digest()


def reply_text(seed: bytes, tokens: int) -> str:
    """Text of about `tokens` tokens, four bytes a token as the input is counted: sentences of
    plain words, the same for the same seed. No tokens, no text."""
    if tokens <= 0:
        return ""
    target = tokens * BYTES_PER_TOKEN
    chance = random.Random(seed)
    words: list[str] = []
    size = 0
    since_stop = 0
    while True:
        word = WORDS[chance.randrange(len(WORDS))]
        since_stop += 1
        # A sentence ends every few words, never before three are said, and always once the
        # text is long enough: the reply ends on a full sentence.
        if since_stop > 2 and (size >= target or chance.random() < 0.2):
            word += "."
            since_stop = 0
        words.append(word.capitalize() if not words or words[-1].endswith(".") else word)
        size += len(word) + 1
        if size >= target and words[-1].endswith("."):
            return " ".join(words)


def _whole(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return None
    return value
