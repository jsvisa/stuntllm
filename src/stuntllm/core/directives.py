"""Directives: what a test asks the mock to answer.

A directive is one JSON object. It reaches the server on one of three channels, and the first
channel that has one wins:

1. a marker in the request body: ``[[stuntllm:{...}]]`` in the last user turn, or else in
   the request's `metadata`; the last marker in the place that has one wins;
2. the URL: a path segment ``stuntllm=<directive>`` in the label prefix, or the query
   parameter ``stuntllm=<directive>``; they merge, a later value wins per key;
3. the header ``x-stuntllm: <directive>``.

Outside the marker's braces a directive may also be written as a `key=value` list, which is
easier to fit in a path or a header: ``input=10; output=20`` or ``fault=429, retry_after=7``.
Without a directive on any channel the server answers with a fixed default.

A server may also be given default keys, as a configuration file's `[defaults]` table. They are
a directive that a request gets wherever its own lacks a key, key by key; a request that
carries no directive gets all of them.

The directive's keys are the same on every protocol and a key means the same thing everywhere:
`core` turns a directive into a `ResponsePlan` once, and each protocol encodes that plan.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    Field,
    ValidationError,
    model_validator,
)

from stuntllm.core import models
from stuntllm.core.faults import Failure, parse_failure
from stuntllm.core.rate_limits import RateLimits
from stuntllm.core.usage import DEFAULT_INPUT_TOKENS, DEFAULT_OUTPUT_TOKENS

MARKER_START = "[[stuntllm:"
MARKER_END = "]]"
URL_NAME = "stuntllm"
"""The name the directive travels under in a path segment or the query: `stuntllm=<directive>`."""
HEADER_NAME = "x-stuntllm"

DEFAULT_TEXT = "ok"


class Channel(StrEnum):
    """Where a directive came from: one of the request's three places, or the server's
    defaults when the request itself carried none."""

    BODY = "body"
    URL = "url"
    HEADER = "header"
    DEFAULTS = "defaults"


Count = Annotated[int, Field(strict=True, ge=0)]
"""A token count or a duration: a whole number, not negative."""

JobStep = Literal["complete", "fail", "expire", "pending"]
"""What the `job` key says about asynchronous work: how it ends, or that it is not done yet."""

UsageWindow = Literal["five_hour", "seven_day"]
"""The window a subscription's `usage_limit` used up."""

PlanType = Literal[
    "free", "go", "plus", "pro", "prolite", "promax", "team", "business", "enterprise", "edu"
]
"""The subscription an agent signed in with, as ChatGPT names it."""

Stop = Literal["max_tokens"]
"""Why the `stop` key says the answer ended, where the content alone would not say it."""

Seconds = Annotated[float, Field(strict=True, ge=0)]
"""A duration in seconds: a whole number or a fraction, not negative."""


def _utf8(value: str) -> str:
    try:
        value.encode()
    except UnicodeEncodeError:
        raise ValueError("it holds a lone surrogate, which UTF-8 cannot carry") from None
    return value


Sent = Annotated[str, AfterValidator(_utf8)]
"""A string an answer sends as the test wrote it, so it has to have a UTF-8 form. Every
string of a directive that can go on the wire is one."""


def _utf8_object(value: dict[str, Any]) -> dict[str, Any]:
    """`value` when every string in it, keys included, has a UTF-8 form."""
    found: list[object] = [value]
    while found:
        item = found.pop()
        if isinstance(item, str):
            _utf8(item)
        elif isinstance(item, dict):
            found.extend(item.keys())
            found.extend(item.values())
        elif isinstance(item, (list, tuple)):
            found.extend(item)
    return value


SentObject = Annotated[dict[str, Any], AfterValidator(_utf8_object)]
"""An object an answer sends as the test wrote it."""


class DirectiveError(ValueError):
    """A directive that could not be read. `channel` says where it was."""

    def __init__(self, problem: str, channel: Channel) -> None:
        super().__init__(f"invalid directive ({channel.value} channel): {problem}")
        self.problem = problem
        self.channel = channel


class ToolCall(BaseModel):
    """One tool call the answer makes: the tool's `name`, and its arguments, either the `input`
    object or `arguments`, a string sent exactly as written. `id` is the call's id, which two
    calls may share; the mock makes one up where there is none."""

    model_config = models.STRICT

    name: Sent
    input: SentObject = Field(default_factory=dict)
    arguments: Sent | None = None
    id: Sent | None = None

    @model_validator(mode="after")
    def _one_kind_of_arguments(self) -> ToolCall:
        if self.arguments is not None and "input" in self.model_fields_set:
            raise ValueError("input and arguments cannot be combined: both are the arguments")
        return self

    def as_written(self) -> dict[str, Any]:
        """The call as the request log keeps it: `input`, or `arguments` in its place, and the
        `id` where one was written."""
        unwritten = {"input"} if self.arguments is not None else set()
        return self.model_dump(exclude=unwritten, exclude_none=True)


class TextSpec(BaseModel):
    """A text block of the reply, in the order the test lists it."""

    model_config = models.STRICT

    type: Literal["text"]
    text: Sent


class ThinkingSpec(BaseModel):
    """A reasoning block of the reply, in the order the test lists it."""

    model_config = models.STRICT

    type: Literal["thinking"]
    text: Sent


class CallSpec(ToolCall):
    """A tool call the reply makes, in the order the test lists it."""

    type: Literal["tool_call"]


class ImageSpec(BaseModel):
    """A picture in the reply, in the order the test lists it.

    The picture is the mock's fixed one. Only a protocol whose answer can carry an image
    sends it; the others leave the block out.
    """

    model_config = models.STRICT

    type: Literal["image"]


BlockSpec = Annotated[TextSpec | ThinkingSpec | CallSpec | ImageSpec, Field(discriminator="type")]
"""One block of a `blocks` list."""


Probability = Annotated[float, Field(ge=0, le=1)]
"""A probability, or a confidence: a number from 0 to 1."""


class DecisionAnswer(BaseModel):
    """How one question of a decision request is answered; every key is optional.

    `choice` is the option a choice question selects, and `probabilities` the weight of each of
    its options, by id; `noul` is the probability of true that a Boolean question answers, and
    `score` the position a rubric question answers; `confidence` is the provider's own. What a
    key leaves out the codec fills in from the question: an option the probabilities do not
    name shares what is left of 1, and a choice that is not named is the likeliest option.
    """

    model_config = models.STRICT

    choice: Sent | None = None
    probabilities: dict[Sent, Probability] | None = None
    noul: Probability | None = None
    score: Annotated[float, Field(ge=0)] | None = None
    confidence: Probability | None = None


class DecisionSpec(DecisionAnswer):
    """What a decision model answers: the keys of `DecisionAnswer` for every question, and
    `questions` for the ones that differ, by question id. A question's own key wins."""

    questions: dict[Sent, DecisionAnswer] = Field(default_factory=dict)


class Iteration(BaseModel):
    """One inner inference of a multi-inference answer, as Anthropic reports them.

    The reply's own usage is then the sum of the `message` iterations.
    """

    model_config = models.STRICT

    type: Literal["message", "advisor_message"]
    model: Sent | None = None
    input: Count = 0
    output: Count = 0
    cache_read: Count = 0
    cache_write: Count = 0


class Directive(BaseModel):
    """Everything a test can set about one answer. Every key is optional.

    Usage: `input`, `output`, `cache_read`, `cache_write`, `reasoning` are token counts;
    `cache` is `auto` to count the input side from the prompt instead; `iterations` lists the
    inner inferences of a multi-inference answer; `images`, `seconds`, `characters` and
    `search_units` are what a provider bills without counting tokens; `image_tokens` is the
    part of the input that was an image, where a provider reports it apart. Content: `text` is the
    reply's text, `thinking` its reasoning, `tool_calls` the calls it makes, in that order;
    `blocks` lists the reply's blocks (text, thinking, a tool call or a picture) in the order
    the test chooses instead. `stop: "max_tokens"` makes the answer say the output limit cut
    it, and changes nothing else of it. Faults: `fault` names an error or a fault,
    `error_message` the text of the error answer it asks for,
    `retry_after` the 429's `retry-after` seconds, `delay_ms` the wait a fault uses, `fail_on`
    the labels a fault applies to and `fail_times` how many requests it applies to. A
    subscription's limit is `usage_limit` or `usage_not_included`; `window` says which window
    the first used up and `plan` the subscription the agent signed in with, and both are read
    only with such a fault. `tag` is any label the request log keeps with the request, and
    `rate_limits` says what the provider's rate-limit response headers carry.

    Pace: `ttft_ms` is the wait before the first byte of an answer and `chunk_ms` the wait between
    two events of a stream. They are not faults and go with any of them.

    A decision model (System One, Jev) answers by `decision`: the option a choice question
    selects and the probability of each option, which a test sets to force a candidate.

    Asynchronous work: `job` says how a job ends (`complete`, `fail`, `expire`) or that it is
    not done yet (`pending`); `polls` and `pending_ms` how long it stays in progress, by status
    requests or by time; `job_error` what a failed job says.
    """

    model_config = models.STRICT

    input: Count = DEFAULT_INPUT_TOKENS
    output: Count = DEFAULT_OUTPUT_TOKENS
    cache_read: Count = 0
    cache_write: Count = 0
    reasoning: Count = 0
    cache: Literal["auto"] | None = None
    iterations: tuple[Iteration, ...] = ()
    images: Count = 0
    image_tokens: Count = 0
    seconds: Seconds = 0
    characters: Count = 0
    search_units: Count = 0

    text: Sent = DEFAULT_TEXT
    thinking: Sent = ""
    tool_calls: tuple[ToolCall, ...] = ()
    blocks: tuple[BlockSpec, ...] = ()
    stop: Stop | None = None

    fault: Annotated[Failure | None, BeforeValidator(parse_failure)] = None
    error_message: Sent = ""
    """The text of the error answer `fault` asks for; "" is the provider's own. Read only where
    there is an error answer, and otherwise ignored; a lone surrogate in it is refused
    wherever the key is written, as in every `Sent` string."""
    retry_after: Count = 1
    delay_ms: Count | None = None
    ttft_ms: Count = 0
    chunk_ms: Count = 0
    fail_on: tuple[str, ...] = ()
    fail_times: Count = 0
    window: UsageWindow | None = None
    """Read only with the `usage_limit` fault; ignored, never refused, without it."""
    plan: PlanType | None = None
    """Read only with a subscription limit's fault; ignored, never refused, without it."""

    job: JobStep | None = None
    polls: Count | None = None
    pending_ms: Count | None = None
    job_error: Sent = ""

    decision: DecisionSpec | None = None

    tag: str = ""
    rate_limits: RateLimits = Field(default_factory=RateLimits)

    @model_validator(mode="after")
    def _keys_agree(self) -> Directive:
        """`blocks` is the whole content, and the image tokens are part of the input."""
        shorthand = {"text", "thinking", "tool_calls"} & self.model_fields_set
        if self.blocks and shorthand:
            raise ValueError(
                "blocks cannot be combined with "
                + ", ".join(sorted(shorthand))
                + ": it lists the whole content"
            )
        if self.cache is None and self.image_tokens > self.input:
            raise ValueError(
                f"image_tokens cannot exceed input ({self.image_tokens} > {self.input}): "
                "the image tokens are part of the input"
            )
        return self

    def to_json(self) -> dict[str, Any]:
        """The directive as the request log keeps it: the keys a test writes."""
        fault = None if self.fault is None else self.fault.spelling
        return {
            "input": self.input,
            "output": self.output,
            "cache_read": self.cache_read,
            "cache_write": self.cache_write,
            "reasoning": self.reasoning,
            "cache": self.cache,
            "iterations": [iteration.model_dump() for iteration in self.iterations],
            "images": self.images,
            "image_tokens": self.image_tokens,
            "seconds": self.seconds,
            "characters": self.characters,
            "search_units": self.search_units,
            "text": self.text,
            "thinking": self.thinking,
            "tool_calls": [call.as_written() for call in self.tool_calls],
            "blocks": [
                block.as_written() if isinstance(block, CallSpec) else block.model_dump()
                for block in self.blocks
            ],
            "stop": self.stop,
            "fault": fault,
            "error_message": self.error_message,
            "retry_after": self.retry_after,
            "delay_ms": self.delay_ms,
            "ttft_ms": self.ttft_ms,
            "chunk_ms": self.chunk_ms,
            "fail_on": list(self.fail_on),
            "fail_times": self.fail_times,
            "window": self.window,
            "plan": self.plan,
            "job": self.job,
            "polls": self.polls,
            "pending_ms": self.pending_ms,
            "job_error": self.job_error,
            "decision": None
            if self.decision is None
            else self.decision.model_dump(exclude_none=True, exclude_defaults=True),
            "tag": self.tag,
            "rate_limits": self.rate_limits.to_json(),
        }


# --- reading one directive ---


def _raw_directive(text: str, channel: Channel) -> dict[str, Any]:
    stripped = text.strip()
    if not stripped:
        return {}
    if stripped.startswith("{"):
        try:
            value = json.loads(stripped)
        except ValueError:
            raise DirectiveError(f"{_quote(text)} is not valid JSON", channel) from None
        if not isinstance(value, dict):
            raise DirectiveError("the directive must be a JSON object", channel)
        return value
    return _read_list(stripped, channel)


_LIST_SEPARATORS = ";,"
_INT = re.compile(r"-?\d+")


def _read_list(text: str, channel: Channel) -> dict[str, Any]:
    raw: dict[str, Any] = {}
    for item in _split_list(text):
        key, separator, value = item.partition("=")
        if not separator or not key.strip():
            raise DirectiveError(f"`{item}` is not `key=value`", channel)
        raw[key.strip()] = _scalar(value.strip(), channel)
    return raw


def _split_list(text: str) -> list[str]:
    """Split `key=value` pairs on `;` or `,` that are not inside JSON or a quoted string."""
    items: list[str] = []
    depth = 0
    quoted = False
    escaped = False
    start = 0
    for at, char in enumerate(text):
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in "[{":
            depth += 1
        elif char in "]}":
            depth -= 1
        elif char in _LIST_SEPARATORS and depth == 0:
            items.append(text[start:at])
            start = at + 1
    items.append(text[start:])
    return [item for piece in items if (item := piece.strip())]


def _scalar(text: str, channel: Channel) -> object:
    if text[:1] in ("[", "{", '"'):
        try:
            return json.loads(text)
        except ValueError:
            raise DirectiveError(f"{_quote(text)} is not valid JSON", channel) from None
    if _INT.fullmatch(text):
        return int(text)
    if text == "true":
        return True
    if text == "false":
        return False
    if text == "null":
        return None
    return text


def _quote(text: str) -> str:
    return json.dumps(text if len(text) <= 60 else text[:57] + "...")


def _validate(raw: object, channel: Channel) -> Directive:
    if not isinstance(raw, Mapping):
        raise DirectiveError("the directive must be a JSON object", channel)
    try:
        return Directive.model_validate(raw)
    except ValidationError as exc:
        problems = [
            f"{'.'.join(str(part) for part in error['loc']) or 'directive'}: {error['msg']}"
            for error in exc.errors(include_url=False)
        ]
        raise DirectiveError("; ".join(problems), channel) from None


def parse_directive(raw: object, channel: Channel = Channel.BODY) -> Directive:
    """Validate one directive, given as the JSON object the test wrote."""
    return _validate(raw, channel)


def parse_directive_text(text: str, channel: Channel) -> Directive:
    """Read one directive from its text: a JSON object or a `key=value` list."""
    return _validate(_raw_directive(text, channel), channel)


# --- the body channel ---


def strings_of(value: object) -> Iterator[str]:
    """Every string in a JSON value, depth first, in document order."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from strings_of(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from strings_of(item)


def markers_in(text: str) -> list[str]:
    """The payloads of every ``[[stuntllm:...]]`` marker in `text`, in order."""
    found: list[str] = []
    at = text.find(MARKER_START)
    while at != -1:
        payload, end = _marker_payload(text, at + len(MARKER_START))
        found.append(payload)
        at = text.find(MARKER_START, end)
    return found


def without_markers(text: str) -> str:
    """`text` with every ``[[stuntllm:...]]`` marker removed, for a field of the request that
    the answer repeats, such as the prompt of a video."""
    kept: list[str] = []
    at = 0
    while (found := text.find(MARKER_START, at)) != -1:
        kept.append(text[at:found])
        _, at = _marker_payload(text, found + len(MARKER_START))
    kept.append(text[at:])
    return "".join(kept)


def _marker_payload(text: str, start: int) -> tuple[str, int]:
    """A marker's payload, and where the marker ends.

    JSON is read with a JSON decoder, so a `]]` inside one of its strings does not end the
    marker. A payload that is not JSON ends at the first `]]`.
    """
    cursor = start
    while cursor < len(text) and text[cursor].isspace():
        cursor += 1
    end = -1
    if cursor < len(text) and text[cursor] == "{":
        try:
            _, end = json.JSONDecoder().raw_decode(text, cursor)
        except ValueError:
            end = -1
    if end < 0:
        end = text.find(MARKER_END, cursor)
    if end < 0:
        end = len(text)
    return text[start:end], min(end + len(MARKER_END), len(text))


def last_turn(messages: object, roles: Sequence[str] = ("user",)) -> object | None:
    """The content of the last message in a `messages` list whose role is one of `roles`.

    That is where a body marker usually sits: the last user turn. A protocol whose tool results
    come back as messages of their own role lists that role too.
    """
    if not isinstance(messages, list):
        return None
    for message in reversed(messages):
        if isinstance(message, Mapping) and message.get("role") in roles:
            return message.get("content")
    return None


# --- the three channels ---


@dataclass(frozen=True)
class Resolved:
    """The directive a request carries and the channel it came on.

    `channel` is None when neither the request nor the server's defaults had one: the answer
    is the fixed default. It is `defaults` when only the server's did.
    """

    directive: Directive = field(default_factory=Directive)
    channel: Channel | None = None


def parse_defaults(raw: object) -> dict[str, Any]:
    """The keys a request gets wherever its own directive lacks one, as a mapping.

    They are checked here, where they are configured, so that a bad key is reported there and
    not by the first request that lacks a key of its own. They are not made a `Directive` yet:
    they are merged with each request's own directive, and the two are validated together.
    """
    if not isinstance(raw, Mapping):
        raise DirectiveError("the directive must be a JSON object", Channel.DEFAULTS)
    _validate(dict(raw), Channel.DEFAULTS)
    return dict(raw)


def resolve_directive(
    *,
    body: Sequence[object] = (),
    path: Sequence[str] = (),
    query: Sequence[tuple[str, str]] = (),
    headers: Sequence[tuple[str, str]] = (),
    defaults: Mapping[str, object] | None = None,
) -> Resolved:
    """Find the request's directive: body, then URL, then header.

    `body` holds the places a marker may sit, most specific first (the codec lists the last
    user turn, then the request's metadata); the first place with a marker is used and its
    last marker wins. `path` holds the segments of the label prefix and `query` and `headers`
    the request's name-value pairs, names lower-cased.

    `defaults` is what `parse_defaults` read. A key of it goes under the request's own
    directive, which keeps its channel; a request that carries none gets all of them, and the
    channel `defaults`.
    """
    under: Mapping[str, object] = defaults if defaults is not None else {}
    for source in body:
        found = [marker for text in strings_of(source) for marker in markers_in(text)]
        if found:
            own = _raw_directive(found[-1], Channel.BODY)
            return Resolved(_validate({**under, **own}, Channel.BODY), Channel.BODY)
    in_path = [segment[len(URL_NAME) + 1 :] for segment in path if _is_named(segment)]
    in_query = [value for name, value in query if name == URL_NAME]
    if in_path or in_query:
        own = _pieces([*in_path, *in_query], Channel.URL)
        return Resolved(_validate({**under, **own}, Channel.URL), Channel.URL)
    in_headers = [value for name, value in headers if name == HEADER_NAME]
    if in_headers:
        own = _pieces(in_headers, Channel.HEADER)
        return Resolved(_validate({**under, **own}, Channel.HEADER), Channel.HEADER)
    if under:
        return Resolved(_validate(dict(under), Channel.DEFAULTS), Channel.DEFAULTS)
    return Resolved(Directive())


def _is_named(segment: str) -> bool:
    return segment.startswith(URL_NAME + "=")


def _pieces(pieces: Iterable[str], channel: Channel) -> dict[str, Any]:
    """The directive of pieces of one channel, read and not yet validated: a later value
    wins per key."""
    raw: dict[str, Any] = {}
    for piece in pieces:
        if piece.strip():
            raw.update(_raw_directive(piece, channel))
    return raw


def channel_of(
    key: str,
    directive: Directive,
    channel: Channel | None,
    defaults: Mapping[str, object] | None,
) -> Channel:
    """The channel to blame for what a key of `directive` holds: `defaults` when it is what
    the server's defaults hold, whichever channel the rest of the directive came on."""
    if defaults is not None and key in defaults:
        configured = Directive.model_validate({key: defaults[key]})
        if getattr(configured, key) == getattr(directive, key):
            return Channel.DEFAULTS
    return Channel.BODY if channel is None else channel


def iteration_usage(directive: Directive) -> tuple[int, int, int, int]:
    """`(input, output, cache_read, cache_write)` of a directive that lists iterations.

    A multi-inference answer reports the executor's own usage at the top level, which is the
    sum of its `message` iterations; the advisor's own iterations are not counted there.
    """
    if not directive.iterations:
        return (directive.input, directive.output, directive.cache_read, directive.cache_write)
    own = [item for item in directive.iterations if item.type == "message"]
    return (
        sum(item.input for item in own),
        sum(item.output for item in own),
        sum(item.cache_read for item in own),
        sum(item.cache_write for item in own),
    )


__all__ = [
    "DEFAULT_TEXT",
    "HEADER_NAME",
    "MARKER_END",
    "MARKER_START",
    "URL_NAME",
    "Channel",
    "Count",
    "Directive",
    "DirectiveError",
    "Iteration",
    "JobStep",
    "Resolved",
    "Sent",
    "ToolCall",
    "channel_of",
    "iteration_usage",
    "last_turn",
    "markers_in",
    "parse_defaults",
    "parse_directive",
    "parse_directive_text",
    "resolve_directive",
    "strings_of",
    "without_markers",
]
