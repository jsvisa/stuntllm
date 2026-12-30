"""The response plan: what one answer contains, before any protocol shapes it.

`core` turns a directive into a `ResponsePlan` once: an ordered list of content blocks, the
usage, and the error or fault to apply. The plan knows nothing about any protocol. A codec
then encodes it, so the same directive means the same answer on every protocol.
"""

from __future__ import annotations

import functools
import json
import logging
import math
import time
import uuid
from collections.abc import Callable, Collection, Mapping, Sequence
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Any, Final, Literal

from pydantic import BaseModel, Field

from stuntllm.core import models
from stuntllm.core.directives import (
    BlockSpec,
    CallSpec,
    Channel,
    Directive,
    ImageSpec,
    TextSpec,
    ThinkingSpec,
    ToolCall,
    iteration_usage,
)
from stuntllm.core.faults import (
    DEFAULT_DELAY_MS,
    SUBSCRIPTION_LIMITS,
    ErrorKind,
    Failure,
    Fault,
    FaultKind,
)
from stuntllm.core.rate_limits import RateLimits, Window
from stuntllm.core.usage import MEASURES, Usage

logger = logging.getLogger("stuntllm")

DELTA_SIZE = 4
"""How many characters a stream puts in one text or argument delta."""


class StopReason(StrEnum):
    """Why the answer ended."""

    END_TURN = "end_turn"
    TOOL_CALLS = "tool_calls"
    CONTENT_FILTER = "content_filter"
    MAX_TOKENS = "max_tokens"
    """The request's output limit cut the answer."""


class TextBlock(BaseModel):
    model_config = models.STRICT

    type: Literal["text"] = "text"
    id: str = ""
    text: str


class ThinkingBlock(BaseModel):
    """The answer's reasoning text."""

    model_config = models.STRICT

    type: Literal["thinking"] = "thinking"
    id: str = ""
    text: str


class ToolCallBlock(BaseModel):
    """One call to a tool. Its arguments are the object `input`, or the string `raw` that a
    test wrote, sent as it is. `call_id` is the id the test wrote; without one a codec makes
    the wire's id from `id`, which is the block's own and never shared."""

    model_config = models.STRICT

    type: Literal["tool_call"] = "tool_call"
    id: str
    name: str
    input: dict[str, Any] = Field(default_factory=dict)
    raw: str | None = None
    call_id: str | None = None

    @property
    def arguments(self) -> str:
        """The arguments as the JSON text a protocol sends them as."""
        if self.raw is not None:
            return self.raw
        return json.dumps(self.input, separators=(",", ":"), ensure_ascii=False)

    @property
    def arguments_object(self) -> dict[str, Any]:
        """The arguments for a wire that holds them as an object. The server refuses a
        directive whose string is none before any codec asks."""
        return self.input if self.raw is None else object_of_arguments(self.raw)

    def wire_id(self, prefix: str) -> str:
        """The call's id on the wire: the one the test wrote, else `prefix` and the block's."""
        return f"{prefix}{self.id}" if self.call_id is None else self.call_id


ARGUMENTS_DEPTH = 100
"""How deeply the objects and arrays of a call's `arguments` may nest when they are sent as an
object. No tool's input comes near it, and the encoders have to nest it further still."""


def object_of_arguments(text: str) -> dict[str, Any]:
    """The JSON object `text` is, or a `ValueError` that says why it cannot be sent as one.

    What parsing would change without a word is refused too: a key written twice, and a number
    a float cannot hold as written. So is one that nests deeper than `ARGUMENTS_DEPTH`.
    """

    def pairs(found: list[tuple[str, Any]]) -> dict[str, Any]:
        value = dict(found)
        if len(value) != len(found):
            raise ValueError("an object writes a key twice")
        return value

    def number(written: str) -> float:
        value = float(written)
        try:
            kept = math.isfinite(value) and Decimal(repr(value)) == Decimal(written)
        except ArithmeticError:
            # An exponent `Decimal` itself cannot hold.
            kept = False
        if not kept:
            raise ValueError(f"the number {written} cannot be sent as written")
        return value

    def constant(written: str) -> float:
        raise ValueError(f"{written} is not JSON")

    too_deep = f"it nests deeper than {ARGUMENTS_DEPTH} levels"
    try:
        value = json.loads(
            text, object_pairs_hook=pairs, parse_float=number, parse_constant=constant
        )
    except RecursionError:
        raise ValueError(too_deep) from None
    if not isinstance(value, dict):
        raise ValueError("it is JSON, but not an object")
    if _deeper_than(value, ARGUMENTS_DEPTH):
        raise ValueError(too_deep)
    # A lone surrogate has no UTF-8 form.
    json.dumps(value, ensure_ascii=False).encode()
    return value


def _deeper_than(value: object, limit: int) -> bool:
    """Whether `value` has more than `limit` objects and arrays one inside another."""
    found = [(value, 1)]
    while found:
        item, depth = found.pop()
        if not isinstance(item, (dict, list)):
            continue
        if depth > limit:
            return True
        found.extend((one, depth + 1) for one in (item.values() if type(item) is dict else item))
    return False


def arguments_problem(directive: Directive) -> str | None:
    """Why a wire that holds a call's input as an object cannot send this directive's calls,
    naming the key; None when it can."""
    key = "blocks" if directive.blocks else "tool_calls"
    written = directive.blocks or directive.tool_calls
    for number, call in enumerate(written):
        if not isinstance(call, ToolCall) or call.arguments is None:
            continue
        try:
            object_of_arguments(call.arguments)
        except ValueError as exc:
            return (
                f"{key}.{number}.arguments: this answer holds a tool call's input as a JSON "
                f"object, and the string cannot be sent as one ({exc})"
            )
    return None


class ImageBlock(BaseModel):
    """A picture in the answer: the mock's fixed file, which a codec sends in its own form."""

    model_config = models.STRICT

    type: Literal["image"] = "image"
    id: str = ""


Block = Annotated[
    TextBlock | ThinkingBlock | ToolCallBlock | ImageBlock, Field(discriminator="type")
]


class CacheStyle(StrEnum):
    """How a vendor's prompt cache decides what it cached."""

    PREFIX = "prefix"
    """The longest prefix this prompt shares with one served before (OpenAI)."""
    BREAKPOINTS = "breakpoints"
    """Up to the breakpoints the request marks (Anthropic)."""


class PromptPart(BaseModel):
    """One unit of a prompt as a prompt cache sees it.

    `breakpoint` is set when the request asks to cache everything up to the end of this part;
    it means nothing to a cache of style `PREFIX`.
    """

    model_config = models.STRICT

    text: str
    breakpoint: bool = False


class ReasoningRequest(BaseModel):
    """How the request asked for reasoning output."""

    model_config = models.STRICT

    enabled: bool = False
    """The request turned the model's thinking on, so the answer may contain a thinking block."""
    summary: bool = False
    """The request asked for a summary of the reasoning."""


class Shape(BaseModel):
    """A shape the request forces on its answer: a call of one tool, or structured output."""

    model_config = models.STRICT

    tool: str | None = None
    """The tool the request forces a call of; None for structured output."""
    named: bool = False
    """The request forces that one function by its name, as a Chat Completions `tool_choice`
    of type `function` does."""
    json_schema: Any = None
    """The tool's parameters, or the output's schema, as JSON Schema. None where the request
    names no schema: any JSON object is then the shape."""


def shape_reader(
    read: Callable[[Mapping[str, Any]], Shape | None],
) -> Callable[[Mapping[str, Any]], Shape | None]:
    """A reader of the shape a request forces that cannot fail the request.

    A codec reads the shape of every request, whether or not one is ever answered in it, so a
    fault in a reader must cost the shape and never the answer. The readers are tested not to
    raise without this.
    """

    @functools.wraps(read)
    def guarded(body: Mapping[str, Any]) -> Shape | None:
        try:
            return read(body)
        except Exception:
            logger.exception("could not read the shape a request forces")
            return None

    return guarded


def forced_call(
    tools: Sequence[tuple[object, object]], names: Collection[object] | None = None
) -> Shape | None:
    """The call a tool choice forces: of the first of `tools`, each `(name, parameters)`,
    that is among `names`; None names allow any. None when the request has no such tool."""
    for name, parameters in tools:
        if isinstance(name, str) and (names is None or name in names):
            return Shape(tool=name, json_schema=parameters)
    return None


class RequestDescription(BaseModel):
    """What a codec reads from one request that `core` and every encoder may know.

    A codec that needs more than this subclasses it with its own fields.

    `prompt` is the prompt as the vendor's cache reads it, used only when the directive says
    `cache: "auto"`; `cache_style` says which kind of cache that is.
    """

    model_config = models.STRICT

    protocol: str
    operation: str = ""
    """Which of the codec's routes was hit, such as `messages` or `count_tokens`."""
    model: str = ""
    stream: bool = False
    include_usage: bool = False
    """The stream should carry its usage only because the request asked for it."""
    reasoning: ReasoningRequest = Field(default_factory=ReasoningRequest)
    prompt: tuple[PromptPart, ...] = ()
    cache_style: CacheStyle | None = None
    shape: Shape | None = None
    """What the request forces the answer to be, for the stand-in."""
    shaped: bool = False
    """The answer is that shape, which the stand-in gave it and no directive scripted."""
    body_markers: tuple[Any, ...] = ()
    """The places of the body a marker may sit in, most specific first: the last user turn,
    then the request's metadata. Each is a JSON value; its strings are searched."""
    binding: dict[str, str] = Field(default_factory=dict)
    """The hashes of the prompt prefix (`tools`, `system`, `messages`) a thinking block of the
    answer is signed under; see `core.signatures`. Empty where the protocol signs nothing."""
    carries_tokens: bool = True
    """Whether the answer carries token usage. A job's status, a list or a file's bytes carry
    none, so the request log keeps no usage for them."""
    carries_answer: bool = True
    """Whether there is an answer for the request log to keep. One that reads or deletes
    something kept generates none."""
    seconds: int = Field(default=0, ge=0)
    """How many seconds of media the answer stands for, such as a generated video's length. Such
    an answer is metered in those seconds and in no tokens; the directive's `seconds` says how
    many when it sets any."""


class ResponsePlan(BaseModel):
    """One answer: the blocks to send, the usage to report, and how the answer can fail.

    `error` is the error answer to send instead of the blocks; `fault` is what happens to the
    connection or the stream on the way. `id` and `created_at` are the answer's identity, which
    each codec writes in its own format.
    """

    model_config = models.STRICT

    request: RequestDescription
    directive: Directive
    channel: Channel | None = None
    blocks: tuple[Block, ...] = ()
    usage: Usage = Field(default_factory=Usage)
    stop: StopReason = StopReason.END_TURN
    id: str = ""
    created_at: int = 0
    error: ErrorKind | None = None
    error_status: int | None = None
    error_message: str | None = None
    fault: Fault | None = None
    rate_limits: RateLimits = Field(default_factory=RateLimits)
    """What the answer's rate-limit headers say, where its protocol has them."""


def token_hex() -> str:
    """A fresh id token: 32 hex characters."""
    return uuid.uuid4().hex


def pieces(text: str, size: int = DELTA_SIZE) -> list[str]:
    """`text` cut into the deltas a stream sends it in."""
    return [text[at : at + size] for at in range(0, len(text), size)]


class _Unset:
    """The marker for "no failure was passed": the plan then uses the directive's own fault."""


UNSET: Final = _Unset()


def build_plan(
    directive: Directive,
    request: RequestDescription,
    *,
    channel: Channel | None = None,
    failure: Failure | _Unset | None = UNSET,
    usage: Usage | None = None,
    now: int | None = None,
    token: Callable[[], str] = token_hex,
    answers: Collection[ErrorKind] = (),
) -> ResponsePlan:
    """Turn a directive into the plan for one request.

    `failure` is the failure the plan carries. By default it is the directive's own fault; the
    server passes what `FaultBook` decides, which is None once the fault's budget is spent.
    `usage` replaces the directive's counts, for a count that comes from somewhere else (the
    prompt cache). `answers` is the subscription limits the protocol can say in its own way;
    any other is answered as `rate_limit`, before the plan is built, so no codec is asked for a
    kind its tables do not hold.
    """
    if isinstance(failure, _Unset):
        failure = directive.fault
    blocks: list[TextBlock | ThinkingBlock | ToolCallBlock | ImageBlock] = []
    for spec in content_of(directive):
        if isinstance(spec, ThinkingSpec):
            # A provider returns reasoning only when the request turned the thinking on.
            if request.reasoning.enabled:
                blocks.append(ThinkingBlock(id=token(), text=spec.text))
        elif isinstance(spec, TextSpec):
            if spec.text:
                blocks.append(TextBlock(id=token(), text=spec.text))
        elif isinstance(spec, ImageSpec):
            blocks.append(ImageBlock(id=token()))
        else:
            blocks.append(
                ToolCallBlock(
                    id=token(),
                    name=spec.name,
                    input=spec.input,
                    raw=spec.arguments,
                    call_id=spec.id,
                )
            )
    calls = any(isinstance(block, ToolCallBlock) for block in blocks)
    stop = StopReason.TOOL_CALLS if calls else StopReason.END_TURN
    if directive.stop == "max_tokens":
        stop = StopReason.MAX_TOKENS

    error: ErrorKind | None = None
    error_status: int | None = None
    fault: Fault | None = None
    if failure is not None:
        kind = failure.kind
        if isinstance(kind, ErrorKind):
            if kind is ErrorKind.CONTENT_FILTER:
                blocks, stop = [], StopReason.CONTENT_FILTER
            elif kind in SUBSCRIPTION_LIMITS and kind not in answers:
                # The protocol has no way to say a subscription's limit: its plain rate limit is
                # the closest answer, and the same 429 to a client that retries.
                error, error_status, blocks = ErrorKind.RATE_LIMIT, failure.status, []
            else:
                error, error_status, blocks = kind, failure.status, []
        elif kind is FaultKind.MIDSTREAM and not request.stream:
            error, blocks = ErrorKind.SERVER_ERROR, []
        else:
            delay = directive.delay_ms
            fault = Fault(kind=kind, delay_ms=DEFAULT_DELAY_MS[kind] if delay is None else delay)

    if usage is None:
        input_tokens, output_tokens, cache_read, cache_write = iteration_usage(directive)
        usage = counted(
            directive,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            request=request,
        )
    created = now if now is not None else int(time.time())
    rate_limits = directive.rate_limits
    if error is ErrorKind.USAGE_LIMIT:
        rate_limits = exhausted(rate_limits, directive.window or "five_hour", created)
    return ResponsePlan(
        request=request,
        directive=directive,
        channel=channel,
        blocks=tuple(blocks),
        usage=usage,
        stop=stop,
        id=token(),
        created_at=created,
        error=error,
        error_status=error_status,
        error_message=(directive.error_message or None) if error is not None else None,
        fault=fault,
        rate_limits=rate_limits,
    )


def exhausted(limits: RateLimits, window: str, now: int) -> RateLimits:
    """`limits` with the window a usage limit used up, filled in where the test set none.

    A window the test left out is the one that was used up: all of it, resetting in an hour.
    A value the test set is kept as it is.
    """
    if getattr(limits, window) is not None:
        return limits
    return limits.model_copy(update={window: Window(utilization=1.0, reset=now + 3600)})


def content_of(directive: Directive) -> list[BlockSpec]:
    """The reply's blocks, in the order the test lists them.

    `blocks` is the whole content, in the order the test chose. Without it the shorthand keys
    stand for thinking, then text, then the tool calls, in that order.
    """
    if directive.blocks:
        return list(directive.blocks)
    specs: list[BlockSpec] = []
    if directive.thinking:
        specs.append(ThinkingSpec(type="thinking", text=directive.thinking))
    specs.append(TextSpec(type="text", text=directive.text))
    specs.extend(
        CallSpec(type="tool_call", **call.model_dump(exclude_unset=True))
        for call in directive.tool_calls
    )
    return specs


def counted(
    directive: Directive,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int,
    cache_write_tokens: int,
    request: RequestDescription | None = None,
) -> Usage:
    """A usage whose token counts are given and whose other measures come from the directive.

    For a count that comes from somewhere else, such as the prompt cache.

    An answer that stands for seconds of media is metered in those seconds and in no tokens.
    The directive's `seconds` says how many when it sets any, and otherwise the duration the
    request asked for does.
    """
    measures: dict[str, Any] = {name: getattr(directive, name) for name, _ in MEASURES}
    if request is not None and request.seconds > 0:
        measures["seconds"] = directive.seconds or request.seconds
        return Usage(
            input_tokens=0, output_tokens=0, cache_read_tokens=0, cache_write_tokens=0, **measures
        )
    return Usage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        reasoning_tokens=directive.reasoning,
        **measures,
    )
