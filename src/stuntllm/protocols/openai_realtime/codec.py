"""OpenAI Realtime API: `/v1/realtime`, a conversation of events over a WebSocket.

A client opens a WebSocket. The server answers with the session it made (`session.created`) and
the conversation it opened (`conversation.created`), and every message after that is an event, a
JSON object named by its `type`. The mock serves three of them:

- `session.update` changes the session's settings and is answered with `session.updated`;
- `conversation.item.create` adds an item to the conversation and is answered with the three
  events the SDK names for it, each carrying the item as the mock keeps it, with an `id` when
  the client gave none: `conversation.item.created`, `conversation.item.added` and
  `conversation.item.done`;
- `response.create` is answered with a response: `response.created`, then for each thing the
  answer holds a message item or a function call item, each announced, streamed in deltas and
  reported done, and at last `response.done` with the usage the test set.

Every event is a request of its own, and the request log holds it as one. A directive reaches an
event the way it reaches any other request: in the URL or in a header of the handshake, for every
event of the conversation. A marker in the body sits where a response can read it:

- in the text of an item. The answer to that event carries nothing but the item, so the marker is
  kept for the next `response.create`, and for that one only; when several items were added
  since the last response, the newest of them is read first;
- in the settings of a `session.update`. They are the session's as long as it lasts, so their
  marker is the directive of every response, until a later update changes the setting it sits in;
- in the `instructions` or the `metadata` of the `response.create` itself.

What a response is made of comes from the session's `output_modalities`, which a `response.create`
may override for one response: `audio` (the default, as the SDK's documentation gives it) is an
answer whose message holds one audio part, streamed as `response.output_audio.delta` with its
transcript beside it in `response.output_audio_transcript.delta`; `text` is a message with one
text part. The SDK's documentation says both cannot be asked for at once, so the mock refuses
that. The audio is not speech: each delta is base64 of a fragment of PCM generated from the
answer's id.

The output of a response joins the conversation after the items the client added, so an item
added later follows it. The SDK's documentation says the items a response makes raise the
conversation's item events too; the mock sends none of them within a response, only its own.

An event the mock does not serve is answered with an `error` event. That is every other client
event: the input audio buffer, `response.cancel`, the transcription sessions and anything unknown.
"""

from __future__ import annotations

import base64
from collections.abc import AsyncIterator, Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any, ClassVar

from pydantic import Field

from stuntllm.core.directives import MARKER_START, Directive, strings_of, without_markers
from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import (
    RequestDescription,
    ResponsePlan,
    StopReason,
    TextBlock,
    ToolCallBlock,
    pieces,
    token_hex,
)
from stuntllm.core.response import Response
from stuntllm.core.usage import Usage
from stuntllm.protocols.base import Codec, IncomingRequest, RefusedError, Route, error_status
from stuntllm.protocols.openai_compat.errors import ERROR_MESSAGES, ERRORS
from stuntllm.protocols.openai_compat.responses import INCOMPLETE
from stuntllm.transports import websocket

HANDSHAKE = "handshake"
"""The event a request has when it is the one that opened the conversation."""

PCM = {"type": "audio/pcm", "rate": 24000}
"""The one audio format the SDK names a rate for: 24 kHz PCM."""

AUDIO = "audio"
"""The modality a session answers in until it is told otherwise."""

DEFAULT_SESSION: dict[str, Any] = {
    "instructions": "",
    "tools": [],
    "tool_choice": "auto",
    "output_modalities": [AUDIO],
    "audio": {
        "input": {
            "format": PCM,
            "turn_detection": {
                "type": "server_vad",
                "threshold": 0.5,
                "prefix_padding_ms": 300,
                "silence_duration_ms": 500,
            },
        },
        "output": {"format": PCM, "voice": "alloy"},
    },
}
"""The settings a session starts with, besides its `id` and its `model`.

The modalities and the turn detection's numbers are the defaults the SDK's documentation names;
which settings a session shows at all, the rest of their values and the voice are placeholders.
"""

REALTIME_ERRORS: dict[ErrorKind, tuple[int, str, str | None, str | None]] = {
    **ERRORS,
    ErrorKind.RATE_LIMIT: (429, "invalid_request_error", "rate_limit_exceeded", None),
}
"""`(status, type, code, param)` of each error kind as a Realtime `error` event reports it. The
type is one of the two the SDK names, `invalid_request_error` and `server_error`; the codes are
the OpenAI family's, which no recording confirmed for this API."""

AUDIO_BYTES = 24
"""How many bytes of PCM one audio delta carries: 12 samples, not a rendering of anything."""


@dataclass
class Conversation:
    """What one open connection remembers, from its handshake to its close."""

    session_id: str
    id: str
    """The conversation's id, which every response of this connection repeats."""
    model: str
    settings: dict[str, Any] = field(default_factory=lambda: deepcopy(DEFAULT_SESSION))
    """The session's settings as they were sent, markers included; an answer shows them without
    the markers."""
    items: list[dict[str, Any]] = field(default_factory=list)
    """The items added to the conversation, in the order they were added."""
    markers: list[str] = field(default_factory=list)
    """The texts of the items added since the last response, in which a marker may sit."""


class RealtimeRequest(RequestDescription):
    """One event of a conversation, with what its answer needs."""

    event: str = ""
    """The event's `type`, or `handshake` for the request that opened the conversation."""
    conversation: object | None = None
    """The conversation the event belongs to."""
    item: dict[str, Any] | None = None
    """The item an event adds, as the conversation keeps it."""
    previous_item_id: str | None = None
    """The item an added item follows: the last one added, unless the event named one."""
    settings: dict[str, Any] | None = None
    """The settings a `session.update` sets."""
    response: dict[str, Any] = Field(default_factory=dict)
    """What a `response.create` asks of its response."""


def event_id(answer: str, number: int) -> str:
    """The id of the `number`-th event of an answer: the answer's own, with the number at its
    end, so that no two events of one answer share an id."""
    return f"evt_{answer[:28]}{number:04x}"


def audio_delta(seed: str, number: int) -> str:
    """Base64 of one fragment of PCM, generated from `seed` and `number`.

    The same seed and the same number always give the same bytes, so a test can tell one
    answer's audio from another's. The bytes are noise: they stand for speech, they are not.
    """
    digest = sha256(f"{seed}:{number}".encode()).digest()
    return base64.b64encode(digest[:AUDIO_BYTES]).decode()


def usage_object(usage: Usage, *, audio: bool) -> dict[str, Any]:
    """A response's usage: the token counts under the Realtime API's names.

    The input is counted as text, of which the cache answered some. An answer that said
    something in audio counts its output as audio tokens, and any other as text tokens, a
    response of function calls alone in an audio session included. The rule is the mock's own.
    The Realtime API reports no tokens a cache was written with and no reasoning tokens.
    """
    heard = usage.output_tokens if audio else 0
    return {
        "input_tokens": usage.input_tokens,
        "input_token_details": {
            "audio_tokens": 0,
            "cached_tokens": usage.cache_read_tokens,
            "image_tokens": 0,
            "text_tokens": usage.input_tokens,
        },
        "output_tokens": usage.output_tokens,
        "output_token_details": {
            "audio_tokens": heard,
            "text_tokens": usage.output_tokens - heard,
        },
        "total_tokens": usage.input_tokens + usage.output_tokens,
    }


class _Run:
    """The events of one answer, in the order they are sent."""

    def __init__(self, plan: ResponsePlan) -> None:
        self.answer = plan.id
        self.response_id = f"resp_{plan.id}"
        self.events: list[dict[str, Any]] = []

    def emit(self, type_: str, **fields: Any) -> None:
        event = {"type": type_, "event_id": event_id(self.answer, len(self.events)), **fields}
        self.events.append(event)


class OpenAIRealtimeCodec(Codec):
    """The Realtime API over a WebSocket: an event in, a run of events out."""

    name: ClassVar[str] = "openai_realtime"

    def __init__(self, token: Callable[[], str] = token_hex) -> None:
        """`token` names each new session, conversation and item."""
        self.token = token

    def routes(self) -> tuple[Route, ...]:
        return (Route("GET", "/v1/realtime", "realtime", socket=True),)

    def open(self, request: IncomingRequest) -> object:
        model = next((value for name, value in request.query if name == "model"), "")
        return Conversation(
            session_id=f"sess_{self.token()}",
            id=f"conv_{self.token()}",
            model=model,
        )

    def parse(self, request: IncomingRequest) -> RequestDescription:
        talk = self._conversation(request)
        if request.method == "GET":
            # The handshake: its query names the model, and its answer is the new session.
            return RealtimeRequest(
                protocol=self.name,
                event=HANDSHAKE,
                model=talk.model,
                stream=True,
                carries_tokens=False,
                conversation=talk,
            )
        event = request.json
        if event is None:
            raise RefusedError(ErrorKind.INVALID_REQUEST, "an event must be a JSON object")
        kind = event.get("type")
        if not isinstance(kind, str) or not kind:
            raise RefusedError(ErrorKind.INVALID_REQUEST, "an event must name its type")
        common: dict[str, Any] = {
            "protocol": self.name,
            "event": kind,
            "model": talk.model,
            "stream": True,
            "conversation": talk,
        }
        if kind == "session.update":
            session = event.get("session")
            if not isinstance(session, dict):
                raise RefusedError(ErrorKind.INVALID_REQUEST, "`session` must be an object")
            _read_text(session, "instructions")
            _read_text(session, "model")
            if "output_modalities" in session:
                _read_modalities(session["output_modalities"], "output_modalities")
            # A marker in the settings is not this event's directive: the settings are the
            # session's, so every response after it reads them.
            return RealtimeRequest(**common, carries_tokens=False, settings=session)
        if kind == "conversation.item.create":
            item = event.get("item")
            if not isinstance(item, dict):
                raise RefusedError(ErrorKind.INVALID_REQUEST, "`item` must be an object")
            if not isinstance(item.get("type"), str) or not item["type"]:
                raise RefusedError(ErrorKind.INVALID_REQUEST, "`item` must name its type")
            if item.get("id") is not None and not isinstance(item["id"], str):
                raise RefusedError(ErrorKind.INVALID_REQUEST, "`item.id` must be text")
            previous = event.get("previous_item_id")
            if previous is not None and not isinstance(previous, str):
                raise RefusedError(ErrorKind.INVALID_REQUEST, "`previous_item_id` must be text")
            # A marker in the item's text is not this event's directive either: it is kept for
            # the response that comes next, so nothing of the item is offered here.
            return RealtimeRequest(
                **common, carries_tokens=False, item=dict(item), previous_item_id=previous
            )
        if kind == "response.create":
            response = event.get("response")
            if response is None:
                response = {}
            if not isinstance(response, dict):
                raise RefusedError(ErrorKind.INVALID_REQUEST, "`response` must be an object")
            _read_text(response, "instructions")
            metadata = response.get("metadata")
            if metadata is not None and (
                not isinstance(metadata, dict)
                or not all(
                    isinstance(name, str) and isinstance(value, str)
                    for name, value in metadata.items()
                )
            ):
                raise RefusedError(
                    ErrorKind.INVALID_REQUEST, "`response.metadata` must map names to text"
                )
            if "output_modalities" in response:
                _read_modalities(response["output_modalities"], "response.output_modalities")
            return RealtimeRequest(
                **common,
                response=response,
                # The most specific place comes first: this event's own response, then the
                # items added since the last response, the newest of them first, then the
                # session's settings. A marker the event carries itself wins over one kept
                # for it.
                body_markers=(response, *reversed(talk.markers), talk.settings),
            )
        raise RefusedError(ErrorKind.INVALID_REQUEST, f"the mock does not serve {kind!r} events")

    def settle(self, request: RequestDescription, directive: Directive) -> RequestDescription:
        """An event that gets an answer changes the conversation: a `session.update` replaces
        the settings it names, an item is added, and a response takes the markers the items
        since the last response brought."""
        if not isinstance(request, RealtimeRequest):
            return request
        talk = self._conversation(request)
        if request.event == "session.update" and request.settings is not None:
            # Each setting named replaces the one the session had, as a whole; the rest stay.
            settings = {key: value for key, value in request.settings.items() if key != "type"}
            talk.settings.update(settings)
            model = settings.get("model")
            if isinstance(model, str):
                talk.model = model
        elif request.event == "conversation.item.create" and request.item is not None:
            item = dict(request.item)
            if item.get("id") is None:
                # An item the client named no id for gets one; `null` names none.
                item.pop("id", None)
                item = {"id": f"item_{self.token()}", **item}
            talk.markers.extend(text for text in strings_of(item) if MARKER_START in text)
            previous = request.previous_item_id
            if previous is None and talk.items:
                previous = talk.items[-1].get("id")
            stored = _stripped(item)
            talk.items.append(stored)
            return request.model_copy(update={"item": stored, "previous_item_id": previous})
        elif request.event == "response.create":
            talk.markers.clear()
        return request

    async def stream(self, plan: ResponsePlan) -> AsyncIterator[bytes]:
        for event in self.events(plan):
            yield websocket.encode(event)

    def stream_headers(self, plan: ResponsePlan) -> Sequence[tuple[str, str]]:
        return ()

    def stream_error(self, plan: ResponsePlan, kind: ErrorKind, after: int) -> bytes:
        return self.error(kind).body

    def error(
        self,
        kind: ErrorKind,
        message: str | None = None,
        status: int | None = None,
        retry_after: int | None = None,
    ) -> Response:
        """An `error` event: what went wrong. It never names the client event, as the server
        hands the codec no such id."""
        _, type_, code, param = REALTIME_ERRORS[kind]
        return Response(
            status=error_status(kind, status),
            body=websocket.encode(
                {
                    "type": "error",
                    "event_id": f"evt_{self.token()}",
                    "error": {
                        "type": type_,
                        "code": code,
                        "message": message or ERROR_MESSAGES[kind],
                        "event_id": None,
                        "param": param,
                    },
                }
            ),
        )

    def encode(self, plan: ResponsePlan) -> Response:
        raise TypeError("a Realtime answer is a run of events: it has no single body")

    def events(self, plan: ResponsePlan) -> list[dict[str, Any]]:
        """The events that answer one request of a conversation, in the order they are sent."""
        request = plan.request
        if not isinstance(request, RealtimeRequest):
            raise TypeError("a Realtime answer needs a Realtime request")
        talk = self._conversation(request)
        if request.event == HANDSHAKE:
            return [
                {
                    "type": "session.created",
                    "event_id": event_id(plan.id, 0),
                    "session": self.session_object(talk),
                },
                {
                    "type": "conversation.created",
                    "event_id": event_id(plan.id, 1),
                    "conversation": {"id": talk.id, "object": "realtime.conversation"},
                },
            ]
        if request.event == "session.update":
            return [
                {
                    "type": "session.updated",
                    "event_id": event_id(plan.id, 0),
                    "session": self.session_object(talk),
                }
            ]
        if request.event == "conversation.item.create":
            # The SDK says the server emits `conversation.item.added` and, when the item is
            # finalized, `conversation.item.done`, and that `conversation.item.created` is
            # returned when the client adds an item. The three carry the same item.
            run = _Run(plan)
            carried = {"previous_item_id": request.previous_item_id, "item": request.item}
            run.emit("conversation.item.created", **carried)
            run.emit("conversation.item.added", **carried)
            run.emit("conversation.item.done", **carried)
            return run.events
        return self._response(plan, request, talk).events

    def session_object(self, talk: Conversation) -> dict[str, Any]:
        """The session as its answer shows it: its identity, its model and its settings."""
        return {
            "id": talk.session_id,
            "object": "realtime.session",
            "type": "realtime",
            "model": talk.model,
            **_stripped(talk.settings),
        }

    def _response(self, plan: ResponsePlan, request: RealtimeRequest, talk: Conversation) -> _Run:
        """A response in events: created, then each of its items, then done."""
        run = _Run(plan)
        named = request.response.get("output_modalities", talk.settings.get("output_modalities"))
        modality = named[0] if isinstance(named, list) and named else AUDIO
        filtered = plan.stop is StopReason.CONTENT_FILTER
        run.emit(
            "response.created",
            response=self._response_object(plan, request, talk, "in_progress", [modality], []),
        )
        output: list[dict[str, Any]] = []
        # Whether the answer said something in audio: only then does its output count as audio.
        spoke = False
        if not filtered:
            text = "".join(block.text for block in plan.blocks if isinstance(block, TextBlock))
            calls = [block for block in plan.blocks if isinstance(block, ToolCallBlock)]
            # The message is the first item when it has something to say; function calls follow.
            if text or not calls:
                output.append(_message(run, plan, text, modality))
                spoke = modality == AUDIO
            for at, call in enumerate(calls, start=len(output)):
                output.append(_function_call(run, at, call))
        # What the response said is in the conversation now, after the items the client added;
        # the same plan is not added twice.
        if output and (not talk.items or talk.items[-1].get("id") != output[-1]["id"]):
            talk.items.extend(deepcopy(output))
        status = "incomplete" if plan.stop in INCOMPLETE else "completed"
        done = self._response_object(plan, request, talk, status, [modality], output)
        done["usage"] = usage_object(plan.usage, audio=spoke)
        run.emit("response.done", response=done)
        return run

    def _response_object(
        self,
        plan: ResponsePlan,
        request: RealtimeRequest,
        talk: Conversation,
        status: str,
        modalities: Sequence[str],
        output: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """The response as an object: what was asked of it, what it holds and how it stands.

        Its `max_output_tokens` is the one the `response.create` named, else the session's; its
        `metadata` is the `response.create`'s own. `status_details` and `usage` are there from
        the start as `null` and say something only at the end: a response is created as this
        object and reported done as the same one with more in it.
        """
        own = request.response
        metadata = own.get("metadata")
        object_: dict[str, Any] = {
            "id": f"resp_{plan.id}",
            "object": "realtime.response",
            "conversation_id": talk.id,
            "max_output_tokens": own.get(
                "max_output_tokens", talk.settings.get("max_output_tokens")
            ),
            # A response the client gave no metadata has none, and shows it as none.
            "metadata": {} if metadata is None else _stripped(metadata),
            "output": output,
            "output_modalities": list(modalities),
            "status": status,
            "status_details": None,
            "usage": None,
        }
        if status == "incomplete":
            # `RealtimeResponseStatus.reason` in the `openai` SDK
            # (`types/realtime/realtime_response_status.py`).
            object_["status_details"] = {"type": "incomplete", "reason": INCOMPLETE[plan.stop]}
        return object_

    def _conversation(self, request: IncomingRequest | RealtimeRequest) -> Conversation:
        """The conversation a request belongs to. The server makes one for each socket before
        the handshake is parsed, and hands the same one back with every event."""
        talk = request.session if isinstance(request, IncomingRequest) else request.conversation
        if not isinstance(talk, Conversation):
            raise TypeError("a Realtime request needs the conversation its handshake opened")
        return talk


def _message(run: _Run, plan: ResponsePlan, text: str, modality: str) -> dict[str, Any]:
    """The events of the assistant message that is the first item of a response: announced, then
    its one part streamed in deltas, then the item reported done. Returns the item as it stands
    when it is done.

    The item events carry the response and the item; the part events and the deltas also say
    which part they are about.
    """
    item_id = f"item_{plan.id}"
    item = {"response_id": run.response_id, "output_index": 0}
    at = {**item, "item_id": item_id, "content_index": 0}
    run.emit(
        "response.output_item.added",
        item={
            "id": item_id,
            "type": "message",
            "role": "assistant",
            "content": [],
            "status": "in_progress",
        },
        **item,
    )
    if modality == AUDIO:
        # The transcript and the audio come in turns, a piece of each.
        run.emit(
            "response.content_part.added",
            part={"type": "audio", "audio": "", "transcript": ""},
            **at,
        )
        for number, piece in enumerate(pieces(text)):
            run.emit("response.output_audio_transcript.delta", delta=piece, **at)
            run.emit("response.output_audio.delta", delta=audio_delta(plan.id, number), **at)
        run.emit("response.output_audio_transcript.done", transcript=text, **at)
        run.emit("response.output_audio.done", **at)
        part = {"type": "audio", "transcript": text}
    else:
        run.emit("response.content_part.added", part={"type": "text", "text": ""}, **at)
        for piece in pieces(text):
            run.emit("response.output_text.delta", delta=piece, **at)
        run.emit("response.output_text.done", text=text, **at)
        part = {"type": "text", "text": text}
    run.emit("response.content_part.done", part=dict(part), **at)
    done = {
        "id": item_id,
        "type": "message",
        "role": "assistant",
        "content": [{**part, "type": f"output_{modality}"}],
        "status": "completed",
    }
    run.emit("response.output_item.done", item=done, **item)
    return done


def _function_call(run: _Run, index: int, call: ToolCallBlock) -> dict[str, Any]:
    """The events of one function call at `index` in the response: announced with no arguments,
    its arguments in deltas, the whole of them at the end, and the item reported done."""
    item_id, call_id = f"item_{call.id}", call.wire_id("call_")
    item = {"response_id": run.response_id, "output_index": index}
    arguments = {**item, "item_id": item_id, "call_id": call_id}
    opening = {
        "id": item_id,
        "type": "function_call",
        "status": "in_progress",
        "arguments": "",
        "call_id": call_id,
        "name": call.name,
    }
    run.emit("response.output_item.added", item=opening, **item)
    for piece in pieces(call.arguments):
        run.emit("response.function_call_arguments.delta", delta=piece, **arguments)
    run.emit(
        "response.function_call_arguments.done",
        arguments=call.arguments,
        name=call.name,
        **arguments,
    )
    done = {**opening, "arguments": call.arguments, "status": "completed"}
    run.emit("response.output_item.done", item=done, **item)
    return done


def _stripped(value: Any) -> Any:
    """A copy of a JSON value with every marker removed from its texts, for what a request
    asked that its answer repeats."""
    if isinstance(value, str):
        return without_markers(value)
    if isinstance(value, dict):
        return {key: _stripped(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_stripped(item) for item in value]
    return value


def _read_text(holder: dict[str, Any], name: str) -> None:
    if holder.get(name) is not None and not isinstance(holder[name], str):
        raise RefusedError(ErrorKind.INVALID_REQUEST, f"`{name}` must be text")


def _read_modalities(value: Any, name: str) -> None:
    """`output_modalities` names what an answer is made of. The SDK's models allow `text` and
    `audio`, and its documentation says a request names one of them: audio, which comes with a
    transcript, or text. `null` clears the setting, and the answer is in the default one."""
    if value is None:
        return
    if (
        not isinstance(value, list)
        or len(value) != 1
        or not isinstance(value[0], str)
        or value[0] not in ("text", AUDIO)
    ):
        raise RefusedError(
            ErrorKind.INVALID_REQUEST, f"`{name}` must name `text` or `audio`, one of them"
        )
