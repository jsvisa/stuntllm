"""openai_realtime.codec: a conversation kept, events answered, without a server.

`Line` answers a conversation the way the server does, request by request: parsed, its directive
looked for, settled, planned and streamed. Every list of events written out here is written by
hand from the SDK's models, and `strict` checks each against them again.
"""

import asyncio
import json
from typing import Any

import pytest

from stuntllm.core.directives import Channel, resolve_directive
from stuntllm.core.faults import SUBSCRIPTION_LIMITS, ErrorKind, Fault, FaultKind
from stuntllm.core.plan import RequestDescription, ResponsePlan, StopReason, build_plan
from stuntllm.protocols.base import ERROR_STATUS, IncomingRequest, RefusedError
from stuntllm.protocols.openai_compat.errors import ERROR_MESSAGES
from stuntllm.protocols.openai_realtime.codec import (
    REALTIME_ERRORS,
    Conversation,
    OpenAIRealtimeCodec,
    audio_delta,
    event_id,
)
from stuntllm.protocols.openai_realtime.tests.schema import problems_of
from stuntllm.tests.helpers import collect, counter

NOW = 1_700_000_000
MODEL = "gpt-realtime"
CODEC = OpenAIRealtimeCodec()
ROUTE = CODEC.routes()[0]

PCM = {"type": "audio/pcm", "rate": 24000}
ARGUMENTS = '{"city":"Paris"}'

USER = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hello"}]}
CALL = {"name": "look_up", "input": {"city": "Paris"}}
CALLS = '[[stuntllm:{"tool_calls": [' + json.dumps(CALL) + "]}]]"


def hex_id(number: int) -> str:
    """The `number`-th token of a countable token source."""
    return f"{number:032x}"


def incoming(
    method: str, body: bytes = b"", talk: Conversation | None = None, **query: str
) -> IncomingRequest:
    """A request of a conversation as the codec sees it once routed: the handshake, or one
    event of the conversation `talk`."""
    return IncomingRequest(
        method, ROUTE.path, ROUTE.operation, {}, tuple(query.items()), (), body, talk
    )


class Line:
    """A conversation from its handshake on, answered as the server answers it.

    Every request is parsed, its directive looked for, the codec settled on it and its plan
    built, in that order, and the plans are kept. One token source names everything, so a test
    can say which id is which: the session takes the first token and the conversation the
    second; each answer takes one per thing it says and then one for itself; an item the client
    named no id for takes one in between.
    """

    def __init__(self, *, header: str | None = None, model: str = MODEL, **query: str) -> None:
        self.header = header
        self.query = query
        self.tokens = counter()
        codec = OpenAIRealtimeCodec(token=self.tokens)
        opened = codec.open(incoming("GET", model=model))
        assert isinstance(opened, Conversation)
        self.codec = codec
        self.talk = opened
        self.plans: list[ResponsePlan] = []
        self.opening = self.ask("GET")[0]

    def ask(
        self, event: dict[str, Any] | str | bytes, **query: str
    ) -> tuple[list[dict[str, Any]], ResponsePlan]:
        """Send one event, or the handshake as `"GET"`, and get its events and its plan. A
        string or bytes is sent as it is, the way a client that is not the SDK might."""
        if event == "GET":
            method, body = "GET", b""
        else:
            method = "WS"
            if isinstance(event, bytes):
                body = event
            else:
                body = event.encode() if isinstance(event, str) else json.dumps(event).encode()
        request = incoming(method, body, self.talk, **{**self.query, **query})
        described = self.codec.parse(request)
        resolved = resolve_directive(
            body=described.body_markers,
            query=request.query,
            headers=(("x-stuntllm", self.header),) if self.header is not None else (),
        )
        plan = build_plan(
            resolved.directive,
            self.codec.settle(described, resolved.directive),
            channel=resolved.channel,
            token=self.tokens,
            now=NOW,
        )
        self.plans.append(plan)
        frames = asyncio.run(collect(self.codec.stream(plan)))
        return [json.loads(frame) for frame in frames], plan


def logged(plan: ResponsePlan) -> dict[str, Any] | None:
    """What the request log keeps for a plan: its usage when the answer carries tokens, and
    nothing when it does not."""
    return plan.usage.model_dump() if plan.request.carries_tokens else None


def transcript_of(events: list[dict[str, Any]]) -> str:
    return "".join(
        event["delta"]
        for event in events
        if event["type"] == "response.output_audio_transcript.delta"
    )


def text_of(events: list[dict[str, Any]]) -> str:
    return "".join(
        event["delta"] for event in events if event["type"] == "response.output_text.delta"
    )


def strict(events: list[dict[str, Any]]) -> None:
    """Every event carries the fields the SDK's model names, and only those, at every depth."""
    for event in events:
        assert problems_of(event) == [], f"{event['type']}: {problems_of(event)}"


# --- what an answer shows, written out from the SDK's models ---


def session(**settings: Any) -> dict[str, Any]:
    """The session as its answer shows it: the defaults, with `settings` in place of them."""
    return {
        "id": f"sess_{hex_id(1)}",
        "object": "realtime.session",
        "type": "realtime",
        "model": MODEL,
        "instructions": "",
        "tools": [],
        "tool_choice": "auto",
        "output_modalities": ["audio"],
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
        **settings,
    }


def usage_of(
    *, heard: int = 0, cached: int = 0, given: int = 10, output: int = 5
) -> dict[str, Any]:
    """A response's usage: `given` tokens of text, `cached` of them answered by a cache, and
    `output` tokens, `heard` of them audio."""
    return {
        "input_tokens": given,
        "input_token_details": {
            "audio_tokens": 0,
            "cached_tokens": cached,
            "image_tokens": 0,
            "text_tokens": given,
        },
        "output_tokens": output,
        "output_token_details": {"audio_tokens": heard, "text_tokens": output - heard},
        "total_tokens": given + output,
    }


def response_of(answer: str, modality: str, status: str, output: list[Any], **more: Any) -> dict:
    """The response as an object: what was asked of it, what it holds and how it stands."""
    return {
        "id": f"resp_{answer}",
        "object": "realtime.response",
        "conversation_id": f"conv_{hex_id(2)}",
        "max_output_tokens": None,
        "metadata": {},
        "output": output,
        "output_modalities": [modality],
        "status": status,
        "status_details": None,
        "usage": None,
        **more,
    }


def said(answer: str, text: str, modality: str) -> dict[str, Any]:
    """The message item of a response, as it stands when it is done."""
    field = "transcript" if modality == "audio" else "text"
    return {
        "id": f"item_{answer}",
        "type": "message",
        "role": "assistant",
        "content": [{"type": f"output_{modality}", field: text}],
        "status": "completed",
    }


def opening(answer: str) -> dict[str, Any]:
    """The message item of a response as it is announced: nothing said yet."""
    return {
        "id": f"item_{answer}",
        "type": "message",
        "role": "assistant",
        "content": [],
        "status": "in_progress",
    }


def call_item(call: str, status: str, arguments: str, name: str = CALL["name"]) -> dict[str, Any]:
    """A function call item, as it is announced (`in_progress`, no arguments) and as it is done."""
    return {
        "id": f"item_{call}",
        "type": "function_call",
        "status": status,
        "arguments": arguments,
        "call_id": f"call_{call}",
        "name": name,
    }


def deltas(kind: str, answer: str, number: int, at: dict[str, Any], field: str, values: list[Any]):
    """`kind` events for each of `values`, with `field` carrying it, numbered from `number`."""
    return [
        {"type": kind, "event_id": event_id(answer, number + at_), **at, field: value}
        for at_, value in enumerate(values)
    ]


def message_events(answer: str, text: str, modality: str, first: int) -> list[dict[str, Any]]:
    """The events of the message that is the first item of the response `answer`, numbered from
    `first`: the item announced, its one part announced, that part streamed in deltas and
    reported done, and the item reported done. In audio the transcript and the audio come in
    turns, a piece of each."""
    item = {"response_id": f"resp_{answer}", "output_index": 0}
    at = {**item, "item_id": f"item_{answer}", "content_index": 0}
    split = [text[at_ : at_ + 4] for at_ in range(0, len(text), 4)]
    said_part = {"type": modality, "text" if modality == "text" else "transcript": text}

    def numbered(number: int, type_: str, **fields: Any) -> dict[str, Any]:
        return {"type": type_, "event_id": event_id(answer, number), **fields}

    if modality == "audio":
        turn = [
            event
            for at_, piece in enumerate(split)
            for event in (
                numbered(
                    first + 2 + 2 * at_, "response.output_audio_transcript.delta", delta=piece, **at
                ),
                numbered(
                    first + 3 + 2 * at_,
                    "response.output_audio.delta",
                    delta=audio_delta(answer, at_),
                    **at,
                ),
            )
        ]
        last = first + 2 + 2 * len(split)
        return [
            numbered(first, "response.output_item.added", item=opening(answer), **item),
            numbered(
                first + 1,
                "response.content_part.added",
                part={"type": "audio", "audio": "", "transcript": ""},
                **at,
            ),
            *turn,
            numbered(last, "response.output_audio_transcript.done", transcript=text, **at),
            numbered(last + 1, "response.output_audio.done", **at),
            numbered(last + 2, "response.content_part.done", part=dict(said_part), **at),
            numbered(
                last + 3, "response.output_item.done", item=said(answer, text, modality), **item
            ),
        ]
    return [
        numbered(first, "response.output_item.added", item=opening(answer), **item),
        numbered(first + 1, "response.content_part.added", part={"type": "text", "text": ""}, **at),
        *deltas("response.output_text.delta", answer, first + 2, at, "delta", split),
        numbered(first + 2 + len(split), "response.output_text.done", text=text, **at),
        numbered(first + 3 + len(split), "response.content_part.done", part=dict(said_part), **at),
        numbered(
            first + 4 + len(split),
            "response.output_item.done",
            item=said(answer, text, modality),
            **item,
        ),
    ]


def call_events(
    answer: str, index: int, call: str, asked: dict[str, Any], first: int
) -> list[dict[str, Any]]:
    """The events of one function call to `asked` (`name`, `input`) at `index` in the response
    `answer`, numbered from `first`: announced with no arguments, its arguments in deltas, the
    whole of them at the end, and the item reported done."""
    arguments = json.dumps(asked["input"], separators=(",", ":"))
    item = {"response_id": f"resp_{answer}", "output_index": index}
    at = {**item, "item_id": f"item_{call}", "call_id": f"call_{call}"}
    split = [arguments[at_ : at_ + 4] for at_ in range(0, len(arguments), 4)]

    def numbered(number: int, type_: str, **fields: Any) -> dict[str, Any]:
        return {"type": type_, "event_id": event_id(answer, number), **fields}

    return [
        numbered(
            first,
            "response.output_item.added",
            item=call_item(call, "in_progress", "", asked["name"]),
            **item,
        ),
        *deltas("response.function_call_arguments.delta", answer, first + 1, at, "delta", split),
        numbered(
            first + 1 + len(split),
            "response.function_call_arguments.done",
            arguments=arguments,
            name=asked["name"],
            **at,
        ),
        numbered(
            first + 2 + len(split),
            "response.output_item.done",
            item=call_item(call, "completed", arguments, asked["name"]),
            **item,
        ),
    ]


# --- routes and the handshake ---


def test_routes() -> None:
    assert [
        (route.method, route.path, route.operation, route.socket) for route in CODEC.routes()
    ] == [("GET", "/v1/realtime", "realtime", True)]
    assert CODEC.name == "openai_realtime"


def test_the_handshake_opens_a_session_and_a_conversation() -> None:
    line = Line()
    talk = line.talk
    assert (talk.session_id, talk.id, talk.model) == (
        f"sess_{hex_id(1)}",
        f"conv_{hex_id(2)}",
        MODEL,
    )
    assert line.opening == [
        {"type": "session.created", "event_id": event_id(hex_id(4), 0), "session": session()},
        {
            "type": "conversation.created",
            "event_id": event_id(hex_id(4), 1),
            "conversation": {"id": f"conv_{hex_id(2)}", "object": "realtime.conversation"},
        },
    ]
    # The handshake is one request of the log, and it carries no tokens.
    plan = line.plans[0]
    assert (plan.request.model, plan.request.stream, logged(plan)) == (MODEL, True, None)
    strict(line.opening)
    # A handshake that names no model opens a session of none.
    assert Line(model="").opening[0]["session"]["model"] == ""


# --- the session ---


def test_a_session_update_replaces_each_setting_it_names() -> None:
    line = Line()
    events, plan = line.ask(
        {
            "type": "session.update",
            "session": {
                "type": "realtime",
                "instructions": "Be brief.",
                "output_modalities": ["text"],
                "audio": {"output": {"voice": "ash"}},
            },
        }
    )
    # `type` is how the SDK names the kind of session it sends; it is not a setting, and a
    # setting named replaces the one the session had as a whole.
    assert events == [
        {
            "type": "session.updated",
            "event_id": event_id(hex_id(6), 0),
            "session": session(
                instructions="Be brief.",
                output_modalities=["text"],
                audio={"output": {"voice": "ash"}},
            ),
        }
    ]
    assert (plan.request.carries_tokens, plan.directive.text, plan.channel) == (False, "ok", None)
    # What an update leaves out stays as it was, and `null` clears a setting.
    events, _ = line.ask({"type": "session.update", "session": {"instructions": None}})
    assert (events[0]["session"]["instructions"], events[0]["session"]["tools"]) == (None, [])
    assert events[0]["session"]["output_modalities"] == ["text"]
    # A model in an update is the conversation's from then on.
    events, _ = line.ask({"type": "session.update", "session": {"model": "gpt-realtime-2"}})
    assert (events[0]["session"]["model"], line.talk.model) == ("gpt-realtime-2", "gpt-realtime-2")
    assert line.ask({"type": "response.create"})[1].request.model == "gpt-realtime-2"
    strict(events)


def test_a_marker_in_the_settings_directs_every_response_until_its_setting_changes() -> None:
    line = Line()
    events, plan = line.ask(
        {
            "type": "session.update",
            "session": {"instructions": "Be brief. [[stuntllm:text=from the settings; input=7]]"},
        }
    )
    # The update is not directed by the marker: its answer shows the setting without it.
    assert (events[0]["session"]["instructions"], plan.directive.text) == ("Be brief. ", "ok")
    for _ in range(2):
        events, plan = line.ask({"type": "response.create"})
        assert (plan.directive.text, plan.directive.input, plan.channel) == (
            "from the settings",
            7,
            Channel.BODY,
        )
        assert (transcript_of(events), events[-1]["response"]["usage"]) == (
            "from the settings",
            usage_of(heard=5, given=7),
        )
    # An update that changes the setting the marker sat in ends it.
    line.ask({"type": "session.update", "session": {"instructions": "Be brief."}})
    assert line.ask({"type": "response.create"})[1].directive.text == "ok"


def test_a_marker_of_the_response_create_wins_over_the_settings() -> None:
    line = Line()
    line.ask({"type": "session.update", "session": {"instructions": "[[stuntllm:text=old]]"}})
    events, plan = line.ask(
        {"type": "response.create", "response": {"instructions": "[[stuntllm:text=new]]"}}
    )
    assert (plan.directive.text, transcript_of(events)) == ("new", "new")


# --- items ---


def test_an_item_is_kept_and_announced_as_created_added_and_done() -> None:
    line = Line()
    events, plan = line.ask({"type": "conversation.item.create", "item": USER})
    kept = {"id": f"item_{hex_id(5)}", **USER}
    assert events == [
        {
            "type": kind,
            "event_id": event_id(hex_id(7), number),
            "previous_item_id": None,
            "item": kept,
        }
        for number, kind in enumerate(
            ("conversation.item.created", "conversation.item.added", "conversation.item.done")
        )
    ]
    assert (plan.request.carries_tokens, plan.directive.text, logged(plan)) == (False, "ok", None)
    # An item the client named an id for keeps it, and the item before it is named.
    events, _ = line.ask({"type": "conversation.item.create", "item": {"id": "item_9", **USER}})
    assert (events[0]["item"]["id"], events[0]["previous_item_id"]) == (
        "item_9",
        f"item_{hex_id(5)}",
    )
    # An id the client names for the item before is echoed, whether there is one or not.
    events, _ = line.ask(
        {"type": "conversation.item.create", "previous_item_id": "item_0", "item": USER}
    )
    assert (events[0]["previous_item_id"], events[0]["item"]["id"]) == (
        "item_0",
        f"item_{hex_id(10)}",
    )
    assert line.talk.items == [kept, {"id": "item_9", **USER}, {"id": f"item_{hex_id(10)}", **USER}]
    strict(events)


def test_an_items_marker_directs_the_next_response_and_no_other() -> None:
    line = Line()
    asked = {
        "type": "message",
        "role": "user",
        "content": [
            {"type": "input_text", "text": "Hello [[stuntllm:text=first; input=1; output=2]]"}
        ],
    }
    # The item's own answer is not directed by its marker, which is kept out of the item.
    events, plan = line.ask({"type": "conversation.item.create", "item": asked})
    assert (plan.directive.text, plan.channel) == ("ok", None)
    assert events[0]["item"]["content"] == [{"type": "input_text", "text": "Hello "}]
    line.ask(
        {
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "again [[stuntllm:text=second]]"}],
            },
        }
    )
    # Of several items added since the last response, the newest is read first.
    events, plan = line.ask({"type": "response.create"})
    assert (plan.directive.text, plan.directive.input, plan.channel) == ("second", 10, Channel.BODY)
    assert transcript_of(events) == "second"
    # It is spent: the next response has no marker left to read.
    _, plan = line.ask({"type": "response.create"})
    assert plan.directive.text == "ok"


def test_a_marker_the_response_create_carries_beats_one_kept_for_it() -> None:
    line = Line()
    for kept in ("one", "two"):
        line.ask(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": f"Hi [[stuntllm:text={kept}]]"}],
                },
            }
        )
        # The event's own instruction is the more direct one, wherever in it the marker sits.
        own = {"instructions": "[[stuntllm:text=asked for; input=3; output=1]]"}
        if kept == "two":
            own = {"metadata": {"note": "[[stuntllm:text=asked for; input=3; output=1]]"}}
        events, plan = line.ask({"type": "response.create", "response": own})
        assert (plan.directive.text, plan.directive.input, plan.directive.output) == (
            "asked for",
            3,
            1,
        )
        assert events[-1]["response"]["usage"] == usage_of(heard=1, given=3, output=1)
    # The next response is the one the kept markers were held for, answered or not: none is
    # left after it.
    _, plan = line.ask({"type": "response.create"})
    assert plan.directive.text == "ok"


# --- responses ---


def test_a_text_response_in_events() -> None:
    line = Line()
    line.ask({"type": "session.update", "session": {"output_modalities": ["text"]}})
    events, plan = line.ask(
        {
            "type": "response.create",
            "response": {
                "instructions": "[[stuntllm:text=Hello there; input=21; output=9; cache_read=4]]"
            },
        }
    )
    answer = hex_id(8)
    at = {"response_id": f"resp_{answer}", "output_index": 0}
    part = {**at, "item_id": f"item_{answer}", "content_index": 0}
    assert events == [
        {
            "type": "response.created",
            "event_id": event_id(answer, 0),
            "response": response_of(answer, "text", "in_progress", []),
        },
        {
            "type": "response.output_item.added",
            "event_id": event_id(answer, 1),
            "item": opening(answer),
            **at,
        },
        {
            "type": "response.content_part.added",
            "event_id": event_id(answer, 2),
            "part": {"type": "text", "text": ""},
            **part,
        },
        {
            "type": "response.output_text.delta",
            "event_id": event_id(answer, 3),
            "delta": "Hell",
            **part,
        },
        {
            "type": "response.output_text.delta",
            "event_id": event_id(answer, 4),
            "delta": "o th",
            **part,
        },
        {
            "type": "response.output_text.delta",
            "event_id": event_id(answer, 5),
            "delta": "ere",
            **part,
        },
        {
            "type": "response.output_text.done",
            "event_id": event_id(answer, 6),
            "text": "Hello there",
            **part,
        },
        {
            "type": "response.content_part.done",
            "event_id": event_id(answer, 7),
            "part": {"type": "text", "text": "Hello there"},
            **part,
        },
        {
            "type": "response.output_item.done",
            "event_id": event_id(answer, 8),
            "item": said(answer, "Hello there", "text"),
            **at,
        },
        {
            "type": "response.done",
            "event_id": event_id(answer, 9),
            "response": {
                **response_of(answer, "text", "completed", [said(answer, "Hello there", "text")]),
                "usage": usage_of(cached=4, given=21, output=9),
            },
        },
    ]
    # Only a response carries tokens, and its usage is what the test set.
    assert (plan.request.carries_tokens, plan.stop) == (True, StopReason.END_TURN)
    assert logged(plan) == {
        "input_tokens": 21,
        "output_tokens": 9,
        "cache_read_tokens": 4,
        "cache_write_tokens": 0,
        "reasoning_tokens": 0,
    }
    strict(events)


def test_an_audio_response_streams_a_transcript_with_audio_beside_it() -> None:
    line = Line()
    events, _ = line.ask(
        {
            "type": "response.create",
            "response": {"instructions": "[[stuntllm:text=Hi; input=3; output=4]]"},
        }
    )
    answer = hex_id(6)
    at = {"response_id": f"resp_{answer}", "output_index": 0}
    part = {**at, "item_id": f"item_{answer}", "content_index": 0}
    heard = said(answer, "Hi", "audio")
    assert events == [
        {
            "type": "response.created",
            "event_id": event_id(answer, 0),
            "response": response_of(answer, "audio", "in_progress", []),
        },
        {
            "type": "response.output_item.added",
            "event_id": event_id(answer, 1),
            "item": opening(answer),
            **at,
        },
        {
            "type": "response.content_part.added",
            "event_id": event_id(answer, 2),
            "part": {"type": "audio", "audio": "", "transcript": ""},
            **part,
        },
        {
            "type": "response.output_audio_transcript.delta",
            "event_id": event_id(answer, 3),
            "delta": "Hi",
            **part,
        },
        {
            "type": "response.output_audio.delta",
            "event_id": event_id(answer, 4),
            "delta": audio_delta(answer, 0),
            **part,
        },
        {
            "type": "response.output_audio_transcript.done",
            "event_id": event_id(answer, 5),
            "transcript": "Hi",
            **part,
        },
        {"type": "response.output_audio.done", "event_id": event_id(answer, 6), **part},
        {
            "type": "response.content_part.done",
            "event_id": event_id(answer, 7),
            "part": {"type": "audio", "transcript": "Hi"},
            **part,
        },
        {"type": "response.output_item.done", "event_id": event_id(answer, 8), "item": heard, **at},
        {
            "type": "response.done",
            "event_id": event_id(answer, 9),
            "response": {
                **response_of(answer, "audio", "completed", [heard]),
                "usage": usage_of(heard=4, given=3, output=4),
            },
        },
    ]
    # The audio is noise generated from the answer's id: the same seed gives the same bytes.
    assert audio_delta(answer, 0) == audio_delta(answer, 0) != audio_delta(answer, 1)
    assert len(audio_delta(answer, 0)) == 32
    strict(events)


def test_function_calls_follow_the_message_and_stream_their_arguments() -> None:
    line = Line()
    # A directive that names calls and no text leaves the default text in place.
    events, plan = line.ask({"type": "response.create", "response": {"instructions": CALLS}})
    answer, call = hex_id(7), hex_id(6)
    made = [said(answer, "ok", "audio"), call_item(call, "completed", ARGUMENTS)]
    assert events == [
        {
            "type": "response.created",
            "event_id": event_id(answer, 0),
            "response": response_of(answer, "audio", "in_progress", []),
        },
        *message_events(answer, "ok", "audio", 1),
        *call_events(answer, 1, call, CALL, 9),
        {
            "type": "response.done",
            "event_id": event_id(answer, 16),
            "response": {
                **response_of(answer, "audio", "completed", made),
                "usage": usage_of(heard=5),
            },
        },
    ]
    assert (plan.stop, logged(plan)) == (
        StopReason.TOOL_CALLS,
        {
            "input_tokens": 10,
            "output_tokens": 5,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
            "reasoning_tokens": 0,
        },
    )
    strict(events)
    # What the response said is in the conversation now: an item added afterwards follows
    # the call, which was the last thing said.
    events, _ = line.ask({"type": "conversation.item.create", "item": USER})
    assert events[0]["previous_item_id"] == f"item_{call}"
    assert line.talk.items == [*made, events[0]["item"]]


def test_calls_with_nothing_to_say_are_the_whole_of_a_response() -> None:
    line = Line()
    other = {"name": "tell_time", "input": {}}
    events, _ = line.ask(
        {
            "type": "response.create",
            "response": {
                "instructions": "[[stuntllm:"
                + json.dumps({"text": "", "tool_calls": [CALL, other]})
                + "]]"
            },
        }
    )
    answer, first, second = hex_id(7), hex_id(5), hex_id(6)
    made = [
        call_item(first, "completed", ARGUMENTS),
        call_item(second, "completed", "{}", other["name"]),
    ]
    assert events == [
        {
            "type": "response.created",
            "event_id": event_id(answer, 0),
            "response": response_of(answer, "audio", "in_progress", []),
        },
        *call_events(answer, 0, first, CALL, 1),
        *call_events(answer, 1, second, other, 8),
        {
            "type": "response.done",
            "event_id": event_id(answer, 12),
            "response": {**response_of(answer, "audio", "completed", made), "usage": usage_of()},
        },
    ]
    # Nothing was said in audio: the calls' arguments count as text tokens.
    assert line.talk.items == made
    strict(events)


def test_a_response_may_name_its_own_modality_for_that_response_alone() -> None:
    line = Line()
    events, _ = line.ask(
        {
            "type": "response.create",
            "response": {"output_modalities": ["text"], "instructions": "[[stuntllm:text=Hi]]"},
        }
    )
    assert (text_of(events), events[-1]["response"]["output_modalities"]) == ("Hi", ["text"])
    # An answer in text counts its output as text tokens.
    assert events[-1]["response"]["usage"] == usage_of(given=10, output=5)
    # `null` clears what the response would have named: the session's setting decides.
    events, _ = line.ask({"type": "response.create", "response": {"output_modalities": None}})
    assert (transcript_of(events), events[-1]["response"]["output_modalities"]) == ("ok", ["audio"])
    line.ask({"type": "session.update", "session": {"output_modalities": ["text"]}})
    assert line.ask({"type": "response.create"})[0][-1]["response"]["output_modalities"] == ["text"]
    assert line.talk.settings["output_modalities"] == ["text"]


def test_a_cleared_modality_answers_in_the_default_one() -> None:
    line = Line()
    events, _ = line.ask({"type": "session.update", "session": {"output_modalities": None}})
    assert events[0]["session"]["output_modalities"] is None
    events, _ = line.ask({"type": "response.create"})
    assert (transcript_of(events), events[-1]["response"]["output_modalities"]) == ("ok", ["audio"])
    strict(events)


def test_a_response_shows_what_was_asked_of_it_without_the_markers() -> None:
    line = Line()
    events, plan = line.ask(
        {
            "type": "response.create",
            "response": {
                "instructions": "Be brief.",
                "metadata": {"tag": "run-1 [[stuntllm:text=Hi; input=2; output=1]]"},
                "max_output_tokens": 120,
            },
        }
    )
    created, done = events[0]["response"], events[-1]["response"]
    assert (created["max_output_tokens"], created["metadata"]) == (120, {"tag": "run-1 "})
    assert (plan.directive.text, plan.channel, transcript_of(events)) == ("Hi", Channel.BODY, "Hi")
    assert done["usage"] == usage_of(heard=1, given=2, output=1)
    # The session's limit is a response's own when the response names none.
    line.ask({"type": "session.update", "session": {"max_output_tokens": 40}})
    events, _ = line.ask({"type": "response.create"})
    assert (events[0]["response"]["max_output_tokens"], events[0]["response"]["metadata"]) == (
        40,
        {},
    )
    strict(events)


def test_a_filtered_response_is_incomplete_and_says_nothing() -> None:
    line = Line()
    events, plan = line.ask(
        {
            "type": "response.create",
            "response": {"instructions": "[[stuntllm:fault=content_filter]]"},
        }
    )
    # The plan says something first, then says nothing; the answer keeps its own id.
    answer = hex_id(6)
    assert (plan.blocks, plan.stop, plan.directive.text) == ((), StopReason.CONTENT_FILTER, "ok")
    assert events == [
        {
            "type": "response.created",
            "event_id": event_id(answer, 0),
            "response": response_of(answer, "audio", "in_progress", []),
        },
        {
            "type": "response.done",
            "event_id": event_id(answer, 1),
            "response": response_of(
                answer,
                "audio",
                "incomplete",
                [],
                status_details={"type": "incomplete", "reason": "content_filter"},
                # Nothing was said in audio, so the output counts as text.
                usage=usage_of(),
            ),
        },
    ]
    # Nothing was said, so nothing joined the conversation.
    assert line.talk.items == []
    strict(events)


# --- what is refused ---


@pytest.mark.parametrize(
    ("event", "message"),
    [
        (b"", "an event must be a JSON object"),
        (b"not json", "an event must be a JSON object"),
        (b"[1, 2]", "an event must be a JSON object"),
        ('{"type": ""}', "an event must name its type"),
        ('{"type": 5}', "an event must name its type"),
        ({"session": {}}, "an event must name its type"),
        ({"type": "response.cancel"}, "the mock does not serve 'response.cancel' events"),
        (
            {"type": "input_audio_buffer.append", "audio": "AAAA"},
            "the mock does not serve 'input_audio_buffer.append' events",
        ),
        ({"type": "session.update"}, "`session` must be an object"),
        ({"type": "session.update", "session": []}, "`session` must be an object"),
        ({"type": "session.update", "session": {"instructions": 5}}, "`instructions` must be text"),
        ({"type": "session.update", "session": {"model": 2}}, "`model` must be text"),
        (
            {"type": "session.update", "session": {"output_modalities": ["audio", "text"]}},
            "`output_modalities` must name `text` or `audio`, one of them",
        ),
        (
            {"type": "session.update", "session": {"output_modalities": "audio"}},
            "`output_modalities` must name `text` or `audio`, one of them",
        ),
        (
            {"type": "session.update", "session": {"output_modalities": ["video"]}},
            "`output_modalities` must name `text` or `audio`, one of them",
        ),
        ({"type": "conversation.item.create"}, "`item` must be an object"),
        ({"type": "conversation.item.create", "item": "a thing"}, "`item` must be an object"),
        (
            {"type": "conversation.item.create", "item": {"role": "user"}},
            "`item` must name its type",
        ),
        (
            {"type": "conversation.item.create", "item": {"type": "message", "id": 7}},
            "`item.id` must be text",
        ),
        (
            {"type": "conversation.item.create", "item": USER, "previous_item_id": 3},
            "`previous_item_id` must be text",
        ),
        ({"type": "response.create", "response": []}, "`response` must be an object"),
        (
            {"type": "response.create", "response": {"instructions": 5}},
            "`instructions` must be text",
        ),
        (
            {"type": "response.create", "response": {"metadata": "a thing"}},
            "`response.metadata` must map names to text",
        ),
        (
            {"type": "response.create", "response": {"metadata": {"tag": 1}}},
            "`response.metadata` must map names to text",
        ),
        (
            {"type": "response.create", "response": {"output_modalities": ["text", "audio"]}},
            "`response.output_modalities` must name `text` or `audio`, one of them",
        ),
    ],
)
def test_an_event_the_codec_refuses_changes_nothing(
    event: dict[str, Any] | str | bytes, message: str
) -> None:
    line = Line()
    with pytest.raises(RefusedError) as caught:
        line.ask(event)
    assert (caught.value.kind, caught.value.message) == (ErrorKind.INVALID_REQUEST, message)
    # A refused event changes nothing: no setting, no item, no marker kept.
    fresh = Conversation(session_id="", id="", model="")
    assert (line.talk.settings, line.talk.items, line.talk.markers) == (fresh.settings, [], [])
    assert (line.talk.model, line.talk.id) == (MODEL, f"conv_{hex_id(2)}")


def test_a_request_of_another_kind_is_not_this_codecs_to_answer() -> None:
    with pytest.raises(TypeError, match="conversation its handshake opened"):
        CODEC.parse(incoming("GET"))
    line = Line()
    other = RequestDescription(protocol="other")
    with pytest.raises(TypeError, match="Realtime request"):
        line.codec.events(line.plans[0].model_copy(update={"request": other}))


# --- errors and faults ---


def test_an_error_event_names_the_kind_as_the_sdk_names_errors() -> None:
    codec = OpenAIRealtimeCodec(token=counter())
    seen = []
    for number, (kind, (status, type_, code, param)) in enumerate(REALTIME_ERRORS.items(), start=1):
        response = codec.error(kind)
        event = json.loads(response.body)
        assert (response.status, response.headers) == (status, ())
        assert ERROR_STATUS[kind] == status
        # Each error event has an id of its own.
        assert event == {
            "type": "error",
            "event_id": f"evt_{number:032x}",
            "error": {
                "type": type_,
                "code": code,
                "message": ERROR_MESSAGES[kind],
                "event_id": None,
                "param": param,
            },
        }
        # The SDK names two types an error can have, and no others.
        assert type_ in ("invalid_request_error", "server_error")
        seen.append(problems_of(event))
    assert seen == [[] for _ in REALTIME_ERRORS]
    # A content filter is not an error: it is an answer that says nothing. A subscription's
    # limit is answered as the plain rate limit here, by `build_plan`.
    assert set(REALTIME_ERRORS) == set(ErrorKind) - {
        ErrorKind.CONTENT_FILTER,
        *SUBSCRIPTION_LIMITS,
    }


def test_an_error_event_may_say_what_went_wrong_and_what_status_it_has() -> None:
    codec = OpenAIRealtimeCodec(token=counter())
    response = codec.error(ErrorKind.SERVER_ERROR, "boom", status=503)
    assert json.loads(response.body)["error"] == {
        "type": "server_error",
        "code": None,
        "message": "boom",
        "event_id": None,
        "param": None,
    }
    assert response.status == 503


def test_a_directive_fault_reaches_the_plan() -> None:
    line = Line()
    asked = "[[stuntllm:text=Hi; {}]]"
    _, plan = line.ask(
        {"type": "response.create", "response": {"instructions": asked.format("fault=cut")}}
    )
    assert (plan.fault, plan.stop, plan.blocks != ()) == (
        Fault(kind=FaultKind.CUT, delay_ms=0),
        StopReason.END_TURN,
        True,
    )
    _, plan = line.ask(
        {
            "type": "response.create",
            "response": {"instructions": asked.format("fault=hang; delay_ms=250")},
        }
    )
    assert plan.fault == Fault(kind=FaultKind.HANG, delay_ms=250)
    _, plan = line.ask(
        {"type": "response.create", "response": {"instructions": asked.format("fault=midstream")}}
    )
    assert plan.fault == Fault(kind=FaultKind.MIDSTREAM, delay_ms=0)
    # An error is the plan's, with nothing to say and no fault of the connection. The status
    # is the kind's own unless the test names one.
    _, plan = line.ask(
        {
            "type": "response.create",
            "response": {"instructions": asked.format("fault=server_error")},
        }
    )
    assert (plan.error, plan.error_status, plan.blocks, plan.fault) == (
        ErrorKind.SERVER_ERROR,
        None,
        (),
        None,
    )
    assert line.codec.error(plan.error).status == 500
    _, plan = line.ask(
        {
            "type": "response.create",
            "response": {"instructions": asked.format("fault=rate_limit; retry_after=2")},
        }
    )
    assert (plan.error, plan.error_status) == (ErrorKind.RATE_LIMIT, None)
    # The event a stream that turns into an error ends with is the overloaded error, as the
    # codec writes it: a server error with no code.
    _, plan = line.ask({"type": "response.create"})
    turned = json.loads(line.codec.stream_error(plan, ErrorKind.OVERLOADED, 3))
    assert turned["type"] == "error"
    assert turned["event_id"].startswith("evt_")
    assert turned["error"] == {
        "type": "server_error",
        "code": None,
        "message": ERROR_MESSAGES[ErrorKind.OVERLOADED],
        "event_id": None,
        "param": None,
    }
    assert problems_of(turned) == []


def test_the_plumbing_of_a_socket_codec() -> None:
    line = Line()
    plan = line.plans[0]
    # An answer is a run of events, each one text message, and has no single body.
    with pytest.raises(TypeError, match="no single body"):
        line.codec.encode(plan)
    assert line.codec.stream_headers(plan) == ()
    frames = asyncio.run(collect(line.codec.stream(plan)))
    assert all(isinstance(frame, bytes) for frame in frames)
    assert [json.loads(frame) for frame in frames] == line.opening
    # The handshake is streamed, and it carries no tokens.
    assert (plan.request.model, plan.request.stream, plan.request.carries_tokens) == (
        MODEL,
        True,
        False,
    )
