"""OpenAI's official SDK as the client of the Realtime API over WebSocket: an event is right
only if it parses, into the model the SDK keeps for its type.

The SDK's `connect()` returns as soon as the socket is open, before the first event arrives,
and its `recv()` waits without a limit. Each conversation here keeps a timer that closes the
socket, so a test waiting for an event the mock never sends fails instead of hanging.
"""

import base64
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from urllib.parse import urlsplit

import httpx
import pytest
from openai import OpenAI
from openai.resources.realtime.realtime import RealtimeConnection
from openai.types.realtime import (
    ConversationCreatedEvent,
    ConversationItemAdded,
    ConversationItemCreatedEvent,
    ConversationItemDone,
    RealtimeErrorEvent,
    RealtimeResponseUsage,
    RealtimeResponseUsageInputTokenDetails,
    RealtimeResponseUsageOutputTokenDetails,
    ResponseAudioDeltaEvent,
    ResponseAudioTranscriptDeltaEvent,
    ResponseDoneEvent,
    ResponseTextDeltaEvent,
    SessionCreatedEvent,
    SessionUpdatedEvent,
)
from websockets.exceptions import ConnectionClosed

from stuntllm.conftest import TEST_KEY

MODEL = "gpt-realtime"
LIMIT = 20.0
"""Seconds a conversation may wait for one event before its socket is closed for it."""

USER = {
    "type": "message",
    "role": "user",
    "content": [{"type": "input_text", "text": "Hi"}],
}
CALL = {"name": "look_up", "input": {"city": "Paris"}}


def marker(**directive: Any) -> str:
    return "[[stuntllm:" + json.dumps(directive) + "]]"


def usage(*, heard: int, given: int, output: int) -> RealtimeResponseUsage:
    """The usage of a response: `given` tokens in, `output` tokens out, `heard` of them audio."""
    return RealtimeResponseUsage(
        input_tokens=given,
        output_tokens=output,
        total_tokens=given + output,
        input_token_details=RealtimeResponseUsageInputTokenDetails(
            audio_tokens=0, cached_tokens=0, image_tokens=0, text_tokens=given
        ),
        output_token_details=RealtimeResponseUsageOutputTokenDetails(
            audio_tokens=heard, text_tokens=output - heard
        ),
    )


@contextmanager
def bounded(connection: RealtimeConnection) -> Iterator[None]:
    """Close the socket from a timer, should the test wait too long for an event."""
    timer = threading.Timer(LIMIT, connection.close)
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        timer.cancel()


@contextmanager
def conversation(
    client: OpenAI, **options: Any
) -> Iterator[tuple[RealtimeConnection, SessionCreatedEvent, ConversationCreatedEvent]]:
    """A conversation the SDK opened, its handshake read: the session, then the conversation."""
    with client.realtime.connect(model=MODEL, **options) as connection, bounded(connection):
        created = connection.recv()
        started = connection.recv()
        assert isinstance(created, SessionCreatedEvent)
        assert isinstance(started, ConversationCreatedEvent)
        yield connection, created, started


def answered(connection: RealtimeConnection) -> list[Any]:
    """The events of one answer, up to the event that ends it."""
    seen = []
    for _ in range(100):
        event = connection.recv()
        seen.append(event)
        if event.type in ("response.done", "error"):
            return seen
    raise AssertionError(f"no end to the answer: {[event.type for event in seen]}")


def read_until_closed(connection: RealtimeConnection, seen: list[Any]) -> None:
    """Read what comes, for as long as the socket is there."""
    while True:
        seen.append(connection.recv())


def said(events: list[Any]) -> str:
    """What a response said, in text or in the transcript of its audio."""
    return "".join(
        event.delta
        for event in events
        if event.type in ("response.output_text.delta", "response.output_audio_transcript.delta")
    )


def logged(http: httpx.Client) -> list[dict[str, Any]]:
    return http.get("/stuntllm/requests").json()["requests"]


def test_the_handshake_opens_a_session_and_a_conversation(openai_client: OpenAI) -> None:
    with conversation(openai_client) as (connection, created, started):
        assert (created.type, created.event_id[:4]) == ("session.created", "evt_")
        session = created.session
        assert (session.id[:5], session.object, session.type) == (
            "sess_",
            "realtime.session",
            "realtime",
        )
        assert (session.model, session.output_modalities, session.instructions) == (
            MODEL,
            ["audio"],
            "",
        )
        assert (session.tools, session.tool_choice) == ([], "auto")
        sound = session.audio.output
        assert (sound.format.rate, sound.format.type, sound.voice) == (
            24000,
            "audio/pcm",
            "alloy",
        )
        assert (started.type, started.conversation.id[:5], started.conversation.object) == (
            "conversation.created",
            "conv_",
            "realtime.conversation",
        )
        # A setting the update names is replaced; the answer shows the session as it is now.
        connection.session.update(
            session={"instructions": "Be brief.", "output_modalities": ["text"]}
        )
        updated = connection.recv()
        assert isinstance(updated, SessionUpdatedEvent)
        assert (updated.session.instructions, updated.session.output_modalities) == (
            "Be brief.",
            ["text"],
        )
        # An item is announced three times, as the SDK's docstrings say, each with the item.
        connection.conversation.item.create(item=USER)
        announced = [connection.recv() for _ in range(3)]
        assert [type(event) for event in announced] == [
            ConversationItemCreatedEvent,
            ConversationItemAdded,
            ConversationItemDone,
        ]
        first = announced[0].item
        assert first.model_dump(exclude_none=True) == {"id": first.id, **USER}
        assert first.id.startswith("item_")
        for event in announced:
            assert (event.item, event.previous_item_id) == (first, None)


def test_a_text_response_arrives_as_deltas_and_ends_with_its_usage(openai_client: OpenAI) -> None:
    with conversation(openai_client) as (connection, _, _):
        connection.session.update(session={"output_modalities": ["text"]})
        connection.recv()
        connection.response.create(
            response={"instructions": marker(text="Hi there", input=7, output=3)}
        )
        events = answered(connection)
        kinds = [event.type for event in events]
        assert kinds[:3] == [
            "response.created",
            "response.output_item.added",
            "response.content_part.added",
        ]
        assert kinds[-4:] == [
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.done",
        ]
        deltas = [event for event in events if event.type == "response.output_text.delta"]
        assert all(isinstance(event, ResponseTextDeltaEvent) for event in deltas)
        assert "".join(event.delta for event in deltas) == "Hi there"
        done = events[-1]
        assert isinstance(done, ResponseDoneEvent)
        assert (done.response.status, done.response.output_modalities) == ("completed", ["text"])
        assert done.response.usage == usage(heard=0, given=7, output=3)
        # The item the response ends with says what the deltas said, and nothing else.
        item = next(e for e in events if e.type == "response.output_item.done").item
        assert item.model_dump(exclude_none=True) == {
            "id": item.id,
            "content": [{"type": "output_text", "text": "Hi there"}],
            "role": "assistant",
            "status": "completed",
            "type": "message",
        }
        assert done.response.output == [item]


def test_an_audio_response_streams_a_transcript_with_audio_beside_it(
    openai_client: OpenAI,
) -> None:
    with conversation(openai_client) as (connection, _, _):
        connection.response.create(
            response={"instructions": marker(text="Hi there", input=7, output=3)}
        )
        events = answered(connection)
        spoken = [
            event.type
            for event in events
            if event.type
            in ("response.output_audio_transcript.delta", "response.output_audio.delta")
        ]
        # A piece of the transcript, then the audio that says it.
        assert (
            spoken
            == [
                "response.output_audio_transcript.delta",
                "response.output_audio.delta",
            ]
            * 2
        )
        transcript = [
            event for event in events if event.type == "response.output_audio_transcript.delta"
        ]
        audio = [event for event in events if event.type == "response.output_audio.delta"]
        assert all(isinstance(event, ResponseAudioTranscriptDeltaEvent) for event in transcript)
        assert all(isinstance(event, ResponseAudioDeltaEvent) for event in audio)
        assert "".join(event.delta for event in transcript) == "Hi there"
        assert {len(base64.b64decode(event.delta)) for event in audio} == {24}
        for said_it, sounded_it in zip(transcript, audio, strict=True):
            assert (said_it.item_id, said_it.content_index) == (
                sounded_it.item_id,
                sounded_it.content_index,
            )
        done = events[-1]
        assert (done.response.output_modalities, done.response.usage) == (
            ["audio"],
            usage(heard=3, given=7, output=3),
        )
        item = done.response.output[0]
        assert item.model_dump(exclude_none=True) == {
            "id": item.id,
            "content": [{"type": "output_audio", "transcript": "Hi there"}],
            "role": "assistant",
            "status": "completed",
            "type": "message",
        }


# --- the directive ---


def test_a_marker_in_an_items_text_names_the_next_response(openai_client: OpenAI) -> None:
    with conversation(openai_client) as (connection, _, _):
        connection.session.update(session={"output_modalities": ["text"]})
        connection.recv()
        asked = {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "Hello [[stuntllm:text=Hi there]]"}],
        }
        connection.conversation.item.create(item=asked)
        for _ in range(3):
            assert connection.recv().item.content[0].text == "Hello "
        connection.response.create()
        assert said(answered(connection)) == "Hi there"
        # It was for one response: the next one is the mock's own.
        connection.response.create()
        events = answered(connection)
        assert (said(events), events[-1].response.usage) == (
            "ok",
            usage(heard=0, given=10, output=5),
        )


def test_a_directive_in_the_url_or_in_a_header_reaches_every_response(
    openai_client: OpenAI, http: httpx.Client
) -> None:
    """The URL and the handshake's headers are the only places a directive fits once the socket
    is open; a directive in the URL beats one in a header."""
    options = {
        "extra_query": {"stuntllm": "text=from the url"},
        "extra_headers": {"x-stuntllm": "text=from the header"},
    }
    with conversation(openai_client, **options) as (connection, _, _):
        for _ in range(2):
            connection.response.create()
            assert said(answered(connection)) == "from the url"
    assert [(entry["channel"], entry["directive"]["text"]) for entry in logged(http)[1:]] == [
        ("url", "from the url")
    ] * 2
    before = len(logged(http))
    with conversation(
        openai_client, extra_headers={"x-stuntllm": "text=from the header; input=2"}
    ) as (connection, _, _):
        connection.response.create()
        events = answered(connection)
        assert said(events) == "from the header"
        assert events[-1].response.usage == usage(heard=5, given=2, output=5)
    # The handshake is a request of its own; the event follows it.
    after = logged(http)[before + 1 :]
    assert [(entry["channel"], entry["directive"]["text"]) for entry in after] == [
        ("header", "from the header")
    ]


def test_the_beta_client_opens_the_same_conversation(server_url: str) -> None:
    """The beta client takes the socket's address from `websocket_base_url`, and sends the same
    events."""
    address = urlsplit(server_url)
    beta = OpenAI(
        base_url=f"{server_url}/v1",
        api_key=TEST_KEY,
        max_retries=0,
        websocket_base_url=f"ws://{address.hostname}:{address.port}/v1",
    )
    try:
        with (
            beta.beta.realtime.connect(
                model=MODEL, extra_headers={"x-stuntllm": "text=from the beta client"}
            ) as connection,
            bounded(connection),
        ):
            created = connection.recv()
            # The beta client keeps a second copy of the event models: the event is read by
            # what it says, not by the class it parses into.
            assert (created.type, created.session.model) == ("session.created", MODEL)
            connection.recv()
            connection.response.create()
            events = answered(connection)
            assert (said(events), events[-1].type) == ("from the beta client", "response.done")
    finally:
        beta.close()


# --- what goes wrong ---


def test_an_unserved_event_is_an_error_event_and_the_conversation_goes_on(
    openai_client: OpenAI,
) -> None:
    with conversation(openai_client) as (connection, _, _):
        # The SDK returns an error event from `recv()`; it does not raise.
        connection.input_audio_buffer.append(audio="AAAA")
        error = connection.recv()
        assert isinstance(error, RealtimeErrorEvent)
        assert (error.type, error.error.type, error.error.code, error.error.event_id) == (
            "error",
            "invalid_request_error",
            None,
            None,
        )
        assert error.error.message == "the mock does not serve 'input_audio_buffer.append' events"
        # Its iterator yields the error event and keeps waiting for what comes next.
        connection.send_raw(json.dumps({"type": "input_audio_buffer.append", "audio": "AAAA"}))
        assert next(iter(connection)).type == "error"
        connection.session.update(session={"output_modalities": ["text"]})
        connection.recv()
        connection.response.create()
        assert answered(connection)[-1].type == "response.done"


@pytest.mark.parametrize(
    ("fields", "kind", "code"),
    [
        ({"fault": "server_error"}, "server_error", None),
        ({"fault": "429"}, "invalid_request_error", "rate_limit_exceeded"),
    ],
)
def test_an_error_directive_is_read_as_the_error_the_sdk_models(
    openai_client: OpenAI, fields: dict[str, Any], kind: str, code: str | None
) -> None:
    with conversation(openai_client) as (connection, _, _):
        connection.response.create(response={"instructions": marker(text="abcdefgh", **fields)})
        events = answered(connection)
        assert [event.type for event in events] == ["error"]
        error = events[0]
        assert isinstance(error, RealtimeErrorEvent)
        assert (error.error.type, error.error.code, error.error.param) == (kind, code, None)
        assert error.error.message
        # An error ends one answer, not the conversation.
        connection.response.create()
        assert answered(connection)[-1].type == "response.done"


def test_a_filtered_response_is_incomplete_and_says_nothing(openai_client: OpenAI) -> None:
    with conversation(openai_client) as (connection, _, _):
        connection.response.create(
            response={"instructions": marker(text="abcdefgh", fault="content_filter")}
        )
        events = answered(connection)
        assert [event.type for event in events] == ["response.created", "response.done"]
        done = events[-1].response
        assert (done.status, done.output) == ("incomplete", [])
        assert (done.status_details.type, done.status_details.reason) == (
            "incomplete",
            "content_filter",
        )
        assert done.usage == usage(heard=0, given=10, output=5)


@pytest.mark.parametrize(
    ("fields", "arrives"),
    [
        ({"fault": "cut"}, True),
        ({"fault": "hang", "delay_ms": 100}, False),
        ({"fault": "reset"}, False),
    ],
)
def test_a_fault_that_takes_the_socket_away_ends_the_conversation(
    openai_client: OpenAI, fields: dict[str, Any], arrives: bool
) -> None:
    """A cut, a hang and a reset close the connection underneath the socket: the SDK raises
    what its WebSocket library raises, and no `response.done` ever comes."""
    with conversation(openai_client) as (connection, _, _):
        connection.response.create(response={"instructions": marker(text="abcdefgh", **fields)})
        seen = []
        with pytest.raises(ConnectionClosed):
            read_until_closed(connection, seen)
    kinds = [event.type for event in seen]
    assert ("response.created" in kinds) is arrives
    assert "response.done" not in kinds


def test_a_fault_in_the_middle_of_an_answer_is_an_error_event_and_the_socket_goes_on(
    openai_client: OpenAI,
) -> None:
    with conversation(openai_client) as (connection, _, _):
        connection.response.create(
            response={"instructions": marker(text="abcdefgh", fault="midstream")}
        )
        events = answered(connection)
        assert events[0].type == "response.created"
        error = events[-1]
        assert isinstance(error, RealtimeErrorEvent)
        assert error.error.type == "server_error"
        assert "response.done" not in [event.type for event in events]
        connection.response.create()
        assert answered(connection)[-1].type == "response.done"


# --- the wire and the log ---


def test_a_socket_route_is_refused_over_plain_http(http: httpx.Client) -> None:
    refused = http.get("/v1/realtime", params={"model": MODEL})
    assert refused.status_code == 426
    assert (refused.headers["upgrade"], refused.headers["connection"]) == (
        "websocket",
        "upgrade",
    )


def test_a_binary_frame_is_an_error_event_and_is_logged_by_its_size(
    openai_client: OpenAI, http: httpx.Client
) -> None:
    with conversation(openai_client) as (connection, _, _):
        connection.send_raw(b"\x00\x01\xff")
        error = connection.recv()
        assert isinstance(error, RealtimeErrorEvent)
        assert error.error.message == "an event must be a JSON object"
    entries = logged(http)
    assert [(entry["method"], entry["status"], entry["body"]) for entry in entries[1:]] == [
        ("WS", 400, {"size": 3, "content_type": "application/octet-stream"})
    ]
    # A frame carries no headers of its own: what is logged is the handshake's.
    assert entries[1]["headers"] == entries[0]["headers"]


def test_every_event_is_logged_as_a_request_of_its_own(
    openai_client: OpenAI, http: httpx.Client
) -> None:
    with conversation(openai_client) as (connection, _, _):
        connection.session.update(session={"instructions": "Be brief."})
        connection.recv()
        connection.response.create(response={"instructions": marker(text="Hi", input=7, output=3)})
        answered(connection)
    entries = logged(http)
    handshake, update, create = entries
    assert (handshake["method"], handshake["status"], handshake["protocol"]) == (
        "GET",
        101,
        "openai_realtime",
    )
    assert (handshake["path"], handshake["model"], handshake["body"]) == (
        "/v1/realtime",
        MODEL,
        None,
    )
    assert all(entry["stream"] is True for entry in entries)
    # The key of the handshake is never kept; no credential is anywhere in the log.
    assert handshake["headers"]["authorization"] == "<redacted>"
    assert TEST_KEY not in json.dumps(entries)
    assert [(entry["status"], entry["body"]) for entry in (update, create)] == [
        (200, {"type": "session.update", "session": {"instructions": "Be brief."}}),
        (
            200,
            {
                "type": "response.create",
                "response": {"instructions": marker(text="Hi", input=7, output=3)},
            },
        ),
    ]
    # Only a response is metered.
    assert update["usage"] is None
    assert (create["channel"], create["directive"]["text"]) == ("body", "Hi")
    assert create["usage"] == {
        "input_tokens": 7,
        "output_tokens": 3,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "reasoning_tokens": 0,
    }
