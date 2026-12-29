"""`ttft_ms` and `chunk_ms`: an answer that arrives at a chosen pace, and a client that leaves."""

from __future__ import annotations

import asyncio
import itertools
import json
import time
from collections.abc import Callable, Iterator
from typing import Any

import httpx
import pytest
import uvicorn
from starlette.types import Message

from stuntllm.core.directives import parse_directive
from stuntllm.core.faults import answer
from stuntllm.core.plan import RequestDescription, build_plan
from stuntllm.core.tests.test_fault_injection import EVENTS, FakeEncoder
from stuntllm.protocols.registry import default_codecs
from stuntllm.server import AsgiConnection, Stuntllm
from stuntllm.testing import Running, running
from stuntllm.tests.echo import EchoCodec

PATH = "/v1/messages"


def marker(**directive: Any) -> str:
    return "[[stuntllm:" + json.dumps(directive) + "]]"


def body(stream: bool = True, **directive: Any) -> dict[str, Any]:
    return {
        "model": "claude-test",
        "max_tokens": 100,
        "stream": stream,
        "messages": [{"role": "user", "content": marker(**directive)}],
    }


def unmarked() -> dict[str, Any]:
    """A request with no directive of its own, for the URL and the header to give one."""
    return {**body(stream=False), "messages": [{"role": "user", "content": "hello"}]}


# --- what goes on the wire, and when, without a clock ---


def on_the_wire(*, stream: bool = True, **directive: Any) -> list[tuple[str, object]]:
    """Every ASGI message and every wait of one answer, in the order they happen."""
    seen: list[tuple[str, object]] = []

    async def send(message: Message) -> None:
        if message["type"] == "http.response.start":
            seen.append(("start", message["status"]))
        else:
            seen.append(("body", message["body"]))

    async def receive() -> Message:
        raise AssertionError("a fake sleep leaves nothing to watch for")

    async def sleep(seconds: float) -> None:
        seen.append(("sleep", seconds))

    plan = build_plan(parse_directive(directive), RequestDescription(protocol="t", stream=stream))
    asyncio.run(answer(plan, FakeEncoder(), AsgiConnection(send, receive), sleep=sleep))
    return seen


def test_each_event_leaves_before_the_wait_for_the_next() -> None:
    expected: list[tuple[str, object]] = [("sleep", 0.3), ("start", 200)]
    for at, event in enumerate(EVENTS):
        if at:
            expected.append(("sleep", 0.02))
        expected.append(("body", event.encode()))
    assert on_the_wire(ttft_ms=300, chunk_ms=20) == [*expected, ("body", b"")]


def test_chunk_ms_alone_waits_between_events_only() -> None:
    seen = on_the_wire(chunk_ms=20)
    assert [value for name, value in seen if name == "sleep"] == [0.02] * (len(EVENTS) - 1)
    assert seen[0] == ("start", 200)


def test_an_answer_that_does_not_stream_waits_for_the_first_byte_only() -> None:
    seen = on_the_wire(stream=False, ttft_ms=300, chunk_ms=20)
    assert [name for name, _ in seen] == ["sleep", "start", "body", "body"]
    assert seen[0] == ("sleep", 0.3)


def test_a_slow_fault_waits_and_then_the_answer_is_paced() -> None:
    seen = on_the_wire(fault="slow", delay_ms=1000, ttft_ms=300)
    assert seen[:3] == [("sleep", 1.0), ("sleep", 0.3), ("start", 200)]


@pytest.mark.parametrize(
    ("fault", "events"), [("cut", 3), ("truncate", 3), ("midstream", 4)], ids=str
)
def test_pacing_combines_with_a_fault(fault: str, events: int) -> None:
    seen: list[str] = []

    class Connection:
        async def start(self, status: int, headers: Any) -> None: ...
        async def write(self, data: bytes) -> None:
            seen.append("write")

        async def flush(self) -> None: ...
        async def finish(self) -> None:
            seen.append("finish")

        async def drop(self) -> None:
            seen.append("drop")

        async def reset(self) -> None: ...

    async def sleep(seconds: float) -> None:
        seen.append("sleep")

    plan = build_plan(
        parse_directive({"fault": fault, "ttft_ms": 1, "chunk_ms": 1}),
        RequestDescription(protocol="t", stream=True),
    )
    asyncio.run(answer(plan, FakeEncoder(), Connection(), sleep=sleep))
    end = "drop" if fault == "cut" else "finish"
    assert seen == ["sleep", "write", *["sleep", "write"] * (events - 1), end]


@pytest.mark.parametrize("fault", ["429", "500", "usage_limit"])
def test_an_http_error_does_not_wait(fault: str) -> None:
    names = [name for name, _ in on_the_wire(fault=fault, ttft_ms=300, chunk_ms=20)]
    assert "sleep" not in names


def test_a_content_filter_is_an_answer_and_is_paced() -> None:
    assert on_the_wire(fault="content_filter", ttft_ms=300)[0] == ("sleep", 0.3)


def test_reset_and_hang_have_no_first_byte_to_wait_for() -> None:
    plans = [
        build_plan(
            parse_directive({"fault": fault, "ttft_ms": 300}), RequestDescription(protocol="t")
        )
        for fault in ("reset", "hang")
    ]
    waits: list[float] = []

    class Connection:
        async def reset(self) -> None: ...
        async def drop(self) -> None: ...

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    for plan in plans:
        asyncio.run(answer(plan, FakeEncoder(), Connection(), sleep=sleep))  # type: ignore[arg-type]
    assert waits == [30.0]


@pytest.mark.parametrize("key", ["ttft_ms", "chunk_ms"])
def test_a_pace_is_a_whole_number_of_milliseconds(key: str) -> None:
    for bad in (-1, 0.5, "fast"):
        with pytest.raises(ValueError, match=key):
            parse_directive({key: bad})


# --- a real server: the clock, the SDKs and every channel ---


@pytest.fixture(scope="module")
def mock() -> Iterator[Running]:
    with running() as served:
        yield served


def arrivals(mock: Running, path: str = PATH, **request: Any) -> tuple[float, list[float]]:
    """When the headers and then each piece of the body arrived, in seconds from the request."""
    with httpx.Client(base_url=mock.url, trust_env=False) as client:
        client.get("/stuntllm/health")
        started = time.monotonic()
        with client.stream("POST", path, **request) as response:
            headers = time.monotonic() - started
            pieces = [time.monotonic() - started for _ in response.iter_raw()]
    return headers, pieces


def test_a_stream_arrives_at_its_pace(mock: Running) -> None:
    headers, pieces = arrivals(mock, json=body(ttft_ms=200, chunk_ms=60))
    assert headers >= 0.18
    assert len(pieces) >= 5
    # The events come apart, not together at the end. The median, as a busy client may read one
    # late and the next on time.
    gaps = [later - earlier for earlier, later in itertools.pairwise(pieces)]
    assert sorted(gaps)[len(gaps) // 2] > 0.03, gaps
    assert pieces[-1] < 3


@pytest.mark.parametrize(
    "request_of",
    [
        lambda: {"json": unmarked(), "path": PATH + "?stuntllm=ttft_ms%3D200"},
        lambda: {"json": unmarked(), "headers": {"x-stuntllm": "ttft_ms=200"}},
        lambda: {"json": body(stream=False, ttft_ms=200, chunk_ms=5000)},
    ],
    ids=["url", "header", "body"],
)
def test_every_channel_takes_the_keys(mock: Running, request_of: Callable[[], Any]) -> None:
    headers, pieces = arrivals(mock, **request_of())
    assert 0.18 <= headers < 3
    assert pieces[-1] < 3


def test_the_defaults_pace_every_request_and_the_bytes_are_the_same() -> None:
    with running(defaults={"ttft_ms": 100, "chunk_ms": 20}) as paced, running() as plain:
        answers = [
            httpx.post(served.url + PATH, json=body(), trust_env=False) for served in (paced, plain)
        ]
        first, second = (response.text.count("\n\n") for response in answers)
        assert first == second > 0
        assert answers[0].elapsed.total_seconds() >= 0.18
        assert paced.requests()[0]["directive"]["chunk_ms"] == 20


def test_the_aws_event_stream_is_paced_and_parsed_by_boto3(mock: Running) -> None:
    from stuntllm.conftest import boto

    client = boto("bedrock-runtime", mock.url)
    try:
        started = time.monotonic()
        stream = client.converse_stream(
            modelId="anthropic.claude-test-v1:0",
            messages=[{"role": "user", "content": [{"text": marker(ttft_ms=100, chunk_ms=50)}]}],
        )["stream"]
        times = [time.monotonic() - started for _ in stream]
    finally:
        client.close()
    assert times[0] >= 0.09
    assert times[-1] - times[0] >= 0.05 * (len(times) - 1) * 0.6


def test_one_connection_serves_paced_answers_in_turn(mock: Running) -> None:
    with httpx.Client(base_url=mock.url, trust_env=False) as client:
        for _ in range(3):
            response = client.post(PATH, json=body(chunk_ms=1))
            assert response.status_code == 200
            assert "message_stop" in response.text


# --- a client that leaves ---


def test_an_answer_that_is_not_paced_is_not_watched() -> None:
    received: list[str] = []
    messages = iter(
        [{"type": "http.request", "body": json.dumps(body()).encode(), "more_body": False}]
    )

    async def receive() -> Message:
        received.append("receive")
        return next(messages)

    async def send(message: Message) -> None: ...

    scope = {"type": "http", "method": "POST", "path": PATH, "headers": [], "query_string": b""}
    asyncio.run(Stuntllm(default_codecs())(scope, receive, send))
    assert received == ["receive"]


def by_hand(request: dict[str, Any], after: Callable[[], Any]) -> tuple[list[Message], int]:
    """Answer one request of a harness written by hand: its `receive` gives the body, and from
    then on does what `after` does. Gives what was sent and how often `receive` was called."""
    body_message = {"type": "http.request", "body": json.dumps(request).encode()}
    sent: list[Message] = []
    calls = 0

    async def receive() -> Message:
        nonlocal calls
        calls += 1
        return body_message if calls == 1 else await after()

    async def send(message: Message) -> None:
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": PATH, "headers": [], "query_string": b""}
    app = Stuntllm(default_codecs())
    asyncio.run(asyncio.wait_for(app(scope, receive, send), 5))
    assert "client_left" not in app.request_log()[0]
    return sent, calls


def whole_stream(sent: list[Message]) -> bool:
    answered = b"".join(message.get("body", b"") for message in sent)
    return sent[0]["status"] == 200 and b"message_stop" in answered


@pytest.mark.parametrize("directive", [{"fault": "slow", "delay_ms": 100}, {"chunk_ms": 10}])
def test_a_receive_that_repeats_the_body_is_not_a_client_leaving(
    directive: dict[str, Any],
) -> None:
    repeats = 0

    async def again() -> Message:
        nonlocal repeats
        repeats += 1
        if repeats > 1000:  # a watcher that spins would otherwise block the loop for good
            await asyncio.Event().wait()
        return {"type": "http.request", "body": b"", "more_body": False}

    started = time.monotonic()
    sent, calls = by_hand(body(**directive), again)
    assert whole_stream(sent)
    assert calls == 2
    assert time.monotonic() - started >= 0.05


@pytest.mark.parametrize("directive", [{"fault": "slow", "delay_ms": 100}, {"chunk_ms": 10}])
def test_a_receive_that_has_run_out_is_not_a_client_leaving(directive: dict[str, Any]) -> None:
    async def nothing_left() -> Message:
        raise RuntimeError("no more messages")

    started = time.monotonic()
    sent, calls = by_hand(body(**directive), nothing_left)
    assert whole_stream(sent)
    assert calls == 2
    assert time.monotonic() - started >= 0.05


def test_a_wait_that_is_cancelled_stays_cancelled() -> None:
    async def main() -> set[asyncio.Task[Any]]:
        async def send(message: Message) -> None: ...

        async def receive() -> Message:
            await asyncio.Event().wait()
            raise AssertionError

        connection = AsgiConnection(send, receive)

        async def wait() -> None:
            try:
                await connection.sleep(60)
            finally:
                await connection.close()

        waiting = asyncio.create_task(wait())
        await asyncio.sleep(0.01)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        return asyncio.all_tasks() - {asyncio.current_task()}

    assert asyncio.run(main()) == set()


def leave(request: dict[str, Any], *, until: bytes) -> tuple[dict[str, Any], set[str]]:
    """Send one request to a uvicorn server on this loop, read up to `until`, close the
    connection, and give the log entry and the tasks left over."""
    app = Stuntllm([*default_codecs(), EchoCodec()])

    async def main() -> tuple[dict[str, Any], set[str]]:
        config = uvicorn.Config(app, port=0, log_level="warning", lifespan="off")
        listener = config.bind_socket()
        server = uvicorn.Server(config)
        serving = asyncio.create_task(server.serve(sockets=[listener]))
        while not server.started:
            await asyncio.sleep(0.005)
        before = asyncio.all_tasks()
        reader, writer = await asyncio.open_connection("127.0.0.1", listener.getsockname()[1])
        content = json.dumps(request).encode()
        writer.write(
            b"POST /v1/messages HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\n"
            b"content-length: %d\r\n\r\n%s" % (len(content), content)
        )
        if until:
            await asyncio.wait_for(reader.readuntil(until), 5)
        else:
            await asyncio.sleep(0.1)
        writer.close()
        await writer.wait_closed()
        async with asyncio.timeout(5):
            while not app.request_log():
                await asyncio.sleep(0.005)
            while asyncio.all_tasks() - before:
                await asyncio.sleep(0.005)
        left = {task.get_name() for task in asyncio.all_tasks() - before}
        server.should_exit = True
        await serving
        return app.request_log()[0], left

    return asyncio.run(main())


def test_a_client_that_leaves_mid_stream_ends_the_answer() -> None:
    entry, left = leave(body(chunk_ms=60_000), until=b"message_start")
    assert (entry["status"], entry["client_left"], left) == (200, True, set())
    assert entry["duration_ms"] < 5000


@pytest.mark.parametrize(
    "directive",
    [{"ttft_ms": 60_000}, {"fault": "slow", "delay_ms": 60_000}, {"fault": "hang"}],
    ids=["ttft", "slow", "hang"],
)
def test_a_client_that_leaves_during_a_wait_got_no_answer(directive: dict[str, Any]) -> None:
    entry, left = leave(body(**directive), until=b"")
    assert (entry["status"], entry["client_left"], entry["usage"], left) == (0, True, None, set())


def test_an_entry_says_nothing_of_a_client_that_stayed(mock: Running) -> None:
    mock.reset()
    httpx.post(mock.url + PATH, json=body(chunk_ms=1), trust_env=False)
    assert "client_left" not in mock.requests()[0]
