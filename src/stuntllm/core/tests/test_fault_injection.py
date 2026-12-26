"""core.faults.answer: one plan goes out over a connection, with its fault applied."""

import asyncio
from collections.abc import AsyncIterator, Sequence

from stuntllm.core.directives import Directive, parse_directive
from stuntllm.core.faults import ErrorKind, Failure, FaultKind, answer
from stuntllm.core.plan import RequestDescription, ResponsePlan, build_plan
from stuntllm.core.response import Response

EVENTS = ("a", "b", "c", "d", "e", "f")
BODY = b"0123456789"


class FakeConnection:
    """Records what would have gone on the wire."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    async def start(self, status: int, headers: Sequence[tuple[str, str]]) -> None:
        self.calls.append(("start", status))

    async def write(self, data: bytes) -> None:
        self.calls.append(("write", data))

    async def finish(self) -> None:
        self.calls.append(("finish", None))

    async def drop(self) -> None:
        self.calls.append(("drop", None))

    async def reset(self) -> None:
        self.calls.append(("reset", None))

    @property
    def names(self) -> list[str]:
        return [name for name, _ in self.calls]


class FakeEncoder:
    def __init__(self) -> None:
        self.errors: list[tuple[ErrorKind, str | None, int | None, int | None]] = []
        self.limits: list[ResponsePlan] = []

    def encode(self, plan: ResponsePlan) -> Response:
        return Response(status=201, headers=(("content-type", "application/json"),), body=BODY)

    async def stream(self, plan: ResponsePlan) -> AsyncIterator[bytes]:
        for event in EVENTS:
            yield event.encode()

    def stream_headers(self, plan: ResponsePlan) -> Sequence[tuple[str, str]]:
        return (("content-type", "text/event-stream"),)

    def stream_error(self, plan: ResponsePlan, kind: ErrorKind, after: int) -> bytes:
        assert after == max(2, len(EVENTS) // 2)
        return b"ERROR"

    def error(
        self,
        kind: ErrorKind,
        message: str | None = None,
        status: int | None = None,
        retry_after: int | None = None,
    ) -> Response:
        self.errors.append((kind, message, status, retry_after))
        return Response(status=status or 418, body=kind.value.encode())

    def limit_error(self, plan: ResponsePlan) -> Response:
        """The subscription limit's own answer, as a native codec would make it."""
        self.limits.append(plan)
        return Response(status=429, body=b"LIMIT")


def send(
    fault: str | None = None,
    *,
    stream: bool = False,
    failure: Failure | None = None,
) -> tuple[
    int, list[tuple[str, object]], list[tuple[ErrorKind, str | None, int | None, int | None]]
]:
    """Answer a plan for `fault` over a fake connection: the status and what went out."""
    directive = parse_directive({"fault": fault, "delay_ms": 0}) if fault else Directive()
    description = RequestDescription(protocol="test", stream=stream)
    plan = (
        build_plan(directive, description, failure=failure)
        if failure
        else build_plan(directive, description)
    )
    connection, encoder = FakeConnection(), FakeEncoder()
    status = asyncio.run(answer(plan, encoder, connection))
    return status, connection.calls, encoder.errors


# --- an answer without a fault ---


def test_a_plain_answer_is_started_written_and_finished() -> None:
    status, calls, errors = send()
    assert status == 201
    assert calls == [("start", 201), ("write", BODY), ("finish", None)]
    assert errors == []


def test_a_stream_is_started_with_its_stream_headers_then_written_and_finished() -> None:
    status, calls, _ = send(stream=True)
    assert status == 200
    assert calls == [
        ("start", 200),
        *[("write", event.encode()) for event in EVENTS],
        ("finish", None),
    ]


# --- errors ---


def test_an_error_is_the_encoders_error_response() -> None:
    status, calls, errors = send("429")
    assert status == 429
    assert errors == [(ErrorKind.RATE_LIMIT, None, 429, 1)]
    assert calls == [("start", 429), ("write", b"rate_limit"), ("finish", None)]


def test_an_error_is_sent_whatever_the_request_streaming() -> None:
    assert send("500", stream=True)[2] == [(ErrorKind.SERVER_ERROR, None, 500, None)]


def test_the_servers_own_message_reaches_the_error_body() -> None:
    directive = Directive()
    plan = build_plan(directive, RequestDescription(protocol="test"))
    plan = plan.model_copy(
        update={
            "error": ErrorKind.INVALID_REQUEST,
            "error_message": "the directive could not be read",
        }
    )
    connection, encoder = FakeConnection(), FakeEncoder()
    status = asyncio.run(answer(plan, encoder, connection))
    assert status == 418
    assert encoder.errors == [
        (ErrorKind.INVALID_REQUEST, "the directive could not be read", None, None)
    ]


# --- faults ---


def test_reset_closes_the_connection_before_anything_is_answered() -> None:
    status, calls, _ = send("reset", stream=True)
    assert (status, calls) == (0, [("reset", None)])


def test_hang_closes_the_connection_without_an_answer() -> None:
    status, calls, _ = send("hang")
    assert (status, calls) == (0, [("drop", None)])


def test_slow_waits_before_the_first_byte_then_answers_normally() -> None:
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    directive = parse_directive({"fault": "slow", "delay_ms": 1500})
    plan = build_plan(directive, RequestDescription(protocol="test"))
    connection = FakeConnection()
    status = asyncio.run(answer(plan, FakeEncoder(), connection, sleep=sleep))
    assert waits == [1.5]
    assert status == 201
    assert connection.names == ["start", "write", "finish"]


def test_slow_waits_before_the_first_byte_of_a_stream() -> None:
    assert send("slow", stream=True)[1] == send(stream=True)[1]


def test_cut_stops_a_body_mid_way_and_drops_the_connection() -> None:
    status, calls, _ = send("cut")
    assert status == 201
    assert calls == [("start", 201), ("write", BODY[: len(BODY) // 2]), ("drop", None)]


def test_cut_stops_a_stream_after_a_few_events_with_no_end_event() -> None:
    status, calls, _ = send("cut", stream=True)
    kept = [event.encode() for event in EVENTS[: max(2, len(EVENTS) // 2)]]
    assert status == 200
    assert calls == [("start", 200), *[("write", event) for event in kept], ("drop", None)]


def test_truncate_sends_half_a_body_as_a_whole_response() -> None:
    status, calls, _ = send("truncate")
    assert status == 201
    assert calls == [("start", 201), ("write", BODY[: len(BODY) // 2]), ("finish", None)]


def test_truncate_ends_a_stream_normally_after_the_events_a_cut_delivers() -> None:
    status, calls, _ = send("truncate", stream=True)
    kept = [event.encode() for event in EVENTS[: max(2, len(EVENTS) // 2)]]
    assert status == 200
    assert calls == [("start", 200), *[("write", event) for event in kept], ("finish", None)]


def test_midstream_turns_a_stream_into_the_in_stream_error() -> None:
    status, calls, _ = send("midstream", stream=True)
    kept = [event.encode() for event in EVENTS[: max(2, len(EVENTS) // 2)]]
    assert status == 200
    assert calls == [
        ("start", 200),
        *[("write", event) for event in kept],
        ("write", b"ERROR"),
        ("finish", None),
    ]


def test_midstream_is_a_plain_error_when_the_request_does_not_stream() -> None:
    status, calls, errors = send("midstream")
    assert status == 418
    assert errors == [(ErrorKind.SERVER_ERROR, None, None, None)]
    assert calls[-1] == ("finish", None)


def test_a_content_filter_is_a_complete_answer() -> None:
    status, calls, errors = send("content_filter")
    assert status == 201
    assert calls == [("start", 201), ("write", BODY), ("finish", None)]
    assert errors == []


def test_every_fault_kind_is_covered() -> None:
    for kind in FaultKind:
        assert send(kind.value, stream=True)[0] is not None


def test_retry_after_reaches_only_a_rate_limit_answer() -> None:
    directive = parse_directive({"fault": "429", "retry_after": 7})
    plan = build_plan(directive, RequestDescription(protocol="test"))
    encoder = FakeEncoder()
    asyncio.run(answer(plan, encoder, FakeConnection()))
    assert encoder.errors == [(ErrorKind.RATE_LIMIT, None, 429, 7)]


def test_a_subscription_limit_is_answered_by_limit_error_alone() -> None:
    """The codec names the window that is used up; nothing calls `error` for it."""
    plan = build_plan(
        parse_directive({"fault": "usage_limit"}),
        RequestDescription(protocol="test"),
        answers={ErrorKind.USAGE_LIMIT},
    )
    connection, encoder = FakeConnection(), FakeEncoder()
    status = asyncio.run(answer(plan, encoder, connection))
    assert status == 429
    assert encoder.errors == []
    assert [plan.error for plan in encoder.limits] == [ErrorKind.USAGE_LIMIT]
    assert connection.names == ["start", "write", "finish"]
    written = b"".join(data for name, data in connection.calls if name == "write")
    assert written == b"LIMIT"
