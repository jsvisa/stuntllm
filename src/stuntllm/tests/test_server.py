"""server: routing, the label prefix, the control endpoints and the faults, over a socket."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, ClassVar

import httpx
import pytest

from stuntllm.core.directives import Directive
from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan
from stuntllm.core.recorder import Recorder
from stuntllm.core.response import Response
from stuntllm.protocols.base import Codec, IncomingRequest, RefusedError
from stuntllm.protocols.registry import default_codecs
from stuntllm.server import (
    ConnectionDroppedError,
    Stuntllm,
    build_app,
    find_transport,
    path_segments,
)
from stuntllm.testing import Running
from stuntllm.tests.echo import EchoCodec

SECRET_HEADERS = {
    "Authorization": "Bearer sk-live-authorization",
    "x-api-key": "sk-live-api-key",
    "x-amz-security-token": "live-session-token",
    "Cookie": "sid=live-cookie",
}
DEFAULT_USAGE = {
    "input_tokens": 10,
    "output_tokens": 5,
    "cache_read_tokens": 0,
    "cache_write_tokens": 0,
    "reasoning_tokens": 0,
}


def marker(**directive: Any) -> str:
    return "[[stuntllm:" + json.dumps(directive) + "]]"


def echo_body(text: str = "hello", **more: Any) -> dict[str, Any]:
    return {"model": "echo-1", "messages": [{"role": "user", "content": text}], **more}


def logged(client: httpx.Client, **params: str) -> list[dict[str, Any]]:
    return client.get("/stuntllm/requests", params=params).json()["requests"]


def data_lines(client: httpx.Client, body: dict[str, Any]) -> list[str]:
    """Every line a stream sends until the stream ends or the connection drops."""
    lines: list[str] = []
    try:
        with client.stream("POST", "/v1/echo", json=body) as response:
            response.raise_for_status()
            lines.extend(line for line in response.iter_lines() if line)
    except httpx.TransportError:
        pass
    return lines


# --- routing and the label ---


def test_health_lists_the_protocols(client: httpx.Client) -> None:
    body = client.get("/stuntllm/health").json()
    assert body["ok"] is True
    assert body["protocols"] == ["echo"]
    assert body["version"]
    assert body["coverage"] == {
        "protocols": 1,
        "operations": 2,
        "held_to_a_spec": 0,
        "pinned_samples": 0,
    }


def test_a_route_is_served_with_and_without_a_label_prefix(client: httpx.Client) -> None:
    plain = client.post("/v1/echo", json=echo_body())
    labelled = client.post("/dep-a/v1/echo", json=echo_body())
    assert plain.status_code == labelled.status_code == 200
    assert plain.json() == {
        "id": plain.json()["id"],
        "model": "echo-1",
        "text": "ok",
        "stop": "end_turn",
        "usage": DEFAULT_USAGE,
    }
    assert plain.headers["content-type"] == "application/json"
    assert int(plain.headers["content-length"]) == len(plain.content)
    assert plain.headers["x-request-id"] == plain.json()["id"]
    assert [(entry["label"], entry["path"]) for entry in logged(client)] == [
        ("", "/v1/echo"),
        ("dep-a", "/dep-a/v1/echo"),
    ]


def test_the_label_is_the_whole_prefix(client: httpx.Client) -> None:
    path = "/gateways/gw-1/deployments/dep-a/v1/echo"
    assert client.post(path, json=echo_body()).status_code == 200
    entry = logged(client)[0]
    assert entry["label"] == "gateways/gw-1/deployments/dep-a"


def test_the_longest_route_wins_and_a_route_may_be_short(client: httpx.Client) -> None:
    assert client.post("/v1/echo", json=echo_body()).status_code == 200
    assert client.post("/echo", json=echo_body()).status_code == 200
    assert [entry["label"] for entry in logged(client)] == ["", ""]


def test_a_get_route(client: httpx.Client) -> None:
    assert client.get("/v1/ping").status_code == 200
    assert logged(client)[0]["model"] == ""


def test_an_unknown_route_is_a_404_that_says_what_exists(client: httpx.Client) -> None:
    response = client.post("/dep-a/v1/nope", json={})
    assert response.status_code == 404
    error = response.json()["error"]
    assert error["message"] == "No route for POST /dep-a/v1/nope."
    assert error["routes"] == ["GET /v1/ping", "POST /echo", "POST /v1/echo"]
    entry = logged(client)[0]
    assert (entry["protocol"], entry["status"], entry["label"]) == ("", 404, "")


def test_a_route_only_takes_its_method(client: httpx.Client) -> None:
    response = client.get("/v1/echo")
    assert response.status_code == 405
    assert response.headers["allow"] == "POST"
    assert response.json()["error"]["message"] == "/v1/echo takes POST only."
    assert logged(client)[0]["status"] == 405


def test_a_directive_segment_is_not_part_of_the_label(client: httpx.Client) -> None:
    response = client.post("/dep-a/stuntllm=input=42/v1/echo?x=1", json=echo_body())
    assert response.json()["usage"]["input_tokens"] == 42
    entry = logged(client)[0]
    assert (entry["label"], entry["channel"]) == ("dep-a", "url")


def test_route_matching(echo_app: Stuntllm) -> None:
    assert path_segments("/a//b/") == ("a", "b")
    routed = echo_app.route("POST", "/x/y/v1/echo")
    assert routed is not None
    assert (routed.prefix, routed.label) == (("x", "y"), "x/y")
    assert echo_app.route("POST", "/v1/echo/extra") is None
    assert echo_app.route("POST", "/echo") is not None
    assert echo_app.route("POST", "/") is None
    assert echo_app.route("GET", "/v1/echo") is not None
    assert echo_app.route("GET", "/v1/echo").method_allowed is False  # type: ignore[union-attr]


# --- the three channels, end to end ---


def test_a_marker_in_the_body_sets_the_answer(client: httpx.Client) -> None:
    body = echo_body("hello " + marker(input=1000, output=200, tag="case-1"))
    usage = client.post("/v1/echo", json=body).json()["usage"]
    assert (usage["input_tokens"], usage["output_tokens"]) == (1000, 200)
    entry = logged(client, tag="case-1")[0]
    assert (entry["channel"], entry["directive"]["input"], entry["model"]) == (
        "body",
        1000,
        "echo-1",
    )
    assert entry["body"] == body


def test_the_query_and_the_header_channels(client: httpx.Client) -> None:
    by_query = client.post("/v1/echo?stuntllm=input%3D7", json=echo_body())
    by_header = client.post("/v1/echo", json=echo_body(), headers={"x-stuntllm": "input=9"})
    assert by_query.json()["usage"]["input_tokens"] == 7
    assert by_header.json()["usage"]["input_tokens"] == 9
    assert [entry["channel"] for entry in logged(client)] == ["url", "header"]


def test_a_bad_directive_is_a_400_in_the_codecs_own_format(client: httpx.Client) -> None:
    response = client.post("/v1/echo", json=echo_body(marker(input=-1)))
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["kind"] == "invalid_request"
    assert "input" in error["message"]
    assert "body channel" in error["message"]
    assert (logged(client)[0]["status"], logged(client)[0]["usage"]) == (400, None)


# --- errors and faults ---


def test_a_rate_limit_error_carries_the_retry_after_the_test_asked_for(
    client: httpx.Client,
) -> None:
    response = client.post("/v1/echo", json=echo_body(marker(fault="429", retry_after=7)))
    assert response.status_code == 429
    assert response.headers["retry-after"] == "7"
    assert response.json()["error"]["kind"] == "rate_limit"


def test_another_5xx_status_is_kept(client: httpx.Client) -> None:
    response = client.post("/v1/echo", json=echo_body(marker(fault="502")))
    assert response.status_code == 502
    assert response.json()["error"]["kind"] == "server_error"


def test_fail_times_lets_a_retry_succeed(client: httpx.Client) -> None:
    body = echo_body(marker(fault="500", fail_times=2, tag="retry"))
    statuses = [client.post("/v1/echo", json=body).status_code for _ in range(3)]
    assert statuses == [500, 500, 200]
    assert [entry["status"] for entry in logged(client, tag="retry")] == [500, 500, 200]


def test_fail_on_limits_a_fault_to_labels(client: httpx.Client) -> None:
    body = echo_body(marker(fault="500", fail_on=["dep-1"], fail_times=1, tag="scope"))
    assert client.post("/dep-2/v1/echo", json=body).status_code == 200
    assert client.post("/dep-1/v1/echo", json=body).status_code == 500
    assert [entry["label"] for entry in logged(client, tag="scope")] == ["dep-2", "dep-1"]


def test_slow_delays_the_first_byte(client: httpx.Client) -> None:
    started = time.monotonic()
    response = client.post("/v1/echo", json=echo_body(marker(fault="slow", delay_ms=400)))
    assert response.status_code == 200
    assert time.monotonic() - started >= 0.35


def test_reset_drops_the_connection_before_any_answer(client: httpx.Client) -> None:
    with pytest.raises(httpx.TransportError):
        client.post("/v1/echo", json=echo_body(marker(fault="reset")))
    entry = logged(client)[0]
    assert entry["status"] == 0
    assert entry["duration_ms"] >= 0


def test_hang_closes_the_connection_without_an_answer(client: httpx.Client) -> None:
    with pytest.raises(httpx.TransportError):
        client.post("/v1/echo", json=echo_body(marker(fault="hang", delay_ms=300)))
    assert logged(client)[0]["status"] == 0


def test_cut_stops_a_body_mid_way(client: httpx.Client) -> None:
    with pytest.raises(httpx.RemoteProtocolError):
        client.post("/v1/echo", json=echo_body(marker(fault="cut")))
    assert logged(client)[0]["status"] == 200


def test_a_stream_is_answered_event_by_event(client: httpx.Client) -> None:
    body = echo_body(marker(text="abcdefghijkl"), stream=True)
    with client.stream("POST", "/v1/echo", json=body) as response:
        assert response.status_code == 200
        assert response.headers["content-type"] == "text/event-stream; charset=utf-8"
        lines = [line for line in response.iter_lines() if line]
    identifier = json.loads(lines[0][len("data: ") :])["id"]
    assert lines == [
        f'data: {{"type":"start","id":"{identifier}"}}',
        'data: {"type":"delta","text":"abcd"}',
        'data: {"type":"delta","text":"efgh"}',
        'data: {"type":"delta","text":"ijkl"}',
        f'data: {{"type":"stop","usage":{json.dumps(DEFAULT_USAGE, separators=(",", ":"))}}}',
        "data: [DONE]",
    ]
    entry = logged(client)[0]
    assert entry["stream"] is True
    assert entry["usage"]["input_tokens"] == 10


def test_cut_stops_a_stream_after_a_few_events(client: httpx.Client) -> None:
    lines = data_lines(client, echo_body(marker(fault="cut", text="abcdefghijkl"), stream=True))
    assert len(lines) == 3
    assert lines[0].startswith('data: {"type":"start"')
    assert lines[1:] == [
        'data: {"type":"delta","text":"abcd"}',
        'data: {"type":"delta","text":"efgh"}',
    ]


def test_truncate_declares_the_half_of_the_body_it_sends(client: httpx.Client) -> None:
    whole = client.post("/v1/echo", json=echo_body(marker(text="abcdefgh")))
    response = client.post("/v1/echo", json=echo_body(marker(fault="truncate", text="abcdefgh")))
    assert response.status_code == 200
    assert len(response.content) == len(whole.content) // 2
    assert response.headers["content-length"] == str(len(response.content))
    with pytest.raises(json.JSONDecodeError):
        response.json()


def test_truncate_ends_a_stream_early_and_in_order(client: httpx.Client) -> None:
    body = echo_body(marker(fault="truncate", text="abcdefghijkl"), stream=True)
    with client.stream("POST", "/v1/echo", json=body) as response:
        assert response.status_code == 200
        # A cut raises here: this body has its last chunk.
        lines = [line for line in response.iter_lines() if line]
    assert lines[0].startswith('data: {"type":"start"')
    assert lines[1:] == [
        'data: {"type":"delta","text":"abcd"}',
        'data: {"type":"delta","text":"efgh"}',
    ]


def test_midstream_ends_a_stream_with_the_codecs_error_event(client: httpx.Client) -> None:
    lines = data_lines(
        client, echo_body(marker(fault="midstream", text="abcdefghijkl"), stream=True)
    )
    events = [json.loads(line[len("data: ") :]) for line in lines]
    assert [event["type"] for event in events] == ["start", "delta", "delta", "error"]
    assert events[-1]["error"]["kind"] == "overloaded"


# --- the control endpoints ---


def test_the_log_can_be_narrowed_and_limited(client: httpx.Client) -> None:
    client.post("/dep-a/v1/echo", json=echo_body(marker(tag="a")))
    client.post("/dep-b/v1/echo", json=echo_body(marker(tag="b")))
    client.post("/dep-b/v1/echo", json=echo_body(marker(tag="b")))
    assert [entry["id"] for entry in logged(client)] == [1, 2, 3]
    assert [entry["id"] for entry in logged(client, tag="b")] == [2, 3]
    assert [entry["id"] for entry in logged(client, label="dep-a")] == [1]
    assert [entry["id"] for entry in logged(client, limit="1")] == [3]
    assert logged(client, limit="0") == []


def test_the_control_endpoints_are_not_logged(client: httpx.Client) -> None:
    client.get("/stuntllm/requests")
    client.get("/stuntllm/health")
    client.get("/stuntllm/")
    assert logged(client) == []


def test_an_unknown_control_endpoint_is_a_404(client: httpx.Client) -> None:
    assert client.get("/stuntllm/nope").status_code == 404
    assert client.get("/stuntllm/reset").status_code == 404


def test_reset_clears_the_log_and_the_fault_budget(client: httpx.Client) -> None:
    body = echo_body(marker(fault="500", fail_times=1))
    assert client.post("/v1/echo", json=body).status_code == 500
    assert client.post("/v1/echo", json=body).status_code == 200
    assert client.post("/stuntllm/reset").json() == {"ok": True}
    assert logged(client) == []
    assert client.post("/v1/echo", json=body).status_code == 500


def test_credentials_never_reach_the_log(client: httpx.Client) -> None:
    client.post("/v1/echo", json=echo_body(), headers=SECRET_HEADERS)
    text = client.get("/stuntllm/requests").text
    for secret in SECRET_HEADERS.values():
        assert secret not in text
    assert "sk-live" not in text
    assert "live-session" not in text
    headers = logged(client)[0]["headers"]
    for name in SECRET_HEADERS:
        assert headers[name.lower()] == "<redacted>"


# --- other servers, other limits ---


def call_directly(app: Stuntllm, scope: dict[str, Any], body: bytes = b"") -> list[dict[str, Any]]:
    """Call the app the way a server that is not uvicorn would, and return what it sent."""

    async def run() -> list[dict[str, Any]]:
        sent: list[dict[str, Any]] = []

        async def receive() -> dict[str, Any]:
            return {"type": "http.request", "body": body, "more_body": False}

        async def send(message: dict[str, Any]) -> None:
            sent.append(message)

        await app(scope, receive, send)  # type: ignore[arg-type]
        return sent

    return asyncio.run(run())


def test_without_uvicorn_a_connection_fault_is_raised_and_nothing_is_answered(
    echo_app: Stuntllm,
) -> None:
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/echo",
        "query_string": b"",
        "headers": [],
    }
    body = json.dumps(echo_body(marker(fault="reset"))).encode()
    with pytest.raises(ConnectionDroppedError):
        call_directly(echo_app, scope, body)


def test_without_uvicorn_an_ordinary_answer_is_the_same_bytes(echo_app: Stuntllm) -> None:
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/echo",
        "query_string": b"",
        "headers": [],
    }
    sent = call_directly(echo_app, scope, json.dumps(echo_body(marker(input=3))).encode())
    assert [message["type"] for message in sent] == [
        "http.response.start",
        "http.response.body",
        "http.response.body",
    ]
    assert sent[0]["status"] == 200
    assert json.loads(sent[1]["body"])["usage"]["input_tokens"] == 3


def test_a_body_over_the_limit_is_refused() -> None:
    app = build_app([EchoCodec()], max_body_bytes=16, access_log=False)
    running = Running(app)
    try:
        with httpx.Client(base_url=running.url, timeout=10) as client:
            response = client.post("/v1/echo", content=b"x" * 17)
    finally:
        running.stop()
    assert response.status_code == 413
    assert response.headers["connection"] == "close"


def test_a_disabled_log_keeps_nothing() -> None:
    app = build_app([EchoCodec()], recorder=Recorder(enabled=False), access_log=False)
    running = Running(app)
    try:
        with httpx.Client(base_url=running.url, timeout=10) as client:
            client.post("/v1/echo", json=echo_body())
            assert client.get("/stuntllm/requests").json() == {"requests": [], "count": 0}
    finally:
        running.stop()


class BrokenCodec(EchoCodec):
    name: ClassVar[str] = "broken"

    def encode(self, plan: ResponsePlan) -> Response:
        raise RuntimeError("codec bug")


class RenderingCodec(EchoCodec):
    """A codec whose answer is metered in seconds, which it knows only once its state has moved
    with the directive in hand."""

    name: ClassVar[str] = "rendering"

    def __init__(self) -> None:
        self.settled: list[str | None] = []

    def settle(self, request: RequestDescription, directive: Directive) -> RequestDescription:
        self.settled.append(directive.job)
        return request.model_copy(update={"carries_tokens": False, "seconds": 8})


class PickyCodec(EchoCodec):
    name: ClassVar[str] = "picky"

    def parse(self, request: IncomingRequest) -> RequestDescription:
        raise RefusedError(ErrorKind.UNAUTHORIZED, "that is not a credential this provider takes")


def serve(codec: Codec) -> Running:
    return Running(build_app([codec], access_log=False))


def test_a_codec_that_raises_is_a_500_in_its_own_format() -> None:
    running = serve(BrokenCodec())
    try:
        with httpx.Client(base_url=running.url, timeout=10) as client:
            response = client.post("/v1/echo", json=echo_body())
    finally:
        running.stop()
    assert response.status_code == 500
    assert response.json()["error"]["kind"] == "server_error"


def test_a_codec_may_refuse_a_request() -> None:
    running = serve(PickyCodec())
    try:
        with httpx.Client(base_url=running.url, timeout=10) as client:
            response = client.post("/v1/echo", json=echo_body())
            entry = client.get("/stuntllm/requests").json()["requests"][0]
    finally:
        running.stop()
    assert response.status_code == 401
    error = response.json()["error"]
    assert error == {
        "kind": "unauthorized",
        "message": "that is not a credential this provider takes",
    }
    assert (entry["protocol"], entry["status"]) == ("picky", 401)


def test_a_codec_settles_a_request_with_its_directive_and_meters_it_in_seconds() -> None:
    """What the codec says in `settle` is what the plan is built from: an answer it says stands
    for seconds of media is logged in those seconds and in no tokens."""
    codec = RenderingCodec()
    running = serve(codec)
    try:
        with httpx.Client(base_url=running.url, timeout=10) as client:
            answered = client.post("/v1/echo", json=echo_body(marker(job="complete")))
            entry = client.get("/stuntllm/requests").json()["requests"][0]
            refused = client.post("/v1/echo", json=echo_body(marker(fault=429)))
            failed = client.get("/stuntllm/requests").json()["requests"][1]
    finally:
        running.stop()
    usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "reasoning_tokens": 0,
        "seconds": 8,
    }
    assert answered.json()["usage"] == usage
    assert entry["usage"] == usage
    # A request that gets an error instead of an answer does not move the codec's state.
    assert (refused.status_code, failed["usage"], codec.settled) == (429, None, ["complete"])


def test_a_websocket_is_closed(echo_app: Stuntllm) -> None:
    sent = call_directly(echo_app, {"type": "websocket"})
    assert sent == [{"type": "websocket.close", "code": 1008}]


def test_the_lifespan_is_answered(echo_app: Stuntllm) -> None:
    async def run() -> list[dict[str, Any]]:
        sent: list[dict[str, Any]] = []
        messages = iter([{"type": "lifespan.startup"}, {"type": "lifespan.shutdown"}])

        async def receive() -> dict[str, Any]:
            return next(messages)

        async def send(message: dict[str, Any]) -> None:
            sent.append(message)

        await echo_app({"type": "lifespan"}, receive, send)  # type: ignore[arg-type]
        return sent

    assert asyncio.run(run()) == [
        {"type": "lifespan.startup.complete"},
        {"type": "lifespan.shutdown.complete"},
    ]


# --- reaching the connection on uvicorn ---


def test_find_transport_follows_a_bound_method_its_owner_and_a_wrapper() -> None:
    class Cycle:
        def __init__(self, transport: asyncio.Transport) -> None:
            self.transport = transport

        async def send(self, message: dict[str, Any]) -> None: ...

    class FakeTransport(asyncio.Transport):
        pass

    transport = FakeTransport()
    cycle = Cycle(transport)  # type: ignore[arg-type]

    def wrapper(cycle: Cycle) -> Any:
        async def send(message: dict[str, Any]) -> None:
            await cycle.send(message)

        return send

    assert find_transport(cycle.send) is transport  # type: ignore[arg-type]
    assert find_transport(wrapper(cycle)) is transport
    assert find_transport(cycle) is transport  # type: ignore[arg-type]
    assert find_transport(lambda message: None, None) is None


def test_build_app_serves_the_registered_protocols() -> None:
    names = [codec.name for codec in build_app().codecs]
    assert names == [codec.name for codec in default_codecs()]
    assert "anthropic_messages" in names
    assert build_app([EchoCodec()]).codecs[0].name == "echo"


def test_connection_faults_leave_no_error_in_the_servers_log(client: httpx.Client) -> None:
    records: list[logging.LogRecord] = []

    class Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = Collect(level=logging.WARNING)
    names = ("uvicorn.error", "uvicorn.access", "stuntllm")
    for name in names:
        logging.getLogger(name).addHandler(handler)
    try:
        for fault in ("reset", "hang"):
            with pytest.raises(httpx.TransportError):
                client.post("/v1/echo", json=echo_body(marker(fault=fault, delay_ms=50)))
        with pytest.raises(httpx.RemoteProtocolError):
            client.post("/v1/echo", json=echo_body(marker(fault="cut")))
        data_lines(client, echo_body(marker(fault="cut"), stream=True))
        data_lines(client, echo_body(marker(fault="hang", delay_ms=20), stream=True))
    finally:
        for name in names:
            logging.getLogger(name).removeHandler(handler)
    assert [record.getMessage() for record in records] == []
