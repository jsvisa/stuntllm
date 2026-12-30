"""anthropic_batches.codec: Message Batches read and written, without a server."""

import asyncio
import json
from typing import Any

import pytest

from stuntllm.core.directives import Directive, parse_defaults, parse_directive
from stuntllm.core.faults import ErrorKind
from stuntllm.core.jobs import JobBoard
from stuntllm.core.plan import ResponsePlan, build_plan
from stuntllm.core.response import Response
from stuntllm.protocols.anthropic_batches.codec import (
    AnthropicBatchesCodec,
    BatchRequest,
    answer_request,
)
from stuntllm.protocols.base import IncomingRequest, RefusedError, Route
from stuntllm.tests.helpers import collect, counter

NOW = 1_700_000_000
CREATED_AT = "2023-11-14T22:13:20.000Z"
EXPIRES_AT = "2023-11-15T22:13:20.000Z"


class Clock:
    def __init__(self, now: int = NOW) -> None:
        self.now = now

    def __call__(self) -> float:
        return float(self.now)


def make() -> tuple[AnthropicBatchesCodec, Clock]:
    clock = Clock()
    numbers = iter(range(1, 1000))

    def token() -> str:
        return f"{next(numbers):032x}"

    return AnthropicBatchesCodec(JobBoard(clock=clock, wall=clock, token=token)), clock


CODEC, _ = make()


def marker(**directive: Any) -> str:
    return "[[stuntllm:" + json.dumps(directive) + "]]"


def request(custom_id: str, text: str = "Hello!", **directive: Any) -> dict[str, Any]:
    return {
        "custom_id": custom_id,
        "params": {
            "model": "claude-sonnet-4-5",
            "max_tokens": 1024,
            "messages": [
                {"role": "user", "content": f"What do you say? {marker(text=text, **directive)}"}
            ],
        },
    }


def incoming(
    operation: str, body: object = None, *, batch_id: str = "", **query: str
) -> IncomingRequest:
    """A request to one operation, as the codec sees it once routed: `batch_id` is in the
    path, anything else in the query."""
    route: Route = next(item for item in CODEC.routes() if item.operation == operation)
    params = {"batch_id": batch_id} if batch_id else {}
    raw = b"" if body is None else json.dumps(body).encode()
    return IncomingRequest(
        route.method, route.path, operation, params, tuple(query.items()), (), raw
    )


def plan_of(
    codec: AnthropicBatchesCodec, request: IncomingRequest, directive: Any = None
) -> ResponsePlan:
    resolved = Directive() if directive is None else parse_directive(directive)
    return build_plan(resolved, codec.parse(request), token=counter(), now=NOW)


def answer(
    codec: AnthropicBatchesCodec, request: IncomingRequest, directive: Any = None
) -> Response:
    return codec.encode(plan_of(codec, request, directive))


def body_of(response: Response) -> dict[str, Any]:
    return json.loads(response.body)  # type: ignore[no-any-return]


def create(codec: AnthropicBatchesCodec, *requests: Any, directive: Any = None) -> dict[str, Any]:
    return body_of(answer(codec, incoming("create", {"requests": requests}), directive))


def retrieve(
    codec: AnthropicBatchesCodec, batch: dict[str, Any], directive: Any = None
) -> dict[str, Any]:
    return body_of(answer(codec, incoming("retrieve", batch_id=batch["id"]), directive))


def results_of(
    codec: AnthropicBatchesCodec, batch: dict[str, Any], directive: Any = None
) -> list[dict[str, Any]]:
    """The results as a client reads them once the batch has ended: a JSONL stream."""
    request = incoming("results", batch_id=batch["id"])
    plan = plan_of(codec, request, directive)
    assert isinstance(plan.request, BatchRequest)
    assert plan.request.stream, "the results of a batch are streamed once it has ended"
    frames = asyncio.run(collect(codec.stream(plan)))
    return [json.loads(frame) for frame in frames]


# --- routes and parsing ---


def test_routes() -> None:
    assert [(route.method, route.path) for route in CODEC.routes()] == [
        ("POST", "/v1/messages/batches"),
        ("GET", "/v1/messages/batches"),
        ("GET", "/v1/messages/batches/{batch_id}"),
        ("GET", "/v1/messages/batches/{batch_id}/results"),
        ("POST", "/v1/messages/batches/{batch_id}/cancel"),
        ("DELETE", "/v1/messages/batches/{batch_id}"),
    ]
    assert CODEC.name == "anthropic_batches"


def test_a_create_is_read_into_its_requests() -> None:
    described = CODEC.parse(
        incoming("create", {"requests": [request("a"), {"custom_id": "b"}, "nope"]})
    )
    assert isinstance(described, BatchRequest)
    assert described.carries_tokens is False
    assert described.requests is not None
    assert [custom_id for custom_id, _ in described.requests.requests] == ["a", "b", None]
    assert [params is None for _, params in described.requests.requests] == [False, True, True]


def test_a_create_needs_a_list_of_requests() -> None:
    for body in (None, {"requests": "a"}, {}, [request("a")]):
        with pytest.raises(RefusedError, match="list of `requests`"):
            CODEC.parse(incoming("create", body))


# --- one request ---


def test_a_request_is_answered_as_the_messages_api_answers_it() -> None:
    line = answer_request("req-1", request("req-1", "Hello!", input=9, output=12)["params"])
    assert line["custom_id"] == "req-1"
    assert line["result"]["type"] == "succeeded"
    message = line["result"]["message"]
    assert (message["type"], message["role"], message["stop_reason"]) == (
        "message",
        "assistant",
        "end_turn",
    )
    assert message["content"] == [{"type": "text", "text": "Hello!"}]
    assert (message["usage"]["input_tokens"], message["usage"]["output_tokens"]) == (9, 12)
    assert message["id"].startswith("msg_")


def test_a_request_of_a_batch_gets_the_server_s_defaults_where_its_own_lacks_a_key() -> None:
    """The server sets `defaults` on the codec. Each request is resolved here, with no server
    call in between, so the codec reads them from itself."""
    codec, _ = make()
    codec.defaults = parse_defaults({"input": 100, "text": "pong"})
    plain = {
        "custom_id": "plain",
        "params": {
            "model": "claude-sonnet-4-5",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "What do you say?"}],
        },
    }
    own_input = {
        "custom_id": "own-input",
        "params": {
            **plain["params"],
            "messages": [{"role": "user", "content": f"What do you say? {marker(input=7)}"}],
        },
    }
    batch = create(codec, plain, own_input, request("own-text", "Hello!"))
    retrieve(codec, batch)
    messages = [result["result"]["message"] for result in results_of(codec, batch)]
    said = [
        (message["content"][0]["text"], message["usage"]["input_tokens"]) for message in messages
    ]
    assert said == [("pong", 100), ("pong", 7), ("Hello!", 100)]


def test_a_request_that_asks_for_an_error_is_errored() -> None:
    line = answer_request("req-1", request("req-1", fault="429")["params"])
    message = line["result"]["error"]["error"]["message"]
    assert line["result"] == {
        "type": "errored",
        "error": {"type": "error", "error": {"type": "rate_limit_error", "message": message}},
    }
    line = answer_request("req-1", request("req-1", fault="529")["params"])
    assert line["result"]["error"]["error"]["type"] == "overloaded_error"
    line = answer_request("req-1", request("req-1", fault="teapot")["params"])
    assert line["result"]["error"]["error"]["type"] == "invalid_request_error"
    assert "fault" in line["result"]["error"]["error"]["message"]
    # A batch line has no subscription to name a limit with: Anthropic's plain rate limit.
    line = answer_request("req-1", request("req-1", fault="usage_limit")["params"])
    assert line["result"]["error"]["error"]["type"] == "rate_limit_error"


# --- a batch ---


def test_a_batch_ends_on_the_first_request_that_asks_for_it() -> None:
    codec, _ = make()
    batch = create(codec, request("req-1", "Hello!"), request("req-2", fault="429"))
    assert batch == {
        "id": f"msgbatch_{batch['id'].removeprefix('msgbatch_')}",
        "type": "message_batch",
        "processing_status": "in_progress",
        "request_counts": {
            "processing": 2,
            "succeeded": 0,
            "errored": 0,
            "canceled": 0,
            "expired": 0,
        },
        "ended_at": None,
        "created_at": CREATED_AT,
        "expires_at": EXPIRES_AT,
        "cancel_initiated_at": None,
        "results_url": None,
    }
    ended = retrieve(codec, batch)
    identifier = batch["id"]
    assert ended["processing_status"] == "ended"
    assert ended["request_counts"] == {
        "processing": 0,
        "succeeded": 1,
        "errored": 1,
        "canceled": 0,
        "expired": 0,
    }
    assert (ended["ended_at"], ended["results_url"]) == (
        CREATED_AT,
        f"/v1/messages/batches/{identifier}/results",
    )
    lines = results_of(codec, batch)
    assert [(line["custom_id"], line["result"]["type"]) for line in lines] == [
        ("req-1", "succeeded"),
        ("req-2", "errored"),
    ]
    assert lines[0]["result"]["message"]["content"][0]["text"] == "Hello!"
    assert lines[1]["result"]["error"]["error"]["type"] == "rate_limit_error"


def test_the_results_are_streamed_as_jsonl() -> None:
    codec, _ = make()
    batch = create(codec, request("req-1"))
    retrieve(codec, batch)
    plan = plan_of(codec, incoming("results", batch_id=batch["id"]))
    frames = asyncio.run(collect(codec.stream(plan)))
    assert [json.loads(frame)["custom_id"] for frame in frames] == ["req-1"]
    assert all(frame.endswith(b"\n") for frame in frames)
    assert dict(codec.stream_headers(plan))["content-type"] == "application/x-ndjson"
    failed = codec.stream_error(plan, ErrorKind.OVERLOADED, 2)
    assert json.loads(failed) == {
        "type": "error",
        "error": {"type": "overloaded_error", "message": "Overloaded"},
    }


def test_a_directive_on_the_results_request_that_ends_the_batch_is_answered_whole() -> None:
    codec, _ = make()
    batch = create(codec, request("req-1"), directive={"job": "pending", "polls": 50})
    assert (
        body_of(answer(codec, incoming("results", batch_id=batch["id"])))["error"]["type"]
        == "not_found_error"
    )
    whole = answer(codec, incoming("results", batch_id=batch["id"]), {"job": "complete"})
    assert whole.status == 200
    assert dict(whole.headers)["content-type"] == "application/x-ndjson"
    lines = [json.loads(item) for item in whole.body.decode().splitlines()]
    assert [line["result"]["type"] for line in lines] == ["succeeded"]


def test_pending_keeps_a_batch_in_progress_for_that_many_polls() -> None:
    codec, _ = make()
    batch = create(codec, request("req-1"), directive={"job": "pending", "polls": 2})
    assert [retrieve(codec, batch)["processing_status"] for _ in range(4)] == [
        "in_progress",
        "in_progress",
        "ended",
        "ended",
    ]
    batch = create(codec, request("req-1"), directive={"job": "pending", "polls": 50})
    assert retrieve(codec, batch, {"job": "complete"})["processing_status"] == "ended"


def test_a_failed_batch() -> None:
    codec, _ = make()
    batch = create(codec, request("req-1"), directive={"job": "fail", "job_error": "No capacity."})
    failed = retrieve(codec, batch)
    assert failed["processing_status"] == "ended"
    assert failed["request_counts"]["errored"] == 1
    assert failed["request_counts"]["succeeded"] == 0
    assert results_of(codec, batch) == [
        {
            "custom_id": "req-1",
            "result": {
                "type": "errored",
                "error": {
                    "type": "error",
                    "error": {"type": "api_error", "message": "No capacity."},
                },
            },
        }
    ]


def test_an_expired_batch() -> None:
    codec, clock = make()
    batch = create(codec, request("req-1"), directive={"job": "pending", "polls": 50})
    clock.now += 24 * 60 * 60
    expired = retrieve(codec, batch)
    assert expired["request_counts"]["expired"] == 1
    assert expired["ended_at"] == "2023-11-15T22:13:20.000Z"
    assert results_of(codec, batch) == [{"custom_id": "req-1", "result": {"type": "expired"}}]


def test_a_batch_can_be_made_to_expire_by_a_directive() -> None:
    codec, _ = make()
    batch = create(codec, request("req-1"))
    expired = retrieve(codec, batch, {"job": "expire"})
    assert (expired["processing_status"], expired["request_counts"]["expired"]) == ("ended", 1)
    assert results_of(codec, batch) == [{"custom_id": "req-1", "result": {"type": "expired"}}]


def test_cancel_is_seen_canceling_then_ended() -> None:
    codec, _ = make()
    batch = create(codec, request("req-1"), directive={"job": "pending", "polls": 50})
    cancelling = body_of(answer(codec, incoming("cancel", batch_id=batch["id"])))
    assert cancelling["processing_status"] == "canceling"
    assert (cancelling["cancel_initiated_at"], cancelling["ended_at"]) == (CREATED_AT, None)
    assert cancelling["request_counts"]["processing"] == 1
    ended = retrieve(codec, batch)
    assert (ended["processing_status"], ended["request_counts"]["canceled"]) == ("ended", 1)
    assert ended["cancel_initiated_at"] == CREATED_AT
    assert results_of(codec, batch) == [{"custom_id": "req-1", "result": {"type": "canceled"}}]


def test_no_results_before_the_end() -> None:
    codec, _ = make()
    batch = create(codec, request("req-1"), directive={"job": "pending", "polls": 50})
    missing = answer(codec, incoming("results", batch_id=batch["id"]))
    assert missing.status == 404
    assert body_of(missing)["error"]["type"] == "not_found_error"


def test_a_batch_is_deleted_only_once_it_has_ended() -> None:
    codec, _ = make()
    batch = create(codec, request("req-1"), directive={"job": "pending", "polls": 50})
    running = answer(codec, incoming("delete", batch_id=batch["id"]))
    assert running.status == 400
    assert body_of(running)["error"]["type"] == "invalid_request_error"
    # A pending batch is still running; one that ended can be deleted.
    assert retrieve(codec, batch)["processing_status"] == "in_progress"
    assert retrieve(codec, batch, {"job": "complete"})["processing_status"] == "ended"
    deleted = body_of(answer(codec, incoming("delete", batch_id=batch["id"])))
    assert deleted == {"id": batch["id"], "type": "message_batch_deleted"}
    assert answer(codec, incoming("retrieve", batch_id=batch["id"])).status == 404


def test_the_list_is_newest_first_and_pages_by_id() -> None:
    codec, _ = make()
    ids = [create(codec, request("req-1"))["id"] for _ in range(3)]
    page = body_of(answer(codec, incoming("list")))
    assert [item["id"] for item in page["data"]] == ids[::-1]
    assert (page["has_more"], page["first_id"], page["last_id"]) == (False, ids[-1], ids[0])
    page = body_of(answer(codec, incoming("list", limit="2", after_id=ids[2])))
    assert ([item["id"] for item in page["data"]], page["has_more"]) == ([ids[1], ids[0]], False)
    page = body_of(answer(codec, incoming("list", limit="2", before_id=ids[0])))
    assert [item["id"] for item in page["data"]] == [ids[2], ids[1]]


def test_a_batch_the_mock_never_made_is_not_found() -> None:
    for operation in ("retrieve", "cancel", "results", "delete"):
        request = incoming(operation, batch_id="msgbatch-nope")
        missing = answer(CODEC, request)
        assert missing.status == 404, operation
        assert body_of(missing)["error"]["type"] == "not_found_error"


def test_reset_forgets_every_batch() -> None:
    codec, _ = make()
    create(codec, request("req-1"))
    assert len(codec.jobs) == 1
    codec.reset()
    assert len(codec.jobs) == 0


def test_errors_are_in_anthropics_format() -> None:
    limited = CODEC.error(ErrorKind.RATE_LIMIT, retry_after=7)
    assert (limited.status, dict(limited.headers)["retry-after"]) == (429, "7")
    assert body_of(limited)["error"]["type"] == "rate_limit_error"
    assert CODEC.error(ErrorKind.OVERLOADED).status == 529
