"""openai_batch.codec: batches read and written, without a server."""

import json
from typing import Any

import pytest

from stuntllm.core.directives import Directive, parse_defaults, parse_directive
from stuntllm.core.faults import ErrorKind
from stuntllm.core.jobs import FileStore, JobBoard
from stuntllm.core.plan import ResponsePlan, build_plan
from stuntllm.core.response import Response
from stuntllm.protocols.base import IncomingRequest, RefusedError, Route
from stuntllm.protocols.openai_batch.codec import (
    ENDPOINTS,
    BatchRequest,
    OpenAIBatchCodec,
    answer_line,
    read_lines,
)
from stuntllm.tests.helpers import counter

CHAT = "/v1/chat/completions"
NOW = 1_700_000_000


class Clock:
    def __init__(self, now: int = NOW) -> None:
        self.now = now

    def __call__(self) -> float:
        return float(self.now)


def make() -> OpenAIBatchCodec:
    clock = Clock()
    numbers = iter(range(1, 1000))

    def token() -> str:
        return f"{next(numbers):032x}"

    files = FileStore(wall=clock, token=token)
    return OpenAIBatchCodec(files, JobBoard(clock=clock, wall=clock, token=token))


CODEC = make()


def marker(**directive: Any) -> str:
    return "[[stuntllm:" + json.dumps(directive) + "]]"


def line(custom_id: str, url: str = CHAT, **body: Any) -> dict[str, Any]:
    prompt = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]}
    return {"custom_id": custom_id, "method": "POST", "url": url, "body": {**prompt, **body}}


def chat_line(custom_id: str, text: str = "Hello!", **directive: Any) -> dict[str, Any]:
    return line(
        custom_id,
        messages=[
            {"role": "user", "content": f"What do you say? {marker(text=text, **directive)}"}
        ],
    )


def jsonl(*lines: Any) -> bytes:
    return "".join(
        (item if isinstance(item, str) else json.dumps(item)) + "\n" for item in lines
    ).encode()


def incoming(operation: str, body: object = None, **query: str) -> IncomingRequest:
    """A request to the `/v1` route of one operation, as the codec sees it once routed."""
    route: Route = next(
        item
        for item in CODEC.routes()
        if item.operation == operation and item.path.startswith("/v1/")
    )
    params = {"batch_id": query.pop("batch_id")} if "batch_id" in query else {}
    return IncomingRequest(
        route.method,
        route.path,
        operation,
        params,
        tuple(query.items()),
        (),
        b"" if body is None else json.dumps(body).encode(),
    )


def plan_of(
    codec: OpenAIBatchCodec, request: IncomingRequest, directive: dict[str, Any] | None = None
) -> ResponsePlan:
    resolved = Directive() if directive is None else parse_directive(directive)
    return build_plan(resolved, codec.parse(request), token=counter(), now=NOW)


def body_of(response: Response) -> dict[str, Any]:
    return json.loads(response.body)  # type: ignore[no-any-return]


def upload(codec: OpenAIBatchCodec, *lines: Any) -> str:
    """Put a batch input file in the store, as the Files API would have."""
    return codec.files.put(
        jsonl(*lines), filename="batch.jsonl", content_type="application/jsonl", purpose="batch"
    ).id


def create(
    codec: OpenAIBatchCodec, *lines: Any, directive: dict[str, Any] | None = None
) -> dict[str, Any]:
    file_id = upload(codec, *lines)
    request = incoming("create", {"input_file_id": file_id, "endpoint": CHAT})
    return body_of(codec.encode(plan_of(codec, request, directive)))


def retrieve(
    codec: OpenAIBatchCodec, batch: dict[str, Any], directive: dict[str, Any] | None = None
) -> dict[str, Any]:
    request = incoming("retrieve", batch_id=batch["id"])
    return body_of(codec.encode(plan_of(codec, request, directive)))


def written(
    codec: OpenAIBatchCodec, batch: dict[str, Any], key: str = "output_file_id"
) -> list[dict[str, Any]]:
    """The lines of one of a finished batch's files."""
    stored = codec.files.get(batch[key])  # type: ignore[arg-type]
    assert stored is not None, f"no {key} was written"
    return [json.loads(item) for item in stored.data.decode().splitlines()]


# --- routes and parsing ---


def test_routes() -> None:
    routes = CODEC.routes()
    assert [route.operation for route in routes] == ["create", "list", "retrieve", "cancel"] * 2
    assert [route.path for route in routes] == [
        "/v1/batches",
        "/v1/batches",
        "/v1/batches/{batch_id}",
        "/v1/batches/{batch_id}/cancel",
        "/batches",
        "/batches",
        "/batches/{batch_id}",
        "/batches/{batch_id}/cancel",
    ]
    assert CODEC.name == "openai_batch"


def test_the_endpoints_a_line_may_call() -> None:
    assert sorted(ENDPOINTS) == [
        "/chat/completions",
        "/embeddings",
        "/responses",
        "/v1/chat/completions",
        "/v1/embeddings",
        "/v1/responses",
    ]


def test_a_create_needs_an_uploaded_file_and_an_endpoint_the_mock_answers() -> None:
    with pytest.raises(RefusedError, match="JSON object"):
        CODEC.parse(incoming("create"))
    file_id = upload(CODEC, line("a"))
    with pytest.raises(RefusedError, match="endpoint must be one of"):
        CODEC.parse(incoming("create", {"input_file_id": file_id, "endpoint": "/v1/completions"}))
    with pytest.raises(RefusedError, match="No file with id 'file-nope'"):
        CODEC.parse(incoming("create", {"input_file_id": "file-nope", "endpoint": CHAT}))


def test_a_create_is_read_into_what_the_batch_needs() -> None:
    file_id = upload(CODEC, line("a"))
    description = CODEC.parse(
        incoming(
            "create",
            {"input_file_id": file_id, "endpoint": "/responses", "metadata": {"case": "one"}},
        )
    )
    assert isinstance(description, BatchRequest)
    assert description.batch is not None
    batch = description.batch
    assert description.carries_tokens is False
    assert (batch.endpoint, batch.completion_window, batch.metadata) == (
        "/responses",
        "24h",
        {"case": "one"},
    )
    # A directive for the whole batch may sit in the request's metadata.
    assert description.body_markers == ({"case": "one"},)


def test_lines_are_read_as_json_or_marked_unreadable() -> None:
    assert read_lines(jsonl({"a": 1}, "not json", "") + b'{"last": true}') == (
        {"a": 1},
        None,
        {"last": True},
    )
    assert read_lines(b"") == ()


# --- one line ---


def test_a_line_is_answered_as_its_endpoint_answers_a_request() -> None:
    answered, usage, ok = answer_line(chat_line("request-1", "Hello!", input=9, output=12))
    assert ok is True
    assert (usage.input_tokens, usage.output_tokens) == (9, 12)  # type: ignore[union-attr]
    assert answered["custom_id"] == "request-1"
    assert answered["id"].startswith("batch_req_")
    assert answered["error"] is None
    assert answered["response"]["status_code"] == 200
    assert answered["response"]["request_id"].startswith("req_")
    body = answered["response"]["body"]
    assert (body["object"], body["choices"][0]["message"]["content"]) == (
        "chat.completion",
        "Hello!",
    )
    assert body["usage"]["prompt_tokens"] == 9


def test_a_line_gets_the_server_s_defaults_where_its_own_directive_lacks_a_key() -> None:
    """The server sets `defaults` on the codec. Each line is resolved here, with no server call
    in between, so the codec reads them from itself."""
    codec = make()
    codec.defaults = parse_defaults({"input": 100, "text": "pong"})
    batch = create(
        codec,
        line("plain"),
        line("own-input", messages=[{"role": "user", "content": 'hi [[stuntllm:{"input": 7}]]'}]),
        chat_line("own-text", "Hello!"),
    )
    done = retrieve(codec, batch)
    bodies = [item["response"]["body"] for item in written(codec, done)]
    said = [
        (body["choices"][0]["message"]["content"], body["usage"]["prompt_tokens"])
        for body in bodies
    ]
    assert said == [("pong", 100), ("pong", 7), ("Hello!", 100)]


def test_lines_to_the_other_apis_are_answered_their_own_way() -> None:
    responses = line("r", "/v1/responses", input=f"hi {marker(text='Hi there', input=7, output=2)}")
    answered, usage, ok = answer_line(responses)
    assert ok is True
    assert answered["response"]["body"]["object"] == "response"
    assert answered["response"]["body"]["output"][0]["content"][0]["text"] == "Hi there"
    assert (usage.input_tokens, usage.output_tokens) == (7, 2)  # type: ignore[union-attr]
    embeddings = line("e", "/embeddings", input=f"a cat {marker(input=5)}")
    answered, usage, ok = answer_line(embeddings)
    assert ok is True
    assert answered["response"]["body"]["object"] == "list"
    assert len(answered["response"]["body"]["data"][0]["embedding"]) == 1536
    assert (usage.input_tokens, usage.output_tokens) == (5, 5)  # type: ignore[union-attr]


def test_a_filtered_answer_is_a_success_with_its_own_stop_reason() -> None:
    answered, _, ok = answer_line(chat_line("c", "No", fault="content_filter"))
    assert ok is True
    assert answered["response"]["body"]["choices"][0]["finish_reason"] == "content_filter"
    responses = line("r", "/v1/responses", input=f"hi {marker(text='No', fault='content_filter')}")
    answered, _, ok = answer_line(responses)
    assert (ok, answered["response"]["body"]["status"]) == (True, "incomplete")


def test_an_error_in_a_line_makes_an_error_line() -> None:
    answered, usage, ok = answer_line(chat_line("limited", fault="429"))
    assert (ok, usage) == (False, None)
    assert answered["response"]["status_code"] == 429
    assert answered["response"]["body"]["error"]["code"] == "rate_limit_exceeded"
    # A test may name Anthropic's 529; OpenAI's formats answer an overload with 503.
    answered, _, ok = answer_line(chat_line("overloaded", fault="529"))
    assert (ok, answered["response"]["status_code"]) == (False, 503)
    answered, _, ok = answer_line(chat_line("teapot", fault="teapot"))
    assert (ok, answered["response"]["status_code"]) == (False, 400)
    assert "fault" in answered["response"]["body"]["error"]["message"]
    responses = line("r", "/v1/responses", input=f"hi {marker(fault='500')}")
    answered, _, ok = answer_line(responses)
    assert (ok, answered["response"]["body"]["error"]) == (
        False,
        {
            "code": "server_error",
            "message": "The server had an error while processing your request.",
            "param": None,
            "type": "server_error",
        },
    )


def test_a_line_that_is_no_request_is_an_error_line_too() -> None:
    answered, usage, ok = answer_line(None)
    assert (ok, usage) == (False, None)
    assert answered == {
        "id": answered["id"],
        "custom_id": None,
        "response": None,
        "error": {
            "code": "invalid_json",
            "message": "The line is not a JSON object.",
            "param": None,
            "line": None,
        },
    }
    answered, _, ok = answer_line(line("x", "/v1/images/generations"))
    assert (ok, answered["response"]["status_code"]) == (False, 404)


def test_connection_faults_in_a_line_do_nothing() -> None:
    """A batch has no connection to cut: only an error kind makes a line fail."""
    for fault in ("slow", "cut", "hang", "reset"):
        answered, _, ok = answer_line(chat_line(fault, "fine", fault=fault))
        assert (ok, answered["response"]["status_code"]) == (True, 200), fault


# --- a batch ---


def test_a_batch_completes_on_the_first_request_that_asks_for_it() -> None:
    codec = make()
    batch = create(codec, chat_line("request-1", "Hello!", input=9, output=12))
    assert batch["status"] == "validating"
    assert (batch["in_progress_at"], batch["output_file_id"], batch["errors"]) == (None, None, None)
    assert batch["request_counts"] == {"total": 1, "completed": 0, "failed": 0}
    assert batch["expires_at"] == NOW + 30 * 24 * 60 * 60
    done = retrieve(codec, batch)
    assert (done["id"], done["status"], done["in_progress_at"], done["completed_at"]) == (
        batch["id"],
        "completed",
        NOW,
        NOW,
    )
    assert done["error_file_id"] is None
    assert done["request_counts"] == {"total": 1, "completed": 1, "failed": 0}
    assert done["usage"] == {
        "input_tokens": 9,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": 12,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 21,
    }
    assert [
        item["response"]["body"]["choices"][0]["message"]["content"]
        for item in written(codec, done)
    ] == ["Hello!"]
    stored = codec.files.get(done["output_file_id"])  # type: ignore[arg-type]
    assert stored is not None
    assert (stored.filename, stored.content_type, stored.purpose) == (
        f"batch_{batch['id'].removeprefix('batch_')}_output.jsonl",
        "application/jsonl",
        "batch_output",
    )


def test_the_lines_are_answered_once_and_kept_after_the_input_is_gone() -> None:
    codec = make()
    batch = create(codec, chat_line("a", "first"), chat_line("b", "second"))
    codec.files.drop(batch["input_file_id"])  # type: ignore[arg-type]
    first = retrieve(codec, batch)
    assert retrieve(codec, batch) == first
    texts = [
        item["response"]["body"]["choices"][0]["message"]["content"]
        for item in written(codec, first)
    ]
    assert texts == ["first", "second"]


def test_pending_keeps_a_batch_in_progress_for_that_many_polls() -> None:
    codec = make()
    batch = create(codec, chat_line("a"), directive={"job": "pending", "polls": 2})
    assert [retrieve(codec, batch)["status"] for _ in range(4)] == [
        "in_progress",
        "in_progress",
        "completed",
        "completed",
    ]
    assert retrieve(codec, batch, {"job": "pending", "polls": 5})["status"] == "completed"


def test_a_directive_on_a_poll_decides_what_the_poll_finds() -> None:
    codec = make()
    batch = create(codec, chat_line("a"), directive={"job": "pending", "polls": 50})
    assert retrieve(codec, batch, {"job": "complete"})["status"] == "completed"
    batch = create(codec, chat_line("a"), directive={"job": "pending", "polls": 50})
    # `pending` alone on a poll holds the batch from there on, until a request says how it ends.
    assert retrieve(codec, batch, {"job": "pending"})["status"] == "in_progress"
    assert retrieve(codec, batch)["status"] == "in_progress"
    assert retrieve(codec, batch, {"job": "complete"})["status"] == "completed"


def test_a_failed_batch_says_why() -> None:
    codec = make()
    batch = create(
        codec,
        chat_line("a"),
        directive={"job": "fail", "job_error": "The input file could not be read."},
    )
    failed = retrieve(codec, batch)
    assert (failed["status"], failed["failed_at"], failed["output_file_id"]) == (
        "failed",
        NOW,
        None,
    )
    assert failed["errors"] == {
        "object": "list",
        "data": [
            {
                "code": "invalid_request",
                "line": None,
                "message": "The input file could not be read.",
                "param": None,
            }
        ],
    }
    assert failed["request_counts"] == {"total": 1, "completed": 0, "failed": 1}
    plain = create(codec, chat_line("a"), directive={"job": "fail"})
    message = retrieve(codec, plain)["errors"]["data"][0]["message"]
    assert message == "The batch failed while it was being processed."


def test_an_expired_batch() -> None:
    codec = make()
    batch = create(codec, chat_line("a"), directive={"job": "pending", "polls": 50})
    expired = retrieve(codec, batch, {"job": "expire"})
    assert (expired["status"], expired["expired_at"], expired["output_file_id"]) == (
        "expired",
        NOW,
        None,
    )
    assert expired["request_counts"] == {"total": 1, "completed": 0, "failed": 1}


def test_cancel_is_seen_cancelling_then_cancelled() -> None:
    codec = make()
    batch = create(codec, chat_line("a"), directive={"job": "pending", "polls": 50})
    cancelling = body_of(codec.encode(plan_of(codec, incoming("cancel", batch_id=batch["id"]))))
    assert (cancelling["status"], cancelling["cancelling_at"], cancelling["cancelled_at"]) == (
        "cancelling",
        NOW,
        None,
    )
    cancelled = retrieve(codec, batch, {"job": "complete"})
    assert (cancelled["status"], cancelled["cancelled_at"]) == ("cancelled", NOW)
    assert cancelled["request_counts"] == {"total": 1, "completed": 0, "failed": 1}
    assert cancelled["output_file_id"] is None


def test_lines_that_fail_go_to_the_error_file() -> None:
    codec = make()
    batch = create(
        codec,
        chat_line("ok", "fine"),
        chat_line("limited", fault="429"),
        "not json",
        line("img", "/v1/images/generations"),
    )
    done = retrieve(codec, batch)
    assert done["request_counts"] == {"total": 4, "completed": 1, "failed": 3}
    assert [item["custom_id"] for item in written(codec, done)] == ["ok"]
    errors = written(codec, done, "error_file_id")
    assert [
        (item["custom_id"], item["response"] and item["response"]["status_code"]) for item in errors
    ] == [
        ("limited", 429),
        (None, None),
        ("img", 404),
    ]
    assert errors[1]["error"]["code"] == "invalid_json"
    assert done["usage"]["total_tokens"] == 15


def test_a_batch_of_failures_has_no_output_file() -> None:
    codec = make()
    batch = create(codec, chat_line("limited", fault="500"))
    done = retrieve(codec, batch)
    assert (done["output_file_id"], done["request_counts"]["failed"]) == (None, 1)
    assert done["error_file_id"] is not None


def test_the_list_is_newest_first_and_pages_by_id() -> None:
    codec = make()
    ids = [create(codec, chat_line("a"))["id"] for _ in range(3)]
    page = body_of(codec.encode(plan_of(codec, incoming("list"))))
    assert [item["id"] for item in page["data"]] == ids[::-1]
    assert (page["object"], page["has_more"], page["first_id"], page["last_id"]) == (
        "list",
        False,
        ids[-1],
        ids[0],
    )
    page = body_of(codec.encode(plan_of(codec, incoming("list", limit="2"))))
    assert ([item["id"] for item in page["data"]], page["has_more"]) == (ids[::-1][:2], True)
    page = body_of(codec.encode(plan_of(codec, incoming("list", limit="2", after=ids[1]))))
    assert [item["id"] for item in page["data"]] == ids[:1]


def test_a_batch_the_mock_never_made_is_not_found() -> None:
    missing = CODEC.encode(plan_of(CODEC, incoming("retrieve", batch_id="batch-nope")))
    assert missing.status == 404
    assert body_of(missing)["error"]["type"] == "invalid_request_error"
    assert "batch-nope" in body_of(missing)["error"]["message"]
    cancelled = CODEC.encode(plan_of(CODEC, incoming("cancel", batch_id="batch-nope")))
    assert cancelled.status == 404


def test_reset_forgets_every_batch() -> None:
    codec = make()
    create(codec, chat_line("a"))
    assert len(codec.jobs) == 1
    codec.reset()
    assert len(codec.jobs) == 0


def test_errors_are_in_openais_format() -> None:
    response = CODEC.error(ErrorKind.RATE_LIMIT, retry_after=7)
    assert (response.status, dict(response.headers)["retry-after"]) == (429, "7")
    assert body_of(response)["error"]["code"] == "rate_limit_exceeded"


def test_a_responses_line_does_not_say_its_answer_is_stored() -> None:
    body = {"model": "gpt-test", "input": "hi", "store": True}
    answered, _, ok = answer_line(line("request-1", "/v1/responses", **body))

    assert ok is True
    assert answered["response"]["body"]["store"] is False
