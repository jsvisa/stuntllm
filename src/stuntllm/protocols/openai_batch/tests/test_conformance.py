"""OpenAI's official SDK as the client of the Batch API: an answer is right only if it parses."""

import io
import json
from typing import Any

import httpx
import openai
import pytest
from openai import OpenAI

CHAT = "/v1/chat/completions"
ENDED = ("completed", "failed", "expired", "cancelled")


def marker(**directive: Any) -> str:
    return "[[stuntllm:" + json.dumps(directive) + "]]"


def line(custom_id: str, url: str = CHAT, **body: Any) -> dict[str, Any]:
    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": url,
        "body": {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}], **body},
    }


def chat_line(custom_id: str, text: str = "Hello!", **directive: Any) -> dict[str, Any]:
    return line(
        custom_id,
        messages=[
            {"role": "user", "content": f"What do you say? {marker(text=text, **directive)}"}
        ],
    )


def content_of(*lines: Any) -> bytes:
    return "".join(json.dumps(item) + "\n" for item in lines).encode()


def upload(client: OpenAI, *lines: Any) -> Any:
    return client.files.create(
        file=("batch.jsonl", io.BytesIO(content_of(*lines)), "application/jsonl"), purpose="batch"
    )


def create(client: OpenAI, *lines: Any, **options: Any) -> Any:
    file = upload(client, *lines)
    return client.batches.create(
        input_file_id=file.id, endpoint=CHAT, completion_window="24h", **options
    )


def read(client: OpenAI, file_id: str) -> list[dict[str, Any]]:
    return [json.loads(item) for item in client.files.content(file_id).text.splitlines() if item]


def poll(client: OpenAI, batch_id: str) -> list[str]:
    statuses = []
    for _ in range(10):
        status = client.batches.retrieve(batch_id).status
        statuses.append(status)
        if status in ENDED:
            return statuses
    raise AssertionError(f"the batch never ended: {statuses}")


def logged(http: httpx.Client) -> list[dict[str, Any]]:
    return http.get("/stuntllm/requests").json()["requests"]


def test_a_batch_completes_and_its_output_is_read_back(openai_client: OpenAI) -> None:
    batch = create(
        openai_client,
        chat_line("request-1", "Hello!", input=9, output=12),
        metadata={"case": "one"},
    )
    assert batch.id.startswith("batch_")
    assert (batch.object, batch.status, batch.endpoint) == ("batch", "validating", CHAT)
    assert (batch.completion_window, batch.metadata, batch.output_file_id) == (
        "24h",
        {"case": "one"},
        None,
    )
    assert (batch.request_counts.total, batch.request_counts.completed) == (1, 0)
    done = openai_client.batches.retrieve(batch.id)
    assert (done.status, done.usage.input_tokens, done.usage.output_tokens) == ("completed", 9, 12)
    assert done.usage.total_tokens == 21
    assert (done.request_counts.completed, done.request_counts.failed) == (1, 0)
    assert (done.error_file_id, done.errors) == (None, None)
    (written,) = read(openai_client, done.output_file_id)
    assert (written["custom_id"], written["error"]) == ("request-1", None)
    completion = openai.types.chat.ChatCompletion.model_validate(written["response"]["body"])
    assert completion.choices[0].message.content == "Hello!"


def test_polling_finds_a_pending_batch_in_progress_for_the_polls_asked(
    server_url: str,
) -> None:
    client = OpenAI(
        base_url=f"{server_url}/v1",
        api_key="stuntllm-test-key",
        max_retries=0,
        default_headers={"x-stuntllm": "job=pending, polls=3"},
    )
    try:
        batch = create(client, chat_line("request-1", "Later!"))
        assert poll(client, batch.id) == ["in_progress"] * 3 + ["completed"]
    finally:
        client.close()


def test_a_pending_with_no_polls_and_no_time_holds_a_batch_until_a_request_ends_it(
    openai_client: OpenAI,
) -> None:
    """`job=pending` alone: the batch is `validating` right after its create, and `in_progress`
    on every request that asks for it, with the same directive and with none, until a request
    gives it another course. A held batch can be cancelled like any other."""
    held = {"x-stuntllm": "job=pending"}
    batch = create(openai_client, chat_line("request-1", "Held!"), extra_headers=held)
    assert batch.status == "validating"
    ask = openai_client.batches.retrieve
    assert [ask(batch.id).status for _ in range(5)] == ["in_progress"] * 5
    assert [ask(batch.id, extra_headers=held).status for _ in range(3)] == ["in_progress"] * 3
    done = ask(batch.id, extra_headers={"x-stuntllm": "job=complete"})
    assert (done.status, done.request_counts.completed) == ("completed", 1)
    (written,) = read(openai_client, done.output_file_id)
    completion = openai.types.chat.ChatCompletion.model_validate(written["response"]["body"])
    assert completion.choices[0].message.content == "Held!"
    other = create(openai_client, chat_line("request-2"), extra_headers=held)
    assert ask(other.id).status == "in_progress"
    assert openai_client.batches.cancel(other.id).status == "cancelling"
    assert ask(other.id).status == "cancelled"


def test_a_directive_on_one_request_decides_what_that_request_finds(openai_client: OpenAI) -> None:
    batch = create(
        openai_client,
        chat_line("request-1"),
        extra_headers={"x-stuntllm": "job=pending, polls=50"},
    )
    assert openai_client.batches.retrieve(batch.id).status == "in_progress"
    done = openai_client.batches.retrieve(batch.id, extra_headers={"x-stuntllm": "job=complete"})
    assert done.status == "completed"


def test_a_batch_can_fail_expire_or_be_cancelled(openai_client: OpenAI) -> None:
    failing = create(
        openai_client,
        chat_line("request-1"),
        extra_headers={"x-stuntllm": json.dumps({"job": "fail", "job_error": "No capacity."})},
    )
    failed = openai_client.batches.retrieve(failing.id)
    assert (failed.status, failed.output_file_id) == ("failed", None)
    assert failed.failed_at is not None
    assert failed.errors is not None
    assert failed.errors.data[0].message == "No capacity."
    assert failed.request_counts.failed == 1
    expiring = create(openai_client, chat_line("request-1"))
    expired = openai_client.batches.retrieve(
        expiring.id, extra_headers={"x-stuntllm": "job=expire"}
    )
    assert (expired.status, expired.expired_at) == ("expired", expired.expired_at)
    pending = create(
        openai_client, chat_line("request-1"), extra_headers={"x-stuntllm": "job=pending, polls=50"}
    )
    cancelling = openai_client.batches.cancel(pending.id)
    assert (cancelling.status, cancelling.cancelled_at) == ("cancelling", None)
    assert cancelling.cancelling_at is not None
    cancelled = openai_client.batches.retrieve(pending.id)
    assert (cancelled.status, cancelled.output_file_id) == ("cancelled", None)
    assert cancelled.cancelled_at is not None
    assert cancelled.request_counts == openai.types.batch.BatchRequestCounts(
        total=1, completed=0, failed=1
    )


def test_the_three_apis_a_batch_can_call(openai_client: OpenAI) -> None:
    batch = create(
        openai_client,
        chat_line("chat", "Hello!"),
        line("responses", "/v1/responses", input=f"hi {marker(text='Hi there', input=7)}"),
        line("embeddings", "/v1/embeddings", input=f"a cat {marker(input=5)}"),
    )
    done = openai_client.batches.retrieve(batch.id)
    chat, responses, embeddings = read(openai_client, done.output_file_id)
    assert chat["response"]["body"]["choices"][0]["message"]["content"] == "Hello!"
    # The SDK's own way of reading an answer, as lenient as its client is: the Responses
    # object leaves out three fields the SDK's model marks required unless the request sent
    # them, which its client accepts.
    parsed = openai._models.construct_type_unchecked(  # type: ignore[attr-defined]
        value=responses["response"]["body"], type_=openai.types.responses.Response
    )
    assert parsed.output[0].content[0].text == "Hi there"
    assert parsed.usage.input_tokens == 7
    vectors = openai.types.CreateEmbeddingResponse.model_validate(embeddings["response"]["body"])
    assert len(vectors.data[0].embedding) == 1536
    assert done.usage.input_tokens == 22


def test_lines_that_fail_go_to_the_error_file(openai_client: OpenAI) -> None:
    batch = create(
        openai_client,
        chat_line("fine", "Fine!"),
        chat_line("limited", fault="429"),
        chat_line("broken", input=-1),
    )
    done = openai_client.batches.retrieve(batch.id)
    assert (
        done.request_counts.total,
        done.request_counts.completed,
        done.request_counts.failed,
    ) == (3, 1, 2)
    assert [item["custom_id"] for item in read(openai_client, done.output_file_id)] == ["fine"]
    limited, broken = read(openai_client, done.error_file_id)
    assert limited["response"]["status_code"] == 429
    assert limited["response"]["body"]["error"]["code"] == "rate_limit_exceeded"
    assert broken["response"]["status_code"] == 400
    assert "input" in broken["response"]["body"]["error"]["message"]


def test_a_create_is_refused_when_the_mock_cannot_answer_it(openai_client: OpenAI) -> None:
    file = upload(openai_client, chat_line("request-1"))
    window = {"completion_window": "24h"}
    with pytest.raises(openai.BadRequestError, match="endpoint must be one of"):
        openai_client.batches.create(input_file_id=file.id, endpoint="/v1/completions", **window)
    with pytest.raises(openai.BadRequestError, match="No file with id"):
        openai_client.batches.create(input_file_id="file-nope", endpoint=CHAT, **window)


def test_a_batch_the_mock_never_made_is_not_found(openai_client: OpenAI) -> None:
    with pytest.raises(openai.NotFoundError):
        openai_client.batches.retrieve("batch-nope")


def test_the_list_is_newest_first(openai_client: OpenAI) -> None:
    ids = [create(openai_client, chat_line("request-1")).id for _ in range(3)]
    page = openai_client.batches.list(limit=2)
    assert [batch.id for batch in page.data] == ids[::-1][:2]
    rest = openai_client.batches.list(limit=2, after=ids[1])
    assert [batch.id for batch in rest.data] == ids[:1]


def test_the_log_keeps_no_usage_for_a_batch(openai_client: OpenAI, http: httpx.Client) -> None:
    create(openai_client, chat_line("request-1"))
    openai_client.batches.list()
    entries = [entry for entry in logged(http) if entry["protocol"] == "openai_batch"]
    assert [
        (entry["method"], entry["path"], entry["status"], entry["usage"]) for entry in entries
    ] == [
        ("POST", "/v1/batches", 200, None),
        ("GET", "/v1/batches", 200, None),
    ]


def test_a_fault_on_a_batch_route(openai_client: OpenAI) -> None:
    batch = create(openai_client, chat_line("request-1"))
    with pytest.raises(openai.RateLimitError) as caught:
        openai_client.batches.retrieve(batch.id, extra_headers={"x-stuntllm": "fault=429"})
    assert caught.value.status_code == 429
    with pytest.raises(openai.APIConnectionError):
        openai_client.batches.retrieve(batch.id, extra_headers={"x-stuntllm": "fault=reset"})
    # The fault did not move the batch: it is still there, still to be completed.
    assert openai_client.batches.retrieve(batch.id).status == "completed"
