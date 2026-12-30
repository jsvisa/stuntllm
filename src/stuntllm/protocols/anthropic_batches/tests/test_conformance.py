"""Anthropic's official SDK as the client of the Message Batches API."""

import json
from typing import Any

import anthropic
import httpx
import pytest
from anthropic import Anthropic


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


def create(client: Anthropic, *requests: Any, **options: Any) -> Any:
    return client.messages.batches.create(requests=list(requests), **options)


def ended(client: Anthropic, batch_id: str) -> list[Any]:
    """The results of an ended batch, as the SDK reads them: one line a request."""
    return list(client.messages.batches.results(batch_id))


def test_a_batch_ends_and_its_results_are_read_back(anthropic_client: Anthropic) -> None:
    batch = create(
        anthropic_client,
        request("req-1", "Hello!", input=9, output=12),
        request("req-2", fault="429"),
    )
    assert batch.id.startswith("msgbatch_")
    assert batch.type == "message_batch"
    assert batch.processing_status == "in_progress"
    assert batch.request_counts.processing == 2
    assert (batch.ended_at, batch.results_url) == (None, None)
    done = anthropic_client.messages.batches.retrieve(batch.id)
    assert done.processing_status == "ended"
    assert (
        done.request_counts
        == anthropic.types.messages.message_batch_request_counts.MessageBatchRequestCounts(
            processing=0, succeeded=1, errored=1, canceled=0, expired=0
        )
    )
    assert done.ended_at is not None
    assert done.results_url is not None
    succeeded, errored = ended(anthropic_client, batch.id)
    assert (succeeded.custom_id, succeeded.result.type) == ("req-1", "succeeded")
    assert succeeded.result.message.content[0].text == "Hello!"  # type: ignore[union-attr]
    assert succeeded.result.message.usage.input_tokens == 9  # type: ignore[union-attr]
    assert (errored.custom_id, errored.result.type) == ("req-2", "errored")
    # The result's `error` is a whole error response, as the Messages API answers one.
    assert errored.result.error.type == "error"  # type: ignore[union-attr]
    assert errored.result.error.error.type == "rate_limit_error"  # type: ignore[union-attr]
    assert errored.result.error.error.message  # type: ignore[union-attr]


def test_polling_finds_a_pending_batch_in_progress_for_the_polls_asked(server_url: str) -> None:
    client = Anthropic(
        base_url=server_url,
        api_key="stuntllm-test-key",
        max_retries=0,
        default_headers={"x-stuntllm": "job=pending, polls=2"},
    )
    try:
        batch = create(client, request("req-1", "Later!"))
        statuses = []
        for _ in range(10):
            status = client.messages.batches.retrieve(batch.id).processing_status
            statuses.append(status)
            if status == "ended":
                break
        assert statuses == ["in_progress", "in_progress", "ended"]
    finally:
        client.close()


def test_a_batch_can_fail_expire_and_be_cancelled(anthropic_client: Anthropic) -> None:
    failing = create(
        anthropic_client,
        request("req-1"),
        extra_headers={"x-stuntllm": json.dumps({"job": "fail", "job_error": "No capacity."})},
    )
    failed = anthropic_client.messages.batches.retrieve(failing.id)
    assert (failed.processing_status, failed.request_counts.errored) == ("ended", 1)
    (line,) = ended(anthropic_client, failing.id)
    assert (line.result.type, line.result.error.error.message) == ("errored", "No capacity.")  # type: ignore[union-attr]
    expiring = create(anthropic_client, request("req-1"))
    expired = anthropic_client.messages.batches.retrieve(
        expiring.id, extra_headers={"x-stuntllm": "job=expire"}
    )
    assert (expired.processing_status, expired.request_counts.expired) == ("ended", 1)
    assert [item.result.type for item in ended(anthropic_client, expiring.id)] == ["expired"]
    pending = create(
        anthropic_client, request("req-1"), extra_headers={"x-stuntllm": "job=pending, polls=50"}
    )
    cancelling = anthropic_client.messages.batches.cancel(pending.id)
    assert cancelling.processing_status == "canceling"
    assert cancelling.cancel_initiated_at is not None
    cancelled = anthropic_client.messages.batches.retrieve(pending.id)
    assert (cancelled.processing_status, cancelled.request_counts.canceled) == ("ended", 1)


def test_a_batch_is_deleted_once_it_has_ended(anthropic_client: Anthropic) -> None:
    batch = create(anthropic_client, request("req-1"))
    anthropic_client.messages.batches.retrieve(batch.id)
    deleted = anthropic_client.messages.batches.delete(batch.id)
    assert (deleted.id, deleted.type) == (batch.id, "message_batch_deleted")
    with pytest.raises(anthropic.NotFoundError):
        anthropic_client.messages.batches.retrieve(batch.id)


def test_no_results_before_the_end(anthropic_client: Anthropic) -> None:
    batch = create(
        anthropic_client, request("req-1"), extra_headers={"x-stuntllm": "job=pending, polls=50"}
    )
    # The SDK reads the batch first and refuses itself: a batch still running reports no URL.
    with pytest.raises(anthropic.AnthropicError, match="results_url"):
        anthropic_client.messages.batches.results(batch.id)


def test_the_list_is_newest_first(anthropic_client: Anthropic) -> None:
    ids = [create(anthropic_client, request("req-1")).id for _ in range(3)]
    page = anthropic_client.messages.batches.list(limit=2)
    assert [batch.id for batch in page.data] == [ids[2], ids[1]]
    assert page.has_more is True
    rest = anthropic_client.messages.batches.list(limit=2, after_id=ids[1])
    assert [batch.id for batch in rest.data] == [ids[0]]


def test_a_fault_on_a_batch_route(anthropic_client: Anthropic) -> None:
    batch = create(anthropic_client, request("req-1"))
    with pytest.raises(anthropic.RateLimitError) as caught:
        anthropic_client.messages.batches.retrieve(
            batch.id, extra_headers={"x-stuntllm": "fault=429"}
        )
    assert caught.value.status_code == 429
    # The fault did not move the batch.
    assert anthropic_client.messages.batches.retrieve(batch.id).processing_status == "ended"


def test_the_log_keeps_no_usage_for_a_batch(
    anthropic_client: Anthropic, http: httpx.Client
) -> None:
    create(anthropic_client, request("req-1"))
    anthropic_client.messages.batches.list()
    entries = [
        entry
        for entry in http.get("/stuntllm/requests").json()["requests"]
        if entry["protocol"] == "anthropic_batches"
    ]
    assert [(entry["method"], entry["status"], entry["usage"]) for entry in entries] == [
        ("POST", 200, None),
        ("GET", 200, None),
    ]
