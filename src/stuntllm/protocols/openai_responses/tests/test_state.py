"""The stored Responses API: retrieve, delete and `previous_response_id`, through the SDK."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from typing import Any

import httpx
import openai
import pytest
from openai import OpenAI

from stuntllm.protocols.openai_responses.store import (
    MAX_STORED_BYTES,
    MAX_STORED_RESPONSES,
    ResponseStore,
)
from stuntllm.testing import Running, running

MODEL = "gpt-test"
PROVIDERS = {
    "openai": {
        "prefix": "oa",
        "protocols": ["openai_responses"],
        "models": {MODEL: {}},
    }
}


def ask(**directive: Any) -> str:
    return f"hello [[stuntllm:{json.dumps(directive)}]]"


@pytest.fixture
def mock() -> Iterator[Running]:
    with running(quiet=True) as served:
        yield served


@pytest.fixture
def declared() -> Iterator[Running]:
    with running(quiet=True, providers=PROVIDERS) as served:
        yield served


def client(url: str, key: str = "test-key") -> OpenAI:
    return OpenAI(base_url=f"{url}/v1", api_key=key, max_retries=0)


def made(sdk: OpenAI, stream: bool, **kwargs: Any) -> Any:
    """The finished Response of a request, streamed or not."""
    kwargs = {"model": MODEL, "input": "hello", **kwargs}
    if not stream:
        return sdk.responses.create(**kwargs)
    events = list(sdk.responses.create(stream=True, **kwargs))
    return events[-1].response


def missing(sdk: OpenAI, response_id: str) -> None:
    with pytest.raises(openai.NotFoundError) as refused:
        sdk.responses.retrieve(response_id)
    assert refused.value.body == {
        "message": f"Response with id '{response_id}' not found.",
        "type": "invalid_request_error",
        "param": None,
        "code": None,
    }


@pytest.mark.parametrize("stream", [False, True])
def test_an_answer_is_retrieved_as_it_was_created_and_then_deleted(
    mock: Running, stream: bool
) -> None:
    sdk = client(mock.url)
    call = {"name": "get_weather", "input": {"city": "Paris"}}
    created = made(sdk, stream, input=ask(text="Hi there", tool_calls=[call], thinking="hm"))

    assert sdk.responses.retrieve(created.id).to_dict() == created.to_dict()

    deleted = sdk.responses.with_raw_response.delete(created.id)
    assert deleted.http_response.json() == {
        "id": created.id,
        "object": "response.deleted",
        "deleted": True,
    }
    missing(sdk, created.id)
    with pytest.raises(openai.NotFoundError):
        sdk.responses.delete(created.id)


def test_the_paths_without_v1(mock: Running) -> None:
    created = httpx.post(f"{mock.url}/responses", json={"model": MODEL, "input": "hi"}).json()

    url = f"{mock.url}/responses/{created['id']}"
    assert httpx.get(url).json() == created
    assert httpx.delete(url).json()["deleted"] is True
    assert httpx.get(url).status_code == 404


@pytest.mark.parametrize("stream", [False, True])
def test_the_answer_says_what_was_stored_and_followed(mock: Running, stream: bool) -> None:
    sdk = client(mock.url)

    first = made(sdk, stream)
    second = made(sdk, stream, previous_response_id=first.id, background=True)

    assert (first.previous_response_id, first.to_dict()["store"], first.background) == (
        None,
        True,
        False,
    )
    # The mock ran nothing in the background, and does not say it did.
    assert (second.previous_response_id, second.background) == (first.id, False)


@pytest.mark.parametrize("stream", [False, True])
def test_store_false_keeps_nothing(mock: Running, stream: bool) -> None:
    sdk = client(mock.url)

    created = made(sdk, stream, store=False)

    assert created.to_dict()["store"] is False
    missing(sdk, created.id)


def test_a_null_store_is_the_default(mock: Running) -> None:
    created = httpx.post(
        f"{mock.url}/v1/responses", json={"model": MODEL, "input": "hi", "store": None}
    ).json()

    assert created["store"] is True
    assert httpx.get(f"{mock.url}/v1/responses/{created['id']}").json() == created


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("fault", ["cut", "truncate"])
def test_a_broken_answer_is_not_stored(mock: Running, stream: bool, fault: str) -> None:
    body = {"model": MODEL, "input": "hi", "stream": stream}
    headers = {"x-stuntllm": json.dumps({"fault": fault, "text": "x" * 80})}
    try:
        httpx.post(f"{mock.url}/v1/responses", json=body, headers=headers)
    except httpx.HTTPError:
        assert fault == "cut"

    assert_nothing_stored(mock)


@pytest.mark.parametrize(
    ("stream", "directive"), [(True, {"fault": "midstream"}), (False, {"status": 500})]
)
def test_an_error_is_not_stored(mock: Running, stream: bool, directive: dict[str, Any]) -> None:
    httpx.post(
        f"{mock.url}/v1/responses",
        json={"model": MODEL, "input": "hi", "stream": stream},
        headers={"x-stuntllm": json.dumps(directive)},
    )

    assert_nothing_stored(mock)


def assert_nothing_stored(served: Running) -> None:
    (codec,) = [one for one in served.app.codecs if one.name == "openai_responses"]
    assert len(codec.responses) == 0  # type: ignore[attr-defined]


def test_another_label_does_not_see_it(mock: Running) -> None:
    created = made(client(f"{mock.url}/one"), False)

    missing(client(f"{mock.url}/two"), created.id)
    missing(client(mock.url), created.id)
    assert client(f"{mock.url}/one").responses.retrieve(created.id).id == created.id


def test_another_credential_does_not_see_it_when_partitioned() -> None:
    with running(quiet=True, partition_by_credential=True) as mock:
        created = made(client(mock.url, "key-a"), False)

        missing(client(mock.url, "key-b"), created.id)
        assert client(mock.url, "key-a").responses.retrieve(created.id).id == created.id


@pytest.mark.parametrize("stream", [False, True])
def test_with_providers_an_unknown_previous_response_is_refused(
    declared: Running, stream: bool
) -> None:
    sdk = client(f"{declared.url}/oa/a")
    other = client(f"{declared.url}/oa/b")
    first = made(sdk, stream)

    assert made(sdk, stream, previous_response_id=first.id).status == "completed"

    for who, previous in ((other, first.id), (sdk, "resp_nothing")):
        with pytest.raises(openai.BadRequestError) as refused:
            made(who, stream, previous_response_id=previous)
        assert refused.value.body == {
            "message": f"Previous response with id '{previous}' not found.",
            "type": "invalid_request_error",
            "param": "previous_response_id",
            "code": "previous_response_not_found",
        }

    sdk.responses.delete(first.id)
    with pytest.raises(openai.BadRequestError):
        made(sdk, stream, previous_response_id=first.id)


def test_without_providers_an_unknown_previous_response_is_answered(mock: Running) -> None:
    answer = made(client(mock.url), False, previous_response_id="resp_nothing")

    assert answer.previous_response_id == "resp_nothing"


def test_reset_empties_the_store(mock: Running) -> None:
    sdk = client(mock.url)
    created = made(sdk, False)

    mock.reset()

    missing(sdk, created.id)


def test_retrieval_and_deletion_are_not_billed(declared: Running) -> None:
    sdk = client(f"{declared.url}/oa")
    created = made(sdk, False)
    sdk.responses.retrieve(created.id)
    sdk.responses.delete(created.id)

    entries = httpx.get(f"{declared.url}/stuntllm/requests").json()["requests"]

    assert [(entry["method"], entry["status"]) for entry in entries] == [
        ("POST", 200),
        ("GET", 200),
        ("DELETE", 200),
    ]
    assert entries[0]["usage"] is not None
    assert [entry["usage"] for entry in entries[1:]] == [None, None]


def test_a_retrieval_is_not_streamed(mock: Running) -> None:
    created = made(client(mock.url), False)

    with pytest.raises(openai.BadRequestError):
        client(mock.url).responses.retrieve(created.id, stream=True)


def test_the_store_drops_its_oldest() -> None:
    store = ResponseStore()
    for number in range(MAX_STORED_RESPONSES + 1):
        store.put(("", ""), f"resp_{number}", b"{}")

    assert len(store) == MAX_STORED_RESPONSES
    assert store.get(("", ""), "resp_0") is None
    assert store.get(("", ""), "resp_1") == b"{}"


def test_the_store_is_bounded_in_bytes() -> None:
    store = ResponseStore()
    half = b"x" * (MAX_STORED_BYTES // 2)
    for name in ("resp_a", "resp_b", "resp_c"):
        store.put(("", ""), name, half)

    assert store.get(("", ""), "resp_a") is None
    assert (len(store), store.size) == (2, MAX_STORED_BYTES)

    # One that is over the bound by itself is not kept, and costs the others nothing.
    store.put(("", ""), "resp_d", b"x" * (MAX_STORED_BYTES + 1))

    assert store.get(("", ""), "resp_d") is None
    assert (len(store), store.size) == (2, MAX_STORED_BYTES)

    store.drop(("", ""), "resp_b")
    assert store.size == MAX_STORED_BYTES // 2
    store.reset()
    assert store.size == 0


@pytest.mark.parametrize(
    "path",
    [
        "/responses/responses",
        "/responses/embeddings",
        "/v1/responses/embeddings",
        "/responses/token",
    ],
)
def test_a_label_that_ends_in_responses_still_posts(mock: Running, path: str) -> None:
    body = {
        "model": MODEL,
        "input": "hi",
        "grant_type": "refresh_token",
        "refresh_token": "r",
        "client_id": "c",
        "client_secret": "s",
    }
    if path.endswith("token"):
        answer = httpx.post(f"{mock.url}{path}", data=body)
    else:
        answer = httpx.post(f"{mock.url}{path}", json={"model": MODEL, "input": "hi"})

    assert answer.status_code == 200, answer.text


@pytest.mark.parametrize("path", ["/responses/files", "/responses/videos", "/responses/batches"])
def test_a_label_that_ends_in_responses_still_lists(mock: Running, path: str) -> None:
    answer = httpx.get(f"{mock.url}{path}")

    assert (answer.status_code, answer.json()["object"]) == (200, "list")


def test_a_provider_prefix_that_ends_in_responses() -> None:
    providers = {
        "team": {
            "prefix": "team/responses",
            "protocols": ["openai_responses", "openai_embeddings"],
            "models": {MODEL: {}},
        }
    }
    with running(quiet=True, providers=providers) as mock:
        body = {"model": MODEL, "input": "hi"}
        base = f"{mock.url}/team/responses"
        created = httpx.post(f"{base}/responses", json=body)

        assert created.status_code == 200, created.text
        assert httpx.post(f"{base}/embeddings", json=body).status_code == 200
        kept = httpx.get(f"{base}/responses/{created.json()['id']}")
        assert kept.json() == created.json()


@pytest.mark.parametrize("path", ["/v1/responses/compact", "/v1/responses/input_tokens"])
def test_what_is_no_response_id_is_no_route(mock: Running, path: str) -> None:
    answer = httpx.post(f"{mock.url}{path}", json={"model": MODEL})

    assert answer.status_code == 404
    assert answer.json()["error"]["message"].startswith("No route for POST")


def test_the_log_keeps_no_answer_for_a_retrieval_or_a_deletion(declared: Running) -> None:
    sdk = client(f"{declared.url}/oa")
    created = made(sdk, False)
    sdk.responses.retrieve(created.id)
    sdk.responses.delete(created.id)

    entries = httpx.get(f"{declared.url}/stuntllm/requests").json()["requests"]

    assert entries[0]["answer"] is not None
    assert [entry.get("answer") for entry in entries[1:]] == [None, None]


@pytest.mark.parametrize("stream", [False, True])
def test_an_answer_cut_at_its_limit_is_kept_as_it_was_sent(mock: Running, stream: bool) -> None:
    sdk = client(mock.url)

    created = made(sdk, stream, input=ask(stop="max_tokens", text="Hi th"))

    assert created.status == "incomplete"
    assert created.incomplete_details.reason == "max_output_tokens"
    assert sdk.responses.retrieve(created.id).to_dict() == created.to_dict()


@pytest.mark.parametrize("stream", [False, True])
def test_a_stand_ins_answer_cut_by_the_request_is_kept(declared: Running, stream: bool) -> None:
    sdk = client(f"{declared.url}/oa")

    created = made(sdk, stream, max_output_tokens=16)

    assert created.status == "incomplete"
    assert sdk.responses.retrieve(created.id).to_dict() == created.to_dict()
    assert made(sdk, stream, previous_response_id=created.id).previous_response_id == created.id


def left_entry(served: Running) -> dict[str, Any]:
    """The log's entry of a request whose client left, once the server has noticed."""
    for _ in range(500):
        entries = served.requests()
        if entries:
            return entries[0]
        time.sleep(0.01)
    raise AssertionError("the request never ended")


def test_a_client_that_leaves_before_the_first_byte_leaves_nothing_kept(mock: Running) -> None:
    body = {"model": MODEL, "input": ask(ttft_ms=60_000)}

    with pytest.raises(httpx.ReadTimeout):
        httpx.post(f"{mock.url}/v1/responses", json=body, timeout=0.3)

    assert left_entry(mock)["client_left"] is True
    assert_nothing_stored(mock)


def test_an_answer_that_has_started_is_kept_whole_though_the_client_leaves(mock: Running) -> None:
    body = {"model": MODEL, "input": ask(chunk_ms=60_000, text="Hi there"), "stream": True}

    with httpx.stream("POST", f"{mock.url}/v1/responses", json=body) as answer:
        lines = answer.iter_lines()
        first = next(line for line in lines if line.startswith("data: "))
        created_id = json.loads(first.removeprefix("data: "))["response"]["id"]
        url = f"{mock.url}/v1/responses/{created_id}"
        # Whole already, while its stream is still running.
        assert httpx.get(url).json()["status"] == "completed"
    for _ in range(500):
        entries = [entry for entry in mock.requests() if entry["method"] == "POST"]
        if entries:
            break
        time.sleep(0.01)

    assert entries[0]["client_left"] is True
    assert httpx.get(url).json()["output"][0]["content"][0]["text"] == "Hi there"


def test_retrieval_and_deletion_under_defaults_that_pace_and_cut() -> None:
    defaults = {"ttft_ms": 150, "chunk_ms": 1, "stop": "max_tokens"}
    with running(quiet=True, defaults=defaults) as mock:
        sdk = client(mock.url)
        created = made(sdk, True)

        started = time.monotonic()
        kept = sdk.responses.retrieve(created.id)
        waited = time.monotonic() - started

        # Paced as every answer is, and the stored Response is as it was sent.
        assert waited >= 0.15
        assert kept.to_dict() == created.to_dict()
        assert kept.status == "incomplete"
        assert sdk.responses.with_raw_response.delete(created.id).http_response.json() == {
            "id": created.id,
            "object": "response.deleted",
            "deleted": True,
        }
        missing(sdk, created.id)
