"""The stored Responses API: retrieve, delete and `previous_response_id`, through the SDK."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx
import openai
import pytest
from openai import OpenAI

from stuntllm.protocols.openai_responses.store import MAX_STORED_RESPONSES, ResponseStore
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
