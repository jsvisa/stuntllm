"""Routes that name no model, with providers declared: files, batches, jobs and lists.

A provider's model is looked up only for a request that names one. A route that reads, lists
or deletes something kept names none, so the provider's prefix and protocols alone say whether
it is answered.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any

import anthropic
import botocore.exceptions
import httpx
import openai
import pytest

from stuntllm.conftest import boto
from stuntllm.protocols.registry import default_codecs
from stuntllm.testing import Running, running

EVERY = sorted(codec.name for codec in default_codecs())
PROVIDERS = {
    "all": {"prefix": "all", "protocols": EVERY, "models": {"model-test": {}}},
    "narrow": {"prefix": "narrow", "protocols": ["openai_chat"], "models": {"model-test": {}}},
}
LINE = (
    b'{"custom_id":"a","method":"POST","url":"/v1/chat/completions",'
    b'"body":{"model":"model-test","messages":[{"role":"user","content":"hi"}]}}\n'
)


@pytest.fixture(scope="module")
def standing() -> Iterator[Running]:
    mock = running(providers=PROVIDERS)
    try:
        yield mock
    finally:
        mock.stop()


@pytest.fixture
def url(standing: Running) -> Iterator[str]:
    standing.reset()
    yield standing.url
    standing.reset()


def openai_client(url: str) -> openai.OpenAI:
    return openai.OpenAI(base_url=f"{url}/all/v1", api_key="stuntllm-test-key", max_retries=0)


def anthropic_client(url: str) -> anthropic.Anthropic:
    return anthropic.Anthropic(base_url=f"{url}/all", api_key="stuntllm-test-key", max_retries=0)


def test_openais_files_and_batches_are_served(url: str) -> None:
    client = openai_client(url)
    uploaded = client.files.create(file=("in.jsonl", LINE), purpose="batch")
    assert [file.id for file in client.files.list()] == [uploaded.id]
    assert client.files.retrieve(uploaded.id).filename == "in.jsonl"
    assert client.files.content(uploaded.id).read() == LINE
    batch = client.batches.create(
        input_file_id=uploaded.id, endpoint="/v1/chat/completions", completion_window="24h"
    )
    assert [found.id for found in client.batches.list()] == [batch.id]
    assert client.batches.retrieve(batch.id).status == "completed"
    assert client.batches.cancel(batch.id).id == batch.id
    assert client.files.delete(uploaded.id).deleted
    with pytest.raises(openai.NotFoundError, match="Could not find the file"):
        client.files.retrieve(uploaded.id)


def test_anthropics_files_and_batches_are_served(url: str) -> None:
    client = anthropic_client(url)
    uploaded = client.beta.files.upload(file=("note.txt", b"note", "text/plain"))
    assert [file.id for file in client.beta.files.list()] == [uploaded.id]
    assert client.beta.files.retrieve_metadata(uploaded.id).filename == "note.txt"
    batch = client.messages.batches.create(
        requests=[
            {
                "custom_id": "a",
                "params": {
                    "model": "model-test",
                    "max_tokens": 16,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            }
        ]
    )
    assert [found.id for found in client.messages.batches.list()] == [batch.id]
    assert client.messages.batches.retrieve(batch.id).processing_status == "ended"
    assert [line.custom_id for line in client.messages.batches.results(batch.id)] == ["a"]
    assert client.messages.batches.delete(batch.id).id == batch.id
    assert client.beta.files.delete(uploaded.id).id == uploaded.id


def test_bedrocks_jobs_are_listed(url: str) -> None:
    assert (
        boto("bedrock", f"{url}/all").list_model_invocation_jobs()["invocationJobSummaries"] == []
    )
    runtime = boto("bedrock-runtime", f"{url}/all")
    assert runtime.list_async_invokes()["asyncInvokeSummaries"] == []


def test_no_route_looks_up_a_model_it_does_not_name(url: str) -> None:
    """Every read, delete, cancel and stop route of every codec, with nothing in the request:
    none answers that the provider knows no model named "", and Bedrock's get past the check
    of the signature's form, so that it is admission that answers them."""
    signed = (
        "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20260101/us-east-1/bedrock/aws4_request, "
        "SignedHeaders=host, Signature=" + "0" * 64
    )
    empty_model = '"message":"model: "'
    looked_up: list[tuple[str, str, str]] = []
    unsigned: list[tuple[str, str, str]] = []
    with httpx.Client(base_url=url, timeout=15) as client:
        for codec in default_codecs():
            for route in codec.routes():
                if route.socket:
                    continue
                if route.method == "POST" and route.operation not in ("cancel", "stop"):
                    continue
                path = route.path.replace("{response_id}", "resp_x")
                path = re.sub(r"\{\w+(\.\.\.)?\}", "x", path)
                headers = {"authorization": signed}
                if codec.name.startswith("anthropic"):
                    headers["anthropic-version"] = "2023-06-01"
                answer = client.request(route.method, f"/all{path}", headers=headers)
                if empty_model in answer.text:
                    looked_up.append((codec.name, route.method, path))
                if answer.status_code == 403:
                    unsigned.append((codec.name, route.method, path))
    assert unsigned == []
    assert looked_up == []


@pytest.mark.parametrize(
    ("path", "said"),
    [
        ("/narrow/v1/files", "narrow does not serve openai_files"),
        ("/narrow/v1/batches", "narrow does not serve openai_batch"),
        ("/v1/files", "No provider is declared for the prefix ''"),
        ("/elsewhere/v1/files", "No provider is declared for the prefix 'elsewhere'"),
        ("/all/v1/nothing", "No route for GET"),
    ],
)
def test_what_nobody_serves_is_still_a_404(url: str, path: str, said: str) -> None:
    with httpx.Client(base_url=url, timeout=15) as client:
        answer = client.get(path)
    assert answer.status_code == 404
    assert said in answer.json()["error"]["message"]


def test_a_model_the_path_names_is_still_looked_up(url: str) -> None:
    client = openai_client(url)
    assert client.models.list().data
    with pytest.raises(openai.NotFoundError, match="model: nobody"):
        client.models.retrieve("nobody")


# --- a batch: its create names no model, each of its lines does ---

BATCHING = {
    # No `unknown_models`: a model this provider does not list is refused.
    "shop": {
        "prefix": "shop",
        "protocols": ["anthropic_batches", "openai_batch", "openai_files", "bedrock_batch"],
        "models": {"model-test": {}, "chat-only": {"protocols": ["openai_chat"]}},
    }
}


@pytest.fixture
def shop() -> Iterator[str]:
    with running(providers=BATCHING) as mock:
        yield mock.url


def test_a_message_batch_is_created_and_each_line_is_held_to_its_model(shop: str) -> None:
    client = anthropic.Anthropic(
        base_url=f"{shop}/shop", api_key="stuntllm-test-key", max_retries=0
    )
    batch = client.messages.batches.create(
        requests=[
            {
                "custom_id": model,
                "params": {
                    "model": model,
                    "max_tokens": 16,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            }
            for model in ("model-test", "nobody", "chat-only")
        ]
    )
    done = client.messages.batches.retrieve(batch.id)
    assert (done.request_counts.succeeded, done.request_counts.errored) == (1, 2)
    lines = {line.custom_id: line.result for line in client.messages.batches.results(batch.id)}
    assert lines["model-test"].type == "succeeded"
    unknown, narrowed = lines["nobody"], lines["chat-only"]
    assert unknown.type == "errored"
    assert (unknown.error.error.type, unknown.error.error.message) == (
        "not_found_error",
        "model: nobody",
    )
    assert narrowed.type == "errored"
    assert "serves chat-only on openai_chat only" in narrowed.error.error.message


def test_an_openai_batch_is_created_and_each_line_is_held_to_its_model(shop: str) -> None:
    client = openai.OpenAI(base_url=f"{shop}/shop/v1", api_key="stuntllm-test-key", max_retries=0)
    body = LINE.replace(b'"a"', b'"b"').replace(b"model-test", b"nobody")
    uploaded = client.files.create(file=("in.jsonl", LINE + body), purpose="batch")
    batch = client.batches.create(
        input_file_id=uploaded.id, endpoint="/v1/chat/completions", completion_window="24h"
    )
    done = client.batches.retrieve(batch.id)
    assert done.request_counts is not None
    assert (done.request_counts.completed, done.request_counts.failed) == (1, 1)
    assert done.error_file_id is not None
    failed = json.loads(client.files.content(done.error_file_id).read())
    assert failed["custom_id"] == "b"
    assert failed["response"]["status_code"] == 404
    assert failed["response"]["body"]["error"]["code"] == "model_not_found"


def test_a_bedrock_job_names_its_model_and_is_held_to_it(shop: str) -> None:
    client = boto("bedrock", f"{shop}/shop")
    job: dict[str, Any] = {
        "jobName": "job",
        "roleArn": "arn:aws:iam::000000000000:role/batch",
        "inputDataConfig": {"s3InputDataConfig": {"s3Uri": "s3://in/lines.jsonl"}},
        "outputDataConfig": {"s3OutputDataConfig": {"s3Uri": "s3://out/"}},
    }
    created = client.create_model_invocation_job(modelId="model-test", **job)
    assert client.get_model_invocation_job(jobIdentifier=created["jobArn"])["jobName"] == "job"
    with pytest.raises(botocore.exceptions.ClientError, match="ResourceNotFoundException"):
        client.create_model_invocation_job(modelId="nobody", **job)


# --- the routes that do name a model are still looked up ---

LOOKED_UP = [
    ("POST", "/v1/videos", {"model": "nobody", "prompt": "p"}),
    ("POST", "/v1/images/generations", {"model": "nobody", "prompt": "p"}),
    ("POST", "/v1/images/edits", {"model": "nobody", "prompt": "p"}),
    ("POST", "/v1beta/models/nobody:predictLongRunning", {"instances": [{"prompt": "p"}]}),
    (
        "POST",
        "/v1beta1/publishers/google/models/nobody:fetchPredictOperation",
        {"operationName": "publishers/google/models/nobody/operations/x"},
    ),
    (
        "POST",
        "/async-invoke",
        {
            "modelId": "nobody",
            "modelInput": {"taskType": "TEXT_VIDEO", "textToVideoParams": {"text": "p"}},
            "outputDataConfig": {"s3OutputDataConfig": {"s3Uri": "s3://out/"}},
        },
    ),
]


@pytest.mark.parametrize(("method", "path", "body"), LOOKED_UP)
def test_a_route_that_names_a_model_is_held_to_it(
    url: str, method: str, path: str, body: dict[str, Any]
) -> None:
    signed = (
        "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20260101/us-east-1/bedrock/aws4_request, "
        "SignedHeaders=host, Signature=" + "0" * 64
    )
    with httpx.Client(base_url=url, timeout=15) as client:
        headers = {"authorization": signed}
        if path in ("/v1/videos", "/v1/images/edits"):
            form = {name: (None, str(value)) for name, value in body.items()}
            answer = client.request(method, f"/all{path}", files=form, headers=headers)
        else:
            answer = client.request(method, f"/all{path}", json=body, headers=headers)
    assert answer.status_code == 404, answer.text
    assert "nobody" in answer.text or "model identifier" in answer.text


def test_a_video_of_a_listed_model_is_fetched(url: str) -> None:
    path = "/all/v1beta1/publishers/google/models/model-test"
    with httpx.Client(base_url=url, timeout=15) as client:
        started = client.post(f"{path}:predictLongRunning", json={"instances": [{"prompt": "p"}]})
        name = started.json()["name"]
        fetched = client.post(f"{path}:fetchPredictOperation", json={"operationName": name})
    assert (fetched.status_code, fetched.json()["name"]) == (200, name)


def test_anthropics_model_lookup_is_held_to_it(url: str) -> None:
    with pytest.raises(anthropic.NotFoundError, match="model: nobody"):
        anthropic_client(url).models.retrieve("nobody")


# --- what a batch line's model is ---

LINES = {
    "exact": {
        "prefix": "exact",
        "protocols": [
            "anthropic_batches",
            "anthropic_messages",
            "openai_batch",
            "openai_files",
            "openai_chat",
            "openai_responses",
            "openai_embeddings",
        ],
        "models": {"model-test": {"aliases": ["model-alias"]}},
    },
}
LINES["open"] = {**LINES["exact"], "prefix": "open", "unknown_models": "answer"}

ASK = [{"role": "user", "content": "hi"}]
APIS: dict[str, dict[str, Any]] = {
    "/v1/messages": {"max_tokens": 9, "messages": ASK},
    "/v1/chat/completions": {"messages": ASK},
    "/v1/responses": {"input": "hi"},
    "/v1/embeddings": {"input": "hi"},
}
ABSENT = object()


@pytest.fixture(scope="module")
def lines() -> Iterator[str]:
    with running(providers=LINES) as mock:
        yield mock.url


def as_a_line(url: str, prefix: str, path: str, body: dict[str, Any]) -> tuple[int, Any]:
    """The status and the error a batch answers a line with: 200 and None when it succeeds."""
    with httpx.Client(base_url=f"{url}/{prefix}", timeout=15) as client:
        if path == "/v1/messages":
            batch = client.post(
                "/v1/messages/batches", json={"requests": [{"custom_id": "a", "params": body}]}
            ).json()
            client.get(f"/v1/messages/batches/{batch['id']}")
            results = client.get(f"/v1/messages/batches/{batch['id']}/results")
            result = json.loads(results.text)["result"]
            if result["type"] == "succeeded":
                return 200, None
            error = result["error"]["error"]
            return {"not_found_error": 404, "invalid_request_error": 400}[error["type"]], error
        line = {"custom_id": "a", "method": "POST", "url": path, "body": body}
        uploaded = client.post(
            "/v1/files",
            files={"file": ("in.jsonl", json.dumps(line).encode())},
            data={"purpose": "batch"},
        ).json()
        batch = client.post(
            "/v1/batches",
            json={"input_file_id": uploaded["id"], "endpoint": path, "completion_window": "24h"},
        ).json()
        done = client.get(f"/v1/batches/{batch['id']}").json()
        file_id = done["output_file_id"] or done["error_file_id"]
        answered = json.loads(client.get(f"/v1/files/{file_id}/content").text)["response"]
        return answered["status_code"], answered["body"].get("error")


@pytest.mark.parametrize("model", [ABSENT, "", None, 5, "nobody", "model-test", "model-alias"])
@pytest.mark.parametrize("path", APIS)
@pytest.mark.parametrize("prefix", ["exact", "open"])
def test_a_line_is_answered_as_the_plain_route_answers_it(
    lines: str, prefix: str, path: str, model: object
) -> None:
    body = APIS[path] if model is ABSENT else {**APIS[path], "model": model}
    with httpx.Client(base_url=f"{lines}/{prefix}", timeout=15) as client:
        plain = client.post(path, json=body)
    status, error = as_a_line(lines, prefix, path, body)
    assert status == plain.status_code
    if status != 200:
        said = plain.json()["error"]
        assert error == said
        # A batch writes every error of a Responses line in that API's order of fields, also
        # the unknown model's, which the route itself writes in Chat Completions' order.
        responses = path == "/v1/responses"
        assert list(error) == (["code", "message", "param", "type"] if responses else list(said))
