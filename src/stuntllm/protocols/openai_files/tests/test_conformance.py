"""OpenAI's official SDK as the client of the Files API: an answer is right only if it parses."""

import io
import json
from typing import Any

import httpx
import openai
import pytest
from openai import OpenAI

LINE = b'{"custom_id": "request-1"}\n'


def upload(client: OpenAI, content: bytes = LINE, **options: Any) -> Any:
    return client.files.create(
        file=("batch.jsonl", io.BytesIO(content), "application/jsonl"),
        purpose="batch",
        **options,
    )


def logged(http: httpx.Client, **params: str) -> list[dict[str, Any]]:
    return http.get("/stuntllm/requests", params=params).json()["requests"]


def test_upload_retrieve_download_and_delete(openai_client: OpenAI) -> None:
    file = upload(openai_client)
    assert file.object == "file"
    assert file.id.startswith("file-")
    assert (file.bytes, file.filename, file.purpose, file.status) == (
        len(LINE),
        "batch.jsonl",
        "batch",
        "processed",
    )
    assert file.expires_at is not None
    assert file.expires_at > file.created_at
    assert openai_client.files.retrieve(file.id).id == file.id
    assert openai_client.files.content(file.id).content == LINE
    deleted = openai_client.files.delete(file.id)
    assert (deleted.id, deleted.object, deleted.deleted) == (file.id, "file", True)
    with pytest.raises(openai.NotFoundError):
        openai_client.files.retrieve(file.id)


def test_list_pages_newest_first_unless_asked_otherwise(openai_client: OpenAI) -> None:
    ids = [upload(openai_client).id for _ in range(3)]
    page = openai_client.files.list(limit=2)
    assert [file.id for file in page.data] == ids[::-1][:2]
    assert page.has_more is True
    page = openai_client.files.list(limit=2, order="asc")
    assert [file.id for file in page.data] == ids[:2]
    assert page.has_more is True
    rest = openai_client.files.list(limit=2, order="asc", after=ids[1])
    assert [file.id for file in rest.data] == ids[2:]


def test_an_upload_says_how_long_it_is_kept(openai_client: OpenAI) -> None:
    file = upload(openai_client, expires_after={"anchor": "created_at", "seconds": 3600})
    assert file.expires_at is not None
    assert file.expires_at - file.created_at == 3600


def test_a_purpose_openai_does_not_name_is_refused(openai_client: OpenAI) -> None:
    with pytest.raises(openai.BadRequestError) as caught:
        openai_client.files.create(
            file=io.BytesIO(b"{}"),
            purpose="sunbathing",  # type: ignore[arg-type]
        )
    assert "purpose" in str(caught.value.message)


def test_a_fault_on_any_route(openai_client: OpenAI) -> None:
    with pytest.raises(openai.RateLimitError) as caught:
        openai_client.files.list(extra_query={"stuntllm": "fault=429, retry_after=7"})
    assert caught.value.status_code == 429
    file = upload(openai_client)
    with pytest.raises(openai.InternalServerError):
        openai_client.files.content(file.id, extra_headers={"x-stuntllm": "fault=500"})
    with pytest.raises(openai.APIConnectionError):
        openai_client.files.retrieve(file.id, extra_headers={"x-stuntllm": "fault=reset"})


def test_the_log_keeps_an_upload_without_its_content(
    openai_client: OpenAI, http: httpx.Client
) -> None:
    upload(openai_client, content=b'{"secret": "upload-secret"}\n')
    entry = logged(http)[0]
    assert (entry["protocol"], entry["path"], entry["usage"]) == ("openai_files", "/v1/files", None)
    assert entry["body"] == {
        "content_type": "multipart/form-data",
        "parts": [
            {"name": "purpose", "value": "batch"},
            {
                "name": "file",
                "filename": "batch.jsonl",
                "content_type": "application/jsonl",
                "size": len(b'{"secret": "upload-secret"}\n'),
            },
        ],
    }
    assert "upload-secret" not in json.dumps(logged(http))


def test_files_under_a_label_and_forgotten_by_a_reset(server_url: str, http: httpx.Client) -> None:
    client = OpenAI(base_url=f"{server_url}/dep-a/v1", api_key="stuntllm-test-key", max_retries=0)
    try:
        file = client.files.create(file=b"{}", purpose="user_data")
    finally:
        client.close()
    entry = logged(http)[0]
    assert (entry["label"], entry["status"]) == ("dep-a", 200)
    assert http.get("/v1/files").json()["data"][0]["id"] == file.id
    assert http.post("/stuntllm/reset").json() == {"ok": True}
    assert http.get("/v1/files").json()["data"] == []


def test_over_plain_http(http: httpx.Client) -> None:
    """No SDK needed: the short route, a content type, and the not-found answer."""
    response = http.post(
        "/files",
        files={"file": ("notes.txt", b"hello", "text/plain")},
        data={"purpose": "vision"},
    )
    assert response.status_code == 200
    file_id = response.json()["id"]
    back = http.get(f"/files/{file_id}/content")
    assert (back.content, back.headers["content-type"]) == (b"hello", "text/plain")
    missing = http.get("/v1/files/file-nope")
    assert missing.status_code == 404
    assert missing.json()["error"]["type"] == "invalid_request_error"
    assert http.post("/v1/files", json={"purpose": "batch"}).status_code == 400
    assert http.request("PUT", "/v1/files").status_code == 405
    assert http.request("PUT", "/v1/files").headers["allow"] == "GET, POST"
