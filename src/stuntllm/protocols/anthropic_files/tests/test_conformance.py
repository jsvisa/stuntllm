"""Anthropic's official SDK as the client of the Files API: an answer is right only if it parses."""

import io
import json
from typing import Any

import anthropic
import httpx
import pytest
from anthropic import Anthropic

SIGNED = {"anthropic-version": "2023-06-01"}
"""With it, a request to `/v1/files` is Anthropic's; without it, OpenAI's."""


def upload(client: Anthropic, content: bytes = b"hello\nworld\n", **options: Any) -> Any:
    return client.files.upload(file=("notes.txt", io.BytesIO(content), "text/plain"), **options)


def logged(http: httpx.Client) -> list[dict[str, Any]]:
    return http.get("/stuntllm/requests").json()["requests"]


def test_upload_retrieve_download_and_delete(anthropic_client: Anthropic) -> None:
    file = upload(anthropic_client)
    assert (file.type, file.filename, file.mime_type, file.size_bytes) == (
        "file",
        "notes.txt",
        "text/plain",
        12,
    )
    assert file.id.startswith("file-")
    assert (file.downloadable, file.expires_at) == (True, None)
    assert anthropic_client.files.retrieve_metadata(file.id).id == file.id
    assert anthropic_client.files.download(file.id).read() == b"hello\nworld\n"
    deleted = anthropic_client.files.delete(file.id)
    assert (deleted.id, deleted.type) == (file.id, "file_deleted")
    with pytest.raises(anthropic.NotFoundError) as caught:
        anthropic_client.files.retrieve_metadata(file.id)
    assert caught.value.status_code == 404
    assert caught.value.body["error"]["type"] == "not_found_error"


def test_an_upload_says_how_long_it_is_kept(anthropic_client: Anthropic) -> None:
    file = upload(anthropic_client, expires_in_seconds=3600)
    assert file.expires_at is not None
    assert (file.expires_at - file.created_at).total_seconds() == 3600


def test_list_pages(anthropic_client: Anthropic) -> None:
    ids = [upload(anthropic_client, content=b"x").id for _ in range(3)]
    page = anthropic_client.files.list(limit=2)
    assert [file.id for file in page.data] == [ids[2], ids[1]]  # the newest first
    assert (page.has_more, page.next_page) == (True, "page_2")
    rest = anthropic_client.files.list(limit=2, page=page.next_page)
    assert ([file.id for file in rest.data], rest.has_more, rest.next_page) == (
        [ids[0]],
        False,
        None,
    )
    named = anthropic_client.files.list(ids=[ids[0], ids[2]])
    assert [file.id for file in named.data] == [ids[2], ids[0]]
    assert (named.has_more, named.next_page) == (False, None)


def test_a_rate_limit(anthropic_client: Anthropic) -> None:
    with pytest.raises(anthropic.RateLimitError) as caught:
        anthropic_client.files.list(extra_headers={"x-stuntllm": "fault=429, retry_after=7"})
    assert caught.value.status_code == 429
    assert "retry-after" in dict(caught.value.response.headers)


def test_the_two_files_apis_on_one_mock_are_told_apart_by_the_sdk_headers(
    anthropic_client: Anthropic, openai_client: Any
) -> None:
    """`/v1/files` is served by OpenAI and by Anthropic: each SDK finds its own files."""
    mine = upload(anthropic_client, content=b"anthropic's")
    theirs = openai_client.files.create(
        file=("a.txt", b"openai's", "text/plain"), purpose="user_data"
    )
    assert anthropic_client.files.download(mine.id).read() == b"anthropic's"
    assert openai_client.files.content(theirs.id).content == b"openai's"
    assert [file.id for file in anthropic_client.files.list().data] == [mine.id]
    assert [file.id for file in openai_client.files.list().data] == [theirs.id]
    assert (mine.type, theirs.purpose) == ("file", "user_data")
    with pytest.raises(anthropic.NotFoundError):
        anthropic_client.files.retrieve_metadata(theirs.id)


def test_the_log_keeps_an_upload_without_its_content_and_no_usage(
    anthropic_client: Anthropic, http: httpx.Client
) -> None:
    upload(anthropic_client, content=b"anthropic-upload-secret")
    entry = logged(http)[0]
    assert (entry["protocol"], entry["path"], entry["usage"]) == (
        "anthropic_files",
        "/v1/files",
        None,
    )
    assert entry["body"]["parts"][0] == {
        "name": "file",
        "filename": "notes.txt",
        "content_type": "text/plain",
        "size": len(b"anthropic-upload-secret"),
    }
    assert "anthropic-upload-secret" not in json.dumps(logged(http))
    # Whatever header the SDK carries its key in, the log has only that it was there.
    assert "stuntllm-test-key" not in json.dumps(logged(http))
    assert "<redacted>" in entry["headers"].values()


def test_over_plain_http_with_and_without_the_header(http: httpx.Client) -> None:
    """No SDK needed: which codec answers depends on the `anthropic-*` header."""
    theirs = http.post(
        "/v1/files", files={"file": ("a.txt", b"1", "text/plain")}, data={"purpose": "user_data"}
    )
    mine = http.post("/v1/files", files={"file": ("a.txt", b"2", "text/plain")}, headers=SIGNED)
    assert (theirs.json()["object"], mine.json()["type"]) == ("file", "file")
    assert "purpose" in theirs.json()
    assert "mime_type" in mine.json()
    assert http.post("/v1/files", content=b"{}", headers=SIGNED).status_code == 400
