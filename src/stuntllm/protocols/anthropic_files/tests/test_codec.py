"""anthropic_files.codec: Files read and written, without a server."""

import json
from typing import Any

import httpx
import pytest

from stuntllm.core.directives import Directive, parse_directive
from stuntllm.core.faults import ErrorKind
from stuntllm.core.jobs import FileStore, StoredFile
from stuntllm.core.plan import build_plan
from stuntllm.core.response import Response
from stuntllm.protocols.anthropic_compat import answers
from stuntllm.protocols.anthropic_files.codec import AnthropicFilesCodec, FilesRequest, file_object
from stuntllm.protocols.base import IncomingRequest, RefusedError, Route
from stuntllm.tests.helpers import counter

NOW = 1_700_000_000
UPLOADED_AT = "2023-11-14T22:13:20.000Z"
"""`NOW` as Anthropic writes a time."""


class Clock:
    def __init__(self, now: int = NOW) -> None:
        self.now = now

    def __call__(self) -> int:
        return self.now


def make() -> tuple[AnthropicFilesCodec, Clock]:
    clock = Clock()
    return AnthropicFilesCodec(FileStore(wall=clock, token=counter())), clock


CODEC, _ = make()


def incoming(operation: str, *, file_id: str = "", **query: str) -> IncomingRequest:
    """A request to one operation, as the codec sees it once routed."""
    route: Route = next(item for item in CODEC.routes() if item.operation == operation)
    params = {"file_id": file_id} if file_id else {}
    return IncomingRequest(
        route.method, route.path, operation, params, tuple(query.items()), (), b""
    )


def upload(content: bytes = b"hello\nworld\n", **fields: str) -> IncomingRequest:
    """An upload as the anthropic SDK sends one: `httpx` writes the multipart body."""
    request = httpx.Request(
        "POST",
        "http://test/v1/files",
        files={"file": ("notes.txt", content, "text/plain")},
        data=fields,
    )
    return IncomingRequest(
        "POST",
        "/v1/files",
        "upload",
        {},
        (),
        (("content-type", request.headers["content-type"]),),
        request.read(),
    )


def answer(
    codec: AnthropicFilesCodec, request: IncomingRequest, directive: dict[str, Any] | None = None
) -> Response:
    """What the codec answers a request for, as the server would have it."""
    resolved = Directive() if directive is None else parse_directive(directive)
    return codec.encode(build_plan(resolved, codec.parse(request), token=counter(), now=NOW))


def body_of(response: Response) -> dict[str, Any]:
    return json.loads(response.body)  # type: ignore[no-any-return]


def keep(codec: AnthropicFilesCodec, data: bytes, **options: Any) -> StoredFile:
    stored = codec.files.put(data, **options)
    assert stored is not None
    return stored


# --- routes and parsing ---


def test_routes() -> None:
    assert [(route.method, route.path) for route in CODEC.routes()] == [
        ("POST", "/v1/files"),
        ("GET", "/v1/files"),
        ("GET", "/v1/files/{file_id}"),
        ("GET", "/v1/files/{file_id}/content"),
        ("DELETE", "/v1/files/{file_id}"),
    ]
    assert CODEC.name == "anthropic_files"


def test_this_codec_takes_the_requests_that_carry_an_anthropic_header() -> None:
    """`/v1/files` is OpenAI's too: the SDK's own header says which is meant."""
    assert CODEC.claims((("anthropic-version", "2023-06-01"),)) is True
    assert (
        CODEC.claims(
            (
                (
                    "x-api-key",
                    "secret",
                ),
                ("anthropic-beta", "x"),
            )
        )
        is True
    )
    assert CODEC.claims((("authorization", "Bearer x"),)) is False
    assert CODEC.claims(()) is False


def test_an_upload_is_read_from_the_multipart_body() -> None:
    description = CODEC.parse(upload(b"abc"))
    assert isinstance(description, FilesRequest)
    assert description.carries_tokens is False
    assert description.upload is not None
    assert (description.upload.filename, description.upload.content_type) == (
        "notes.txt",
        "text/plain",
    )
    assert (description.upload.data, description.upload.expires_in) == (b"abc", None)
    described = CODEC.parse(upload(expires_in_seconds="3600", note='a [[stuntllm:{"tag": "f"}]]'))
    assert isinstance(described, FilesRequest)
    assert described.upload is not None
    assert described.upload.expires_in == 3600
    assert described.body_markers == ("3600", 'a [[stuntllm:{"tag": "f"}]]')


def test_an_upload_that_is_no_upload_is_refused() -> None:
    with pytest.raises(RefusedError, match="multipart/form-data"):
        CODEC.parse(incoming("upload"))
    bare = httpx.Request("POST", "http://test/v1/files", data={"purpose": "batch"}).read()
    request = IncomingRequest(
        "POST",
        "/v1/files",
        "upload",
        {},
        (),
        (("content-type", "multipart/form-data; boundary=B"),),
        bare,
    )
    with pytest.raises(RefusedError, match="`file` part"):
        CODEC.parse(request)


def test_the_list_request_reads_its_page() -> None:
    description = CODEC.parse(incoming("list", limit="5", page="page_10", ids="a,b"))
    assert isinstance(description, FilesRequest)
    assert (description.limit, description.page, description.ids) == (5, "page_10", ("a", "b"))
    description = CODEC.parse(incoming("list", limit="0"))
    assert isinstance(description, FilesRequest)
    assert description.limit == 20


def test_the_ids_a_list_names_come_as_the_sdk_sends_them_or_comma_separated() -> None:
    request = IncomingRequest(
        "GET", "/v1/files", "list", {}, (("ids[]", "a"), ("ids[]", "b"), ("limit", "5")), (), b""
    )
    description = CODEC.parse(request)
    assert isinstance(description, FilesRequest)
    assert description.ids == ("a", "b")
    described = CODEC.parse(incoming("list", ids=" a, b,,c "))
    assert isinstance(described, FilesRequest)
    assert described.ids == ("a", "b", "c")


# --- the answers ---


def test_an_upload_is_answered_with_its_metadata_and_kept() -> None:
    codec, _ = make()
    plan = build_plan(Directive(), codec.parse(upload(b"abc")), token=counter(), now=NOW)
    response = codec.encode(plan)
    assert response.status == 200
    body = body_of(response)
    assert body == {
        "id": body["id"],
        "type": "file",
        "created_at": UPLOADED_AT,
        "filename": "notes.txt",
        "mime_type": "text/plain",
        "size_bytes": 3,
        "downloadable": True,
    }
    assert body["id"].startswith("file-")
    assert dict(response.headers)["request-id"] == f"req_{plan.id}"
    stored = codec.files.get(body["id"])
    assert stored is not None
    assert stored.data == b"abc"


def test_a_file_is_read_back_byte_for_byte_and_deleted() -> None:
    codec, _ = make()
    content = bytes(range(256)) * 2
    stored = keep(codec, content, filename="dot.bin", content_type="application/octet-stream")
    back = answer(codec, incoming("download", file_id=stored.id))
    assert (back.status, back.body) == (200, content)
    assert dict(back.headers)["content-type"] == "application/octet-stream"
    retrieved = body_of(answer(codec, incoming("retrieve", file_id=stored.id)))
    assert (retrieved["id"], retrieved["size_bytes"], retrieved["downloadable"]) == (
        stored.id,
        512,
        True,
    )
    deleted = body_of(answer(codec, incoming("delete", file_id=stored.id)))
    assert deleted == {"id": stored.id, "type": "file_deleted"}
    missing = answer(codec, incoming("retrieve", file_id=stored.id))
    assert missing.status == 404
    assert body_of(missing)["error"]["type"] == "not_found_error"
    assert answer(codec, incoming("download", file_id="file-nope")).status == 404


def test_a_file_that_expires_is_gone_after_its_time() -> None:
    codec, clock = make()
    stored_at = body_of(answer(codec, upload(b"abc", expires_in_seconds="60")))
    assert stored_at["expires_at"] == "2023-11-14T22:14:20.000Z"
    clock.now += 59
    found = answer(codec, incoming("retrieve", file_id=stored_at["id"]))
    assert found.status == 200
    clock.now += 1
    gone = answer(codec, incoming("retrieve", file_id=stored_at["id"]))
    assert gone.status == 404
    assert body_of(answer(codec, incoming("list")))["data"] == []


def test_a_batch_file_is_not_downloadable() -> None:
    codec, _ = make()
    stored = keep(codec, b"{}\n", filename="batch.jsonl", content_type="application/jsonl")
    metadata = body_of(answer(codec, incoming("retrieve", file_id=stored.id)))
    assert metadata["downloadable"] is False
    download = answer(codec, incoming("download", file_id=stored.id))
    assert download.status == 400
    assert body_of(download)["error"]["type"] == "file_not_downloadable_error"


def test_the_list_is_newest_first_and_pages_by_cursor() -> None:
    codec, clock = make()
    ids = []
    for _ in range(3):
        clock.now += 1
        ids.append(keep(codec, b"x").id)
    page = body_of(answer(codec, incoming("list", limit="2")))
    assert [item["id"] for item in page["data"]] == ids[::-1][:2]
    assert (page["has_more"], page["next_page"], page["first_id"], page["last_id"]) == (
        True,
        "page_2",
        ids[-1],
        ids[1],
    )
    rest = body_of(answer(codec, incoming("list", limit="2", page="page_2")))
    assert [item["id"] for item in rest["data"]] == ids[:1]
    assert (rest["has_more"], rest["next_page"]) == (False, None)
    named = body_of(answer(codec, incoming("list", ids=f"{ids[0]},{ids[2]}")))
    assert [item["id"] for item in named["data"]] == [ids[2], ids[0]]
    assert (named["has_more"], named["next_page"]) == (False, None)


def test_an_empty_list() -> None:
    codec, _ = make()
    assert body_of(answer(codec, incoming("list"))) == {
        "data": [],
        "has_more": False,
        "next_page": None,
        "first_id": None,
        "last_id": None,
    }


def test_reset_forgets_every_file() -> None:
    codec, _ = make()
    keep(codec, b"x")
    assert len(codec.files) == 1
    codec.reset()
    assert len(codec.files) == 0


def test_errors_are_in_anthropics_format() -> None:
    limited = CODEC.error(ErrorKind.RATE_LIMIT, retry_after=7)
    assert (limited.status, dict(limited.headers)["retry-after"]) == (429, "7")
    assert dict(limited.headers)["anthropic-ratelimit-requests-remaining"] == "0"
    assert body_of(limited)["error"]["type"] == "rate_limit_error"
    assert CODEC.error(ErrorKind.OVERLOADED).status == 529
    assert CODEC.error(ErrorKind.UNAUTHORIZED).status == 401


def test_times_are_written_as_rfc3339_and_the_metadata_is_the_documented_shape() -> None:
    assert answers.rfc3339(NOW) == UPLOADED_AT
    stored = StoredFile(
        id="f", data=b"ab", filename="a.txt", content_type="text/plain", created_at=1
    )
    assert file_object(stored) == {
        "id": "f",
        "type": "file",
        "created_at": "1970-01-01T00:00:01.000Z",
        "filename": "a.txt",
        "mime_type": "text/plain",
        "size_bytes": 2,
        "downloadable": True,
    }
