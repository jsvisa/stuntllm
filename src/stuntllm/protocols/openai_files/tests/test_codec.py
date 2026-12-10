"""openai_files.codec: Files read and written, without a server."""

import json
from typing import Any

import httpx
import pytest

from stuntllm.core import formdata
from stuntllm.core.directives import Directive, parse_directive
from stuntllm.core.faults import ErrorKind
from stuntllm.core.jobs import FileStore
from stuntllm.core.plan import ResponsePlan, build_plan
from stuntllm.core.response import Response
from stuntllm.protocols.base import IncomingRequest, RefusedError
from stuntllm.protocols.openai_files.codec import FilesRequest, OpenAIFilesCodec, file_object
from stuntllm.tests.helpers import counter

FILE = b'{"custom_id": "request-1"}\n'


class Clock:
    def __init__(self, now: int = 1_700_000_000) -> None:
        self.now = now

    def __call__(self) -> int:
        return self.now


def codec(now: int = 1_700_000_000) -> tuple[OpenAIFilesCodec, Clock]:
    clock = Clock(now)
    return OpenAIFilesCodec(FileStore(wall=clock)), clock


def incoming(operation: str, params: dict[str, str] | None = None, **query: str) -> IncomingRequest:
    """A request to the `/v1` route of one operation, as the codec sees it once routed."""
    route = next(
        item
        for item in OpenAIFilesCodec().routes()
        if item.operation == operation and item.path.startswith("/v1/")
    )
    return IncomingRequest(
        route.method, route.path, operation, params or {}, tuple(query.items()), (), b""
    )


def upload(
    content: bytes = FILE,
    purpose: str = "batch",
    **fields: str,
) -> IncomingRequest:
    """An upload as the openai SDK sends one: `httpx` writes the multipart body."""
    request = httpx.Request(
        "POST",
        "http://test/v1/files",
        files={"file": ("batch.jsonl", content, "application/jsonl")},
        data={"purpose": purpose, **fields},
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


def plan_of(
    codecx: OpenAIFilesCodec, request: IncomingRequest, directive: Any = None
) -> ResponsePlan:
    resolved = Directive() if directive is None else parse_directive(directive)
    return build_plan(resolved, codecx.parse(request), token=counter(), now=1_700_000_000)


def body_of(response: Response) -> dict[str, Any]:
    return json.loads(response.body)  # type: ignore[no-any-return]


# --- routes and parsing ---


def test_routes() -> None:
    routes = OpenAIFilesCodec().routes()
    assert [route.operation for route in routes] == [
        "upload",
        "list",
        "retrieve",
        "content",
        "delete",
    ] * 2
    assert {route.path for route in routes} == {
        "/v1/files",
        "/files",
        "/v1/files/{file_id}",
        "/files/{file_id}",
        "/v1/files/{file_id}/content",
        "/files/{file_id}/content",
    }
    assert OpenAIFilesCodec.name == "openai_files"


def test_an_upload_is_read_from_the_multipart_body() -> None:
    description = OpenAIFilesCodec().parse(upload())
    assert isinstance(description, FilesRequest)
    assert description.operation == "upload"
    assert description.upload is not None
    assert (description.upload.filename, description.upload.content_type) == (
        "batch.jsonl",
        "application/jsonl",
    )
    assert description.upload.data == FILE
    assert description.upload.purpose == "batch"
    # A marker may sit in a text field of the form.
    marked = OpenAIFilesCodec().parse(upload(tag="files", purpose="batch"))
    assert isinstance(marked, FilesRequest)
    assert marked.body_markers == ("batch", "files")


def test_a_file_with_no_purpose_or_no_file_is_refused() -> None:
    codecx = OpenAIFilesCodec()
    with pytest.raises(RefusedError) as caught:
        codecx.parse(incoming("upload"))
    assert caught.value.kind is ErrorKind.INVALID_REQUEST
    assert "multipart/form-data" in caught.value.message
    with pytest.raises(RefusedError, match="`file` part and a `purpose` field"):
        codecx.parse(upload(purpose=""))
    with pytest.raises(RefusedError, match="purpose must be one of"):
        codecx.parse(upload(purpose="sunbathing"))


def test_how_long_a_file_is_kept_is_read_from_the_upload() -> None:
    codecx, clock = codec()
    # The openai SDK sends the policy as two fields; one JSON field is read too.
    kept = plan_of(
        codecx, upload(**{"expires_after[anchor]": "created_at", "expires_after[seconds]": "3600"})
    )
    assert kept.request.upload.expires_in == 3600  # type: ignore[union-attr]
    kept = plan_of(codecx, upload(expires_after='{"anchor": "created_at", "seconds": 3600}'))
    assert kept.request.upload.expires_in == 3600  # type: ignore[union-attr]
    stored_at = codecx.encode(kept)
    assert body_of(stored_at)["expires_at"] == clock.now + 3600
    plain = plan_of(codecx, upload(purpose="vision"))
    assert plain.request.upload.expires_in is None  # type: ignore[union-attr]
    assert "expires_at" not in body_of(codecx.encode(plain))
    odd = plan_of(codecx, upload(expires_after='{"anchor": "now", "seconds": 3600}'))
    assert odd.request.upload.expires_in is None  # type: ignore[union-attr]


def test_the_list_request_reads_its_page() -> None:
    request = incoming("list", limit="2", order="asc", purpose="batch")
    description = OpenAIFilesCodec().parse(request)
    assert isinstance(description, FilesRequest)
    assert (description.limit, description.descending, description.purpose) == (2, False, "batch")
    for limit in ("", "0", "-1", "many"):
        description = OpenAIFilesCodec().parse(incoming("list", limit=limit))
        assert isinstance(description, FilesRequest)
        assert description.limit == 10_000


def test_the_other_requests_name_their_file() -> None:
    description = OpenAIFilesCodec().parse(incoming("content", {"file_id": "file-1"}))
    assert isinstance(description, FilesRequest)
    assert (description.operation, description.file_id) == ("content", "file-1")


def test_this_codec_leaves_a_request_with_anthropic_headers_to_anthropic() -> None:
    assert OpenAIFilesCodec().claims((("authorization", "Bearer x"),)) is True
    assert OpenAIFilesCodec().claims((("anthropic-version", "2023-06-01"),)) is False
    assert OpenAIFilesCodec().claims(()) is True


# --- the answers ---


def test_an_upload_is_answered_with_its_file_object_and_kept() -> None:
    codecx, clock = codec()
    response = codecx.encode(plan_of(codecx, upload()))
    body = body_of(response)
    assert response.status == 200
    plan = plan_of(codecx, upload())
    assert dict(codecx.encode(plan).headers)["x-request-id"] == plan.id
    assert body == {
        "id": body["id"],
        "object": "file",
        "bytes": len(FILE),
        "created_at": clock.now,
        "filename": "batch.jsonl",
        "purpose": "batch",
        "status": "processed",
        # A file uploaded for a batch is kept for thirty days.
        "expires_at": clock.now + 30 * 24 * 60 * 60,
    }
    assert body["id"].startswith("file-")
    assert codecx.files.get(body["id"]).data == FILE  # type: ignore[union-attr]


def test_a_file_is_read_back_byte_for_byte_with_its_content_type() -> None:
    codecx, _ = codec()
    content = bytes(range(256)) * 3 + b"\r\n--not-a-boundary\r\n"
    request = upload(content=content, purpose="user_data")
    kept = body_of(codecx.encode(plan_of(codecx, request)))
    back = codecx.encode(plan_of(codecx, incoming("content", {"file_id": kept["id"]})))
    assert (back.status, back.body, dict(back.headers)["content-type"]) == (
        200,
        content,
        "application/jsonl",
    )


def test_retrieve_delete_then_gone() -> None:
    codecx, _ = codec()
    kept = body_of(codecx.encode(plan_of(codecx, upload())))
    retrieved = body_of(
        codecx.encode(plan_of(codecx, incoming("retrieve", {"file_id": kept["id"]})))
    )
    assert retrieved == kept
    deleted = body_of(codecx.encode(plan_of(codecx, incoming("delete", {"file_id": kept["id"]}))))
    assert deleted == {"id": kept["id"], "object": "file", "deleted": True}
    missing = codecx.encode(plan_of(codecx, incoming("retrieve", {"file_id": kept["id"]})))
    assert missing.status == 404
    assert body_of(missing)["error"]["type"] == "invalid_request_error"
    assert kept["id"] in body_of(missing)["error"]["message"]
    assert (
        codecx.encode(plan_of(codecx, incoming("content", {"file_id": "file-nope"}))).status == 404
    )


def test_the_list_is_newest_first_and_pages_by_id() -> None:
    codecx, clock = codec()
    ids = []
    for purpose in ("batch", "vision", "batch"):
        clock.now += 1
        ids.append(body_of(codecx.encode(plan_of(codecx, upload(purpose=purpose))))["id"])
    page = body_of(codecx.encode(plan_of(codecx, incoming("list"))))
    assert [item["id"] for item in page["data"]] == ids[::-1]
    assert (page["object"], page["has_more"], page["first_id"], page["last_id"]) == (
        "list",
        False,
        ids[-1],
        ids[0],
    )
    # Oldest first, only the batch files, two to a page, then the rest after the cursor.
    request = incoming("list", order="asc", purpose="batch", limit="1")
    first = body_of(codecx.encode(plan_of(codecx, request)))
    assert ([item["id"] for item in first["data"]], first["has_more"]) == ([ids[0]], True)
    request = incoming("list", order="asc", purpose="batch", limit="5", after=ids[0])
    rest = body_of(codecx.encode(plan_of(codecx, request)))
    assert ([item["id"] for item in rest["data"]], rest["has_more"]) == ([ids[2]], False)


def test_an_empty_list() -> None:
    codecx, _ = codec()
    assert body_of(codecx.encode(plan_of(codecx, incoming("list")))) == {
        "object": "list",
        "data": [],
        "has_more": False,
        "first_id": None,
        "last_id": None,
    }


def test_a_file_is_gone_once_it_expires() -> None:
    codecx, clock = codec()
    kept = body_of(
        codecx.encode(
            plan_of(codecx, upload(expires_after='{"anchor": "created_at", "seconds": 60}'))
        )
    )
    clock.now += 59
    assert (
        codecx.encode(plan_of(codecx, incoming("retrieve", {"file_id": kept["id"]}))).status == 200
    )
    clock.now += 1
    assert (
        codecx.encode(plan_of(codecx, incoming("retrieve", {"file_id": kept["id"]}))).status == 404
    )
    assert body_of(codecx.encode(plan_of(codecx, incoming("list"))))["data"] == []


def test_reset_forgets_every_file() -> None:
    codecx, _ = codec()
    codecx.encode(plan_of(codecx, upload()))
    assert len(codecx.files) == 1
    codecx.reset()
    assert len(codecx.files) == 0


def test_the_file_object_is_the_documented_shape() -> None:
    codecx, clock = codec()
    stored = codecx.files.put(b"abc", filename="a.txt", content_type="text/plain", purpose="vision")
    assert file_object(stored) == {
        "id": stored.id,
        "object": "file",
        "bytes": 3,
        "created_at": clock.now,
        "filename": "a.txt",
        "purpose": "vision",
        "status": "processed",
    }


def test_errors_are_in_openais_format() -> None:
    response = OpenAIFilesCodec().error(ErrorKind.RATE_LIMIT, retry_after=7)
    assert response.status == 429
    assert dict(response.headers)["retry-after"] == "7"
    assert body_of(response)["error"]["code"] == "rate_limit_exceeded"


def test_a_multipart_reader_round_trips_what_httpx_writes() -> None:
    content = bytes(range(256)) * 2
    request = upload(content=content)
    parts = formdata.read(request.header("content-type"), request.body)
    assert formdata.named(parts, "file").data == content  # type: ignore[union-attr]
    assert formdata.fields(parts) == {"purpose": "batch"}
