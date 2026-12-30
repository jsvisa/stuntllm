"""Anthropic Files: `/v1/files` — upload, list, retrieve, download and delete.

A file is kept in memory and read back byte for byte. A Message Batch may cite one by its id.

`/v1/files` is OpenAI's path too. This codec claims the requests that carry an `anthropic-*`
header, as their SDK always sends one, and declines the others.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

from pydantic import BaseModel

from stuntllm.core import bodies, models
from stuntllm.core.faults import ErrorKind
from stuntllm.core.jobs import FileStore, StoredFile
from stuntllm.core.plan import RequestDescription, ResponsePlan, token_hex
from stuntllm.core.response import Response
from stuntllm.protocols.anthropic_compat import answers
from stuntllm.protocols.base import Codec, IncomingRequest, RefusedError, Route, json_response

DEFAULT_LIMIT = 20
"""How many files a page of the list holds unless more are asked for."""


class Upload(BaseModel):
    """A file as its upload carried it."""

    model_config = models.STRICT

    filename: str
    content_type: str
    data: bytes
    expires_in: int | None = None


class FilesRequest(RequestDescription):
    """A request to the Files API, with what its answer needs."""

    file_id: str = ""
    upload: Upload | None = None
    limit: int = DEFAULT_LIMIT
    page: str = ""
    ids: tuple[str, ...] = ()


def file_object(stored: StoredFile) -> dict[str, Any]:
    """The FileMetadata of a kept file."""
    body: dict[str, Any] = {
        "id": stored.id,
        "type": "file",
        "created_at": answers.rfc3339(stored.created_at),
        "filename": stored.filename,
        "mime_type": stored.content_type,
        "size_bytes": len(stored.data),
        "downloadable": downloadable(stored),
    }
    if stored.expires_at is not None:
        body["expires_at"] = answers.rfc3339(stored.expires_at)
    return body


def downloadable(stored: StoredFile) -> bool:
    """A file that is not meant to be read back, such as the JSONL a batch is made of."""
    return not (
        stored.filename.endswith(".jsonl")
        or stored.content_type in ("application/jsonl", "application/x-jsonlines")
    )


def named(query: Sequence[tuple[str, str]]) -> tuple[str, ...]:
    """The ids a list request names: as the SDK sends them, `ids[]=a&ids[]=b`, or as one
    comma-separated value."""
    ids: list[str] = []
    for name, value in query:
        if name == "ids[]":
            found = [value]
        elif name == "ids":
            found = value.split(",")
        else:
            continue
        ids.extend(item.strip() for item in found if item.strip())
    return tuple(ids)


class AnthropicFilesCodec(Codec):
    """Anthropic's Files API: multipart uploads in, FileMetadata out."""

    name: ClassVar[str] = "anthropic_files"

    def __init__(self, files: FileStore | None = None) -> None:
        self.files = files if files is not None else FileStore()

    def routes(self) -> tuple[Route, ...]:
        return (
            Route("POST", "/v1/files", "upload"),
            Route("GET", "/v1/files", "list"),
            Route("GET", "/v1/files/{file_id}", "retrieve"),
            Route("GET", "/v1/files/{file_id}/content", "download"),
            Route("DELETE", "/v1/files/{file_id}", "delete"),
        )

    def claims(self, headers: Sequence[tuple[str, str]]) -> bool:
        return any(name.startswith("anthropic-") for name, _ in headers)

    def names_model(self, request: IncomingRequest) -> bool:
        return False

    def parse(self, request: IncomingRequest) -> RequestDescription:
        if request.operation == "upload":
            return self._read_upload(request)
        if request.operation == "list":
            limit = dict(request.query).get("limit", "")
            return FilesRequest(
                protocol=self.name,
                operation="list",
                carries_tokens=False,
                limit=int(limit) if limit.isdigit() and int(limit) > 0 else DEFAULT_LIMIT,
                page=dict(request.query).get("page", ""),
                ids=named(request.query),
            )
        return FilesRequest(
            protocol=self.name,
            operation=request.operation,
            carries_tokens=False,
            file_id=request.params.get("file_id", ""),
        )

    def encode(self, plan: ResponsePlan) -> Response:
        request = plan.request
        if not isinstance(request, FilesRequest):
            raise TypeError("a Files answer needs a Files request")
        headers = answers.response_headers(plan.id)
        if request.upload is not None:
            return json_response(file_object(self._keep(request.upload)), headers)
        if request.operation == "list":
            return json_response(self._page(request), headers)
        stored = self.files.get(request.file_id)
        if stored is None:
            return answers.not_found("file", plan.id)
        if request.operation == "download":
            if not downloadable(stored):
                return answers.error_of(
                    "file_not_downloadable_error",
                    f"The file {stored.id} is not downloadable.",
                    request_id=plan.id,
                )
            return Response(
                status=200,
                headers=(("content-type", stored.content_type), *headers),
                body=stored.data,
            )
        if request.operation == "delete":
            self.files.drop(stored.id)
            return json_response({"id": stored.id, "type": "file_deleted"}, headers)
        return json_response(file_object(stored), headers)

    def error(
        self,
        kind: ErrorKind,
        text: str | None = None,
        status: int | None = None,
        retry_after: int | None = None,
    ) -> Response:
        return answers.error_response(kind, text, status, retry_after, request_id=token_hex())

    def not_found(self, message: str) -> Response:
        return answers.missing(message, request_id=token_hex())

    def reset(self) -> None:
        self.files.reset()

    def _keep(self, upload: Upload) -> StoredFile:
        return self.files.put(
            upload.data,
            filename=upload.filename,
            content_type=upload.content_type,
            expires_in=upload.expires_in,
        )

    def _page(self, request: FilesRequest) -> dict[str, Any]:
        """One page of the files, the newest first, or only those named in `ids`."""
        files = self.files.all()
        files.reverse()
        if request.ids:
            wanted = set(request.ids)
            files = [stored for stored in files if stored.id in wanted]
            return self._wrap(files, more=False)
        try:
            offset = int(request.page.removeprefix("page_")) if request.page else 0
        except ValueError:
            offset = 0
        offset = max(offset, 0)
        return self._wrap(
            files[offset : offset + request.limit],
            more=len(files) > offset + request.limit,
            offset=offset,
        )

    def _wrap(self, page: list[StoredFile], *, more: bool, offset: int = 0) -> dict[str, Any]:
        return {
            "data": [file_object(stored) for stored in page],
            "has_more": more,
            "next_page": f"page_{offset + len(page)}" if more else None,
            "first_id": page[0].id if page else None,
            "last_id": page[-1].id if page else None,
        }

    def _read_upload(self, request: IncomingRequest) -> FilesRequest:
        form = request.form
        if form is None:
            raise RefusedError(
                ErrorKind.INVALID_REQUEST,
                "upload a file as multipart/form-data with a `file` part",
            )
        file = form.file("file")
        if file is None:
            raise RefusedError(ErrorKind.INVALID_REQUEST, "an upload needs a `file` part")
        raw = form.value("expires_in_seconds") or ""
        return FilesRequest(
            protocol=self.name,
            operation="upload",
            carries_tokens=False,
            upload=Upload(
                filename=file.filename or "unnamed",
                content_type=file.content_type or bodies.DEFAULT_TYPE,
                data=file.data,
                expires_in=int(raw) if raw.isdigit() and int(raw) > 0 else None,
            ),
            body_markers=tuple(value for _, value in form.fields),
        )
