"""OpenAI Files: `/v1/files` — upload, list, retrieve, content and delete.

A file is kept in memory and read back byte for byte. The Batch API takes its input from a file
uploaded here with `purpose=batch` and produces its output files here, so the two codecs share
one `FileStore`: the registry hands them the same one.

`/v1/files` is Anthropic's path too. This codec claims every request to it that carries no
`anthropic-*` header, and declines the ones that do, as their SDK always sends one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from pydantic import BaseModel

from stuntllm.core import formdata, jsonio, models
from stuntllm.core.faults import ErrorKind
from stuntllm.core.jobs import FileStore, StoredFile
from stuntllm.core.plan import RequestDescription, ResponsePlan, token_hex
from stuntllm.core.response import Response
from stuntllm.protocols.base import Codec, IncomingRequest, RefusedError, Route, json_response
from stuntllm.protocols.openai_compat import errors
from stuntllm.protocols.openai_compat.http import response_headers

PURPOSES = (
    "assistants",
    "assistants_output",
    "batch",
    "batch_output",
    "fine-tune",
    "fine-tune-results",
    "vision",
    "user_data",
    "evals",
)
"""What a file is for, as the File object repeats it."""

BATCH_LIFETIME = 30 * 24 * 60 * 60
"""A file uploaded for a batch is kept this many seconds unless the upload says otherwise."""

DEFAULT_LIMIT = 10_000
"""How many files a page of the list holds unless fewer are asked for."""


class Upload(BaseModel):
    """A file as its upload carried it."""

    model_config = models.STRICT

    filename: str
    content_type: str
    data: bytes
    purpose: str
    expires_in: int | None = None
    """How long the file is kept, in seconds from now; None keeps it until it is deleted."""


class FilesRequest(RequestDescription):
    """A request to the Files API, with what its answer needs: the upload, or a file's id."""

    file_id: str = ""
    upload: Upload | None = None
    after: str = ""
    limit: int = DEFAULT_LIMIT
    descending: bool = True
    purpose: str = ""


def file_object(stored: StoredFile) -> dict[str, Any]:
    """The File object of a kept file."""
    body: dict[str, Any] = {
        "id": stored.id,
        "object": "file",
        "bytes": len(stored.data),
        "created_at": stored.created_at,
        "filename": stored.filename,
        "purpose": stored.purpose,
        "status": "processed",
    }
    if stored.expires_at is not None:
        body["expires_at"] = stored.expires_at
    return body


class OpenAIFilesCodec(Codec):
    """OpenAI's Files API: multipart uploads in, File objects out."""

    name: ClassVar[str] = "openai_files"

    def __init__(self, files: FileStore | None = None) -> None:
        """`files` is where uploads are kept; the Batch API's codec shares it."""
        self.files = files if files is not None else FileStore()

    def routes(self) -> tuple[Route, ...]:
        return (
            Route("POST", "/v1/files", "upload"),
            Route("GET", "/v1/files", "list"),
            Route("GET", "/v1/files/{file_id}", "retrieve"),
            Route("GET", "/v1/files/{file_id}/content", "content"),
            Route("DELETE", "/v1/files/{file_id}", "delete"),
            Route("POST", "/files", "upload"),
            Route("GET", "/files", "list"),
            Route("GET", "/files/{file_id}", "retrieve"),
            Route("GET", "/files/{file_id}/content", "content"),
            Route("DELETE", "/files/{file_id}", "delete"),
        )

    def claims(self, headers: Sequence[tuple[str, str]]) -> bool:
        return not any(name.startswith("anthropic-") for name, _ in headers)

    def parse(self, request: IncomingRequest) -> RequestDescription:
        if request.operation == "upload":
            return self._read_upload(request)
        if request.operation == "list":
            query = dict(request.query)
            limit = query.get("limit", "")
            return FilesRequest(
                protocol=self.name,
                operation="list",
                carries_tokens=False,
                after=query.get("after", ""),
                limit=int(limit) if limit.isdigit() and int(limit) > 0 else DEFAULT_LIMIT,
                descending=query.get("order", "desc") != "asc",
                purpose=query.get("purpose", ""),
            )
        return FilesRequest(
            protocol=self.name,
            operation=request.operation,
            file_id=request.params.get("file_id", ""),
            carries_tokens=False,
        )

    def encode(self, plan: ResponsePlan) -> Response:
        request = plan.request
        if not isinstance(request, FilesRequest):
            raise TypeError("a Files answer needs a Files request")
        headers = response_headers(plan.id)
        if request.upload is not None:
            return json_response(file_object(self._keep(request.upload)), headers)
        if request.operation == "list":
            return json_response(self._page(request), headers)
        stored = self.files.get(request.file_id)
        if stored is None:
            return self._missing(plan.id, "file", request.file_id)
        if request.operation == "content":
            return Response(
                status=200,
                headers=(("content-type", stored.content_type), *headers),
                body=stored.data,
            )
        if request.operation == "delete":
            self.files.drop(stored.id)
            return json_response({"id": stored.id, "object": "file", "deleted": True}, headers)
        return json_response(file_object(stored), headers)

    def error(
        self,
        kind: ErrorKind,
        message: str | None = None,
        status: int | None = None,
        retry_after: int | None = None,
    ) -> Response:
        return errors.error_response(kind, message, status, retry_after, request_id=token_hex())

    def reset(self) -> None:
        self.files.reset()

    def _keep(self, upload: Upload) -> StoredFile:
        """Keep an upload for as long as it asked to be kept."""
        expires_in = upload.expires_in
        if expires_in is None and upload.purpose == "batch":
            expires_in = BATCH_LIFETIME
        return self.files.put(
            upload.data,
            filename=upload.filename,
            content_type=upload.content_type,
            purpose=upload.purpose,
            expires_in=expires_in,
        )

    def _page(self, request: FilesRequest) -> dict[str, Any]:
        """One page of the list: oldest first, or newest first unless asked otherwise."""
        files = self.files.all()
        if request.purpose:
            files = [stored for stored in files if stored.purpose == request.purpose]
        if request.descending:
            files.reverse()
        if request.after:
            after = next((at for at, stored in enumerate(files) if stored.id == request.after), 0)
            files = files[after + 1 :]
        page, rest = files[: request.limit], files[request.limit :]
        return {
            "object": "list",
            "data": [file_object(stored) for stored in page],
            "has_more": bool(rest),
            "first_id": page[0].id if page else None,
            "last_id": page[-1].id if page else None,
        }

    def _missing(self, request_id: str, what: str, identifier: str) -> Response:
        return errors.error_response(
            ErrorKind.INVALID_REQUEST,
            f"Could not find the {what} with id '{identifier}'.",
            status=404,
            request_id=request_id,
        )

    def _read_upload(self, request: IncomingRequest) -> FilesRequest:
        """Read a multipart upload: its file, and what it is for."""
        if not formdata.is_form(request.header("content-type")):
            raise RefusedError(
                ErrorKind.INVALID_REQUEST,
                "upload a file as multipart/form-data, with a `file` part and a `purpose` field",
            )
        parts = request.form
        fields = formdata.fields(parts)
        file = formdata.named(parts, "file")
        purpose = fields.get("purpose", "")
        if file is None or not purpose:
            raise RefusedError(
                ErrorKind.INVALID_REQUEST, "an upload needs a `file` part and a `purpose` field"
            )
        if purpose not in PURPOSES:
            raise RefusedError(
                ErrorKind.INVALID_REQUEST, f"purpose must be one of: {', '.join(PURPOSES)}."
            )
        return FilesRequest(
            protocol=self.name,
            operation="upload",
            carries_tokens=False,
            upload=Upload(
                filename=file.filename or "unnamed",
                content_type=file.content_type or formdata.OCTET_STREAM,
                data=file.data,
                purpose=purpose,
                expires_in=_seconds(fields),
            ),
            body_markers=tuple(part.text for part in parts if not part.is_file),
        )


def _seconds(fields: Mapping[str, str]) -> int | None:
    """How long an upload keeps its file, from its `expires_after` policy.

    The policy comes as two fields, `expires_after[anchor]` and `expires_after[seconds]`, or
    as one JSON field `expires_after`. Its anchor has to be the file's creation.
    """
    if "expires_after" in fields:
        policy = jsonio.object_of(fields["expires_after"]) or {}
    else:
        policy = {
            "anchor": fields.get("expires_after[anchor]"),
            "seconds": _int(fields.get("expires_after[seconds]")),
        }
    if policy.get("anchor") != "created_at":
        return None
    seconds = policy.get("seconds")
    return seconds if isinstance(seconds, int) and seconds > 0 else None


def _int(raw: str | None) -> int | None:
    return int(raw) if raw is not None and raw.isdigit() else None
