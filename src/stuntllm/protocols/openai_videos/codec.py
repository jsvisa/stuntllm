"""OpenAI Videos: `/v1/videos` — create, retrieve, list, delete and download content.

A video is made from a prompt in a multipart request and is ready later, so it is a job in the
sense of `core.jobs`. The answer to the request that creates it says queued. A status request, a
download and a list each ask about videos, and what they find depends on the job's state and on
how many requests have asked before: with no directive a video is completed on the first
request that asks, and a directive on any request that names it, or in the prompt itself, sets
its course.

A completed video is a small fixed sample file, whatever the prompt said; its thumbnail and its
spritesheet are fixed samples too. A video is metered in its seconds: the request whose answer
first finds it completed is logged with that many seconds of media, and no request after it.

A video is kept until it is deleted or the mock is reset: nothing here expires.
"""

from __future__ import annotations

from importlib import resources
from typing import Any, ClassVar

from pydantic import BaseModel

from stuntllm.core import formdata, models
from stuntllm.core.directives import Directive, without_markers
from stuntllm.core.faults import ErrorKind
from stuntllm.core.jobs import Job, JobBoard, JobState
from stuntllm.core.plan import RequestDescription, ResponsePlan, token_hex
from stuntllm.core.response import Response
from stuntllm.protocols.base import Codec, IncomingRequest, RefusedError, Route, json_response
from stuntllm.protocols.openai_compat import errors
from stuntllm.protocols.openai_compat.http import response_headers

KIND = "video"
"""What sort of job a video is on the board."""

SECONDS = (4, 8, 12)
"""How long a video may be, as the SDK's model lists the choices."""
SIZES = ("720x1280", "1280x720", "1024x1792", "1792x1024")
"""A video's width and height, as the SDK's model lists the choices."""

DEFAULT_MODEL = "sora-2"
DEFAULT_SECONDS = 4
DEFAULT_SIZE = "720x1280"
"""What a create request gets when it names no model, no length and no size."""

DEFAULT_LIMIT = 10
"""How many videos a page of the list holds unless more are asked for."""

VARIANTS: dict[str, tuple[str, str]] = {
    "video": ("video.mp4", "video/mp4"),
    "thumbnail": ("thumbnail.jpg", "image/jpeg"),
    "spritesheet": ("spritesheet.jpg", "image/jpeg"),
}
"""What a download hands out for each of its variants: the sample file and its content type."""

STATUSES: dict[JobState, str] = {
    JobState.IN_PROGRESS: "in_progress",
    JobState.CANCELLING: "in_progress",
    JobState.COMPLETED: "completed",
    JobState.FAILED: "failed",
    JobState.EXPIRED: "failed",
    JobState.CANCELLED: "failed",
}
"""The `status` of a video in each state of its job, once a request has asked about it. A
video nobody has asked about yet is queued."""

FAILED_CODES: dict[JobState, str] = {
    JobState.FAILED: "video_generation_failed",
    JobState.EXPIRED: "video_expired",
    JobState.CANCELLED: "video_cancelled",
}
"""The `error.code` of a video that did not complete, by how it ended."""

FAILED_MESSAGES: dict[JobState, str] = {
    JobState.FAILED: "The video could not be generated.",
    JobState.EXPIRED: "The video did not finish in the time it was given.",
    JobState.CANCELLED: "The video was cancelled.",
}
"""What a failed video says when the test gave it no text."""


class Create(BaseModel):
    """What a create request asked for, as the Video object repeats it."""

    model_config = models.STRICT

    prompt: str
    model: str
    seconds: int
    size: str


class VideoRequest(RequestDescription):
    """A request to the Videos API, with what its answer needs."""

    video_id: str = ""
    create: Create | None = None
    after: str = ""
    limit: int = DEFAULT_LIMIT
    ascending: bool = False
    variant: str = "video"


def video_id() -> str:
    """A video's id: `video_` and twenty-four hex characters."""
    return f"video_{token_hex()[:24]}"


def media(variant: str) -> bytes:
    """The sample file a download of `variant` hands out."""
    folder = resources.files("stuntllm.protocols.openai_videos") / "media"
    with (folder / VARIANTS[variant][0]).open("rb") as source:
        return source.read()


def status_of(job: Job) -> str:
    """A video's status: queued until a request asks, then its state's word for it."""
    return STATUSES[job.state] if job.looks else "queued"


def video_object(job: Job) -> dict[str, Any]:
    """A video as the API describes it: in the answer to a create, a status request and a list.

    A member the video has nothing to say for is left out.
    """
    source: Create = job.payload
    status = status_of(job)
    fields: dict[str, Any] = {
        "id": job.id,
        "object": "video",
        "created_at": job.created_at,
        "completed_at": job.since(JobState.COMPLETED),
        "model": source.model,
        "prompt": source.prompt,
        "seconds": str(source.seconds),
        "size": source.size,
        "status": status,
        "progress": _progress(job, status),
        "error": _error(job),
    }
    return {key: value for key, value in fields.items() if value is not None}


def _progress(job: Job, status: str) -> int:
    """How far a video is, as a percentage: nothing while queued, all of it when completed,
    and a step further for each request that finds it in progress."""
    if status == "completed":
        return 100
    if status == "queued":
        return 0
    return min(90, 25 * job.looks)


def _error(job: Job) -> dict[str, str] | None:
    if job.state not in FAILED_CODES:
        return None
    return {
        "code": FAILED_CODES[job.state],
        "message": job.error or FAILED_MESSAGES[job.state],
    }


class OpenAIVideosCodec(Codec):
    """OpenAI's Videos API: multipart in, Video objects and a file out."""

    name: ClassVar[str] = "openai_videos"

    def __init__(self, jobs: JobBoard | None = None) -> None:
        """`jobs` is where the videos are kept as jobs."""
        self.jobs = jobs if jobs is not None else JobBoard(token=video_id)

    def routes(self) -> tuple[Route, ...]:
        return (
            Route("POST", "/v1/videos", "create"),
            Route("GET", "/v1/videos", "list"),
            Route("GET", "/v1/videos/{video_id}", "retrieve"),
            Route("DELETE", "/v1/videos/{video_id}", "delete"),
            Route("GET", "/v1/videos/{video_id}/content", "download"),
            Route("POST", "/videos", "create"),
            Route("GET", "/videos", "list"),
            Route("GET", "/videos/{video_id}", "retrieve"),
            Route("DELETE", "/videos/{video_id}", "delete"),
            Route("GET", "/videos/{video_id}/content", "download"),
        )

    def parse(self, request: IncomingRequest) -> RequestDescription:
        if request.operation == "create":
            return self._read_create(request)
        query = dict(request.query)
        if request.operation == "list":
            limit = query.get("limit", "")
            return VideoRequest(
                protocol=self.name,
                operation="list",
                carries_tokens=False,
                after=query.get("after", ""),
                limit=int(limit) if limit.isdigit() and int(limit) > 0 else DEFAULT_LIMIT,
                ascending=query.get("order") == "asc",
            )
        variant = query.get("variant") or "video"
        if variant not in VARIANTS:
            raise RefusedError(
                ErrorKind.INVALID_REQUEST, f"variant must be one of: {', '.join(VARIANTS)}."
            )
        return VideoRequest(
            protocol=self.name,
            operation=request.operation,
            carries_tokens=False,
            video_id=request.params.get("video_id", ""),
            variant=variant,
        )

    def settle(self, request: RequestDescription, directive: Directive) -> RequestDescription:
        """The videos this request asks for move with the directive in hand, and the request
        carries the seconds of those that complete on it."""
        if not isinstance(request, VideoRequest) or request.create is not None:
            return request
        if request.operation == "delete":
            # A delete asks nothing about the video, so it moves nothing.
            return request
        if request.operation == "list":
            asked = self.jobs.all(KIND)
        else:
            found = self.jobs.get(request.video_id)
            asked = [found] if found is not None and found.kind == KIND else []
        rendering = [job for job in asked if not job.ended]
        for job in asked:
            self.jobs.look(job, directive)
        seconds = sum(job.payload.seconds for job in rendering if job.state is JobState.COMPLETED)
        return request.model_copy(update={"seconds": seconds}) if seconds else request

    def encode(self, plan: ResponsePlan) -> Response:
        request = plan.request
        if not isinstance(request, VideoRequest):
            raise TypeError("a Videos answer needs a Videos request")
        headers = response_headers(plan.id)
        if request.create is not None:
            job = self.jobs.create(KIND, payload=request.create, directive=plan.directive)
            return json_response(video_object(job), headers)
        if request.operation == "list":
            return json_response(self._page(request), headers)
        found = self.jobs.get(request.video_id)
        if found is None or found.kind != KIND:
            return self._missing(plan.id, request.video_id)
        if request.operation == "delete":
            self.jobs.drop(found.id)
            return json_response(
                {"id": found.id, "object": "video.deleted", "deleted": True}, headers
            )
        if request.operation == "download":
            return self._download(found, request, plan.id)
        return json_response(video_object(found), headers)

    def error(
        self,
        kind: ErrorKind,
        message: str | None = None,
        status: int | None = None,
        retry_after: int | None = None,
    ) -> Response:
        return errors.error_response(kind, message, status, retry_after, request_id=token_hex())

    def reset(self) -> None:
        self.jobs.reset()

    def _page(self, request: VideoRequest) -> dict[str, Any]:
        """One page of the videos: the newest first unless ascending order is asked for."""
        videos = self.jobs.all(KIND)
        if not request.ascending:
            videos.reverse()
        if request.after:
            after = next((at for at, job in enumerate(videos) if job.id == request.after), -1)
            videos = videos[after + 1 :]
        page, rest = videos[: request.limit], videos[request.limit :]
        return {
            "object": "list",
            "data": [video_object(job) for job in page],
            "has_more": bool(rest),
            "first_id": page[0].id if page else None,
            "last_id": page[-1].id if page else None,
        }

    def _download(self, job: Job, request: VideoRequest, request_id: str) -> Response:
        """The sample file of a completed video; a video that is not completed has none."""
        if job.state is not JobState.COMPLETED:
            return errors.error_response(
                ErrorKind.INVALID_REQUEST,
                f"The video with id '{job.id}' is not ready to download: its status is "
                f"{status_of(job)}.",
                status=404,
                request_id=request_id,
            )
        return Response(
            status=200,
            headers=(("content-type", VARIANTS[request.variant][1]), *response_headers(request_id)),
            body=media(request.variant),
        )

    def _missing(self, request_id: str, identifier: str) -> Response:
        return errors.error_response(
            ErrorKind.INVALID_REQUEST,
            f"Could not find the video with id '{identifier}'.",
            status=404,
            request_id=request_id,
        )

    def _read_create(self, request: IncomingRequest) -> RequestDescription:
        """Read the request that creates a video: its prompt, and what else it names."""
        if not formdata.is_form(request.header("content-type")):
            raise RefusedError(
                ErrorKind.INVALID_REQUEST,
                "create a video with a multipart/form-data request that carries a `prompt`",
            )
        parts = request.form
        fields = formdata.fields(parts)
        prompt = fields.get("prompt", "")
        if not prompt:
            raise RefusedError(ErrorKind.INVALID_REQUEST, "a `prompt` is required")
        seconds = fields.get("seconds") or str(DEFAULT_SECONDS)
        if seconds not in ("4", "8", "12"):
            raise RefusedError(
                ErrorKind.INVALID_REQUEST,
                f"seconds must be one of: {', '.join(map(str, SECONDS))}.",
            )
        size = fields.get("size") or DEFAULT_SIZE
        if size not in SIZES:
            raise RefusedError(
                ErrorKind.INVALID_REQUEST, f"size must be one of: {', '.join(SIZES)}."
            )
        model = fields.get("model") or DEFAULT_MODEL
        return VideoRequest(
            protocol=self.name,
            operation="create",
            model=model,
            carries_tokens=False,
            create=Create(
                prompt=without_markers(prompt), model=model, seconds=int(seconds), size=size
            ),
            body_markers=tuple(part.text for part in parts if not part.is_file),
        )
