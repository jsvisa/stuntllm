"""openai_videos.codec: videos read, moved and written, without a server."""

import json
from typing import Any

import pytest

from stuntllm.core.directives import resolve_directive
from stuntllm.core.faults import ErrorKind
from stuntllm.core.jobs import JobBoard
from stuntllm.core.plan import ResponsePlan, build_plan
from stuntllm.core.response import Response
from stuntllm.protocols.base import IncomingRequest, RefusedError
from stuntllm.protocols.openai_videos.codec import DEFAULT_LIMIT, OpenAIVideosCodec, VideoRequest
from stuntllm.tests.helpers import counter
from stuntllm.transports import samples

NOW = 1_700_000_000
BOUNDARY = "stuntllm9f3b2c1d4e5a"
FORM = f"multipart/form-data; boundary={BOUNDARY}"
NO_USAGE = {
    "input_tokens": 0,
    "output_tokens": 0,
    "cache_read_tokens": 0,
    "cache_write_tokens": 0,
    "reasoning_tokens": 0,
}


class Clock:
    def __init__(self, now: int = NOW) -> None:
        self.now = now

    def __call__(self) -> float:
        return float(self.now)


def make() -> tuple[OpenAIVideosCodec, Clock]:
    """A codec whose clock stands still and whose ids count: video_…001, video_…002."""
    clock = Clock()
    numbers = iter(range(1, 1000))
    board = JobBoard(clock=clock, wall=clock, token=lambda: f"video_{next(numbers):024x}")
    return OpenAIVideosCodec(board), clock


CODEC, _ = make()


def multipart(fields: dict[str, str], file: tuple[str, str, bytes, str] | None = None) -> bytes:
    """A multipart body as the SDK sends it: text fields, and one file part when there is one."""
    head = [
        f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
        for name, value in fields.items()
    ]
    if file is not None:
        name, filename, _content, content_type = file
        head.append(
            f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="{name}"; '
            f'filename="{filename}"\r\nContent-Type: {content_type}\r\n\r\n'
        )
    body = "".join(head).encode() + (file[2] + b"\r\n" if file is not None else b"")
    return body + f"--{BOUNDARY}--".encode()


def incoming(
    operation: str,
    body: bytes = b"",
    *,
    video_id: str = "",
    headers: tuple[tuple[str, str], ...] = (("content-type", FORM),),
    **query: str,
) -> IncomingRequest:
    """A request to one operation, as the codec sees it once routed."""
    route = next(
        item
        for item in CODEC.routes()
        if item.operation == operation and item.path.startswith("/v1/")
    )
    params = {"video_id": video_id} if video_id else {}
    return IncomingRequest(
        route.method, route.path, operation, params, tuple(query.items()), headers, body
    )


def served(
    codec: OpenAIVideosCodec,
    request: IncomingRequest,
    header: str | None = None,
    **query: str,
) -> tuple[Response, ResponsePlan]:
    """What the server does with one request: parse, find the directive, settle, plan, encode."""
    described = codec.parse(request)
    resolved = resolve_directive(
        body=described.body_markers,
        query=tuple(query.items()),
        headers=(("x-stuntllm", header),) if header is not None else (),
    )
    plan = build_plan(
        resolved.directive,
        codec.settle(described, resolved.directive),
        channel=resolved.channel,
        token=counter(),
        now=NOW,
    )
    return codec.encode(plan), plan


def body_of(response: Response) -> dict[str, Any]:
    return json.loads(response.body)  # type: ignore[no-any-return]


def logged(plan: ResponsePlan) -> dict[str, Any] | None:
    """What the request log keeps for a plan: its usage when the answer is metered in tokens
    or in seconds, and nothing when it is not."""
    metered = plan.request.carries_tokens or plan.request.seconds > 0
    return plan.usage.to_json() if metered else None


def create(codec: OpenAIVideosCodec, header: str | None = None, **fields: str) -> dict[str, Any]:
    form = {"prompt": "A cat walking", **fields}
    return body_of(served(codec, incoming("create", multipart(form)), header)[0])


def look_up(codec: OpenAIVideosCodec, video: dict[str, Any], header: str | None = None) -> Response:
    return served(codec, incoming("retrieve", video_id=video["id"]), header)[0]


def statuses(codec: OpenAIVideosCodec, video: dict[str, Any], looks: int) -> list[str]:
    return [body_of(look_up(codec, video))["status"] for _ in range(looks)]


def listed(codec: OpenAIVideosCodec, **query: str) -> list[dict[str, Any]]:
    return body_of(served(codec, incoming("list", headers=(), **query))[0])["data"]


# --- routes and parsing ---


def test_routes() -> None:
    assert [(route.method, route.path) for route in CODEC.routes() if route.path[1:4] == "v1/"] == [
        ("POST", "/v1/videos"),
        ("GET", "/v1/videos"),
        ("GET", "/v1/videos/{video_id}"),
        ("DELETE", "/v1/videos/{video_id}"),
        ("GET", "/v1/videos/{video_id}/content"),
    ]
    assert CODEC.name == "openai_videos"


def test_a_create_is_read_from_its_form() -> None:
    described = CODEC.parse(
        incoming(
            "create",
            multipart(
                {
                    "prompt": "A cat walking",
                    "model": "sora-2-pro",
                    "seconds": "8",
                    "size": "1280x720",
                },
                ("input_reference", "upload", b"a reference image", "image/png"),
            ),
        )
    )
    assert isinstance(described, VideoRequest)
    assert described.create is not None
    assert described.create.model_dump() == {
        "prompt": "A cat walking",
        "model": "sora-2-pro",
        "seconds": 8,
        "size": "1280x720",
    }
    assert (described.model, described.carries_tokens) == ("sora-2-pro", False)
    # The reference upload is not read, and a marker may sit in any text field.
    assert described.body_markers == ("A cat walking", "sora-2-pro", "8", "1280x720")


def test_a_create_gets_the_defaults_and_loses_its_marker() -> None:
    described = CODEC.parse(
        incoming("create", multipart({"prompt": "A cat [[stuntllm:job=fail]]"}))
    )
    assert isinstance(described, VideoRequest)
    assert described.create is not None
    assert (described.create.model, described.create.seconds, described.create.size) == (
        "sora-2",
        4,
        "720x1280",
    )
    assert described.create.prompt == "A cat "
    assert described.body_markers == ("A cat [[stuntllm:job=fail]]",)


def test_a_create_that_cannot_be_read_is_refused() -> None:
    with pytest.raises(RefusedError, match="multipart/form-data"):
        CODEC.parse(
            incoming(
                "create", b'{"prompt": "a cat"}', headers=(("content-type", "application/json"),)
            )
        )
    for fields, message in (
        ({"seconds": "8"}, "a `prompt` is required"),
        ({"prompt": "a cat", "seconds": "5"}, "seconds must be one of: 4, 8, 12"),
        ({"prompt": "a cat", "size": "640x480"}, "size must be one of:"),
    ):
        with pytest.raises(RefusedError, match=message) as caught:
            CODEC.parse(incoming("create", multipart(fields)))
        assert caught.value.kind is ErrorKind.INVALID_REQUEST
    with pytest.raises(RefusedError, match="variant must be one of: video, thumbnail, spritesheet"):
        CODEC.parse(incoming("download", video_id="video_x", headers=(), variant="poster"))


def test_a_list_is_read_into_its_page() -> None:
    described = CODEC.parse(incoming("list", headers=(), after="video_1", limit="3", order="asc"))
    assert isinstance(described, VideoRequest)
    assert (described.after, described.limit, described.ascending) == ("video_1", 3, True)
    plain = CODEC.parse(incoming("list", headers=(), limit="0"))
    assert isinstance(plain, VideoRequest)
    assert (plain.after, plain.limit, plain.ascending) == ("", DEFAULT_LIMIT, False)


# --- one video: the states a client sees, in order ---


def test_a_video_is_queued_then_completed_on_the_first_request_that_asks() -> None:
    codec, _ = make()
    response, _ = served(
        codec,
        incoming(
            "create", multipart({"prompt": "A cat walking", "seconds": "8", "size": "1280x720"})
        ),
    )
    video = body_of(response)
    assert video == {
        "id": f"video_{1:024x}",
        "object": "video",
        "created_at": NOW,
        "model": "sora-2",
        "prompt": "A cat walking",
        "seconds": "8",
        "size": "1280x720",
        "status": "queued",
        "progress": 0,
    }
    assert [name for name, _ in response.headers][:4] == [
        "content-type",
        "x-request-id",
        "openai-processing-ms",
        "x-ratelimit-limit-requests",
    ]
    # The request that finds the video completed is the one its seconds are logged on.
    response, plan = served(codec, incoming("retrieve", video_id=video["id"]))
    assert body_of(response) == {
        **video,
        "completed_at": NOW,
        "status": "completed",
        "progress": 100,
    }
    assert (plan.request.seconds, plan.request.carries_tokens) == (8, False)
    assert logged(plan) == {**NO_USAGE, "seconds": 8}
    # A request after it finds the same video and carries nothing.
    _, plan = served(codec, incoming("retrieve", video_id=video["id"]))
    assert (plan.request.seconds, logged(plan)) == (0, None)
    # So does the request that creates a video.
    _, plan = served(codec, incoming("create", multipart({"prompt": "a dog"})))
    assert (plan.request.seconds, logged(plan)) == (0, None)


def test_pending_keeps_a_video_in_progress_for_the_polls_asked() -> None:
    codec, _ = make()
    video = create(codec, "job=pending, polls=2")
    assert [body_of(look_up(codec, video))["status"] for _ in range(4)] == [
        "in_progress",
        "in_progress",
        "completed",
        "completed",
    ]
    # So does a directive on a status request.
    codec, _ = make()
    video = create(codec)
    running = body_of(look_up(codec, video, "job=pending, polls=2"))
    assert (running["status"], running["progress"], "completed_at" in running) == (
        "in_progress",
        25,
        False,
    )
    assert statuses(codec, video, 2) == ["in_progress", "completed"]


def test_a_directive_on_a_status_request_decides_what_it_finds() -> None:
    codec, _ = make()
    video = create(codec, "job=pending, polls=50")
    assert statuses(codec, video, 3) == ["in_progress"] * 3
    assert body_of(look_up(codec, video, "job=complete"))["status"] == "completed"
    # Asking for the course the video already has does not restart its polls.
    codec, _ = make()
    video = create(codec, "job=pending, polls=2")
    assert [body_of(look_up(codec, video, "job=pending, polls=2"))["status"] for _ in range(3)] == [
        "in_progress",
        "in_progress",
        "completed",
    ]


def test_pending_ms_holds_a_video_until_its_time_has_come() -> None:
    codec, clock = make()
    video = create(codec, "job=pending, pending_ms=5000")
    assert statuses(codec, video, 3) == ["in_progress"] * 3
    clock.now += 5
    assert statuses(codec, video, 2) == ["completed"] * 2


def test_a_marker_in_the_prompt_sets_the_course() -> None:
    codec, _ = make()
    video = create(codec, prompt='A cat walking [[stuntllm:{"job": "pending", "polls": 2}]]')
    assert video["prompt"] == "A cat walking "
    assert statuses(codec, video, 3) == ["in_progress", "in_progress", "completed"]
    # A marker in the prompt wins over a directive in a header.
    codec, _ = make()
    video = create(codec, "job=complete", prompt="A cat walking [[stuntllm:job=fail]]")
    failed = body_of(look_up(codec, video))
    assert failed["status"] == "failed"
    assert failed["prompt"] == "A cat walking "


def test_a_video_that_did_not_complete_says_how_it_ended() -> None:
    codec, _ = make()
    video = create(codec, "job=fail, job_error=The prompt was refused.")
    failed = body_of(look_up(codec, video))
    assert (failed["status"], failed["error"]) == (
        "failed",
        {"code": "video_generation_failed", "message": "The prompt was refused."},
    )
    assert "completed_at" not in failed
    video = create(codec, "job=fail")
    assert body_of(look_up(codec, video))["error"]["message"] == "The video could not be generated."
    video = create(codec, "job=expire")
    assert (
        body_of(look_up(codec, video))["status"],
        body_of(look_up(codec, video))["error"]["code"],
    ) == (
        "failed",
        "video_expired",
    )


def test_a_download_hands_out_the_sample_file_of_a_completed_video() -> None:
    codec, _ = make()
    video = create(codec)
    pending = served(
        codec, incoming("download", video_id=video["id"], headers=()), "job=pending, polls=5"
    )
    assert pending[0].status == 404
    assert body_of(pending[0])["error"]["message"] == (
        f"The video with id '{video['id']}' is not ready to download: its status is in_progress."
    )
    served(codec, incoming("retrieve", video_id=video["id"]), "job=complete")
    for variant, content_type in (
        ("video", "video/mp4"),
        ("thumbnail", "image/jpeg"),
        ("spritesheet", "image/jpeg"),
    ):
        response, plan = served(
            codec, incoming("download", video_id=video["id"], headers=(), variant=variant)
        )
        assert (response.status, response.headers[0]) == (200, ("content-type", content_type))
        assert response.body == samples.video(variant).data
        assert len(response.body) > 100
        assert plan.request.seconds == 0
    # The request that finds a video complete by asking for its content carries its seconds.
    codec, _ = make()
    video = create(codec)
    _, plan = served(codec, incoming("download", video_id=video["id"], headers=()))
    assert logged(plan) == {**NO_USAGE, "seconds": 4}


def test_a_video_the_mock_never_made_is_not_found() -> None:
    for operation in ("retrieve", "delete", "download"):
        response = served(CODEC, incoming(operation, video_id="video_none", headers=()))[0]
        assert response.status == 404, operation
        assert body_of(response)["error"] == {
            "message": "Could not find the video with id 'video_none'.",
            "type": "invalid_request_error",
            "param": None,
            "code": None,
        }


def test_a_video_is_deleted_and_gone() -> None:
    codec, _ = make()
    video = create(codec)
    response, plan = served(codec, incoming("delete", video_id=video["id"], headers=()))
    assert body_of(response) == {"id": video["id"], "object": "video.deleted", "deleted": True}
    # A video nobody has asked about is deleted without being made completed and counted.
    assert (logged(plan), len(codec.jobs)) == (None, 0)
    assert look_up(codec, video).status == 404
    assert served(codec, incoming("delete", video_id=video["id"], headers=()))[0].status == 404
    assert len(codec.jobs) == 0


# --- the list ---


def test_the_list_is_newest_first_and_pages_from_the_video_named() -> None:
    codec, _ = make()
    made = [create(codec, prompt=f"prompt {number}")["id"] for number in range(3)]
    page = body_of(served(codec, incoming("list", headers=()))[0])
    assert [item["id"] for item in page["data"]] == made[::-1]
    assert (page["object"], page["has_more"], page["first_id"], page["last_id"]) == (
        "list",
        False,
        made[-1],
        made[0],
    )
    page = body_of(served(codec, incoming("list", headers=(), after=made[-1]))[0])
    assert [item["id"] for item in page["data"]] == made[1::-1]
    page = body_of(served(codec, incoming("list", headers=(), order="asc", limit="2"))[0])
    assert [item["id"] for item in page["data"]] == made[:2]
    assert page["has_more"] is True
    assert [item["prompt"] for item in listed(codec, order="asc")] == [
        "prompt 0",
        "prompt 1",
        "prompt 2",
    ]
    assert body_of(served(CODEC, incoming("list", headers=()))[0]) == {
        "object": "list",
        "data": [],
        "has_more": False,
        "first_id": None,
        "last_id": None,
    }


def test_the_list_asks_about_every_video() -> None:
    """A list is a status request for each video it shows: what it finds moves them, and a
    video completing on it is logged on it."""
    codec, _ = make()
    create(codec, "job=pending, polls=50")
    create(codec)
    assert [item["status"] for item in listed(codec, order="asc")] == ["in_progress", "completed"]
    _, plan = served(codec, incoming("list", headers=()))
    assert (plan.request.seconds, logged(plan)) == (0, None)
    codec, _ = make()
    first = create(codec, seconds="8")
    second = create(codec, seconds="12")
    _, plan = served(codec, incoming("list", headers=()), "job=complete")
    assert (plan.request.seconds, logged(plan)) == (20, {**NO_USAGE, "seconds": 20})
    assert [item["status"] for item in listed(codec)] == ["completed", "completed"]
    assert [item["id"] for item in listed(codec, order="asc")] == [first["id"], second["id"]]


def test_reset_forgets_every_video() -> None:
    codec, _ = make()
    create(codec)
    assert len(codec.jobs) == 1
    codec.reset()
    assert (len(codec.jobs), listed(codec)) == (0, [])


# --- errors ---


def test_errors_are_in_openais_format() -> None:
    limited = CODEC.error(ErrorKind.RATE_LIMIT, retry_after=7)
    assert (limited.status, dict(limited.headers)["retry-after"]) == (429, "7")
    assert body_of(limited)["error"]["type"] == "requests"
    assert CODEC.error(ErrorKind.UNAUTHORIZED).status == 401
