"""OpenAI's official SDK as the client of the Videos API: an answer is right only if it parses.

The SDK marks `create`, `list`, `delete` and `download_content` deprecated, as the API itself
is scheduled to shut down. They are still what the SDK offers, so they are what is exercised.
"""

import io
import json
from typing import Any

import httpx
import pytest
from openai import APIStatusError, NotFoundError, OpenAI
from openai.types import Video, VideoDeleteResponse

from stuntllm.transports import samples

pytestmark = pytest.mark.filterwarnings("ignore:The Sora API is scheduled:DeprecationWarning")
"""The SDK's own notice on each of these calls, said once in the module's docstring."""

NO_TOKENS = {
    "input_tokens": 0,
    "output_tokens": 0,
    "cache_read_tokens": 0,
    "cache_write_tokens": 0,
    "reasoning_tokens": 0,
}


def directive(**fields: Any) -> str:
    return json.dumps(fields)


def create(client: OpenAI, prompt: str = "A cat walking", **options: Any) -> Video:
    return client.videos.create(
        model="sora-2",
        prompt=prompt,
        seconds="8",
        size="1280x720",
        input_reference=("reference.png", io.BytesIO(b"a reference image"), "image/png"),
        **options,
    )


def statuses(client: OpenAI, video_id: str, looks: int) -> list[str]:
    return [client.videos.retrieve(video_id).status for _ in range(looks)]


def logged(http: httpx.Client) -> list[dict[str, Any]]:
    return http.get("/stuntllm/requests").json()["requests"]


def test_a_video_is_created_asked_for_and_downloaded(openai_client: OpenAI) -> None:
    video = create(openai_client)
    assert video.id.startswith("video_")
    assert (video.object, video.status, video.progress) == ("video", "queued", 0)
    assert (video.model, video.seconds, video.size) == ("sora-2", "8", "1280x720")
    assert video.prompt == "A cat walking"
    assert (video.completed_at, video.error, video.expires_at) == (None, None, None)
    done = openai_client.videos.retrieve(video.id)
    assert (done.status, done.progress, done.completed_at is not None) == ("completed", 100, True)
    for variant in ("video", "thumbnail", "spritesheet"):
        content = openai_client.videos.download_content(video.id, variant=variant)  # type: ignore[arg-type]
        assert content.content == samples.video(variant).data
    first = openai_client.videos.download_content(video.id).content
    assert first[:8] == samples.video().data[:8]


def test_the_sdk_polling_helper_sees_what_a_directive_in_the_header_says(server_url: str) -> None:
    """The SDK's `create_and_poll` asks until the video is completed or failed: a directive in
    the client's headers sets the course on every request, and asking again for the course a
    video already has does not restart it."""
    client = OpenAI(
        base_url=f"{server_url}/v1",
        api_key="stuntllm-test-key",
        max_retries=0,
        default_headers={"x-stuntllm": directive(job="pending", polls=3)},
    )
    try:
        video = client.videos.create_and_poll(prompt="A cat walking", poll_interval_ms=0)
    finally:
        client.close()
    assert (video.status, video.progress) == ("completed", 100)


def test_a_failed_video_says_why(openai_client: OpenAI) -> None:
    video = create(
        openai_client, extra_headers={"x-stuntllm": directive(job="fail", job_error="No.")}
    )
    assert video.status == "queued"
    failed = openai_client.videos.retrieve(video.id)
    assert failed.status == "failed"
    assert (failed.error.code, failed.error.message) == ("video_generation_failed", "No.")
    assert failed.completed_at is None


def test_a_marker_in_the_prompt_sets_the_course_and_is_not_repeated(openai_client: OpenAI) -> None:
    video = create(
        openai_client, prompt='A cat walking [[stuntllm:{"job": "pending", "polls": 1}]]'
    )
    assert video.prompt == "A cat walking "
    assert statuses(openai_client, video.id, 3) == ["in_progress", "completed", "completed"]


def test_a_directive_on_one_request_decides_what_that_request_finds(openai_client: OpenAI) -> None:
    video = create(openai_client, extra_headers={"x-stuntllm": directive(job="pending", polls=50)})
    assert statuses(openai_client, video.id, 3) == ["in_progress"] * 3
    done = openai_client.videos.retrieve(
        video.id, extra_headers={"x-stuntllm": directive(job="complete")}
    )
    assert done.status == "completed"


def test_videos_are_listed_paged_and_deleted(openai_client: OpenAI) -> None:
    first = create(openai_client, "A cat walking")
    second = create(openai_client, "A dog running")
    page = openai_client.videos.list(order="asc")
    assert [item.id for item in page.data] == [first.id, second.id]
    assert (page.has_more, page.first_id, page.last_id) == (False, first.id, second.id)
    newest = openai_client.videos.list()
    assert [item.prompt for item in newest.data] == ["A dog running", "A cat walking"]
    # A page that is not the last one says which video the next page starts after.
    short = openai_client.videos.list(order="asc", limit=1)
    assert ([item.id for item in short.data], short.has_more) == ([first.id], True)
    assert short.next_page_info().params["after"] == first.id  # type: ignore[union-attr]
    rest = openai_client.videos.list(order="asc", limit=1, after=first.id)
    assert ([item.id for item in rest.data], rest.has_more) == ([second.id], False)


def test_a_video_is_deleted_and_gone(openai_client: OpenAI) -> None:
    video = create(openai_client)
    deleted = openai_client.videos.delete(video.id)
    assert isinstance(deleted, VideoDeleteResponse)
    assert (deleted.id, deleted.object, deleted.deleted) == (video.id, "video.deleted", True)
    assert deleted.model_dump() == {
        "id": video.id,
        "object": "video.deleted",
        "deleted": True,
    }
    with pytest.raises(NotFoundError) as caught:
        openai_client.videos.retrieve(video.id)
    assert caught.value.status_code == 404
    assert [item.id for item in openai_client.videos.list().data] == []


def test_a_download_before_the_video_is_completed_is_refused(server_url: str) -> None:
    client = OpenAI(
        base_url=f"{server_url}/v1",
        api_key="stuntllm-test-key",
        max_retries=0,
        default_headers={"x-stuntllm": directive(job="pending", polls=50)},
    )
    try:
        video = client.videos.create(prompt="A cat walking")
        with pytest.raises(APIStatusError) as caught:
            client.videos.download_content(video.id)
    finally:
        client.close()
    assert caught.value.status_code == 404
    assert video.id in str(caught.value)


def test_the_request_that_finds_a_video_completed_is_logged_in_its_seconds(
    openai_client: OpenAI, http: httpx.Client
) -> None:
    """A video is metered in its seconds, on the request whose answer first finds it
    completed; the requests after it, and a download, carry nothing."""
    video = create(openai_client)
    assert logged(http)[-1]["usage"] is None
    assert openai_client.videos.retrieve(video.id).status == "completed"
    assert logged(http)[-1]["usage"] == {**NO_TOKENS, "seconds": 8}
    assert openai_client.videos.retrieve(video.id).status == "completed"
    openai_client.videos.download_content(video.id)
    assert [entry["usage"] for entry in logged(http)[-2:]] == [None, None]
    assert isinstance(video, Video)
