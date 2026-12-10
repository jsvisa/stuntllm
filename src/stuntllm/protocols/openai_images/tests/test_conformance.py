"""OpenAI's official SDK as the client: an answer is right only if the SDK parses it."""

from __future__ import annotations

import base64
import io
import json
from typing import Any

import httpx
import openai
import pytest
from openai import OpenAI

from stuntllm.transports import samples

MODEL = "gpt-image-1"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def marker(**directive: Any) -> str:
    return "[[stuntllm:" + json.dumps(directive) + "]]"


def prompt(**directive: Any) -> str:
    return f"a shy robot {marker(**directive)}"


def picture() -> io.BufferedReader:
    """An uploaded picture: the mock's own, under a name that says what it is."""
    uploaded = io.BytesIO(samples.image().data)
    uploaded.name = "robot.png"  # type: ignore[attr-defined]
    return uploaded  # type: ignore[return-value]


def test_a_generation_carries_a_real_png_and_its_usage(openai_client: OpenAI) -> None:
    result = openai_client.images.generate(
        model=MODEL, prompt=prompt(input=169, output=1056, reasoning=96), size="1024x1024"
    )
    assert base64.b64decode(result.data[0].b64_json or "").startswith(PNG_MAGIC)
    assert result.created
    assert result.output_format == "png"
    assert (result.size, result.quality, result.background) == ("1024x1024", "auto", "auto")
    assert result.usage is not None
    usage = result.usage
    assert (usage.input_tokens, usage.output_tokens, usage.total_tokens) == (169, 1056, 1225)
    assert usage.input_tokens_details.image_tokens == 0
    assert usage.input_tokens_details.text_tokens == 169
    assert usage.output_tokens_details is not None
    assert (usage.output_tokens_details.image_tokens, usage.output_tokens_details.text_tokens) == (
        960,
        96,
    )


def test_the_image_tokens_of_an_edit_are_reported_apart(openai_client: OpenAI) -> None:
    result = openai_client.images.edit(
        model=MODEL,
        image=picture(),
        prompt=prompt(input=3405, output=1056, image_tokens=3122),
    )
    usage = result.usage
    assert usage is not None
    assert usage.input_tokens_details.image_tokens == 3122
    assert usage.input_tokens_details.text_tokens == 283


def test_how_many_images_come_back(openai_client: OpenAI) -> None:
    three = openai_client.images.generate(model=MODEL, prompt=prompt(images=3))
    assert len(three.data or []) == 3
    assert all(image.b64_json for image in three.data or [])
    assert all(image.url is None for image in three.data or [])
    two = openai_client.images.generate(model=MODEL, prompt=prompt(images=3), n=2)
    assert len(two.data or []) == 2


def test_the_output_format_names_the_file(openai_client: OpenAI) -> None:
    webp = openai_client.images.generate(model=MODEL, prompt=prompt(), output_format="webp")
    carried = base64.b64decode(webp.data[0].b64_json or "")
    assert webp.output_format == "webp"
    assert carried[:4] == b"RIFF"
    assert carried[8:12] == b"WEBP"
    jpeg = openai_client.images.generate(model=MODEL, prompt=prompt(), output_format="jpeg")
    assert base64.b64decode(jpeg.data[0].b64_json or "").startswith(b"\xff\xd8\xff")


def test_an_older_model_answers_by_url_and_the_mock_serves_the_file(
    openai_client: OpenAI, http: httpx.Client
) -> None:
    result = openai_client.images.generate(
        model="dall-e-3", prompt=prompt(), response_format="url", n=1
    )
    url = result.data[0].url if result.data else None
    assert url is not None
    assert url.startswith("http://")
    served = http.get(url)
    assert served.status_code == 200
    assert served.headers["content-type"] == "image/png"
    assert served.content.startswith(PNG_MAGIC)


def test_an_edit_uploads_its_picture_and_the_log_keeps_no_byte_of_it(
    openai_client: OpenAI, http: httpx.Client
) -> None:
    openai_client.images.edit(model=MODEL, image=picture(), prompt=prompt(tag="edit"))
    text = http.get("/stuntllm/requests").text
    entry = http.get("/stuntllm/requests", params={"tag": "edit"}).json()["requests"][0]
    body = entry["body"]
    assert body["fields"]["model"] == MODEL
    assert body["fields"]["prompt"].endswith("]]")
    image = body["files"]["image"]
    assert (image["content_type"], image["filename"]) == ("image/png", "robot.png")
    assert image["size"] == samples.image().size
    assert base64.b64encode(samples.image().data).decode() not in text


def test_several_pictures_are_uploaded_under_one_name(
    openai_client: OpenAI, http: httpx.Client
) -> None:
    openai_client.images.edit(model=MODEL, image=[picture(), picture()], prompt=prompt(tag="two"))
    entry = http.get("/stuntllm/requests", params={"tag": "two"}).json()["requests"][0]
    uploaded = entry["body"]["files"]["image[]"]
    assert isinstance(uploaded, list)
    assert len(uploaded) == 2


def test_a_stream_of_partial_images(openai_client: OpenAI) -> None:
    stream = openai_client.images.generate(
        model=MODEL, prompt=prompt(input=7, output=11), stream=True, partial_images=2
    )
    events = list(stream)
    assert [event.type for event in events] == [
        "image_generation.partial_image",
        "image_generation.partial_image",
        "image_generation.completed",
    ]
    done = events[-1]
    assert done.type == "image_generation.completed"
    assert base64.b64decode(done.b64_json).startswith(PNG_MAGIC)
    assert done.usage is not None
    assert (done.usage.input_tokens, done.usage.output_tokens) == (7, 11)


def test_a_rate_limit(openai_client: OpenAI) -> None:
    with pytest.raises(openai.RateLimitError) as caught:
        openai_client.images.generate(model=MODEL, prompt=prompt(fault="429", retry_after=0))
    assert caught.value.status_code == 429
    assert caught.value.code == "rate_limit_exceeded"


def test_a_content_filter_is_a_bad_request(openai_client: OpenAI) -> None:
    with pytest.raises(openai.BadRequestError) as caught:
        openai_client.images.generate(model=MODEL, prompt=prompt(fault="content_filter"))
    assert caught.value.code == "content_filter"


def test_an_unauthorized_request(openai_client: OpenAI) -> None:
    with pytest.raises(openai.AuthenticationError) as caught:
        openai_client.images.generate(model=MODEL, prompt=prompt(fault="unauthorized"))
    assert caught.value.status_code == 401


def test_an_overload_is_a_503(openai_client: OpenAI) -> None:
    with pytest.raises(openai.APIStatusError) as caught:
        openai_client.images.generate(model=MODEL, prompt=prompt(fault="529"))
    assert caught.value.status_code == 503


def test_a_bad_directive_says_what_is_wrong(openai_client: OpenAI) -> None:
    with pytest.raises(openai.BadRequestError) as caught:
        openai_client.images.generate(model=MODEL, prompt=prompt(images=-1))
    assert "images" in caught.value.message
    assert "body channel" in caught.value.message


def test_a_bad_directive_on_the_headers_channel_is_refused_in_openais_format(
    http: httpx.Client,
) -> None:
    response = http.post(
        "/v1/images/generations",
        json={"model": MODEL, "prompt": "a shy robot"},
        headers={"x-stuntllm": "images=nope"},
    )
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert "images" in error["message"]
    assert "header channel" in error["message"]


def test_image_tokens_above_the_input_are_refused(openai_client: OpenAI) -> None:
    """A usage that cannot exist is refused rather than answered with a negative count."""
    with pytest.raises(openai.BadRequestError) as caught:
        openai_client.images.generate(model=MODEL, prompt=prompt(input=10, image_tokens=20))
    assert "image_tokens cannot exceed input" in caught.value.message


def test_reset_is_a_connection_error(openai_client: OpenAI) -> None:
    with pytest.raises(openai.APIConnectionError):
        openai_client.images.generate(model=MODEL, prompt=prompt(fault="reset"))


def test_a_cut_answer_stops_short_of_what_it_declared(http: httpx.Client) -> None:
    with pytest.raises(httpx.RemoteProtocolError):
        http.post("/v1/images/generations", json={"model": MODEL, "prompt": prompt(fault="cut")})
    assert http.get("/stuntllm/requests").json()["requests"][0]["status"] == 200


def read_the_stream(http: httpx.Client, seen: list[str]) -> None:
    """Read a stream to its end, or until the connection goes; note each event's type."""
    body = {"model": MODEL, "prompt": prompt(fault="cut"), "stream": True, "partial_images": 3}
    with http.stream("POST", "/v1/images/generations", json=body) as response:
        seen.extend(
            json.loads(line[6:])["type"]
            for line in response.iter_lines()
            if line.startswith("data: ")
        )


def test_a_stream_that_is_cut_ends_before_its_whole_image(http: httpx.Client) -> None:
    seen: list[str] = []
    with pytest.raises(httpx.RemoteProtocolError):
        read_the_stream(http, seen)
    assert "image_generation.completed" not in seen


def test_the_path_prefix_is_the_label(server_url: str, http: httpx.Client) -> None:
    client = OpenAI(
        base_url=f"{server_url}/gw/dep-a/v1", api_key="stuntllm-test-key", max_retries=0
    )
    try:
        client.images.generate(model=MODEL, prompt=prompt(tag="labelled"))
    finally:
        client.close()
    entry = http.get("/stuntllm/requests", params={"tag": "labelled"}).json()["requests"][0]
    assert (entry["label"], entry["protocol"], entry["path"]) == (
        "gw/dep-a",
        "openai_images",
        "/gw/dep-a/v1/images/generations",
    )
