"""core.bodies: a file is read by what it is, never by its bytes."""

import base64
import json

import pytest

from stuntllm.core import bodies
from stuntllm.core.jsonio import canonical

PNG = b"\x89PNG\r\n\x1a\n" + bytes(range(80))
JPEG = b"\xff\xd8\xff\xe0" + bytes(60)
WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + bytes(40)
MP3 = b"ID3\x04\x00" + bytes(60)
PDF = b"%PDF-1.4\n" + bytes(60)
IMAGE_B64 = base64.b64encode(PNG).decode()
TYPE = "multipart/form-data; boundary= stuntllm-boundary"


def form(*parts: tuple[str, str, str | None, bytes]) -> bytes:
    """A multipart body from `(field, filename or "", content type or "", content)`."""
    body = b""
    for name, filename, content_type, content in parts:
        disposition = f'form-data; name="{name}"'
        if filename:
            disposition += f'; filename="{filename}"'
        head = f"Content-Disposition: {disposition}\r\n"
        if content_type:
            head += f"Content-Type: {content_type}\r\n"
        body += b"--stuntllm-boundary\r\n" + head.encode() + b"\r\n" + content + b"\r\n"
    return body + b"--stuntllm-boundary--\r\n"


def test_a_form_reads_its_fields_and_its_files() -> None:
    body = form(
        ("model", "", "", b"gpt-image-1"),
        ("prompt", "", "", b"a shy robot"),
        ("image", "robot.png", "image/png", PNG),
        ("mask", "mask.jpg", "", JPEG),
    )
    found = bodies.read_form(body, TYPE)
    assert found is not None
    assert found.value("model") == "gpt-image-1"
    assert found.value("prompt") == "a shy robot"
    assert found.value("missing") is None
    (image, mask) = found.files
    assert (image.name, image.filename) == (("image", "robot.png"))
    assert (image.content_type, image.data) == ("image/png", PNG)
    assert (mask.filename, mask.content_type, mask.data) == ("mask.jpg", None, JPEG)


def test_a_field_may_come_more_than_once_and_the_last_one_wins() -> None:
    body = form(("n", "", "", b"1"), ("n", "", "", b"3"))
    found = bodies.read_form(body, TYPE)
    assert found is not None
    assert found.fields == (("n", "1"), ("n", "3"))
    assert found.value("n") == "3"
    assert found.files == ()


def test_several_files_under_one_name_are_found_by_any_of_their_names() -> None:
    body = form(
        ("image[]", "a.png", "image/png", PNG),
        ("image[]", "b.png", "image/png", JPEG),
        ("mask", "m.png", "image/png", WAV),
    )
    found = bodies.read_form(body, TYPE)
    assert found is not None
    assert [upload.data for upload in found.files] == [PNG, JPEG, WAV]
    last = found.file("image[]")
    assert last is not None
    assert last.data == JPEG
    mask = found.file("image", "image[]", "mask")
    assert mask is not None
    assert mask.name == "mask"
    assert found.file("nope") is None


def test_a_form_carries_bytes_that_look_like_text_and_line_breaks() -> None:
    content = b"--not-the-boundary\r\n\r\nsecond line\n" + bytes([0, 255, 13, 10])
    body = form(("file", "clip.bin", "application/octet-stream", content))
    found = bodies.read_form(body, TYPE)
    assert found is not None
    (upload,) = found.files
    assert upload.data == content


@pytest.mark.parametrize(
    "content_type", ["application/json", "multipart/form-data", None, "multipart/mixed; boundary=x"]
)
def test_anything_that_is_not_a_multipart_form_has_no_form(content_type: str | None) -> None:
    assert bodies.read_form(b"x", content_type) is None


def test_the_boundary_is_read_quoted_or_not() -> None:
    assert bodies.boundary_of('multipart/form-data; boundary="a b"') == "a b"
    assert bodies.boundary_of("multipart/form-data; boundary=abc; charset=utf-8") == "abc"
    assert bodies.boundary_of("multipart/form-data") is None
    assert bodies.boundary_of("Multipart/Form-Data; BOUNDARY=xyz") == "xyz"


# --- a file by what it is ---


def test_a_file_is_its_type_its_size_and_its_name() -> None:
    assert bodies.describe(PNG, "image/png", "a.png") == {
        "content_type": "image/png",
        "size": len(PNG),
        "filename": "a.png",
    }
    assert bodies.describe(b"abc") == {"content_type": "application/octet-stream", "size": 3}


def test_a_type_nobody_gave_is_read_from_the_bytes() -> None:
    assert bodies.describe(PNG)["content_type"] == "image/png"
    assert bodies.describe(JPEG, "application/octet-stream")["content_type"] == "image/jpeg"
    assert bodies.describe(WAV)["content_type"] == "audio/wav"
    assert bodies.describe(MP3)["content_type"] == "audio/mpeg"
    assert bodies.describe(b"RIFF\x00\x00\x00\x00WEBPVP8 ", "image/webp")["content_type"] == (
        "image/webp"
    )
    assert bodies.describe(b"\xff\xfb\x90\x44", None)["content_type"] == "audio/mpeg"


def test_the_type_the_request_gave_wins_over_the_bytes() -> None:
    assert bodies.describe(PNG, "image/webp")["content_type"] == "image/webp"


def test_which_content_types_are_text() -> None:
    assert bodies.is_text_type(None)
    assert bodies.is_text_type("text/plain; charset=utf-8")
    assert bodies.is_text_type("application/json")
    assert bodies.is_text_type("application/vnd.api+json")
    assert not bodies.is_text_type("audio/wav")
    assert not bodies.is_text_type("image/png")
    assert not bodies.is_text_type("multipart/form-data; boundary=x")
    assert not bodies.is_text_type("application/octet-stream")
    assert not bodies.is_text_type("application/pdf")


def test_a_form_is_kept_by_its_fields_and_its_files() -> None:
    body = form(
        ("model", "", "", b"whisper-1"),
        ("file", "clip.wav", "audio/wav", WAV),
        ("image[]", "a.png", "image/png", PNG),
        ("image[]", "b.png", "image/jpeg", JPEG),
    )
    found = bodies.read_form(body, TYPE)
    assert found is not None
    kept = bodies.described(found)
    assert kept == {
        "fields": {"model": "whisper-1"},
        "files": {
            "file": {"content_type": "audio/wav", "size": len(WAV), "filename": "clip.wav"},
            "image[]": [
                {"content_type": "image/png", "size": len(PNG), "filename": "a.png"},
                {"content_type": "image/jpeg", "size": len(JPEG), "filename": "b.png"},
            ],
        },
    }
    assert WAV.hex() not in json.dumps(kept)
    assert base64.b64encode(PNG).decode() not in json.dumps(kept)


# --- binary data inline in JSON ---


def test_a_data_url_is_replaced_wherever_it_sits() -> None:
    url = "data:image/png;base64," + IMAGE_B64
    body = {
        "messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}
        ]
    }
    kept = bodies.without_binary(body)
    assert kept["messages"][0]["content"][0]["image_url"]["url"] == {  # type: ignore[index]
        "content_type": "image/png",
        "size": len(PNG),
    }
    with_type = bodies.without_binary({"x": "data:;base64," + IMAGE_B64})
    assert with_type["x"]["content_type"] == "image/png"


def test_base64_under_a_binary_key_is_replaced_using_what_the_object_says() -> None:
    png = {"content_type": "image/png", "size": len(PNG)}
    assert bodies.without_binary(
        {"inline_data": {"mime_type": "image/png", "data": IMAGE_B64}}
    ) == {"inline_data": {"mime_type": "image/png", "data": png}}
    assert bodies.without_binary(
        {"source": {"type": "base64", "media_type": "image/jpeg", "data": IMAGE_B64}}
    ) == {
        "source": {
            "type": "base64",
            "media_type": "image/jpeg",
            "data": {"content_type": "image/jpeg", "size": len(PNG)},
        }
    }
    # Converse names the format beside the block that holds the bytes.
    assert bodies.without_binary({"format": "png", "source": {"bytes": IMAGE_B64}}) == {
        "format": "png",
        "source": {"bytes": png},
    }
    # OpenAI's audio names its format inside the block.
    assert bodies.without_binary({"data": IMAGE_B64, "format": "wav"}) == {
        "data": {"content_type": "audio/wav", "size": len(PNG)},
        "format": "wav",
    }
    # With nothing said, the bytes are looked at.
    assert bodies.without_binary({"data": IMAGE_B64}) == {"data": png}


def test_the_keys_the_image_models_put_an_input_picture_under() -> None:
    described = {"content_type": "image/png", "size": len(PNG)}
    body = {
        "inPaintingParams": {"image": IMAGE_B64, "maskPrompt": "the sky"},
        "imageVariationParams": {"images": [IMAGE_B64, IMAGE_B64], "similarityStrength": 0.7},
        "inputImage": "https://example.example/a-picture.png",
    }
    assert bodies.without_binary(body) == {
        "inPaintingParams": {"image": described, "maskPrompt": "the sky"},
        "imageVariationParams": {"images": [described, described], "similarityStrength": 0.7},
        "inputImage": "https://example.example/a-picture.png",
    }


def test_a_file_that_comes_as_an_array_of_bytes_is_replaced_too() -> None:
    """Some clients write a blob as its byte values, not as base64 of them."""
    png = {"content_type": "image/png", "size": len(PNG)}
    body = {
        "messages": [
            {
                "content": [
                    {"image": {"format": "png", "source": {"bytes": list(PNG)}}},
                    {"document": {"name": "a.pdf", "source": {"bytes": list(PDF)}}},
                ]
            }
        ]
    }
    logged = bodies.without_binary(body)
    content = logged["messages"][0]["content"]
    assert content[0]["image"]["source"]["bytes"] == png
    assert content[1]["document"]["source"]["bytes"] == {
        "content_type": "application/pdf",
        "size": len(PDF),
    }
    assert json.dumps(list(PNG)) not in json.dumps(logged)


def test_a_short_list_of_numbers_is_data_not_a_file() -> None:
    numbers = [1, 2, 3, 255]
    assert bodies.without_binary({"data": numbers, "bytes": numbers}) == {
        "data": numbers,
        "bytes": numbers,
    }
    # One value out of range, or not a whole number, and it is not a byte array.
    for not_bytes in ([0] * 40 + [256], [0.5] * 40, [True] * 40, ["1"] * 40):
        assert bodies.without_binary({"blob": not_bytes}) == {"blob": not_bytes}


def test_a_string_that_is_not_a_file_is_left_alone() -> None:
    text = "hello " * 8
    assert len(text) % 4 == 0
    assert len(text) >= bodies.MIN_INLINE
    body = {
        "text": IMAGE_B64,
        "data": "too short",
        "bytes": "not base64 at all, is it? no!!!!",
        "thinking": "AAAA",
        "prompt": "What is 2+2?",
    }
    assert bodies.without_binary(body) == body
    assert bodies.without_binary([1, "data:text/plain,hello", None]) == [
        1,
        "data:text/plain,hello",
        None,
    ]
    assert bodies.without_binary({"file_id": "file-abc123"}) == {"file_id": "file-abc123"}


def test_the_prompt_a_prompt_cache_reads_does_not_depend_on_the_bytes() -> None:
    def part(data: bytes) -> dict[str, object]:
        return {"inline_data": {"mime_type": "image/png", "data": base64.b64encode(data).decode()}}

    assert canonical(part(PNG)) == canonical(part(b"\x00" * len(PNG)))
    assert canonical(part(PNG)) != canonical(part(PNG[:-4]))
    assert canonical(part(PNG)) != canonical(
        {"inline_data": {"mime_type": "image/jpeg", "data": part(PNG)["inline_data"]["data"]}}
    )  # type: ignore[index]
