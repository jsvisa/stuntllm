"""core.recorder: the log keeps no file's bytes: an upload, a binary body, an inline image."""

import base64
import json

from stuntllm.core.recorder import Recorder

PNG = b"\x89PNG\r\n\x1a\n" + bytes(range(80))
WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + bytes(40)
IMAGE_B64 = base64.b64encode(PNG).decode()
FORM_TYPE = "multipart/form-data; boundary=stuntllm-boundary"
FORM = (
    b"--stuntllm-boundary\r\n"
    b'Content-Disposition: form-data; name="model"\r\n\r\nwhisper-1\r\n'
    b"--stuntllm-boundary\r\n"
    b'Content-Disposition: form-data; name="file"; filename="clip.wav"\r\n'
    b"Content-Type: audio/wav\r\n\r\n" + WAV + b"\r\n"
    b"--stuntllm-boundary--\r\n"
)


def kept(body: bytes, *headers: tuple[str, str]) -> dict[str, object]:
    recorder = Recorder()
    return recorder.start(
        method="POST", path="/", label="", protocol="", headers=list(headers), body=body
    ).to_json()


def test_a_binary_body_is_kept_by_its_size_and_its_type() -> None:
    entry = kept(WAV, ("content-type", "audio/wav"))
    assert entry["body"] == {"content_type": "audio/wav", "size": len(WAV)}
    assert (entry["body_bytes"], entry["truncated"]) == (len(WAV), False)
    assert WAV.decode("latin-1") not in json.dumps(entry)


def test_a_binary_body_without_a_type_is_kept_by_what_its_bytes_say() -> None:
    entry = kept(PNG, ("content-type", "application/octet-stream"))
    assert entry["body"] == {"content_type": "image/png", "size": len(PNG)}


def test_a_form_is_kept_by_its_fields_and_its_files() -> None:
    entry = kept(FORM, ("content-type", FORM_TYPE), ("content-length", str(len(FORM))))
    assert entry["body"] == {
        "fields": {"model": "whisper-1"},
        "files": {"file": {"content_type": "audio/wav", "size": len(WAV), "filename": "clip.wav"}},
    }
    assert (entry["body_bytes"], entry["truncated"]) == (len(FORM), False)
    dumped = json.dumps(entry)
    assert WAV.decode("latin-1") not in dumped
    assert base64.b64encode(WAV).decode() not in dumped


def test_an_inline_image_in_json_is_kept_by_its_size_and_its_type() -> None:
    body = {
        "model": "gpt-test",
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64," + IMAGE_B64},
                    },
                    {"type": "text", "text": "what is it?"},
                ],
            }
        ],
    }
    raw = json.dumps(body).encode()
    entry = kept(raw, ("content-type", "application/json"))
    logged = entry["body"]
    assert isinstance(logged, dict)
    part = logged["messages"][0]["content"][0]
    assert part["image_url"]["url"] == {"content_type": "image/png", "size": len(PNG)}
    assert logged["messages"][0]["content"][1] == {"type": "text", "text": "what is it?"}
    assert IMAGE_B64 not in json.dumps(entry)


def test_a_binary_body_over_the_limit_says_so_and_keeps_even_less() -> None:
    recorder = Recorder(body_limit=8)
    entry = recorder.start(
        method="POST",
        path="/",
        label="",
        protocol="",
        headers=[("content-type", FORM_TYPE)],
        body=FORM,
    ).to_json()
    assert entry["truncated"] is True
    assert entry["body"] is None
    assert entry["body_bytes"] == len(FORM)


def test_an_empty_body_is_null_whatever_its_type() -> None:
    entry = kept(b"", ("content-type", "audio/wav"))
    assert (entry["body"], entry["body_bytes"], entry["truncated"]) == (None, 0, False)


def test_a_text_body_is_still_kept_as_text() -> None:
    entry = kept(b"plain text", ("content-type", "text/plain"))
    assert entry["body"] == "plain text"
