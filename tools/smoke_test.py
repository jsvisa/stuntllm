"""A smoke test of the built distributions, run before a release uploads them.

The package's own tests run from a checkout and never install a wheel. This installs one and
asks it for answers that need what the wheel has to carry: the fixed picture of an image
answer, the fixed sound of a speech answer, and the rest of the fixed files. It needs the
package and the standard library alone, so it runs the same against the wheel and against the
sdist:

    uv run --isolated --no-project --with dist/*.whl tools/smoke_test.py
    uv run --isolated --no-project --with dist/*.tar.gz tools/smoke_test.py

The optional argument is the version the distribution is expected to have: the one its
release tag names.
"""

from __future__ import annotations

import base64
import json
import sys
import urllib.error
import urllib.request
from importlib.resources import files
from typing import Any

FIXED_FILES = frozenset(
    {
        "audio.aac",
        "audio.flac",
        "audio.mp3",
        "audio.opus",
        "audio.pcm",
        "audio.wav",
        "image.jpg",
        "image.png",
        "image.webp",
        "spritesheet.jpg",
        "thumbnail.jpg",
        "video.mp4",
    }
)
"""The fixed files of `transports/files`: what an answer of a picture, a sound or a video
is made of."""

failures = 0
"""How many checks have failed so far."""


def check(name: str, ok: bool, detail: str = "") -> None:
    global failures
    print(f"{'ok  ' if ok else 'FAIL'} {name}{'' if ok else f': {detail}'}")
    failures += not ok


def ask(base: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, bytes, str]:
    """One request to the mock: its status, its body and its content type."""
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(base + path, data=data, method="POST" if data else "GET")
    request.add_header("content-type", "application/json")
    with urllib.request.urlopen(request, timeout=30) as answer:
        return answer.status, answer.read(), str(answer.headers.get("content-type"))


def main(argv: list[str]) -> int:
    import stuntllm
    from stuntllm.testing import running

    expected = argv[1] if len(argv) > 1 else None
    version = f"the version is {stuntllm.__version__}"
    check(version, expected is None or stuntllm.__version__ == expected, f"expected {expected}")

    shipped = {entry.name for entry in files("stuntllm.transports").joinpath("files").iterdir()}
    missing = sorted(FIXED_FILES - shipped)
    check("the fixed files are in the package", not missing, f"missing {missing}")

    try:
        with running(quiet=True) as mock:
            status, body, _ = ask(mock.url, "/stuntllm/health")
            health = json.loads(body)
            check("/stuntllm/health answers ok", status == 200 and health["ok"] is True)
            check(
                "/stuntllm/health names the version",
                health["version"] == stuntllm.__version__,
                f"it names {health['version']}",
            )

            marker = '[[stuntllm:{"input": 1000, "output": 200, "text": "Hello!"}]]'
            message = f"hi {marker}"
            status, body, _ = ask(
                mock.url,
                "/v1/chat/completions",
                {"model": "gpt-4o", "messages": [{"role": "user", "content": message}]},
            )
            chat = json.loads(body)
            check(
                "a chat completion follows a directive",
                status == 200
                and chat["choices"][0]["message"]["content"] == "Hello!"
                and chat["usage"]["prompt_tokens"] == 1000,
                f"status {status}: {body[:200]!r}",
            )

            status, body, _ = ask(
                mock.url, "/v1/embeddings", {"model": "text-embedding-3-small", "input": "hi"}
            )
            vector = json.loads(body)["data"][0]["embedding"]
            check(
                "an embedding is a vector of floats",
                status == 200 and vector and all(isinstance(x, float) for x in vector),
                f"status {status}, {len(vector)} values",
            )

            status, body, _ = ask(
                mock.url, "/v1/images/generations", {"model": "gpt-image-1", "prompt": "a cat"}
            )
            picture = base64.b64decode(json.loads(body)["data"][0]["b64_json"])
            check(
                "an image answer carries the fixed picture",
                status == 200 and picture.startswith(b"\x89PNG"),
                f"status {status}, {len(picture)} bytes",
            )

            status, body, kind = ask(
                mock.url,
                "/v1/audio/speech",
                {
                    "model": "tts-1",
                    "input": "hello",
                    "voice": "alloy",
                    "response_format": "wav",
                },
            )
            check(
                "a speech answer carries the fixed sound",
                status == 200 and kind == "audio/wav" and body.startswith(b"RIFF"),
                f"status {status}, {kind}, {len(body)} bytes",
            )
    except (urllib.error.URLError, KeyError, IndexError, TypeError, ValueError) as error:
        check("every request was answered", False, f"{type(error).__name__}: {error}")

    print("all passed" if not failures else f"{failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
