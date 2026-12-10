"""The fixed files a binary answer is made of: a small picture, a short sound, a one-frame video
with its stills, a plain vector.

A provider answers an image, an audio or a video request with a file it made. The mock answers
with one of these instead: a real file of the format the answer names, small and the same every
time, so a test checks what was answered without a recording. They live in `files/`, made by
`tools/make_sample_files.py`.

The vector is the stand-in for an embedding: reproducible, different for each input, and not
a model's.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from typing import Final

GOLDEN: Final = 0.6180339887498949


@dataclass(frozen=True)
class Sample:
    """One fixed file: its name, the content type it is answered with, and its bytes."""

    name: str
    content_type: str
    data: bytes

    @property
    def size(self) -> int:
        return len(self.data)


IMAGE_FORMATS: Final[tuple[str, ...]] = ("png", "jpeg", "webp")
IMAGE_TYPES: Final[dict[str, str]] = {
    "png": "image/png",
    "jpeg": "image/jpeg",
    "jpg": "image/jpeg",
    "webp": "image/webp",
}
AUDIO_FORMATS: Final[tuple[str, ...]] = ("mp3", "opus", "aac", "flac", "wav", "pcm")
AUDIO_TYPES: Final[dict[str, str]] = {
    "mp3": "audio/mpeg",
    "opus": "audio/opus",
    "aac": "audio/aac",
    "flac": "audio/flac",
    "wav": "audio/wav",
    "pcm": "audio/pcm",
}
"""What OpenAI's audio API answers each `response_format` with."""

VIDEO_NAMES: Final[dict[str, str]] = {
    "video": "video.mp4",
    "thumbnail": "thumbnail.jpg",
    "spritesheet": "spritesheet.jpg",
}
VIDEO_TYPES: Final[dict[str, str]] = {
    "video": "video/mp4",
    "thumbnail": "image/jpeg",
    "spritesheet": "image/jpeg",
}
"""What a video download answers each `variant` with."""


@cache
def _file(name: str) -> bytes:
    return (files("stuntllm.transports") / "files" / name).read_bytes()


def _image_name(fmt: str) -> str:
    return "image.webp" if fmt == "webp" else "image.jpg" if fmt in ("jpeg", "jpg") else "image.png"


def image(fmt: str = "png") -> Sample:
    """The sample picture in a format; any other name gives the PNG."""
    fmt = fmt.lower().lstrip(".")
    name = _image_name(fmt)
    return Sample(name, IMAGE_TYPES.get(fmt, "image/png"), _file(name))


def audio(fmt: str = "mp3") -> Sample:
    """The sample sound in a format; any other name gives the MP3."""
    fmt = fmt.lower().lstrip(".")
    name = f"audio.{fmt if fmt in AUDIO_FORMATS else 'mp3'}"
    return Sample(name, AUDIO_TYPES.get(fmt, "audio/mpeg"), _file(name))


def video(variant: str = "video") -> Sample:
    """The sample video, or one of its stills as a download's `variant` names it: `thumbnail`
    or `spritesheet`. Any other name gives the video."""
    variant = variant.lower()
    name = VIDEO_NAMES.get(variant, "video.mp4")
    return Sample(name, VIDEO_TYPES.get(variant, "video/mp4"), _file(name))


def vector(index: int, dimensions: int) -> list[float]:
    """A fixed vector for input `index`: reproducible, different for each input and position."""
    return [
        round(((index + 1) * (position + 1) * GOLDEN) % 1.0 - 0.5, 6)
        for position in range(dimensions)
    ]
