"""The small fixed files the mock hands out in place of real media: a video, and its stills.

A codec that answers with media reads it from here, so every codec hands out the same bytes.
"""

from __future__ import annotations

from importlib import resources
from typing import Final

TYPES: Final[dict[str, str]] = {
    "video.mp4": "video/mp4",
    "thumbnail.jpg": "image/jpeg",
    "spritesheet.jpg": "image/jpeg",
}
"""Each sample file and its content type."""


def read(name: str) -> bytes:
    """The bytes of the sample file called `name`."""
    folder = resources.files("stuntllm.protocols.sample_files")
    with (folder / name).open("rb") as source:
        return source.read()


def content_type(name: str) -> str:
    """What kind of file `name` is, as a `content-type` says it."""
    return TYPES[name]


__all__ = ["TYPES", "content_type", "read"]
