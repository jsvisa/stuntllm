"""Makes the fixed files of `src/stuntllm/transports/files`: a small picture, a short sound,
a one-frame video with its stills.

The mock answers an image, an audio or a video request with one of these files, so each has
to be a real file of its format and small. They are made once with PyAV and committed; a
checkout needs nothing extra to use them. To make them again:

    uv run --no-project --with av python tools/make_sample_files.py

Every file is made here: a plain colour for the pictures, a quiet tone for the sounds, and a
plain blue for the video and its stills.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

FILES = Path(__file__).parent.parent / "src" / "stuntllm" / "transports" / "files"
SIZE = 16
"""A picture's width and height in pixels."""

RATE = 24_000
"""The sounds' sample rate: the one text-to-speech answers PCM in."""

SECONDS = 0.1

BLUE = (41, 240, 110)
"""The colour of the video's frame and of its stills, as a picture's Y, U and V levels."""

STILLS = 4
"""How many stills a spritesheet holds side by side."""


def tone(frames: int, rate: int = RATE) -> bytes:
    """A quiet 440 Hz tone as 16-bit signed samples, one channel."""
    return b"".join(
        struct.pack("<h", int(2000 * math.sin(2 * math.pi * 440 * at / rate)))
        for at in range(frames)
    )


def pictures() -> None:
    """A plain colour, 16 by 16 pixels, in each format an image answer names."""
    import av

    for name, codec, pixel_format in (
        ("image.png", "png", "rgb24"),
        ("image.jpg", "mjpeg", "yuvj420p"),
        ("image.webp", "libwebp", "yuv420p"),
    ):
        with av.open(str(FILES / name), "w") as container:
            stream = container.add_stream(codec, rate=1)
            stream.width = stream.height = SIZE
            stream.pix_fmt = pixel_format
            frame = av.VideoFrame(SIZE, SIZE, pixel_format)
            # A plane's rows are padded, so a plane is filled by the size of its buffer.
            if pixel_format == "rgb24":
                frame.planes[0].update(bytes([90, 140, 200]) * (frame.planes[0].buffer_size // 3))
            else:
                for plane, level in zip(frame.planes, (110, 96, 50), strict=True):
                    plane.update(bytes([level]) * plane.buffer_size)
            for packet in stream.encode(frame):
                container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)


def sounds() -> None:
    """A tenth of a second of tone, in each format an audio answer names."""
    import av

    pcm = tone(int(RATE * SECONDS))
    (FILES / "audio.pcm").write_bytes(pcm)
    formats = {
        "audio.wav": ("wav", "pcm_s16le"),
        "audio.mp3": ("mp3", "libmp3lame"),
        "audio.opus": ("ogg", "libopus"),
        "audio.flac": ("flac", "flac"),
        "audio.aac": ("adts", "aac"),
    }
    for name, (fmt, codec) in formats.items():
        with av.open(str(FILES / name), "w", format=fmt) as container:
            stream = container.add_stream(codec, rate=RATE)
            stream.layout = "mono"
            stream.bit_rate = 32_000
            frame = av.AudioFrame(format="s16", layout="mono", samples=len(pcm) // 2)
            frame.sample_rate = RATE
            frame.planes[0].update(pcm)
            for packet in stream.encode(frame):
                container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)


def video() -> None:
    """One blue frame, 16 by 16 pixels, as a video, with its thumbnail and its spritesheet.

    The frame is encoded in the baseline profile of H.264, which software and hardware players
    alike read.
    """
    import av

    def blue(width: int, pixel_format: str) -> av.VideoFrame:
        frame = av.VideoFrame(width, SIZE, pixel_format)
        for plane, level in zip(frame.planes, BLUE, strict=True):
            plane.update(bytes([level]) * plane.buffer_size)
        return frame

    def encode(name: str, codec: str, frame: av.VideoFrame, **options: str) -> None:
        with av.open(str(FILES / name), "w") as container:
            stream = container.add_stream(codec, rate=1)
            stream.width, stream.height = frame.width, SIZE
            stream.pix_fmt = frame.format.name
            stream.options = options
            for packet in stream.encode(frame):
                container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)

    encode("video.mp4", "libx264", blue(SIZE, "yuv420p"), profile="baseline")
    encode("thumbnail.jpg", "mjpeg", blue(SIZE, "yuvj420p"))
    encode("spritesheet.jpg", "mjpeg", blue(SIZE * STILLS, "yuvj420p"))


def check() -> None:
    """Reads every file back: one that cannot be decoded is one a client would refuse."""
    import av

    for path in sorted(FILES.iterdir()):
        if path.suffix == ".pcm":
            print(f"{path.name:12} {path.stat().st_size:6} bytes  raw samples")
            continue
        with av.open(str(path)) as container:
            decoded = list(container.decode())
            print(f"{path.name:12} {path.stat().st_size:6} bytes  {len(decoded)} frame(s)")


if __name__ == "__main__":
    FILES.mkdir(parents=True, exist_ok=True)
    pictures()
    sounds()
    video()
    check()
