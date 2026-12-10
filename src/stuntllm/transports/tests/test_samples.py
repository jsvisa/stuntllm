"""transports.samples: the fixed files a binary answer is made of."""

import struct

import pytest

from stuntllm.transports import samples

MAGICS = {
    "image.png": b"\x89PNG\r\n\x1a\n",
    "image.jpg": b"\xff\xd8\xff",
    "image.webp": b"RIFF",
    "audio.mp3": b"ID3",
    "audio.opus": b"OggS",
    "audio.aac": b"\xff\xf1",
    "audio.flac": b"fLaC",
    "audio.wav": b"RIFF",
    "thumbnail.jpg": b"\xff\xd8\xff",
    "spritesheet.jpg": b"\xff\xd8\xff",
}
LARGEST = 16 * 1024
"""Nothing here is kept for its content, so nothing here is large."""


@pytest.mark.parametrize(("name", "magic"), sorted(MAGICS.items()))
def test_a_sample_is_a_real_file_of_its_format_and_a_small_one(name: str, magic: bytes) -> None:
    data = samples._file(name)
    assert data.startswith(magic), name
    assert 0 < len(data) < LARGEST


def test_the_picture_in_each_format() -> None:
    for fmt, kind, name in (
        ("png", "image/png", "image.png"),
        ("jpeg", "image/jpeg", "image.jpg"),
        ("webp", "image/webp", "image.webp"),
    ):
        found = samples.image(fmt)
        assert found.content_type == kind
        assert found.name == name
        assert found.size == len(found.data)
    assert samples.image("gif").name == "image.png", "an unknown format is answered with the PNG"
    assert samples.image("JPEG").content_type == "image/jpeg"


def test_the_sound_in_each_format_openai_names() -> None:
    for fmt, kind in samples.AUDIO_TYPES.items():
        found = samples.audio(fmt)
        assert found.content_type == kind
        assert found.name == f"audio.{fmt}"
        assert found.size > 0
    assert samples.audio().name == "audio.mp3"
    assert samples.audio("ogg").name == "audio.mp3"


def test_the_video_and_its_stills_as_a_download_names_them() -> None:
    for variant, kind, name in (
        ("video", "video/mp4", "video.mp4"),
        ("thumbnail", "image/jpeg", "thumbnail.jpg"),
        ("spritesheet", "image/jpeg", "spritesheet.jpg"),
    ):
        found = samples.video(variant)
        assert (found.content_type, found.name) == (kind, name)
        assert found.size == len(found.data)
    assert samples.video().name == "video.mp4"
    assert samples.video("poster").name == "video.mp4", "an unknown variant gives the video"
    assert samples.video("THUMBNAIL").content_type == "image/jpeg"


def test_the_video_is_a_small_mp4_file_of_h264() -> None:
    data = samples.video().data
    assert 0 < len(data) < LARGEST
    assert data[4:8] == b"ftyp", "an MP4 file starts with its file type box"
    assert b"avc1" in data, "and names H.264 as its video's format"


def picture_size(jpeg: bytes) -> tuple[int, int]:
    """A JPEG's width and height, from the first frame its markers describe."""
    at = jpeg.find(b"\xff\xc0")
    assert at > 0, "a baseline JPEG has a SOF marker"
    height, width = struct.unpack_from(">HH", jpeg, at + 5)
    return width, height


def test_a_thumbnail_is_one_still_and_a_spritesheet_is_four_side_by_side() -> None:
    assert picture_size(samples.video("thumbnail").data) == (16, 16)
    assert picture_size(samples.video("spritesheet").data) == (4 * 16, 16)


def test_pcm_is_raw_16_bit_samples_at_24000_hz() -> None:
    pcm = samples.audio("pcm")
    assert pcm.content_type == "audio/pcm"
    assert len(pcm.data) % 2 == 0
    values = struct.unpack(f"<{len(pcm.data) // 2}h", pcm.data)
    assert len(values) == 2400
    assert all(-32768 <= value < 32768 for value in values)
    assert any(values), "the sound is a tone, not silence"


def test_the_wav_is_the_same_sound() -> None:
    wav = samples.audio("wav")
    assert b"WAVE" in wav.data[:12]
    assert wav.data[-2400 * 2 :] == samples.audio("pcm").data


def test_a_sample_is_the_same_every_time() -> None:
    assert samples.image().data == samples.image().data
    assert samples.audio("flac").data == samples.audio("flac").data
    assert samples.video().data == samples.video().data


def test_the_vector_is_reproducible_and_differs_per_input() -> None:
    assert samples.vector(2, 5) == samples.vector(2, 5)
    assert samples.vector(2, 5) != samples.vector(3, 5)
    assert all(-0.5 <= value < 0.5 for value in samples.vector(9, 64))
    assert len(samples.vector(0, 1536)) == 1536
