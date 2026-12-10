"""server: an uploaded file reaches the request log as its size and type, never as content."""

import io

import httpx

SECRET = b"upload-secret-bytes\x00\xff\r\n" * 40


def test_an_upload_is_logged_without_its_content(client: httpx.Client) -> None:
    response = client.post(
        "/v1/echo",
        files={"file": ("clip.bin", io.BytesIO(SECRET), "application/octet-stream")},
        data={"model": "whisper-1"},
        headers={"Authorization": "Bearer upload-secret-key"},
    )
    assert response.status_code == 200
    text = client.get("/stuntllm/requests").text
    assert "upload-secret" not in text
    entry = client.get("/stuntllm/requests").json()["requests"][0]
    assert entry["headers"]["authorization"] == "<redacted>"
    assert entry["body"] == {
        "content_type": "multipart/form-data",
        "parts": [
            {"name": "model", "value": "whisper-1"},
            {
                "name": "file",
                "filename": "clip.bin",
                "content_type": "application/octet-stream",
                "size": len(SECRET),
            },
        ],
    }
    assert entry["body_bytes"] > len(SECRET)


def test_a_binary_body_is_logged_as_its_size_and_type(client: httpx.Client) -> None:
    client.post("/v1/echo", content=SECRET, headers={"content-type": "audio/wav"})
    entry = client.get("/stuntllm/requests").json()["requests"][0]
    assert entry["body"] == {"size": len(SECRET), "content_type": "audio/wav"}
    assert entry["body_bytes"] == len(SECRET)


def test_a_json_body_is_still_logged_parsed(client: httpx.Client) -> None:
    client.post("/v1/echo", json={"model": "m"})
    assert client.get("/stuntllm/requests").json()["requests"][0]["body"] == {"model": "m"}
