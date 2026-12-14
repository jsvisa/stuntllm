"""core.recorder: what the request log keeps, and what it never keeps."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from stuntllm.core.directives import Channel, Resolved, parse_directive
from stuntllm.core.recorder import (
    REDACTED,
    Arrival,
    Recorder,
    is_credential_header,
    sanitize_headers,
)
from stuntllm.core.usage import Usage

SECRET_HEADERS = [
    ("Authorization", "Bearer sk-secret-authorization"),
    ("x-api-key", "sk-secret-api-key"),
    ("X-Goog-Api-Key", "secret-goog"),
    ("x-amz-security-token", "secret-session-token"),
    ("Cookie", "session=secret-cookie"),
    ("proxy-authorization", "Basic secret-proxy"),
    ("x-hub-signature", "sha1=secret-signature"),
    ("api-key", "secret-azure"),
    ("x-auth-token", "secret-auth-token"),
]


def clock() -> list[datetime]:
    now = datetime(2026, 12, 10, 8, 0, tzinfo=UTC)

    def tick() -> datetime:
        nonlocal now
        now += timedelta(milliseconds=1500)
        return now

    return tick


def logged(recorder: Recorder, *, tag: str = "", status: int = 200) -> dict:
    """One request's way through the recorder."""
    arrival = recorder.start(
        method="POST",
        path="/v1/messages",
        label="dep-a",
        protocol="anthropic_messages",
        headers=[("content-type", "application/json"), *SECRET_HEADERS],
        body=json.dumps({"model": "m", "tag": tag}).encode(),
    )
    recorder.finish(
        arrival,
        model="m",
        stream=False,
        resolved=Resolved(parse_directive({"tag": tag})),
        status=status,
        usage=Usage(input_tokens=10, output_tokens=5),
    )
    entries = recorder.entries()
    return entries[-1] if entries else {}


def test_an_entry_has_what_was_asked_and_what_was_answered() -> None:
    recorder = Recorder(clock=clock())
    entry = logged(recorder, tag="case-7")
    assert entry["id"] == 1
    assert entry["received"] == "2026-12-10T08:00:01.500+00:00"
    assert (entry["method"], entry["path"], entry["label"]) == ("POST", "/v1/messages", "dep-a")
    assert (entry["protocol"], entry["model"], entry["stream"]) == (
        "anthropic_messages",
        "m",
        False,
    )
    assert entry["tag"] == "case-7"
    assert entry["directive"]["tag"] == "case-7"
    assert entry["status"] == 200
    assert entry["duration_ms"] == 1500
    assert entry["usage"]["input_tokens"] == 10
    assert entry["body"] == {"model": "m", "tag": "case-7"}
    assert (entry["body_bytes"], entry["truncated"]) == (31, False)
    assert entry["headers"]["content-type"] == "application/json"


def test_the_log_is_oldest_first_and_reset_clears_it() -> None:
    recorder = Recorder()
    for n in range(3):
        logged(recorder, tag=f"t{n}")
    assert [entry["tag"] for entry in recorder.entries()] == ["t0", "t1", "t2"]
    assert [entry["id"] for entry in recorder.entries()] == [1, 2, 3]
    recorder.reset()
    assert recorder.entries() == []
    logged(recorder, tag="after")
    assert [entry["id"] for entry in recorder.entries()] == [1]


def test_entries_can_be_narrowed_to_a_tag_or_a_label() -> None:
    recorder = Recorder()
    logged(recorder, tag="a")
    logged(recorder, tag="b")
    assert [entry["tag"] for entry in recorder.entries(tag="a")] == ["a"]
    assert recorder.entries(tag="missing") == []
    assert len(recorder.entries(label="dep-a")) == 2
    assert recorder.entries(label="other") == []


def test_the_log_keeps_only_the_last_requests() -> None:
    recorder = Recorder(capacity=2)
    for n in range(4):
        logged(recorder, tag=f"t{n}")
    assert [entry["tag"] for entry in recorder.entries()] == ["t2", "t3"]


def test_a_disabled_log_records_nothing() -> None:
    recorder = Recorder(enabled=False)
    logged(recorder)
    assert recorder.entries() == []
    assert len(recorder) == 0


def test_a_status_of_zero_means_no_answer_arrived() -> None:
    recorder = Recorder()
    entry = logged(recorder, status=0)
    assert entry["status"] == 0


# --- credentials never reach the log ---


def test_credential_headers_are_redacted_and_others_kept() -> None:
    headers = sanitize_headers([("Content-Type", "application/json"), *SECRET_HEADERS])
    assert headers["content-type"] == "application/json"
    for name, secret in SECRET_HEADERS:
        assert headers[name.lower()] == REDACTED, name
        assert secret not in json.dumps(headers)


def test_the_whole_log_never_contains_a_credential_value() -> None:
    recorder = Recorder()
    logged(recorder, tag="rec-1")
    dumped = json.dumps(recorder.entries())
    for _, secret in SECRET_HEADERS:
        assert secret not in dumped
    assert "secret" not in dumped
    entry = recorder.entries(tag="rec-1")[0]
    assert entry["headers"]["authorization"] == REDACTED
    assert entry["headers"]["x-api-key"] == REDACTED


def test_the_arrival_already_carries_no_credential() -> None:
    """The value is dropped when the request is read, before there is any answer."""
    recorder = Recorder()
    arrival = recorder.start(
        method="POST",
        path="/",
        label="",
        protocol="",
        headers=SECRET_HEADERS,
        body=b"",
    )
    assert "secret" not in json.dumps(arrival.to_json())


@pytest.mark.parametrize(
    ("name", "credential"),
    [
        ("authorization", True),
        ("X-API-Key", True),
        ("x-amz-security-token", True),
        ("set-cookie", True),
        ("x-goog-api-key", True),
        ("ocp-apim-subscription-key", True),
        ("traceresponse", False),
        ("x-stainless-lang", False),
        ("anthropic-version", False),
        ("x-request-id", False),
        ("user-agent", False),
        ("accept", False),
    ],
)
def test_which_headers_count_as_credentials(name: str, credential: bool) -> None:
    assert is_credential_header(name) is credential


# --- bodies ---


def test_a_body_that_is_not_json_is_kept_as_text() -> None:
    recorder = Recorder()
    arrival = recorder.start(
        method="POST", path="/", label="", protocol="", headers=[], body=b"not json \xff"
    )
    assert isinstance(arrival.body, str)
    assert arrival.body.startswith("not json")
    assert arrival.to_json()["body_bytes"] == 10


def test_an_empty_body_is_null() -> None:
    recorder = Recorder()
    arrival = recorder.start(method="POST", path="/", label="", protocol="", headers=[], body=b"")
    assert arrival.body is None
    assert arrival.body_bytes == 0


def test_a_body_known_to_be_binary_is_kept_by_its_size_whatever_the_headers_say() -> None:
    """A message of a WebSocket conversation carries no content type of its own: the server
    says it is binary, and the log keeps what it keeps of any binary body."""
    recorder = Recorder()
    headers = [("content-type", "application/json")]
    arrival = recorder.start(
        method="WS", path="/", label="", protocol="", headers=headers, body=b"\xff\x00\xfe"
    )
    assert arrival.body == "\ufffd\x00\ufffd"  # not said to be binary: kept as text
    arrival = recorder.start(
        method="WS",
        path="/",
        label="",
        protocol="",
        headers=headers,
        body=b"\xff\x00\xfe",
        binary=True,
    )
    assert (arrival.body, arrival.body_bytes) == (
        {"size": 3, "content_type": "application/octet-stream"},
        3,
    )
    assert arrival.to_json()["headers"] == {"content-type": "application/json"}


def test_a_body_over_the_limit_is_cut_and_flagged() -> None:
    recorder = Recorder(body_limit=8)
    body = b'{"input": "0123456789"}'
    arrival = recorder.start(method="POST", path="/", label="", protocol="", headers=[], body=body)
    assert arrival.truncated is True
    assert arrival.body_bytes == len(body)
    assert len(arrival.body) == 8


def test_an_arrival_is_a_plain_value() -> None:
    arrival = Arrival(
        id=1,
        received_at=datetime(2026, 12, 10, tzinfo=UTC),
        method="GET",
        path="/",
        label="",
        protocol="",
        body_bytes=0,
    )
    assert arrival.to_json() == {
        "id": 1,
        "received": "2026-12-10T00:00:00.000+00:00",
        "method": "GET",
        "path": "/",
        "label": "",
        "protocol": "",
        "headers": {},
        "body": None,
        "body_bytes": 0,
        "truncated": False,
    }


def test_an_entry_names_its_provider_and_keeps_its_answer_only_when_standing_in() -> None:
    """Both keys are the server's to ask for, once it stands in for vendors; without that an
    entry is what it always was."""
    arrival = Recorder().start(method="POST", path="/", label="", protocol="", headers=[], body=b"")
    Recorder().finish(
        arrival,
        model="m",
        stream=False,
        resolved=Resolved(),
        status=200,
        usage=None,
        provider="anthropic",
        answer={"text": "hello", "thinking": "", "tool_calls": [], "stop": "end_turn"},
    )
    recorder = Recorder()
    recorder.standing_in = True
    arrival = recorder.start(method="POST", path="/", label="", protocol="", headers=[], body=b"")
    answer = {"text": "hello", "thinking": "", "tool_calls": [], "stop": "end_turn"}
    recorder.finish(
        arrival,
        model="m",
        stream=False,
        resolved=Resolved(),
        status=200,
        usage=None,
        provider="anthropic",
        answer=answer,
    )
    arrival = recorder.start(method="POST", path="/", label="", protocol="", headers=[], body=b"")
    recorder.finish(arrival, model="", stream=False, resolved=Resolved(), status=404, usage=None)
    answered, refused = recorder.entries()
    # Without `standing_in` the first recorder kept nothing of either key: it was not asked.
    assert answered["provider"] == "anthropic"
    assert answered["answer"] == answer
    assert (refused["provider"], refused["answer"]) == (None, None)


def test_the_channel_is_recorded_with_the_directive() -> None:
    recorder = Recorder()
    arrival = recorder.start(method="POST", path="/", label="", protocol="", headers=[], body=b"")
    resolved = Resolved(parse_directive({"tag": "url"}), Channel.URL)
    recorder.finish(arrival, model="m", stream=True, resolved=resolved, status=200, usage=None)
    entry = recorder.entries()[0]
    assert (entry["channel"], entry["stream"], entry["usage"]) == ("url", True, None)


# --- the file ---


def lines_of(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_a_log_file_has_every_entry_as_one_line(tmp_path: Path) -> None:
    """The file keeps every entry, where the log keeps only the last few."""
    path = tmp_path / "requests.jsonl"
    recorder = Recorder(capacity=2, log_file=path, clock=clock())
    for number in range(4):
        logged(recorder, tag=f"t{number}")
    assert [entry["id"] for entry in recorder.entries()] == [3, 4]
    written = lines_of(path)
    assert [entry["id"] for entry in written] == [1, 2, 3, 4]
    # A line is the entry the log keeps, whole.
    assert written[2] == recorder.entries()[0]
    assert written[0]["received"] == "2026-12-10T08:00:01.500+00:00"


def test_a_log_that_is_off_still_writes_its_file(tmp_path: Path) -> None:
    """`--no-log` keeps nothing in memory; a file named is written to all the same."""
    path = tmp_path / "requests.jsonl"
    recorder = Recorder(enabled=False, log_file=path)
    logged(recorder, tag="file-only")
    assert recorder.entries() == []
    assert [entry["tag"] for entry in lines_of(path)] == ["file-only"]


def test_the_file_never_holds_a_credential_value(tmp_path: Path) -> None:
    path = tmp_path / "requests.jsonl"
    recorder = Recorder(log_file=path)
    logged(recorder, tag="rec-1")
    text = path.read_text(encoding="utf-8")
    for _, secret in SECRET_HEADERS:
        assert secret not in text
    assert "secret" not in text
    assert json.loads(text)["headers"]["authorization"] == REDACTED


def test_a_log_file_that_cannot_be_opened_is_said_at_once(tmp_path: Path) -> None:
    with pytest.raises(OSError, match="No such file or directory"):
        Recorder(log_file=tmp_path / "nowhere" / "requests.jsonl")
