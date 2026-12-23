"""`stuntllm check` against the mock: whole when it answers rightly, failing where it is made
to answer wrongly.
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from stuntllm import check, cli
from stuntllm.check import command
from stuntllm.probes import corpus
from stuntllm.probes.shapes import server_sent_events
from stuntllm.protocols.anthropic_messages.codec import AnthropicMessagesCodec
from stuntllm.protocols.anthropic_models.codec import AnthropicModelsCodec
from stuntllm.protocols.openai_chat.codec import OpenAIChatCodec
from stuntllm.protocols.openai_embeddings.codec import OpenAIEmbeddingsCodec
from stuntllm.protocols.openai_models.codec import OpenAIModelsCodec
from stuntllm.protocols.openai_responses.codec import OpenAIResponsesCodec
from stuntllm.results import model, site
from stuntllm.testing import Running, running

KEY = "a-key-of-the-test"
PACKAGE = Path(corpus.__file__).parent.parent
PROTOCOLS = {
    "openai_chat": ("/v1", "gpt-4o"),
    "anthropic_messages": ("", "claude-sonnet-4-5"),
    "openai_responses": ("/v1", "gpt-4o"),
    "openai_embeddings": ("/v1", "text-embedding-3-small"),
    "openai_models": ("/v1", "gpt-4o"),
    "anthropic_models": ("", "claude-sonnet-4-5"),
}
LEVELS = {
    "openai_embeddings": {"reachable", "shape", "errors", "usage"},
    "openai_models": {"reachable", "shape", "errors"},
    "anthropic_models": {"reachable", "shape", "errors"},
}


@pytest.fixture(autouse=True)
def environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(command.KEY, KEY)
    monkeypatch.delenv(corpus.ENVIRONMENT, raising=False)


@contextmanager
def mock(**settings: Any) -> Iterator[Running]:
    with running(quiet=True, **settings) as server:
        yield server


def checked(server: Running, protocol: str, *options: str) -> int:
    base, model_id = PROTOCOLS[protocol]
    return cli.main(
        [
            "check",
            *("--protocol", protocol, "--base-url", server.url + base),
            *("--model", model_id, "--directives", *options),
        ]
    )


def verdicts(out: Path) -> dict[str, str]:
    (run,) = model.read(out)
    return {case.name: case.outcome.value for case in run.cases}


def but(out: Path, outcome: str = "passed") -> set[str]:
    """The probes that did not come out as `outcome`."""
    return {name for name, came in verdicts(out).items() if came != outcome}


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_the_mock_passes_whole(protocol: str, tmp_path: Path) -> None:
    with mock() as server:
        assert checked(server, protocol, "--out", str(tmp_path)) == 0
    assert but(tmp_path) == set()
    (run,) = model.read(tmp_path)
    assert {case.kind for case in run.cases} == LEVELS.get(
        protocol, {"reachable", "shape", "stream", "tool_calls", "errors", "usage"}
    )
    assert run.target.key == f"check-{protocol}@unversioned"
    assert KEY not in run.model_dump_json()
    assert server.url not in run.model_dump_json()


@pytest.mark.parametrize("protocol", ["openai_chat", "anthropic_messages"])
def test_an_injected_fault_fails_the_check(protocol: str, tmp_path: Path) -> None:
    # A default fills what a probe's directive leaves out, so every answer is cut short.
    with mock(defaults={"fault": "truncate"}) as server:
        assert checked(server, protocol, "--out", str(tmp_path)) == 1
    failed = {name for name, came in verdicts(tmp_path).items() if came == "failed"}
    assert {"completion" if protocol == "openai_chat" else "message", "stream"} <= failed


def test_a_server_error_fails_the_check(tmp_path: Path) -> None:
    with mock(defaults={"fault": "500"}) as server:
        assert checked(server, "openai_chat", "--out", str(tmp_path)) == 1
    assert verdicts(tmp_path)["reachable"] == "failed"
    (run,) = model.read(tmp_path)
    assert run.cases[0].message == "answers 500, not 200"


@pytest.mark.parametrize(
    ("codec", "protocol", "probe"),
    [
        (OpenAIChatCodec, "openai_chat", "completion"),
        (AnthropicMessagesCodec, "anthropic_messages", "message"),
    ],
)
def test_a_broken_answer_fails_the_probe_that_reads_it(
    codec: type[Any], protocol: str, probe: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    encode = codec.encode

    def without_an_id(self: Any, plan: Any) -> Any:
        response = encode(self, plan)
        body = json.loads(response.body)
        body.pop("id", None)
        return dataclasses.replace(response, body=json.dumps(body).encode())

    monkeypatch.setattr(codec, "encode", without_an_id)
    with mock() as server:
        assert checked(server, protocol, "--out", str(tmp_path)) == 1
    assert verdicts(tmp_path)[probe] == "failed"
    assert verdicts(tmp_path)["stream"] == "passed"


@pytest.mark.parametrize(
    ("codec", "protocol"),
    [(OpenAIChatCodec, "openai_chat"), (AnthropicMessagesCodec, "anthropic_messages")],
)
def test_a_server_that_takes_anything_is_looser_and_does_not_fail(
    codec: type[Any], protocol: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(codec, "spec_of", lambda self, request: None)
    with mock() as server:
        assert checked(server, protocol, "--out", str(tmp_path)) == 0
    assert verdicts(tmp_path)["unknown_parameter"] == "looser"


def test_a_refused_feature_is_unsupported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(self: Any, plan: Any) -> Any:
        return OpenAIChatCodec().error("context_too_long")

    monkeypatch.setattr(AnthropicMessagesCodec, "encode", refuse)
    with mock() as server:
        checked(server, "anthropic_messages", "--out", str(tmp_path))
    assert verdicts(tmp_path)["tool_use"] == "unsupported"
    assert verdicts(tmp_path)["message"] == "failed"


def test_a_server_that_is_not_there_fails_every_probe(tmp_path: Path) -> None:
    with mock() as server:
        pass
    assert checked(server, "openai_chat", "--out", str(tmp_path), "--timeout", "2") == 1
    assert but(tmp_path, "failed") == set()
    (run,) = model.read(tmp_path)
    assert run.cases[0].message == "no answer: APIConnectionError"


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_nothing_the_sdk_reads_from_the_environment_is_sent(
    protocol: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.setenv(name, "of-the-environment")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "x-private: of-the-environment")
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "x-private: of-the-environment")
    with mock() as server:
        checked(server, protocol)
        entries = server.requests()
    sent = {name for entry in entries for name in entry["headers"]}
    assert not sent & {"openai-organization", "openai-project", "x-private"}
    credential = "authorization" if protocol.startswith("openai") else "x-api-key"
    assert sent & {"authorization", "x-api-key"} == {credential}
    assert "of-the-environment" not in json.dumps(entries)


def test_the_key_is_read_from_the_variable_named_and_no_other(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv(command.KEY)
    monkeypatch.setenv("OPENAI_API_KEY", "a-vendor-key")
    with mock() as server:
        assert checked(server, "openai_chat") == 2
        assert server.requests() == []
        assert command.KEY in capsys.readouterr().err
        assert checked(server, "openai_chat", "--api-key-env", "OPENAI_API_KEY") == 0


def test_saved_answers_are_recorded_samples_the_shape_tests_pass_on(tmp_path: Path) -> None:
    with mock() as server:
        for protocol in PROTOCOLS:
            assert checked(server, protocol, "--save", str(tmp_path)) == 0
    private = corpus.private(tmp_path)
    assert ("openai_chat", "stream") in private
    assert ("anthropic_messages", "tool_use") in private
    written = "".join(path.read_text() for path in tmp_path.glob("*.json"))
    assert KEY not in written
    answers = [sample.get("response", sample.get("stream")) for sample in private.values()]
    assert "Paris" not in json.dumps(answers)
    files = [
        str(PACKAGE / "protocols" / name / "tests" / "test_samples.py")
        for name in PROTOCOLS
        if check.PROTOCOLS[name].document  # the others have no shape tests
    ]
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *files],
        cwd=PACKAGE.parent.parent,
        env={**os.environ, corpus.ENVIRONMENT: str(tmp_path)},
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout[-4000:]


def test_an_answer_that_differs_from_a_recorded_sample_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    saved, out = tmp_path / "saved", tmp_path / "out"
    with mock() as server:
        assert checked(server, "openai_chat", "--save", str(saved)) == 0
        path = saved / "openai_chat.json"
        document = json.loads(path.read_text())
        completion = next(s for s in document["samples"] if s["name"] == "completion")
        completion["response"]["body"]["only_recorded"] = "x"
        path.write_text(json.dumps(document))
        capsys.readouterr()
        options = ("--samples", str(saved), "--out", str(out))
        assert checked(server, "openai_chat", *options) == 1
    assert but(out) == {"completion"}
    said = capsys.readouterr().out
    assert "$.only_recorded is missing" in said
    assert "recorded samples" in said
    # The run may be published: it says that a recording differs, and nothing of what it holds.
    (run,) = model.read(out)
    assert "only_recorded" not in run.model_dump_json()
    assert "recorded" in run.target.about


def test_the_site_shows_a_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(OpenAIChatCodec, "spec_of", lambda self, request: None)
    with mock() as server:
        checked(server, "openai_chat", "--out", str(tmp_path / "runs"), "--target", "vllm@0.9")
    site.build(model.read(tmp_path / "runs"), tmp_path / "site")
    index = (tmp_path / "site" / "index.html").read_text()
    assert "vllm" in index
    assert "looser" in index
    assert (
        check.Verdict.LOOSER in (tmp_path / "site" / "groups").glob("*.html").__next__().read_text()
    )


def test_without_the_extra_the_command_says_what_to_install(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "openai", None)
    with mock() as server:
        assert checked(server, "openai_chat") == 2
    assert "pip install 'stuntllm[check]'" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("codec", "protocol", "drop", "failed"),
    [
        (OpenAIResponsesCodec, "openai_responses", "id", {"response"}),
        (OpenAIEmbeddingsCodec, "openai_embeddings", "usage", {"embeddings", "usage"}),
        (OpenAIModelsCodec, "openai_models", "object", {"list", "retrieve"}),
        (AnthropicModelsCodec, "anthropic_models", "type", {"retrieve"}),
        (AnthropicModelsCodec, "anthropic_models", "has_more", {"list"}),
    ],
)
def test_a_wrong_answer_fails_the_probes_of_the_newer_protocols(
    codec: type[Any],
    protocol: str,
    drop: str,
    failed: set[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encode = codec.encode

    def without(self: Any, plan: Any) -> Any:
        response = encode(self, plan)
        body = json.loads(response.body)
        body.pop(drop, None)
        return dataclasses.replace(response, body=json.dumps(body).encode())

    monkeypatch.setattr(codec, "encode", without)
    with mock() as server:
        assert checked(server, protocol, "--out", str(tmp_path)) == 1
    came = verdicts(tmp_path)
    assert failed <= {name for name, outcome in came.items() if outcome == "failed"}
    assert came["wrong_key"] == "passed"


def test_a_cut_short_stream_fails_the_responses_check(tmp_path: Path) -> None:
    with mock(defaults={"fault": "truncate"}) as server:
        assert checked(server, "openai_responses", "--out", str(tmp_path)) == 1
    assert verdicts(tmp_path)["stream"] == "failed"


def rewritten(
    codec: type[Any], change: Callable[[bytes], bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Make `codec` send its stream with every chunk passed through `change`."""
    stream = codec.stream

    async def changed(self: Any, plan: Any) -> AsyncIterator[bytes]:
        async for chunk in stream(self, plan):
            yield change(chunk)

    monkeypatch.setattr(codec, "stream", changed)


@pytest.mark.parametrize(
    ("codec", "protocol"),
    [
        (OpenAIChatCodec, "openai_chat"),
        (AnthropicMessagesCodec, "anthropic_messages"),
        (OpenAIResponsesCodec, "openai_responses"),
    ],
)
@pytest.mark.parametrize(
    "change",
    [
        lambda chunk: chunk.replace(b"\n", b"\r\n"),
        lambda chunk: chunk.replace(b"\n", b"\r"),
        lambda chunk: chunk.replace(b"data: ", b"data:").replace(b"event: ", b"event:"),
        lambda chunk: b": keep-alive\n\n" + chunk,
    ],
    ids=["crlf", "cr", "no-space", "comment"],
)
def test_a_stream_framed_another_way_passes(
    codec: type[Any],
    protocol: str,
    change: Callable[[bytes], bytes],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rewritten(codec, change, monkeypatch)
    with mock() as server:
        assert checked(server, protocol, "--out", str(tmp_path)) == 0
    assert but(tmp_path) == set()


def test_a_malformed_event_fails_its_probe_and_the_check_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rewritten(OpenAIChatCodec, lambda chunk: chunk.replace(b"data: {", b"data: {,"), monkeypatch)
    with mock() as server:
        assert checked(server, "openai_chat", "--out", str(tmp_path)) == 1
    came = verdicts(tmp_path)
    assert came["stream"] == "failed"
    assert came["wrong_key"] == "passed"
    (run,) = model.read(tmp_path)
    stream = next(case for case in run.cases if case.name == "stream")
    assert stream.message == "an event of the stream is not JSON"


def test_data_lines_join_and_an_unfinished_event_is_dropped() -> None:
    text = 'event: a\ndata: [1,\ndata: 2]\n\ndata: "left\u2028over"\n\ndata: {"cut'
    assert server_sent_events(text) == [("a", [1, 2]), (None, "left\u2028over")]


@pytest.mark.parametrize(
    ("protocol", "failed"),
    [
        ("openai_chat", {"completion", "stream"}),
        ("anthropic_messages", {"message", "stream"}),
        ("openai_responses", {"response", "stream"}),
    ],
)
def test_an_answer_with_no_text_fails(protocol: str, failed: set[str], tmp_path: Path) -> None:
    with mock(defaults={"text": ""}) as server:
        assert checked(server, protocol, "--out", str(tmp_path)) == 1
    assert failed <= {name for name, came in verdicts(tmp_path).items() if came == "failed"}


@pytest.mark.parametrize(
    ("codec", "protocol", "old", "probe"),
    [
        (OpenAIChatCodec, "openai_chat", b'"tool_calls"}', "stream_tool_calls"),
        (AnthropicMessagesCodec, "anthropic_messages", b'"tool_use",', "stream_tool_use"),
    ],
)
def test_a_streamed_call_that_does_not_end_as_one_fails(
    codec: type[Any],
    protocol: str,
    old: bytes,
    probe: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The stream's finish reason, or stop reason, is taken out."""
    marker = b'"finish_reason":' if codec is OpenAIChatCodec else b'"stop_reason":'
    new = b"null" + old[-1:]
    rewritten(codec, lambda chunk: chunk.replace(marker + old, marker + new), monkeypatch)
    with mock() as server:
        assert checked(server, protocol, "--out", str(tmp_path)) == 1
    assert verdicts(tmp_path)[probe] == "failed"


USED = {"input_tokens": 9, "output_tokens": 1024}


def cut_message(stream: bool) -> Any:
    """A Messages server whose model thought until the length limit: no text."""
    thought = {"type": "thinking", "thinking": "hm", "signature": "s"}
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "m",
        "content": [thought],
        "stop_reason": "max_tokens",
        "stop_sequence": None,
        "usage": USED,
    }
    if not stream:
        return message
    empty = {**thought, "thinking": "", "signature": ""}
    started = {**message, "content": [], "stop_reason": None}
    delta = {"type": "content_block_delta", "index": 0}
    return [
        {"type": "message_start", "message": started},
        {"type": "content_block_start", "index": 0, "content_block": empty},
        {**delta, "delta": {"type": "thinking_delta", "thinking": "hm"}},
        {**delta, "delta": {"type": "signature_delta", "signature": "s"}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "max_tokens", "stop_sequence": None},
            "usage": {"output_tokens": 1024},
        },
        {"type": "message_stop"},
    ]


def cut_completion(stream: bool) -> Any:
    """A Chat server cut off before any text."""
    head = {"id": "c1", "created": 1, "model": "m"}
    usage = {"prompt_tokens": 9, "completion_tokens": 64, "total_tokens": 73}
    if not stream:
        message = {"role": "assistant", "content": None}
        choice = {"index": 0, "message": message, "finish_reason": "length"}
        return {**head, "object": "chat.completion", "choices": [choice], "usage": usage}
    chunk = {**head, "object": "chat.completion.chunk"}
    first = {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
    last = {"index": 0, "delta": {}, "finish_reason": "length"}
    return [{**chunk, "choices": [first]}, {**chunk, "choices": [last]}, "[DONE]"]


def cut_response(stream: bool) -> Any:
    """A Responses server whose model reasoned until the length limit."""
    response = {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "model": "m",
        "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
        "output": [{"id": "rs_1", "type": "reasoning", "summary": []}],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "usage": {
            "input_tokens": 9,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": 64,
            "output_tokens_details": {"reasoning_tokens": 64},
            "total_tokens": 73,
        },
    }
    if not stream:
        return response
    started = {**response, "status": "in_progress", "incomplete_details": None, "output": []}
    return [
        {"type": "response.created", "sequence_number": 0, "response": started},
        {"type": "response.incomplete", "sequence_number": 1, "response": response},
    ]


@contextmanager
def answering(answer: Callable[[bool], Any]) -> Iterator[str]:
    """A server on loopback that answers every request with `answer(stream)`."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            asked = json.loads(self.rfile.read(int(self.headers["content-length"])))
            stream = bool(asked.get("stream"))
            said = answer(stream)
            if stream:
                kind = "text/event-stream"
                text = "".join(
                    f"data: {one}\n\n"
                    if isinstance(one, str)
                    else f"event: {one.get('type', 'message')}\ndata: {json.dumps(one)}\n\n"
                    for one in said
                )
            else:
                kind, text = "application/json", json.dumps(said)
            self.send_response(200)
            self.send_header("content-type", kind)
            self.send_header("content-length", str(len(text.encode())))
            self.end_headers()
            self.wfile.write(text.encode())

        def log_message(self, *_: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize(
    ("protocol", "answer", "passes"),
    [
        ("anthropic_messages", cut_message, {"message", "stream", "usage", "stream_usage"}),
        ("openai_chat", cut_completion, {"completion", "stream", "usage"}),
        ("openai_responses", cut_response, {"response", "stream", "usage", "stream_usage"}),
    ],
)
def test_an_answer_cut_off_before_any_text_passes(
    protocol: str, answer: Callable[[bool], Any], passes: set[str], tmp_path: Path
) -> None:
    base, model_id = PROTOCOLS[protocol]
    with answering(answer) as url:
        cli.main(
            [
                "check",
                *("--protocol", protocol, "--base-url", url + base),
                *("--model", model_id, "--out", str(tmp_path)),
            ]
        )
    assert passes <= {name for name, came in verdicts(tmp_path).items() if came == "passed"}
