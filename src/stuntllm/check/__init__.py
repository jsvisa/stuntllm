"""A check of a server that says it speaks a vendor's protocol.

The probes of one protocol are sent with the vendor's own SDK, which the extra
`stuntllm[check]` installs, and each answer is held to what the probe says it must do, and
compared with the sample of its name. A sample written from documentation only notes a
difference; a recorded one, from a private directory, fails on it.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from stuntllm.probes import (
    Answer,
    Probe,
    anthropic_messages,
    anthropic_models,
    corpus,
    openai_chat,
    openai_embeddings,
    openai_models,
    openai_responses,
)
from stuntllm.probes.shapes import assert_shape, assert_stream_shape, sse_of

if TYPE_CHECKING:
    import httpx2

WRONG_KEY = "stuntllm-check-wrong-key"
PROBE_SET = "1"
UNSUPPORTED = (400, 404, 405, 422, 501)
"""The statuses by which a server says it does not have a feature."""

PASSED_THROUGH = {
    "host",
    "content-type",
    "content-length",
    "accept",
    "accept-encoding",
    "connection",
    "user-agent",
    "anthropic-version",
}
"""Request headers the SDK may send. Anything else it read from its environment, an
organisation's id or a second token, is not the server's to see."""


@dataclass(frozen=True)
class Protocol:
    probes: tuple[Probe, ...]
    sdk: str
    base_path: str
    """What the SDK's base URL already holds of a probe's route."""
    document: str
    """The name of the protocol's sample file, or empty where the package has none."""


PROTOCOLS = {
    openai_chat.PROTOCOL: Protocol(openai_chat.PROBES, "openai", "/v1", "chat_completions"),
    anthropic_messages.PROTOCOL: Protocol(anthropic_messages.PROBES, "anthropic", "", "messages"),
    openai_responses.PROTOCOL: Protocol(openai_responses.PROBES, "openai", "/v1", "responses"),
    openai_embeddings.PROTOCOL: Protocol(openai_embeddings.PROBES, "openai", "/v1", "embeddings"),
    openai_models.PROTOCOL: Protocol(openai_models.PROBES, "openai", "/v1", ""),
    anthropic_models.PROTOCOL: Protocol(anthropic_models.PROBES, "anthropic", "", ""),
}


class Verdict(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    LOOSER = "looser"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class Result:
    probe: Probe
    verdict: Verdict
    problems: tuple[str, ...]
    """What it must do and did not, in our own words."""
    notes: tuple[str, ...]
    """How it differs from the documented sample; no verdict hangs on these."""
    answer: Answer | None
    duration: float
    recorded: bool
    """Whether a recorded sample was part of what it was held to."""


class CheckError(Exception):
    """A check that cannot be run at all."""


Send = Callable[[Probe], "httpx2.Response"]


def sender(
    protocol: str,
    base_url: str,
    model: str,
    key: str,
    *,
    timeout: float,
    directives: bool,
) -> Send:
    """A function that sends a probe with the vendor's SDK: no retry, no redirect, and no header
    the SDK took from the environment. `directives` adds each probe's directive, for a
    stuntllm server."""
    spec = PROTOCOLS[protocol]
    try:
        import httpx2

        if spec.sdk == "openai":
            from openai import APIStatusError, DefaultHttpxClient, OpenAI

            client_of: Callable[..., Any] = OpenAI
        else:
            from anthropic import Anthropic, APIStatusError, DefaultHttpxClient  # type: ignore[assignment]

            client_of = Anthropic
    except ImportError as error:
        raise CheckError(f"{error.name} is not installed: pip install 'stuntllm[check]'") from error
    credential = "authorization" if spec.sdk == "openai" else "x-api-key"

    def send(probe: Probe) -> httpx2.Response:
        used = WRONG_KEY if probe.wrong_key else key

        def only_ours(request: httpx2.Request) -> None:
            for name in list(request.headers):
                if name.lower() not in PASSED_THROUGH and not name.startswith("x-stainless-"):
                    del request.headers[name]
            request.headers[credential] = f"Bearer {used}" if spec.sdk == "openai" else used
            if directives and probe.directive:
                request.headers["x-stuntllm"] = json.dumps(probe.directive)

        with DefaultHttpxClient(
            event_hooks={"request": [only_ours]}, follow_redirects=False
        ) as http:
            client = client_of(
                api_key=used, base_url=base_url, max_retries=0, timeout=timeout, http_client=http
            )
            try:
                path = probe.route.replace("{model}", quote(model, safe=""))
                path = path.removeprefix(spec.base_path)
                response: httpx2.Response
                if probe.method == "GET":
                    response = client.get(path, cast_to=httpx2.Response)
                else:
                    response = client.post(
                        path, body={"model": model, **probe.request}, cast_to=httpx2.Response
                    )
            except APIStatusError as error:
                response = error.response
            response.read()
            return response

    return send


def answer_of(response: httpx2.Response) -> Answer:
    headers = {name.lower(): value for name, value in response.headers.items()}
    if headers.get("content-type", "").startswith("text/event-stream"):
        return Answer(response.status_code, headers, events=tuple(sse_of(response)))  # type: ignore[arg-type]
    try:
        body = response.json()
    except ValueError:
        body = None
    return Answer(response.status_code, headers, body=body)


def _holds(check: Callable[[Answer], bool], answer: Answer) -> bool:
    # An expectation reads an answer of any shape, so whatever it trips on is a "no".
    try:
        return bool(check(answer))
    except Exception:
        return False


def _against(sample: dict[str, Any], response: httpx2.Response) -> list[str]:
    """How an answer differs from a sample's shape: the first difference, or none."""
    try:
        expected = sample.get("response", {})
        if "body" in expected:
            assert_shape(response.json(), expected["body"])
        if "stream" in sample:
            assert_stream_shape(response, sample["stream"])  # type: ignore[arg-type]
    except (AssertionError, ValueError) as error:
        return [str(error)]
    return []


def judge(
    probe: Probe,
    response: httpx2.Response,
    documented: dict[str, Any] | None,
    recorded: dict[str, Any] | None,
) -> tuple[Verdict, tuple[str, ...], tuple[str, ...], Answer]:
    refused = probe.refused_by_vendor or probe.wrong_key
    try:
        answer, unread = answer_of(response), False
    except ValueError:
        headers = {name.lower(): value for name, value in response.headers.items()}
        answer, unread = Answer(response.status_code, headers), True
    if refused and 200 <= answer.status < 300:
        return Verdict.LOOSER, ("takes a request the vendor refuses",), (), answer
    if unread:
        return Verdict.FAIL, ("an event of the stream is not JSON",), (), answer
    if probe.optional and answer.status in UNSUPPORTED:
        return Verdict.UNSUPPORTED, (f"answers {answer.status}",), (), answer
    problems = [one.says for one in probe.must if not _holds(one.holds, answer)]
    if problems and "answers 200" in problems:
        problems = [f"answers {answer.status}, not 200"]
    notes = [one.says for one in probe.notes if not _holds(one.holds, answer)]
    if not problems and documented is not None:
        notes += _against(documented, response)
    if not problems and recorded is not None:
        problems += [
            f"differs from the recorded sample: {it}" for it in _against(recorded, response)
        ]
    verdict = Verdict.FAIL if problems else Verdict.PASS
    return verdict, tuple(problems), tuple(notes), answer


def run(protocol: str, send: Send, samples: Path | None = None) -> list[Result]:
    """Every probe of `protocol`, one after the other."""
    spec = PROTOCOLS[protocol]
    package = Path(corpus.__file__).parent.parent / "protocols" / protocol
    documented: dict[str, dict[str, Any]] = {}
    if spec.document:
        shipped = json.loads((package / "samples" / f"{spec.document}.json").read_text())
        documented = {sample["name"]: sample for sample in shipped["samples"]}
    private = corpus.private(samples) if samples else {}
    results = []
    for probe in spec.probes:
        recorded = private.get((protocol, probe.name))
        started = time.monotonic()
        try:
            response = send(probe)
        except CheckError:
            raise
        except Exception as error:
            # No answer at all: refused, reset, timed out, or not HTTP.
            problem = f"no answer: {type(error).__name__}"
            took = time.monotonic() - started
            results.append(Result(probe, Verdict.FAIL, (problem,), (), None, took, False))
            continue
        took = time.monotonic() - started
        verdict, problems, notes, answer = judge(
            probe, response, documented.get(probe.name), recorded
        )
        results.append(Result(probe, verdict, problems, notes, answer, took, recorded is not None))
    return results


def sdk_of(protocol: str) -> str:
    name = PROTOCOLS[protocol].sdk
    return f"{name} {version(name)}"
