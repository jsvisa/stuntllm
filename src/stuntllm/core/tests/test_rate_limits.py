"""core.rate_limits: the values of a provider's rate-limit headers, set by a test."""

import asyncio

import pytest

from stuntllm.core.directives import Channel, DirectiveError, parse_directive
from stuntllm.core.faults import ErrorKind, answer
from stuntllm.core.plan import RequestDescription, build_plan
from stuntllm.core.rate_limits import RateLimits, applied
from stuntllm.core.response import Response

OPENAI = (
    ("x-ratelimit-limit-requests", "requests", "limit"),
    ("x-ratelimit-remaining-requests", "requests", "remaining"),
    ("x-ratelimit-reset-requests", "requests", "reset"),
)
ANTHROPIC = (
    ("anthropic-ratelimit-requests-limit", "requests", "limit"),
    ("anthropic-ratelimit-requests-remaining", "requests", "remaining"),
    ("anthropic-ratelimit-output-tokens-remaining", "output_tokens", "remaining"),
)
PLACEHOLDERS = (
    ("x-request-id", "abc"),
    ("x-ratelimit-limit-requests", "5000"),
    ("x-ratelimit-remaining-requests", "4999"),
    ("x-ratelimit-reset-requests", "1ms"),
)


def limits(raw: dict[str, object]) -> RateLimits:
    return parse_directive({"rate_limits": raw}, Channel.BODY).rate_limits


def test_nothing_is_set_by_default() -> None:
    assert RateLimits() == limits({})
    assert not RateLimits()
    assert limits({}).to_json() == {}


def test_a_value_is_set_by_what_it_limits() -> None:
    set_limits = limits({"requests": {"remaining": "0", "reset": "7s"}, "tokens": {"limit": 100}})
    assert (
        set_limits.value_of("requests", "remaining"),
        set_limits.value_of("requests", "reset"),
    ) == (
        "0",
        "7s",
    )
    assert set_limits.value_of("tokens", "limit") == "100"
    assert set_limits.value_of("tokens", "remaining") is None
    assert set_limits.value_of("images", "limit") is None
    assert set_limits


def test_to_json_keeps_only_what_is_set() -> None:
    set_limits = limits({"requests": {"remaining": "0"}, "images": {"limit": 5}})
    assert set_limits.to_json() == {"requests": {"remaining": "0"}, "images": {"limit": 5}}
    assert parse_directive({}).to_json()["rate_limits"] == {}


@pytest.mark.parametrize(
    "raw",
    [
        {"requests": "many"},
        {"requests": {"remaining": 1.5}},
        {"requests": {"remaining": True}},
        {"requests": {"used": 1}},
        {"calls": {"remaining": 1}},
        {"remaining": "0"},
    ],
)
def test_a_value_that_cannot_be_read_is_refused(raw: dict[str, object]) -> None:
    with pytest.raises(DirectiveError):
        limits(raw)


def test_the_same_values_go_under_each_providers_own_names() -> None:
    """One directive, two providers: the value follows the header's meaning, not its place."""
    set_limits = limits({"requests": {"remaining": "3"}, "output_tokens": {"remaining": "12"}})
    openai = dict(applied(PLACEHOLDERS, set_limits, OPENAI))
    anthropic = dict(
        applied(
            [("anthropic-ratelimit-requests-remaining", "999")],
            set_limits,
            ANTHROPIC,
        )
    )
    assert openai == {
        "x-request-id": "abc",
        "x-ratelimit-limit-requests": "5000",
        "x-ratelimit-remaining-requests": "3",
        "x-ratelimit-reset-requests": "1ms",
    }
    assert anthropic == {"anthropic-ratelimit-requests-remaining": "3"}


def test_a_header_the_codec_does_not_send_is_not_added() -> None:
    set_limits = limits({"images": {"remaining": "0"}})
    assert applied(PLACEHOLDERS, set_limits, OPENAI) == PLACEHOLDERS
    assert applied(PLACEHOLDERS, RateLimits(), OPENAI) == PLACEHOLDERS
    assert applied(PLACEHOLDERS, set_limits, ()) == PLACEHOLDERS


# --- through answer(): an error and an answer both carry them ---


class Connection:
    def __init__(self) -> None:
        self.started: list[tuple[int, list[tuple[str, str]]]] = []
        self.body = b""

    async def start(self, status: int, headers: list[tuple[str, str]]) -> None:
        self.started.append((status, headers))

    async def write(self, data: bytes) -> None:
        self.body += data

    async def finish(self) -> None: ...

    async def drop(self) -> None: ...

    async def reset(self) -> None: ...


class Encoder:
    def encode(self, plan: object) -> Response:
        return Response(status=200, headers=PLACEHOLDERS, body=b"{}")

    async def stream(self, plan: object) -> list[bytes]:  # type: ignore[override]
        return []

    def stream_headers(self, plan: object) -> tuple[tuple[str, str], ...]:
        return PLACEHOLDERS

    def stream_error(self, plan: object, kind: ErrorKind, after: int) -> bytes:
        return b""

    def error(
        self,
        kind: ErrorKind,
        message: str | None = None,
        status: int | None = None,
        retry_after: int | None = None,
    ) -> Response:
        return Response(status=429, headers=PLACEHOLDERS, body=b"{}")


def send(raw: dict[str, object], names: tuple[tuple[str, str, str], ...]) -> Connection:
    """Answer the plan for `raw` over a fake connection; what was started on it."""
    plan = build_plan(parse_directive(raw), RequestDescription(protocol="test"))
    connection = Connection()
    asyncio.run(answer(plan, Encoder(), connection, limit_headers=names))  # type: ignore[arg-type]
    return connection


def test_an_answer_carries_the_values_on_the_codecs_headers() -> None:
    headers = dict(send({"rate_limits": {"requests": {"remaining": "42"}}}, OPENAI).started[0][1])
    assert headers["x-ratelimit-remaining-requests"] == "42"
    assert headers["x-ratelimit-limit-requests"] == "5000"


def test_an_error_carries_them_too() -> None:
    connection = send({"fault": "429", "rate_limits": {"requests": {"remaining": "0"}}}, OPENAI)
    status, headers = connection.started[0]
    assert status == 429
    assert dict(headers)["x-ratelimit-remaining-requests"] == "0"


def test_a_codec_that_names_no_headers_is_left_alone() -> None:
    started = send({"rate_limits": {"requests": {"remaining": "42"}}}, ()).started[0][1]
    assert list(started[: len(PLACEHOLDERS)]) == list(PLACEHOLDERS)
