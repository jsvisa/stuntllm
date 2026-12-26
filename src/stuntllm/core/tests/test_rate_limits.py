"""core.rate_limits: the values of a provider's rate-limit headers, set by a test."""

import asyncio

import pytest

from stuntllm.core.directives import Channel, DirectiveError, parse_directive
from stuntllm.core.faults import SUBSCRIPTION_LIMITS, ErrorKind, answer
from stuntllm.core.plan import RequestDescription, ResponsePlan, build_plan
from stuntllm.core.rate_limits import RateLimits, applied, usage_values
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


# --- the windows of a subscription ---


def test_a_window_says_what_is_used_and_when_it_resets() -> None:
    set_limits = limits({"five_hour": {"utilization": 0.4, "reset": 1735689600}})
    assert set_limits.value_of("five_hour", "utilization") == "0.4"
    assert set_limits.value_of("five_hour", "reset") == "1735689600"
    # The boundary is accepted: a window that resets now is a whole, not a mistake.
    assert limits({"five_hour": {"reset": 0}}).value_of("five_hour", "reset") == "0"
    assert set_limits.value_of("seven_day", "utilization") is None
    assert set_limits.value_of("seven_day", "reset") is None
    assert set_limits


@pytest.mark.parametrize(
    ("raw", "field", "expected"),
    [
        ({"utilization": 0.29}, "used_percent", "29"),
        ({"utilization": 0.345}, "used_percent", "34.5"),
        ({"utilization": 1}, "used_percent", "100"),
        ({"utilization": 0}, "used_percent", "0"),
        ({"utilization": 0.0035}, "used_percent", "0.35"),
        ({"utilization": 0.5, "reset": 99}, "window_minutes", "10080"),
        ({"utilization": 0.5, "reset": 99}, "utilization", "0.5"),
        ({"utilization": 0.5, "reset": 99}, "reset", "99"),
    ],
)
def test_what_a_window_answers_from_its_values(
    raw: dict[str, object], field: str, expected: str
) -> None:
    set_limits = limits({"seven_day": raw})
    assert set_limits.value_of("seven_day", field) == expected


def test_window_minutes_needs_one_value_to_be_sent() -> None:
    assert limits({"five_hour": {"reset": 99}}).value_of("five_hour", "window_minutes") == "300"
    assert (
        limits({"five_hour": {"utilization": 0}}).value_of("five_hour", "window_minutes") == "300"
    )


def test_a_field_a_window_does_not_have_is_none() -> None:
    set_limits = limits({"five_hour": {"utilization": 0.4}})
    assert set_limits.value_of("five_hour", "limit") is None
    assert set_limits.value_of("five_hour", "remaining") is None


@pytest.mark.parametrize(
    "raw",
    [
        {"five_hour": {"utilization": 1.5}},
        {"five_hour": {"utilization": "0.5"}},
        {"five_hour": {"reset": 1.5}},
        {"five_hour": {"reset": -1}},
        {"five_hour": {"used_percent": 50}},
        {"week": {"utilization": 0.5}},
        {"five_hour": True},
    ],
)
def test_a_window_value_that_cannot_be_read_is_refused(raw: dict[str, object]) -> None:
    with pytest.raises(DirectiveError):
        limits(raw)


def test_to_json_keeps_only_the_windows_that_are_set() -> None:
    set_limits = limits({"five_hour": {"utilization": 0.4}, "seven_day": {"reset": 1}})
    assert set_limits.to_json() == {"five_hour": {"utilization": 0.4}, "seven_day": {"reset": 1}}
    assert limits({"five_hour": {}}).to_json() == {}
    assert parse_directive({}).to_json()["rate_limits"] == {}


def test_usage_values_are_the_set_ones_in_the_tables_order() -> None:
    usage_names = (
        ("h-5h-util", "five_hour", "utilization"),
        ("h-5h-reset", "five_hour", "reset"),
        ("h-7d-util", "seven_day", "utilization"),
        ("h-7d-reset", "seven_day", "reset"),
    )
    set_limits = limits({"seven_day": {"utilization": 0.2}})
    assert usage_values(set_limits, usage_names) == (("h-7d-util", "0.2"),)
    assert usage_values(RateLimits(), usage_names) == ()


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
    def __init__(self) -> None:
        self.limited_plans: list[ResponsePlan] = []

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

    def limit_error(self, plan: ResponsePlan) -> Response:
        """The subscription limit's own answer, as a native codec would make it."""
        self.limited_plans.append(plan)
        return Response(status=429, headers=PLACEHOLDERS, body=b"{}")


def send(
    raw: dict[str, object],
    names: tuple[tuple[str, str, str], ...] = OPENAI,
    usage: tuple[tuple[str, str, str], ...] = (),
    answers: frozenset[ErrorKind] = frozenset(),
) -> tuple[Connection, Encoder]:
    """Answer the plan for `raw` over a fake connection; what was started on it, and the
    encoder that saw the plan."""
    plan = build_plan(parse_directive(raw), RequestDescription(protocol="test"), answers=answers)
    encoder = Encoder()
    connection = Connection()
    asyncio.run(answer(plan, encoder, connection, limit_headers=names, usage_headers=usage))  # type: ignore[arg-type]
    return connection, encoder


def test_an_answer_carries_the_values_on_the_codecs_headers() -> None:
    connection, _ = send({"rate_limits": {"requests": {"remaining": "42"}}})
    headers = dict(connection.started[0][1])
    assert headers["x-ratelimit-remaining-requests"] == "42"
    assert headers["x-ratelimit-limit-requests"] == "5000"


def test_an_error_carries_them_too() -> None:
    connection, _ = send({"fault": "429", "rate_limits": {"requests": {"remaining": "0"}}})
    status, headers = connection.started[0]
    assert status == 429
    assert dict(headers)["x-ratelimit-remaining-requests"] == "0"


def test_a_codec_that_names_no_headers_is_left_alone() -> None:
    started = send({"rate_limits": {"requests": {"remaining": "42"}}}, ())[0].started[0][1]
    assert list(started[: len(PLACEHOLDERS)]) == list(PLACEHOLDERS)


# --- through answer(): a subscription's usage headers, and its own answer ---


FIVE_HOUR = ("unified-5h-utilization", "five_hour", "utilization")


def test_a_usage_header_is_appended_when_a_window_is_set() -> None:
    connection, _ = send({"rate_limits": {"five_hour": {"utilization": 0.4}}}, usage=(FIVE_HOUR,))
    status, headers = connection.started[0]
    assert status == 200
    assert dict(headers)["unified-5h-utilization"] == "0.4"


def test_no_usage_header_without_a_window() -> None:
    connection, _ = send({"rate_limits": {"requests": {"remaining": "42"}}}, usage=(FIVE_HOUR,))
    assert "unified-5h-utilization" not in dict(connection.started[0][1])


def test_no_usage_header_where_the_codec_names_none() -> None:
    connection, _ = send({"rate_limits": {"five_hour": {"utilization": 0.4}}})
    assert not [name for name, _ in connection.started[0][1] if "unified" in name]


def test_a_subscription_limit_goes_through_limit_error_without_retry_after() -> None:
    connection, encoder = send(
        {"fault": "usage_limit", "rate_limits": {"five_hour": {"utilization": 1.0}}},
        usage=(FIVE_HOUR,),
        answers=frozenset(SUBSCRIPTION_LIMITS),
    )
    status, headers = connection.started[0]
    assert status == 429
    (plan,) = encoder.limited_plans
    assert plan.error is ErrorKind.USAGE_LIMIT
    assert dict(headers)["unified-5h-utilization"] == "1.0"
    assert "retry-after" not in dict(headers)
