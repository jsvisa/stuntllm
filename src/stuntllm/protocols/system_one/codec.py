"""System One, the decision API of open decision models such as Jev: `/api/alpha/decisions`
(OpenRouter's path) and `/v1/systemone`.

A decision request carries a shared `state` and independent `questions`, keyed by id. Each
question has a `type` (`noul` for a Boolean, `choice`, `score`), `instructions` and `criteria`.
The answer has the same ids: a Boolean's probability of true, a choice's selected option with
a probability for each option, a score's position on its rubric.

What is scripted is the answer, through the directive's `decision` key. Without one every
choice is uniform, which selects the first option; a test forces a candidate by giving the
option a probability, or a `choice`. The answer's usage is the directive's token counts.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any, ClassVar, Final, Literal

from pydantic import BaseModel

from stuntllm.core import models
from stuntllm.core.directives import DecisionAnswer, DecisionSpec, strings_of
from stuntllm.core.faults import ErrorKind
from stuntllm.core.plan import RequestDescription, ResponsePlan, token_hex
from stuntllm.core.rate_limits import RateLimitHeader
from stuntllm.core.response import Response
from stuntllm.protocols.base import Codec, IncomingRequest, RefusedError, Route, json_response

SELECTED_SHARE: Final = 0.9
"""The probability of the option a test selects with `choice` alone; the others share the rest."""

TOLERANCE: Final = 1e-6
"""How far a full distribution may be from summing to 1."""

ERRORS: Final[dict[ErrorKind, tuple[int, str]]] = {
    ErrorKind.INVALID_REQUEST: (400, "Invalid request"),
    ErrorKind.UNAUTHORIZED: (401, "No auth credentials found"),
    ErrorKind.CONTEXT_TOO_LONG: (400, "Input exceeds the model's maximum context length"),
    ErrorKind.RATE_LIMIT: (429, "Rate limit exceeded"),
    ErrorKind.SERVER_ERROR: (500, "Internal Server Error"),
    ErrorKind.OVERLOADED: (503, "No available model provider"),
}
"""`(status, message)` of each error kind: OpenRouter's `{"error": {"code", "message"}}`."""

KINDS: Final = ("noul", "choice", "score")


class Question(BaseModel):
    """One question of a request: its id and kind, and what a choice or a score may select."""

    model_config = models.STRICT

    id: str
    kind: Literal["noul", "choice", "score"]
    options: tuple[str, ...] = ()
    """A choice's option ids, in the order of its criteria; a score's level indexes as text."""


class DecisionRequest(RequestDescription):
    """A decision request: its questions, in the order of the body."""

    questions: tuple[Question, ...] = ()


def describe(protocol: str, operation: str, body: dict[str, Any]) -> DecisionRequest:
    """A decision request, as far as System One takes one; anything else is refused."""
    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise RefusedError(ErrorKind.INVALID_REQUEST, "model: a model id is required")
    raw = body.get("questions")
    if not isinstance(raw, dict) or not raw:
        raise RefusedError(
            ErrorKind.INVALID_REQUEST, "questions: at least one question is required"
        )
    questions = tuple(_question(name, item) for name, item in raw.items())
    return DecisionRequest(
        protocol=protocol,
        operation=operation,
        model=model,
        questions=questions,
        body_markers=tuple(place for place in (body.get("state"), raw) if any(strings_of(place))),
    )


def _question(name: str, item: object) -> Question:
    where = f"questions.{name}"
    if not isinstance(item, dict):
        raise RefusedError(ErrorKind.INVALID_REQUEST, f"{where}: must be an object")
    kind = item.get("type")
    if kind not in KINDS:
        raise RefusedError(
            ErrorKind.INVALID_REQUEST, f"{where}.type: must be one of {', '.join(KINDS)}"
        )
    criteria = item.get("criteria")
    if kind == "choice":
        if not isinstance(criteria, dict) or not criteria:
            raise RefusedError(
                ErrorKind.INVALID_REQUEST, f"{where}.criteria: needs at least one option"
            )
        return Question(id=name, kind="choice", options=tuple(criteria))
    if kind == "score":
        if not isinstance(criteria, list) or len(criteria) < 2:
            raise RefusedError(
                ErrorKind.INVALID_REQUEST, f"{where}.criteria: needs at least two levels"
            )
        return Question(
            id=name, kind="score", options=tuple(str(at) for at in range(len(criteria)))
        )
    return Question(id=name, kind="noul")


def _rounded(probability: float) -> float:
    """A probability without the noise of a subtraction: 1 - 0.9 is not 0.09999999999999998."""
    return round(probability, 9)


def _refuse(message: str) -> RefusedError:
    return RefusedError(ErrorKind.INVALID_REQUEST, f"directive decision: {message}")


def _distribution(question: Question, given: dict[str, float] | None) -> dict[str, float] | None:
    """The probability of each option: what was given, the rest shared by the others."""
    if given is None:
        return None
    unknown = [name for name in given if name not in question.options]
    if unknown:
        raise _refuse(
            f"question {question.id!r} has no option {unknown[0]!r} "
            f"(it has {', '.join(question.options)})"
        )
    rest = [name for name in question.options if name not in given]
    left = 1 - sum(given.values())
    if left < -TOLERANCE or (not rest and abs(left) > TOLERANCE):
        raise _refuse(f"the probabilities of question {question.id!r} must sum to 1")
    share = max(left, 0.0) / len(rest) if rest else 0.0
    return {name: _rounded(given.get(name, share)) for name in question.options}


def _selected(question: Question, spec: DecisionAnswer) -> tuple[str, dict[str, float]]:
    """The option a choice question selects, and the probability of each of its options."""
    options = question.options
    chosen = spec.choice
    if chosen is not None and chosen not in options:
        raise _refuse(
            f"question {question.id!r} has no option {chosen!r} (it has {', '.join(options)})"
        )
    probabilities = _distribution(question, spec.probabilities)
    if probabilities is None:
        if chosen is None:
            return options[0], {name: _rounded(1 / len(options)) for name in options}
        other = (1 - SELECTED_SHARE) / (len(options) - 1) if len(options) > 1 else 0.0
        share = SELECTED_SHARE if len(options) > 1 else 1.0
        return chosen, {name: _rounded(share if name == chosen else other) for name in options}
    if chosen is None:
        chosen = max(options, key=lambda name: probabilities[name])
    return chosen, probabilities


def _answer(question: Question, spec: DecisionAnswer) -> dict[str, Any]:
    if question.kind == "noul":
        return _confident({"type": "noul", "noul": 0.5 if spec.noul is None else spec.noul}, spec)
    if question.kind == "choice":
        chosen, probabilities = _selected(question, spec)
        picked: dict[str, Any] = {
            "type": "choice",
            "choice": chosen,
            "probabilities": probabilities,
        }
        return _confident(picked, spec, probabilities[chosen])
    levels = len(question.options)
    score = (levels - 1) / 2 if spec.score is None else spec.score
    if score > levels - 1:
        raise _refuse(f"the score of question {question.id!r} is at most {levels - 1}")
    rated: dict[str, Any] = {"type": "score", "score": score}
    spread = _distribution(question, spec.probabilities)
    if spread is not None:
        rated["probabilities"] = spread
    return _confident(rated, spec)


def _confident(
    body: dict[str, Any], spec: DecisionAnswer, default: float | None = None
) -> dict[str, Any]:
    confidence = spec.confidence if spec.confidence is not None else default
    return body if confidence is None else {**body, "confidence": confidence}


def answers_of(request: DecisionRequest, spec: DecisionSpec | None) -> dict[str, Any]:
    """The answer of each question, in the order of the request.

    A key the directive sets for one question has to fit it: an unknown question or option, a
    key of another kind of question, or a distribution that does not sum to 1 is refused, so
    a test that misspells an option learns it. A key set for every question applies to those
    it fits and is ignored by the others; one that fits no question is refused.
    """
    spec = spec or DecisionSpec()
    names = {question.id for question in request.questions}
    unknown = [name for name in spec.questions if name not in names]
    if unknown:
        raise _refuse(f"the request has no question {unknown[0]!r}")
    if spec.choice is not None or spec.probabilities is not None:
        kinds = {question.kind for question in request.questions}
        if "choice" not in kinds:
            raise _refuse("choice and probabilities answer a choice question, and there is none")
    answers: dict[str, Any] = {}
    for question in request.questions:
        merged = _merged(question, spec)
        answers[question.id] = _answer(question, merged)
    return answers


def _merged(question: Question, spec: DecisionSpec) -> DecisionAnswer:
    """The keys that answer a question: the shared ones that fit its kind, then its own."""
    shared = spec.model_dump(exclude={"questions"}, exclude_none=True)
    fits = {
        "noul": {"noul", "confidence"},
        "choice": {"choice", "probabilities", "confidence"},
        "score": {"score", "confidence"},
    }[question.kind]
    kept = {key: value for key, value in shared.items() if key in fits}
    own = spec.questions.get(question.id)
    if own is not None:
        own_keys = own.model_dump(exclude_none=True)
        allowed = fits | ({"probabilities"} if question.kind == "score" else set())
        misfit = [key for key in own_keys if key not in allowed]
        if misfit:
            raise _refuse(
                f"question {question.id!r} is a {question.kind} and takes no {misfit[0]!r}"
            )
        kept.update(own_keys)
    return DecisionAnswer.model_validate(kept)


def body_of(plan: ResponsePlan) -> dict[str, Any]:
    """A System One answer: the model's id, the answers and the usage."""
    request = plan.request
    assert isinstance(request, DecisionRequest)
    usage = plan.usage
    return {
        "id": plan.id,
        "model": request.model,
        "answers": answers_of(request, plan.directive.decision),
        "usage": {
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "total_tokens": usage.input_tokens + usage.output_tokens,
        },
    }


class SystemOneCodec(Codec):
    """System One: one JSON answer, never a stream."""

    name: ClassVar[str] = "system_one"
    rate_limit_headers: ClassVar[tuple[RateLimitHeader, ...]] = ()

    def routes(self) -> tuple[Route, ...]:
        return (
            Route("POST", "/api/alpha/decisions", "decisions"),
            Route("POST", "/v1/systemone", "systemone"),
        )

    def parse(self, request: IncomingRequest) -> RequestDescription:
        body = request.json
        if body is None:
            raise RefusedError(ErrorKind.INVALID_REQUEST, "the request body must be a JSON object")
        return describe(self.name, request.operation, body)

    def settle(self, request: RequestDescription, directive: Any) -> RequestDescription:
        """Refuse a `decision` that does not fit the request, before an answer is built."""
        if isinstance(request, DecisionRequest):
            answers_of(request, directive.decision)
        return request

    def encode(self, plan: ResponsePlan) -> Response:
        return json_response(body_of(plan), (("x-request-id", plan.id),))

    def stream(self, plan: ResponsePlan) -> AsyncIterator[bytes]:
        """System One has no stream, so a decision request is never a streaming one."""
        raise NotImplementedError("System One does not stream")

    def stream_headers(self, plan: ResponsePlan) -> Sequence[tuple[str, str]]:
        return ()

    def stream_error(self, plan: ResponsePlan, kind: ErrorKind, after: int) -> bytes:
        raise NotImplementedError("System One does not stream")

    def error(
        self,
        kind: ErrorKind,
        message: str | None = None,
        status: int | None = None,
        retry_after: int | None = None,
    ) -> Response:
        default_status, opening = ERRORS[kind]
        headers = [("x-request-id", token_hex())]
        if kind is ErrorKind.RATE_LIMIT:
            headers.append(("retry-after", str(retry_after if retry_after is not None else 1)))
        code = default_status if status is None else status
        return json_response(
            {"error": {"code": code, "message": message or opening}}, headers, code
        )
