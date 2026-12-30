"""The lines of a batch are many shapes out of one request: what they cost is bounded for the
batch as a whole, and an ordinary batch is shaped throughout."""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from stuntllm.core import instances
from stuntllm.testing import Running, running
from stuntllm.vendors.tests.test_usage import claude_at, gpt_at

PROVIDERS: dict[str, Any] = {
    "anthropic": {
        "prefix": "anthropic",
        "protocols": ["anthropic_messages", "anthropic_batches"],
        "unknown_models": "answer",
        "models": {"claude-plain": {}},
    },
    "openai": {
        "prefix": "oa",
        "protocols": ["openai_chat", "openai_batch", "openai_files"],
        "models": {"gpt-plain": {}},
    },
}


class Line(BaseModel):
    name: str
    qty: int


class Order(BaseModel):
    id: str
    lines: list[Line]
    note: str | None
    tags: list[str]


ORDER = Order.model_json_schema()
MESSAGES = [{"role": "user", "content": "hi"}]


def costly(tag: object) -> dict[str, Any]:
    """A schema that is small to send and much work to fill, different for each `tag`."""
    number = {"type": "number", "minimum": 0, "maximum": 9, "multipleOf": 1}
    row = {"type": "array", "minItems": 20, "items": {"$ref": "#/$defs/n"}}
    return {
        "title": f"t{tag}",
        "type": "array",
        "minItems": 20,
        "items": row,
        "$defs": {"n": number},
    }


def chat(schema: dict[str, Any], model: str | None = "gpt-plain") -> dict[str, Any]:
    body: dict[str, Any] = {
        "messages": MESSAGES,
        "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": schema}},
    }
    if model is not None:
        body["model"] = model
    return body


def wrapped(schema: dict[str, Any]) -> dict[str, Any]:
    """A tool's parameters that hold `schema`, with its definitions at the root."""
    inner = {key: value for key, value in schema.items() if key != "$defs"}
    found = {"type": "object", "properties": {"v": inner}, "required": ["v"]}
    return {**found, "$defs": schema["$defs"]} if "$defs" in schema else found


def forced(schema: dict[str, Any], model: str = "claude-plain") -> Any:
    return {
        "model": model,
        "max_tokens": 64,
        "messages": MESSAGES,
        "tools": [{"name": "f", "input_schema": wrapped(schema)}],
        "tool_choice": {"type": "any"},
    }


def openai_batch(url: str, bodies: list[dict[str, Any]]) -> str:
    lines = "\n".join(
        json.dumps(
            {"custom_id": str(n), "method": "POST", "url": "/v1/chat/completions", "body": body}
        )
        for n, body in enumerate(bodies)
    )
    with gpt_at(url) as gpt:
        file = gpt.files.create(file=("in.jsonl", lines.encode()), purpose="batch")
        return gpt.batches.create(
            input_file_id=file.id, endpoint="/v1/chat/completions", completion_window="24h"
        ).id


def openai_answers(url: str, batch: str) -> list[str | None]:
    """Each line's content in the order of the lines; None for a line that failed."""
    with gpt_at(url) as gpt:
        job = gpt.batches.retrieve(batch)
        found: dict[int, str | None] = {}
        for file in (job.output_file_id, job.error_file_id):
            if file is None:
                continue
            for one in gpt.files.content(file).text.splitlines():
                line = json.loads(one)
                choices = line["response"]["body"].get("choices")
                found[int(line["custom_id"])] = choices and choices[0]["message"]["content"]
    return [found[n] for n in sorted(found)]


def claude_batch(url: str, params: list[Any]) -> str:
    with claude_at(url) as claude:
        return claude.messages.batches.create(
            requests=[{"custom_id": str(n), "params": one} for n, one in enumerate(params)]
        ).id


def claude_answers(url: str, batch: str) -> list[Any]:
    """Each request's tool input; None for one that was not answered with a call."""
    with claude_at(url) as claude:
        claude.messages.batches.retrieve(batch)
        results = list(claude.messages.batches.results(batch))
    return [
        next((block.input for block in r.result.message.content if block.type == "tool_use"), None)
        if r.result.type == "succeeded"
        else None
        for r in results
    ]


def held(mock: Running, protocol: str) -> list[Any]:
    """The batches a codec keeps, as it keeps them: what was filled at create, and the results."""
    codec = next(codec for codec, _ in mock.app.routes if codec.name == protocol)
    return codec.jobs.all()  # type: ignore[attr-defined,no-any-return]


def shaped(content: str | None) -> bool:
    return content is not None and content.startswith(("{", "["))


@pytest.fixture(scope="module")
def mock() -> Iterator[Running]:
    with running(providers=PROVIDERS, log_capacity=10) as found:
        yield found


@pytest.fixture
def url(mock: Running) -> str:
    mock.reset()
    return mock.url


@pytest.fixture
def work(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The steps each instance built in this test took."""
    spent: list[int] = []
    build = instances._instance

    def counted(schema: object, also: tuple[object, ...], budget: Any) -> Any:
        had = budget.left
        try:
            return build(schema, also, budget)
        finally:
            spent.append(had - max(budget.left, 0))

    monkeypatch.setattr(instances, "_instance", counted)
    return spent


def test_an_ordinary_openai_batch_is_shaped_throughout(url: str, work: list[int]) -> None:
    batch = openai_batch(url, [chat(ORDER)] * 1000)
    answers = openai_answers(url, batch)
    assert len(answers) == 1000
    assert all(Order.model_validate_json(one or "") for one in answers)
    # One schema is filled once.
    assert len(work) == 1


def test_an_ordinary_message_batch_is_shaped_throughout(url: str, work: list[int]) -> None:
    batch = claude_batch(url, [forced(ORDER)] * 1000)
    answers = claude_answers(url, batch)
    assert len(answers) == 1000
    assert all(Order.model_validate(one["v"]) for one in answers)
    assert len(work) == 1


def test_many_different_small_schemas_are_all_shaped(url: str) -> None:
    schemas = [{**ORDER, "title": f"order {n}"} for n in range(1000)]
    answers = openai_answers(url, openai_batch(url, [chat(one) for one in schemas]))
    assert len(answers) == 1000
    assert all(map(shaped, answers))


@pytest.mark.parametrize("vendor", ["openai", "anthropic"])
def test_a_batch_shares_one_budget_and_answers_the_same_again(
    url: str, vendor: str, work: list[int]
) -> None:
    if vendor == "openai":
        batch = openai_batch(url, [chat(costly(n)) for n in range(100)])
        read = openai_answers
    else:
        batch = claude_batch(url, [forced(costly(n)) for n in range(100)])
        read = claude_answers
    first = read(url, batch)
    spent = sum(work)
    assert spent <= instances.BATCH_STEPS
    # The first lines are shaped, and once the budget is spent the rest are not.
    done = [one is not None and (vendor == "anthropic" or shaped(one)) for one in first]
    assert done[0]
    assert not done[-1]
    assert done == sorted(done, reverse=True)
    again = read(url, batch)
    assert [shaped(one) if vendor == "openai" else one for one in again] == [
        shaped(one) if vendor == "openai" else one for one in first
    ]
    assert sum(work) == spent


@pytest.mark.parametrize("vendor", ["openai", "anthropic"])
def test_a_list_of_batches_fills_nothing(url: str, vendor: str, work: list[int]) -> None:
    for at in range(3):
        if vendor == "openai":
            openai_batch(url, [chat(costly(at))])
        else:
            claude_batch(url, [forced(costly(at))])
    built = len(work)
    with gpt_at(url) as gpt, claude_at(url) as claude:
        if vendor == "openai":
            list(gpt.batches.list())
        else:
            list(claude.messages.batches.list())
    assert (built, len(work)) == (3, 3)


def test_the_content_one_batch_repeats_is_bounded(url: str) -> None:
    long = {"type": "string", "minLength": 10_000}
    answers = openai_answers(url, openai_batch(url, [chat(long)] * 1000))
    lengths = [len(one or "") for one in answers if shaped(one) or (one or "").startswith('"')]
    # The allowance, and what the lines' schemas earn: nothing near 1,000 such strings.
    sent = 1000 * len(json.dumps(long))
    assert 0 < sum(lengths) <= instances.BATCH_CHARACTERS + sent
    assert len(lengths) < 500


@pytest.mark.parametrize("vendor", ["openai", "anthropic"])
def test_a_large_batch_of_one_small_schema_is_shaped_throughout(
    url: str, vendor: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Far less than the lines' instances come to: what each line sends pays for its own.
    monkeypatch.setattr(instances, "BATCH_CHARACTERS", 200)
    if vendor == "openai":
        answers = openai_answers(url, openai_batch(url, [chat(ORDER)] * 200))
        assert all(Order.model_validate_json(one or "") for one in answers)
    else:
        answers = claude_answers(url, claude_batch(url, [forced(ORDER)] * 200))
        assert all(Order.model_validate(one["v"]) for one in answers)
    assert len(answers) == 200


def test_a_refused_line_is_neither_shaped_nor_charged(
    url: str, monkeypatch: pytest.MonkeyPatch, work: list[int]
) -> None:
    # Room for one costly instance and no more.
    monkeypatch.setattr(instances, "BATCH_STEPS", instances.STEPS)
    refused = [chat(costly(1), "gpt-absent"), chat(costly(2), ""), chat(costly(3), None)]
    answers = openai_answers(url, openai_batch(url, [*refused, chat(ORDER)]))
    assert answers[:3] == [None, None, None]
    assert Order.model_validate_json(answers[3] or "")
    assert len(work) == 1


def test_a_refused_request_of_a_message_batch_is_not_charged(work: list[int]) -> None:
    provider = {
        "prefix": "anthropic",
        "protocols": ["anthropic_batches"],
        "models": {"claude-plain": {}},
    }
    with running(providers={"anthropic": provider}) as mock:
        params = [forced(costly(1), "claude-absent"), forced({"type": "string"}, "")]
        answers = claude_answers(
            mock.url, claude_batch(mock.url, [*params, forced({"type": "integer"})])
        )
    assert answers == [None, None, {"v": 0}]
    assert len(work) == 1


@pytest.mark.parametrize("vendor", ["openai", "anthropic"])
def test_a_defaults_table_that_scripts_the_answer_leaves_batch_lines(vendor: str) -> None:
    with running(providers=PROVIDERS, defaults={"text": "pong"}) as mock:
        if vendor == "openai":
            assert openai_answers(mock.url, openai_batch(mock.url, [chat(ORDER)])) == ["pong"]
        else:
            batch = claude_batch(mock.url, [forced({"type": "string"})])
            assert claude_answers(mock.url, batch) == [None]


@pytest.mark.parametrize("vendor", ["openai", "anthropic"])
def test_shaped_false_turns_it_off_for_batch_lines(vendor: str) -> None:
    with running(providers=PROVIDERS, usage={"shaped": False}) as mock:
        if vendor == "openai":
            (answer,) = openai_answers(mock.url, openai_batch(mock.url, [chat(ORDER)]))
            assert not shaped(answer)
        else:
            batch = claude_batch(mock.url, [forced({"type": "string"})])
            assert claude_answers(mock.url, batch) == [None]


# --- one instance a schema ---

ROWS = {
    "type": "object",
    "required": ["rows"],
    "properties": {"rows": {"type": "array", "minItems": 3, "items": {"type": "object"}}},
}


def test_the_lines_of_one_schema_share_its_instance(url: str, mock: Running) -> None:
    tool = {"type": "function", "function": {"name": "f", "parameters": ROWS}}
    called = {
        "model": "gpt-plain",
        "messages": MESSAGES,
        "tools": [tool],
        "tool_choice": "required",
    }
    openai_batch(url, [called, chat(ROWS)] * 20)
    claude_batch(url, [forced(ROWS)] * 20)
    (lines,) = held(mock, "openai_batch")
    calls = [lines.payload.shapes[n]["tool_calls"][0]["input"]["rows"] for n in range(0, 40, 2)]
    texts = [lines.payload.shapes[n]["text"] for n in range(1, 40, 2)]
    (requests,) = held(mock, "anthropic_batches")
    inputs = [one["tool_calls"][0]["input"]["v"] for one in requests.payload.shapes.values()]
    for found in (calls, texts, inputs):
        assert len(found) == 20
        assert all(one is found[0] for one in found)


@pytest.mark.parametrize("vendor", ["openai", "anthropic"])
def test_answering_leaves_a_shared_instance_as_it_was(vendor: str) -> None:
    # A defaults table is laid over every line's content on its way to the answer.
    with running(providers=PROVIDERS, defaults={"tag": "run"}) as mock:
        if vendor == "openai":
            tool = {"type": "function", "function": {"name": "f", "parameters": ROWS}}
            body = {
                "model": "gpt-plain",
                "messages": MESSAGES,
                "tools": [tool],
                "tool_choice": "required",
            }
            batch = openai_batch(mock.url, [body] * 3)
            (job,) = held(mock, "openai_batch")
        else:
            batch = claude_batch(mock.url, [forced(ROWS)] * 3)
            (job,) = held(mock, "anthropic_batches")
        before = copy.deepcopy(job.payload.shapes)
        if vendor == "openai":
            with gpt_at(mock.url) as gpt:
                done = gpt.batches.retrieve(batch)
                assert done.output_file_id is not None
                output = gpt.files.content(done.output_file_id).text.splitlines()
            found = [
                json.loads(
                    json.loads(one)["response"]["body"]["choices"][0]["message"]["tool_calls"][0][
                        "function"
                    ]["arguments"]
                )
                for one in output
            ]
        else:
            claude_answers(mock.url, batch)
            found = claude_answers(mock.url, batch)
            found = [one["v"] for one in found]
        assert found == [{"rows": [{}, {}, {}]}] * 3
        assert job.payload.shapes == before


def test_a_message_batch_keeps_its_results_as_they_are_sent(url: str, mock: Running) -> None:
    # A Message kept as objects holds its own copy of the instance, one for every line.
    batch = claude_batch(url, [forced(ROWS)] * 3)
    assert claude_answers(url, batch) == [{"v": {"rows": [{}, {}, {}]}}] * 3
    (job,) = held(mock, "anthropic_batches")
    assert all(isinstance(line, bytes) for line in job.result.lines)


# --- only a shape that can be used is filled ---

SCRIPT = '[[stuntllm:{"text": "pong"}]]'


@pytest.mark.parametrize("vendor", ["openai", "anthropic"])
def test_a_line_with_a_directive_is_neither_filled_nor_charged(
    url: str, vendor: str, monkeypatch: pytest.MonkeyPatch, work: list[int]
) -> None:
    # Room for one costly instance and no more.
    monkeypatch.setattr(instances, "BATCH_STEPS", instances.STEPS)
    said = [{"role": "user", "content": SCRIPT}]
    # One that cannot be read is a directive too: its line errors.
    broken = [{"role": "user", "content": "[[stuntllm:{]]"}]
    if vendor == "openai":
        bodies = [{**chat(costly(n)), "messages": said} for n in range(20)]
        bodies.append({**chat(costly(20)), "messages": broken})
        answers = openai_answers(url, openai_batch(url, [*bodies, chat(ORDER)]))
        assert answers[:21] == ["pong"] * 20 + [None]
        assert Order.model_validate_json(answers[21] or "")
    else:
        params = [{**forced(costly(n)), "messages": said} for n in range(20)]
        params.append({**forced(costly(20)), "messages": broken})
        found = claude_answers(url, claude_batch(url, [*params, forced(ORDER)]))
        assert found[:21] == [None] * 21
        assert Order.model_validate(found[21]["v"])
    assert len(work) == 1


@pytest.mark.parametrize("vendor", ["openai", "anthropic"])
@pytest.mark.parametrize(
    "options",
    [{"usage": {"shaped": False}}, {"defaults": {"text": "pong"}}],
    ids=["shaped false", "scripting defaults"],
)
def test_nothing_is_filled_where_no_line_is_shaped(
    vendor: str, options: dict[str, Any], work: list[int]
) -> None:
    with running(providers=PROVIDERS, **options) as mock:
        if vendor == "openai":
            openai_batch(mock.url, [chat(ORDER)])
        else:
            claude_batch(mock.url, [forced(ORDER)])
    assert work == []


@pytest.mark.parametrize("vendor", ["openai", "anthropic"])
def test_a_refused_line_with_a_shape_to_fill_is_not_filled(vendor: str, work: list[int]) -> None:
    # Refusals the shape could still be filled for: the model is listed but not served on the
    # line's API, or the line names none and the provider answers unknown models.
    providers = {
        "anthropic": PROVIDERS["anthropic"],
        "openai": {
            "prefix": "oa",
            "protocols": ["openai_batch", "openai_files", "openai_embeddings"],
            "unknown_models": "answer",
            "models": {"gpt-plain": {}, "embed": {"protocols": ["openai_embeddings"]}},
        },
    }
    with running(providers=providers) as mock:
        if vendor == "openai":
            bodies = [chat(ORDER, "embed"), chat(ORDER, None)]
            assert openai_answers(mock.url, openai_batch(mock.url, bodies)) == [None, None]
        else:
            nameless = forced(ORDER)
            del nameless["model"]
            # The SDK holds a request to its types, which name a model.
            answer = httpx.post(
                f"{mock.url}/anthropic/v1/messages/batches",
                json={"requests": [{"custom_id": "0", "params": nameless}]},
                headers={"anthropic-version": "2023-06-01", "x-api-key": "x"},
            )
            assert claude_answers(mock.url, answer.json()["id"]) == [None]
    assert work == []


@pytest.mark.parametrize("vendor", ["openai", "anthropic"])
def test_a_line_of_an_unlisted_model_and_a_bad_body_fails_as_its_route_does(vendor: str) -> None:
    # The route holds the body to the schema before it looks the model up.
    providers = {
        "anthropic": {
            "prefix": "anthropic",
            "protocols": ["anthropic_messages", "anthropic_batches"],
            "models": {"claude-plain": {}},
        },
        "openai": PROVIDERS["openai"],
    }
    headers = {"anthropic-version": "2023-06-01", "x-api-key": "x"}
    with running(providers=providers) as mock, httpx.Client(base_url=mock.url) as client:
        if vendor == "openai":
            bad = {"model": "gpt-absent", "messages": 5}
            route = client.post("/oa/v1/chat/completions", json=bad)
            batch = openai_batch(mock.url, [bad])
            with gpt_at(mock.url) as gpt:
                job = gpt.batches.retrieve(batch)
                assert job.error_file_id is not None
                line = json.loads(gpt.files.content(job.error_file_id).text)["response"]
            assert (line["status_code"], line["body"]) == (route.status_code, route.json())
        else:
            bad = {"model": "claude-absent", "max_tokens": 9, "messages": 5}
            route = client.post("/anthropic/v1/messages", json=bad, headers=headers)
            batch = claude_batch(mock.url, [bad])
            with claude_at(mock.url) as claude:
                claude.messages.batches.retrieve(batch)
                (result,) = claude.messages.batches.results(batch)
            error = result.result.error.error  # type: ignore[union-attr]
            assert {"type": error.type, "message": error.message} == route.json()["error"]
        assert route.status_code == 400
