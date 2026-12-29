"""OpenAI's official SDK as the client: an answer is right only if the SDK parses it."""

from __future__ import annotations

import json
from typing import Any

import openai
import pytest
from openai import OpenAI

MODEL = "gpt-test"


def marker(**directive: Any) -> str:
    return "[[stuntllm:" + json.dumps(directive) + "]]"


def ask(**directive: Any) -> str:
    return f"hello {marker(**directive)}"


def test_response(openai_client: OpenAI) -> None:
    response = openai_client.responses.create(model=MODEL, input=ask())
    assert response.object == "response"
    assert response.status == "completed"
    assert response.id.startswith("resp_")
    assert response.model == MODEL
    assert response.output_text == "ok"
    assert response.output[0].type == "message"
    assert response.output[0].role == "assistant"


def test_every_usage_field(openai_client: OpenAI) -> None:
    directive = {
        "input": 1000,
        "output": 200,
        "cache_read": 300,
        "cache_write": 400,
        "reasoning": 50,
    }
    usage = openai_client.responses.create(model=MODEL, input=ask(**directive)).usage
    assert usage is not None
    assert usage.input_tokens == 1000
    assert usage.output_tokens == 200
    assert usage.total_tokens == 1200
    assert usage.input_tokens_details.cached_tokens == 300
    assert usage.input_tokens_details.cache_write_tokens == 400
    assert usage.output_tokens_details.reasoning_tokens == 50


def test_function_call(openai_client: OpenAI) -> None:
    call = {"name": "get_weather", "input": {"city": "Paris", "days": 3}}
    response = openai_client.responses.create(model=MODEL, input=ask(text="", tool_calls=[call]))
    item = response.output[0]
    assert item.type == "function_call"
    assert item.call_id.startswith("call_")
    assert item.name == "get_weather"
    assert json.loads(item.arguments) == {"city": "Paris", "days": 3}


def test_reasoning(openai_client: OpenAI) -> None:
    response = openai_client.responses.create(
        model=MODEL,
        input=ask(thinking="first the weather", text="calling"),
        reasoning={"effort": "low", "summary": "auto"},
    )
    assert [item.type for item in response.output] == ["reasoning", "message"]
    assert response.output[0].summary[0].text == "first the weather"
    assert response.output_text == "calling"


def test_stream(openai_client: OpenAI) -> None:
    with openai_client.responses.stream(
        model=MODEL, input=ask(text="Hi there", input=7, output=2)
    ) as stream:
        events = [event.type for event in stream]
        final = stream.get_final_response()
    assert events == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.content_part.added",
        "response.output_text.delta",
        "response.output_text.delta",
        "response.output_text.done",
        "response.content_part.done",
        "response.output_item.done",
        "response.completed",
    ]
    assert final.output_text == "Hi there"
    assert (final.usage.input_tokens, final.usage.output_tokens) == (7, 2)


def test_a_streaming_request_may_also_be_read_as_plain_events(openai_client: OpenAI) -> None:
    stream = openai_client.responses.create(model=MODEL, input=ask(text="Hi"), stream=True)
    events = [event.type for event in stream]
    assert events[0] == "response.created"
    assert events[-1] == "response.completed"


def test_stream_tool_arguments_arrive_split(openai_client: OpenAI) -> None:
    call = {"name": "get_weather", "input": {"city": "Paris"}}
    with openai_client.responses.stream(
        model=MODEL, input=ask(text="", tool_calls=[call])
    ) as stream:
        deltas = [
            event for event in stream if event.type == "response.function_call_arguments.delta"
        ]
        final = stream.get_final_response()
    pieces = [event.delta for event in deltas]
    assert len(pieces) > 1
    assert json.loads("".join(pieces)) == {"city": "Paris"}
    assert json.loads(final.output[0].arguments) == {"city": "Paris"}


def test_rate_limit(openai_client: OpenAI) -> None:
    with pytest.raises(openai.RateLimitError) as caught:
        openai_client.responses.create(model=MODEL, input=ask(fault="429", retry_after=0))
    assert (caught.value.status_code, caught.value.code) == (429, "rate_limit_exceeded")


def test_a_subscription_limit_is_a_rate_limit_to_the_sdk(openai_client: OpenAI) -> None:
    with pytest.raises(openai.RateLimitError) as caught:
        openai_client.responses.create(model=MODEL, input=ask(fault="usage_limit"))
    assert caught.value.status_code == 429
    assert caught.value.body["type"] == "usage_limit_reached"


def test_overloaded(openai_client: OpenAI) -> None:
    with pytest.raises(openai.APIStatusError) as caught:
        openai_client.responses.create(model=MODEL, input=ask(fault="529"))
    assert caught.value.status_code == 503


def test_server_error(openai_client: OpenAI) -> None:
    with pytest.raises(openai.InternalServerError) as caught:
        openai_client.responses.create(model=MODEL, input=ask(fault="500"))
    assert caught.value.status_code == 500


def test_context_too_long(openai_client: OpenAI) -> None:
    with pytest.raises(openai.BadRequestError) as caught:
        openai_client.responses.create(model=MODEL, input=ask(fault="context_too_long"))
    assert caught.value.code == "context_length_exceeded"


def test_content_filter(openai_client: OpenAI) -> None:
    response = openai_client.responses.create(
        model=MODEL, input=ask(text="No", fault="content_filter")
    )
    assert response.status == "incomplete"
    assert response.incomplete_details.reason == "content_filter"
    assert response.output == []


def test_a_bad_directive_says_what_is_wrong(openai_client: OpenAI) -> None:
    with pytest.raises(openai.BadRequestError) as caught:
        openai_client.responses.create(model=MODEL, input=ask(fault="teapot"))
    assert "fault" in caught.value.message
    assert "body channel" in caught.value.message


def test_reset_is_a_connection_error(openai_client: OpenAI) -> None:
    with pytest.raises(openai.APIConnectionError):
        openai_client.responses.create(model=MODEL, input=ask(fault="reset"))


def test_a_cut_stream_ends_before_the_response_completes(openai_client: OpenAI) -> None:
    seen: list[str] = []

    def read() -> None:
        with openai_client.responses.stream(
            model=MODEL, input=ask(text="abcdefghijkl", fault="cut")
        ) as stream:
            seen.extend(event.type for event in stream)

    with pytest.raises(openai.APIConnectionError):
        read()
    assert "response.completed" not in seen


def test_midstream_fails_the_response(openai_client: OpenAI) -> None:
    seen: list[str] = []

    def read() -> None:
        with openai_client.responses.stream(
            model=MODEL, input=ask(text="abcdefghijkl", fault="midstream")
        ) as stream:
            seen.extend(event.type for event in stream)

    read()
    assert seen[-1] == "response.failed"


def test_a_body_the_api_refuses_is_refused_in_its_words(openai_client: OpenAI) -> None:
    with pytest.raises(openai.BadRequestError, match=r"Unknown parameter: 'bogus'\."):
        openai_client.responses.create(model=MODEL, input=ask(), extra_body={"bogus": 1})


@pytest.mark.parametrize("stream", [False, True])
def test_retrieve_and_delete(openai_client: OpenAI, stream: bool) -> None:
    if stream:
        with openai_client.responses.stream(model=MODEL, input=ask(text="Hi there")) as events:
            created_id = events.get_final_response().id
    else:
        created_id = openai_client.responses.create(model=MODEL, input=ask(text="Hi there")).id

    kept = openai_client.responses.retrieve(created_id)
    assert (kept.id, kept.status, kept.output_text) == (created_id, "completed", "Hi there")

    openai_client.responses.delete(created_id)
    with pytest.raises(openai.NotFoundError):
        openai_client.responses.retrieve(created_id)
