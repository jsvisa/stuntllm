# stuntllm

A mock server for LLM provider APIs. A gateway, SDK or agent under test points its `api_base`
at stuntllm instead of a real provider, and each test says in the request itself what the
"provider" should answer: the content blocks, the usage numbers, the error, the fault. It
stands in for the provider the way a stunt double stands in for an actor: the shape is exact,
the content is scripted.

- It speaks each provider's wire protocol: Anthropic, OpenAI (Realtime included), Amazon
  Bedrock, the Gemini API and Vertex AI, Azure OpenAI and the OpenAI-compatible providers.
- A test sets every usage field, so billing and cost code can be checked to the cent.
- A test injects faults a real provider produces rarely and never on demand.
- The system under test needs no configuration beyond `api_base`.

## Run it

```sh
docker run --rm -p 8000:8000 jsvisa/stuntllm:latest
```

Without Docker, the package is on PyPI: `uvx stuntllm --port 8000`, or `pip install stuntllm`
and then `stuntllm`. From a checkout it is `uv sync` and then `uv run stuntllm`. Flags,
environment variables and the configuration file are in [Configuration][configuration].

## Point a client at it

Only the base URL changes. Any key works: the mock looks at no credential.

```python
import anthropic
from openai import OpenAI

claude = anthropic.Anthropic(base_url="http://127.0.0.1:8000", api_key="stuntllm")
gpt = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="stuntllm")
```

Bedrock is the one exception: it checks that the `Authorization` header has SigV4's form, as
the real service does, so send any AWS-style key or a header of that shape.

One page per client, with the environment variable or argument in Python, TypeScript and Go:
[OpenAI][openai], [Anthropic][anthropic-page], [Google Gen AI][genai], [AWS][aws]. To start
the mock from a test in any language: [Testcontainers][testcontainers].

## Script an answer

Without a directive the answer is a fixed default: the text `ok`, usage of 10 input tokens
and 5 output tokens, `end_turn` / `stop`.

A directive is a JSON object. Put its marker in the request, as a test would in a prompt:

```python
marker = '[[stuntllm:{"input": 1000, "output": 200, "cache_read": 300, "text": "Hello!"}]]'
message = claude.messages.create(
    model="claude-sonnet-4-5",
    max_tokens=64,
    messages=[{"role": "user", "content": f"What do you say? {marker}"}],
)
assert message.content[0].text == "Hello!"
assert message.usage.input_tokens == 1000
assert message.usage.cache_read_input_tokens == 300
```

The same directive means the same thing on every protocol. The same marker in a Chat
Completions request answers `"Hello!"` with `prompt_tokens: 1000` and
`prompt_tokens_details.cached_tokens: 300`.

To script a fault instead, change the directive:

```python
messages = [{"role": "user", "content": 'hi [[stuntllm:{"fault": "429", "retry_after": 7}]]'}]
```

[The directive][directive] has every key and fault, and the URL and header it can travel in.

## In a test process

Inside a Python test there is no process to start and no port to pick: the mock runs on a
thread of the test's own process, and nothing beyond the package is needed for it.

```python
from openai import OpenAI
from stuntllm.testing import running

with running() as mock, OpenAI(base_url=mock.url + "/v1", api_key="stuntllm") as gpt:
    gpt.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": 'hi [[stuntllm:{"input": 100, "tag": "t1"}]]'}],
    )
    entry = mock.requests(tag="t1")[0]

assert entry["usage"]["input_tokens"] == 100
```

`mock.url` is the base URL, `mock.requests()` the request log as `GET /stuntllm/requests`
gives it, and `mock.reset()` forgets everything received so far. A request is in the log by
the time the client's call has returned. The mock stops on leaving the `with` block, and two
can run side by side, each on a port of its own with a log of its own.

Under pytest the fixture `stuntllm` is the same mock, a new one for each test:

```python
def test_a_gateway_is_asked_for_a_model(stuntllm):
    assert ask_gateway(stuntllm.url + "/v1")
    assert [entry["model"] for entry in stuntllm.requests()] == ["gpt-4o"]
```

`running()` takes what the command is run with: `log=False` keeps no request log, as
`--no-log` does; `log_capacity` is how many requests it keeps; `quiet=True` prints no line
per request, as `-q` does; `log_level` is the server's own log level. And `defaults=` takes
what a configuration file's `[defaults]` table holds:

```python
with running(defaults={"input": 100, "text": "pong"}) as mock:
    ...
```

## How far to trust it

Every answer is parsed by the provider's official SDK in the tests, and request bodies of the
main text APIs are held to the vendor's schema. **No sample is recorded from a real provider**:
the shapes are written from each provider's documentation. [Fidelity][fidelity] says what was
checked and what to check first. The test results, and the coverage per protocol, are
published at https://jsvisa.github.io/stuntllm/results/

## Check a provider

`stuntllm check` plays the client instead: it probes a server that says it speaks OpenAI's or
Anthropic's protocol, and reports what holds. See [Checking a provider][check].

## Documentation

| Page | What is in it |
| --- | --- |
| [The directive][directive] | Channels, keys, faults, the label. |
| [Configuration][configuration] | Flags, `STUNTLLM_*` variables, the TOML file. |
| [Control endpoints][control] | Health, the request log, reset. |
| [Standing in for a vendor][vendors] | The mock under real traffic, with no test driving it. |
| [Checking a provider][check] | `stuntllm check`, its report, and recorded samples. |
| [Protocols and routes][protocols] | Every route, per-provider behaviour, jobs, Realtime. |
| [Fidelity][fidelity] | The vendor's spec on the wire; what is verified and what is not. |
| [Development][development] | Tests, the LiteLLM matrix, the results site, Docker, releasing. |
| [Design][design] | Why it is built this way. |

## License

Apache-2.0. See `LICENSE`.

[directive]: https://github.com/jsvisa/stuntllm/blob/main/docs/directive.md
[configuration]: https://github.com/jsvisa/stuntllm/blob/main/docs/configuration.md
[control]: https://github.com/jsvisa/stuntllm/blob/main/docs/control.md
[vendors]: https://github.com/jsvisa/stuntllm/blob/main/docs/vendors.md
[protocols]: https://github.com/jsvisa/stuntllm/blob/main/docs/protocols.md
[check]: https://github.com/jsvisa/stuntllm/blob/main/docs/check.md
[fidelity]: https://github.com/jsvisa/stuntllm/blob/main/docs/fidelity.md
[development]: https://github.com/jsvisa/stuntllm/blob/main/docs/development.md
[design]: https://github.com/jsvisa/stuntllm/blob/main/docs/design.md
[openai]: https://github.com/jsvisa/stuntllm/blob/main/docs/clients/openai.md
[anthropic-page]: https://github.com/jsvisa/stuntllm/blob/main/docs/clients/anthropic.md
[genai]: https://github.com/jsvisa/stuntllm/blob/main/docs/clients/google-genai.md
[aws]: https://github.com/jsvisa/stuntllm/blob/main/docs/clients/aws.md
[testcontainers]: https://github.com/jsvisa/stuntllm/blob/main/docs/clients/testcontainers.md
