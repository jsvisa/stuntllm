# stuntllm

A mock server for LLM provider APIs. A gateway, SDK or agent under test points its `api_base`
at stuntllm instead of a real provider, and each test says in the request itself what the
"provider" should answer: the content blocks, the usage numbers, the error, the fault. It
stands in for the provider the way a stunt double stands in for an actor: the shape is exact,
the content is scripted.

- It speaks each provider's wire protocol: Anthropic Messages, OpenAI Chat Completions,
  Responses and Embeddings, and Amazon Bedrock's Converse and InvokeModel.
- A test sets every usage field, so billing and cost code can be checked to the cent.
- A test injects faults a real provider produces rarely and never on demand.
- The system under test needs no configuration beyond `api_base`.

This is phase 1: text and embeddings. Gemini, Azure, images, audio, video, batch and files
come later. See `docs/design.md` for the design.

## Quick start

### Run it

From a checkout (the package is not on PyPI yet):

```sh
uv sync
uv run stuntllm --port 8000
```

The server listens on `127.0.0.1` by default, because its request log keeps request bodies.
`--host 0.0.0.0` opens it to other machines. `--no-log` turns the request log off, and `-q`
prints no line per request.

### Point a client at it

Only the base URL changes. Any key works: the mock looks at no credential.

```python
import anthropic
from openai import OpenAI

claude = anthropic.Anthropic(base_url="http://127.0.0.1:8000", api_key="stuntllm")
gpt = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="stuntllm")
```

Bedrock is the one exception: it checks that the `Authorization` header has SigV4's form, as
the real service does, so send any AWS-style key or a header of that shape.

### Script an answer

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

## The directive

### Where a directive travels

A directive reaches the server on one of three channels. The first one that has a directive
wins.

1. **A marker in the request body**: `[[stuntllm:{...}]]` in the last user turn, or else in
   the request's `metadata`. The last marker in the first of those places that has one wins.
   Where earlier turns may keep old markers, the last user turn is the one place a test
   controls turn by turn.
2. **The URL**: a path segment `stuntllm=<directive>` in the prefix in front of the route, or
   the query parameter `stuntllm=<directive>`. They merge, and a later value wins per key.
3. **The header** `x-stuntllm: <directive>`.

Outside a marker, a directive may also be written as a `key=value` list, which fits a path or
a header:

```text
http://127.0.0.1:8000/dep-a/stuntllm=input=10;fault=500/v1/chat/completions
http://127.0.0.1:8000/v1/chat/completions?stuntllm=input%3D10
x-stuntllm: input=10, output=20
```

A value that starts with `[`, `{` or `"` is JSON, so a tool call is
`tool_calls=[{"name":"f","input":{"x":1}}]`.

A directive that cannot be read is a 400 in the provider's own error format, and its message
names the key and the channel.

### Keys

Every key is optional. An unknown key is an error, so a typo never passes silently.

| Key | Default | Meaning |
| --- | --- | --- |
| `input`, `output` | `10`, `5` | Input and output token counts. |
| `cache_read`, `cache_write` | `0`, `0` | Tokens the provider's prompt cache read and wrote. |
| `reasoning` | `0` | Output tokens that were reasoning. |
| `cache` | – | `"auto"`: count the input side from the prompt instead, the way the provider's prompt cache would. |
| `text` | `"ok"` | The reply's text. `""` leaves it out. |
| `thinking` | – | The reply's reasoning text. Anthropic answers it only when the request enabled thinking; Responses puts it in the reasoning summary only when the request asked for one; Chat Completions reports no reasoning text. |
| `tool_calls` | `[]` | `[{"name": "get_weather", "input": {"city": "Paris"}}]`: the calls the reply makes, with arguments split across the chunks of a stream. |
| `iterations` | `[]` | Anthropic's inner inferences of a multi-inference answer; the reply's own usage is then the sum of the `message` ones. |
| `fault` | – | An error or a fault, see below. |
| `retry_after` | `1` | The seconds a 429 sends in `retry-after`. |
| `delay_ms` | `1000` for `slow`, `30000` for `hang` | How long a fault waits. |
| `fail_on` | every label | The labels a fault applies to. |
| `fail_times` | every request | How many requests the fault applies to; a retry can then succeed. |
| `tag` | `""` | Any label the request log keeps with the request. |

With `cache: "auto"`, the request's prompt is counted one token per 4 bytes of its canonical
JSON, so every count is reproducible. OpenAI's formats report the longest prefix shared with
an earlier request to the same label as cached, in steps of 128 tokens from 1024. Anthropic's
formats write only at the `cache_control` (or `cachePoint`) breakpoints the request carries and
read them back on later turns. The cache is kept per label, and a request that gets an error
is not cached.

### Faults

An *error* is an HTTP response in the provider's own format, with the provider's own status.

| `fault` | What the client gets |
| --- | --- |
| `rate_limit` (also `429`) | 429 with `retry-after`. |
| `server_error` (also `500`, or any other `5xx`) | That status. |
| `overloaded` (also `529`) | Anthropic's 529 `overloaded_error`; 503 on the other protocols. |
| `context_too_long` | 400: the prompt exceeds the model's context window. |
| `unauthorized` | 401, or Bedrock's 403. |
| `content_filter` | A 200 whose stop reason says the answer was filtered: `refusal` for Anthropic, `content_filter` for OpenAI Chat, an incomplete response for Responses, `content_filtered` for Converse. |

A *fault* is what happens to the connection or the stream instead.

| `fault` | What the client gets |
| --- | --- |
| `slow` | `delay_ms` before the first byte, then a normal answer. |
| `cut` | A stream that stops after a few events with no usage and no end event; a body that stops mid-way. |
| `midstream` | A stream that turns into the provider's own in-stream error after a few events; a 500 when the request does not stream. |
| `hang` | No answer. After `delay_ms` the connection closes; until then the client's timeout decides. |
| `reset` | The connection is reset before anything is answered. |

`fail_times` and `fail_on` apply to both. A request that is outside `fail_on` neither fails
nor spends one of `fail_times`.

### The label

Any path prefix in front of a provider route still matches that route, and the prefix is
recorded as the request's label. That is how a test tells deployments apart when a gateway
has several pointing at the same mock:

```text
http://127.0.0.1:8000/gw-1/dep-a/v1/messages        label: gw-1/dep-a
http://127.0.0.1:8000/gw-1/dep-a/v1/chat/completions label: gw-1/dep-a
```

A `stuntllm=...` segment in the prefix carries a directive and is not part of the label.

## Control endpoints

| Endpoint | What it does |
| --- | --- |
| `GET /stuntllm/health` | The version and the protocols served. |
| `GET /stuntllm/requests?tag=&label=&limit=` | The request log, oldest first, narrowed to a tag or a label. |
| `POST /stuntllm/reset` | Forgets every request, every fault spent and every prompt cached. |

An entry in the log has the request's `id`, `received` time, `method`, `path`, `label`,
`protocol`, sanitized `headers`, `body`, `model`, `stream`, `tag`, `channel` the directive
came on, `directive`, `status`, `duration_ms` and `usage`. A status of `0` means the
connection went away before an answer.

**A credential header is never recorded.** A header whose name contains `auth`, `key`,
`token`, `secret`, `cookie`, `signature`, `credential`, `session`, `password`, `jwt` or
`bearer` is kept as `<redacted>`, and only that it was there. Its value is dropped the moment
the request is read.

The log lives in process memory and keeps the last 1000 requests. With several workers it is
split across them, so a load run uses one worker or `--no-log`.

## Protocols and routes

| Protocol | Routes (POST) | Streams as |
| --- | --- | --- |
| Anthropic Messages | `/v1/messages`, `/v1/messages/count_tokens` | named server-sent events |
| OpenAI Chat Completions | `/v1/chat/completions`, `/chat/completions` | `data:` lines, ended by `[DONE]` |
| OpenAI Responses | `/v1/responses`, `/responses` | named events with sequence numbers |
| OpenAI Embeddings | `/v1/embeddings`, `/embeddings` | never |
| Amazon Bedrock Converse | `/model/{modelId}/converse`, `/converse-stream`, `/count-tokens` | AWS event stream |
| Amazon Bedrock InvokeModel | `/model/{modelId}/invoke`, `/invoke-with-response-stream` | AWS event stream of `chunk`s |

A body marker may sit in the last user turn of each: the last user message for Anthropic and
Converse, the last user or `tool` message for Chat Completions, the last user message or
function call output for Responses, the last input string for Embeddings. Each protocol also
looks in its own metadata field (`metadata`, or `requestMetadata` for Converse).

Chat Completions sends its usage chunk only when the request asks for it with
`stream_options.include_usage`. The other protocols always report their usage.

## What is verified, and what is not

The mock's answers are checked two ways. Unit and shape tests compare each codec's JSON and
event order with the samples in its `samples/` folder. Conformance tests send every kind of
answer through the provider's official Python SDK (`anthropic`, `openai`, `boto3`) against the
server running in the test process: an answer counts as correct only when the SDK parses it.

**No sample is recorded from a real provider yet.** Every sample is written from the
provider's published API documentation and from the SDKs' own models of it, and each sample
file says so and is marked `"pinned": false`. The documentation was not re-read while they
were written, so these are the shapes to check first against a recorded response:

- Every error body: the texts, the `type` and `code` strings of OpenAI's errors, and the
  texts of Bedrock's exceptions.
- Every rate-limit header: the `anthropic-ratelimit-*` and `x-ratelimit-*` names and values.
  They are fixed placeholders.
- The response headers that carry ids and timings (`request-id`, `x-request-id`,
  `openai-processing-ms`, `x-amzn-requestid`, `x-amzn-bedrock-invocation-latency`).
- Where OpenAI reports a cache write: `prompt_tokens_details.cache_write_tokens` in Chat
  Completions (sent only when the directive sets `cache_write`), and
  `input_tokens_details.cache_write_tokens` in Responses.
- The thinking signature: it is the mock's own and starts with `stuntllm1.`.
- Anthropic's `usage.iterations`, and its `message_start` usage starting at one output token.
- Bedrock InvokeModel's stream: one Messages event per `chunk`, its JSON in `bytes`.
- Bedrock's in-stream exceptions, which the event stream names by their member
  (`serviceUnavailableException`), and the header `x-amzn-bedrock-content-type` of a stream.
  The SDKs' parsers settled these two shapes.
- What a content filter looks like on each protocol.
- The embedding vectors: fixed, reproducible values that are not a model's.

Optional fields a real response may carry (`service_tier`, `system_fingerprint` beyond the
mock's own, logprobs, annotations) are left out.

## Development

```sh
uv sync
uv run pytest                  # unit, shape and SDK conformance tests
uv run ruff check . && uv run ruff format --check .
uv run mypy                    # strict, over the package
```

The tests never leave the machine: the test suite makes `socket` refuse anything that is not
loopback, and the SDK clients point at the server running in the test process with a
placeholder key.

## Docker

```sh
docker build -t stuntllm .
docker run --rm -p 8000:8000 stuntllm
```

## License

Apache-2.0. See `LICENSE`.
