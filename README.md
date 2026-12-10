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
| `blocks` | `[]` | The reply's blocks in the order the test lists them, instead of `text`, `thinking` and `tool_calls`: `[{"type": "text", "text": "Let me look."}, {"type": "tool_call", "name": "get_weather", "input": {"city": "Paris"}}, {"type": "image"}]`. A kind follows the rule of the key it replaces; `image` is sent only where the answer can carry a picture (Gemini, Vertex AI). |
| `images` | `0` | Images billed without counting tokens. An image answer carries as many as the request asks for, else as many as this sets, else one. |
| `image_tokens` | `0` | The part of `input` that was a picture, where the provider reports it apart. It cannot exceed `input`. |
| `seconds` | `0` | Seconds of audio billed: what a transcription's `duration` and usage say. `0` means the length the mock reads from the uploaded sound (a WAV header, or raw PCM); any other file reads as `0`. |
| `characters` | `0` | Characters billed: the `billableCharacterCount` of Vertex AI's `predict`. `0` means the mock counts the characters it was given. |
| `search_units` | `0` | The search units a rerank is billed in. `0` means one per 100 documents. |
| `rate_limits` | – | What the provider's rate-limit response headers say, by what they limit rather than by their names: `{"requests": {"remaining": "3", "reset": "7s"}, "tokens": {"limit": 100}}`. Each protocol fills in its own header names. |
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
| Gemini API | `/v1beta/models/{model}:generateContent` (also under `v1`, and `tunedModels/`), `:streamGenerateContent`, `:countTokens`, `:embedContent`, `:batchEmbedContents` | `data:` lines with `?alt=sse`, otherwise one JSON array |
| Vertex AI | `/v1/projects/{project}/locations/{location}/publishers/{publisher}/models/{model}:generateContent` (also under `v1beta1` and `v1beta`, and `/v1/publishers/{publisher}/models/…`), `:streamGenerateContent`, `:countTokens`, `:embedContent`, `:batchEmbedContents`, `:predict` | as the Gemini API |
| Azure OpenAI | `/openai/deployments/{deployment}/chat/completions`, `/responses`, `/embeddings`, `/images/generations`, `/images/edits`, `/audio/speech`, `/audio/transcriptions`, `/audio/translations`, each with `?api-version=`; and the same under `/openai/v1/` | as OpenAI's |
| OpenAI-compatible providers | `/deepseek/chat/completions`, `/deepseek/v1/chat/completions` | `data:` lines, ended by `[DONE]` |
| OpenAI Images | `/v1/images/generations`, `/v1/images/edits` | named events, when a GPT image model is asked to stream |
| OpenAI Audio | `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/audio/translations` | a sound in chunks of bytes, or named events |
| Rerank, Cohere's shape | `/v1/rerank`, `/v2/rerank` | never |
| Amazon Bedrock Rerank | `/rerank` | never |
| Amazon Bedrock embeddings and image models | Titan and Cohere embeddings, Titan Image Generator and Nova Canvas, on `/model/{modelId}/invoke`, told apart by the model's id | never |
| Amazon Bedrock InvokeModel | `/model/{modelId}/invoke`, `/invoke-with-response-stream` | AWS event stream of `chunk`s |

A body marker may sit in the last user turn of each: the last user message for Anthropic and
Converse, the last user or `tool` message for Chat Completions, the last user message or
function call output for Responses, the last input string for Embeddings. Each protocol also
looks in its own metadata field (`metadata`, or `requestMetadata` for Converse).

Chat Completions sends its usage chunk only when the request asks for it with
`stream_options.include_usage`. The other protocols always report their usage.

## Phase 2: Gemini, Vertex AI, Azure, images, audio and rerank

These protocols were added after the six of phase 1. A directive means the same on all of
them; each subsection says where its protocol differs from the others.

### Gemini API and Vertex AI

Both serve `generateContent` and its sibling methods on a model's own resource, the method
after a colon. Google's SDK (`google-genai`) needs only a base URL and any API key:

```python
from google import genai

gemini = genai.Client(api_key="stuntllm", http_options={"base_url": "http://127.0.0.1:8000"})
vertex = genai.Client(
    vertexai=True,
    api_key="stuntllm",
    project="any-project",
    location="us-central1",
    http_options={"base_url": "http://127.0.0.1:8000"},
)
```

- **A marker** may sit in the last turn on the user's side (its role is `user`, names a tool,
  or is missing), or else in the request's `labels`.
- **A stream** is server-sent events with `?alt=sse`, and one JSON array without it. Each
  answer carries one part of the candidate; the last carries none, with the finish reason and
  the usage.
- **`usageMetadata`**: `promptTokenCount` is `input`, `cachedContentTokenCount` is
  `cache_read`, `thoughtsTokenCount` is `reasoning`, and `candidatesTokenCount` is the rest of
  `output`. `image_tokens` is reported in `promptTokensDetails`. Gemini reports no cache
  write, so `cache_write` has no field to go in.
- **Thoughts** are answered only when the request asks for them with
  `thinkingConfig.includeThoughts`, and each carries a thought signature: the mock's own. A
  function call arrives whole, in a `functionCall` part, and the turn still ends with `STOP`.
- **A content filter** has two shapes. With `output: 0` nothing was generated, which is what
  the API answers when it blocks the prompt: a `promptFeedback` object naming the reason, and
  no candidate at all. Otherwise one candidate ends with `SAFETY`.
- **A picture in the answer** is an `{"type": "image"}` block, sent as an `inlineData` part.
- **`countTokens`** answers `totalTokens`: the directive's `input`.
- **Embeddings**: `embedContent` for one text, `batchEmbedContents` for a list. On Vertex AI
  the text embeddings models answer `predict` instead. A vector is 768 long, or 3072 for
  `gemini-embedding-*`, unless the request asks for less. `predict` reports
  `billableCharacterCount`: `characters`, else the number of characters the mock was given.
- **Errors** are `{"error": {"code", "message", "status"}}` with Google's status names, such
  as `RESOURCE_EXHAUSTED` for a 429 and `UNAVAILABLE` for an overload. A 429 also sends
  `retry-after`.
- Neither API reports its limits in response headers, so `rate_limits` sets nothing on them.

### Azure OpenAI

Azure OpenAI serves OpenAI's bodies under `/openai/deployments/{deployment}/…` and names the
model by the deployment. Its v1 API takes the same bodies under `/openai/v1/…`, with the model
in the body. Three things are Azure's own:

- **`api-version`** is required in the query. Without it the answer is a 400 whose `code` is
  `MissingApiVersionParameter`.
- **The `api-key` header** carries the key. Any value works, and the request log never records
  it.
- **Content filter results** come with every chat completion: `content_filter_results` in
  each choice, and `prompt_filter_results` beside the choices. With
  `fault: "content_filter"` the choice ends with `content_filter`, and the results say that
  `hate` and `sexual` were filtered.

An error has Azure's own text in `code` (`"429"`, `content_filter`), which the header
`x-ms-error-code` repeats. Every answer also carries `apim-request-id` and `x-ms-region`.
Images, audio and embeddings are served on the deployment paths too.

### OpenAI-compatible providers

A provider that speaks Chat Completions is served under its own path prefix, and the first
segment of the path selects it. DeepSeek is the one profile: `/deepseek/chat/completions` and
`/deepseek/v1/chat/completions`. What it does differently from OpenAI:

- the reply's reasoning is a `reasoning_content` field, on the message and on each delta;
- a model reasons when it is `deepseek-reasoner`, or when the request's `thinking` has its
  type `enabled`;
- the usage says what the prompt cache hit and missed, in `prompt_cache_hit_tokens` and
  `prompt_cache_miss_tokens`, whose sum is `prompt_tokens`;
- its errors have their own types and texts.

Another provider is another `Profile` in `protocols/openai_compatible/profiles.py`.

### Images

An image answer carries the mock's fixed picture, a small file of the format the request
names. What is scripted is the usage, not the picture.

- **OpenAI Images** (`/v1/images/generations`, `/v1/images/edits`). A GPT image model
  (`gpt-image-*`) always answers `b64_json`, reports its usage in tokens with
  `input_tokens_details.image_tokens` (the directive's `image_tokens`), and streams when
  asked: as many partial images as `partial_images` names, then `image_generation.completed`.
  The older models answer a URL unless asked for `b64_json`; the mock serves that URL from
  `/v1/images/file/{file}`. `edits` takes a multipart form with the picture and its mask. The
  answer carries as many images as `n` asks for, else as `images` sets.
- **Gemini and Vertex AI** answer a picture wherever the test lists an `{"type": "image"}`
  block.
- **Amazon Bedrock** serves Titan Image Generator and Nova Canvas through `InvokeModel`,
  told apart by the model's id. Titan answers base64 strings; Nova Canvas answers objects
  beside an `error` that is null. Both carry one image per image that `numberOfImages` asks
  for.

A content filter is an error for OpenAI Images and for a Bedrock image model: these answers
have no stop reason to say it with.

**Images as input.** Every text codec parses a multimodal request, and the request log keeps
each picture by its size and its content type, never one byte of it: inline as base64, as a
`data:` URL, or as an array of byte values.

### Audio

- **Speech** (`/v1/audio/speech`) answers the fixed sound in the format `response_format`
  names (`mp3`, `opus`, `aac`, `flac`, `wav`, `pcm`). With `stream_format` set, the sound
  arrives in chunks of bytes; with `"sse"`, as `speech.audio.delta` events and a
  `speech.audio.done`.
- **Transcription and translation** (`/v1/audio/transcriptions`, `/v1/audio/translations`)
  take a multipart form with the sound. The answer is the directive's `text`, in the
  `response_format` asked for: `json`, `text`, `verbose_json`, `srt` or `vtt`. With `stream`
  true, it arrives as `transcript.text.delta` events and a `transcript.text.done`.
- The verbose JSON says how long the sound was: `seconds`, else what the mock reads from a
  WAV header or from raw PCM. That is the usage, `{"type": "duration", "seconds": …}`.
- A content filter is an error: an audio answer has no stop reason.

### Rerank

- **Cohere's shape** (`/v1/rerank`, `/v2/rerank`): the documents are ranked in the order they
  were given, the best first, as many as `top_n` asks for. `meta.billed_units.search_units`
  is `search_units`, else one per 100 documents. The v2 `meta.tokens` report the directive's
  token counts.
- **Amazon Bedrock Rerank** (`/rerank`, the route of the Agents for Bedrock Runtime): the same
  ranking in the service's shape, each result with its `index` and `relevanceScore`. The
  answer reports no usage; `search_units` is kept in the request log.

### Rate-limit headers and the order of blocks

`rate_limits` says what a provider's rate-limit response headers carry (the table of keys
above). Each protocol fills in the values of its own header names: Anthropic's
`anthropic-ratelimit-*`, OpenAI's and Azure's `x-ratelimit-*`, and the limit on images of the
Images API. Bedrock, Cohere's rerank, DeepSeek and the two Google APIs report no limits in
headers, so nothing is set for them.

`blocks` lists the reply's blocks in the order the test chooses. Without it the shorthand keys
stand for thinking, then text, then the tool calls.

### Where a marker sits on these protocols

| Protocol | Where a body marker may sit, in order |
| --- | --- |
| Gemini API, Vertex AI | The last turn on the user's side: its role is `user`, names a tool (`function`, `tool`), or is missing. Else the request's `labels`. |
| Azure OpenAI, OpenAI-compatible providers | Where Chat Completions has it: the last user or `tool` message, else `metadata`. |
| OpenAI Images | The `prompt` of a generation, or of an edit's form. |
| OpenAI Audio | The `input` of a speech request; any field of a transcription's or a translation's form, `prompt` being the natural one. |
| Rerank | The query, else the last of the documents. |
| Amazon Bedrock Rerank | The first query's `textQuery.text`, else the last of the sources. |
| Bedrock's Titan and Cohere embeddings | Titan: the `inputText`, else `metadata`. Cohere: the last of the `texts`, else `metadata`. |
| Bedrock's image models | The `textToImageParams.text` of a text-to-image task, else any other text of the body, the prompt of any other task included. |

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

### Added in phase 2

The same holds for the protocols added in phase 2. No sample is recorded from a real provider.
Each shape was written from the provider's documentation as it was known, and from what the
SDKs model (`openai`, `google-genai` 3.9.0, `cohere`, and the service models `botocore` ships).
The conformance tests send every kind of answer through those SDKs. What the SDKs settled
along the way: the official Google SDK writes `includeThoughts` in snake case and raises its
own error for an `error` object inside a stream, which is the shape sent for `midstream`.

Most worth checking first against a recorded response:

- **Gemini API and Vertex AI**: the texts of the errors and Google's status names; whether a
  429 sends `retry-after`; `responseId`, a 32-digit id of the mock's own, sent with a complete
  answer and with none of a stream's; `usageMetadata` in the embeddings answers;
  `candidatesTokensDetails` on an answer of pictures alone; whether the answers before the
  last of a stream carry a usage; a function call, sent whole with neither an `id` nor a
  signature; the thought signature, which is the mock's own; `safetyRatings`, sent only with a
  filtered answer; the default lengths of the vectors; `predict`'s `predictions` and
  `safetyAttributes`.
- **Azure OpenAI**: what the content filter results decide and say; the texts and the `code`s
  of the errors; `apim-request-id` and `x-ms-region`.
- **OpenAI-compatible providers**: DeepSeek has no client library of its own, so its usage
  fields and `reasoning_content` come from its documentation alone; also its error texts and
  which of its models reason.
- **OpenAI Images**: the usage of a GPT image model; the events of a streamed image; what a
  DALL·E answer repeats.
- **OpenAI Audio**: the names of the streamed events; `usage` in the verbose JSON; how a
  streamed sound is cut into chunks.
- **Rerank**: Cohere's `meta.billed_units`; the `results` of Bedrock.
- **Bedrock embeddings and image models**: their bodies. `boto3` takes `InvokeModel`'s body
  as bytes, so no SDK model describes them.
- **The rate-limit headers** of every protocol, and the limits on images.

The pictures and the sounds are small valid files, the same every time, and not anything a
model drew or a voice said.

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
