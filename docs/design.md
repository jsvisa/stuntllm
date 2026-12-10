# stuntllm design

Status: phase 1 implemented, 2026-12-10. Text and embeddings are served by six codecs; phases 2
and 3 are open. Decisions taken while building are recorded below under "Decisions taken in
phase 1".

stuntllm is a mock server for LLM provider APIs. A gateway, SDK or agent under test points
its `api_base` at stuntllm instead of a real provider, and each test says, in the request
itself, what the "provider" should answer: the content blocks, the usage numbers, the error,
the fault. It stands in for the provider the way a stunt double stands in for an actor: the
shape is exact, the content is scripted.

## Goals

- Speak each provider's wire protocol exactly: JSON shapes, event order, error formats,
  headers.
- Let a test set every usage field, so billing and cost code can be checked to the cent.
- Let a test inject faults a real provider produces rarely and never on demand.
- Need no configuration of the system under test beyond `api_base`.
- Stay maintainable as protocols are added: one protocol is one module, and adding it
  changes no other module.
- Be an independent open-source project. It depends on no private repository.

## Non-goals

- Simulating a model. stuntllm never answers a prompt; the reply text comes from the test.
- Recording and replaying real traffic as the primary mode. Recorded samples are used only to
  pin the wire format (see Fidelity).
- Being a load generator. It can sit behind one (see Performance).

## Decisions

| Topic | Decision | Why |
| --- | --- | --- |
| Language | Python 3.11 or later | The starting point is Python, Python projects can run it in-process, every provider SDK has a Python client for conformance tests, low barrier for contributors. |
| HTTP stack | Starlette + uvicorn | One ASGI stack covers HTTP, SSE and WebSocket with few dependencies. |
| Environment | uv for the environment and the lock file; pytest, ruff and mypy `--strict` as the gates | Reproducible checkouts, and one set of commands for every contributor. |
| Models | pydantic for directives and plans | Validation at the one boundary where test input arrives. |
| Distribution | PyPI package and a Docker image | No single binary in Python; projects in other languages use the image. |
| License | Apache-2.0 | |

Open: hosting location.

## Decisions taken in phase 1

Each of these settles something the design left open. The design is the spec, so a later
change should change it here first.

| Topic | Decision | Why |
| --- | --- | --- |
| The body marker | `[[stuntllm:{...}]]`: the last one in the last user turn, or else in the request's `metadata`. | A marker anywhere in the body would keep applying from earlier turns, and a scripted reply that contained one would be read back on the next turn. The last user turn is what a test controls turn by turn; `metadata` is what it can set for a whole conversation. |
| What counts as the last user turn | Anthropic and Converse: the last `user` message. Chat Completions: the last `user` or `tool` message. Responses: the last user message or function call output. Embeddings: the last input string. | A tool's result is the user's side of the conversation on every protocol; only its role differs. |
| The directive outside a marker | The same JSON object, or a `key=value` list, under the name `stuntllm`: a path segment `stuntllm=...` in the label prefix, the query parameter `stuntllm=...`, or the header `x-stuntllm`. Path segments and the query merge, the query winning per key. | JSON does not fit a path or a header unencoded, and one name on the three channels is one thing to remember. |
| Unknown or malformed keys | An error (400 in the provider's format) that names the key and the channel, never ignored. | A typo in a directive should fail the test it was meant to run, not silently answer the default. |
| `fault` values | Errors are named by kind: `rate_limit`, `server_error`, `overloaded`, `context_too_long`, `content_filter`, `unauthorized`. Faults keep the starting point's names, `slow`, `cut`, `midstream`, `hang`, and add `reset`. `429`, `400`, `500`, `529` and any other 5xx are accepted as spellings. | Kinds keep "the same directive means the same answer on every protocol": `overloaded` is a 529 at Anthropic and a 503 elsewhere. The numeric spellings keep what existing tests write. |
| `content_filter` | Not an HTTP error: a 200 whose stop reason says the answer was filtered, in each provider's own way. | That is what each provider sends. |
| `slow` without `delay_ms` | Waits 1000 ms. `hang` waits 30000 ms. | A fault named slow that does not wait is a trap. `delay_ms: 0` still asks for no wait. |
| `cut`, `hang` and `reset` | `cut` sends the first half of a stream or body (at least two events) and then closes the connection, so the client is short of what was declared. `hang` closes it without an answer after `delay_ms`. `reset` resets it before anything is answered. | Three failures a gateway handles differently: an incomplete body, a dropped connection, and a timeout. |
| Connection control | The server reaches the connection through uvicorn's request cycle. On any other ASGI server the three faults above raise `ConnectionDroppedError`. | ASGI gives an application no way to close a connection, and these faults need one. |
| SigV4 on Bedrock | A request whose `Authorization` is not in SigV4's form for the `bedrock` service is refused with 403. The signature itself is never checked. | "Checked for form only" needs a form to check, and every AWS SDK sends it. |
| Request validation | Not moved from the starting point: the mock does not check tool pairing or thinking signatures, and it emulates no request rewriting. | The design lists no request validation, and stuntllm never answers a prompt. Both can come back as opt-in checks. |
| `cache: "auto"` | Kept from the starting point. Each codec says how its prompt is read and which of two ways its vendor caches (a shared prefix, or the request's breakpoints); `core/prompt_cache.py` counts. | It is usage handling, which belongs to `core` and should mean the same on every protocol. |
| A prompt is cached only by an answered request | A request that gets an error is not served into the prompt cache. | A refused request never reached the model. |
| The control API | `GET /stuntllm/health`, `GET /stuntllm/requests?tag=&label=&limit=` and `POST /stuntllm/reset`, under a prefix no provider route starts with. | The prefix in front of a provider route is the label and can be anything, so the control endpoints need a prefix of their own. |
| An unknown route | Answered with a neutral 404 that lists the routes, and logged with an empty protocol. | A wrong path is a common mistake in a test, and the log is where it is looked for. |
| Libraries | `anthropic_compat` holds the Messages shape, `openai_compat` the OpenAI-shaped bodies, and `bedrock_runtime` the routes, the SigV4 check, the errors and the stream framing. | A codec imports no other codec. Bedrock's InvokeModel serves Anthropic's Messages body, so it shares a library with Anthropic Messages. |
| Bedrock is two codecs | `bedrock_converse` and `bedrock_invoke`, each with its own samples and conformance tests. | One codec is one wire shape, and Converse and InvokeModel are two. |
| Tests | In each sub-package (`tests/` beside the codec), run against the server in the test process over a loopback socket. `socket` refuses anything that is not loopback for the whole suite. | The design's tree puts them there, and a suite that cannot reach a provider cannot send it a request. |
| Counting tokens | Anthropic's `count_tokens` and Bedrock's `count-tokens` answer the directive's `input` (the whole prompt with `cache: "auto"`). | The mock has no tokenizer; a fixed default keeps the two endpoints consistent with the message's own usage. |

## Decisions taken in phase 2

Phase 2 added Gemini / Vertex, Azure OpenAI, the OpenAI-compatible providers, images, audio,
rerank, Bedrock's embeddings, the usage that is not counted in tokens, rate-limit headers and
blocks in a chosen order. Each row settles something the design left open, in the manner of
the rows of phase 1.

| Topic | Decision | Why |
| --- | --- | --- |
| Libraries of phase 2 | `gemini_compat` holds the `generateContent` shape, and `gemini` and `vertex_ai` are codecs of a few lines around it. Both APIs are answered in one shape. `bedrock_runtime.families` names, by a model's id, the library module that reads another family's body through `InvokeModel`: `bedrock_embeddings`, `bedrock_images`. | The shape is one and the routes are two, as Converse and InvokeModel are two codecs. A family served through another codec's route is a library module, because a codec imports no other codec. |
| An image among the blocks | `blocks` lists a `{"type": "image"}` block. The plan carries it as an `ImageBlock`, and a codec sends it only where its answer can hold a picture: Gemini and Vertex AI, as an `inlineData` part. | The design lists a binary block among a plan's content. The other text protocols have nowhere to put one, as Chat Completions has nowhere for reasoning text. |
| A model's path | A route's parameter is the model's whole segment (`gemini-2.5-flash:generateContent`). The codec splits it at the last colon, and refuses what names no method it serves. | A path parameter is one segment, and the method is part of it. |
| Gemini's streams | `streamGenerateContent?alt=sse` is server-sent events. Without `alt=sse` it is one JSON array, written as it is made; an in-stream error closes the array as its last item. Only the last answer of a stream carries the usage. | Both framings are what the APIs answer. Whether the answers before the last carry a usage depends on the model, and a client that reads the last one is right on every model. |
| Gemini's content filter | Two shapes, chosen by the directive. With `output: 0` the prompt was blocked: the answer is a `promptFeedback` object and no candidate. Otherwise one candidate ends with `SAFETY`. | Both are what the API answers, and a client handles them differently: `candidates` is absent in one. Whether anything was generated tells them apart, and `output` already says it. |
| Gemini's usage | `promptTokenCount` is `input`, `cachedContentTokenCount` is `cache_read`, `thoughtsTokenCount` is `reasoning`, and `candidatesTokenCount` is the rest of `output`. No cache write is reported. | Reasoning is part of the output in a directive and a count of its own at Google. The implicit cache is not written by a request, so the answer has no field for `cache_write`. |
| A marker in Gemini | The last turn whose role is `user`, names a tool, or is missing; else the request's `labels`. | A turn's role may be left out, and a tool's result is the user's side of the conversation. |
| A thought in Gemini | Answered only when the request asks to include thoughts, under either spelling of the field: `includeThoughts`, and `include_thoughts`, which the official SDK writes. The first part of a thought carries its signature. | A thought is in the answer only when asked for, as at the provider, and the mock must read what real clients send. |
| Embeddings at Google | A vector is 768 long, and 3072 for `gemini-embedding-*`, unless the request asks for less. The embeddings answers carry `usageMetadata` with the prompt's tokens. Vertex AI's `predict` reports `billableCharacterCount`: `characters`, else as many as the texts hold. | The lengths are the models' defaults. `predict` is billed by characters and has no field for tokens, and a `0` would read as a free request. |
| Azure OpenAI | One codec over `openai_compat`, adding the content filter results, the errors and the headers. `api-version` is required, and the deployment is the model. | Azure's bodies are OpenAI's; only those are its own. |
| OpenAI-compatible providers | A provider is a profile: the facts in which it differs from OpenAI, and its path prefix. DeepSeek is the one profile. | What a gateway sees of a difference is in the usage and the errors. A profile holds those and nothing else, so another provider is another entry. |
| Bedrock's other families | Titan and Cohere embeddings, Titan Image Generator and Nova Canvas answer through `InvokeModel`, in one body and never as a stream. | One route serves every model, and the model's id says which body. |
| A filter with nowhere to say it | Where an answer has no stop reason (an image, a sound), a content filter is the provider's own error. Where the answer has neither (embeddings, rerank), it is sent as if nothing was asked. | An error is the closest a provider comes to refusing such an answer. An invented field would be a shape the provider never sends. |
| Usage beyond token counts | `images`, `image_tokens`, `seconds`, `characters` and `search_units` are in the directive and in the plan. A codec encodes each one it has a field for, and the request log keeps each one that is set. | The same directive means the same on every protocol. A codec with no field for a measure leaves it out rather than inventing one. |
| Rate-limit headers | A codec lists its provider's headers by what they limit. A directive's `rate_limits` replaces their values, and a protocol that reports none lists none. | The names are the provider's and the meaning is shared, so one key serves every protocol. |
| Files in a request | An inline file is replaced by its type and its size wherever it sits: a `data:` URL, or base64 or a byte array under a key that holds a file. A form keeps its fields, and its files by type and size. | The log never records a file's bytes, and a prompt that carries a picture counts the same whatever the picture holds. |
| Samples of a length the model decides | A sample writes such a list as `["<any length>"]`. A stop reason in camel case is checked exactly, as one in snake case already was. | A vector's length is the model's, so a sample of it documents a shape and not a length. `finishReason` is the one string a client branches on. |
| The SDK fixtures and credentials | The Google SDK is given an API key. For Vertex AI it is used in express mode, with a variable set that stops it looking for a client certificate on the machine, and a test records that no lookup happens. | The tests have no credential and must not look for one. Given no key, the SDK searches the environment and then the machine. |

Status of phase 2's fidelity: **still no sample is recorded from a real provider.** The shapes
of phase 2 come from each provider's documentation as it was known and from what the SDKs
model. The SDKs' parsers and clients settled four shapes:

- the official Google SDK writes `includeThoughts` in snake case in a request, and the codec
  reads both spellings;
- an error inside a Gemini stream is one `data:` line whose JSON is an `error` object, which
  is the shape the SDK raises an error for;
- Vertex AI nests an embedding request's settings under `embedContentConfig`, in `embedContent`
  as in `batchEmbedContents`, where the Gemini API puts them beside the content;
- an image edit and a transcription are multipart forms whose files the SDK sends with a name
  and a type, which is what the log keeps of them.

## Protocols

Text:

- Anthropic Messages, including `count_tokens`
- OpenAI Chat Completions and Responses
- AWS Bedrock Converse and invoke; streaming uses AWS event stream encoding; SigV4 is checked
  for form only
- Google Gemini / Vertex AI `generateContent` and `streamGenerateContent`
- Azure OpenAI: the OpenAI body on deployment-style paths with `api-version`
- OpenAI-compatible providers (DeepSeek and others): Chat Completions under a path prefix

Embeddings and rerank: OpenAI Embeddings, Bedrock and Vertex embeddings, rerank.

Images: generation and editing (OpenAI Images, Gemini image output, Bedrock image models);
images as input to multimodal requests.

Audio: text to speech, transcription, realtime (WebSocket, bidirectional events).

Video and asynchronous work: video generation (submit, poll, fetch); Batch and Files (upload,
create, poll, download).

## Behaviour every protocol supports

- Streaming and non-streaming, including OpenAI's `stream_options.include_usage`.
- Every usage field set by the test: input, output, cache read, cache write, reasoning, and
  the per-image, per-second and per-character fields.
- Tool calls (with arguments split across stream chunks), thinking / reasoning blocks,
  several content blocks.
- Each provider's own error formats and status codes: 429 with `retry-after`, 5xx,
  overloaded, content filter, context too long.
- Rate-limit response headers.
- Faults: slow first byte, stream cut midway, a hang with no answer, a connection reset.
- Binary outputs (image, audio, video) answered with small fixed sample files.

## How a test controls a response

A directive travels with the request, so the system under test needs no configuration
change. Three channels, highest priority first:

1. a marker in the request body (in the last user message, or in `metadata`);
2. the path prefix or query of `api_base`;
3. a header.

Without a directive the server returns a fixed default response.

In phase 1 the channels take this form (the full reference is the README):

1. the marker `[[stuntllm:{...}]]`, a JSON object, in the last user turn or in `metadata`;
2. the name `stuntllm` in the URL: a path segment in the label prefix, or a query parameter;
3. the header `x-stuntllm`.

Outside a marker a directive may also be a `key=value` list, which fits a path or a header.

Any path prefix in front of a provider route still matches that route. The prefix is recorded
as the request's label, which is how a test tells deployments apart when a gateway has
several pointing at the same mock. When more than one route fits a path, the longer one wins.

## Request log

One query endpoint returns every request received: label, protocol, model, streaming or not,
the directive, the status returned. Credential headers are never recorded. A reset endpoint
clears it.

In phase 1 these are `GET /stuntllm/requests` (narrowed by `tag`, `label` and `limit`),
`POST /stuntllm/reset` and `GET /stuntllm/health`. A credential header is one whose name
contains `auth`, `key`, `token`, `secret`, `cookie`, `signature`, `credential`, `session`,
`password`, `jwt` or `bearer`; its value is replaced by `<redacted>` the moment the request is
read, so the log never holds it, not even between a request's arrival and its answer. A body is
kept parsed when it is JSON of at most 256 KiB, and cut otherwise.

## Architecture

Three layers. A layer imports only from layers above it in this list.

1. `core`: protocol-independent. Directive parsing and models, usage, fault injection, the
   request log, the state machines for asynchronous work.
2. `transports`: protocol-independent encodings. SSE, AWS event stream, WebSocket, binary
   samples.
3. `protocols`: one sub-package per protocol.

```text
stuntllm/
  core/
    directives.py     # parse the three channels into one Directive
    plan.py           # ResponsePlan: blocks, tool calls, thinking, usage, fault
    usage.py
    faults.py         # errors and faults, and answer(): how a fault is applied
    recorder.py       # the request log
    prompt_cache.py   # what cache: "auto" counts
    response.py       # Response, and the encoding half of the codec interface
    jsonio.py
    jobs.py           # state machines: video jobs, batches, files (phase 3)
  transports/
    sse.py
    aws_eventstream.py
    websocket.py      # phase 3
    samples.py        # phase 2: binary outputs
  protocols/
    base.py           # the codec interface, routes and incoming requests
    registry.py       # the explicit list of codecs
    openai_compat/    # shared library for the OpenAI-shaped family
    anthropic_compat/ # shared library for the Anthropic-shaped family
    bedrock_runtime/  # shared library for Bedrock: routes, SigV4, errors, framing
    gemini_compat/    # shared library for the Gemini generateContent shape
    anthropic_messages/
      codec.py
      samples/
      tests/
    openai_chat/
    openai_responses/
    openai_embeddings/
    bedrock_converse/
    bedrock_invoke/
    gemini/
    vertex_ai/
    azure_openai/
    openai_compatible/
    openai_images/
    openai_audio/
    rerank/
    bedrock_rerank/
    bedrock_embeddings/  # library modules of bedrock_invoke's families, as bedrock_images/
    ...
  server.py           # builds the ASGI app from the registry
  cli.py
```

### The response plan

`core` turns a directive into a `ResponsePlan`: an ordered list of content blocks (text, tool
call, thinking, binary), the usage, and the fault to inject. The plan knows nothing about any
protocol. A codec does two things only: parse a request into a common request description,
and encode a plan into its protocol's body or event stream.

So the meaning of a directive is implemented once, and every protocol behaves the same way
for the same directive.

### The codec interface

Every codec implements the same interface:

- `routes()`: the paths and methods it serves;
- `parse(request)`: the common request description (model, streaming or not, the directive
  channels found in the body);
- `encode(plan)`: the non-streaming response;
- `stream(plan)`: an async iterator of encoded events;
- `error(kind)`: the protocol's own body, status and headers for an error kind.

Phase 1 added two methods to the last three, because a stream needs more than its events:

- `stream_headers(plan)`: the headers of the streaming response, which differ from a body's;
- `stream_error(plan, kind, after)`: the provider's own error event inside a stream that has
  already sent `after` events (the `midstream` fault).

`core.faults.answer()` sends a plan through these five methods and applies the plan's fault on
the way, so no codec knows about faults and `core` knows about no protocol.

### Rules that keep it maintainable

- A codec imports `core` and `transports` and never another codec. What several protocols
  share (the OpenAI-compatible shape) lives in a shared library module; Azure and the
  compatible providers are thin layers over it.
- Protocols are registered explicitly in `protocols/registry.py`, never through import side
  effects. Entry points for third-party codecs can come later.
- Adding a protocol is adding one sub-package. It is complete only with its codec, its
  samples and its conformance tests, and it changes nothing in `core`.
- Everything is typed (mypy strict) and linted (ruff).
- Few dependencies: Starlette, uvicorn, pydantic. Provider SDKs are test dependencies only.

## Fidelity

For each protocol, sanitized samples are recorded from the real provider: non-streaming,
streaming, tool call, thinking, each error kind. Conformance tests pin the mock's JSON shape
and event order to those samples; when a provider changes its format, the samples are
re-recorded.

A second group of tests uses the provider's official SDK as the client. A response counts as
correct only when the SDK parses it.

Status of phase 1: **no sample is recorded from a real provider.** Building phase 1 had no
provider credentials, so every file in a codec's `samples/` was written from the provider's
published API documentation and from the SDKs' own models of it, without the documentation
being re-read. Each file says so in its `source` and is marked `"pinned": false`. The shapes
most worth checking first against a recorded response are listed in the README under "What is
verified, and what is not".

The SDK parsers settled three shapes that the written samples had wrong, which is the second
group doing its job:

- a Converse `contentBlockStart` for text carries the index only: an empty `start` is refused;
- an event stream names an in-stream exception by its member in the operation's output
  (`serviceUnavailableException`), not by its exception class;
- a stream announces its type in `X-Amzn-Bedrock-Content-Type`, and InvokeModel's in
  `Content-Type`, as the service model reads them.

To pin a sample: record it from the provider, sanitize it, replace the file in `samples/`,
and set `"pinned": true`. The shape tests then compare against it unchanged.

## Stateful parts

Video jobs, batches and files are small in-memory state machines. A directive or elapsed time
moves a job from one state to the next.

## Performance

Fine for functional tests. Under load a single Python process has limited throughput, so a
load test runs several workers. The request log lives in process memory, so with several
workers it is split across them: load mode either runs one worker or turns the log off. No
measurement has been made yet.

## To verify before building

- AWS event stream: verified on 2026-12-10 against `botocore` 1.44.22. It ships only a decoder
  (`botocore.eventstream`: `EventStream`, `EventStreamBuffer`, `EventStreamHeaderParser`) and no
  encoder, so `transports/aws_eventstream.py` is written here (prelude, CRC32, typed headers).
  Its unit tests decode what it wrote with `botocore`'s decoder, and the Bedrock conformance
  tests read its output through `boto3`'s own event stream parser.

## Phases

1. The skeleton (`core`, `transports`, the registry, the request log) and text: Anthropic
   Messages, OpenAI Chat Completions and Responses, Bedrock, plus embeddings.
2. Gemini / Vertex, Azure, images and audio.
3. Video, Batch, Files, realtime.

## Starting point

A standard-library fake upstream used in a gateway's regression tests already implements
Anthropic Messages, OpenAI Chat Completions, Responses and Embeddings with the three control
channels above. Phase 1 starts by moving that behaviour into this structure.

What moved: the directive's keys and their meanings, the default response, the usage handling
of every wire format including `cache: "auto"` and `iterations`, the faults and their scoping
with `fail_on` and `fail_times`, and the request log with its reset. What did not: the
starting point's request validation (tool pairing and thinking signatures) and its emulation
of a request rewrite, which a mock of a provider has no part in.
