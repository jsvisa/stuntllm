# stuntllm design

Status: draft, 2026-12-10. Nothing is implemented yet.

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
| Language | Python (3.11 or later, to confirm) | The starting point is Python, Python projects can run it in-process, every provider SDK has a Python client for conformance tests, low barrier for contributors. |
| HTTP stack | Starlette + uvicorn (to confirm) | One ASGI stack covers HTTP, SSE and WebSocket with few dependencies. |
| Models | pydantic for directives and plans | Validation at the one boundary where test input arrives. |
| Distribution | PyPI package and a Docker image | No single binary in Python; projects in other languages use the image. |
| License | Apache-2.0 (proposed) | |

Open: hosting location, minimum Python version, the HTTP stack.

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

Any path prefix in front of a provider route still matches that route. The prefix is recorded
as the request's label, which is how a test tells deployments apart when a gateway has
several pointing at the same mock.

## Request log

One query endpoint returns every request received: label, protocol, model, streaming or not,
the directive, the status returned. Credential headers are never recorded. A reset endpoint
clears it.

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
    faults.py
    recorder.py
    jobs.py           # state machines: video jobs, batches, files
  transports/
    sse.py
    aws_eventstream.py
    websocket.py
    samples.py
  protocols/
    registry.py       # the explicit list of codecs
    openai_compat/    # shared library for the OpenAI-shaped family
    anthropic_messages/
      codec.py
      samples/
      tests/
    openai_chat/
    openai_responses/
    bedrock_converse/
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
