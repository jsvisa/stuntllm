# stuntllm design

Status: built, 2026-12-14. Every protocol in this document is served, by twenty-four codecs:
text and embeddings, the Gemini API and Vertex AI, Azure OpenAI, the OpenAI-compatible
providers, images, audio, rerank, files, batches, video, Bedrock's asynchronous work,
Realtime over a WebSocket, and Google's OAuth token endpoint. The mock also stands in for a
vendor when a configuration declares providers (phase 5). No sample is recorded from a real
provider yet (see Fidelity). Decisions taken while building are recorded below under "Decisions
taken", one section for each round of work.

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
  The [stand-in's shaped answer](#decisions-taken-for-forced-shapes) is no exception: its
  form follows mechanically from the request's schema, and nothing in it answers the prompt.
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
| `fault` values | Errors are named by kind: `rate_limit`, `server_error`, `overloaded`, `context_too_long`, `content_filter`, `unauthorized`, `usage_limit`, `usage_not_included`. Faults keep the starting point's names, `slow`, `cut`, `midstream`, `hang`, and add `reset` and `truncate`. `429`, `400`, `500`, `529` and any other 5xx are accepted as spellings. | Kinds keep "the same directive means the same answer on every protocol": `overloaded` is a 529 at Anthropic and a 503 elsewhere. The numeric spellings keep what existing tests write. |
| `content_filter` | Not an HTTP error: a 200 whose stop reason says the answer was filtered, in each provider's own way. | That is what each provider sends. |
| `slow` without `delay_ms` | Waits 1000 ms. `hang` waits 30000 ms. | A fault named slow that does not wait is a trap. `delay_ms: 0` still asks for no wait. |
| `cut`, `hang` and `reset` | `cut` sends the first half of a stream or body (at least two events) and then closes the connection, so the client is short of what was declared. `hang` closes it without an answer after `delay_ms`. `reset` resets it before anything is answered. | Three failures a gateway handles differently: an incomplete body, a dropped connection, and a timeout. |
| `truncate` | The events or the half body of `cut`, then an orderly end: the last chunk of a stream, or a `content-length` that is the half's. | A proxy or a provider that gives up mid-answer can close its response properly. A client sees a transport error on a `cut`; here only a missing stop reason or end event shows it, and a gateway that does not look reports a complete answer. |
| Connection control | The server reaches the connection through uvicorn's request cycle. On any other ASGI server the three faults above raise `ConnectionDroppedError`. | ASGI gives an application no way to close a connection, and these faults need one. |
| SigV4 on Bedrock | A request whose `Authorization` is not in SigV4's form for the `bedrock` service is refused with 403. The signature itself is never checked. | "Checked for form only" needs a form to check, and every AWS SDK sends it. |
| Request validation | Not moved from the starting point, which checked tool pairing and thinking signatures and emulated request rewriting. Both checks came back later (2026-12) as the vendors word them ([vendors.md](vendors.md#tool-calls-and-results)); no request is rewritten. | A request a vendor refuses has to be refused by the mock too. |
| `cache: "auto"` | Kept from the starting point. Each codec says how its prompt is read and which of two ways its vendor caches (a shared prefix, or the request's breakpoints); `core/prompt_cache.py` counts. | It is usage handling, which belongs to `core` and should mean the same on every protocol. |
| One account per credential is opt-in | `partition_by_credential` keys the prompt cache by label and credential and drops, never refuses, a replayed thinking block another credential made where the model's blocks are bound to their account. | A test of a gateway's routing has to see a changed account; every other test keeps one cache and signatures that any key replays. |
| Taking a vendor's thinking signature is opt-in | `accept_vendor_signatures` checks a signature that is not the mock's for its form alone; the mock's own stay strict. | A recorded conversation can be replayed with its thinking in place, and a gateway that corrupts or forges a signature is still caught by default. |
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
| Rate-limit headers | A codec lists its provider's headers by what they limit. A directive's `rate_limits` replaces their values, and a protocol that reports none lists none. A subscription's usage headers (`usage_headers`) are added only when the directive set a window's value. | The names are the provider's and the meaning is shared, so one key serves every protocol. Nothing is invented on a provider's wire that the test did not ask for. |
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

## Decisions taken in phase 3

Each of these settles something the design left open while files, batches, video,
asynchronous invocation and Realtime were built.

| Topic | Decision | Why |
| --- | --- | --- |
| Jobs | `core/jobs.py`: a `JobBoard` of `Job`s, each a state machine (in progress, then completed, failed or expired; cancelling, then cancelled). A directive moves a job with `job` (`complete`, `fail`, `expire`, `pending`), `polls` and `pending_ms`, and `job_error` is what a failure says; time moves it past its polls and its `pending_ms`. With no directive a job completes on the first request that asks for it. `pending` with neither `polls` nor `pending_ms` holds a job in progress until a later directive gives it another course or it is cancelled. Asking again with the same three keys does not restart it. | A provider answers asynchronous work later and a test must not wait. The test says when the work is done, and otherwise it is done at once; a test that wants to find the work in progress for as long as it keeps asking says `pending` alone. The machine is one thing in `core`, and each codec maps its provider's words onto it. |
| A job nobody asked about | `Job.looks` counts the status requests. A video no request has asked for yet is shown `queued`, whatever its state. | The answer to a create says queued, and a client that retrieves at once should see the same. |
| A route tie by headers | `Codec.claims(headers) -> bool \| None`. A claim beats no opinion and no opinion beats a denial; among equals the codec registered first keeps the route. The method is matched first. | `/v1/files` is OpenAI's path and Anthropic's. Their SDK always sends an `anthropic-*` header, so the headers tell them apart without a codec importing another. |
| Multipart | `core/bodies.py` reads a `multipart/form-data` body from the bytes as they are, and `IncomingRequest.form` hands a codec that takes an upload the same `Form` the request log reads. | The standard library's `email` parser cannot give back a file's bytes unchanged when they end in a newline, and a file must be read back byte for byte. One reader keeps a file's bytes and the log's account of it in the same terms on every route. |
| Route grammar | A parameter may be followed by a verb (`{model}:generateContent`); a last rest parameter (`{jobArn...}`) captures an id with slashes; `Route.socket` marks a WebSocket route; `Route.literal` settles between routes of one length. `IncomingRequest` gained `form`, `session` and `header()`. | Google names operations with `:verbs`, an ARN has slashes in it, and a handshake is not a request for a body. |
| Vertex AI's video with no project | `gemini_video` serves `v1beta1/publishers/google/models/{model}` as it serves `v1beta1/projects/{project}/locations/{location}/publishers/google/models/{model}`: `:predictLongRunning`, `:fetchPredictOperation` and a GET of the operation's name, with Vertex AI's answers. | The SDK of google-genai sends that path for a client of Vertex AI with an API key and no project or location. `vertex_ai` serves a publisher's model on it too, for the text methods, so the start of a video was answered 400. The video's route writes more of the path out and takes the method; the text methods stay with `vertex_ai`. Under `v1` and `v1beta` no video method is served on either path. |
| `Codec.settle` | The server calls it after `parse` and before the plan is built, and only for a request that gets an answer. | An answer's ids come from a counter the codec and the plan share. When the answer changes the state (a job completing, an item added), the change has to take its tokens first, or the ids a test expects would depend on the order. A request that is refused or hangs changes nothing. |
| Text an answer repeats | `without_markers` strips the markers from a request field the answer shows again: a session's instructions, an item's text, a video's prompt. | A marker is for the mock, and the client should get back what it sent without it. |
| Shared stores | OpenAI Batch and OpenAI Files share one `FileStore`, made in `registry.default_codecs()` and handed to both. | A batch's input is a file and its output becomes files. A codec imports no other codec, so what they share is made where they are registered. |
| A batch's answers | Each line is answered by the shared library of the API it names (`openai_compat`, `anthropic_compat`), never by calling a codec. A line's connection fault does nothing and `content_filter` is a success. | The architecture's rule, and a batch has no connection to break. |
| Bedrock's asynchronous work | `bedrock_runtime/invocations.py`: the ARN, the list, the errors and the pagination that model invocation jobs and asynchronous invocation share. Two codecs: `bedrock_batch` and `bedrock_async_invoke`. | One codec is one wire shape. The control plane of batch jobs lives on the `bedrock` service, the invocation on `bedrock-runtime`. |
| No S3 | The Bedrock batch job and the asynchronous invocation keep their state and nothing else: no input is read and no output is written. | The mock has no object store. The codecs' docstrings and the README say so. |
| Sample media | `transports/samples.py`: the small fixed files a binary answer is made of. A picture, a sound, and a one-frame video with its thumbnail and its spritesheet, each read through one accessor from `transports/files/`, where `tools/make_sample_files.py` makes them. | A picture, a sound and a video answer a request alike: a real file of the format the answer names, small and the same every time, so a test checks what was answered without a recording. The bytes are kept once, in a package that no codec has to import another codec for. |
| Usage in seconds | A video's answer is metered in `seconds`, the one directive key every protocol has, and in no tokens. `RequestDescription.seconds` carries the duration of the video a request completes, and `counted()` uses it when the directive sets no `seconds`. No duration named, nothing metered. | A video is billed by the second, and the same directive key means the same on every protocol. Metering every poll would count one video many times, and the mock does not guess a default. |
| A binary body in the log | A body that is neither text nor JSON, and a multipart body, is kept as its size and its content type; a multipart's file parts by name, filename, type and size, its other parts as text. GraphQL and NDJSON are read as text, as JSON is. `Recorder.start(binary=True)` says a body is binary whatever its headers say, for a message of a socket that carries no type of its own: its type is then read from its bytes, or is `application/octet-stream`. | The log keeps what it can show and never a file's content by accident. A binary WebSocket message was written to it decoded, with its unknown bytes replaced. |
| A socket event is a request | Each event a client sends is handled and logged as one request of method `WS`. The handshake is logged as a `GET` with status 101, and over plain HTTP a socket route answers 426. `transports/websocket.py` keeps the framing, the `Channel` and the close codes; `Stuntllm` is its own ASGI application, extended for the websocket scope as it was for http. | The log is the record of requests, and a conversation is many requests. |
| Where a job's directive sits | In the one field of the body that a test writes freely, where there is one: a video's prompt, a `modelInput`, the `metadata` of a batch. Otherwise in the URL or a header, on any request that names the job. The README has it per protocol. | A batch's body is its requests, each with its own directive, and a job definition has no field a marker belongs in. |
| Realtime's directive | A marker in an item's text is kept for the next `response.create`. One in that event's own `instructions` or `metadata` beats it. One in a setting of `session.update` directs every later response until that setting changes. The URL and the handshake's header direct every event. | `resolve_directive` reads the most specific place first, and the most direct instruction is the one on the event. The URL and the headers are sent once, and an event has no room for what it should not repeat. |
| Realtime's usage | Input is counted as text, with `cache_read` as cached. Output counts as audio tokens only when the answer said something in audio. | The rule is the mock's own: no recording says how the provider counts, and the README lists it as unverified. |
| Realtime's faults | An error is one `error` event and the conversation goes on. `content_filter` is a `response.done` whose status is `incomplete`. `cut`, `hang` and `reset` take the socket away, so no `response.done` comes. `truncate` leaves the answer without its `response.done` on a socket that stays. `midstream` is an `error` event after a few events, on a socket that stays. | The same directive means the same thing on every protocol, and on a socket there is no status line: an error is an event. |
| Dotted paths in steps | A `{field}` in a step's path may be a dotted path into an earlier answer, as `{response.videos.0.uri}`. | A video's id exists only after its create, and a later step has to name it. |
| The mock in a test process | `stuntllm/testing/`: `running()` starts the server on a free port of the loopback, on a thread of the caller's process, and returns a `Running` with `url`, `requests()`, `reset()` and `stop()`. It takes what the command is run with. The pytest fixture `stuntllm` is in `pytest_plugin.py`, a module of the package's top level. | A test needs no process, no port and no runner of its own. pytest loads the plugin at the start of every run through an entry point, so it is a module that imports pytest and nothing else of the package until a test asks for a mock: importing the server costs a quarter of a second. It is named as its module, so `-p stuntllm.pytest_plugin` loads it too. |
| An answer read before it is logged | `AsgiConnection` keeps back the last message of an answer and sends it from `finish()`, `drop()` or `reset()`, after `ending` has noted the request (`Recorder.sent`). The entry is written when the answer is done. `Running.requests()` and `reset()` wait for `Recorder.pending` to be nothing. | The server writes the entry on its own thread after sending the answer, and a client on another thread can return in between: a log read then would miss the request. A client that has the whole answer is always behind the note. As the length is declared, a client has the whole answer once it has the body, so the note comes before the last bytes and not only before the final message. A request still in progress is never noted, so a read never waits for a slow answer. |
| A configuration file | `stuntllm --config file.toml`, or the file `STUNTLLM_CONFIG` names, holds the keys of the flags (`host`, `port`, `log`, `log_capacity`, `quiet`, `log_level`) and a `[defaults]` table. A flag given on the command line beats the file, and the file beats the built-in default. A key the file does not know, a value of the wrong kind, a file that cannot be read: the command exits with 2, in one line that names the file and the key. `running(defaults=...)` takes the same table. | A run that wants one answer from every request should not have to put a directive on each, and a flag is the more specific instruction, so it wins. An unknown key is refused as a directive's is: a typo should fail at start and not be ignored. `tomllib` is in the standard library from 3.11, the package's floor, so the file costs no dependency. |
| The server's defaults | `[defaults]` is merged under the request's own directive, as raw keys, and the two are validated together as one `Directive` (`parse_defaults`, `defaults=` on `resolve_directive`). The log's `channel` is the request's own when it carries a directive, `defaults` when only the table applied, and `null` when neither did. `Stuntllm` sets `Codec.defaults`, and a batch codec, which resolves a line with no server call in between, reads it from itself. | A key means the same thing wherever it is written, and a directive is checked as a whole, so the two are merged before they are validated. The defaults are checked where they are given, so a bad key is reported at start and not by the first request that lacks a key of its own. |

## Decisions taken in phase 4

Each of these settles something the design left open while the results site was built: how a
test run against the mock is recorded, and how the runs are shown.

| Topic | Decision | Why |
| --- | --- | --- |
| A run, not JUnit XML | The reporter writes the run in a format of its own, `results/model.py`: pydantic models, `extra="forbid"`, a format number on the run. A run names the target it tested (name, version, a line of about), when it started and ended, its exit status, and every case with its id, kind, outcome, duration, message and detail. | JUnit XML has no room for what the site shows: an outcome beyond pass and fail, and a reason in more than one part. One format read back by the builder keeps the writer and the reader on one contract. |
| The outcomes of a case | `passed`, `failed`, `errored`, `skipped`, `unsupported`, `not run`. `unsupported` says the target has no way to speak the protocol at all; `not run` is for a case of a run that ended before it reached the case, and a run that claims to be complete and holds one is refused. | Pass and fail say too little: a case the mock cannot serve, and one it never reached, are neither of them failures of what they test. |
| Who wrote a run | The target comes from `--stuntllm-target NAME@VERSION` and `--stuntllm-target-about`; without them it is the mock itself. The commit, repository and run URL come from the `GITHUB_*` variables of Actions, else from the checkout's `git origin`, whose SSH form is rewritten to HTTPS. No credential is read or kept. | A run has to say what it tested and where it came from, and say it the same way wherever it was made. |
| The bundle | A site publishes `data/runs.json`: every run it keeps, in full. A build takes run files, bundles, or folders of either; the `id` of a run is its identity, and the same id twice that disagrees is an error. | The history grows one run at a time, with no artifacts to fetch and no database behind the site: the last site is all the next build needs of the past. |
| What a site keeps | The newest `KEEP` runs of a target, 30. The site is static: an `index.html`, a page per group of cases (`groups/`), a page per run (`runs/`), and the bundle (`data/`). No JavaScript; relative links only; light and dark follow `prefers-color-scheme`; an outcome is never told by colour alone. | Pages limits a site to 1 GB, and thirty runs of a target bound it without cutting off a target's recent story. The rest keeps a page readable by itself, wherever it is opened. |
| Where a reason is read | On a run's page, where an outcome's column is 30 rem, a case that did not pass opens its reason under its word. On a group's page, where a target's column is as wide as its word, the cell says why in a line and leads to the case's row on the page of the run it came from; each row of a run's page carries the `id` such a link names, and the row is ringed while the reader is on a link that led there. | A reason does not fit a column a word wide: opening one there made the column, and so the page, grow past its measure. The run's page is where the reason already lives. |
| A narrow screen | At 40 rem and under, a run's page is not a table: each case is a block, its name the width of the page, its outcome under it, the reason it opens under that. The head of the columns stays for a screen reader and out of sight for the eye. A group's table keeps its columns and scrolls in its own box. | A sideways table at 390 px left the outcome a tenth of the page wide and past the case it belongs to; nothing of a case should sit where the reader must scroll the box to find. |
| What the public site may say | No company, internal project or hostname. The text of a failure is published as pytest wrote it. | The repository is public, and the reason a case failed is the case's own words; anything else on a page names only what the repository already names. |
| The workflow | `results.yml`: a push to main, a nightly, a manual run, a pull request. A pull request builds its own run into a site kept as an artifact, and publishes nothing. main, and the nightly, fetch the previous bundle from the live site (`configure-pages`'s `base_url`; a 200 is read, a 404 is the first build, anything else fails the job), build on it, and deploy with the Pages actions. Actions are pinned by commit SHA. There is no `concurrency` group. | A PR must not write the public site. A previous bundle that cannot be fetched must stop the build, not silently drop the history: a site built on nothing would look like a story that never was. Two builds at once would race on the bundle, and the second to deploy would keep only its own run; the nightly sits hours away from any push, so no group is kept. |
| The deployment | Pages is enabled with `build_type=workflow`, by API, before the first deploy; the site sits at `/results/` of the Pages site. | The workflow artifact is what deploys it, and a place beside the root leaves the rest of the site's address to what may come later. |

## Phase 5: standing in for a vendor

Status: built, 2026-12-14. The proposal below is built as written except where the decisions
at the end of the section say otherwise; each records what the building found.

Until now a test has driven every answer: the request carries a directive, and the test reads
the request log. This phase lets a gateway in a shared integration environment use stuntllm
as one more vendor. Its deployments point `api_base` at the mock just as they would at a real
provider. The gateway's code does not change at all: no flag, no override, no test hook.
Traffic in such an environment comes from real clients and carries no directive. The mock then
has to behave like a vendor on its own: refuse what the vendor refuses for that model, and
report usage that can be checked to the cent.

What it is for: testing the gateway's own features end to end at no cost. Billing, every
protocol it routes, its parameter translation per provider and model, fallbacks and retries
(faults still come from a `[defaults]` table or a directive).

### Scope

In scope: the inference endpoints the gateway calls on behalf of its clients. That is chat,
messages, responses, converse and invoke, generate content, embeddings, and count tokens,
streamed and not. Each provider is reached the way its client library reaches it once
`api_base` is set.

Out of scope for this phase:

- model listing used to sync a gateway's catalog, and price catalogs;
- usage and cost reporting APIs, and anything a gateway reconciles against;
- management planes: Azure Resource Manager, Vertex AI's publisher model list, Bedrock's
  control plane;
- any vendor-specific export that is not the vendor's public API.

A gateway's deployments, and their prices, are configured on the gateway as they are for a
real vendor. The mock needs no price at all: the cost of a request is checked as the usage the
request log recorded, times the rates the gateway's deployment carries.

### Decisions to take

| Topic | Proposal | Why |
| --- | --- | --- |
| Opt-in | The behaviour of this phase starts only when the configuration file declares providers. Without them the server answers as it does today: any model, no per-model check, the fixed default usage. | Every existing test and client keeps its meaning. The goal "no configuration beyond `api_base`" still holds for the system under test; the configuration is the mock's own. |
| A provider is a path prefix | `[providers.NAME]` holds `prefix` (the leading segments of the label, such as `bedrock` or `vertex`), `protocols` (the codecs it serves, by name) and its models. A request whose label starts with that prefix is answered as that provider. A protocol the provider does not serve is a 404 in the provider's format. Once providers are declared, a request under no declared prefix is a 404 whose message names the declared prefixes. The label is the part of the path in front of the route, so a route that itself names its provider (`/deepseek/chat/completions`) still needs a prefix in front of it: a DeepSeek deployment's `api_base` is `http://mock/PREFIX/deepseek`. | The label already carries the prefix of `api_base`, so a deployment needs nothing but its URL. One mock can then stand in for several vendors at once, each with its own models and rules. A request that falls outside every provider is an `api_base` set wrongly; answering it as before would hide that. |
| Models a provider knows | `[providers.NAME.models."ID"]`, one table per model, keyed by the id the wire carries: the body's `model`, or the path's model for Bedrock (URL-decoded, so an inference profile id or ARN works) and Vertex AI, or the deployment name for Azure. `aliases` lists more ids for the same model. `protocols` narrows the provider's protocols for one model, so one provider can serve a Claude model on Messages and Chat Completions and a GPT model on Chat Completions and Responses only. A model the provider does not list gets the provider's own "model not found" answer (Anthropic's 404 `not_found_error`, OpenAI's 404 `model_not_found`, Bedrock's 400 `ValidationException`, and so on). A provider may set `unknown_models = "answer"` to accept any model instead. | A gateway that sends a model to the wrong deployment, or rewrites the id wrongly, must see the error the vendor would send, not a cheerful `ok`. Aggregators serve several vendors' models over several protocols, each model on only some of them. |
| What a model accepts | Three layers. The protocol's schema in `specs/`, unchanged. Then rule packs, one per model family. Then the model's flags, which choose the rule packs and the values a parameter may take. A refusal is `invalid_request` in the vendor's own words, as the schemas' refusals are. | The vendors' rules are combinations, not a list of allowed names. Thinking with a budget is valid only at 1024 tokens or more and under `max_tokens`. With thinking on, `temperature` must be 1. A reasoning model refuses `temperature` and `top_p`, and its `reasoning_effort` values differ by model. Some Gemini models cannot turn thinking off. Small functions say this clearly; a configuration language would not. |
| The first rule packs | `anthropic-thinking-budget`, `anthropic-thinking-adaptive` (with `output_config`), `openai-reasoning` (sampling parameters, `max_tokens` against `max_completion_tokens`, effort values), `gemini-thinking` (budget range, whether 0 is allowed). Bedrock's Converse and InvokeModel reuse Anthropic's packs inside `additionalModelRequestFields` and the invoke body. | These cover the parameters a gateway most often translates wrongly, and so most often bills or routes wrongly. |
| Where the flags come from | Defaults come from LiteLLM's public model map (`model_prices_and_context_window.json`), read from a file the configuration names: its `supports_*` flags, `max_input_tokens` and `max_output_tokens`. Any flag a model table sets wins over the map. The mock fetches nothing over the network when it starts. | The map is public, covers thousands of models, and already carries flags such as `supports_reasoning`, `supports_adaptive_thinking`, `supports_output_config`, `supports_sampling_params` and the per-effort ones. A gateway built on LiteLLM believes that same map, so a mock seeded only from it cannot catch the map's own mistakes. For the models a deployment relies on, the model table is checked by hand against the vendor's documentation, or against recorded samples (see Fidelity). The LiteLLM compatibility suite reports where the map and those tables disagree. |
| Usage with no directive | When providers are declared, a request without a directive counts its input as `cache: "auto"` does, and `count_tokens` answers that same count. Output is `min(max_tokens, output)`, where `output` comes from a `[usage]` table (per provider, or per model) and `max_tokens` is whichever limit the protocol names; with no limit in the request it is `output`. With thinking or reasoning on, `reasoning_share` of that output is reasoning. A key a directive or `[defaults]` sets still wins, as a fixed value. Every rule is deterministic, so the same request always reports the same usage. | Real traffic carries no directive, and a fixed 10 and 5 would make every request cost the same. That would hide a wrong rate or a wrong cache field. Counting from the request ties the usage to what was sent, and determinism keeps it checkable. `[defaults]` keeps its meaning (a fixed answer), so the counted rule needs a table of its own. |
| Credentials | Accept any credential that has the right shape, as today. Bedrock keeps its SigV4 shape check. Vertex AI gets an OAuth token endpoint, `POST /token` (also under a provider's prefix), that answers any grant with a static bearer token and an `expires_in`. A deployment's service-account JSON names it as `token_uri`; an authorized-user JSON's `token_uri` is not read by google-auth (see the decisions). | LiteLLM honours `api_base` for Vertex AI, but it still refreshes a Google token first. The client libraries refresh at the credential's own `token_uri`, so pointing that at the mock keeps the gateway's code untouched. The tests today replace the refresh in process, which a deployed gateway cannot do. |
| Claude on Vertex AI | `vertex_ai` serves `publishers/anthropic/models/{model}:rawPredict` and `:streamRawPredict`. The body is Anthropic Messages, with `anthropic_version` in the body and the model in the path; the answer is Anthropic's, through the `anthropic_messages` codec. | LiteLLM sends Claude on Vertex AI there. Today the codec serves only Gemini's methods. |
| The reply's text with no directive | Text of about `output` tokens (four bytes a token, as the input is counted), made from the request so the same request gets the same text, and streamed in chunks as any text is. A model with thinking on also answers a thinking block of the reasoning tokens' length. `text` in a directive or `[defaults]` still wins. | In a multi-turn session the client sends the earlier answers back. A two-letter `ok` would keep every later prompt short, so the input, the prompt cache and the cost of a long session would look nothing like a real one. |
| Reading a session afterwards | Each log entry names its provider and keeps the answer it sent: its text, thinking, tool calls and usage. `body_limit` sets how much of a request body is kept (256 KiB by default; a long session's later turns pass that). `log_file` appends every entry, as one JSON line, to a file, so a session can be read after the in-memory log has moved on or the process has restarted. Credential headers stay redacted, in the file as in memory. | Testing a gateway in a shared environment means reading, after the fact, what each turn of a session sent and got: the input that grew turn by turn, the cache fields, the reasoning. The in-memory log holds the last 1,000 requests and forgets them on restart. |
| A preset for the common vendors | The package ships a vendor configuration, `src/stuntllm/presets/vendors.toml`, that `--preset vendors` loads (a configuration file may also name `preset = "vendors"`; keys of the file win over the preset's). It declares a Bedrock provider, an OpenAI-compatible aggregator that serves GPT, DeepSeek and Claude models over Chat Completions, Responses and Anthropic Messages, Anthropic, and DeepSeek, each with a few current models and their rule packs. Without `--preset` or providers nothing changes. | A gateway team should get a vendor stand-in with one flag, and the preset is also the worked example of the configuration. It names only public model ids. |
| Running in a shared environment | One process, `--host 0.0.0.0`. Either `--no-log`, or a `log_capacity` sized for a run, since the log keeps request bodies. Each log entry names its provider. Restarting the process forgets the prompt cache and the log. | The prompt cache and the request log live in memory, so two replicas would disagree. One process answers about 2,000 requests a second (see Performance), which an integration environment does not reach. |

A configuration might read:

```toml
host = "0.0.0.0"
log_capacity = 20000
log_file = "/var/log/stuntllm/requests.jsonl"

[model_map]
litellm = "/etc/stuntllm/model_prices_and_context_window.json"  # optional

[usage]
output = 200
reasoning_share = 0.5

[providers.bedrock]
prefix = "bedrock"
protocols = ["bedrock_converse", "bedrock_invoke"]

[providers.bedrock.models."us.anthropic.claude-sonnet-4-5-20250929-v1:0"]
map = "bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0"  # the entry its flags start from
rules = ["anthropic-thinking-budget"]
supports_output_config = false                                # simulate a gap of this vendor

[providers.aggregator]
prefix = "aggregator"
protocols = ["openai_chat", "openai_responses", "anthropic_messages"]

[providers.aggregator.models."gpt-5"]
protocols = ["openai_chat", "openai_responses"]
rules = ["openai-reasoning"]
reasoning_effort = ["minimal", "low", "medium", "high"]

[providers.aggregator.models."claude-sonnet-4-5"]
rules = ["anthropic-thinking-budget"]

[providers.deepseek]
prefix = "ds"                    # api_base: http://mock/ds/deepseek
protocols = ["openai_compatible"]

[providers.deepseek.models."deepseek-chat"]
[providers.deepseek.models."deepseek-reasoner"]
```

### Decisions taken in phase 5

Each of these settles something the proposal left open, or records where the building found
the proposal wrong, in the manner of the rows above.

| Topic | Decision | Why |
| --- | --- | --- |
| The opt-in | As proposed. With no provider declared no request is answered differently, with two exceptions a client can see: the path is matched segment by segment as the client wrote it, and OpenAI's `reasoning_effort` schema holds every value its guide names (below). | Every existing test kept its meaning. |
| The path's segments | `raw_segments`: the path the client wrote is split before each segment is decoded, so a `/` sent percent-encoded stays inside its segment. A path decoded whole split a Bedrock ARN, with slashes of its own, and took its tail for the route. | An inference profile id or an ARN has to work as a model's id. |
| A prefix a route would win over | Refused where the server is built: a prefix may not start the way a route does, nor be a whole route. The longer route wins over a prefix, so a request meant for the provider would reach the route with no label at all. | A prefix named `openai` would never reach `/v1/chat/completions` behind it: Azure's `/openai/v1/…` routes take the path whole. |
| Whose 404 | "A 404 in the provider's format" is the format of the protocol the request is written in: the codec that matched answers, so the client's own SDK raises its not-found error. A route nobody serves under no declared prefix says both, that there is no such route and which prefixes are declared. | A request in OpenAI's protocol refused in Anthropic's format would be no error the client could read. |
| A codec's not-found answers | Two methods on `Codec`, `not_found(message)` and `model_not_found(request, model)`, and `refuses(request, kind, message)` for a refusal whose format depends on the request. Their defaults are the codec's 400 at 404, which is what OpenAI answers an unknown path with; a codec whose vendor has a shape of its own overrides them. No `ErrorKind` was added, so no codec's error table or sample changed. | The protocol's own "model not found" (Anthropic's `not_found_error`, OpenAI's `model_not_found`, Bedrock's `ValidationException`, Google's `NOT_FOUND`, Azure's `DeploymentNotFound`, DeepSeek's `Model Not Exist`) cannot be spelled with an existing kind. |
| The rule packs | Four, as proposed, each one function of the protocol, the body and the model's flags, answering with the vendor's refusal or nothing. A model's table lists the packs it takes, in the order they are read; the first refusal is the one named. A model that takes both of Anthropic's thinking modes lists both packs. Converse is read as the Messages body it carries (`additionalModelRequestFields` beside `inferenceConfig.maxTokens`). | Small functions say the combinations clearly. |
| A pack that needs a flag | `gemini-thinking` checks a budget against a range only the table knows, so a model listing it must set `thinking_budget`: a configuration error names the key. | A pack cannot guess a range. |
| The wording of a refusal | Quoted from the vendor's page where the page gives the 400 body, or from a body published in an issue tracker; the mock's own where neither does, and the rule says so beside it (the budget's floor, a sampling parameter on a model that takes none, an effort outside an Anthropic model's ladder, all of Gemini's). | No sample is recorded from a real provider (see Fidelity). |
| OpenAI's effort enum | The schema's `reasoning_effort` enum was `minimal, low, medium, high`. It now holds `none, minimal, low, medium, high, xhigh, max`, every value the reasoning guide names, and the model's flags decide. This a client can see without a provider declared: those three values are no longer refused by the schema. | A schema that refuses `xhigh` for every model never lets the per-model check run, and refuses requests the vendor takes. |
| What the packs do not check | `top_k` and `top_p` with thinking on (Anthropic states the rule and no body names the words), `thinking.type: "disabled"` and `"between_tools"` on the models that refuse them, forced tool use with a budget, and an effort combined with thinking off. | Each needs a flag per model that no map carries. |
| When the usage is counted | For a request with no directive of its own under a declared provider. A directive the request carries scripts the whole answer as before. A `[defaults]` table lies over the stand-in key by key: the stand-in counts the whole input side from the prompt, so a table that fixes `input`, `cache_read` or `cache_write` fixes that side. | The proposal says faults still come from `[defaults]`; with the table switching the stand-in off entirely, a run that scripted its retries would have lost the counted usage. |
| What is not counted | An embedding's usage, whose prompt no cache style reads: it keeps the default. A request a declared provider did not admit. | The input side is counted as `cache: "auto"` counts it, which needs a prompt cache's reading of the prompt. |
| A count of tokens | Measures the prompt and writes nothing to the cache (`PromptCache.serve(remember=False)` for the `count_tokens` operation), and agrees with what the request after it reports, in every part. | A vendor's count writes nothing to its cache; one that wrote would make the first request of a session read a cache it never paid to write. |
| Whether the model thinks | The codec's reading of the request's switch, on every protocol but OpenAI's and Google's: a reasoning model of OpenAI's thinks unless its effort is `none`, and a Gemini unless its budget is 0. On Vertex AI the two share a protocol, told apart by the body (`contents` or `messages`). | Chat Completions has no switch, and the Responses codec reads every request as reasoning; the usage rule needs the vendor's answer, not the protocol's. |
| The reply's text | Made from the request's body, read the same whatever the order of its keys, by a seeded generator of short sentences; about four bytes a token, ending on a full sentence. A request answered in a stream gets the text the same request gets whole: `stream` and `stream_options` are left out of what it is made from. | How an answer is delivered is not what was asked; a stream and a body of one request are one answer. |
| The log | An entry names its `provider` and keeps its `answer` (text, thinking, tool calls, stop reason) once providers are declared; without them it has neither key. A `log_file` is written whether or not the log in memory is kept. `body_limit` is configurable. | Reading a session after the fact, and keeping request bodies only as long as a run needs. |
| A body that carries credentials | `Codec.hides_body`: the request log keeps such a body by its size and the type its headers name, and no answer of the codec's. The token endpoint's body holds a refresh token or a signed assertion. | Credentials stay redacted everywhere, and the redaction until now covered headers only. |
| The token endpoint | A codec of its own, `oauth_token`, with `Codec.credential` saying a declared provider does not gate it: it is reached under any prefix. Any grant, a form or a JSON object, is answered with a static token and `expires_in`; a directive's `text` and `output` set the two, and a fault is answered in Google's OAuth error shape. | It is not a provider's protocol, and a gateway may name it under whichever prefix its deployment has. |
| Which `token_uri` reaches the refresh | A service account's. google-auth (2.63.4) reads `token_uri` from a service account's JSON (`from_service_account_info`) and for an authorized user overrides it with Google's own endpoint (`from_authorized_user_info`: "always overrides"); LiteLLM loads credentials through both. The proposal said either kind names it, which holds only when a client builds the authorized-user credential itself. | Found by the network guard: the first LiteLLM test, with an authorized-user credential, tried to reach `oauth2.googleapis.com`. |
| Claude on Vertex AI | On the `vertex_ai` codec's existing routes, under the `anthropic` publisher: `rawPredict` and `streamRawPredict` are read as Messages (`anthropic_compat`), with a schema of their own, the Messages request with `anthropic_version` in front and no `model` to require. Their answers and errors are Anthropic's (but see the errors Google's platform answers, below); every other method on that publisher is read as it always was. | One codec is one wire shape, and the path shape is Vertex's; a publisher's other methods were served before and an existing test pins that. |
| A deployment's `api_base` for Claude on Vertex AI | The model's own URL: LiteLLM appends `:rawPredict` (and `?alt=sse`) to an `api_base` whose path is more than an API version, and grafts Vertex's path onto it only when its path is empty or a version. | A prefix is neither, so it has to carry the path. |
| The preset's models | Claude Sonnet 4.6 (both modes), Opus 4.7 (adaptive only, no sampling parameter) and Haiku 4.5 (a budget only), GPT-5 and o3, DeepSeek's `deepseek-chat`, `deepseek-reasoner` and the v4 ids. The Claude models numbered 5 and later are left out: they think by default, and the mock counts reasoning only when a request asks. | The three Claude models cover every combination of the packs, and think only when asked. |
| The map and the documentation | The preset's flags are the map's names. Where the documentation says more than the map, the documentation wins and says so beside the flag: the map leaves `low` off Claude Sonnet 4.6 on Bedrock, and the effort page lists it for every model that takes an effort. | A mock seeded only from the map cannot catch the map's own mistakes. |
| What a gateway's own check hides | LiteLLM refuses an effort its map says a model lacks before any request leaves, and `allowed_openai_params` does not open that check (1.113.2). The mock's refusal is then for a client with no such check, which the OpenAI SDK is in the packs' tests. | Pinned in `test_litellm_vendors.py`: it is the design's own point made real. |
| `running(preset=…)` | Had accepted the name and read no preset: only `load_config` laid one under the document. Both go through one `with_preset`. | `running()` must accept what the file does. |

### Decisions taken for decision models (System One)

Added 2026-12-16 so that a router that calls a judge (Switchyard's `decision_clients` with
`format = "system_one"`, Jev) can be tested with the judge's answer in the test's hands.

| Topic | Decision | Why |
| --- | --- | --- |
| The protocol | `system_one`, a codec of its own, on `POST /api/alpha/decisions` (OpenRouter) and `POST /v1/systemone`. Its wire shape is what Switchyard's `SystemOneClient` sends and parses. | One codec is one wire shape; the two paths are the same shape. `/v1/decisions` is OpenAI's, a different one, and is not served. |
| The source of the shape | Switchyard's client (`crates/libsy-llm-client/src/system_one.rs`) and its answer reference, not OpenRouter's documentation or a recorded answer. The sample file says so. | That is the contract the system under test reads. A field the client ignores is left out. |
| What is scripted | A new directive key, `decision`: `choice`, `probabilities`, `noul`, `score`, `confidence`, and `questions` for one question's own. | A decision has no text or tool calls to put in the existing keys, and a router tests the number against a cutoff, so the probability is the key. Usage and faults keep their keys. |
| The defaults | A choice is uniform and selects its first option, a Boolean is `0.5`, a score is the middle of its rubric. | The answer a test did not script is neutral: neither candidate wins, and no cutoff but 0.5 is met. |
| A partial distribution | An option left out shares what is left of 1; a complete one has to sum to 1. `choice` alone takes `0.9`. | A test says `{"advantage": 0.8}` and means it; the client reads `probabilities.advantage` and needs the whole map. |
| A directive that does not fit | A 400 in the protocol's error format, naming the key: an option or question the request lacks, a key of another kind, a distribution that does not sum to 1, a score past the rubric. A shared key applies to the questions it fits, and one that fits no question is refused. To say it, `Codec.settle` may now raise `RefusedError`, which the server answers as it answers a refusal from `parse`. | Ignoring a misspelt `no_advantage` would answer the default and look like a router bug. `settle` is where the codec first has both the request and the directive. |
| The errors | OpenRouter's `{"error": {"code", "message"}}` at each kind's status, `retry-after` on a 429; the test may name another status. A content filter is sent as if nothing was asked, as for rerank. | The client reads the status and keeps the body as text; the shape is OpenRouter's, whose texts are from memory and listed in the README's "check first". |
| Credentials | Any credential is accepted, as on every other protocol; the 401 is scripted with `fault=unauthorized`. | Consistent with the rest of the mock. |
| The preset | `system_one` joins the `aggregator` provider, which already stands in for OpenRouter, with `typesafe/jev-1.13` served on that protocol only; its `endpoint` is `http://HOST/aggregator/api/alpha/decisions`. | The aggregator is the preset's OpenRouter; no provider of its own is needed. |
| The log | The directive's `decision` is kept as written. The entry's `answer` is the generic text answer (`ok`) and does not hold the decision; the response body is not logged. | `answer_of` knows text, thinking and tool calls only, and the log's `directive` says what was scripted. |
| Verified against | The shape in unit and conformance tests, with plain HTTP (no SDK exists for the protocol); and Switchyard's own `SystemOneClient`, run against the mock once by hand (see the pull request). That run is not part of this repository's tests. | The Rust client is the contract, and a Rust toolchain is not a dependency of this project. |

### Open questions

- Should a provider also answer its models list (`GET /v1/models` and the like) from its
  model tables? It is cheap and a client may probe it, but it is the first step toward the
  catalog sync this phase leaves out.
- How the hand-checked model tables are kept honest over time: recorded samples per model,
  or a periodic run against the real vendors.

## Phase 6: a local stand-in for every provider, and a check of a provider's protocol

Status: milestones 1 to 10 are built, 2026-12-23, as proposed except where the decisions below
say otherwise; no Testcontainers module was built. "Where the project stands" below is the state before the
phase. Facts taken from the web were fetched on 2026-12-23 and carry their URL; a fact from this
repository names its file.

LocalStack is what a team reaches for to test code that calls AWS: one image, one port, the
real SDKs with only their endpoint changed, and a public table of what each service covers.
This phase makes stuntllm that for LLM providers, in two directions that share one account of
what each protocol is.

- **Direction A, the client side.** stuntllm plays the provider, as it does today, and what is
  tested is an SDK, a framework, a gateway or an agent. The phase adds the first minutes of
  use, a public coverage table, and more targets than the one gateway tested so far.
- **Direction B, the provider side.** stuntllm plays the client. A set of probes is sent to a
  server that says it speaks OpenAI's or Anthropic's protocol (a self-hosted inference
  server, a reseller, an aggregator, a gateway's own front door), and each answer is checked
  against the protocol.

The first audience is a user who finds the project on GitHub: in use within minutes, and able
to see how far each answer can be trusted.

### Where the project stands

One row per protocol, read from `src/stuntllm/protocols/registry.py`, the codecs' `schema`
methods, each codec's `tests/` and `samples/`, and `src/stuntllm/tests/test_litellm_*.py`.

| Protocol | Request spec (`specs/`) | SDK conformance, by | Target that tested it | Direction B |
| --- | --- | --- | --- | --- |
| OpenAI Chat Completions | yes | `openai` | LiteLLM | first: the protocol most servers claim |
| Anthropic Messages, `count_tokens` | yes | `anthropic` | LiteLLM (not `count_tokens`) | first |
| OpenAI Responses | none | `openai` | LiteLLM | second, beside OpenResponses' own suite |
| Bedrock Converse | yes (`count-tokens` unchecked) | `boto3` | LiteLLM | later: few servers claim it |
| Bedrock InvokeModel | none | `boto3` | LiteLLM | later |
| Gemini API `generateContent` | written, not applied until milestone 8 | `google-genai` | LiteLLM | later |
| Vertex AI, Gemini and Claude | Claude's; Gemini's written, not applied until milestone 8 | `google-genai` | LiteLLM | no: a server claims the Gemini API, not Vertex's paths |
| Azure OpenAI | chat only | `openai` | LiteLLM | later, as OpenAI Chat on other paths |
| OpenAI-compatible (DeepSeek) | looser than OpenAI's, on purpose | none (plain HTTP) | LiteLLM | this is what direction B measures |
| OpenAI Embeddings | none | none (shape tests only) | none | second |
| Bedrock embeddings and images | none | none (shape tests only) | LiteLLM (embeddings) | no |
| OpenAI Images, Audio | none | `openai` | none | later |
| OpenAI and Anthropic Models | none | none (codec tests only) | none | second: clients probe it first |
| Files, batches (OpenAI, Anthropic, Bedrock) | none | each vendor's SDK | none | no |
| Video (OpenAI, Gemini, Vertex AI), asynchronous invocation | none | each vendor's SDK | none | no |
| OpenAI Realtime | none (events checked in tests) | `openai` | none | no |
| Rerank (Cohere's shape, Bedrock's) | none | `cohere`; none for Bedrock's | none | later |
| System One | none | none (no SDK exists) | none | no |

What the table says:

- Every protocol has a codec, and no sample is pinned: all 26 sample files are written from
  documentation (`"pinned": false`).
- A request is held to the vendor's schema on four APIs only. A body the real Responses API,
  InvokeModel or Embeddings API would refuse is answered.
- One target has been tested, LiteLLM, by a Python suite. No SDK outside Python, no
  framework and no agent has met the mock.
- Nothing reads an answer the way direction B needs: `specs/` describes requests only, and
  the code that compares an answer with a sample (`src/stuntllm/tests/samples.py`) is in the
  tests, which the wheel leaves out (`pyproject.toml`, `exclude`).

### What others do

Web-sourced, read from each project's own pages on 2026-12-23 and not tried.

- LocalStack shows, per service, "N of M operations implemented" and a table of operations,
  and publishes the same as JSON; its unmodified-SDK use is an endpoint URL or one environment
  variable (`AWS_ENDPOINT_URL`); `/_localstack/health` lists its services; it has
  Testcontainers modules for four languages.
  https://docs.localstack.cloud/aws/services/s3/
  https://docs.localstack.cloud/api-coverage/v1/services/s3.json
  https://docs.localstack.cloud/aws/connecting/aws-sdks/
  https://docs.localstack.cloud/aws/capabilities/networking/internal-endpoints/
  https://docs.localstack.cloud/aws/customization/integrations/testing/testcontainers/
- Its coverage was generated, not written: a script walked the botocore service models, sent
  a request per operation and recorded which were not implemented.
  https://github.com/localstack/localstack/blob/main/scripts/capture_notimplemented_responses.py
- A Testcontainers module is a pull request to a registry that points at code in one's own
  repository, and `GenericContainer` (an image, a port, a wait strategy) already runs any
  HTTP image.
  https://github.com/testcontainers/community-module-registry
  https://java.testcontainers.org/features/creating_container/
- Other mocks of LLM providers exist, and one is widely used: CopilotKit's aimock (TypeScript,
  about 1,000 stars and 640,000 npm downloads a week) speaks OpenAI's, Anthropic's, Gemini's
  and Bedrock's protocols, scripts usage and faults, and runs a daily drift check against the
  real APIs. VidaiMock (Rust) and mokksy (Rust, with Kotlin, Java, TypeScript and Python
  clients) cover a similar set.
  https://github.com/CopilotKit/aimock
  https://aimock.copilotkit.dev/drift-detection
  https://github.com/vidaiUK/VidaiMock
  https://github.com/mokksy/mokksy
- What their pages do not claim (an inference from reading them, not a test of them): refusing
  every body the vendor would refuse, in the vendor's words; a coverage table per operation
  and field built from the vendor's own spec; a matrix of a gateway's versions; a check of a
  provider. Their request checks are a chosen list of required fields or headers.
- For direction B, one protocol has a suite: OpenResponses publishes a compliance test for
  its specification of the Responses API. No general suite for "OpenAI-compatible" was found
  (five repository searches, which is weak evidence); vLLM, llama.cpp and Ollama each test
  their own server.
  https://www.openresponses.org/compliance
  https://github.com/openresponses/openresponses

So the phase does not compete on the number of protocols. What this project has that the
others' pages do not show is the vendor's request schema at the wire, usage to the cent, and
a matrix per version of a gateway; the phase makes those visible and adds the provider side.

### Scope

In scope:

- **First use.** One image on one port with nothing to configure (already so: `Dockerfile`,
  `GET /stuntllm/health`); a page per client that says which environment variable or
  constructor argument points it at the mock; a documentation site beside the results site.
- **A coverage table**, generated and public, per protocol and operation.
- **More targets** in the compatibility matrix than LiteLLM, including ones not in Python.
- **A provider check**, `stuntllm check`, with its results in the run format the site reads.
- **Fidelity in two layers.** In public, the vendors' machine-readable specs are compared
  with `specs/` and the samples every night. In private, samples recorded from real providers
  are kept outside this repository by whoever records them, and read through a public
  interface.

Out of scope, as before and unchanged by this phase:

- recorded samples in this repository or its CI; simulating a model; record and replay as the
  way a test is driven; load generation;
- model, price and usage sync for the vendor stand-in;
- any CI step on GitHub that needs a provider's key or costs money: on GitHub the provider
  check runs against the mock only;
- judging a provider's model, speed or price: direction B checks the protocol.

### One set of probes

The piece both directions and both fidelity layers share. A probe is a request, what must be
true of its answer, and what is only noted. Today the same knowledge is in three places: the
`request` of each sample file, the SDK conformance tests, and the fields `tools/spec_sweep.py`
walks. As probes, one set has three uses:

1. Against the mock, in this repository's CI: every probe must pass. The mock and the check
   agree, or one of them is wrong.
2. Against a real vendor, by a maintainer with a key, with the answers saved: these are the
   private samples.
3. Against a server that claims the protocol, by its owner or its user: this is direction B.

A real server takes no directive, so a probe cannot script its answer. A probe therefore asks
for a kind of answer in the prompt (a short text, a forced tool call, a request the vendor
refuses) and checks the shape and the order of events, never the words.

### Decisions to take

| Topic | Options | Proposal | Why |
| --- | --- | --- | --- |
| Where the probes live | (a) In the package, as data and a small runner, with the samples' comparison moved out of `tests/`. (b) A second package. | (a), with the vendors' SDKs as an optional extra (`stuntllm[check]`). | The probes, `specs/` and the samples change together, and a second package would pin them apart. The server's four dependencies stay as they are for a user who only runs the mock. |
| What direction B reports | (a) Pass or fail. (b) Levels per protocol: reachable; an answer's shape; a stream's events and order; tool calls; errors and refusals; usage. Each probe is `pass`, `fail`, `looser` (the server took what the vendor refuses) or `unsupported`. | (b). | A "compatible" server is rarely all or nothing, and taking an unknown field is a difference its user should see, not a failure. The run format already has `unsupported` (`src/stuntllm/results/model.py`). |
| What a provider is checked against | (a) The vendor's spec and the doc-written samples. (b) Also the private samples, when a directory of them is given. | Both, and the report says which. | A check against a recorded answer is worth more, and must not be needed. |
| First protocols of direction B | OpenAI Chat Completions and Anthropic Messages; then Responses, Embeddings and the model lists. | As listed. | They are what servers claim, and the two with a request spec today. For Responses, run beside OpenResponses' suite and say where the two differ rather than repeat it. |
| The interface to private samples | (a) `--samples DIR` and `STUNTLLM_SAMPLES`: a directory of files in the samples' own format, by protocol and name, each `"pinned": true` with what recorded it. A file there is used in place of the doc-written one of the same name; the shape tests and `stuntllm check` read both. (b) A plugin entry point. | (a). | A directory is the smallest thing that works, and with none given everything runs as today. |
| Keeping recordings out of the repository | A test refuses any file under `src/` marked `"pinned": true`. | Add it. | The one existing assertion (`test_sample_shapes.py`, "a sample is pinned only once it was recorded") says the opposite of what is now decided: pinned samples exist, elsewhere. |
| Where the private samples are kept | (a) A private git repository of their own. (b) Inside a private project that already tests against the vendors. (c) An unversioned directory on a maintainer's machine. | (a). **The maintainer's to decide.** | History shows when a vendor changed; (b) ties the samples to one project's release; (c) is lost with the machine. |
| Their format, and who updates them | The sample format plus `recorded` (date, model, SDK and probe-set version) and a sanitizer's version. Updated by the maintainer who holds the keys, when the nightly diff or a failing probe says a vendor changed; not on a schedule. | As stated. **The maintainer's to decide.** | A recording costs money and a person's attention; the public diff says when one is worth making. |
| The recorder | (a) Public: `stuntllm check --save DIR` writes sanitized answers; the tool is open, its output is not. (b) Kept private with the samples. | (a). | It is use 2 of the probes, already built for use 3. The sanitizer is the part that most needs many eyes: it removes credentials, ids and account names. |
| The vendors' specs, as the public layer | A nightly job fetches each machine-readable spec and reports: a request field the vendor has and `specs/` lacks, or the reverse; a sample answer the vendor's response schema refuses; a stream event name on one side only. | Build it per vendor as the source allows (next table). | It needs no key and no money, and it is the answer to phase 5's open question of how hand-checked tables are kept honest. |
| What a difference does | (a) Fails pull requests. (b) Fails the nightly run and shows on the site. | (b). | A vendor changing its API must not block an unrelated change. |
| Fetched or vendored | (a) Fetch at run time and keep nothing. (b) Keep a small inventory in the repository (field names per operation, the source's revision). (c) Vendor the whole spec. | (b). | The diff of a pull request then shows what the vendor changed, the files stay small (OpenAI's spec is 4.7 MB), and the license question stays simple. |
| More request specs | Responses; Embeddings (OpenAI); InvokeModel's Messages body; Bedrock's `count-tokens`; Azure's Responses and Embeddings follow from OpenAI's. | In that order. | Responses is the largest gap: clients and LiteLLM use it, and any body is answered today. |
| Generated or written specs | (a) Generate `specs/` from the vendors' files. (b) Keep them written by hand, with the nightly diff as the check. | (b). | The refusals are the vendor's own words at the vendor's own places, which no generator gives; the diff gives what generation was wanted for. |
| The coverage table | Generated from the registry, each codec's routes and `schema`, the probes' results and the samples: per operation, served; request held to the spec; parsed by which SDK; tested by which targets; pinned or not, as a count only. Published on the site and as JSON, and summarised by `GET /stuntllm/health`. | As stated. | LocalStack's table earns trust because a script wrote it. "Pinned" is a count, so the public table never says what was recorded. |
| How a target not in Python is run | (a) Each target is a small program in its own language, in its own CI job, against the image; it writes a run in the results format, which is plain JSON. (b) Python only. | (a), with `tools/litellm_matrix.py` made the general runner. | The run format already names a target and a version (`--stuntllm-target`); only the writer is Python today. |
| Which targets first | By users and by the cost of pointing each at the mock (table below). | The five listed. | |
| First use | A page per client (the variable or argument, three lines of code); `docker run` first in the README; `GenericContainer` recipes before any Testcontainers module. | As stated; a module for Java, Go and Node.js after the recipes show demand. | `GenericContainer` is enough for an HTTP image, and a module is code to maintain in three languages. |
| The documentation | (a) Split the README (1,266 lines) into a site on Pages, beside the results site. (b) Keep one file. | (a). | The first minute and the reference are different readers. |
| Naming the port and the variables | Keep `8000` and add `STUNTLLM_*` variables for what the command line takes. | As stated. | A container is configured by its environment; LocalStack's one variable is half of its ease. |

Where each vendor's spec can be had (web-sourced; each URL answered 200 on 2026-12-23):

| Vendor | Source | License | Use |
| --- | --- | --- | --- |
| OpenAI | OpenAPI 3.1, updated daily. https://raw.githubusercontent.com/openai/openai-openapi/main/openapi.yaml | MIT | Requests, answers and stream events. |
| Azure OpenAI | OpenAPI, generated from TypeSpec. https://raw.githubusercontent.com/Azure/azure-rest-api-specs/main/specification/ai/data-plane/OpenAI.v1/azure-v1-v1-generated.json | MIT | As OpenAI's. |
| Amazon Bedrock | botocore's service model, already a dependency of the tests; Smithy models as well. https://raw.githubusercontent.com/boto/botocore/develop/botocore/data/bedrock-runtime/2023-09-30/service-2.json | Apache-2.0 | Requests and answers. InvokeModel's body is a blob to this model: no help there. |
| Gemini API, Vertex AI | Discovery documents, fetched without a key; the protos. https://generativelanguage.googleapis.com/$discovery/rest?version=v1beta https://github.com/googleapis/googleapis | The protos are Apache-2.0; the discovery document states none. | Requests and answers. Compare against the protos if the discovery document's terms stay unclear. |
| Anthropic | No public spec URL was found. The SDK repository carries a spec for its own tests, and the SDK's types. https://github.com/anthropics/anthropic-sdk-python/blob/main/scripts/mock-spec.json.gz | The repository is Apache-2.0; the spec file's own terms are not stated. | **Not verified**: the file was not opened. Fall back to the SDK's types (`anthropic.types`), which the tests already install. |
| OpenResponses | OpenAPI. https://www.openresponses.org/openapi/openapi.json | Apache-2.0 | A second reading of the Responses API. |

The targets, ordered by users and by cost (downloads are for the week of 2026-12-15, from
`api.npmjs.org` and `pypistats.org`; how each is pointed at the mock is from its source or
documentation, not tried):

| # | Target | Users | Pointed at the mock by | Cost |
| --- | --- | --- | --- | --- |
| 1 | OpenAI's and Anthropic's TypeScript SDKs | npm 66M and 82M a week | `OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL` | Low: the first job in another language, and the pattern for the rest. |
| 2 | Vercel AI SDK | npm 51M | The same variables; Google's provider by a constructor argument only | Low after 1: the same job. |
| 3 | LangChain (Python) | PyPI 43M | `base_url` on the chat models | Lowest: runs in the suite that exists. |
| 4 | Claude Code and Codex CLI | npm 15M and 30M | `ANTHROPIC_BASE_URL`; `openai_base_url` in Codex's configuration | Medium: an agent loop takes several scripted turns, and a headless run of each. It is the test nothing else gives: a whole agent on a scripted provider. |
| 5 | OpenAI's and Anthropic's Go SDKs | not measured | `OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL` | Low: a third language, and the base of the Go gateways. |

Next, not ranked: `google-genai` for JavaScript and Go, the AWS SDKs for JavaScript and Go
(their requests are signed, which the mock's SigV4 check already reads), OpenAI Agents SDK
and Pydantic AI, Spring AI, and a second gateway. For the gateways other than LiteLLM
(Portkey, Bifrost, new-api, Kong's `ai-proxy`) how the upstream's address is set was **not
verified**, and it decides their cost.

Sources for the two tables' rows are the repositories and pages named in them, and:
https://github.com/openai/openai-openapi
https://github.com/Azure/azure-rest-api-specs
https://raw.githubusercontent.com/anthropics/anthropic-sdk-python/main/.stats.yml
https://ai-sdk.dev/providers/ai-sdk-providers/openai
https://code.claude.com/docs/en/llm-gateway
https://developers.openai.com/codex/config-advanced

### Milestones

Ordered by what a new user gains; each can be released alone. A is the client side, B the
provider side, F the fidelity both rest on.

| # | Milestone | Part | Done when |
| --- | --- | --- | --- |
| 1 | The coverage table, generated, on the site and in `/stuntllm/health` | A | The table above is a build's output, and a codec added without a row fails the build. |
| 2 | The nightly diff against OpenAI's spec and botocore's model | F | A field added upstream shows on the site the next morning; the first run's findings are fixed or listed. |
| 3 | A request spec for Responses | F | A Responses body the API refuses is refused in its words; `tools/spec_sweep.py` covers it. |
| 4 | First use: the client pages, `STUNTLLM_*` variables, the documentation site | A | Someone who has not seen the project points an SDK at the image from the page alone. |
| 5 | The probes, in the package, and `--samples DIR` | F | The shape tests pass on the doc-written samples and on a directory of pinned ones; the repository refuses a pinned file. |
| 6 | `stuntllm check` for Chat Completions and Messages, with `--save` | B | It passes whole against the mock in CI, fails where a fault is injected, and its run shows on the site. |
| 7 | The target runner, and targets 1 to 3 | A | The site has a column for each, per version. |
| 8 | The diff for Gemini, Azure and Anthropic; specs for Embeddings and InvokeModel | F | Each vendor has a source or a stated reason it has none. |
| 9 | `stuntllm check` for Responses, Embeddings and the model lists | B | As 6. |
| 10 | Targets 4 and 5; Testcontainers modules if the recipes are used | A | As 7. |

### Open questions

- Whether a public page should show the results of `stuntllm check` against named third-party
  servers. It would be the most-read page of the project, and it is a statement about someone
  else's product made from one run. Proposed: no; the project publishes the tool and its
  result against the mock, and a server's owner publishes their own.
- Whether Anthropic's spec file in its SDK repository may be read by a public nightly job. It
  must be opened, and its terms read, before milestone 8.
- How a probe forces a tool call or a refusal on a server whose model is small. A probe that
  depends on the model's good sense will report the model, not the protocol.
- Whether `looser` should be a finding at all for a provider that documents its extensions
  (DeepSeek's `reasoning_content`, for one). Proposed: a per-provider list of known
  extensions, as `presets/vendors.toml` lists models.
- Hosting, still open from the first decisions: the documentation site would be the second
  thing on this repository's Pages.

### Decisions taken in phase 6

Milestones 1 to 10. A later row overrides an earlier one.

| Topic | Decision | Why |
| --- | --- | --- |
| Where "parsed by" and "tested by" come from | From a test run: a pytest plugin records which operation each SDK's conformance test and each target's test reached. A build that saw no run says so. | A declared list would be written by hand, which is what the table is to avoid. |
| The table's rows | Each codec names its operations (`Codec.operations()`). Whether a row is held to a spec is asked of the codec; the count of pinned samples is per protocol, not per operation. | A sample file is a protocol's, and nothing in it says which operation a sample is of. |
| The table in `/stuntllm/health` | Four counts, from the registry alone. | The server has no test run to read, and health is asked often. |
| The Gemini request schema | Found: it is written and no request reaches it, because `GoogleCodec.spec_of` compares the route's operation with method names. Not fixed here; the table and the docs say it is not held to a spec. | Applying it failed 9 of the suite's tests and 2 LiteLLM tests: the schema refuses bodies the API takes, so it needs its own change. The table above, which says yes, was wrong. |
| Where the nightly diff runs | A job of `results.yml`, on the nightly schedule and by hand, never for a push or a pull request. The site keeps the last report it has. | The site is built there. |
| What the diff covers | OpenAI (Chat Completions and Responses requests, samples, four streams) and Bedrock (Converse and ConverseStream). `required` is not checked against samples, which are partial, nor InvokeModel, whose body is a blob. The inventory holds request fields and event names of the compared operations only. | Gemini, Azure and Anthropic are milestone 8. |
| The first diff run | 58 differences left, each listed with its reason in `tools/inventory/known.toml`; the request fields that `specs/` lacked or misnamed were fixed first. | Most of what is left is Responses events of built-in tools the mock does not serve. Two entries are not verified against the live API and say so. |
| How far the Responses spec goes | Top-level names are all OpenAI's; below them only message items, function tools and a JSON schema format are strict. No field is required at the top, and `max_output_tokens` is at least 16. | The other item and tool types are many and change often, so a strict tree would refuse bodies OpenAI takes. The diff is as shallow there. |
| The documentation | Markdown pages under `docs/`, rendered by GitHub, not a site on Pages. The README links to them by their GitHub address. | No site generator is added, and PyPI shows the README, where a relative link is broken. |
| Variables and flags | A flag beats its variable, a variable beats the file. The image sets host and port as variables, not as flags. | A flag in `CMD` would beat any `docker run -e`. |
| The client pages | Two cases need more than a base URL, and the pages say so: the JavaScript Bedrock runtime client needs an HTTP/1.1 handler, and `google-genai` for Python ignores `GOOGLE_VERTEX_BASE_URL` when only the environment turns Vertex mode on. The Java Testcontainers recipe was not run. | Found by running the snippets. |
| Where the probes are | `stuntllm.probes` (the probes, the shape comparison, the sample loading) and `stuntllm.check` (the runner, the sanitizer, the command). | The wheel leaves `tests/` out. The runners that send directives stay in the tests. |
| The assertion on unpinned samples | It is in a codec's `test_samples.py` and in the runners, not in `test_sample_shapes.py`. A shipped sample is still unpinned; a runner accepts a pinned one only with what recorded it. The test that refuses a pinned file under `src/` is in `test_sample_shapes.py`, and leaves out `.py` files. | Recordings exist, elsewhere. Code and tests have to name the mark. |
| Pinned samples in the coverage table | The count of a private directory given with `--samples`. | The package's own are never pinned. |
| A sample against an answer, in a check | A difference from a documented sample is a note; from a recorded one, a failure. | A documented sample holds optional fields a compatible server may leave out. |
| The probes of a feature a server lacks | A 400, 404, 405, 422 or 501 to tool calls, `count_tokens` or `stream_options` is `unsupported`. | A server says no in any of these. |
| `looser` in a run | A new outcome of the results format, with a column on the site. A check with `looser` and `unsupported` cases and no failure exits with `0`. | Written as `passed` it would be lost, and `failed` it is not. |
| Known extensions of a provider | No list. A probe reads only what an answer must have, so extra response fields pass; a documented request extension shows as `looser`. | None of the probes sends a provider's own field. |
| Forcing a tool call, a refusal | `tool_choice` names the tool; refusals are of requests no vendor takes, and of a wrong key. Against a stuntllm server, `--directives` sends each probe's directive. | Nothing depends on the model's choice of words. A server that ignores `tool_choice` fails, which is the protocol's fault and not the model's. |
| The key of a check | `STUNTLLM_CHECK_API_KEY` unless `--api-key-env` names another; headers the SDKs take from the environment are removed, and no redirect is followed. | A vendor's key or organisation id must not reach the server being checked by default. |
| What `--save` keeps | Structure, and the strings that name it. Error messages only with `--keep-messages`, redacted by pattern. | An account or organisation name in free text cannot be found by a pattern. |
| A recorded stream | Events of one shape in a row are written once, marked `repeats`, and a stream of unnamed events is then matched whole. | How many deltas a model sends is not the protocol's. |
| The extra's versions | `openai>=3.66,<4`, `anthropic>=2.19,<3`, the versions it was run with. The Docker image does not install it. | Older ones were not tried. |
| Where CI runs the check | In the suite, and in `results.yml` against a started mock, whose runs the site shows. | Done when its run shows on the site. |
| The runner's file | It stays `tools/litellm_matrix.py`; `targets` lists what it runs, and `run --target` picks one, LiteLLM by default. The programs' half is `tools/targets.py`. | The workflow and the docs name the file, and LiteLLM's columns are unchanged. |
| What a target's program writes | A short file of its cases; the runner makes the run of it, and passes a case only when the mock's log holds a request with the case's tag. The programs run against a mock the runner starts, not the image. | One writer of the run format, and a client that answered from somewhere else does not pass. |
| Keeping a client on the mock | `sandbox-exec` on macOS, a network and a mount namespace on Linux (`tools/confine.sh`), the way out and the configuration directories tried before any client starts. Both keep the real client configuration directories and credential files from being read or written; on Linux only those that exist, and the client cannot use sudo there. LangChain and LiteLLM stay under the suite's socket guard. | A client may hold a developer's login, and one variable it does not read is enough for a request to leave. |
| Versions of the new targets | One each, the lockfile's. | A matrix of versions is LiteLLM's alone until someone asks. |
| The agents | Claude Code with `--bare`, and Codex CLI with its own sandbox off inside the runner's, each with a fresh configuration directory and a placeholder key. Their subscription cases sign in with an invented token instead: Claude Code with `CLAUDE_CODE_OAUTH_TOKEN` and no `--bare`, Codex with a `chatgpt` `auth.json` of invented values. | The runner's sandbox is around the whole process. A sign-in that was never issued can reach no one but the mock, and Claude.ai's terms do not allow a third party to log in with an account (https://code.claude.com/docs/en/legal-and-compliance.md). |
| `client_metadata` on Responses | Taken, though OpenAI's OpenAPI file does not name it. | Codex CLI sends it, and the strict spec refused Codex. |
| The Gemini request schema, again | Applied, in two trees, the Gemini API's and Vertex AI's, corrected against the protos and the Gemini API's reference. `contents` is a list or one `Content` object, never a string; every list takes a lone element, and an enum takes its name in any case or its number, as Google's REST examples and proto3 JSON write them. What a tool or a media setting is configured with takes any value. This overrides the earlier row. | The tests that had to change sent `contents` as a string, which neither reference defines. The lone elements and lower-case names come from `rest/system_instruction.sh` and `rest/function_calling.sh` in https://github.com/google-gemini/api-examples; for Vertex AI no example was found. |
| InvokeModel's schema | Every Messages field and the SDK's beta body fields, whether or not Bedrock's table lists them, since no refusal of one is verified; `anthropic_version` required. `model` and `stream` are refused: the model is in the path, a stream is asked for by the route, and the SDK takes both out before it sends. A signature is asked for before the body is read. | Tests and samples that left the version out were changed: Bedrock requires it. |
| Embeddings' schema | No `metadata`: a directive travels in the input or the URL. | OpenAI's file closes the object. |
| Gemini and Vertex AI in the diff | Against the protos. Vertex AI's is compared with `v1` and `v1beta1` together, `v1beta1` being what the SDK asks for. Fields the Gemini API's reference has ahead of them are listed, as are fields Vertex AI is given from the Gemini API, which is all of them, since no refusal of one is verified. | The discovery documents state no terms. |
| Anthropic in the diff | Against the installed SDK's types. Its spec file was not opened, fetched or copied. | The types say nothing of what is required or of a value's range, do not show what the server validates, follow the API at the SDK's pace and leave beta fields out. |
| Azure in the diff | Requests and samples; no stream events, since the file gives a stream no schema. | There is nothing to compare. |
| What the probes changed in the mock | A Response carries `tools`, `tool_choice` and `parallel_tool_calls`, its text events `logprobs`, and an Anthropic model `lifecycle`. | The vendors' SDKs require them. |
| A model list's check | `--model` is the model retrieved. There is no documented sample to note a difference from. The Anthropic probes hold a model to the SDK's `ModelInfo`, `lifecycle` with it, so a server that leaves that out fails. | The package has no sample of a model list. |
| OpenResponses' suite | Named in the probes and in `docs/check.md`; not run, and no case-by-case list of where the two differ. | It was not tried. |
| The new request schemas and the sweep | `tools/spec_sweep.py` was not extended to Embeddings or InvokeModel's body. | The task asked that they be checked at the wire; what LiteLLM sends them is checked by its suite alone. |

## Decisions taken in phase 7

| Topic | Decision | Why |
| --- | --- | --- |
| What Tier 1 covers | Two error kinds, `usage_limit` (a plan's window is used up) and `usage_not_included` (the plan has no such model), the `window` and `plan` keys, and the two subscription windows `five_hour` and `seven_day` in `rate_limits`. Nothing is counted: the test says which window is used up. | The agents' subscription UX is what a gateway's tests need to drive; a usage counter is a stateful simulator and stays out until someone asks. |
| Who answers in its own way | Anthropic Messages answers `usage_limit`; OpenAI Responses answers both kinds. A codec declares this in `answers`, and `build_plan` answers any other kind as the protocol's plain `rate_limit`, so no codec is asked for a kind its tables do not hold. | The plan is built once, in `core`; a codec that cannot say a subscription's limit would otherwise have to invent a shape its provider never sends. |
| The 429s | Anthropic Messages sends its plain `rate_limit_error` body with Claude's `anthropic-ratelimit-unified-*` status headers; OpenAI Responses sends ChatGPT's 429 for Codex, whose body names `usage_limit_reached` or `usage_not_included`, the `plan_type` and, for a limit, `limit_window_minutes` and `resets_at` — a number of seconds since the epoch, never a date in text, which makes Codex give up on the whole error. Neither sends `retry-after`, because waiting a second is not what clears a plan's limit. | Taken from Codex's source and from local probes of both agents (see [Fidelity](fidelity.md)); the mock's message texts are placeholders. |
| Headers on a 200 | The usage headers are sent on an answer too, but only when the directive set a window's value; a status header is never sent on a 200. | Nothing is invented on a provider's wire that the test did not ask for. |
| What is left out | A usage counter, Anthropic's rate-limit tiers, `x-codex-limit-name`, `x-codex-promo-message`, `x-codex-rate-limit-reached-type` and the `x-codex-credits-*` headers, and Claude Max's account-level variants. | Each needs a stateful model or a wire shape no probe of the agents reached; a later phase takes them when a test asks. |

## Decisions taken for cut answers

| Topic | Decision | Why |
| --- | --- | --- |
| The key | `stop`, with the one value `max_tokens`. It sets the word the answer ends with and touches nothing else. | A test scripts content and usage already; the reason they ended was all that was missing. |
| With other keys | An error sends no answer, `content_filter` wins over `stop`, and a stream a fault breaks off never says why it ended. `stop` with `tool_calls` is taken as written. | A fault is what goes wrong with the answer; a script that asks for both gets both. |
| The stand-in | With providers declared and no directive, a limit under the `[usage]` output cuts the text and thinking to it and ends with `max_tokens`. An equal or higher limit changes nothing. | A client's truncation handling cannot be tested against a mock that always finishes. |
| Scripted answers | Never cut or relabelled by the request's limit: not a directive's, not one whose `[defaults]` set `output` or content, and nothing on a mock with no providers. | What a test wrote is what it gets, and the defaults stay compatible. |
| What is left out | Stop sequences. A cut in the middle of a tool call came later, as a call's raw `arguments` (below). | No test asks for it. |

## Decisions taken for scripted misbehaviour

| Topic | Decision | Why |
| --- | --- | --- |
| The keys | `arguments` and `id` on a tool call, `error_message` beside `fault`. | A well-formed envelope with wrong contents is what a client's error handling meets, and `input` cannot say it. |
| `arguments` and `input` | One or the other; a call with both is an error. | Both are the arguments. |
| A wire that holds an object | A string that is a JSON object is sent as it; anything else, an object that parsing would change, or one nested over 100 deep, is a 400 naming the key. Asked before the request reaches a codec's state or the prompt cache. | Silently sending `{}` or a repaired object would let a test pass without testing anything. |
| An explicit `id` | Sent as written, with no prefix and no check of its form, and may repeat. The items of a response keep ids of their own. | A repeated or odd id is the misbehaviour. |
| Gemini's `functionCall.id` | Sent only for an explicit `id`. | An answer without one stays byte for byte as it was. |
| `error_message` | Replaces the text of every error answer, subscription limits and a filter that is an error included; ignored where there is no error answer, like `retry_after`. | One rule: if the body says why it failed, the test can say it. |
| A lone surrogate | Refused when the directive is read, in every string an answer can send (see [below](#decisions-taken-for-lone-surrogates)). | No wire can send it as text. |
| What is left out | The text of the error inside a `midstream` stream, and random misbehaviour. | No test asks for the first; the second is not scripted. |

## Decisions taken for paced streams

| Topic | Decision | Why |
| --- | --- | --- |
| The keys | `ttft_ms`, the wait before the first byte, and `chunk_ms`, the wait between two stream events, both `0` by default. They are directive keys, not `fault` values. | A pace goes with an answer and with a fault alike, and one `fault` value could not be combined. |
| With `slow` | The waits add: `delay_ms`, then `ttft_ms`. | A pace set in `[defaults]` then does not make a request's `slow` any faster, and `slow` means what it did. |
| HTTP errors | Not paced. `content_filter`, a 200, is. | The keys are about an answer being generated, and a provider refuses before it generates. A `[defaults]` pace then leaves a test's errors and retries quick. |
| Jitter, rates, WebSocket | Left out: no jitter, no tokens per second, no rate per block, and a WebSocket conversation ignores both keys. | A fixed pace is what a test can assert on. A socket's next message is the client's to send, so it cannot say that the client left. |
| A client that leaves | Every wait of an HTTP answer watches `receive` for `http.disconnect` and gives the answer up. The entry has `client_left: true`, with status `0` before the answer started and the status sent after. | uvicorn drops what is sent on a closed connection without an error, so the wait is the only place to learn it. An entry of a client that stayed is unchanged. |
| Without the keys | Nothing is watched and events are written in the same loop as before. | A load test must not pay for a pace it did not ask for. |

## Decisions taken for stored Responses

| Topic | Decision | Why |
| --- | --- | --- |
| What is served | `GET` and `DELETE` of a Response, and `previous_response_id`, `store` and `background` on the object. No streamed retrieval, `background` work, `/cancel`, `/input_items` or conversations. | The round trip a client or gateway test needs first. |
| Where it is kept | In the `openai_responses` codec, as the bytes sent, by label and account. The server hands a codec both on `IncomingRequest`. | `core` knows no protocol, and a retrieved Response equals the created one. |
| How many | The last 1000 (`MAX_STORED_RESPONSES`) in at most 64 MiB of bodies (`MAX_STORED_BYTES`), over all owners. | The vendor keeps 30 days; a mock's memory is bounded, however large an answer is. |
| The routes | They take only an id that starts with `resp_` (`Route.param_prefix`). | A bare `{response_id}` took the last segment from a label that ends in `responses`. |
| The log | A retrieval or deletion keeps no `answer`. | It generates none. |
| A client that leaves | The Response is kept from its first byte on, whole; a client that left before that leaves none. | The answer is made before it is sent, and taking it back would need the server to tell the codec how the sending ended. |
| Pace on a retrieval or deletion | `ttft_ms` is waited, as on any answer. | One rule for every answer of every protocol. |
| An unknown `previous_response_id` | A 400 only with providers declared. | Only a stand-in for a vendor claims to know the vendor's state; tests against the bare mock keep passing. |
| A follow-up's earlier turns | Not counted in usage or the prompt cache. | Counting them means keeping each input and rebuilding the prompt; left for a later slice. |
| `background` | Always false. | The mock answers at once and claims no work it did not do. |
| Azure OpenAI | Its objects carry the three fields; it keeps nothing. | Its retrieval has its own paths, errors and `api-version`: a slice of its own. |

## Decisions taken for routes that name no model

| Topic | Decision | Why |
| --- | --- | --- |
| Which requests are looked up | Only those that name a model (`Codec.names_model`). An upload, a batch, and a list, lookup, cancel or deletion of something kept are admitted by the provider's prefix and protocols alone. | There is no model to look up; asking for one answered every such route with "model not found" for a model named "". |
| Which provider | The one of the longest prefix the path is under, as for every request. | One rule, and no choice left to registration order. |
| What is kept | Not scoped to a provider. | As without providers, and no test has asked for more. |
| `GET /v1/models` | The mock's fixed list, not the provider's table. | Model listing is out of scope for phase 5. |
| A batch's lines | Each line is held to its model when the batch is created, as its API's own route holds a request: the lookup (`Codec.line_refusal`), and for a line it refuses or one that names no model, the schema first. A refused line fails with that route's answer. The model's own `protocols` apply, the provider's do not, and neither do rule packs or `[usage]`, but for [`shaped`](#decisions-taken-for-forced-shapes). | A line must not be answered for a model the plain route refuses. A provider may serve batches alone. A line was never checked against a rule pack. |

## Decisions taken for a message batch's errored line

| Topic | Decision | Why |
| --- | --- | --- |
| Its shape | `result.error` is an error response, `{"type": "error", "error": {"type", "message"}}`. | `MessageBatchErroredResult.error` in the `anthropic` SDK is an `ErrorResponse`, and the [batch guide](https://platform.claude.com/docs/en/build-with-claude/batch-processing) reads `result.error.error.type`. |
| `request_id` | Left out. | Optional in the SDK's type, and no API request of its own stands behind a line. |

## Decisions taken for the errors of Claude on Vertex AI

Neither vendor publishes the body of an error of `rawPredict`, so each row is INFERRED.

| Error | Envelope | Why |
| --- | --- | --- |
| `unauthorized` (401), `rate_limit` and a subscription limit (429) | Google's: `{"error": {"code", "message", "status"}}` | The platform checks the credential and enforces the [quotas](https://docs.cloud.google.com/gemini/platform/models/partner-models/claude/quotas), before the model, and its [API errors](https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/models/api-errors) follow Google's error model. The quota named in a 429's `details` is the Gemini placeholder. |
| `invalid_request`, `context_too_long`, `server_error`, `overloaded` (529), and the error event inside a stream | Anthropic's: `{"type": "error", "error": {"type", "message"}}` | What the model's side says of the request or of itself, in the format of its answers. `AnthropicVertex` reads `error.type` from it. |
| A request the mock refuses (schema, rules, directive), an unknown model | Anthropic's, as before | A gateway reads it as it reads Anthropic's refusal. |
| A provider that does not serve the protocol or the model on it | Google's, as before | No model is reached. |

## Decisions taken for lone surrogates

| Topic | Decision | Why |
| --- | --- | --- |
| A test's own string | Refused when the directive is read, a 400 naming the key, in every string an answer can send (`Sent`, `SentObject`), and in a `rate_limits` value that no header can carry. `tag` and `fail_on` are never sent and take any string. | The test asked for bytes no answer can have. One rule for all of them, whether or not this answer would send the key. |
| A request's own string | Never refused for it: `jsonio` writes a JSON that holds one with its non-ASCII characters escaped, and the prompt is counted and cached from that JSON. | The mock repeats what it was sent, and the escape reads back the same. INFERRED: a real API may well refuse such a request. |

## Decisions taken for forced shapes

| Topic | Decision | Why |
| --- | --- | --- |
| What | With providers declared and no directive, a forced tool call or a structured output is answered in that shape, filled with a minimal instance of its schema. | A client that parses the answer breaks on prose. The shape is a fact of the request, as the output limit is. |
| Why it is not a model | No value is chosen from the prompt: zeros, empty strings, the first of an `enum`, `false`, `null`. Same schema, same answer. | It gives a parser something to parse and claims no meaning. |
| The switch | `shaped` in the `[usage]` table, `true` by default. | That table says what a request with no directive is answered with, and already layers file, provider and model. |
| What wins | A directive; a `[defaults]` table that sets `output` or content; a forced tool over a format. | What a test wrote is what it gets, as with the cut. |
| What cannot be built | The answer is the same as for any request. No refusal, no 500, no value that was not checked against the schema. | A guess that fails the client's validation looks like the client's bug. |
| Required only | Optional properties are left out. OpenAI's strict mode lists every property as required. | The least value that is valid, and the one that ends a recursion soonest. |
| The output limit | A shaped answer is cut only when it does not fit the limit. Text is cut mid-JSON; a tool call is left out; both say `max_tokens`. | A vendor cuts what runs over, not a short answer. Most wires hold a tool's input as an object, so half of one cannot be sent. |
| OpenAI's `finish_reason` | A Chat Completions choice that names a function ends with `stop`; `required`, and `allowed_tools`, with `tool_calls`. Only the shaped answer: a scripted call keeps `tool_calls`, and so do the OpenAI-compatible providers. | INFERRED. OpenAI's [earlier function calling guide](https://github.com/disler/benchy/blob/main/ai_docs/openai-function-calling.md) (a copy) said a forced call ends with `stop`, for `required` as well as for a named function; the current guide is silent; the current reference says `tool_calls` if the model called a tool. |
| Verdicts | A value is valid, invalid or unknown for a schema, and only valid is kept. | Counting "cannot judge" as "does not match" let `oneOf` vouch for invalid values. |
| Cost | One budget, charged by size for every schema, value and name read; past it there is no instance. | The schema is the caller's, and the server answers on one loop. |
| Cost of a batch | Its lines share one budget of work and one of characters, and a schema is filled once. The characters grow by the length of each line's schema, so the answers stay in proportion to the input. They are filled when the batch is created, in order, and kept with it; a refused line is not filled, nor is one with a directive of its own. | A thousand lines must not cost a thousand budgets, nor a list of batches one for each, and a batch read again must answer the same. |
| What a batch keeps | The lines of one schema share one instance, which nothing changes, and an ended message batch keeps each result line as the bytes it sends. | A copy a line took about 100 MB for each batch of 900 lines whose arguments hold 1,600 empty objects. |
| A union's tags | In a branch, an optional property with a single value, or the `discriminator`'s, is filled; if that cannot be, the branch is tried without. | Pydantic leaves a tag with a default out of `required`: `{}` then matches two branches of a `oneOf`, and Pydantic takes it in neither. |
| `pattern` | Only Zod's own patterns for its formats, matched to the character, each with a string known to match. | Zod writes them beside `format`, so its schemas would never be shaped. A request's expression is never run: it can take exponential time, and its dialect is ECMA-262's. |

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

Decision models: System One (Jev), at OpenRouter's `/api/alpha/decisions`.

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
- A subscription's usage limit and a plan without the model: `usage_limit` and
  `usage_not_included`, answered in the two formats the agents read (Anthropic Messages'
  `anthropic-ratelimit-unified-*`, ChatGPT's 429 for Codex), a plain 429 everywhere else.
- Rate-limit response headers.
- Faults: slow first byte, stream cut midway, a hang with no answer, a connection reset.
- A chosen pace: a wait before the first byte and between stream events.
- Binary outputs (image, audio, video) answered with small fixed sample files.

## How a test controls a response

A directive travels with the request, so the system under test needs no configuration
change. Three channels, highest priority first:

1. a marker in the request body (in the last user message, or in `metadata`);
2. the path prefix or query of `api_base`;
3. a header.

Without a directive the server returns a fixed default response, unless it was started with
defaults: a configuration file's `[defaults]` table holds keys that every request gets
wherever its own directive lacks one.

The channels take this form (the full reference is the README):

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

These are `GET /stuntllm/requests` (narrowed by `tag`, `label` and `limit`),
`POST /stuntllm/reset` and `GET /stuntllm/health`. A credential header is one whose name
contains `auth`, `key`, `token`, `secret`, `cookie`, `signature`, `credential`, `session`,
`password`, `jwt` or `bearer`; its value is replaced by `<redacted>` the moment the request is
read, so the log never holds it, not even between a request's arrival and its answer. A body is
kept parsed when it is JSON of at most 256 KiB, and cut otherwise; an inline file in it by its
type and size. A form is kept by its fields and its files, and any other binary body by its
size and its content type: the log keeps no byte of a file. Each event of a WebSocket
conversation is an entry of its own, of method `WS`.

Inside a test process the log is read with no request at all (`Running.requests()`, in the
README's "In a test process"). That read waits for the answers already sent to be written,
and so never misses a request whose answer the test has just received.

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
    models.py         # settings shared by the models in core
    plan.py           # ResponsePlan: blocks, tool calls, thinking, usage, fault
    usage.py
    faults.py         # errors and faults, and answer(): how a fault is applied
    recorder.py       # the request log
    bodies.py         # the bodies that carry files: forms, and binary data inline in JSON
    prompt_cache.py   # what cache: "auto" counts
    rate_limits.py    # rate-limit response headers, by what they limit
    response.py       # Response, and the encoding half of the codec interface
    jsonio.py
    jobs.py           # state machines: video jobs, batches, files
  transports/
    sse.py
    aws_eventstream.py
    websocket.py      # JSON events over an ASGI connection: the framing, a Channel, close codes
    samples.py        # binary outputs: the small fixed files in files/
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
    openai_chat/      # every codec is one sub-package, laid out as the one above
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
    system_one/       # decision models: choice, Boolean and score answers, scripted by `decision`
    google_auth/       # Google's OAuth token endpoint
    anthropic_files/
    anthropic_batches/
    openai_files/
    openai_batch/
    openai_videos/
    openai_realtime/
    gemini_video/
    bedrock_batch/
    bedrock_async_invoke/
    bedrock_embeddings/  # library modules of bedrock_invoke's families, as bedrock_images/
  server.py           # builds the ASGI app from the registry
  cli.py
  config.py          # the optional configuration file: the flags' keys, [defaults] and the vendors
  vendors/           # standing in for a vendor, once the configuration declares providers
    models.py        # a provider, its models, and the lookup by a request's label prefix
    tables.py        # how the configuration's provider, model and usage tables are checked
    model_map.py     # LiteLLM's public model map, read from a file: where a model's flags start
    standing.py      # what a request with no directive is answered with: usage and text
    rules/           # the rule packs, one module per model family
  presets/           # the vendor configurations the package ships (vendors.toml)
  testing/            # the mock in a test process: running() and Running
  pytest_plugin.py    # the pytest fixture `stuntllm`: the one module that imports pytest
  results/            # how a run came out: the run, the reporter that writes it, the site
    model.py          # Run and Case, the bundle, reading a run, a bundle, or a folder of either
    pytest_plugin.py  # -p stuntllm.results.pytest_plugin: one run per pytest session
    site.py           # the static site: index, a page per group, a page per run, the bundle
    __main__.py       # python -m stuntllm.results site RUNS... --out DIR
    style.css
    tests/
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
- `error(kind)`: the protocol's own body, status and headers for an error kind;
- `limit_error(plan)`: the protocol's own answer for a subscription limit, asked only for the
  kinds its `answers` names.

Phase 1 added two methods to the last three, because a stream needs more than its events:

- `stream_headers(plan)`: the headers of the streaming response, which differ from a body's;
- `stream_error(plan, kind, after)`: the provider's own error event inside a stream that has
  already sent `after` events (the `midstream` fault).

`core.faults.answer()` sends a plan through these five methods and applies the plan's fault on
the way, so no codec knows about faults and `core` knows about no protocol.

Building files, batches and Realtime added four more. Each has a default, so a codec overrides
it only when it needs it:

- `settle(request, directive)`: called after `parse`, and only for a request that gets an
  answer, to move the codec's state before the plan is built;
- `open(request)`: the state of one conversation on a socket route, made once after the
  handshake;
- `claims(headers)`: whether a request is this codec's when its route ties with another
  codec's;
- `reset()`: forgets what the codec keeps between requests, for the reset endpoint.

Standing in for a vendor added four more, each with a default so a codec overrides it only
when its vendor differs:

- `refuses(request, kind, message)`: how a refused request is answered, for a codec whose
  routes speak more than one error format (Vertex AI serves Gemini's and Claude's);
- `not_found(message)`: the protocol's own 404, for a path or a protocol a declared provider
  does not serve;
- `model_not_found(request, model)`: the protocol's own answer to a model the provider does
  not know;
- two class flags: `credential`, a route that takes a credential and not a model, which a
  declared provider does not gate; and `hides_body`, a body that carries credentials, which
  the log keeps by size and type.

A subscription's limit added a method and two class tables, each with a default so a codec
opts in only when its provider has the wire for it:

- `limit_error(plan)`: the protocol's own status, headers and body for a subscription limit
  (`plan.error` is in `answers`). Only such a codec is asked;
- `answers`: the subscription limits this protocol has a way to say in its own format. A plan
  that carries any other is answered as `rate_limit`, before it reaches the codec;
- `usage_headers`: the provider's subscription-usage response headers, each as `(header name,
  window, value)`. One is sent only when the test set its value in `rate_limits`.

### Rules that keep it maintainable

- A codec imports `core` and `transports` and never another codec. What several protocols
  share (the OpenAI-compatible shape) lives in a shared library module; Azure and the
  compatible providers are thin layers over it.
- Protocols are registered explicitly in `protocols/registry.py`, never through import side
  effects. Entry points for third-party codecs can come later.
- Adding a protocol is adding one sub-package. It is complete only with its codec, its
  samples and its conformance tests, and it changes nothing in `core`.
- Everything is typed (mypy strict) and linted (ruff).
- Few dependencies: Starlette, uvicorn, pydantic and `websockets`, which uvicorn needs to
  serve a WebSocket. Provider SDKs are test dependencies only.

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
moves a job from one state to the next. Answered Responses are kept in memory too,
bounded in number and bytes.

## Performance

Fine for functional tests. Under load a single Python process has limited throughput, so a
load test runs several workers. The request log lives in process memory, so with several
workers it is split across them: load mode either runs one worker or turns the log off. A
measurement is below.

### A measurement (2026-12-11)

One worker, measured as follows.

- **Server**: one `stuntllm` worker, as the CLI runs it: `uvicorn` 0.56.0 on `h11` 0.16.0 with
  the standard library's event loop, on CPython 3.11.16 for arm64 (14 logical CPUs, 10 of them
  performance cores), reached over the loopback interface.
- **Request**: `POST /v1/chat/completions`, not streamed: one short user message with a
  directive in it. The answer is a fixed JSON of 453 bytes.
- **Client**: a generator of raw `asyncio` that keeps its connections open and builds the
  request bytes once. Against a bare `asyncio` responder that answers the same bytes it does
  61,000 to 73,000 requests a second, so the server is what was measured.
- **Runs**: two warm-up runs, then five measured runs per number; the median is given. Within
  one configuration the five runs stayed within 5% of the median. Every server ran with `-q`,
  except the last column.

| Connections kept open | Request log off | Request log on | Log on, and a line per request |
| --- | --- | --- | --- |
| 1 | 1,671 req/s | 1,672 req/s | 1,673 req/s |
| 4 | 2,207 req/s | 2,093 req/s | 1,999 req/s |
| 16 | 2,204 req/s | 2,123 req/s | 2,003 req/s |

What the numbers say:

- One worker answers about 1,670 requests a second one at a time, 0.6 ms each, and saturates
  near 2,200 with four or more in flight. Where the time goes inside the worker was not
  profiled, and one process did not go past that here. A load test that needs more than that
  runs several processes, on several ports.
- The request log costs 4% to 5% at saturation and nothing measurable one request at a time.
  It keeps the last 1,000 requests, so it does not grow with the run.
- A line per request costs a further 5%: one `logging` record for every request. A load run
  passes `-q`, and `--no-log` as well when it does not read the log.

Another machine gives other numbers; the ratios between the columns are what to compare
against. The generator was a scratch script and is not kept in the repository: its method is
described above in full.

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
4. The results site: a run format, the pytest reporter that writes it, and the static site
   that shows the runs, published to GitHub Pages.

5. Standing in for a vendor: providers by path prefix, the models each knows and what each
   accepts, usage counted from requests that carry no directive, a vendor preset, and Vertex
   AI's token endpoint and Claude. Built; see above.

6. A local stand-in for every provider, and a check of a provider's protocol: first use, a
   generated coverage table, more targets, `stuntllm check`, and fidelity from the vendors'
   machine-readable specs and from samples kept outside the repository. Built; see above.

7. Subscription limits: a plan's usage limit answered the way the agents read it, nothing
   counted. Built; see above.

All seven are built. The decisions taken while building each are recorded above.

## Starting point

A standard-library fake upstream used in a gateway's regression tests already implements
Anthropic Messages, OpenAI Chat Completions, Responses and Embeddings with the three control
channels above. Phase 1 starts by moving that behaviour into this structure.

What moved: the directive's keys and their meanings, the default response, the usage handling
of every wire format including `cache: "auto"` and `iterations`, the faults and their scoping
with `fail_on` and `fail_times`, and the request log with its reset. What did not: the
starting point's request validation (tool pairing and thinking signatures) and its emulation
of a request rewrite, which a mock of a provider has no part in.
