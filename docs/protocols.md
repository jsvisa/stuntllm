# Protocols and routes

What each protocol serves, what differs between them, jobs and the Realtime API.

| Protocol | Routes (POST) | Streams as |
| --- | --- | --- |
| Anthropic Messages | `/v1/messages`, `/v1/messages/count_tokens` | named server-sent events |
| OpenAI Chat Completions | `/v1/chat/completions`, `/chat/completions` | `data:` lines, ended by `[DONE]` |
| OpenAI Responses | `/v1/responses`, `/responses`; `GET` and `DELETE` of `/v1/responses/{response_id}`, `/responses/{response_id}` | named events with sequence numbers |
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
| System One, decision models such as Jev | `/api/alpha/decisions` (OpenRouter's), `/v1/systemone` | never |
| Amazon Bedrock embeddings and image models | Titan and Cohere embeddings, Titan Image Generator and Nova Canvas, on `/model/{modelId}/invoke`, told apart by the model's id | never |
| Amazon Bedrock InvokeModel | `/model/{modelId}/invoke`, `/invoke-with-response-stream` | AWS event stream of `chunk`s |
| OpenAI Files | `POST /v1/files` (multipart), `GET /v1/files`, `GET /v1/files/{file_id}`, `GET /v1/files/{file_id}/content`, `DELETE /v1/files/{file_id}`; the same under `/files` | never |
| OpenAI Models | `GET /v1/models`, `GET /v1/models/{model_id}` | never |
| OpenAI Batch | `POST /v1/batches`, `GET /v1/batches`, `GET /v1/batches/{batch_id}`, `POST /v1/batches/{batch_id}/cancel`; the same under `/batches` | never |
| OpenAI Videos | `POST /v1/videos` (multipart), `GET /v1/videos`, `GET /v1/videos/{video_id}`, `DELETE /v1/videos/{video_id}`, `GET /v1/videos/{video_id}/content`; the same under `/videos` | a fixed MP4 on download |
| OpenAI Realtime | `GET /v1/realtime` (WebSocket) | JSON events over the socket |
| Google's OAuth token endpoint | `/token`, under any prefix | never |
| Anthropic Files | `POST /v1/files` (multipart), `GET /v1/files`, `GET /v1/files/{file_id}`, `GET /v1/files/{file_id}/content`, `DELETE /v1/files/{file_id}` | never |
| Anthropic Models | `GET /v1/models`, `GET /v1/models/{model_id}` | never |
| Anthropic Message Batches | `POST /v1/messages/batches`, `GET /v1/messages/batches`, `GET /v1/messages/batches/{batch_id}`, `GET /v1/messages/batches/{batch_id}/results`, `POST /v1/messages/batches/{batch_id}/cancel`, `DELETE /v1/messages/batches/{batch_id}` | `application/x-ndjson` from `results` |
| Amazon Bedrock model invocation jobs | `POST /model-invocation-job`, `GET /model-invocation-jobs`, `GET /model-invocation-job/{jobArn}`, `POST /model-invocation-job/{jobArn}/stop` | never |
| Amazon Bedrock asynchronous invocation | `POST /async-invoke`, `GET /async-invoke`, `GET /async-invoke/{invocationArn}` | never |
| Gemini and Vertex AI video | `POST /v1beta/models/{model}:predictLongRunning`, `GET /v1beta/models/{model}/operations/{operation}`, `GET /v1beta/files/{file}:download`; Vertex AI: `POST /v1beta1/projects/{project}/locations/{location}/publishers/google/models/{model}:predictLongRunning`, the same ending in `:fetchPredictOperation`, `GET /v1beta1/{resource}/operations/{operation}`, and both methods again on `/v1beta1/publishers/google/models/{model}` for a client that names no project | a fixed MP4 on download |

`/v1/files` is OpenAI's path and Anthropic's: a request that carries an `anthropic-*` header,
as their SDK always sends one, is Anthropic's, and every other is OpenAI's. `GET /v1/models`
is shared the same way, and answers in the header's provider's shape. The model invocation
jobs are on the `bedrock` service and the asynchronous invocation on `bedrock-runtime`; each
answers at the path of its endpoint, which is the path its SDK sends.

A body marker may sit in the last user turn of each: the last user message for Anthropic and
Converse, the last user or `tool` message for Chat Completions, the last user message or
function call output for Responses, the last input string for Embeddings. Each protocol also
looks in its own metadata field (`metadata`, or `requestMetadata` for Converse), except OpenAI
Embeddings, whose request has none.

Chat Completions sends its usage chunk only when the request asks for it with
`stream_options.include_usage`. The other protocols always report their usage.

## Stored Responses

OpenAI Responses keeps each answer, streamed or not, so that it can be read back and deleted:

```python
first = client.responses.create(model="gpt-test", input="hello")
assert client.responses.retrieve(first.id) == first
client.responses.create(model="gpt-test", input="again", previous_response_id=first.id)
client.responses.delete(first.id)
```

- `store: false` keeps nothing; a missing `store` is true. An error is not kept, nor is an
  answer that a `cut`, `truncate` or `midstream` fault broke. One cut at its output limit is
  kept as sent, `incomplete`.
- An answer is kept from the moment its first byte goes out, whole. A client that leaves
  during a [`ttft_ms` or `slow`](directive.md#pace) wait leaves nothing kept; one that leaves a
  paced stream half way leaves the whole Response, which can also be retrieved while the
  stream is still running. INFERRED: what the vendor keeps then is not published.
- A retrieval or deletion waits `ttft_ms` as any answer does, `[defaults]` included; `stop`
  changes nothing in it.
- A Response says `previous_response_id`, `store` and `background`. `background` is always
  false: the mock answers at once, whatever the request asked.
- A Response is its label's, and with
  [`partition_by_credential`](configuration.md#partitioning-by-credential) its credential's.
  Over all of them, the last 1000 are kept in memory, in at most 64 MiB of bodies, the
  oldest dropped first; an answer larger than that by itself is not kept.
  `POST /stuntllm/reset` forgets them.
- An id is a segment that starts with `resp_`; any other after `/responses/` is not this
  route's, so a [label](directive.md) may end in `responses`.
- A retrieval or deletion of a Response that is not there is a 404. Both take a directive in
  the URL or a header, as any request does, and are metered in nothing.
- With [providers declared](vendors.md#standing-in-for-a-vendor), a `previous_response_id`
  that is not kept is a 400, `previous_response_not_found`. Without them it is answered.
- With providers declared, a request with no directive that forces a function call or a JSON
  format is answered [in that shape](vendors.md#a-forced-shape-with-no-directive), and so is
  the Response kept of it.
- A follow-up's earlier turns are **not counted**: its usage and its `cache: "auto"` count
  are those of what the request itself carries.
- Not served: streaming a retrieval, `background` execution, `/cancel`, `/input_items` and
  conversations. The Responses answers of a batch are not kept, and say `store: false`.
  Azure OpenAI's paths keep nothing: its answers say `store` as asked, and
  there is no retrieval or deletion under them.

# Gemini, Vertex AI, Azure, images, audio and rerank

A directive means the same on all of them as on the protocols above; each subsection says
where its protocol differs from the others.

## Gemini API and Vertex AI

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

## Azure OpenAI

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

## OpenAI-compatible providers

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

## Images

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

## Audio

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

## Rerank

- **Cohere's shape** (`/v1/rerank`, `/v2/rerank`): the documents are ranked in the order they
  were given, the best first, as many as `top_n` asks for. `meta.billed_units.search_units`
  is `search_units`, else one per 100 documents. The v2 `meta.tokens` report the directive's
  token counts.
- **Amazon Bedrock Rerank** (`/rerank`, the route of the Agents for Bedrock Runtime): the same
  ranking in the service's shape, each result with its `index` and `relevanceScore`. The
  answer reports no usage; `search_units` is kept in the request log.

## Decision models: System One and Jev

A decision model judges a shared `state` against independent `questions`, keyed by id, and
answers each in its own type. `/api/alpha/decisions` is OpenRouter's path for it, and
`/v1/systemone` the one Switchyard's own docs name; both answer the same. A request names a
`model` (`typesafe/jev-1.13`), a `state` and at least one question: `type` `noul` (a Boolean),
`choice` (`criteria` maps each option id to its description) or `score` (`criteria` lists the
levels). It is refused with a 400 where the service would.

The answer carries `id`, `model`, `answers` (the same ids) and `usage` (`input` and `output`
tokens). A choice answers its selected option, a probability for every option and a
`confidence`; a Boolean its `noul`, the probability of true; a score its position on the rubric.

What the answer says is the directive's `decision` key. Keys that apply to every question:

| Key | Default | Meaning |
| --- | --- | --- |
| `probabilities` | uniform | The probability of each option of a choice, by id. An option left out shares what is left of 1; a full distribution has to sum to 1. |
| `choice` | the likeliest option | The option a choice selects. Alone it takes `0.9` and leaves the rest to the other options; with `probabilities` it may differ from the likeliest. |
| `noul` | `0.5` | A Boolean question's probability of true. |
| `score` | the middle of the rubric | A score question's position, from 0 to the last level. |
| `confidence` | the selected option's probability, for a choice | The provider's confidence. |
| `questions` | – | The same keys for one question, by id, over the shared ones; a score's own `probabilities` are keyed by level index (`"0"`, `"1"`). |

A shared key applies to the questions it fits and is ignored by the others. A key that cannot
be answered is a 400 that names it (an option the question lacks, a distribution that does not
sum to 1, a score past the rubric), so a misspelt option does not pass for a default.

To force a router's candidate, put the marker in the task the judge sees, where it reaches the
`state`: `[[stuntllm:{"decision": {"probabilities": {"advantage": 0.9}}}]]` is above any cutoff
below 0.9, and `{"advantage": 0.05}` is below any above it. With no directive every choice is
`0.5` and selects its first option. Faults work as everywhere: the errors are OpenRouter's
`{"error": {"code": 401, "message": "No auth credentials found"}}`, with `retry-after` on a
429; `fault=slow` or `hang` with `delay_ms` exercises the client's timeout.

## Rate-limit headers and the order of blocks

`rate_limits` says what a provider's rate-limit response headers carry (see the [table of
keys](directive.md#keys)). Each protocol fills in the values of its own header names: Anthropic's
`anthropic-ratelimit-*`, OpenAI's and Azure's `x-ratelimit-*`, and the limit on images of the
Images API. Bedrock, Cohere's rerank, DeepSeek and the two Google APIs report no limits in
headers, so nothing is set for them.

A subscription's usage is reported the same way, and only when the directive set a window's
value: Anthropic Messages sends `anthropic-ratelimit-unified-5h-utilization`,
`…-5h-reset`, `…-7d-utilization` and `…-7d-reset`; OpenAI Responses sends Codex's
`x-codex-primary-*` for the five-hour window and `x-codex-secondary-*` for the seven-day one,
where a window's `utilization` becomes `used-percent` (a share of 100) and `window-minutes`
(300 or 10080), and its `reset` becomes `reset-at` unchanged. No status header is ever added
to a 200; the statuses belong to the `usage_limit` answer.

`blocks` lists the reply's blocks in the order the test chooses. Without it the shorthand keys
stand for thinking, then text, then the tool calls.

## Where a marker sits on these protocols

| Protocol | Where a body marker may sit, in order |
| --- | --- |
| Gemini API, Vertex AI | The last turn on the user's side: its role is `user`, names a tool (`function`, `tool`), or is missing. Else the request's `labels`. |
| Azure OpenAI, OpenAI-compatible providers | Where Chat Completions has it: the last user or `tool` message, else `metadata`. |
| OpenAI Images | The `prompt` of a generation, or of an edit's form. |
| OpenAI Audio | The `input` of a speech request; any field of a transcription's or a translation's form, `prompt` being the natural one. |
| Rerank | The query, else the last of the documents. |
| Amazon Bedrock Rerank | The first query's `textQuery.text`, else the last of the sources. |
| System One | Any string of the `state`, else of the `questions`. |
| Bedrock's Titan and Cohere embeddings | Titan: the `inputText`, else `metadata`. Cohere: the last of the `texts`, else `metadata`. |
| Bedrock's image models | The `textToImageParams.text` of a text-to-image task, else any other text of the body, the prompt of any other task included. |

# Jobs: batches, files, video and asynchronous calls

A batch, a video to generate, an asynchronous invocation: the provider takes the work and
answers later. The mock keeps each one in memory as a job that reports the provider's own
states. A test moves it along with the `job`, `polls` and `pending_ms` keys, on the request
that creates it or on any request that asks for it afterwards. With no directive a job
completes on the first request that asks for it.

- `job: "complete"`, `"fail"` or `"expire"` is where the job is heading. With no `polls` and
  no `pending_ms`, it gets there on the first request that asks for it.
- `job: "pending"` with neither `polls` nor `pending_ms` holds the job: every request that
  asks for it finds it in progress, however many there are and whether they carry the same
  directive again, until a later directive gives it another course or it is cancelled. An
  OpenAI batch created this way is `validating` and then `in_progress` on every status
  request, until one carries `job: "complete"`, `"fail"` or `"expire"`.
- `polls` is how many status requests find it still in progress; `pending_ms` is how long at
  least. A job waits for both and then ends where it is heading; one that `pending` alone
  holds is heading nowhere, so it waits for them and stays in progress.
- A cancel or stop request is answered with the job on its way to cancelled; the next request
  that asks for it finds it cancelled.
- `job_error` is what a failed job says. Without it each codec has its own text.
- Asking again with the same `job`, `polls` and `pending_ms` does not restart the job, so a
  client that polls with a directive in its URL or header sees it end after the polls asked for.

Where the directive is read, since no body marker fits the same place twice:

| Protocol | Where the directive sits |
| --- | --- |
| OpenAI Batch | The request's `metadata` on the request that creates the batch, or the URL or a header on any request that names it. Each line of the batch carries the directive for its own answer in its body. |
| Anthropic Message Batches | The URL or a header: the body is the requests themselves, and each carries the directive for its own answer in its last user turn. |
| OpenAI Videos | The prompt of the multipart request that creates the video, or the URL or a header on any request that names a video. |
| Gemini and Vertex AI video | The prompt of `instances[0]` on the request that starts the operation, or the URL or a header on any request that names it. |
| Bedrock model invocation jobs | The URL or a header only: a job's definition has nowhere a marker would fit. |
| Bedrock asynchronous invocation | Anywhere in `modelInput` of the request that starts it, or the URL or a header on that request or on a lookup. |

Once a batch has ended, each of its requests is answered the way the API it names would answer
it, and the results are the provider's: OpenAI writes an output file and an error file, which
`GET /v1/files/{file_id}/content` serves, and OpenAI's completed batch shows a `usage` that is
the sum of what its lines' answers counted; Anthropic streams `results` as JSONL. A line whose
directive names a timing or a connection fault (`slow`, `cut`, `truncate`, `hang`, `reset`) gets its answer
anyway, with the rest of its directive: a batch has no connection to break. `content_filter` is
a success too, with the stop reason the API gives it.

A line that failed is written as its API writes it. An Anthropic result of type `errored` holds a
whole error response, so the error's type is `result.error.error.type`:

```text
{"custom_id":"a","result":{"type":"errored","error":{"type":"error","error":{"type":"rate_limit_error","message":"..."}}}}
```

Files are kept in memory and read back byte for byte until they expire or are deleted. OpenAI
Files takes the `expires_after` policy of the upload, and keeps a file uploaded with
`purpose=batch` for 30 days unless the upload says otherwise; Anthropic Files takes
`expires_in_seconds`. `POST /stuntllm/reset` forgets every job and every file as well as every
request.

## A cut answer

`stop: "max_tokens"` makes an answer say the output limit cut it, in each protocol's own word:
see [Why an answer ended](directive.md#why-an-answer-ended). A batch line's answer says it
the same way.

## A call that misbehaves, and the words of an error

A tool call's [`arguments` and `id`](directive.md#a-model-that-misbehaves) reach a batch line's
answer and a Realtime response too. A message batch's result holds a call's input as an object,
so a string that is none errors the line. [`error_message`](directive.md#the-words-of-an-error)
is the text of a batch line's error and of Realtime's `error` event.

## Usage in seconds

A video is metered in seconds, not tokens. OpenAI Videos takes the `seconds` the create
request names (4, 8 or 12); Gemini and Vertex AI take `parameters.durationSeconds`. The first
request whose answer finds the video completed is logged with that many seconds, and no
request after it. A directive that sets `seconds` says how many instead. A request that names
no duration is not metered: the mock does not guess one. In the request log such an entry has
a `seconds` field and token counts of 0.

# Realtime over WebSocket

`GET /v1/realtime?model=...` is a WebSocket. Each event is one JSON text message, named by its
`type`. Over plain HTTP the route answers 426. The openai SDK reaches it with
`client.realtime.connect(model=...)`; its `connect()` returns as soon as the socket is open,
and the mock's handshake follows as two events, `session.created` and `conversation.created`.

```python
with gpt.realtime.connect(model="gpt-realtime") as socket:
    socket.recv()  # session.created
    socket.recv()  # conversation.created
    socket.session.update(session={"output_modalities": ["text"]})
    socket.recv()  # session.updated
    socket.response.create(
        response={"instructions": '[[stuntllm:{"text": "Hello!", "input": 7, "output": 3}]]'}
    )
    while (event := socket.recv()).type != "response.done":
        pass
    assert event.response.usage.input_tokens == 7
```

What the mock serves:

- `session.update` replaces each setting it names, as a whole, and answers `session.updated`.
- `conversation.item.create` keeps the item and answers `conversation.item.created`,
  `conversation.item.added` and `conversation.item.done`.
- `response.create` answers a run of events that ends with `response.done`, which carries the
  response's `usage`: `input` and `cache_read` on the input side, `output` on the output side.
  A response speaks one modality, `audio` by default: audio as a transcript delta with a
  piece of audio beside it, text as `response.output_text.delta`. A `response.create` may
  name its own `output_modalities` for that response alone. Function calls follow the message
  as their own items, their arguments in deltas.
- Any other client event is answered with one `error` event, and the conversation goes on.

Where the directive sits on a socket, where the URL and the headers are sent once:

- A marker in the text of an item is kept for the next `response.create`.
- A marker in a `response.create`'s own `instructions` or `metadata` wins over the kept one.
- A marker in a setting of `session.update` directs every later response, until that setting
  changes. It does not direct the `session.update` itself, and an item's marker does not
  direct the item's own answer.
- The URL query (`?stuntllm=...`) and the `x-stuntllm` header of the handshake direct every
  event of the conversation. A body marker beats both.

The faults read as the Realtime API reads them:

| `fault` | What the client gets |
| --- | --- |
| An error (`429`, `server_error`, ...) | One `error` event: `type` `invalid_request_error` for the 4xx kinds and `server_error` for the rest, with the provider's own text, or `error_message`. The conversation goes on. |
| `content_filter` | A `response.done` whose status is `incomplete`, with no output. |
| `cut` | The socket is closed in the middle of the answer: no `response.done`. |
| `truncate` | The events up to the cut and no `response.done`. The socket stays. |
| `hang` | Nothing, then the socket is closed after `delay_ms`. |
| `reset` | The socket is closed before anything is answered. |
| `midstream` | The events up to the cut, then an `error` event with `type` `server_error`. The socket stays. |

[`ttft_ms` and `chunk_ms`](directive.md#pace) are for HTTP answers; a conversation ignores them.

In the request log the handshake is one entry, method `GET` with status `101`, and each event
the client sends is an entry of its own, with method `WS` and the event as its body. Only a
`response.create` has usage. A binary frame is logged as any binary body is, by its size and
its type, never as its bytes.
