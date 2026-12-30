# Fidelity

## Recorded samples, kept outside the repository

The package ships documentation-written samples only, and a test refuses any file under `src/`
marked `"pinned": true`. Whoever records answers from a real provider keeps them in a
directory of their own and names it with `STUNTLLM_SAMPLES=DIR`, or with `--samples DIR` where
a command takes it. A file there has the samples' own format:

```json
{
  "protocol": "openai_chat",
  "source": {
    "kind": "recording",
    "pinned": true,
    "recorded": {
      "date": "2026-12-23",
      "model": "the model's id",
      "sdk": "openai 3.66.0",
      "probe_set": "1",
      "sanitizer": "1"
    }
  },
  "samples": [{"name": "completion", "directive": {}, "request": {}, "response": {}}]
}
```

A sample there is used in place of the shipped one of the same protocol and name, by the shape
tests and by the coverage table, which shows how many there are and nothing of them. Every
JSON file under the directory is read; one that does not say what recorded it is an error.

## The vendor's spec, on the wire

A mock that answers any body cannot catch the failure a gateway exists to prevent: a
request translated into a body the real vendor would refuse. So Chat Completions, Responses, Embeddings,
Anthropic Messages, Bedrock Converse and InvokeModel (Claude) and `generateContent`, with their
Azure and Vertex AI forms, carry the vendor's request schema — `stuntllm.specs`, one module per API, read
from the provider's published reference and, where a wire question remained, from
`botocore`'s own service models — and the server checks every request against it before
the codec parses. A body the vendor would refuse, the mock refuses too, in the vendor's
own words:

- OpenAI Chat Completions: `Unrecognized request argument supplied: x`, `Missing required
  parameter: 'x'`.
- OpenAI Responses: `Unknown parameter: 'input[0].x'.`, `Missing required parameter:
  'tools[0].name'.` The names at the top of the body are all OpenAI's; below them only
  messages, function tools and a named JSON schema are held to their shape.
- OpenAI Embeddings: `Unrecognized request argument supplied: x`. No `metadata`, so a
  directive for an embeddings request goes in the input or the URL.
- InvokeModel, for Claude: the Messages body with `anthropic_version` required, and no `model`
  or `stream`, which the path carries.
- Anthropic: `thinking.adaptive.block_binding: Extra inputs are not permitted`, `max_tokens:
  Field required` — pydantic v2's own wordings, at the dotted place pydantic names
  (`messages.1.content.0.text`). `count_tokens` takes a Message request without an
  answer's shape: no `max_tokens`, no sampling.
- Bedrock Converse: `The field 'top_k' is not a member of inferenceConfig. Valid fields:
  maxTokens, temperature, topP, stopSequences.` — the message that matters, because the
  model-generic `inferenceConfig` takes exactly four parameters and `top_k` is not one of
  them (it belongs in `additionalModelRequestFields`).
- Gemini and Vertex AI `generateContent`: `Invalid JSON payload received. Unknown name "x":
  Cannot find field`. Either spelling of a known field is taken and a `null` is unset. The two
  APIs take different fields, so each has its own tree; `contents` has to be a list. What a
  tool or a media setting is configured with takes any value.

This is what turns the compatibility suite green for the right reason: a gateway pass-through
that invents, mis-spells or misplaces a field now fails loudly at the mock, where before it
was pinned as if it were fine. The LiteLLM matrix caught its own first ones this way — a
documented design of LiteLLM's is to send parameters it does not recognize into the body
verbatim, which api.openai.com refuses; the pin now holds the refusal, the gateway's cue to
filter (`drop_params`, `extra_body.allowed_openai_params`). And the sweep found the schema's
own gaps: four real OpenAI request fields (`modalities`, `prediction`, `web_search_options`,
`prompt_cache_key`) and Anthropic's `service_tier` and `output_config` (the per-message
effort object) passed through by LiteLLM were missing from these schemas, and a mock that
answers any body had been refusing requests the real vendors take. `tools/spec_sweep.py` is
that sweep: every legal field of every schema, one at a time, through a LiteLLM version,
each classified — mapped, mis-mapped, silently dropped, passed through, or refused before
sending.

The schemas are written by hand, and a nightly job keeps them honest against the vendors'
machine-readable specs. `tools/spec_drift.py` reports a request field one side has and the
other does not, a sample answer the vendor's response schema refuses, and a stream event on
one side only. A difference that is understood is listed with its reason in
`tools/inventory/known.toml`; any other fails the nightly run and is shown on the results
site. It runs for no pull request.

| Vendor | Compared with | Compared |
| --- | --- | --- |
| OpenAI | its OpenAPI file | Chat Completions, Responses and Embeddings requests, samples, the streams of Responses, images and audio |
| Azure OpenAI | Azure's OpenAPI file of the v1 API | the same three requests and the samples; the file gives a stream no schema |
| Amazon Bedrock | the newest `botocore`'s service models | Converse and ConverseStream requests, samples, the ConverseStream events. InvokeModel's body is a blob to them |
| Gemini API, Vertex AI | Google's protos, for Vertex AI `v1` and `v1beta1` together | `generateContent` requests and samples. The protos lag the Gemini API's reference |
| Anthropic | the `anthropic` SDK's types | Messages and `count_tokens` requests, samples, stream events |

The diff with Anthropic sees less than the others: types say nothing of what is required or
of a value's range, they follow the API at the SDK's pace, and beta fields are not in them.

For every vendor, a request is compared by the names of its fields and nothing else. Not
compared:

- the values an enum takes, such as a harm category or a `role`;
- the `type` variants of a union, such as the tool types and content block types of Messages:
  the variants' fields are pooled, so a missing variant is reported only if it has a field no
  other has;
- a value's type or range, and whether a field is required.

So a schema can refuse a request the vendor takes and the job stays green. Only a
`generateContent` sample answer is also held to the enum values of Google's protos.

Vertex AI's `generateContent` schema takes five things that `google-genai` 3.9.0 refuses to
send there, saying they are "only supported in Gemini Developer API mode": `store`,
`cacheControl`, `generationConfig.enableEnhancedCivicAnswers`, the `fileSearch` tool and a
part's `partMetadata`. What the Vertex AI API itself does with them is not verified, so a
gateway that sends one there is not caught.
To run it:

```sh
uv run --with pyyaml --with jsonschema python tools/spec_drift.py
```

The schemas are honest about their limits: `anything()` marks a member named but not yet
constrained, the Azure chat body may omit `model` (the deployment names it in the path),
Bedrock's `count-tokens` body is not yet checked, and OpenAI-compatible third parties
(`/deepseek/...`) are deliberately looser than OpenAI proper.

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
- A [forced shape](vendors.md#a-forced-shape-with-no-directive) the stand-in answers: the
  value is the mock's minimal instance, not what a model would write. INFERRED: that a tool
  call which does not fit the request's limit is left out (Anthropic documents that for
  strict tools, and an incomplete block otherwise), and that a named Chat Completions function
  ends with `stop`, as OpenAI's earlier function calling guide said and its current reference
  does not.
- How Anthropic's prompt cache compares a `tool_result` whose `content` is a string with one whose
  `content` is a list of the same single text block. The mock keeps them apart: an
  Anthropic-compatible backend was seen to miss its cache on the change. Anthropic's documentation
  calls the two shapes equivalent for a message's `content` and says nothing of a `tool_result`'s.
- Bedrock InvokeModel's stream: one Messages event per `chunk`, its JSON in `bytes`.
- Bedrock's in-stream exceptions, which the event stream names by their member
  (`serviceUnavailableException`), and the header `x-amzn-bedrock-content-type` of a stream.
  The SDKs' parsers settled these two shapes.
- What a content filter looks like on each protocol.
- Stored Responses: the text of the 404 for a Response that is not there, its `type` and its
  null `code`; the text of the 400 for a `previous_response_id` that is not kept, with its
  status and `param`; and that a Response whose stream the client left is kept, whole, and
  can be retrieved while that stream is still running. OpenAI's OpenAPI file
  gives the 404 and no text; the official Python SDK names the code
  `previous_response_not_found`; the wordings are as users published them
  (https://github.com/BerriAI/litellm/issues/34422,
  https://github.com/Soju06/codex-lb/issues/395,
  https://github.com/Brontir/NInferno/issues/513). The delete answer's body is the OpenAPI
  file's. `store` on the Response object is in that file's examples and not in the SDK's type.
- The embedding vectors: fixed, reproducible values that are not a model's.
- Context editing: an empty `applied_edits` where no edit changed anything, the token counts
  of what was cleared, and every refusal of `context_management`.

Optional fields a real response may carry (`service_tier`, `system_fingerprint` beyond the
mock's own, logprobs, annotations) are left out.

### Gemini, Vertex AI, Azure, images, audio and rerank

The same holds for these protocols. No sample is recorded from a real provider.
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
- **System One**: the whole wire shape, which was read from Switchyard's client and not from
  a recorded OpenRouter answer; the error texts; whether `/api/alpha/decisions` rejects a
  missing credential.
- **Bedrock embeddings and image models**: their bodies. `boto3` takes `InvokeModel`'s body
  as bytes, so no SDK model describes them.
- **The rate-limit headers** of every protocol, and the limits on images.

The pictures and the sounds are small valid files, the same every time, and not anything a
model drew or a voice said.

### Files, batches, video and Realtime

None of these is recorded from a real provider either. Each sample file says what it was
written from. To check first against a recorded response:

- OpenAI Files and Batch, Anthropic Files and Message Batches: the ids and times of a file and
  of a batch, the request counts and the error texts are placeholders or the documentation's
  remembered examples.
- OpenAI Videos: the status right after a create, the progress a status request reports, the
  error codes of a failed video, the default order of the list, and what a download of a video
  that is not completed is answered. The SDK (3.66.0) marks `create`, `list`, `delete` and
  `download_content` deprecated, with the notice that the API is scheduled to shut down on
  September 24, 2026.
- Gemini and Vertex AI video: the operation's id and times, the `@type` of the metadata and of
  the response, the error of a failed operation and the text of a refused request. The Gemini
  API form was never sent by the SDK, which refuses the call outside Vertex AI mode: its shape
  is what the SDK's reader of an operation takes, and the `uri` it gives a video names a
  download route of the mock's own (`/v1beta/files/{file}:download`), not one read from the
  provider. Vertex AI's form is served on two paths, with a project and a location and with
  neither, which is what the SDK sends for a client with an API key alone; both are driven by
  the SDK. Under `v1` and `v1beta` the mock serves none of the video methods.
- Bedrock model invocation jobs: the control plane only. There is no S3, so no input is read
  and no output is written, and a job stands for one record. The status a job reports right
  after its creation and the other `status` values, the record counts, the default order of
  the list, every message text, the `page-<offset>` pagination tokens and the default page of
  100 are placeholders. The account in a job's ARN is `000000000000` and the region is the one
  the request's SigV4 credential names. `tags` are not kept, `sortBy` is ignored, and the
  constraints on a job's members are not validated.
- Bedrock asynchronous invocation: the status an invocation reports right after it starts, the
  failure messages, the default order of the list, and what an unknown ARN is answered (a
  `ValidationException`, the mock's choice, as the service model lists no not-found error).
  There is no S3, so there is no output to fetch and no usage is reported.
- The sample media: the video, the thumbnail and the spritesheet are small fixed files made
  for the mock, not made by a model.
- Realtime: every shape is the openai SDK's model of it (3.66.0). In particular: the three item
  events that follow an item a client creates, and which client events are served at all; the
  `type`, `code` and text of an error event, whose `event_id` is null; the id prefixes
  (`sess_`, `conv_`, `item_`, `resp_`, `call_`, `evt_`); which settings a session shows and
  their values, the default voice `alloy`, and one modality at a time, `audio` by default;
  how `session.update` replaces a setting as a whole; a created response's `status_details`
  and `usage` being null; what a filtered response looks like; the usage rule below; the
  audio, which is noise that stands for speech; and how many deltas a text or a function
  call's arguments arrive in. The SDK marks `gpt-realtime` deprecated, with a shutdown date of
  2027-01-20.

The Realtime usage rule is the mock's own: the input is counted as text tokens, with
`cache_read` as `cached_tokens`; the output counts as audio tokens only when the answer said
something in audio, so a response of function calls alone in an audio session, and a filtered
response, count their output as text tokens.

### Cut answers

The words for an answer the output limit cut are the vendors' SDK types: `finish_reason`
`length` and `incomplete_details.reason` `max_output_tokens` (`openai`), Realtime's
`status_details.reason` (`openai`), `stop_reason` `max_tokens` (`anthropic`), Converse's
`stopReason` `max_tokens` (botocore's service model) and `finishReason` `MAX_TOKENS`
(`google-genai`); the tests read each back through that SDK. Inferred: the output items of a
cut Responses or Realtime response stay `completed`, as what status a real one gives them is
not published. A real model can stop in the middle of a tool call's arguments; the mock's
calls are whole unless a test writes their `arguments` short.

### Scripted tool calls

That arguments are text on the wire, and need not be JSON, is in the SDKs' types: `arguments`
(`openai`, whose Chat Completions docstring says the model does not always generate valid
JSON), `InputJSONDelta.partial_json` (`anthropic`) and `ToolUseBlockDelta.input` (botocore's
service model). `ToolUseBlock.input` (`anthropic`), Converse's `toolUse.input` and
`FunctionCall.args` (`google-genai`) are objects. Inferred: that a real provider ever repeats a
call's id, or sends `functionCall.id` alone among the parts of an answer; the mock does both only
when a test asks. An explicit `id` is not held to Converse's pattern for `toolUseId`.

### Subscription limits

Verified on the lockfile's agents (Claude Code 2.1.357, Codex 0.180.0), by the targets and by
local probes: Claude Code picks its usage-limit message by the
`anthropic-ratelimit-unified-representative-claim` header alone (`five_hour` the 5-hour
message, `seven_day` the weekly one); Codex by the body's `error.type` and `plan_type`, with
`resets_at` a number of seconds since the epoch. The `usage_limit_reached` body, the
`plan_type` strings and the `x-codex-*` headers were written from Codex's source, not from a
recorded response
([api_bridge.rs](https://github.com/openai/codex/blob/main/codex-rs/codex-api/src/api_bridge.rs),
[rate_limits.rs](https://github.com/openai/codex/blob/main/codex-rs/codex-api/src/rate_limits.rs)).

Not verified against a real backend: the exact text of Anthropic's usage-limit 429 body; the
top-level `anthropic-ratelimit-unified-status` a real 429 carries; which window
`x-codex-primary-*` and `-secondary-*` stand for (the mock reads primary as the five-hour and
secondary as the seven-day); the `*-reset` (epoch seconds) and `*-utilization` (a share of 1)
formats, known from community captures only; and the backends' own message texts, of which the
mock's are placeholders.
