# The directive

## Where a directive travels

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

Outside the request there is one more place: the `[defaults]` table of a
[configuration file](configuration.md#a-configuration-file). It holds keys that every request gets wherever
its own directive lacks them, on any of the three channels.

## Keys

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
| `stop` | – | `"max_tokens"`, the only value: the answer says the request's output limit cut it, see [Why an answer ended](#why-an-answer-ended). |
| `iterations` | `[]` | Anthropic's inner inferences of a multi-inference answer; the reply's own usage is then the sum of the `message` ones. |
| `fault` | – | An error or a fault, see below. |
| `retry_after` | `1` | The seconds a 429 sends in `retry-after`. |
| `delay_ms` | `1000` for `slow`, `30000` for `hang` | How long a fault waits. |
| `ttft_ms` | `0` | The wait before the first byte of an answer, in milliseconds, streamed or not. Not a fault, see [Pace](#pace). |
| `chunk_ms` | `0` | The wait between two events of a stream, in milliseconds. Not a fault, see [Pace](#pace). |
| `fail_on` | every label | The labels a fault applies to. |
| `fail_times` | every request | How many requests the fault applies to; a retry can then succeed. |
| `window` | `"five_hour"` | Which window of a subscription's usage a `usage_limit` used up: `"five_hour"` or `"seven_day"`. Read only with a subscription limit's fault; ignored elsewhere. |
| `plan` | `"pro"` for `usage_limit`, `"free"` for `usage_not_included` | The subscription the agent signed in with, as ChatGPT names it (`free`, `go`, `plus`, `pro`, `prolite`, `promax`, `team`, `business`, `enterprise`, `edu`). Read only with a subscription limit's fault; ignored elsewhere. |
| `blocks` | `[]` | The reply's blocks in the order the test lists them, instead of `text`, `thinking` and `tool_calls`: `[{"type": "text", "text": "Let me look."}, {"type": "tool_call", "name": "get_weather", "input": {"city": "Paris"}}, {"type": "image"}]`. A kind follows the rule of the key it replaces; `image` is sent only where the answer can carry a picture (Gemini, Vertex AI). |
| `images` | `0` | Images billed without counting tokens. An image answer carries as many as the request asks for, else as many as this sets, else one. |
| `image_tokens` | `0` | The part of `input` that was a picture, where the provider reports it apart. It cannot exceed `input`. |
| `seconds` | `0` | Seconds billed without counting tokens. A transcription's `duration` and usage say them: `0` means the length the mock reads from the uploaded sound (a WAV header, or raw PCM); any other file reads as `0`. A video is logged with them and no tokens: `0` means the duration the video was asked for. See [Usage in seconds](protocols.md#usage-in-seconds). |
| `characters` | `0` | Characters billed: the `billableCharacterCount` of Vertex AI's `predict`. `0` means the mock counts the characters it was given. |
| `search_units` | `0` | The search units a rerank is billed in. `0` means one per 100 documents. |
| `decision` | – | What a decision model answers, see [Decision models](protocols.md#decision-models-system-one-and-jev): `{"probabilities": {"advantage": 0.8}}`, `{"choice": "no_advantage"}`, `{"noul": 0.2}`, `{"questions": {"route": {…}}}`. |
| `rate_limits` | – | What the provider's rate-limit response headers say, by what they limit rather than by their names: `{"requests": {"remaining": "3", "reset": "7s"}, "tokens": {"limit": 100}}`. A subscription's usage is one of the windows: `{"five_hour": {"utilization": 0.4, "reset": 1735689600}}`, `utilization` the share used (0 to 1) and `reset` the second it resets at; `seven_day` the same. Each protocol fills in its own header names. |
| `tag` | `""` | Any label the request log keeps with the request. |
| `job` | – | On a request that names a job (a batch, a video, an asynchronous invocation): `complete`, `fail`, `expire` or `pending`. See [Jobs](protocols.md#jobs-batches-files-video-and-asynchronous-calls). |
| `polls`, `pending_ms` | `0`, `0`; `1` poll for `pending` with a time alone | How many status requests find the job still in progress, and for how long at least. `pending` with neither holds the job until a later directive gives it another course. |
| `job_error` | the mock's own text | What a failed job says. |

With `cache: "auto"`, the request's prompt is counted one token per 4 bytes of its canonical
JSON, so every count is reproducible. OpenAI's formats report the longest prefix shared with
an earlier request to the same label as cached, in steps of 128 tokens from 1024. Anthropic's
formats write only at the `cache_control` (or `cachePoint`) breakpoints the request carries and
read them back on later turns. The cache is kept per label (and per API key with
[`partition_by_credential`](configuration.md#partitioning-by-credential)), and a request that gets an error
is not cached.

In Anthropic's Messages format, a message's `content` counts the same as a string and as a list of
one text block. The `content` of a `tool_result` does not: the two shapes are two prompts, so a
client or gateway that changes the shape of an earlier result between turns gets no cache read past
it. [Not checked](fidelity.md#what-is-verified-and-what-is-not) against Anthropic's own API.

## Why an answer ended

An answer ends by its own content: with tool calls where it makes any, else at the end of its
turn. `stop: "max_tokens"` says instead that the output limit cut it:

| Protocol | What the answer says |
| --- | --- |
| Anthropic Messages, Vertex AI's Claude, Bedrock InvokeModel and Converse | stop reason `max_tokens` |
| OpenAI Chat Completions, Azure and the OpenAI-compatible providers | `finish_reason: "length"` |
| OpenAI and Azure Responses | `status: "incomplete"` with `incomplete_details.reason: "max_output_tokens"`; a stream ends in `response.incomplete` |
| Realtime | a `response.done` with status `incomplete`, reason `max_output_tokens` |
| Gemini API and Vertex AI | `finishReason: "MAX_TOKENS"` |

The key changes that word and nothing else: the content, the tool calls and the usage are the
directive's, as long as they are set, and the request's own limit is not read. A scripted
answer is never cut or relabelled because of that limit: `output=1000` under `max_tokens: 100`
still ends on its own. (With providers declared, an answer to a request with no directive
[is cut at the limit](vendors.md#usage-with-no-directive).) A batch line and a Realtime response
are never cut automatically; the `stop` key works on both.

With other keys:

- an error `fault` sends no answer, so `stop` says nothing;
- `content_filter` wins: the answer says it was filtered;
- under `cut`, `truncate` or `midstream` a stream breaks off before it could say why it ended;
  `slow` delivers the answer as it is;
- an answer with no stop reason (embeddings, images, audio, rerank) ignores it.

## Pace

`ttft_ms` and `chunk_ms` make an answer arrive slowly, to exercise a client's loading states,
its idle timeout, or what happens when it cancels half way:

```text
[[stuntllm:{"ttft_ms": 800, "chunk_ms": 50, "text": "A longer answer, one delta at a time."}]]
x-stuntllm: ttft_ms=800, chunk_ms=50
```

- They are not faults. They go with an ordinary answer and with `cut`, `truncate` and
  `midstream`, on all three channels and in `[defaults]`.
- `ttft_ms` is waited before anything is sent, the headers included. A stream of N events then
  waits `chunk_ms` N-1 times. An answer that does not stream waits `ttft_ms` only.
- With `fault: slow` both waits happen: `delay_ms`, then `ttft_ms`.
- An HTTP error answer (`429`, `500`, `usage_limit`, a refused request, ...) does not wait: it
  is sent at once, whatever `[defaults]` says about pace. A `content_filter` is an answer, a 200,
  and is paced. `hang` and `reset` answer nothing, so there is no first byte to wait for.
- They apply to HTTP: server-sent events and the AWS event stream. A WebSocket conversation
  ignores them.
- **A stream has about one event for every 4 characters of text**, of reasoning or of a tool
  call's arguments, plus a few around them. So `chunk_ms: 100` on 2,000 characters takes about
  50 seconds. Set it in `[defaults]` with that in mind: it slows every stream, by as much as
  its answer is long.

When the client closes the connection during a wait, the mock stops there, and the request's
[log entry](control.md#a-client-that-leaves) says `client_left`.

## Faults

An *error* is an HTTP response in the provider's own format, with the provider's own status.

| `fault` | What the client gets |
| --- | --- |
| `rate_limit` (also `429`) | 429 with `retry-after`. |
| `server_error` (also `500`, or any other `5xx`) | That status. |
| `overloaded` (also `529`) | Anthropic's 529 `overloaded_error`; 503 on the other protocols. |
| `context_too_long` | 400: the prompt exceeds the model's context window. |
| `unauthorized` | 401, or Bedrock's 403. |
| `content_filter` | A 200 whose stop reason says the answer was filtered: `refusal` for Anthropic, `content_filter` for OpenAI Chat, an incomplete response for Responses, `content_filtered` for Converse. |
| `usage_limit` | 429: a subscription's usage limit is used up for its window. Anthropic Messages answers with Claude's `anthropic-ratelimit-unified-*` headers; OpenAI Responses with ChatGPT's 429 for Codex (`usage_limit_reached`). Both send no `retry-after`. Every other protocol answers its plain `rate_limit`. |
| `usage_not_included` | 429: the subscription does not include the model. OpenAI Responses answers with ChatGPT's 429 for Codex (`usage_not_included`), no `retry-after`; every other protocol, Anthropic Messages included, answers its plain `rate_limit`. |

A *fault* is what happens to the connection or the stream instead.

| `fault` | What the client gets |
| --- | --- |
| `slow` | `delay_ms` before the first byte, then a normal answer. See [a client that leaves](control.md#a-client-that-leaves). |
| `cut` | A stream that stops after a few events with no usage and no end event; a body that stops mid-way. |
| `truncate` | What `cut` sends, in a response that ends normally: a stream with no usage and no end event whose HTTP body is complete, or half a body with its own `content-length`. Only the content tells the client that something is missing. |
| `midstream` | A stream that turns into the provider's own in-stream error after a few events; a 500 when the request does not stream. |
| `hang` | No answer. After `delay_ms` the connection closes; until then the client's timeout decides. See [a client that leaves](control.md#a-client-that-leaves). |
| `reset` | The connection is reset before anything is answered. |

`fail_times` and `fail_on` apply to both. A request that is outside `fail_on` neither fails
nor spends one of `fail_times`.

A subscription's limit keeps no count of anything: the test says which window is used up, and
the mock answers as the plan's backend would. The agents it is meant for are signed in with an
invented token (never a real account's), so nothing here reaches a provider.

## The label

Any path prefix in front of a provider route still matches that route, and the prefix is
recorded as the request's label. That is how a test tells deployments apart when a gateway
has several pointing at the same mock:

```text
http://127.0.0.1:8000/gw-1/dep-a/v1/messages        label: gw-1/dep-a
http://127.0.0.1:8000/gw-1/dep-a/v1/chat/completions label: gw-1/dep-a
```

A `stuntllm=...` segment in the prefix carries a directive and is not part of the label.
