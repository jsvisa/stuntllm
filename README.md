# stuntllm

A mock server for LLM provider APIs. A gateway, SDK or agent under test points its `api_base`
at stuntllm instead of a real provider, and each test says in the request itself what the
"provider" should answer: the content blocks, the usage numbers, the error, the fault. It
stands in for the provider the way a stunt double stands in for an actor: the shape is exact,
the content is scripted.

- It speaks each provider's wire protocol: Anthropic Messages, Files, Message Batches and
  Models; OpenAI Chat Completions, Responses, Embeddings, Images, Audio, Files, Batch,
  Models, Videos and Realtime; Amazon Bedrock's Converse, InvokeModel with its embeddings
  and image models, Rerank, model invocation jobs and asynchronous invocation; the Gemini
  API and Vertex AI, Claude and video included; Azure OpenAI; the OpenAI-compatible
  providers; and Google's OAuth token endpoint.
- It stands in for a vendor: declared in a configuration file, it refuses what the vendor
  refuses for a model and counts the usage of requests that carry no directive.
- A test sets every usage field, so billing and cost code can be checked to the cent.
- A test injects faults a real provider produces rarely and never on demand.
- The system under test needs no configuration beyond `api_base`.

Text, embeddings, pictures and sounds are answered in the request. A batch, a video to
generate and an asynchronous invocation are jobs that the test moves along, and the Realtime
API is served over a WebSocket: see [Jobs](#jobs-batches-files-video-and-asynchronous-calls)
and [Realtime over WebSocket](#realtime-over-websocket). The routes are all listed under
[Protocols and routes](#protocols-and-routes), `docs/design.md` holds the design, and
[Standing in for a vendor](#standing-in-for-a-vendor) is the mock without a test driving it.

## Quick start

### Run it

The package is on PyPI, and `uvx` runs its command straight from there:

```sh
uvx stuntllm --port 8000
```

`pip install stuntllm` installs the same `stuntllm` command. From a checkout it is `uv sync`
and then `uv run stuntllm --port 8000`.

The server listens on `127.0.0.1` by default, because its request log keeps request bodies.
`--host 0.0.0.0` opens it to other machines. `--no-log` turns the request log off, and `-q`
prints no line per request. None of this is needed inside a test: see
[In a test process](#in-a-test-process).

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

### In a test process

Inside a test there is no process to start and no port to pick: the mock runs on a thread of
the test's own process, and nothing beyond the package is needed for it.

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

### A configuration file

What the command takes as flags can live in a TOML file instead, and the file can hold one
thing no flag holds: keys for every request.

```toml
# stuntllm.toml
port = 8000
quiet = true

[defaults]
input = 100
text = "pong"
```

```sh
stuntllm --config stuntllm.toml
```

The environment variable `STUNTLLM_CONFIG` names the file when `--config` does not. A flag
given on the command line beats the file, so this listens on 9000 and not on 8000:
`stuntllm --config stuntllm.toml --port 9000`.

| Key | What it holds | The flag |
| --- | --- | --- |
| `host` | The address to listen on. | `--host` |
| `port` | The port to listen on, `0` for a free one. | `--port` |
| `log` | Whether the request log is kept. | `--no-log` |
| `log_capacity` | How many requests the log keeps, 1000 by default. | none |
| `quiet` | Whether a line is printed per request. | `-q` |
| `log_level` | The server's own log level. | `--log-level` |
| `body_limit` | How many bytes of a request body the log keeps, 262144 by default. | none |
| `log_file` | A file that receives every entry of the request log, one JSON line each. | none |
| `preset` | A vendor configuration the package ships, whose keys this file's then beat. | `--preset` |

A key the file leaves out keeps its default. The file also stands the mock in for vendors
through `[providers.NAME]` tables and a `[usage]` table: see
[Standing in for a vendor](#standing-in-for-a-vendor).

A `[defaults]` table holds the keys of a directive. Every request gets them wherever its own
directive lacks a key: a request that carries no directive gets all of them, and one that
carries a directive keeps its own value for each key it names. With the file above, a request
with no directive is answered `pong` and counts 100 input tokens, and a request whose
directive says `{"input": 7}` is answered `pong` and counts 7. A line of a batch gets them
too. In the request log the `channel` of a request answered from the table alone is
`defaults`.

A key the file does not know is an error that names it. So is an unknown key under
`[defaults]`, in the words a directive uses, and a value that is not what its key takes. The
command exits with `2` before it listens, and says what is wrong in one line:

```text
stuntllm: stuntllm.toml: unknown key 'logg'
stuntllm: stuntllm.toml: [defaults]: nope: Extra inputs are not permitted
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

Outside the request there is one more place: the `[defaults]` table of a
[configuration file](#a-configuration-file). It holds keys that every request gets wherever
its own directive lacks them, on any of the three channels.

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
| `seconds` | `0` | Seconds billed without counting tokens. A transcription's `duration` and usage say them: `0` means the length the mock reads from the uploaded sound (a WAV header, or raw PCM); any other file reads as `0`. A video is logged with them and no tokens: `0` means the duration the video was asked for. See [Usage in seconds](#usage-in-seconds). |
| `characters` | `0` | Characters billed: the `billableCharacterCount` of Vertex AI's `predict`. `0` means the mock counts the characters it was given. |
| `search_units` | `0` | The search units a rerank is billed in. `0` means one per 100 documents. |
| `decision` | – | What a decision model answers, see [Decision models](#decision-models-system-one-and-jev): `{"probabilities": {"advantage": 0.8}}`, `{"choice": "no_advantage"}`, `{"noul": 0.2}`, `{"questions": {"route": {…}}}`. |
| `rate_limits` | – | What the provider's rate-limit response headers say, by what they limit rather than by their names: `{"requests": {"remaining": "3", "reset": "7s"}, "tokens": {"limit": 100}}`. Each protocol fills in its own header names. |
| `tag` | `""` | Any label the request log keeps with the request. |
| `job` | – | On a request that names a job (a batch, a video, an asynchronous invocation): `complete`, `fail`, `expire` or `pending`. See [Jobs](#jobs-batches-files-video-and-asynchronous-calls). |
| `polls`, `pending_ms` | `0`, `0`; `1` poll for `pending` with a time alone | How many status requests find the job still in progress, and for how long at least. `pending` with neither holds the job until a later directive gives it another course. |
| `job_error` | the mock's own text | What a failed job says. |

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
| `truncate` | What `cut` sends, in a response that ends normally: a stream with no usage and no end event whose HTTP body is complete, or half a body with its own `content-length`. Only the content tells the client that something is missing. |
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
| `GET /stuntllm/health` | The version, the protocols served, and the [coverage table](#the-results-site) in four counts. |
| `GET /stuntllm/requests?tag=&label=&limit=` | The request log, oldest first, narrowed to a tag or a label. |
| `POST /stuntllm/reset` | Forgets every request, every fault spent and every prompt cached. |

An entry in the log has the request's `id`, `received` time, `method`, `path`, `label`,
`protocol`, sanitized `headers`, `body`, `model`, `stream`, `tag`, `channel` the directive
came on, `directive`, `status`, `duration_ms` and `usage`. A status of `0` means the
connection went away before an answer. Once the mock [stands in for vendors](#standing-in-for-a-vendor)
an entry also names its `provider` and keeps the `answer` it sent.

**A credential header is never recorded.** A header whose name contains `auth`, `key`,
`token`, `secret`, `cookie`, `signature`, `credential`, `session`, `password`, `jwt` or
`bearer` is kept as `<redacted>`, and only that it was there. Its value is dropped the moment
the request is read.

**A file's content is never recorded either.** A text or JSON body is kept as it came, parsed
when it is JSON, and cut at 256 KiB; an inline file in it by its type and size. A form is kept
as its `fields` and its `files`, each file by its `filename`, `content_type` and `size`. Any
other binary body, and a binary frame of a WebSocket, is kept as its `content_type` and `size`
alone. Every entry also says `body_bytes`, how long the body was, and `truncated`, whether the
log kept it whole.

The log lives in process memory and keeps the last 1000 requests. With several workers it is
split across them, so a load run uses one worker or `--no-log`.

## Standing in for a vendor

Everything above has a test driving each answer. This is the other use: a gateway in a shared
integration environment points its deployments' `api_base` at the mock as it would at a real
vendor, its code and configuration unchanged, and the traffic comes from real clients with no
directive in it. A configuration file then declares the vendors to stand in for, and only then
does the mock behave like a vendor on its own: it refuses what the vendor refuses for that
model, and it reports usage counted from what each request said. With no provider declared,
nothing in this section applies and the mock answers as described above.

```toml
# stuntllm.toml
log_capacity = 20000
log_file = "/var/log/stuntllm/requests.jsonl"

[usage]
output = 200
reasoning_share = 0.5

[providers.anthropic]
prefix = "anthropic"
protocols = ["anthropic_messages"]

[providers.anthropic.models."claude-sonnet-4-6"]
rules = ["anthropic-thinking-adaptive", "anthropic-thinking-budget"]
supports_output_config = true

[providers.deepseek]
prefix = "ds"                    # an api_base of http://HOST/ds/deepseek reaches /ds/deepseek/…
protocols = ["openai_compatible"]

[providers.deepseek.models."deepseek-chat"]
[providers.deepseek.models."deepseek-reasoner"]
```

Or start with the [preset](#the-preset), which declares the common vendors in one flag.

### Providers, by path prefix

A provider is reached under a prefix of the request's [label](#the-label), the path in front of
the route, so a deployment needs nothing but its `api_base`. `[providers.NAME]` takes:

| Key | What it holds |
| --- | --- |
| `prefix` | The leading segments of the label, such as `bedrock` or `team/bedrock`. Required. |
| `protocols` | The protocols it serves, by name (`anthropic_messages`, `openai_chat`, `openai_responses`, `bedrock_converse`, `bedrock_invoke`, `openai_compatible`, `vertex_ai`, ...). Required. |
| `models."ID"` | One table per model, keyed by the id the wire carries: the body's `model`, the path's model for Bedrock and Vertex AI (an inference profile id or an ARN works), the deployment for Azure. |
| `unknown_models` | `"answer"` to answer a model the provider does not list, as a model of its own protocols. |
| `usage` | A `[usage]` table of the provider's own (see below). |

A model's table takes `aliases` (more ids for the same model), `protocols` (to serve it on
some of the provider's protocols only), `rules` (its rule packs), `usage`, and its flags (see
below). When more than one prefix fits, the longest one names the provider.

Once providers are declared, a request the vendors would refuse is refused the way the vendor
refuses it, in the format of the protocol the request is written in:

- under no declared prefix: a 404 whose message names the declared prefixes. A deployment
  whose `api_base` is set wrongly shows up here rather than being answered as before;
- a protocol the provider does not serve, on the path or for that model: a 404;
- a model the provider does not list: the protocol's own answer, which the official SDKs raise
  as their not-found error: Anthropic's 404 `not_found_error`, OpenAI's 404 `model_not_found`,
  Bedrock's 400 `ValidationException`, Google's 404 `NOT_FOUND`, Azure's
  `DeploymentNotFound` and DeepSeek's 400 `Model Not Exist`.

### What a model takes: rule packs and flags

The vendor's request schema (`stuntllm.specs`) says what a protocol takes. What one model
takes is combinations a schema cannot say, and those are rule packs, small functions named in
a model's `rules`:

| Pack | For a model that | Refuses |
| --- | --- | --- |
| `anthropic-thinking-budget` | thinks against a budget (`thinking.type: "enabled"`) | a `budget_tokens` under 1,024 or not under `max_tokens`; `temperature` other than 1 while thinking is on; adaptive thinking, on a model that has no `anthropic-thinking-adaptive`. |
| `anthropic-thinking-adaptive` | thinks adaptively (`thinking.type: "adaptive"`) | a budget, on a model that has no `anthropic-thinking-budget`; an effort the model does not take; any effort where the model has no `output_config`. |
| `openai-reasoning` | reasons, or does not | `max_tokens` for `max_completion_tokens`, `temperature` and `top_p` other than 1, and an effort the model does not take; on a model that does not reason, `reasoning_effort` itself. |
| `gemini-thinking` | thinks within a budget | a `thinkingBudget` that is not dynamic (`-1`), not off where the model can be turned off (`0`), and not inside the model's range; a `thinkingLevel`. |

A model that takes both of Anthropic's modes lists both packs. Bedrock's Converse and
InvokeModel apply Anthropic's packs: Converse's `additionalModelRequestFields` are read beside
the limit of its `inferenceConfig.maxTokens`. A refusal is a 400 in the vendor's own words.
Each rule in `stuntllm/vendors/rules` cites the page it comes from.

#### Beta-gated fields

Some Anthropic fields are valid only when the request names the beta that unlocks them. A
model that lists any `anthropic-*` pack refuses such a field sent without its beta, before the
packs run, as Anthropic does: `thinking.adaptive.block_binding: Extra inputs are not
permitted` (the thinking `type` sits in the path). Bedrock wraps the model's text, so on
Converse and InvokeModel it reads `The model returned the following errors: ...`, a 400
`ValidationException`. The beta is read where the protocol carries it:

| Protocol | Where the betas are |
| --- | --- |
| Anthropic Messages | the `anthropic-beta` header, comma-separated, any case |
| Bedrock Converse | `additionalModelRequestFields.anthropic_beta` (a list) |
| Bedrock InvokeModel | `anthropic_beta` in the body (a list) |

The table is `GATED` in `stuntllm/vendors/rules/betas.py`. To gate another field, add one row,
`GatedField(path, beta, tagged=...)`: `path` is the field's place in the Messages body, and
`tagged=True` puts the parent's `type` in the refusal's path. If the protocol's schema in
`stuntllm.specs` would refuse the field as unknown first, allow the name there (the vendor
layer then decides on the beta). Vertex AI's Claude is not checked yet.

#### Replayed thinking signatures

A model that lists any `anthropic-*` pack signs the thinking blocks it answers with
(`stuntllm1.<payload>.<tag>`) and checks them when a later request replays one, on Messages,
Converse and InvokeModel, streaming or not. The signature binds the block's text and the
`tools`, `system` and earlier `messages` it was made under. There are two refusals, both a 400
(Bedrock wraps the text in `The model returned the following errors: ...`):

| Class | When | Text |
| --- | --- | --- |
| B, forged | the signature is not one the mock issued: changed bytes, garbage, a wrong format, or an edited block | ``messages.1.content.0: Invalid `signature` in `thinking` block`` |
| A, bound | the signature is genuine but `tools`, `system` or the earlier `messages` differ | the same, then `The block is bound to a different conversation. ...` and the part that differs |

With `thinking.block_binding.prefix_mismatch_behavior: "drop_block"` (which needs the
`thinking-binding-controls-2026-08-01` beta) a bound block is dropped and the request is
taken. A forged block is refused whatever the setting. The rule is
`stuntllm/vendors/rules/signatures.py`, which says which wordings were seen on a real call
and which are inferred.

A model's flags choose what the packs check. Any `supports_*` key is a switch, and four keys
take a value: `reasoning_effort` (the efforts the model takes), `thinking_budget`
(`[least, most]`, which `gemini-thinking` requires), and `max_input_tokens` and
`max_output_tokens`, which are kept as the model's own limits and read by no check yet.
The flags are LiteLLM's own names, so a model's table can start from LiteLLM's public model
map: `[model_map] litellm = "/path/to/model_prices_and_context_window.json"` names the file
(read from there and from nowhere else; nothing is fetched), and `map = "<entry>"` on a model
takes that entry's `supports_*` flags and limits. A flag the table sets wins over the map's. A
gateway built on LiteLLM believes that same map, so a mock seeded from it alone cannot catch
the map's own mistakes: for the models a deployment relies on, check the table against the
vendor's documentation, as the preset does.

### Usage with no directive

With providers declared, a request with no directive of its own is not answered with the fixed
ten tokens in and five out, which would make every request cost the same and hide a wrong rate
or a wrong cache field. Its usage is counted from what it said:

- the input is counted as [`cache: "auto"`](#keys) counts it, one token per four bytes of the
  prompt, with what the provider's prompt cache read or wrote; `count_tokens` answers that
  same count, and writes nothing to the cache;
- the output is the `[usage]` table's `output`, under the limit the request names (by whichever
  name its protocol gives it: `max_tokens`, `max_completion_tokens`, `max_output_tokens`,
  Converse's `maxTokens`, Gemini's `maxOutputTokens`), and the whole `output` when the request
  names none;
- the table's `reasoning_share` of that output is reasoning when the request turned the model's
  thinking on, and the rest is text. Claude thinks when its request says so; a reasoning model
  of OpenAI's thinks unless its effort is `none`; a Gemini unless its budget is 0.

```toml
[usage]
output = 200
reasoning_share = 0.5
```

`[usage]` sits at the file's top level, under a provider and under a model, the narrower table
winning key by key; a key no table names keeps its default, `200` and `0.5`. Every rule is
deterministic, so the same request always reports the same usage. A directive of the request's
own still scripts the whole answer, and a `[defaults]` table lies over all of this key by key:
a run can script its faults and retries from the table and keep the usage counted around them.
The stand-in counts the whole input side from the prompt, so a table that fixes `input`,
`cache_read` or `cache_write` fixes that side. What is not counted from a prompt keeps the
default: an embedding's usage.

### The reply with no directive

Such a request is answered with text of about its output, four bytes a token as the input is
counted, instead of `ok`: in a session the client sends the earlier answers back, and a
two-letter reply would keep every later prompt short, so the input, the prompt cache and the
cost of a long session would look nothing like a real one. The text is made from the request,
so the same request always gets the same text and no other request gets it, in sentences that
end on a full one. A request answered in a stream gets the text the same request gets whole. A
model with thinking on also answers a thinking block as long as the reasoning, where its
protocol shows one; each protocol carries the two its own way, as it does for a scripted
answer. A directive's `text`, and a `[defaults]` table's, still win.

### The request log's file

Once providers are declared, an entry of the request log names its provider (`provider`, or
`null` under none) and keeps the answer it sent (`answer`: its `text`, `thinking`, `tool_calls`
and `stop`), so a session can be read after the fact, turn by turn.

| Key | What it holds | Default |
| --- | --- | --- |
| `log_file` | A file that receives every entry of the log as its last line, one JSON object a line, the same entry `GET /stuntllm/requests` gives. | none |
| `body_limit` | How many bytes of a request body the log keeps; a longer one is cut and flagged `truncated`. | 262144 |
| `log_capacity` | How many requests the log in memory keeps. | 1000 |

The file is written whether or not the log in memory is kept, and keeps every entry where the
memory keeps the last `log_capacity`, so size the one for a run and let the other be. A long
session's later turns pass the default `body_limit`. **No credential reaches the file any more
than the log**: a credential header is redacted on the way in, and the body of a token request,
which carries a refresh token or a signed assertion, is kept by its size and its type alone.
Restarting the process forgets the log in memory and the prompt cache; the file stays.

### The preset

The package ships a vendor configuration, `stuntllm --preset vendors`, and it is the worked
example of everything above. A configuration file may name it too, `preset = "vendors"`, and
the file's own keys then win over the preset's, table by table: a `[usage]` table of your own
replaces its `output`, and a model you add beside its models is served with them. `stuntllm
--config stuntllm.toml --preset vendors` loads the one the flag names.

```sh
stuntllm --preset vendors --host 0.0.0.0 --port 8000
```

Four providers, by public model ids only, each checked against LiteLLM's model map and the
vendor's documentation:

| Provider | Prefix | Protocols | Models |
| --- | --- | --- | --- |
| `bedrock` | `bedrock` | `bedrock_converse`, `bedrock_invoke` | Claude Sonnet 4.6, Opus 4.7 and Haiku 4.5, by inference-profile id (`us.anthropic.claude-…`), with their base ids as aliases |
| `aggregator` | `aggregator` | `openai_chat`, `openai_responses`, `anthropic_messages`, `system_one` | GPT-5 and o3 on Chat Completions and Responses; DeepSeek's models on Chat Completions; the Claude models on Messages and Chat Completions; `typesafe/jev-1.13` on System One |
| `anthropic` | `anthropic` | `anthropic_messages` | Claude Sonnet 4.6, Opus 4.7 and Haiku 4.5 |
| `deepseek` | `ds` | `openai_compatible` | `deepseek-chat`, `deepseek-reasoner`, `deepseek-v4-flash`, `deepseek-v4-pro` |

The `api_base` each deployment needs, where `HOST` is the mock:

| Through | `api_base` |
| --- | --- |
| Anthropic's SDK, Messages | `http://HOST/anthropic` |
| OpenAI's SDK on the aggregator, Chat Completions and Responses | `http://HOST/aggregator/v1` |
| Anthropic's SDK on the aggregator | `http://HOST/aggregator` |
| A decision client (Switchyard's `format = "system_one"`) | `http://HOST/aggregator/api/alpha/decisions` as its `endpoint` |
| LiteLLM, `openai/…` models | `http://HOST/aggregator/v1` |
| Bedrock (boto3, or LiteLLM's `bedrock/…` models) | `http://HOST/bedrock` as the endpoint URL |
| DeepSeek (an OpenAI SDK, or LiteLLM's `deepseek/…` models) | `http://HOST/ds/deepseek`, so that `/deepseek/chat/completions` follows |
| Claude on Vertex AI through LiteLLM | `http://HOST/vertex/v1/projects/PROJECT/locations/LOCATION/publishers/anthropic/models/MODEL`: LiteLLM appends `:rawPredict` itself |

The mock takes any credential, so the key is a placeholder; Bedrock wants a SigV4 header, which
every AWS SDK sends.

### Vertex AI and the token endpoint

A client of Vertex AI carries a bearer token that google-auth refreshes against the
`token_uri` of its credential before anything is sent. The mock serves that endpoint, `POST
/token`, under a provider's prefix (`http://HOST/vertex/token`) and under any other path: any
grant is answered with a static bearer token and `expires_in` 3600, and the log keeps the size
and the type of the request's body and nothing of it. Name it as the credential's `token_uri`
and a gateway's code stays as it is for the real vendor.

It is the one credential the refresh reads a `token_uri` from: a **service account's** JSON.
google-auth overrides it with Google's own endpoint for an authorized user's JSON
(`from_authorized_user_info`, "always overrides", 2.63.4), which LiteLLM uses, so that kind of
credential cannot be pointed at the mock.

`vertex_ai` serves Claude as LiteLLM sends it, `publishers/anthropic/models/{model}:rawPredict`
and `:streamRawPredict`, with Anthropic's Messages body, the model in the path and an
`anthropic_version` in the body; the answer and the errors are Anthropic's, and the Claude
rule packs apply as on the Messages API. A deployment's `api_base` for it is the model's own
URL, as the table above has it, because LiteLLM grafts Vertex's path onto an `api_base` only
when its path is empty or a bare API version, and appends the method to it otherwise.

### What is verified, and what is not

The shapes above are checked like the rest: unit tests, and end-to-end tests through the
official SDKs (`anthropic`, `openai`, `boto3`, `google-auth`) and through LiteLLM as a gateway,
with each deployment's `api_base` on the mock (`src/stuntllm/tests/test_litellm_vendors.py`,
`test_litellm_vertex_claude.py`). As everywhere in this mock, **no sample is recorded from a
real provider**. In particular:

- The wordings of the rule packs' refusals are quoted from each vendor's documentation or from
  400 bodies published in issue trackers where those exist. Where a page states the rule and
  no published body names the words, the words are the mock's, and the rule says so beside it:
  the smallest budget, a sampling parameter on a model that takes none, an effort outside a
  model's ladder on Anthropic's models, and every one of Gemini's.
- The "model not found" bodies follow each vendor's documented shape; their exact texts are
  unverified, and Azure's and Google's are from memory of published error reports.
- The usage, the reasoning share and the text are the mock's own rules, chosen to be
  deterministic and to make a session grow as a real one does. They are not a model's counts.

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
looks in its own metadata field (`metadata`, or `requestMetadata` for Converse).

Chat Completions sends its usage chunk only when the request asks for it with
`stream_options.include_usage`. The other protocols always report their usage.

## Gemini, Vertex AI, Azure, images, audio and rerank

A directive means the same on all of them as on the protocols above; each subsection says
where its protocol differs from the others.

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

### Decision models: System One and Jev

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
| System One | Any string of the `state`, else of the `questions`. |
| Bedrock's Titan and Cohere embeddings | Titan: the `inputText`, else `metadata`. Cohere: the last of the `texts`, else `metadata`. |
| Bedrock's image models | The `textToImageParams.text` of a text-to-image task, else any other text of the body, the prompt of any other task included. |

## Jobs: batches, files, video and asynchronous calls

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

Files are kept in memory and read back byte for byte until they expire or are deleted. OpenAI
Files takes the `expires_after` policy of the upload, and keeps a file uploaded with
`purpose=batch` for 30 days unless the upload says otherwise; Anthropic Files takes
`expires_in_seconds`. `POST /stuntllm/reset` forgets every job and every file as well as every
request.

### Usage in seconds

A video is metered in seconds, not tokens. OpenAI Videos takes the `seconds` the create
request names (4, 8 or 12); Gemini and Vertex AI take `parameters.durationSeconds`. The first
request whose answer finds the video completed is logged with that many seconds, and no
request after it. A directive that sets `seconds` says how many instead. A request that names
no duration is not metered: the mock does not guess one. In the request log such an entry has
a `seconds` field and token counts of 0.

## Realtime over WebSocket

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
| An error (`429`, `server_error`, ...) | One `error` event: `type` `invalid_request_error` for the 4xx kinds and `server_error` for the rest, with the provider's own text. The conversation goes on. |
| `content_filter` | A `response.done` whose status is `incomplete`, with no output. |
| `cut` | The socket is closed in the middle of the answer: no `response.done`. |
| `truncate` | The events up to the cut and no `response.done`. The socket stays. |
| `hang` | Nothing, then the socket is closed after `delay_ms`. |
| `reset` | The socket is closed before anything is answered. |
| `midstream` | The events up to the cut, then an `error` event with `type` `server_error`. The socket stays. |

In the request log the handshake is one entry, method `GET` with status `101`, and each event
the client sends is an entry of its own, with method `WS` and the event as its body. Only a
`response.create` has usage. A binary frame is logged as any binary body is, by its size and
its type, never as its bytes.

## The vendor's spec, on the wire

A mock that answers any body cannot catch the failure a gateway exists to prevent: a
request translated into a body the real vendor would refuse. So Chat Completions, Responses,
Anthropic Messages and Bedrock Converse, with their Azure and Vertex AI (Claude) forms, carry the vendor's request schema — `stuntllm.specs`, one module per API, read
from the provider's published reference and, where a wire question remained, from
`botocore`'s own service models — and the server checks every request against it before
the codec parses. A body the vendor would refuse, the mock refuses too, in the vendor's
own words:

- OpenAI Chat Completions: `Unrecognized request argument supplied: x`, `Missing required
  parameter: 'x'`.
- OpenAI Responses: `Unknown parameter: 'input[0].x'.`, `Missing required parameter:
  'tools[0].name'.` The names at the top of the body are all OpenAI's; below them only
  messages, function tools and a named JSON schema are held to their shape.
- Anthropic: `context_management: Extra inputs are not permitted`, `max_tokens: Field
  required` — pydantic v2's own wordings, at the dotted place pydantic names
  (`messages.1.content.0.text`). `count_tokens` takes a Message request without an
  answer's shape: no `max_tokens`, no sampling.
- Bedrock Converse: `The field 'top_k' is not a member of inferenceConfig. Valid fields:
  maxTokens, temperature, topP, stopSequences.` — the message that matters, because the
  model-generic `inferenceConfig` takes exactly four parameters and `top_k` is not one of
  them (it belongs in `additionalModelRequestFields`).

A Gemini `generateContent` schema is also written (`specs/gemini_generate.py`), but **no
request reaches it**: the Gemini and Vertex AI codecs do not apply it at the wire, and a body
with an invented field is answered. The coverage table says so.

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
machine-readable specs: `tools/spec_drift.py` fetches OpenAI's OpenAPI file, takes Amazon
Bedrock's service models from the newest `botocore`, and reports a request field one side has
and the other does not, a sample answer the vendor's response schema refuses, and a stream
event on one side only. A difference that is understood is listed with its reason in
`tools/inventory/known.toml`; any other fails the nightly run and is shown on the results
site. It runs for no pull request. So far it covers Chat Completions,
Responses, Converse and ConverseStream requests, the OpenAI and Bedrock samples, and the streams of Responses,
images, audio and ConverseStream; the other vendors are not compared yet. To run it:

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
- Bedrock InvokeModel's stream: one Messages event per `chunk`, its JSON in `bytes`.
- Bedrock's in-stream exceptions, which the event stream names by their member
  (`serviceUnavailableException`), and the header `x-amzn-bedrock-content-type` of a stream.
  The SDKs' parsers settled these two shapes.
- What a content filter looks like on each protocol.
- The embedding vectors: fixed, reproducible values that are not a model's.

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

## Development

```sh
uv sync
uv run pytest                  # unit, shape and SDK conformance tests
uv run ruff check . && uv run ruff format --check .
uv run mypy                    # strict, over the package
```

The LiteLLM compatibility suite (`src/stuntllm/tests/test_litellm_*.py`) needs LiteLLM
itself, which the default sync does not install:

```sh
uv sync --group litellm
uv run pytest src/stuntllm/tests/test_litellm_openai.py    # the gateway on the mock
```

These tests drive LiteLLM's completion API against the mock and pin, per provider, what the
gateway sends upstream — read back from the request log — and what it hands the client. Each
pin was observed on the LiteLLM version named in the module's docstring; a test that fails
after an upgrade says the gateway changed, and its comment says which side of the change is
which. The tests skip when LiteLLM is not installed.

A group of pins holds the gateway's parameter judgment: which parameters it refuses per
provider, which an allow-list (`allowed_openai_params`) or a cost-map capability flag
(`supports_reasoning`, `supports_adaptive_thinking`) opens, and which
`additional_drop_params` keeps behind — including the asymmetries: a parameter refused on
one route and silently dropped on another, and the native Messages route stripping
adaptive `thinking` and `output_config.effort` without a word for a model the cost map
does not vouch for, where the Chat Completions route refuses them. The Vertex pins run
offline: the adapter's google-auth refresh is stood in for at its own seam, and the
credentials' `token_uri` points at the mock, so a version that starts refreshing for real
fails in the test rather than reaching the network.

### The LiteLLM version matrix

The same suite, run once per LiteLLM release, is the compatibility matrix: every pin is a
row, every version a column, and the results site lays the columns side by side.

```sh
uv run python tools/litellm_matrix.py versions              # the selection, printed
uv run python tools/litellm_matrix.py run --out runs --site site
```

The selection is the LTS line (1.108, LiteLLM's pilot of 2026-11) plus the newest stable
lines of LiteLLM's support window, each at its newest patch; `--versions` names the whole
list instead, and `--extra` adds a version outside both. Each version runs under its own
`uv run --with litellm==VERSION`, so nothing of the checkout's environment leaks into a
run, and the run is named `--stuntllm-target litellm@VERSION` for the site. The `results`
workflow runs the matrix on every push, pull request and nightly, and the site's history
keeps one run per version per day.

### The proxy harness

`src/stuntllm/tests/test_litellm_proxy.py` pins what `litellm.completion()` never runs:
the proxy process's config parsing, callback registry, auth layer, router, and `/v1`
routes — the layers a gateway's own hooks live on. The harness
(`src/stuntllm/tests/proxy_harness.py`) stands a real `litellm[proxy]` process up beside
the mock the suite already uses: the version under test gets its own uv venv
(`.proxy-venv/`, built once and reused), the config is written from the test's dict, and
the deployments' `api_base` points at the mock in this process. The pins read the proxy's
HTTP answers on one side and the mock's request log on the other, and they include the
behavior a gateway hook exists to change — a fully blocked group's 403, a callback
mounted from the config running before the request leaves.

The tests never leave the machine: the test suite makes `socket` refuse anything that is not
loopback, and the SDK clients point at the server running in the test process with a
placeholder key.

## The results site

The site also has a page of **coverage**: per protocol and operation, what the mock serves,
whether a request is held to the vendor's schema, which official SDK's conformance test parsed
an answer of it, which targets' tests reached it, and how many of the protocol's samples are
pinned (a count only). The table is generated from the registry and from what a test run saw,
and `data/coverage.json` beside the page is the same as JSON:

```sh
uv run pytest -p stuntllm.coverage.pytest_plugin --stuntllm-coverage observed/suite.json
uv run python -m stuntllm.coverage --observed observed --out coverage.json
uv run python -m stuntllm.results site runs/ --coverage coverage.json --out site/results
```

The results plugin writes one JSON run per pytest session — the target it tested, each
case's outcome, and why a case did not pass — and the `site` command builds a static site
from runs:

```sh
uv run pytest -p stuntllm.results.pytest_plugin --stuntllm-results results   # write a run
uv run python -m stuntllm.results site results --out site    # the site, from runs or bundles
```

`--stuntllm-target litellm@1.77.4` names what a session tested; without it the target is
the mock itself. The site is static, without JavaScript: an index, a page per group of
cases, a page per run, and `data/runs.json`, the bundle of the runs the site keeps — the
next build reads that bundle back, so a site's history grows one run at a time. On GitHub,
the `results` workflow builds it: a pull request gets its site as an artifact to download;
main, and a nightly run, publish it at

https://jsvisa.github.io/stuntllm/results/

## Docker

Each release is on Docker Hub, for `linux/amd64` and `linux/arm64`:

```sh
docker run --rm -p 8000:8000 jsvisa/stuntllm:latest
```

From a checkout:

```sh
docker build -t stuntllm .
docker run --rm -p 8000:8000 stuntllm
```

Checked on 2026-12-11: the image builds, the server starts in it as an ordinary user, and
`GET /stuntllm/health` answers with the version and the twenty-three protocols. Through the
published port, a Chat Completions request, a Gemini `generateContent` request and a batch
created from an uploaded file are each answered as the tests expect, the mock's twelve fixed
media files are in the image as in the repository, and the Realtime route takes a WebSocket
conversation and answers 426 to plain HTTP.

## Releasing

A release is a tag, and GitHub Actions does the rest; nothing is published from a laptop.
Set the version in `pyproject.toml` and `src/stuntllm/__init__.py`, merge it, then push a tag
that names it:

```sh
git tag v0.2.0 origin/main
git push origin v0.2.0
```

The tag starts three workflows. Each of the first two runs CI first, and stops when the tag
does not name the version in `pyproject.toml`:

- `publish.yml` builds the wheel and the sdist, smoke-tests both, and uploads them to PyPI
  through trusted publishing (the `pypi` environment; no token is stored).
- `docker.yml` builds the image for `linux/amd64` and `linux/arm64` and pushes it to Docker
  Hub as `jsvisa/stuntllm` with the tags `vX.Y.Z`, `vX.Y` and `latest`. It needs the
  repository secrets `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN`.
- `release.yml` creates the GitHub release, its notes generated from the pull requests since
  the previous tag.

Both publishing workflows also run by hand (`workflow_dispatch`) on any ref; then they build
and check, and publish nothing.

## License

Apache-2.0. See `LICENSE`.
