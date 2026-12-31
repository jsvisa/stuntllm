# Standing in for a vendor

Elsewhere a test drives each answer. This is the other use: a gateway in a shared
integration environment points its deployments' `api_base` at the mock as it would at a real
vendor, its code and configuration unchanged, and the traffic comes from real clients with
no directive in it. A configuration file then declares the vendors to stand in for, and only
then does the mock behave like a vendor on its own: it refuses what the vendor refuses for
that model, and it reports usage counted from what each request said. With no provider
declared, nothing in this section applies and the mock answers as [the
directive](directive.md) page describes.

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

## Providers, by path prefix

A provider is reached under a prefix of the request's [label](directive.md#the-label), the path in front of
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

A route that names no model is admitted by the prefix and the protocols alone: the file
routes (upload included), batches, lists and lookups of jobs, videos and images made earlier, and `GET /v1/models`,
which lists what the mock lists with no provider declared, not the provider's table. What is
kept (files, batches, jobs, videos) belongs to the server, not to a provider: what was
uploaded under one prefix is found under another that serves the protocol. `/v1/files` is
both OpenAI's and Anthropic's path, and the `anthropic-*` headers say which one is meant, as
with no provider declared.

A batch's lines each name their own model, and each is held to the provider of the prefix the
batch was created under: a line with a model the provider does not list (without
`unknown_models = "answer"`), or one whose own `protocols` leave out the line's API, fails
with the 404 that API answers, and the rest of the batch is answered. The provider's own
`protocols` need not name the line's API. Such a line whose body the API's schema also refuses,
or a line with no model or one that is not a string, fails as the API's own route fails it: the
schema comes first. Rule packs do not run on a line, and the usage rules of
`[usage]` do not apply to one: its usage is that of a request with no provider declared. The one
exception is [`shaped`](#a-forced-shape-with-no-directive), which says what a line is answered
with.

Once providers are declared, a request the vendors would refuse is refused the way the vendor
refuses it, in the format of the protocol the request is written in:

- under no declared prefix: a 404 whose message names the declared prefixes. A deployment
  whose `api_base` is set wrongly shows up here rather than being answered as before;
- a protocol the provider does not serve, on the path or for that model: a 404;
- a model the provider does not list: the protocol's own answer, which the official SDKs raise
  as their not-found error: Anthropic's 404 `not_found_error`, OpenAI's 404 `model_not_found`,
  Bedrock's 400 `ValidationException`, Google's 404 `NOT_FOUND`, Azure's
  `DeploymentNotFound` and DeepSeek's 400 `Model Not Exist`.

## What a model takes: rule packs and flags

The vendor's request schema (`stuntllm.specs`) says what a protocol takes. What one model
takes is combinations a schema cannot say, and those are rule packs, small functions named in
a model's `rules`:

| Pack | For a model that | Refuses |
| --- | --- | --- |
| `anthropic-thinking-budget` | thinks against a budget (`thinking.type: "enabled"`) | a `budget_tokens` under 1,024 or not under `max_tokens`; `temperature` other than 1 while thinking is on; adaptive thinking, on a model that has no `anthropic-thinking-adaptive`. |
| `anthropic-thinking-adaptive` | thinks adaptively (`thinking.type: "adaptive"`) | a budget, on a model that has no `anthropic-thinking-budget`; an effort the model does not take; any effort where the model has no `output_config`. |
| `openai-reasoning` | reasons, or does not | `max_tokens` for `max_completion_tokens`, `temperature` and `top_p` other than 1, and an effort the model does not take; on a model that does not reason, `reasoning_effort` itself. |
| `gemini-thinking` | thinks within a budget | a `thinkingBudget` that is not dynamic (`-1`), not off where the model can be turned off (`0`), and not inside the model's range; a `thinkingLevel`. |
| `anthropic-signatures` | checks replayed thinking signatures, and nothing else of Anthropic's | a forged or wrongly bound thinking block ([below](#replayed-thinking-signatures)). |

A model that takes both of Anthropic's modes lists both packs. Bedrock's Converse and
InvokeModel apply Anthropic's packs: Converse's `additionalModelRequestFields` are read beside
the limit of its `inferenceConfig.maxTokens`. A refusal is a 400 in the vendor's own words.
Each rule in `stuntllm/vendors/rules` cites the page it comes from.

### Beta-gated fields

Some Anthropic fields are valid only when the request names the beta that unlocks them. A
model that lists any `anthropic-*` pack but `anthropic-signatures` refuses such a field sent without its beta, before the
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

A `system` message's own fields are gated the same way, at `messages.N.<field>`
(`SYSTEM_MESSAGE_GATED`):

| Field | Beta |
| --- | --- |
| `clear_at` | `mid-conversation-system-clear-at-2026-08-21` |
| `output_config` | `mid-conversation-output-config-2026-07-01` |

### Mid-conversation system messages

Messages, InvokeModel and Vertex AI's `rawPredict` take `role: "system"` entries in
`messages`; Converse does not. Where one may stand is the same for every model and needs no
configuration
([Anthropic's limitations](https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages)):
a message with content follows a user turn, or an assistant turn ending in a server tool
result, and precedes an assistant turn or ends the list; consecutive ones are judged
together; one that only sets `output_config.effort`, with empty content or no `content` key,
stands anywhere. The texts of the placement refusals are the mock's own, as none is
published. A turn-scoped message (`clear_at: "next_user_message"`) is text only, with no
`output_config` and no `cache_control`, and counts no input tokens once a later user message
exists.

Which models take such a message is a flag: a model whose
`supports_mid_conversation_system` is `false` answers `role 'system' is not supported on this
model`, packs or not. A model that says nothing of the flag takes it.

### Tool calls and results

Every `tool_result` has to answer a call, and every client call has to be answered. A refusal
is a 400, on Messages, `count_tokens`, InvokeModel, Vertex AI's `rawPredict` and Converse, with
or without providers declared
([handling tool calls](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls)):

- the results open the next `user` turn; consecutive messages of one role are one turn, and
  `system` messages are passed over;
- a result answers a call of the previous assistant turn, once. A call whose result said
  `status: "running"` may be answered again in a later turn
  ([async tools](https://platform.claude.com/docs/en/agents-and-tools/tool-use/make-tool-calls-async));
- server and MCP tool blocks are not paired, a call that ends the list is not refused, and no
  call has to be named in `tools`.

Converse holds the same pairing with Bedrock's own texts, and not the order of a turn's blocks.
A request with a `thread` is not checked.

On Chat Completions and Azure, only a model that lists an `openai-*` pack is checked: every
`tool_calls` id has to be answered by a `tool` message before the conversation goes on or
ends, and a `tool` message has to answer one. OpenAI-compatible providers differ, so their
models are not held to it. The texts are in `stuntllm/specs/tool_pairing.py`, which says which
are published and which are the mock's choice.

### DeepSeek's thinking mode

OpenAI's Chat Completions has no `thinking` in a request and no `reasoning_content` on a message,
and a request with one is refused: `Unrecognized request argument supplied: thinking`. DeepSeek and
vendors like it take both
([DeepSeek's thinking mode](https://api-docs.deepseek.com/guides/thinking_mode)). A model served
on `openai_chat` takes them when its table says so:

```toml
[providers.aggregator.models."deepseek-v4-pro"]
supports_reasoning_content = true
```

- `thinking` is null, or an object whose `type` is `enabled` or `disabled`
  ([Create Chat Completion](https://api-docs.deepseek.com/api/create-chat-completion)). Other keys
  in the object are taken. In stand-in mode `enabled` counts `reasoning_share` of the output as
  reasoning and `disabled` counts none, whatever `reasoning_effort` says; a request without the
  object is counted as before. A directive's own counts still win.
- `reasoning_content` is a string or null, on `assistant` messages only. DeepSeek also answers a
  400 when a request with `tools` leaves the earlier reasoning out; the mock does not.

Both are still refused for a model that does not set the flag or is not listed. The preset sets it
on the aggregator's DeepSeek models. The `openai_compatible` protocol holds no request to OpenAI's
schema and needs no flag.

### Context editing

Messages, `count_tokens`, InvokeModel and Vertex `rawPredict` take `context_management`
([context editing](https://platform.claude.com/docs/en/build-with-claude/context-editing),
[threshold compaction](https://platform.claude.com/docs/en/build-with-claude/compaction-threshold)).
On a model that lists an `anthropic-*` pack each edit needs its beta: the two clearing edits
`context-management-2025-06-27`, `compact_20260112` `compact-2026-01-12`. With neither beta
the answer is `context_management: Extra inputs are not permitted`. Vertex AI's betas are not
checked.

An answer to a request with the field carries `context_management.applied_edits`, in a
stream in `message_delta`: `cleared_tool_uses` or `cleared_thinking_turns`, and
`cleared_input_tokens`. `count_tokens` answers `context_management.original_input_tokens`.
What is cleared follows the request's `trigger`, `keep`, `clear_at_least`, `exclude_tools`
and `clear_tool_inputs`, counted by the mock at one token per 4 bytes, so a small body and a
low `trigger` show an edit:

```json
{"edits": [{"type": "clear_tool_uses_20250919",
            "trigger": {"type": "input_tokens", "value": 1},
            "keep": {"type": "tool_uses", "value": 0}}]}
```

`trigger` is measured against that count, never against the directive. A directive's `input`
is reported as it is, whatever was cleared, and `original_input_tokens` is it plus the
cleared tokens. With `cache: "auto"`, and for a stand-in answer, `input_tokens` is counted
from the prompt after the edits.

`compact_20260112` is taken and does nothing: no summary is written, no `compaction` block
is answered, `pause_after_compaction` never pauses, and `applied_edits` does not list it.

### Replayed thinking signatures

Thinking blocks the mock answers with are signed (`stuntllm1.<payload>.<tag>`). A model that
lists any `anthropic-*` pack checks them when a later request replays one, on Messages,
Converse and InvokeModel, streaming or not. `anthropic-signatures` is that check alone, for a
model that should not have Anthropic's thinking rules or beta gate; it takes `drop_block`
without the beta. The signature binds the block's text and the
`tools`, `system` and earlier `messages` it was made under. There are two refusals, both a 400
(Bedrock wraps the text in `The model returned the following errors: ...`):

| Class | When | Text |
| --- | --- | --- |
| B, forged | the signature is not one the mock issued: changed bytes, garbage, a wrong format, or an edited block | ``messages.1.content.0: Invalid `signature` in `thinking` block`` |
| A, bound | the signature is genuine but `tools`, `system` or the earlier `messages` differ | the same, then `The block is bound to a different conversation. ...` and the part that differs |

With `thinking.block_binding.prefix_mismatch_behavior: "drop_block"` (which needs the
`thinking-binding-controls-2026-08-01` beta) a bound block is dropped and the request is
taken. A forged block is refused whatever the setting. With
[`partition_by_credential`](configuration.md#partitioning-by-credential) a block made under
another API key may also be dropped, which is no refusal. With
[`accept_vendor_signatures`](configuration.md#replaying-recorded-conversations) a signature a real
vendor made is checked for its form alone. The rule is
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

### Following a stored Response

A vendor knows which Responses it keeps. With providers declared, a `previous_response_id`
that this label (and, partitioned by credential, this credential) has no
[stored Response](protocols.md#stored-responses) for is a 400,
`previous_response_not_found`. This needs no rule pack.

## Usage with no directive

With providers declared, a request with no directive of its own is not answered with the fixed
ten tokens in and five out, which would make every request cost the same and hide a wrong rate
or a wrong cache field. Its usage is counted from what it said:

- the input is counted as [`cache: "auto"`](directive.md#keys) counts it, one token per four bytes of the
  prompt, with what the provider's prompt cache read or wrote; `count_tokens` answers that
  same count, and writes nothing to the cache;
- the output is the `[usage]` table's `output`, under the limit the request names (by whichever
  name its protocol gives it: `max_tokens`, `max_completion_tokens`, `max_output_tokens`,
  Converse's `maxTokens`, Gemini's `maxOutputTokens`), and the whole `output` when the request
  names none;
- the table's `reasoning_share` of that output is reasoning when the request turned the model's
  thinking on, and the rest is text. Claude thinks when its request says so; a reasoning model
  of OpenAI's thinks unless its effort is `none`; a Gemini unless its budget is 0;
- a limit under the table's `output` cuts the answer: it reports the limit as its output, its
  text and thinking stop there, mid-sentence, and it says so in its protocol's word
  ([why an answer ended](directive.md#why-an-answer-ended)). A limit equal to the `output` or
  over it cuts nothing. A `[defaults]` table that sets `output`, `iterations`, `text`,
  `thinking`, `tool_calls` or `blocks` scripts the answer, which is then not cut.

```toml
[usage]
output = 200
reasoning_share = 0.5
```

`[usage]` sits at the file's top level, under a provider and under a model, the narrower table
winning key by key; a key no table names keeps its default: `200`, `0.5`, and `true` for
[`shaped`](#a-forced-shape-with-no-directive). Every rule is
deterministic, so the same request always reports the same usage. A directive of the request's
own still scripts the whole answer, and a `[defaults]` table lies over all of this key by key:
a run can script its faults and retries from the table and keep the usage counted around them.
The stand-in counts the whole input side from the prompt, so a table that fixes `input`,
`cache_read` or `cache_write` fixes that side. What is not counted from a prompt keeps the
default: an embedding's usage.

## The reply with no directive

Such a request is answered with text of about its output, four bytes a token as the input is
counted, instead of `ok`: in a session the client sends the earlier answers back, and a
two-letter reply would keep every later prompt short, so the input, the prompt cache and the
cost of a long session would look nothing like a real one. The text is made from the
request, so the same request always gets the same text and no other request gets it, in
sentences that end on a full one, unless the request's limit [cut the
answer](#usage-with-no-directive). A request answered in a stream gets the text the same
request gets whole. A model with thinking on also answers a thinking block as long as the
reasoning, where its protocol shows one; each protocol carries the two its own way, as it
does for a scripted answer. A directive's `text`, and a `[defaults]` table's, still win. A
request that forces a tool call or a structured output is answered [in that
shape](#a-forced-shape-with-no-directive) instead.

## A forced shape with no directive

A client that parses its answer cannot work with prose. So where a request with no directive
forces a shape on its answer, the stand-in answers in that shape:

| The request | The answer |
| --- | --- |
| `tool_choice` `required`, a named function, or `allowed_tools` with mode `required` (Chat Completions, Responses) | one call: the named function, else the first one allowed |
| Anthropic's `tool_choice` `any` or `tool` (Messages, InvokeModel, Vertex AI's Claude) | one `tool_use` of a custom tool |
| Converse's `toolChoice` `any` or `tool` | one `toolUse` |
| Gemini's function calling `mode: "ANY"`, under `allowedFunctionNames` | one `functionCall` |
| `response_format` or `text.format` `json_schema`; `output_config.format` or `output_format`; Converse's `outputConfig.textFormat`; Gemini's `responseSchema` or `responseJsonSchema` with `responseMimeType: "application/json"` | JSON text the schema takes |
| `json_object`, or the JSON mime type with no schema | `{}` |

A forced tool wins over a format. A choice that stays forced is answered with a call again
when the tool's result comes back. The same holds for the lines of a batch, within [what one
batch may cost](#what-a-shape-may-cost). The stop reason is
the protocol's own for such an answer, except that a Chat Completions choice that names a
function ends with `stop` and not `tool_calls`
([why](design.md#decisions-taken-for-forced-shapes); OpenAI and Azure only), and the usage is [what it always
is](#usage-with-no-directive), whatever the JSON's length.

The value is a **minimal instance** of the schema, the same every time: required properties
only, `0`, `""`, `false`, `[]`, `null`, the first value of an `enum`, a `const` or a valid
`default`, the first `anyOf`/`oneOf` branch that can be built. It honours `minItems`,
`minLength`, the numeric bounds and `multipleOf`, merges `allOf`, follows a local `$ref` (a
recursive schema ends in its `null` or empty-array branch). In a branch of an `anyOf` or
`oneOf` it also fills an optional property that has a single value (`const`, a one-value
`enum`) or that the `discriminator` names, so that a Pydantic discriminated union, whose tag
has a default, is told apart. `date-time`, `date`, `time`, `duration`, `email`, `hostname`,
`uri`, `uuid`, `ipv4` and `ipv6` have a value of their own. Gemini's upper-case types and
`nullable` are read too. Every value is checked against the schema.

A `pattern` is filled only where it is, to the character, one
[Zod 4.6.7](https://github.com/colinhacks/zod/blob/v4.6.7/packages/zod/src/v4/core/regexes.ts)
writes for `z.email()`, `z.uuid()`, `z.uuidv4()`, `z.guid()`, `z.ipv4()`, `z.ipv6()`,
`z.iso.date()`, `z.iso.time()`, `z.iso.duration()` and `z.iso.datetime()` (plain, with
`offset`, `local` or both, or with `precision: 0`). Other options, such as `precision: 3`, write
other patterns, and no expression a request sends is run.

Where no value can be vouched for, the request is answered as any other: another `pattern`, `not`,
`if`, `contains`, `patternProperties`, `propertyNames`, `dependentRequired`, `unevaluated*`, a
`$ref` that is not in the document, is over 1,000 characters or crosses a nested `$id`, a
`oneOf` where a branch cannot be judged, `uniqueItems` over identical items, or a cap (32
levels, `minItems` 100, `minLength` 10,000, 100,000 characters in all, integers of 1,100 bits).
A choice that names a tool the
request does not have is answered as any other too, and so is a custom (free-form) or server
tool. Gemini's `responseFormat` and `text/x.enum`, and Realtime, are not shaped.

Only the schema that was sent is read. An SDK that moves a constraint into a description, as
`anthropic`'s `messages.parse` does with `ge` or `min_length`, may then reject the minimal
value: a model would read the description, and the mock does not.

A request limit (four bytes a token, after the reasoning) cuts a shaped answer only when it
does not fit: JSON text stops mid-way, and a tool call whose arguments do not fit is left out.
Both end with `max_tokens`. A batch line is never cut.

A directive of the request's own, a `[defaults]` table that sets `output`, `iterations`,
`text`, `thinking`, `tool_calls` or `blocks`, and a mock with no providers all answer as they
did before. To turn shaping off, here or under one provider or model:

```toml
[usage]
shaped = false
```

### What a shape may cost

The schema is the caller's, and the server answers on one loop, so filling one is bounded: each
schema, value and name read is a step, and one instance takes at most 20,000. As a measure, an
object of 500 nullable strings is filled and one of 1,000 is not. The lines of a batch share
100,000 steps, and a schema repeated on many lines is filled once. They also share the
characters of their instances: 4,000,000, and as many again as their schemas were written
with, so a batch whose instances are no longer than its schemas is shaped on every line,
however long it is. Lines are filled in order when the batch is created; a line past either
bound is answered as any other request. Only a line that can be shaped is filled and counted:
not one with a directive of its own, one the provider refuses, or one of a model or a
`[defaults]` table that leaves shaping off. Retrieving a batch again answers the same.

## The request log's file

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

## The preset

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
| `aggregator` | `aggregator` | `openai_chat`, `openai_responses`, `anthropic_messages`, `system_one` | GPT-5 and o3 on Chat Completions and Responses; `deepseek-chat` and `deepseek-reasoner` on Chat Completions, `deepseek-flash`, `deepseek-v4-flash` and `deepseek-v4-pro` on Messages and Responses too; the Claude models on Messages and Chat Completions; `typesafe/jev-1.13` on System One |
| `anthropic` | `anthropic` | `anthropic_messages` | Claude Sonnet 4.6, Opus 4.7 and Haiku 4.5 |
| `deepseek` | `ds` | `openai_compatible` | `deepseek-chat`, `deepseek-reasoner`, `deepseek-flash`, `deepseek-v4-flash`, `deepseek-v4-pro` |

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

## Vertex AI and the token endpoint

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
`anthropic_version` in the body; the answer is Anthropic's, and so are the errors, except
`unauthorized` and `rate_limit`, which Google's platform answers in its own envelope
(INFERRED, see [the design](design.md#decisions-taken-for-the-errors-of-claude-on-vertex-ai)).
The Claude rule packs apply as on the Messages API. A deployment's `api_base` for it is the model's own
URL, as the table above has it, because LiteLLM grafts Vertex's path onto an `api_base` only
when its path is empty or a bare API version, and appends the method to it otherwise.

## What is verified, and what is not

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
- A forced shape's value and the dropping of a tool call that does not fit the limit are the
  mock's own choices, and `stop` as the `finish_reason` of a named function follows OpenAI's
  earlier guide (INFERRED).
- The usage, the reasoning share and the text are the mock's own rules, chosen to be
  deterministic and to make a session grow as a real one does. They are not a model's counts.
