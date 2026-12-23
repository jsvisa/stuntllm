# Checking a provider

`stuntllm check` turns the mock around: it plays the client. It sends a set of probes to a
server that says it speaks OpenAI's or Anthropic's protocol (a self-hosted inference server, a
reseller, an aggregator, a gateway's own front door) and says how each answer holds to the
protocol. It judges the protocol, never the model, its speed or its price.

It needs the vendors' SDKs, which the extra installs; the Docker image does not include them.
Releases after 0.2.0 have the command.

```sh
pip install 'stuntllm[check]'
export STUNTLLM_CHECK_API_KEY=...     # the server's key; any text if it takes none
stuntllm check --protocol openai_chat --base-url http://HOST/v1 --model MODEL
stuntllm check --protocol anthropic_messages --base-url http://HOST --model MODEL
```

| `--protocol` | What is asked | Base URL |
| --- | --- | --- |
| `openai_chat` | Chat Completions | with `/v1` |
| `openai_responses` | Responses | with `/v1` |
| `openai_embeddings` | Embeddings | with `/v1` |
| `openai_models` | `GET /models` and one model of it, `--model` | with `/v1` |
| `anthropic_messages` | Messages and `count_tokens` | without |
| `anthropic_models` | `GET /v1/models` and one model of it, `--model` | without |

The model lists and Embeddings have no `stream`, `tool_calls` or, for the lists, `usage`
level. The package has no documented sample of a model list, so there is nothing to note a
difference from. For Responses, OpenResponses publishes a [compliance
suite](https://www.openresponses.org/compliance) for its own specification, worth running
beside this one: it asks what that specification says, and these probes ask what OpenAI's SDK
and reference say.

The base URL is what the vendor's SDK would take. A run is about a dozen small requests, one after the other, and **a real server
bills for them**.

## The report

Each probe comes out as one of four:

| Verdict | Meaning |
| --- | --- |
| `pass` | The answer did everything the probe says it must. |
| `fail` | It did not, or there was no answer. |
| `looser` | The server took a request the vendor refuses. Not a failure, and worth knowing. |
| `unsupported` | The server refused a feature: 400, 404, 405, 422 or 501. |

and belongs to a level:

| Level | What the probes ask |
| --- | --- |
| `reachable` | Is there an answer at all? |
| `shape` | Is the body what the vendor's SDK models? Messages also asks `count_tokens`. |
| `stream` | Are the events the protocol's, in its order? |
| `tool_calls` | Is a forced tool called, whole and in a stream? |
| `errors` | Are an unknown field, a missing one, a wrong type and a wrong key refused, in the vendor's error shape? |
| `usage` | Are tokens counted, whole and in a stream? |

An answer that should hold text may hold none when the length limit cut it off (`max_tokens`,
`length`, or an `incomplete` response), as it does from a model that thinks until the limit.

The command exits with `1` when a probe fails and `2` when it cannot run. A note under a probe
says how the answer differs from the documented sample of the same name; no verdict hangs on a
note. A `looser` for an extension a server documents, such as a request field of its own, is
still shown: there is no list of known extensions.

## What is sent

The key is read from `STUNTLLM_CHECK_API_KEY`, or from the variable `--api-key-env` names. It
is not read from `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` unless you name one, so that a
vendor's key does not go to another server by accident. Headers the SDKs would add from their
environment, such as an organisation's id, are removed, and no redirect is followed.

## A run for the site

`--out DIR` writes the run in [the results format](development.md#the-results-site), and
`--target NAME@VERSION` names the column it is shown under. The run holds no address, no key
and nothing the server said.

## Recorded samples

`--save DIR` writes the answers that passed as [recorded
samples](fidelity.md#recorded-samples-kept-outside-the-repository), and `--samples DIR` (or
`STUNTLLM_SAMPLES`) holds a later check to them: an answer that differs from a recorded
sample's shape fails. Keep the directory outside any public repository.

A saved answer keeps its structure and little else. Every string is replaced by a placeholder
except those that say what a thing is (`type`, `object`, `role`, `finish_reason`,
`stop_reason`, `code`, `param`, `name`); ids keep their prefix only, times become 0, and
response headers are listed by name. Error messages are dropped, because vendors write account
and organisation names into them. `--keep-messages` keeps them with keys, ids, addresses and
the names given with `--redact TEXT` taken out. **A pattern cannot know every name: read such
a file before you share it.**

## Against stuntllm

The mock passes the check whole, which this repository's tests hold it to. `--directives`
sends each probe's directive, so that the mock answers a tool call where one is asked for:

```sh
stuntllm --port 8000 &
STUNTLLM_CHECK_API_KEY=stuntllm stuntllm check --directives \
    --protocol openai_chat --base-url http://127.0.0.1:8000/v1 --model gpt-4o
```
