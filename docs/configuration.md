# Configuration

The command takes flags, the same settings as environment variables, and a TOML file. A flag
beats its variable, a variable beats the file, and a setting none of them names keeps its
default.

```sh
stuntllm --port 8000
```

The server listens on `127.0.0.1` by default, because its request log keeps request bodies.
`--host 0.0.0.0` opens it to other machines. `--no-log` turns the request log off, and `-q`
prints no line per request. `stuntllm --help` lists every flag.

## Environment variables

For where a command line cannot be changed, such as a container or a CI service. Releases
after 0.2.0 read them.

| Variable | Flag | Value |
| --- | --- | --- |
| `STUNTLLM_CONFIG` | `--config` | the configuration file's path |
| `STUNTLLM_PRESET` | `--preset` | the name of a [preset](vendors.md#the-preset) |
| `STUNTLLM_HOST` | `--host` | the address to listen on |
| `STUNTLLM_PORT` | `--port` | 0 to 65535, `0` for a free one |
| `STUNTLLM_NO_LOG` | `--no-log` | `1`, `true`, `yes` or `on`; `0`, `false`, `no` or `off` |
| `STUNTLLM_QUIET` | `--quiet`, `-q` | as above |
| `STUNTLLM_LOG_LEVEL` | `--log-level` | `critical`, `error`, `warning`, `info`, `debug`, `trace` |

An empty variable counts as unset. A value the variable does not take stops the command with a
line that names it.

In a Kubernetes namespace with a Service named `stuntllm`, every pod is given
`STUNTLLM_PORT=tcp://<address>:<port>`, unless it sets `enableServiceLinks: false`. That form
is no port anyone chose, so it is ignored with a line that says so, and the port is the
configuration file's or 8000. The other variables a Service brings, `STUNTLLM_SERVICE_HOST`,
`STUNTLLM_SERVICE_PORT` and `STUNTLLM_PORT_8000_TCP*`, are none of the names above and are not
read. The image sets `STUNTLLM_HOST=0.0.0.0` and `STUNTLLM_PORT=8000`:

```sh
docker run --rm -p 8000:8000 -e STUNTLLM_QUIET=1 jsvisa/stuntllm:latest
```

## A configuration file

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
| `partition_by_credential` | Whether each API key is an account of its own, `false` by default ([below](#partitioning-by-credential)). | none |
| `accept_vendor_signatures` | Whether a replayed thinking block that a real vendor signed is taken, `false` by default ([below](#replaying-recorded-conversations)). | none |

A key the file leaves out keeps its default. The file also stands the mock in for vendors
through `[providers.NAME]` tables and a `[usage]` table: see
[Standing in for a vendor](vendors.md#standing-in-for-a-vendor).

## Partitioning by credential

```toml
partition_by_credential = true
```

A gateway that sends the next turn of a conversation to another of a vendor's accounts loses
the prompt cache there, and with some models the earlier thinking. By default the mock cannot
show it: it has one cache per label and takes a thinking block from anyone. With
`partition_by_credential` each credential is an account:

- the [`cache: "auto"`](directive.md#keys) count is kept per label and credential;
- a [stored Response](protocols.md#stored-responses) is only its own credential's to retrieve,
  delete or follow;
- a thinking signature records the credential and the model that made it. Replayed under
  another credential, the block of a model that is bound to its account is dropped: the request
  is answered 200, the block is left out of the `cache: "auto"` count, the server logs a line
  and the request log's entry holds `dropped_thinking`, how many were left out. The block of
  any other model is kept. No request is refused for it; forged and
  [prefix checks](vendors.md#replayed-thinking-signatures) stay as they are.

The bound models are Fable 5.2, Mythos 5.2, Opus 5.6, Sonnet 5.6, Sonnet 5.5 and Haiku 5.5,
and the rest of Claude's, Opus 5.5 among them, are not
([Preserved thinking](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking)).
INFERRED: a model that page says nothing of, a later or a made-up one, is bound. It is the
model that made the block that counts, whichever model reads it, and whether that model can
read another's blocks is not checked. A model is known by the id the request names, so an ARN
that holds no model name is one the page says nothing of. The drop needs no rule pack.

The credential is the `x-api-key`, `api-key`, `x-goog-api-key` or `authorization` header (a
bearer token, or a SigV4 access key id), the `key` query parameter, or a Realtime socket's key
subprotocol. Requests with none share one account. Only the first 12 hex digits of its SHA-256
are kept, in the signature and the server's log. A token a client renews, such as a Google
access token or the key id of an AWS session, is a new account each time.

A vendor's cache is per organization or workspace, not per key: give the mock one key for each
account you mean. A block a batch or an asynchronous invocation answered records no
credential, and a block signed while the switch was off records none either: both are taken
under any credential.

## Replaying recorded conversations

```toml
accept_vendor_signatures = true
```

A conversation recorded from the real API carries thinking blocks the vendor signed. The mock
cannot verify those, so a model that [checks signatures](vendors.md#replayed-thinking-signatures)
refuses the request, as the vendor refuses a forged one. With `accept_vendor_signatures` a
signature that does not start with `stuntllm1.` is checked for its form alone: it must be
base64 and not empty. Its text and its prompt prefix are not compared with anything, so the
switch says nothing about whether the vendor would take the block.

The mock's own signatures are checked as strictly as before, so a test that forges or moves one
still gets its 400. `redacted_thinking` blocks and the `encrypted_content` of a Responses
reasoning item are never checked, with the switch or without.

## Defaults for every request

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
