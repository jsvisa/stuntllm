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

A key the file leaves out keeps its default. The file also stands the mock in for vendors
through `[providers.NAME]` tables and a `[usage]` table: see
[Standing in for a vendor](vendors.md#standing-in-for-a-vendor).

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
