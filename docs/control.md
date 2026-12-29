# Control endpoints

| Endpoint | What it does |
| --- | --- |
| `GET /stuntllm/health` | The version, the protocols served, and the [coverage table](development.md#the-results-site) in four counts. |
| `GET /stuntllm/requests?tag=&label=&limit=` | The request log, oldest first, narrowed to a tag or a label. |
| `POST /stuntllm/reset` | Forgets every request, every fault spent, every prompt cached and everything a protocol keeps, such as files, jobs and stored Responses. |

An entry in the log has the request's `id`, `received` time, `method`, `path`, `label`,
`protocol`, sanitized `headers`, `body`, `model`, `stream`, `tag`, `channel` the directive
came on, `directive`, `status`, `duration_ms` and `usage`. A status of `0` means the
connection went away before an answer. Once the mock [stands in for vendors](vendors.md#standing-in-for-a-vendor)
an entry also names its `provider` and keeps the `answer` it sent.

## A client that leaves

`client_left: true` is on an entry only when the client closed the connection while its answer
was waiting: a [paced answer](directive.md#pace), or the delay of `slow` or `hang`. The mock
stops waiting there.

- A client that left before the first byte: `status` is `0` and `usage` is null.
- A client that left mid-stream: `status` is the one it was given, and `usage` and `answer` are
  the full ones planned, not what had reached the client.
- The entry is written when the mock notices, so a test that has just cancelled may have to
  read the log again.
- Under uvicorn's httptools parser, a client that leaves with a pipelined request queued may go
  unnoticed. The entry is then that of a client that stayed.

## What the log keeps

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
