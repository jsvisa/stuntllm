# Development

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

## A difference from a real API

Each difference found between the mock and a real API gets a failing test first; then the mock
changes. The test says what the vendor does and where that is written down, and an error text
nobody has published is marked as inferred in the code.

## The LiteLLM version matrix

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

## The other targets

The matrix's runner runs every client the site has a column for; LiteLLM is the one with a
range of versions. Each other target runs at the version its lockfile holds, against a mock
of its own, and is named `name@version`:

```sh
uv run python tools/litellm_matrix.py targets               # what there is
uv run python tools/litellm_matrix.py run --target ai-sdk --out runs
```

| Target | What runs |
| --- | --- |
| `litellm` | The suite described above, once per version. |
| `langchain` | `src/stuntllm/tests/test_langchain.py`: LangChain's OpenAI and Anthropic chat models, from the `langchain` dependency group (skipped when it is not installed). |
| `openai-node`, `anthropic-node` | OpenAI's and Anthropic's TypeScript SDKs. |
| `ai-sdk` | The Vercel AI SDK, with its OpenAI and Anthropic providers. |
| `openai-go`, `anthropic-go` | OpenAI's and Anthropic's Go SDKs. |
| `claude-code`, `codex` | Claude Code and Codex CLI, headless: a text turn, then a tool call the agent executes and a final answer, the usage and the error they report, and a subscription's usage limit, signed in with an invented token. |

All but the first two are programs in `targets/NAME/`. The TypeScript ones need Node (22.18 or
newer, for TypeScript as it is) and `npm ci` in their directory; the Go ones need Go, and the
runner builds them. A program covers a text answer, a
stream, a tool call, the scripted usage read back, and a scripted 429 raised as the client's
own error. It reports what came of each case, and the runner passes a case only when the
mock's request log holds the case's request.

`claude-code` also needs `node node_modules/@anthropic-ai/claude-code/install.cjs` after
`npm ci`. Each agent gets a fresh configuration directory and a placeholder key; the
subscription cases get an invented sign-in instead (Claude Code an OAuth token in the
environment, Codex an `auth.json` of invented values), since a sign-in that was never issued
can reach no one but the mock.

The programs are run where they can reach the mock and nothing else (`tools/guard.py`): a
client on a developer's machine may hold that developer's login. On macOS the runner does it
with `sandbox-exec`, which also keeps the client from reading or writing the client
configuration directories and the keychain. On Linux, run the runner through
`tools/confine.sh`, which needs passwordless sudo and covers the same directories where they
exist, in the account's home and in `HOME`; the client it starts cannot use sudo. Before a
client starts, the runner tries both the way out and those directories, and refuses to start it
when either is open. There is no guard for Windows. The `results`
workflow runs each target in a job of its own.

## The proxy harness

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
# add --samples DIR to count recorded samples kept outside the repository
uv run python -m stuntllm.results site runs/ --coverage coverage.json --out site/results
```

`stuntllm check --out` writes a run too ([Checking a provider](check.md)).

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

Each release is on Docker Hub, for `linux/amd64` and `linux/arm64`. Settings go in as
[environment variables](configuration.md#environment-variables).

```sh
docker run --rm -p 8000:8000 jsvisa/stuntllm:latest
```

From a checkout:

```sh
docker build -t stuntllm .
docker run --rm -p 8000:8000 stuntllm
```

Checked on 2026-12-23: the image builds, the server takes `STUNTLLM_PORT`, and
`GET /stuntllm/health` answers with the version and the twenty-seven protocols.

Checked on 2026-12-11: the server starts in the image as an ordinary user. Through the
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
