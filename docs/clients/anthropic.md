# The Anthropic SDKs on the mock

Run the mock (`docker run --rm -p 8000:8000 jsvisa/stuntllm:latest`, or `uvx stuntllm`) and
move the client's base URL to it. Anthropic's base URL has no `/v1`. Any key works.

## By environment variable

Python, TypeScript and Go all read these two, so the code under test does not change:

```sh
export ANTHROPIC_BASE_URL=http://127.0.0.1:8000
export ANTHROPIC_API_KEY=stuntllm
```

## By constructor argument

Python:

```python
import anthropic

claude = anthropic.Anthropic(base_url="http://127.0.0.1:8000", api_key="stuntllm")
```

TypeScript:

```ts
import Anthropic from "@anthropic-ai/sdk";

const claude = new Anthropic({ baseURL: "http://127.0.0.1:8000", apiKey: "stuntllm" });
```

Go:

```go
import (
	"github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/option"
)

claude := anthropic.NewClient(
	option.WithBaseURL("http://127.0.0.1:8000"),
	option.WithAPIKey("stuntllm"),
)
```

---

Run against the mock on 2026-12-23: `anthropic` 2.19.0 (Python), `@anthropic-ai/sdk` 1.25.0
(TypeScript), `anthropic-sdk-go` v1.84.0.
