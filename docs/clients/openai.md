# The OpenAI SDKs on the mock

Run the mock (`docker run --rm -p 8000:8000 jsvisa/stuntllm:latest`, or `uvx stuntllm`) and
move the client's base URL to it. For OpenAI's SDKs the base URL includes `/v1`. Any key works.

## By environment variable

Python, TypeScript and Go all read these two, so the code under test does not change:

```sh
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export OPENAI_API_KEY=stuntllm
```

## By constructor argument

Python:

```python
from openai import OpenAI

gpt = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="stuntllm")
```

TypeScript:

```ts
import OpenAI from "openai";

const gpt = new OpenAI({ baseURL: "http://127.0.0.1:8000/v1", apiKey: "stuntllm" });
```

Go:

```go
import (
	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
)

gpt := openai.NewClient(
	option.WithBaseURL("http://127.0.0.1:8000/v1"),
	option.WithAPIKey("stuntllm"),
)
```

## Azure OpenAI

The Azure client takes the mock as its endpoint, without `/v1`:

```python
from openai import AzureOpenAI

azure = AzureOpenAI(
    azure_endpoint="http://127.0.0.1:8000", api_key="stuntllm", api_version="2024-10-21"
)
```

---

Run against the mock on 2026-12-23: `openai` 3.66.0 (Python), 7.82.1 (TypeScript), `openai-go`
v3.111.0. The Azure client was run in Python only.
