# The Google Gen AI SDKs on the mock

Run the mock (`docker run --rm -p 8000:8000 jsvisa/stuntllm:latest`, or `uvx stuntllm`) and
move the client's base URL to it, without a version segment. Any API key works.

## By environment variable

The Gemini API and Vertex AI each have their own variable:

```sh
# The Gemini API
export GOOGLE_GEMINI_BASE_URL=http://127.0.0.1:8000
export GEMINI_API_KEY=stuntllm

# Vertex AI
export GOOGLE_GENAI_USE_VERTEXAI=true
export GOOGLE_VERTEX_BASE_URL=http://127.0.0.1:8000
export GOOGLE_API_KEY=stuntllm
```

> **Python: these Vertex AI lines are not enough, and the request goes to Google.** With
> `google-genai` 3.9.0, when only `GOOGLE_GENAI_USE_VERTEXAI` turns Vertex mode on, the SDK
> picks its base URL before it knows the mode and never reads `GOOGLE_VERTEX_BASE_URL`. Either
> pass `vertexai=True` to `genai.Client`, or set `GOOGLE_GEMINI_BASE_URL` to the mock as well.
> TypeScript and Go read `GOOGLE_VERTEX_BASE_URL` as expected.

## By constructor argument

Python:

```python
from google import genai

gemini = genai.Client(api_key="stuntllm", http_options={"base_url": "http://127.0.0.1:8000"})
vertex = genai.Client(
    vertexai=True, api_key="stuntllm", http_options={"base_url": "http://127.0.0.1:8000"}
)
```

Keep the client in a variable: one that is built and called in a single expression can be
closed before it sends.

TypeScript:

```ts
import { GoogleGenAI } from "@google/genai";

const gemini = new GoogleGenAI({
  apiKey: "stuntllm",
  httpOptions: { baseUrl: "http://127.0.0.1:8000" },
});
```

Go:

```go
import "google.golang.org/genai"

gemini, err := genai.NewClient(ctx, &genai.ClientConfig{
	APIKey:      "stuntllm",
	Backend:     genai.BackendGeminiAPI,
	HTTPOptions: genai.HTTPOptions{BaseURL: "http://127.0.0.1:8000"},
})
```

A Vertex AI client that signs in with a service account and not an API key also needs a token
endpoint: see [Vertex AI and the token endpoint](../vendors.md#vertex-ai-and-the-token-endpoint).

---

Run against the mock on 2026-12-23: `google-genai` 3.9.0 (Python), `@google/genai` 3.12.0
(TypeScript), `google.golang.org/genai` v1.85.0. Vertex AI by constructor argument was run in
Python only.
