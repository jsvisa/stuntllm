# stuntllm

A mock server for LLM provider APIs. A gateway, SDK or agent under test points its
`api_base` at stuntllm instead of a real provider, and each test says in the request
itself what the "provider" should answer: the content blocks, the usage numbers, the
error, the fault.

See `docs/design.md` for the design. The README grows with phase 1.
