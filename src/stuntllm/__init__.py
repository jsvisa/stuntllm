"""stuntllm: a mock server for LLM provider APIs.

A test scripts every answer in the request itself, so a gateway, SDK or agent under
test only needs its `api_base` pointed at the mock.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
