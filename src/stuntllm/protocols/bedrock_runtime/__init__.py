"""The shared library of Amazon Bedrock's Runtime API.

Converse and InvokeModel share the routes under `/model/{modelId}`, the check that a request is
signed in SigV4's form, the error format with its `x-amzn-errortype` header, the response
headers, and the AWS event stream framing of their streams. A codec imports this library and
never another codec.
"""
