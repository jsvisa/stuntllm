"""The shared library for the Anthropic-shaped family.

Anthropic Messages serves the Messages body over SSE; Bedrock's InvokeModel serves the same
body, and streams it in AWS event stream frames. What both say about a request, and what both
put in a Message, lives here. A codec imports this library and never another codec.
"""
