"""The shared library for the OpenAI-shaped family.

Chat Completions, Responses and Embeddings share OpenAI's error format, response headers and
stream framing; providers that are OpenAI-compatible (Azure and others) share the bodies too.
A codec imports this library and never another codec.
"""
