"""Standing in for a vendor: the providers a configuration declares, their models, and the
rules each model takes.

Until a configuration file declares providers the mock answers as it always did: any model,
no check but the protocol's schema, and the fixed default answer. With `[providers.NAME]`
tables the mock behaves like the vendors named there for the requests that reach them. A
request under no declared prefix, a protocol a provider does not serve and a model it does not
list are refused the way the vendor refuses them.

- `models`: the model table of a provider, and the lookup by a request's label prefix.
- `tables`: how the configuration's tables are read and checked.
- `model_map`: LiteLLM's public model map, read from a file, where a model's flags start.
- `rules`: the rule packs, one per model family, that say what a model takes.
"""
