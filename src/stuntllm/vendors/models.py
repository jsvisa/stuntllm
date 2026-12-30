"""A vendor as the mock stands in for it: its models, and the lookup by a label prefix.

A provider is reached under a prefix of the request's label, the path prefix in front of a
route. Its models are keyed by the id the wire carries: the body's `model`, the path's model
for Bedrock and Vertex AI, the deployment for Azure. What a model takes is its flags (the
`supports_*` flags, its limits and the values a parameter may take) and the rule packs its
table lists (`vendors.rules`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import cast

DEFAULT_OUTPUT = 200
"""Output tokens a request is answered with when nothing says otherwise."""

DEFAULT_REASONING_SHARE = 0.5
"""The share of that output that is reasoning when the request turned thinking on."""

Flag = bool | int | tuple[str, ...] | tuple[int, int]
"""A model's flag: a `supports_*` switch, a limit, or the values a parameter may take."""


class TableError(ValueError):
    """A table of the configuration that cannot be used. `problem` names the key."""

    def __init__(self, problem: str) -> None:
        super().__init__(problem)
        self.problem = problem


class ProviderError(ValueError):
    """A declared provider the server cannot answer for: it serves a protocol this build does
    not, or its prefix is how a route starts. `problem` names the provider's table."""

    def __init__(self, problem: str) -> None:
        super().__init__(problem)
        self.problem = problem


@dataclass(frozen=True)
class UsageRule:
    """The keys a `[usage]` table holds. A key the table leaves out is None, and the table
    above it holds it: the file's over the provider's, the provider's over the model's."""

    output: int | None = None
    reasoning_share: float | None = None
    shaped: bool | None = None

    def overlaid(self, over: UsageRule) -> UsageRule:
        """This table under another: the other's keys win, key by key."""
        return UsageRule(
            output=self.output if over.output is None else over.output,
            shaped=self.shaped if over.shaped is None else over.shaped,
            reasoning_share=(
                self.reasoning_share if over.reasoning_share is None else over.reasoning_share
            ),
        )

    def resolved(self) -> Usage:
        """The usage a request is answered with once the tables are layered: a key no table
        holds keeps its default."""
        return Usage(
            output=DEFAULT_OUTPUT if self.output is None else self.output,
            shaped=True if self.shaped is None else self.shaped,
            reasoning_share=(
                DEFAULT_REASONING_SHARE if self.reasoning_share is None else self.reasoning_share
            ),
        )


@dataclass(frozen=True)
class Usage:
    """What a request with no directive is answered with: `output` tokens, of which the
    `reasoning_share` is reasoning when the request turned thinking on. With `shaped`, a
    request that forces a tool call or a structured output is answered in that shape."""

    output: int = DEFAULT_OUTPUT
    reasoning_share: float = DEFAULT_REASONING_SHARE
    shaped: bool = True


@dataclass(frozen=True)
class Model:
    """One model a provider knows.

    `protocols` narrows the provider's protocols for this model; empty means all of them.
    `rules` names the rule packs that check a request for it. `usage` is the `[usage]` table
    of the model, when it has one.
    """

    id: str
    aliases: tuple[str, ...] = ()
    protocols: tuple[str, ...] = ()
    rules: tuple[str, ...] = ()
    flags: Mapping[str, Flag] = field(default_factory=dict)
    usage: UsageRule | None = None

    def supports(self, flag: str) -> bool:
        """Whether the model's `supports_<flag>` is set, and set to true."""
        return self.flags.get(f"supports_{flag}") is True

    def switch(self, flag: str) -> bool | None:
        """How the model's `supports_<flag>` is set, or None when the model's table and the
        map behind it say nothing of it: the rule pack reading it then keeps its own default."""
        value = self.flags.get(f"supports_{flag}")
        return value if isinstance(value, bool) else None

    def efforts(self) -> tuple[str, ...] | None:
        """The values a parameter may take, as the table's `reasoning_effort` lists them;
        None when the table names none and a rule pack derives them from the flags."""
        listed = self.flags.get("reasoning_effort")
        if isinstance(listed, tuple) and listed:
            return cast(tuple[str, ...], listed)
        return None

    def budget(self) -> tuple[int, int] | None:
        """The range the table's `thinking_budget` gives, `[least, most]`; None when the
        table names none."""
        span = self.flags.get("thinking_budget")
        return cast(tuple[int, int], span) if isinstance(span, tuple) else None

    def takes(self, protocol: str, of_provider: tuple[str, ...]) -> bool:
        """Whether the model is served on a protocol: its own when it names any, else the
        provider's."""
        return protocol in (self.protocols or of_provider)


@dataclass(frozen=True)
class Provider:
    """A vendor the mock stands in for: a label prefix, the protocols it serves and its
    models.

    With `unknown_models` a model the provider does not list is answered anyway, as a model
    of the provider's own protocols and no rules. `usage` is the provider's `[usage]` table,
    when it has one.
    """

    name: str
    prefix: str
    protocols: tuple[str, ...]
    models: tuple[Model, ...] = ()
    unknown_models: bool = False
    usage: UsageRule | None = None

    def model(self, identifier: str) -> Model | None:
        """The model that `identifier` names, by its id or by one of its aliases; None when
        the provider lists none."""
        for model in self.models:
            if identifier == model.id or identifier in model.aliases:
                return model
        return None


@dataclass(frozen=True)
class Admitted:
    """A request the declared providers answer: the provider it reached and its model."""

    provider: Provider
    model: Model


@dataclass(frozen=True)
class Refused:
    """A request no declared provider answers.

    `message` is what its 404 says. When `missing_model` is set the protocol's own "model not
    found" answer is sent instead, and `message` is the model's id. `provider` is the one
    whose prefix the request reached, if any.
    """

    provider: Provider | None
    message: str
    missing_model: bool = False


def _under(label: str, prefix: str) -> bool:
    """Whether a label is a prefix itself or lies under it, by whole segments."""
    return label == prefix or label.startswith(prefix + "/")


def _listed(items: tuple[str, ...]) -> str:
    """A few names as a sentence lists them: `a`, `a and b`, `a, b and c`."""
    if len(items) <= 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + f" and {items[-1]}"


@dataclass(frozen=True)
class Vendors:
    """Every provider a configuration declares, and the usage they are answered with.

    An instance with no providers is the mock as it was: nothing is checked, and `admit`
    is never called for it.
    """

    providers: tuple[Provider, ...] = ()
    usage: UsageRule = field(default_factory=UsageRule)
    """The file's own `[usage]` table, under every provider's."""

    @property
    def declared(self) -> bool:
        """Whether any provider is declared at all."""
        return bool(self.providers)

    def named(self, label: str) -> Provider | None:
        """The provider whose prefix the label starts with: the longest one when two fit,
        and None when the label lies under none."""
        found = [provider for provider in self.providers if _under(label, provider.prefix)]
        return max(found, key=lambda provider: len(provider.prefix)) if found else None

    def admit(self, label: str, protocol: str) -> Provider | Refused:
        """The provider a request reaches, or why none answers it: it lies under no declared
        prefix, or the provider it reaches does not serve the request's protocol."""
        provider = self.named(label)
        if provider is None:
            return Refused(
                None,
                f"No provider is declared for the prefix {label!r}. The declared prefixes "
                f"are {_listed(tuple(sorted(p.prefix for p in self.providers)))}.",
            )
        if protocol not in provider.protocols:
            served = _listed(provider.protocols)
            return Refused(
                provider, f"{provider.name} does not serve {protocol}. It serves {served}."
            )
        return provider

    def model(self, provider: Provider, protocol: str, identifier: str) -> Admitted | Refused:
        """The provider's model that an id names for a protocol, or why none answers."""
        model = provider.model(identifier)
        if model is None:
            if provider.unknown_models:
                return Admitted(provider, Model(id=identifier))
            return Refused(provider, identifier, missing_model=True)
        if not model.takes(protocol, provider.protocols):
            return Refused(
                provider,
                f"{provider.name} serves {model.id} on {_listed(model.protocols)} only, "
                f"not on {protocol}.",
            )
        return Admitted(provider, model)

    def line_refusal(self, label: str, protocol: str, model: str) -> tuple[str, bool] | None:
        """Why the label's provider answers no batch line that calls `model` on `protocol`, as
        the message and `missing_model` of `Refused`; None when it does, or when the label
        lies under no provider. A line is held to the models and to a model's own `protocols`,
        not to the provider's: a provider may serve batches and nothing beside them."""
        provider = self.named(label)
        if provider is None:
            return None
        found = provider.model(model)
        if found is None:
            return None if provider.unknown_models else (model, True)
        if found.protocols and protocol not in found.protocols:
            refused = self.model(provider, protocol, model)
            assert isinstance(refused, Refused)
            return refused.message, refused.missing_model
        return None

    def usage_for(self, provider: Provider, model: Model | None = None) -> Usage:
        """The usage a request is answered with: the file's table, under the provider's,
        under the model's own."""
        under_provider = self.usage.overlaid(provider.usage or UsageRule())
        if model is None or model.usage is None:
            return under_provider.resolved()
        return under_provider.overlaid(model.usage).resolved()

    def served_by(self, protocols: tuple[str, ...]) -> str | None:
        """What is wrong with the providers' protocols as the server serves them, or None:
        every protocol a provider serves has to be a codec the server was given."""
        for provider in self.providers:
            for protocol in provider.protocols:
                if protocol not in protocols:
                    return (
                        f"[providers.{provider.name}]: protocols: no protocol is named "
                        f"{protocol!r} among those served"
                    )
        return None

    def shadowed_by(self, routes: tuple[str, ...]) -> str | None:
        """What is wrong with the providers' prefixes beside the routes the server serves, or
        None. A prefix may not start the way a route does: the longer route would win over it,
        and a request meant for the provider would reach the route with no label at all."""
        for provider in self.providers:
            first = provider.prefix.split("/")[0]
            # A route the prefix starts, and a route the whole of which it is: each wins.
            example = next(
                (
                    route
                    for route in routes
                    if route == f"/{first}" or route.startswith(f"/{first}/")
                ),
                None,
            )
            if example is not None:
                return (
                    f"[providers.{provider.name}]: prefix: {first!r} is how the route "
                    f"{example} starts, and a longer route wins over a prefix: name another"
                )
        return None
