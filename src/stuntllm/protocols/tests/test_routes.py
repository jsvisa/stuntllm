"""base.Route: a parameter, a parameter with a verb, and one that takes the rest of the path."""

from collections.abc import Callable, Sequence

import pytest

from stuntllm.protocols.base import Codec, Route
from stuntllm.server import Routed, Stuntllm

VERTEX = (
    "/v1beta1/projects/{project}/locations/{location}"
    "/publishers/google/models/{model}:predictLongRunning"
)
MODEL = "veo-2.0-generate-001"


def vertex_path(last: str = f"{MODEL}:predictLongRunning") -> list[str]:
    return [
        "v1beta1",
        "projects",
        "proj-1",
        "locations",
        "us-central1",
        "publishers",
        "google",
        "models",
        last,
    ]


def test_a_parameter_is_captured_by_name() -> None:
    route = Route("POST", "/model/{modelId}/invoke", "invoke")
    assert route.parameters == 1
    assert route.matches(["model", "anthropic.claude-3:0", "invoke"]) == {
        "modelId": "anthropic.claude-3:0"
    }
    assert route.matches(["model", "x", "converse"]) is None
    assert route.rest is False
    assert route.literal == len("modelinvoke")
    assert route.socket is False


def test_a_parameter_may_end_in_a_verb() -> None:
    route = Route("POST", VERTEX, "predict")
    assert route.parameters == 3
    assert route.rest is False
    assert route.matches(vertex_path()) == {
        "project": "proj-1",
        "location": "us-central1",
        "model": MODEL,
    }
    assert route.matches(vertex_path("other:predictLongRunning")) is not None
    assert route.matches(vertex_path(f"{MODEL}:generateContent")) is None
    assert route.matches(vertex_path(MODEL)) is None
    # The verb is literal, so it counts towards how specific the route is: the literal
    # segments are 52 characters and the verb 19.
    assert route.literal == 65


def test_a_rest_parameter_may_be_followed_by_a_literal() -> None:
    route = Route("POST", "/model-invocation-job/{jobArn...}/stop", "stop")
    arn = "arn:aws:bedrock:us-east-1:1:model-invocation-job"
    assert route.rest is True
    assert route.matches(["model-invocation-job", arn, "token", "stop"]) == {
        "jobArn": f"{arn}/token"
    }
    assert route.matches(["model-invocation-job", arn, "stop"]) == {"jobArn": arn}
    assert route.matches(["model-invocation-job", arn, "token", "go"]) is None
    assert route.matches(["model-invocation-job", "stop"]) is None


def test_a_rest_parameter_takes_the_rest_of_the_path() -> None:
    route = Route("GET", "/async-invoke/{invocationArn...}", "get")
    arn = "arn:aws:bedrock:us-east-1:000000000000:async-invoke"
    assert route.rest is True
    assert route.parameters == 1
    assert route.matches(["async-invoke", arn, "uuid-1"]) == {"invocationArn": f"{arn}/uuid-1"}
    assert route.matches(["async-invoke", arn]) == {"invocationArn": arn}
    assert route.matches(["async-invoke", arn, "a", "b", "c"]) == {"invocationArn": f"{arn}/a/b/c"}
    assert route.matches(["async-invoke"]) is None
    assert route.matches(["model-invocation-job", arn, "stop"]) is None


def test_a_socket_route_is_reached_by_a_get() -> None:
    assert Route("GET", "/v1/realtime", "realtime", socket=True).socket is True
    with pytest.raises(ValueError, match="GET"):
        Route("POST", "/v1/realtime", "realtime", socket=True)


class Named(Codec):
    """A codec that serves the routes it is given, is known by its name, and says of a request
    what `verdict` says of its headers."""

    def __init__(
        self,
        name: str,
        *routes: Route,
        verdict: Callable[[Sequence[tuple[str, str]]], bool | None] = lambda headers: None,
    ) -> None:
        self.name = name  # type: ignore[misc]
        self._routes = routes
        self._verdict = verdict

    def routes(self) -> tuple[Route, ...]:
        return self._routes

    def claims(self, headers: Sequence[tuple[str, str]]) -> bool | None:
        return self._verdict(headers)


def route_of(
    app: Stuntllm, method: str, path: str, headers: Sequence[tuple[str, str]] = ()
) -> Routed:
    """The route a path is given; there must be one."""
    routed = app.route(method, path, headers)
    assert routed is not None, path
    return routed


def test_a_verb_beats_a_bare_parameter_whichever_came_first() -> None:
    codecs = [
        Named("bare", Route("POST", "/models/{model}", "any")),
        Named("predict", Route("POST", "/models/{model}:predictLongRunning", "predict")),
        Named("generate", Route("POST", "/models/{model}:generateContent", "generate")),
    ]
    for first, second in ((0, 1), (1, 0)):
        app = Stuntllm([codecs[first], codecs[second]])
        routed = route_of(app, "POST", "/models/veo-2:predictLongRunning")
        assert (routed.codec.name, routed.params) == ("predict", {"model": "veo-2"})
        routed = route_of(app, "POST", "/models/veo-2")
        assert (routed.codec.name, routed.params) == ("bare", {"model": "veo-2"})
    app = Stuntllm(codecs)
    routed = route_of(app, "POST", "/models/gemini:generateContent")
    assert (routed.codec.name, routed.params) == ("generate", {"model": "gemini"})


def test_the_rest_of_the_path_is_taken_after_the_label() -> None:
    arn = "arn:aws:bedrock:us-east-1:000000000000:async-invoke"
    listed = Route("GET", "/async-invoke", "list")
    one = Route("GET", "/async-invoke/{invocationArn...}", "get")
    app = Stuntllm([Named("bedrock", listed, one)])
    for path, label, captured in (
        (f"/async-invoke/{arn}/uuid", "", f"{arn}/uuid"),
        (f"/label-a/async-invoke/{arn}/uuid", "label-a", f"{arn}/uuid"),
        (f"/a/b/async-invoke/{arn}/x/y", "a/b", f"{arn}/x/y"),
    ):
        routed = route_of(app, "GET", path)
        assert (routed.label, routed.route.operation, routed.params) == (
            label,
            "get",
            {"invocationArn": captured},
        )
    assert route_of(app, "GET", "/async-invoke").route.operation == "list"
    assert route_of(app, "GET", "/async-invoke/").route.operation == "list"


def test_between_routes_of_one_path_the_method_decides() -> None:
    """`/v1/files` takes a POST and a GET; the request goes to the one it asks for."""
    upload = Route("POST", "/v1/files", "upload")
    listed = Route("GET", "/v1/files", "list")
    for order in ([upload, listed], [listed, upload]):
        app = Stuntllm([Named("files", *order)])
        routed = route_of(app, "GET", "/v1/files")
        assert (routed.route.operation, routed.method_allowed) == ("list", True)
        routed = route_of(app, "POST", "/v1/files")
        assert (routed.route.operation, routed.method_allowed) == ("upload", True)
        routed = route_of(app, "DELETE", "/v1/files")
        assert routed.method_allowed is False
    # The method comes before the headers, and the headers before the registration order.
    a = Named("a", listed, verdict=lambda headers: True)
    b = Named("b", upload)
    app = Stuntllm([a, b])
    assert route_of(app, "POST", "/v1/files").codec.name == "b"
    assert route_of(app, "GET", "/v1/files").codec.name == "a"


def test_between_codecs_that_serve_one_path_the_headers_decide() -> None:
    """`/v1/files` is OpenAI's and Anthropic's at once; the SDK's own header says which."""

    def anthropic(headers: Sequence[tuple[str, str]]) -> bool:
        return any(name.startswith("anthropic-") for name, _ in headers)

    files = Route("GET", "/v1/files/{file_id}", "retrieve")
    openai = Named("openai", files, verdict=lambda headers: not anthropic(headers))
    claude = Named("anthropic", files, verdict=anthropic)
    signed = (("anthropic-version", "2023-06-01"), ("authorization", "Bearer x"))
    plain = (("authorization", "Bearer x"),)
    for order in ([openai, claude], [claude, openai]):
        app = Stuntllm(order)
        assert route_of(app, "GET", "/v1/files/f", signed).codec.name == "anthropic"
        assert route_of(app, "GET", "/v1/files/f", plain).codec.name == "openai"
        assert route_of(app, "GET", "/v1/files/f").codec.name == "openai"
    # A claim, no opinion and a denial rank in that order; among equals the first registered
    # keeps the route.
    files_no_opinion = [Named("a", files), Named("b", files)]
    assert route_of(Stuntllm(files_no_opinion), "GET", "/v1/files/f", plain).codec.name == "a"
    saying_yes = [
        Named("a", files, verdict=lambda h: True),
        Named("b", files, verdict=lambda h: True),
    ]
    assert route_of(Stuntllm(saying_yes), "GET", "/v1/files/f", plain).codec.name == "a"
    mixed = [
        Named("no", files, verdict=lambda h: False),
        Named("maybe", files),
        Named("yes", files, verdict=lambda h: True),
    ]
    for order in (mixed, mixed[::-1]):
        app = Stuntllm(order)
        assert route_of(app, "GET", "/v1/files/f", plain).codec.name == "yes"
        without = [codec for codec in order if codec.name != "yes"]
        assert route_of(Stuntllm(without), "GET", "/v1/files/f", plain).codec.name == "maybe"


def test_between_rest_routes_the_longer_one_wins() -> None:
    job = Route("GET", "/model-invocation-job/{jobArn...}", "get")
    stop = Route("POST", "/model-invocation-job/{jobArn...}/stop", "stop")
    app = Stuntllm([Named("bedrock", job, stop)])
    arn = "arn:aws:bedrock:us-east-1:1:model-invocation-job/token"
    routed = route_of(app, "POST", f"/model-invocation-job/{arn}/stop")
    assert (routed.route.operation, routed.params, routed.method_allowed) == (
        "stop",
        {"jobArn": arn},
        True,
    )
    routed = route_of(app, "POST", f"/model-invocation-job/{arn}")
    assert (routed.route.operation, routed.method_allowed) == ("get", False)


def test_a_parameter_may_have_to_start_with_a_prefix() -> None:
    route = Route("GET", "/responses/{response_id}", "retrieve", param_prefix="resp_")
    assert route.matches(["responses", "resp_1"]) == {"response_id": "resp_1"}
    assert route.matches(["responses", "files"]) is None
    assert route.matches(["responses", "resp_"]) is None
